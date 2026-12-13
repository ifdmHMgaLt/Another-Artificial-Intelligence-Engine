// split from src/model.rs; see the parent file for the module doc.
use super::*;
use super::block::{Block};
use super::config::{Config, MOE_BALANCE_EVERY, MOE_BIAS_LR};
use super::model::{MiniModel};
/// Ternary gated MLP: `down(SubLN(act(up(x))))` with SubLN on, else `down(act(up(x)))`.
#[derive(Clone, Debug)]
pub struct Mlp {
    pub up: TernaryLinear,
    pub down: TernaryLinear,
    /// Optional RMSNorm over the hidden activations, before `down`.
    pub subln: Option<Box<RmsNorm>>,
    /// SiLU or ReLU² (BitNet b1.58 2B4T). Must match the checkpoint config.
    pub act: ActKind,
    pub(crate) h_cache: Tensor,
    pub(crate) g_cache: Tensor,
}

/// Mixture-of-experts MLP (opt-in, see `Config::moe_experts`): one shared expert (index 0,
/// always active) plus `n_routed` routed ternary experts. A dense router `[n_routed, d]`
/// scores each token; the top-`topk` routed experts run with their raw softmax weight.
/// Balance is loss-free: a per-expert bias is nudged toward uniform token counts every
/// [`MOE_BALANCE_EVERY`] rows (no auxiliary loss enters the training objective).
///
/// All experts share one `d_ff`, so the parameter count is `n_experts` times the dense
/// MLP (index 0 is the shared expert, the remaining `n_experts - 1` are routed; hence
/// `moe_topk` must satisfy `1 <= moe_topk < moe_experts`, enforced in `Config::assert_valid`).
/// The stock
/// takes the resident path (see `Block::gpu_weights`).
#[derive(Clone, Debug)]
pub struct MoeMlp {
    /// Index 0 is the shared expert; 1.. are routed.
    pub experts: Vec<Mlp>,
    /// Dense routing projection `[n_routed, d_model]`.
    pub router: crate::nn::Linear,
    /// Loss-free balance biases `[n_routed]` (not trained by gradient; updated by counts).
    pub bias: Vec<f32>,
    /// Token counts per routed expert since the last bias update.
    pub counts: Vec<u64>,
    pub topk: usize,
    /// Chosen routed experts for the cached forward, per token.
    pub(crate) pick_cache: Vec<Vec<usize>>,
    /// Softmax weight of each chosen expert, aligned with `pick_cache`.
    pub(crate) weight_cache: Vec<Vec<f32>>,
    /// Router logits of the cached forward [tokens, n_routed] (for the router gradient).
    pub(crate) logit_cache: Tensor,
    /// Token rows each routed expert ran on, per routed expert index (0-based routed).
    pub(crate) rows_cache: Vec<Vec<usize>>,
    /// Output rows of each routed expert on its `rows_cache` rows (for the router gradient).
    pub(crate) expert_out: Vec<Tensor>,
    pub(crate) rows_since_balance: usize,
    /// Inference must not move the balance bias: routing at decode time is a pure
    /// function of the saved bias, otherwise the same prompt routes differently
    /// depending on how many tokens were generated before it. Set by
    /// `Block::forward_from_state_inner` on which `MiniModel::forward_continue` runs.
    pub(crate) balance_enabled: bool,
}

impl Mlp {
    pub(crate) fn new(d_model: usize, d_ff: usize, subln: bool, act: ActKind, rng: &mut Rng) -> Self {
        Self {
            up: TernaryLinear::new(d_ff, d_model, rng),
            down: TernaryLinear::new(d_model, d_ff, rng),
            subln: subln.then(|| Box::new(RmsNorm::new(d_ff))),
            act,
            h_cache: Tensor::zeros(vec![0, d_ff]),
            g_cache: Tensor::zeros(vec![0, d_ff]),
        }
    }

    pub(crate) fn forward(&mut self, x: &Tensor) -> Tensor {
        let h = self.up.forward(x);
        let act = self.act;
        let g = h.map(move |v| act.forward(v));
        let inp = match &mut self.subln {
            Some(n) => n.forward(&g),
            None => g.clone(),
        };
        self.g_cache = inp;
        let out = self.down.forward(&self.g_cache);
        self.h_cache = h;
        out
    }

    /// Quantized (W1.58A8) forward for inference: `down(SiLU(up(x)))` with int8 activations.
    /// Same math as [`Mlp::forward`] but through `TernaryLinear::forward_quantized`, which is
    /// the path that dispatches to the HIP GEMM. No caches are kept (inference only).
    pub(crate) fn forward_quantized(&mut self, x: &Tensor) -> Tensor {
        let h = self.up.forward_quantized(x);
        let act = self.act;
        let g = h.map(move |v| act.forward(v));
        let inp = match &mut self.subln {
            Some(n) => n.forward(&g),
            None => g,
        };
        self.down.forward_quantized(&inp)
    }

    pub(crate) fn backward(&mut self, dy: &Tensor) -> Tensor {
        let dg = self.down.backward(dy);
        let dg = match &mut self.subln {
            Some(n) => n.backward(&dg),
            None => dg,
        };
        let dh = Tensor::from_vec(
            dg.shape.clone(),
            dg.data
                .iter()
                .zip(&self.h_cache.data)
                .map(|(g, &h)| g * self.act.grad(h))
                .collect(),
        );
        self.up.backward(&dh)
    }

    pub(crate) fn refresh_ternary(&mut self) {
        self.up.refresh();
        self.down.refresh();
    }

    /// Backward-cache snapshot for recurrent-depth loops: pass p leaves its caches
    /// behind, pass p+1 overwrites them; backward pass p needs its own back.
    pub(crate) fn cache_snapshot(&self) -> MlpCache {
        MlpCache {
            h: self.h_cache.clone(),
            g: self.g_cache.clone(),
            up_x: self.up.cache_snapshot(),
            down_x: self.down.cache_snapshot(),
            subln: self.subln.as_ref().map(|n| n.cache_snapshot()),
        }
    }

    pub(crate) fn cache_restore(&mut self, s: MlpCache) {
        self.h_cache = s.h;
        self.g_cache = s.g;
        self.up.cache_restore(s.up_x);
        self.down.cache_restore(s.down_x);
        if let (Some(n), Some(r)) = (&mut self.subln, s.subln) { n.cache_restore(r.0, r.1); }
    }
}

/// One dense MLP's backward caches (see `Mlp::cache_snapshot`).
#[derive(Clone, Debug)]
pub(crate) struct MlpCache {
    pub(crate) h: Tensor,
    pub(crate) g: Tensor,
    pub(crate) up_x: Tensor,
    pub(crate) down_x: Tensor,
    pub(crate) subln: Option<(Tensor, Vec<f32>)>,
}

/// One MoE MLP's backward caches (router + per-expert caches).
#[derive(Clone, Debug)]
pub(crate) struct MoeCache {
    pub(crate) experts: Vec<MlpCache>,
    pub(crate) router_x: Tensor,
    pub(crate) pick: Vec<Vec<usize>>,
    pub(crate) weight: Vec<Vec<f32>>,
    pub(crate) logit: Tensor,
    pub(crate) rows: Vec<Vec<usize>>,
    pub(crate) expert_out: Vec<Tensor>,
}

/// One block's backward-cache snapshot for one loop pass (recurrent depth).
#[derive(Clone, Debug)]
pub(crate) struct BlockCache {
    pub(crate) norm1: (Tensor, Vec<f32>),
    pub(crate) mixer: MixerCache,
    pub(crate) norm_mix_out: Option<(Tensor, Vec<f32>)>,
    pub(crate) norm2: (Tensor, Vec<f32>),
    pub(crate) mlp: Option<MlpCache>,
    pub(crate) moe: Option<MoeCache>,
    pub(crate) norm_mlp_out: Option<(Tensor, Vec<f32>)>,
}

#[derive(Clone, Debug)]
pub(crate) enum MixerCache {
    Conv((Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Vec<Vec<f32>>)),
    Memory((Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, usize)),
}


impl MoeMlp {
    pub(crate) fn new(d_model: usize, d_ff: usize, n_experts: usize, topk: usize, subln: bool, act: ActKind, rng: &mut Rng) -> Self {
        let routed = n_experts - 1;
        let experts: Vec<Mlp> = (0..n_experts).map(|_| Mlp::new(d_model, d_ff, subln, act, rng)).collect();
        Self {
            experts,
            router: crate::nn::Linear::new(routed.max(1), d_model, rng),
            bias: vec![0.0; routed.max(1)],
            counts: vec![0u64; routed.max(1)],
            topk: topk.max(1),
            pick_cache: Vec::new(),
            weight_cache: Vec::new(),
            logit_cache: Tensor::zeros(vec![0, routed.max(1)]),
            rows_cache: Vec::new(),
            expert_out: Vec::new(),
            rows_since_balance: 0,
            balance_enabled: true,
        }
    }

    /// Routed-expert row count (n_routed), shared experts excluded.
    pub(crate) fn n_routed(&self) -> usize { self.experts.len().saturating_sub(1) }

    /// `d_ff` of every expert (all experts share it).
    pub(crate) fn d_ff(&self) -> usize { self.experts.first().map_or(0, |e| e.up.wq.rows) }

    /// Balance-bias step: nudge the bias so routed token counts approach uniform.
    /// The bias enters only expert *selection*; routing weights are the raw softmax.
    pub(crate) fn balance_step(&mut self) {
        let n = self.n_routed();
        if n == 0 { return; }
        let total: f64 = self.counts.iter().map(|&c| c as f64).sum();
        if total <= 0.0 { return; }
        let mean = (total / n as f64) as f32;
        for e in 0..n {
            let load = self.counts[e] as f32;
            let err = (load - mean) / mean.max(1.0);
            self.bias[e] -= MOE_BIAS_LR * err;
            let b = self.bias[e].clamp(-1.0, 1.0);
            self.bias[e] = b;
        }
        self.counts.iter_mut().for_each(|c| *c = 0);
    }

    pub(crate) fn forward(&mut self, x: &Tensor) -> Tensor {
        let tokens = x.rows();
        let d = x.cols();
        let n_routed = self.n_routed();
        let d_ff = self.d_ff();
        // Router scores [tokens, n_routed]; selection uses score + bias, weights use raw score.
        let logits = self.router.forward(x);
        let topk = self.topk.min(n_routed).max(1);
        let mut picks: Vec<Vec<usize>> = Vec::with_capacity(tokens);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let row = &logits.data[t * n_routed..(t + 1) * n_routed];
            let mut mx = f32::NEG_INFINITY;
            for &v in row { if v > mx { mx = v; } }
            let mut denom = 0.0f32;
            let mut probs = vec![0.0f32; n_routed];
            for j in 0..n_routed { probs[j] = (row[j] - mx).exp(); denom += probs[j]; }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let mut idx: Vec<usize> = (0..n_routed).collect();
            idx.sort_by(|&a, &b| {
                let sa = row[a] + self.bias[a];
                let sb = row[b] + self.bias[b];
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
            let chosen: Vec<usize> = idx.iter().copied().take(topk).collect();
            let w: Vec<f32> = chosen.iter().map(|&e| probs[e] * inv).collect();
            for &e in &chosen { self.counts[e] += 1; }
            picks.push(chosen);
            weights.push(w);
        }
        // Shared expert (index 0) always runs; routed experts run on their token rows.
        let mut out = self.experts[0].forward(x);
        let mut rows_all: Vec<Vec<usize>> = vec![Vec::new(); n_routed];
        let mut outs_all: Vec<Tensor> = Vec::with_capacity(n_routed);
        for e in 1..=n_routed {
            let mut rows_idx: Vec<usize> = Vec::new();
            for t in 0..tokens {
                if picks[t].contains(&(e - 1)) { rows_idx.push(t); }
            }
            if rows_idx.is_empty() {
                outs_all.push(Tensor::zeros(vec![0, d]));
                continue;
            }
            let mut sub = Tensor::zeros(vec![rows_idx.len(), d]);
            for (k, &t) in rows_idx.iter().enumerate() { sub.row_mut(k).copy_from_slice(x.row(t)); }
            let y = self.experts[e].forward(&sub);
            for (k, &t) in rows_idx.iter().enumerate() {
                let w = weights[t][picks[t].iter().position(|&p| p == e - 1).unwrap()];
                let orow = out.row_mut(t);
                let yrow = y.row(k);
                for j in 0..d { orow[j] += w * yrow[j]; }
            }
            rows_all[e - 1] = rows_idx;
            outs_all.push(y);
        }
        self.rows_cache = rows_all;
        self.expert_out = outs_all;
        self.weight_cache = weights;
        self.logit_cache = logits;
        self.pick_cache = picks;
        // The balance step is a training-time controller. During inference the counts
        // and bias must stay frozen: a bias that drifts between tokens makes generation
        // non-reproducible and snapshot/restore diverge.
        if self.balance_enabled {
            self.rows_since_balance += tokens;
            if self.rows_since_balance >= MOE_BALANCE_EVERY {
                self.balance_step();
                self.rows_since_balance = 0;
            }
        }
        let _ = d_ff;
        out
    }

    pub(crate) fn backward(&mut self, dy: &Tensor) -> Tensor {
        let tokens = dy.rows();
        let d = dy.cols();
        let n_routed = self.n_routed();
        let mut dx = self.experts[0].backward(dy);
        // Router gradient through the softmax weights: for each token the routed output is
        // `y_t = sum_e w_e * y_e(t)` over the chosen experts, so with `g_e = dy_t . y_e(t)`,
        // `d logit_e = w_e * (g_e - sum_k w_k g_k)` (the softmax Jacobian; non-chosen experts
        // get the -w_e * sum term only through their own prob, here restricted to chosen
        // experts since w_e multiplies only chosen routes in the forward sum).
        let mut dlogits_r = Tensor::zeros(vec![tokens, n_routed.max(1)]);
        for e in 1..=n_routed {
            let ei = e - 1;
            if self.rows_cache[ei].is_empty() { continue; }
            let y = &self.expert_out[ei];
            // g_e per row and the weighted dx contribution (dy scaled by w_e).
            let mut gvals: Vec<f32> = Vec::with_capacity(self.rows_cache[ei].len());
            let mut sub_dy = Tensor::zeros(vec![self.rows_cache[ei].len(), d]);
            for (k, &t) in self.rows_cache[ei].iter().enumerate() {
                let w = self.weight_cache[t][self.pick_cache[t].iter().position(|&p| p == ei).unwrap()];
                let dyrow = dy.row(t);
                let yrow = y.row(k);
                let mut g = 0.0f32;
                for j in 0..d { g += dyrow[j] * yrow[j]; }
                gvals.push(g);
                let sdrow = sub_dy.row_mut(k);
                for j in 0..d { sdrow[j] = w * dyrow[j]; }
            }
            let dx_sub = self.experts[e].backward(&sub_dy);
            for (k, &t) in self.rows_cache[ei].iter().enumerate() {
                let w = self.weight_cache[t][self.pick_cache[t].iter().position(|&p| p == ei).unwrap()];
                let drow = dx.row_mut(t);
                let srow = dx_sub.row(k);
                for j in 0..d { drow[j] += srow[j]; }
                // dlogit for this expert: w_e*(g_e - sum_k w_k g_k). The sum term needs the
                // other chosen experts of this token; fill it below once all g are known.
                let _ = (w, gvals[k]);
            }
            // store gvals in a side table keyed by (token, expert) via dlogits_r partials:
            // we reuse dlogits_r to accumulate -w_e*sum later; first pass sets w_e*g_e.
            for (k, &t) in self.rows_cache[ei].iter().enumerate() {
                let w = self.weight_cache[t][self.pick_cache[t].iter().position(|&p| p == ei).unwrap()];
                dlogits_r.data[t * n_routed + ei] = w * gvals[k];
            }
        }
        // Subtract w_e * (sum_k w_k g_k) and the unchosen-prob term: the softmax Jacobian
        // over ALL routed experts is dlogit_e = p_e*(g_e - sum_all p_k g_k) where g_k = 0 for
        // non-chosen k (they contribute nothing to the output) but p_k > 0. Our forward sums
        // only chosen experts with weight p_e, so the exact gradient for chosen e is
        // p_e*(g_e - sum_chosen p_k g_k); for non-chosen e it is -p_e * sum_chosen p_k g_k.
        // Recompute the per-token chosen sum S_t from the stored w*g table.
        for t in 0..tokens {
            let mut s = 0.0f32;
            for &ei in &self.pick_cache[t] { s += dlogits_r.data[t * n_routed + ei]; }
            // probabilities for all routed experts from cached logits
            let lrow = &self.logit_cache.data[t * n_routed..(t + 1) * n_routed];
            let mut mx = f32::NEG_INFINITY;
            for &v in lrow { if v > mx { mx = v; } }
            let mut denom = 0.0f32;
            let mut probs = vec![0.0f32; n_routed];
            for j in 0..n_routed { probs[j] = (lrow[j] - mx).exp(); denom += probs[j]; }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            for e in 0..n_routed {
                let p = probs[e] * inv;
                let is_chosen = self.pick_cache[t].contains(&e);
                let wg = if is_chosen { dlogits_r.data[t * n_routed + e] } else { 0.0 };
                dlogits_r.data[t * n_routed + e] = wg - p * s;
            }
        }
        let d_router = self.router.backward(&dlogits_r);
        dx.add_inplace(&d_router);
        dx
    }

    pub(crate) fn refresh_ternary(&mut self) {
        for e in &mut self.experts { e.refresh_ternary(); }
    }
}

impl Module for Mlp {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        self.up.for_each_param(idx, f);
        if let Some(n) = &mut self.subln { n.for_each_param(idx, f); }
        self.down.for_each_param(idx, f);
    }
}

impl Module for MoeMlp {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        for e in &mut self.experts { e.for_each_param(idx, f); }
        self.router.for_each_param(idx, f);
    }
}

