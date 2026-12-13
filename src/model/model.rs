// split from src/model.rs; see the parent file for the module doc.
use super::*;
use super::block::{Block, TokenMixer, decode_debug_env};
use super::config::{Config};
use super::mlp::{BlockCache};
/// The miniature language model.
#[derive(Clone, Debug)]
pub struct MiniModel {
    pub cfg: Config,
    pub embed: Tensor,
    pub embed_grad: Vec<f32>,
    pub blocks: Vec<Block>,
    pub norm_f: RmsNorm,
    pub head: TernaryLinear,
    /// Extra training-only heads for multi-token prediction (`Config::mtp_heads`):
    /// head `k` predicts the token `k + 2` positions ahead. Empty when off.
    pub mtp_heads: Vec<TernaryLinear>,
    pub(crate) ids_cache: Vec<usize>,
    /// Per-pass backward-cache snapshots for recurrent depth (see `forward`).
    pub(crate) loop_cache_stack: Vec<Vec<BlockCache>>,
    pub(crate) trace_enabled: bool,
    pub(crate) trace: Vec<(String, crate::Tensor)>,
}

impl MiniModel {
    pub fn new(cfg: Config, seed: u64) -> Self {
        cfg.assert_valid();
        let mut rng = Rng::new(seed);
        let mut embed = Tensor::zeros(vec![cfg.vocab, cfg.d_model]);
        let std = 1.0 / (cfg.d_model as f32).sqrt();
        for v in embed.data.iter_mut() {
            *v = rng.normal_with_std(std);
        }
        let vocab = cfg.vocab; let d_model = cfg.d_model;
        let blocks = (0..cfg.n_layers)
            .map(|i| Block::new(&cfg, &mut rng, i))
            .collect();
        let norm_f = RmsNorm::new(cfg.d_model);
        let head = if cfg.tied_embed_head {
            // Tied: the head's latent IS the embedding table. Refresh keeps wq in sync
            // with the (AdamW-updated) embedding; the head grad slot is folded into
            // embed_grad in backward (see MiniModel::backward / head_step).
            TernaryLinear::from_latent(Tensor::from_vec(vec![vocab, d_model], embed.data.clone()))
        } else {
            TernaryLinear::new(cfg.vocab, cfg.d_model, &mut rng)
        };
        let mtp_heads: Vec<TernaryLinear> = (0..cfg.mtp_heads).map(|_| TernaryLinear::new(vocab, d_model, &mut rng)).collect();
        Self {
            cfg,
            embed_grad: vec![0.0; vocab * d_model],
            embed,
            blocks,
            norm_f,
            head,
            mtp_heads,
            ids_cache: Vec::new(),
            loop_cache_stack: Vec::new(),
            trace_enabled: false,
            trace: Vec::new(),
        }
    }

    /// Enable/disable per-layer activation tracing (AGENTS.md §8.1). Off by default: tracing
    /// clones every intermediate tensor and costs memory.
    pub fn set_trace(&mut self, enabled: bool) {
        self.trace_enabled = enabled;
    }

    /// Per-layer statistics captured by the last traced forward pass, in execution order.
    pub fn last_trace(&self) -> &[(String, crate::Tensor)] {
        &self.trace
    }

    /// Route every ternary layer's forward pass through W1.58A8 (`int8` activations).
    ///
    /// This is what makes the HIP kernel reachable from `train-text`: the default training
    /// forward uses f32 activations, so a GPU build would otherwise report a device and never
    /// run a single kernel. Backward is unchanged either way (STE against the cached f32 input).
    pub fn set_a8_forward(&mut self, on: bool) {
        for b in &mut self.blocks {
            b.mlp.up.a8 = on;
            b.mlp.down.a8 = on;
            if let Some(moe) = &mut b.moe {
                for e in &mut moe.experts { e.up.a8 = on; e.down.a8 = on; }
            }
        }
        self.head.a8 = on;
        for h in &mut self.mtp_heads { h.a8 = on; }
    }

    /// Re-quantize every ternary layer. Must be called after each optimizer step.
    pub fn refresh_ternary(&mut self) {
        for b in &mut self.blocks {
            b.refresh_ternary();
        }
        if self.cfg.tied_embed_head {
            // The optimizer updated `embed`; the head projection must follow it.
            self.head.latent.data.copy_from_slice(&self.embed.data);
        }
        self.head.refresh();
        for h in &mut self.mtp_heads { h.refresh(); }
    }

    /// `logits [seq, vocab]` for a token sequence.
    pub fn forward(&mut self, ids: &[usize]) -> Tensor {
        assert!(!ids.is_empty(), "forward: empty sequence");
        let t_len = ids.len();
        let d = self.cfg.d_model;
        self.trace.clear();
        let mut x = Tensor::zeros(vec![t_len, d]);
        for (i, &id) in ids.iter().enumerate() {
            let id = id.min(self.cfg.vocab - 1);
            x.row_mut(i).copy_from_slice(self.embed.row(id));
        }
        if self.trace_enabled {
            self.trace.push(("embed".to_string(), x.clone()));
        }
        // Recurrent depth: the same block stack runs `loops` times. Each block keeps only
        // one set of backward caches, so with loops > 1 the per-pass caches are stacked
        // here and restored (in reverse) by the backward passes. `loops == 1` keeps the
        // historical single stack, bit-identical and cache-free.
        self.loop_cache_stack.clear();
        for pass in 0..self.cfg.loops {
            for (i, b) in self.blocks.iter_mut().enumerate() {
                x = b.forward(&x);
                if self.trace_enabled {
                    self.trace.push((format!("block{i}.out"), x.clone()));
                }
            }
            if self.cfg.loops > 1 && pass + 1 < self.cfg.loops {
                self.loop_cache_stack.push(self.blocks.iter().map(|b| b.cache_snapshot()).collect());
            }
        }
        let x = self.norm_f.forward(&x);
        if self.trace_enabled {
            self.trace.push(("norm_f".to_string(), x.clone()));
        }
        let logits = {
            let _p = crate::profile::scope(crate::profile::Part::HeadFwd);
            self.head.forward(&x)
        };
        if self.trace_enabled {
            self.trace.push(("logits".to_string(), logits.clone()));
        }
        self.ids_cache = ids.to_vec();
        logits
    }

    /// Hidden states that feed the head (everything except the vocabulary projection).
    /// (Loop-stack rule is the caller's; see `forward`.)
    ///
    /// Used by the fused device head: the projection, the softmax loss and both of its
    /// gradients then run on the GPU in one exchange. The computation is the same as in
    /// [`MiniModel::forward`] up to `norm_f`.
    pub fn forward_hidden(&mut self, ids: &[usize]) -> Tensor {
        assert!(!ids.is_empty(), "forward_hidden: empty sequence");
        let t_len = ids.len();
        let d = self.cfg.d_model;
        self.trace.clear();
        let mut x = Tensor::zeros(vec![t_len, d]);
        for (i, &id) in ids.iter().enumerate() {
            let id = id.min(self.cfg.vocab - 1);
            x.row_mut(i).copy_from_slice(self.embed.row(id));
        }
        self.loop_cache_stack.clear();
        for pass in 0..self.cfg.loops {
            for b in self.blocks.iter_mut() {
                x = b.forward(&x);
            }
            if self.cfg.loops > 1 && pass + 1 < self.cfg.loops {
                self.loop_cache_stack.push(self.blocks.iter().map(|b| b.cache_snapshot()).collect());
            }
        }
        let x = self.norm_f.forward(&x);
        self.ids_cache = ids.to_vec();
        x
    }

    /// Backward through everything except the head, starting from `dx` at the head input.
    pub fn backward_hidden(&mut self, dx: &Tensor) {
        let d = self.cfg.d_model;
        let mut dx = self.norm_f.backward(dx);
        for pass in (0..self.cfg.loops).rev() {
            if pass < self.loop_cache_stack.len() {
                let snaps = self.loop_cache_stack[pass].clone();
                for (b, s) in self.blocks.iter_mut().zip(snaps) { b.cache_restore(s); }
            }
            for b in self.blocks.iter_mut().rev() {
                dx = b.backward(&dx);
            }
        }
        for (i, &id) in self.ids_cache.iter().enumerate() {
            let id = id.min(self.cfg.vocab - 1);
            let row = dx.row(i);
            for j in 0..d {
                self.embed_grad[id * d + j] += row[j];
            }
        }
    }

    /// MTP auxiliary step (host path): run the trunk once, then for each extra head
    /// compute cross-entropy against the targets shifted by its offset (+2, +3) and
    /// backpropagate `weight * loss` through the trunk. Accumulates into the same
    /// gradient buffers as the main step. Returns the weighted auxiliary loss.
    pub fn mtp_aux_step(&mut self, ids: &[usize], targets_shifted_base: &[usize], weight: f32) -> f32 {
        if self.mtp_heads.is_empty() || weight <= 0.0 { return 0.0; }
        // targets_shifted_base[t] is the token at t+1 (the main target). Head k needs
        // the token at t+1+k+1: read it from the input stream tail (targets of the
        // main loss already are the shifted stream, so head k uses targets[t+k]).
        let tokens = ids.len();
        let x = self.forward_hidden(ids);
        let mut total = 0.0f32;
        for k in 0..self.mtp_heads.len() {
            let offset = k + 1; // head 0 -> +2 relative to the input token (target index +1)
            let mut tg: Vec<usize> = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let src = targets_shifted_base.get(t + offset).copied().unwrap_or(tokens.saturating_sub(1).min(targets_shifted_base.len().saturating_sub(1)));
                tg.push(src);
            }
            let logits = {
                let h = &mut self.mtp_heads[k];
                h.forward(&x)
            };
            let (loss_k, dlog) = crate::nn::loss::cross_entropy(&logits, &tg);
            let dx = {
                let h = &mut self.mtp_heads[k];
                let dx = h.backward(&dlog);
                for v in h.grad.iter_mut() { *v *= weight; }
                dx
            };
            // Scale trunk gradient by the aux weight before it enters the shared buffers.
            let mut dxs = dx.clone();
            dxs.scale(weight);
            self.backward_hidden(&dxs);
            total += weight * loss_k;
        }
        total
    }

    /// One row forward + loss + backward with the head fused on the device.
    ///
    /// Returns the mean loss, or `None` when there is no device or the head is too small to
    /// pay for the transfer — the caller then takes the ordinary CPU path.
    pub fn head_step(&mut self, ids: &[usize], targets: &[u32]) -> Option<f32> {
        #[cfg(feature = "hip")]
        {
            if targets.len() != ids.len()
                || ids.len() * self.cfg.vocab * self.cfg.d_model
                    < crate::backend::dispatch::head_min_mac()
            {
                return None;
            }
            let x = self.forward_hidden(ids);
            let (loss, dx, dw) = crate::backend::hip::try_head_step(&self.head.wq, &x, targets)?;
            if self.cfg.tied_embed_head {
                for (dst, src) in self.embed_grad.iter_mut().zip(&dw.data) {
                    *dst += *src;
                }
            } else {
                for (dst, src) in self.head.grad.iter_mut().zip(&dw.data) {
                    *dst += *src;
                }
            }
            self.backward_hidden(&dx);
            Some(loss)
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = (ids, targets);
            None
        }
    }

    /// Validation loss with the head fused on the device (no gradients).
    ///
    /// Returns `None` when there is no device or the head is too small; the caller then falls
    /// back to the ordinary forward + `cross_entropy`.
    pub fn head_loss(&mut self, ids: &[usize], targets: &[u32]) -> Option<f32> {
        #[cfg(feature = "hip")]
        {
            if targets.len() != ids.len()
                || ids.len() * self.cfg.vocab * self.cfg.d_model
                    < crate::backend::dispatch::head_min_mac()
            {
                return None;
            }
            let x = self.forward_hidden(ids);
            crate::backend::hip::try_head_loss(&self.head.wq, &x, targets)
        }
        #[cfg(not(feature = "hip"))]
        {
            let _ = (ids, targets);
            None
        }
    }

    /// One training row step with chunked cross-entropy (`--chunk-ce`): hidden states are
    /// computed once, then the head forward, loss and both gradients run in token chunks
    /// of `chunk` rows, so the `[tokens, vocab]` logits tensor is never materialized.
    /// Mathematically identical to forward + cross_entropy + backward (same per-row
    /// softmax and 1/tokens scaling); only the peak memory differs. Returns the mean loss.
    pub fn chunked_ce_step(&mut self, ids: &[usize], targets: &[usize], chunk: usize) -> f32 {
        assert_eq!(ids.len(), targets.len(), "chunked_ce_step: len mismatch");
        let tokens = ids.len();
        let vocab = self.cfg.vocab;
        let chunk = chunk.max(1);
        let x = self.forward_hidden(ids);
        let mut loss_acc = 0.0f32;
        let mut dx = Tensor::zeros(vec![tokens, self.cfg.d_model]);
        let mut start = 0usize;
        while start < tokens {
            let end = (start + chunk).min(tokens);
            let rows = end - start;
            let xc = Tensor::from_vec(vec![rows, self.cfg.d_model],
                x.data[start * self.cfg.d_model..end * self.cfg.d_model].to_vec());
            // head forward on this chunk, then chunked CE
            let mut xc = xc;
            let logits = self.head.forward(&xc);
            let _ = &mut xc;
            let (loss_c, dlog) = crate::nn::loss::cross_entropy_chunk(
                &logits.data, vocab, &targets[start..end], tokens);
            loss_acc += loss_c;
            let dlog_t = Tensor::from_vec(vec![rows, vocab], dlog);
            let dxc = self.head.backward(&dlog_t);
            dx.data[start * self.cfg.d_model..end * self.cfg.d_model]
                .copy_from_slice(&dxc.data);
            start = end;
        }
        if self.cfg.tied_embed_head {
            for (dst, src) in self.embed_grad.iter_mut().zip(&self.head.grad) { *dst += *src; }
            for v in self.head.grad.iter_mut() { *v = 0.0; }
        }
        self.backward_hidden(&dx);
        loss_acc
    }

    /// Backward from `dlogits`; accumulates into every parameter gradient buffer.
    pub fn backward(&mut self, dlogits: &Tensor) {
        let d = self.cfg.d_model;
        let mut dx = {
            let _p = crate::profile::scope(crate::profile::Part::HeadBwd);
            self.head.backward(dlogits)
        };
        if self.cfg.tied_embed_head {
            // The head's latent is the embedding table: its gradient belongs there.
            for (dst, src) in self.embed_grad.iter_mut().zip(&self.head.grad) {
                *dst += *src;
            }
            for v in self.head.grad.iter_mut() { *v = 0.0; }
        }
        dx = self.norm_f.backward(&dx);
        for pass in (0..self.cfg.loops).rev() {
            if pass < self.loop_cache_stack.len() {
                let snaps = self.loop_cache_stack[pass].clone();
                for (b, s) in self.blocks.iter_mut().zip(snaps) { b.cache_restore(s); }
            }
            for b in self.blocks.iter_mut().rev() {
                dx = b.backward(&dx);
            }
        }
        for (i, &id) in self.ids_cache.iter().enumerate() {
            let id = id.min(self.cfg.vocab - 1);
            let row = dx.row(i);
            for j in 0..d {
                self.embed_grad[id * d + j] += row[j];
            }
        }
    }

    // ------------------------------------------------------------ inference (§2.1, §2.3)

    /// Reset the per-block input window (start of a new sequence).
    pub fn reset_state(&mut self) {
        for b in &mut self.blocks {
            b.mixer.reset_state();
        }
        #[cfg(feature = "hip")]
        crate::backend::hip::invalidate_decode();
    }

    /// Snapshot of every block's input window (`fixed size`, independent of history length).
    pub fn snapshot_state(&self) -> Vec<Vec<f32>> {
        self.blocks
            .iter()
            .map(|b| b.mixer.snapshot_state())
            .collect()
    }

    pub fn restore_state(&mut self, state: &[Vec<f32>]) {
        assert_eq!(state.len(), self.blocks.len(), "restore_state: block count");
        for (b, s) in self.blocks.iter_mut().zip(state) {
            b.mixer.restore_state(s);
        }
        #[cfg(feature = "hip")]
        crate::backend::hip::invalidate_decode();
    }

    /// Continue from the persistent state: `logits [t, vocab]`, advancing the state by `ids`.
    pub fn forward_continue(&mut self, ids: &[usize]) -> Tensor {
        assert!(!ids.is_empty(), "forward_continue: empty sequence");
        let d = self.cfg.d_model;
        let t_len = ids.len();
        let mut x = Tensor::zeros(vec![t_len, d]);
        for (i, &id) in ids.iter().enumerate() {
            let id = id.min(self.cfg.vocab - 1);
            x.row_mut(i).copy_from_slice(self.embed.row(id));
        }
        // Inference loops (recurrent depth): pass 0 consumes the token and advances
        // every mixer history exactly once. Later passes re-run the stack on the
        // same rows WITHOUT advancing history again (`forward(.., false)` = training
        // forward, which reads no stored history). Re-running `forward_stateful`
        // per pass would push the same token through the window `loops` times and
        // corrupt the state relative to the training semantics.
        for pass in 0..self.cfg.loops.max(1) {
            for b in &mut self.blocks {
                x = b.forward_from_state_inner(&x, pass == 0);
            }
        }
        let x = self.norm_f.forward(&x);
        if self.head.a8 {
            self.head.forward_quantized(&x)
        } else {
            self.head.forward(&x)
        }
    }

    /// Single-token step: `logits [1, vocab]` for the token that follows `token`.
    pub fn forward_step(&mut self, token: usize) -> Tensor {
        self.forward_continue(&[token])
    }

    /// Debug A/B (`AAIE_DECODE_DEBUG=1`): same state, same token, CPU logits vs fused-GPU
    /// logits. The CPU path runs first and advances the CPU history; the GPU ring is seeded
    /// from that advanced history, so a small diff means both paths agree up to the step
    /// offset. Used only to localize a decode bug; not part of the chat path.
    #[cfg(feature = "hip")]
    pub fn debug_cmp_step(&mut self, token: usize) -> Option<f32> {
        let cpu = self.forward_step(token);
        let gpu = self.forward_step_fused(token)?;
        let mut m = 0.0f32;
        for (a, b) in cpu.data.iter().zip(gpu.data.iter()) {
            m = m.max((a - b).abs());
        }
        Some(m)
    }

    /// Fused single-token decode on the device (`AAIE_GPU_FORCE=1`): the 8 blocks run as 8
    /// non-synchronizing GPU calls chained by device pointers; only the head GEMM synchronizes.
    /// Returns `None` when any block cannot run fused (caller then uses `forward_step`, whose
    /// CPU history has NOT advanced — the two paths must not be mixed inside one sequence).
    /// `AAIE_GPU_FORCE=1`, read once (decode sets it before generation starts).
    #[cfg(feature = "hip")]
    pub(crate) fn gpu_forced() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("AAIE_GPU_FORCE").ok().as_deref() == Some("1"))
    }

    pub fn forward_step_fused(&mut self, token: usize) -> Option<Tensor> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = token;
            return None;
        }
        #[cfg(feature = "hip")]
        {
            return self.forward_step_fused_hip(token);
        }
    }

    #[cfg(feature = "hip")]
    pub(crate) fn forward_step_fused_hip(&mut self, token: usize) -> Option<Tensor> {
        if !Self::gpu_forced() {
            return None;
        }
        if !Self::gpu_forced() {
            return None;
        }
        let d = self.cfg.d_model;
        let id = token.min(self.cfg.vocab - 1);
        let x_row = self.embed.row(id);
        let mut dev_in: Option<crate::backend::hip::HipDevicePtr> = None;
        let mut last_dev: Option<crate::backend::hip::HipDevicePtr> = None;
        for (bi, b) in self.blocks.iter_mut().enumerate() {
            let out_dev = match b.forward_step_gpu(x_row, dev_in) { Some(v) => v, None => { if decode_debug_env() { eprintln!("fused: block {bi} None tap_gate={} a8up={} a8down={} subln={}", match &b.mixer { TokenMixer::Conv(m) => m.cfg.tap_gate, _ => true }, b.mlp.up.a8, b.mlp.down.a8, b.mlp.subln.is_some()); } return None; } };
            dev_in = Some(out_dev);
            last_dev = Some(out_dev);
        }
        let _ = last_dev?;
        // Final norm + quantized head on the device: only the logits row comes back, so the
        // whole token costs one stream sync after all kernels.
        let x_dev = dev_in.unwrap();
        if self.head.a8 {
            let wq = &self.head.wq;
            if let Some(lg) = crate::backend::hip::try_decode_head_logits(
                x_dev,
                &self.norm_f.w.data,
                self.norm_f.eps,
                &wq.codes,
                wq.rows,
                wq.cols,
                wq.effective_scale(),
            ) {
                return Some(lg);
            }
        }
        let mut h = Tensor::zeros(vec![1, d]);
        if !crate::backend::hip::copy_row_to_host(x_dev, &mut h.data) {
            if decode_debug_env() { eprintln!("fused: copy_row None"); }
            return None;
        }
        if !crate::backend::hip::stream_sync() {
            if decode_debug_env() { eprintln!("fused: sync None"); }
            return None;
        }
        let x = self.norm_f.forward(&h);
        if self.head.a8 {
            Some(self.head.forward_quantized(&x))
        } else {
            Some(self.head.forward(&x))
        }
    }

    /// Greedy generation (stateful, one token at a time). Returns prompt + generated tokens.
    pub fn generate_greedy(&mut self, prompt: &[usize], max_new: usize) -> Vec<usize> {
        assert!(!prompt.is_empty(), "generate_greedy: empty prompt");
        self.reset_state();
        let logits = self.forward_continue(prompt);
        let mut last = argmax_row(&logits, logits.rows() - 1);
        let mut out = prompt.to_vec();
        for _ in 0..max_new {
            out.push(last);
            let lg = self.forward_step(last);
            last = argmax_row(&lg, 0);
        }
        out
    }

    /// Gradient of the embedding table, viewed as `[vocab, d_model]`.
    pub fn embed_grad_tensor(&self) -> Tensor {
        Tensor::from_vec(
            vec![self.cfg.vocab, self.cfg.d_model],
            self.embed_grad.clone(),
        )
    }

    /// Fraction of ternary weights that quantization mapped to exactly zero, per layer.
    pub fn ternary_sparsity(&self) -> Vec<(String, f32)> {
        let mut out = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            out.push((format!("block{i}.mlp.up"), b.mlp.up.sparsity()));
            out.push((format!("block{i}.mlp.down"), b.mlp.down.sparsity()));
        }
        out.push(("head".to_string(), self.head.sparsity()));
        out
    }
}

/// Index of the largest value in row `row` of `t`.
pub fn argmax_row(t: &Tensor, row: usize) -> usize {
    assert!(row < t.rows(), "argmax_row: row out of range");
    let r = t.row(row);
    let mut best = 0usize;
    for (i, &v) in r.iter().enumerate() {
        if v > r[best] {
            best = i;
        }
    }
    best
}

impl Module for MiniModel {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        f(*idx, &mut self.embed, &mut self.embed_grad);
        *idx += 1;
        for b in &mut self.blocks {
            b.for_each_param(idx, f);
        }
        self.norm_f.for_each_param(idx, f);
        self.head.for_each_param(idx, f);
        for h in &mut self.mtp_heads { h.for_each_param(idx, f); }
    }
}

