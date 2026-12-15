// split from src/model.rs; see the parent file for the module doc.
use super::*;
use super::config::{Config, MixerKind};
use super::mlp::{BlockCache, MixerCache, Mlp, MoeCache, MoeMlp};
/// Token mixer of a block: convolution or window memory.
#[derive(Clone, Debug)]
pub enum TokenMixer {
    Conv(CausalConvMixer),
    Memory(WindowMemory),
}

impl TokenMixer {
    pub(crate) fn forward(&mut self, x: &Tensor) -> Tensor {
        match self {
            TokenMixer::Conv(m) => m.forward(x),
            TokenMixer::Memory(m) => m.forward(x),
        }
    }

    pub(crate) fn forward_stateful(&mut self, x: &Tensor) -> Tensor {
        match self {
            TokenMixer::Conv(m) => m.forward_stateful(x),
            TokenMixer::Memory(m) => m.forward_stateful(x),
        }
    }

    pub(crate) fn backward(&mut self, dy: &Tensor) -> Tensor {
        match self {
            TokenMixer::Conv(m) => m.backward(dy),
            TokenMixer::Memory(m) => m.backward(dy),
        }
    }

    pub(crate) fn reset_state(&mut self) {
        match self {
            TokenMixer::Conv(m) => m.reset_state(),
            TokenMixer::Memory(m) => m.reset_state(),
        }
    }

    pub(crate) fn snapshot_state(&self) -> Vec<f32> {
        match self {
            TokenMixer::Conv(m) => m.snapshot_state(),
            TokenMixer::Memory(m) => m.snapshot_state(),
        }
    }

    pub(crate) fn restore_state(&mut self, state: &[f32]) {
        match self {
            TokenMixer::Conv(m) => m.restore_state(state),
            TokenMixer::Memory(m) => m.restore_state(state),
        }
    }
}

impl Module for TokenMixer {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        match self {
            TokenMixer::Conv(m) => m.for_each_param(idx, f),
            TokenMixer::Memory(m) => m.for_each_param(idx, f),
        }
    }
}

/// One residual block: token mixer + ternary MLP, pre-normalised.
#[derive(Clone, Debug)]
pub struct Block {
    /// µP residual-branch multiplier (`1/sqrt(2*n_layers)` when `Config::mup`, else 1.0).
    /// Applied to the mixer and MLP branch outputs in the CPU forward path; the fused GPU
    /// block path is skipped when it differs from 1.0 (see Block::gpu_weights callers).
    pub mup_scale: f32,
    pub norm1: RmsNorm,
    pub mixer: TokenMixer,
    pub norm2: RmsNorm,
    pub mlp: Mlp,
    /// Optional MoE MLP replacing `mlp` when `Config::moe_experts > 0`. Exactly one of
    /// the two is active; `mlp` stays as the dense fallback shape holder (unused when
    /// MoE is on, so its parameters are excluded from traversal then).
    pub moe: Option<Box<MoeMlp>>,
    /// Peri-LN output norms (`--peri-ln`): norm on the mixer branch output and on the
    /// MLP branch output, each before the residual add. `None` when off.
    pub norm_mix_out: Option<Box<RmsNorm>>,
    pub norm_mlp_out: Option<Box<RmsNorm>>,
    pub peri_ln: bool,
    /// Position in the model; also the device slot of the fused block path (activations stay
    /// resident in that slot between its forward and backward calls).
    #[cfg_attr(not(feature = "hip"), allow(dead_code))]
    pub(crate) slot: usize,
}

impl Block {
    pub(crate) fn new(cfg: &Config, rng: &mut Rng, slot: usize) -> Self {
        let mixer = match cfg.kind {
            MixerKind::Conv => TokenMixer::Conv(CausalConvMixer::new(cfg.mixer_for(slot), rng)),
            MixerKind::Memory => TokenMixer::Memory(WindowMemory::new(cfg.memory(), rng)),
        };
        let mup_scale = if cfg.mup { 1.0 / (2.0 * cfg.n_layers.max(1) as f32).sqrt() } else { 1.0 };
        // MoE replaces the dense MLP in traversal too (see Block::for_each_param routing
        // below): when on, `mlp` is still constructed for shape consistency but excluded
        // from the parameter walk. Construction order is mixer -> norms -> dense MLP ->
        // MoE experts, so the RNG stream differs from a dense run (expected: new arch).
        let moe = if cfg.moe_experts > 0 {
            Some(Box::new(MoeMlp::new(cfg.d_model, cfg.d_ff, cfg.moe_experts, cfg.moe_topk, cfg.subln, cfg.act, rng)))
        } else { None };
        Self {
            mup_scale,
            norm1: RmsNorm::new(cfg.d_model),
            mixer,
            norm2: RmsNorm::new(cfg.d_model),
            mlp: Mlp::new(cfg.d_model, cfg.d_ff, cfg.subln, cfg.act, rng),
            moe,
            norm_mix_out: cfg.peri_ln.then(|| Box::new(RmsNorm::new(cfg.d_model))),
            norm_mlp_out: cfg.peri_ln.then(|| Box::new(RmsNorm::new(cfg.d_model))),
            peri_ln: cfg.peri_ln,
            slot,
        }
    }

    /// Device weights of this block, when it is the plain convolution mixer the fused kernels
    /// support (no tap gate, both MLP layers in A8 mode). `None` means the CPU path.
    #[cfg(feature = "hip")]
    pub fn gpu_weights(&self) -> Option<crate::backend::hip::BlockWeights<'_>> {
        {
            let m = match &self.mixer {
                // Pooled far memory has no device kernels yet: fall back to CPU honestly.
                TokenMixer::Conv(m) if m.cfg.pool_levels == 0 => m,
                _ => return None,
            };
            if !self.mlp.up.a8 || !self.mlp.down.a8 || self.mlp.subln.is_some() || self.mlp.act != ActKind::Silu || self.mup_scale != 1.0 {
                return None;
            }
            // MoE and Peri-LN have no device kernels in the fused block: honest CPU fallback.
            if self.moe.is_some() || self.peri_ln || self.norm_mix_out.is_some() || self.norm_mlp_out.is_some() {
                return None;
            }
            Some(crate::backend::hip::BlockWeights {
                tap_gate: m.cfg.tap_gate,
                sel_w: if m.cfg.tap_gate { Some(&m.sel_w.data) } else { None },
                up_codes_dev: None,
                down_codes_dev: None,
                up_down_codes_dev: None,
                dense_dev: None,
                up_scale_dev: None,
                down_scale_dev: None,
                up_scale: self.mlp.up.wq.effective_scale(),
                down_scale: self.mlp.down.wq.effective_scale(),
                n1_w: &self.norm1.w.data,
                eps: self.norm1.eps,
                gate_w: &m.gate_w.data,
                val_w: &m.val_w.data,
                gain: &m.gain.data,
                n2_w: &self.norm2.w.data,
                up_codes: &self.mlp.up.wq.codes,
                down_codes: &self.mlp.down.wq.codes,
            })
        }
    }

    #[cfg(not(feature = "hip"))]
    pub fn gpu_weights(&self) -> Option<()> {
        let _ = self;
        None
    }

    /// Tap offsets as `i32`, for the device mixer kernels.
    pub fn gpu_offs(&self) -> Option<[i32; crate::mixer::TAPS]> {
        match &self.mixer {
            TokenMixer::Conv(m) => Some(m.cfg.offsets().map(|o| o as i32)),
            TokenMixer::Memory(_) => None,
        }
    }

    pub(crate) fn forward(&mut self, x: &Tensor) -> Tensor {
        #[cfg(feature = "hip")]
        {
            let tokens = x.rows();
            let mac = tokens * self.mlp.up.wq.rows * (self.norm1.w.numel().max(1));
            if mac >= crate::backend::dispatch::block_min_mac() {
                let offs = self.gpu_offs();
            if let (Some(w), Some(offs)) = (self.gpu_weights(), offs) {
                    if let Some(out) = crate::backend::hip::try_block_forward(
                        self.slot,
                        x,
                        &w,
                        &offs,
                        self.mlp.up.wq.rows,
                    ) {
                        return out;
                    }
                }
            }
        }
        let a = {
            let _p = crate::profile::scope(crate::profile::Part::NormFwd);
            self.norm1.forward(x)
        };
        let m = {
            let _p = crate::profile::scope(crate::profile::Part::MixerFwd);
            self.mixer.forward(&a)
        };
        // Peri-LN: bound the mixer branch before it enters the residual stream.
        let m = match &mut self.norm_mix_out { Some(n) => n.forward(&m), None => m };
        let h = if self.mup_scale == 1.0 { x.add(&m) } else { let mut ms = m.clone(); ms.scale(self.mup_scale); x.add(&ms) };
        let n2 = {
            let _p = crate::profile::scope(crate::profile::Part::NormFwd);
            self.norm2.forward(&h)
        };
        let f = {
            let _p = crate::profile::scope(crate::profile::Part::MlpFwd);
            match &mut self.moe { Some(moe) => moe.forward(&n2), None => self.mlp.forward(&n2) }
        };
        let f = match &mut self.norm_mlp_out { Some(n) => n.forward(&f), None => f };
        if self.mup_scale == 1.0 { h.add(&f) } else { let mut fs = f.clone(); fs.scale(self.mup_scale); h.add(&fs) }
    }

    /// One fused GPU step for a single token (`AAIE_GPU_FORCE=1` decode). `dev_in` is the
    /// previous block's device output row; the mixer history ring on the device advances by
    /// itself. Returns this block's device output row. `None` -> caller uses the CPU path.
    #[cfg(feature = "hip")]
    pub fn forward_step_gpu(
        &mut self,
        x_row: &[f32],
        dev_in: Option<crate::backend::hip::HipDevicePtr>,
    ) -> Option<crate::backend::hip::HipDevicePtr> {
        let seeded = crate::backend::hip::is_decode_seeded(self.slot);
        let (window, hist) = match &self.mixer {
            TokenMixer::Conv(m) if !m.cfg.tap_gate => (
                m.cfg.window_len(),
                if seeded { Vec::new() } else { m.snapshot_state() },
            ),
            _ => return None,
        };
        if decode_debug_env() {
            eprintln!("step_gpu: try slot={} window={window} hist_len={} gw={} go={}", self.slot, hist.len(), self.gpu_weights().is_some(), self.gpu_offs().is_some());
        }
        let w = self.gpu_weights()?;
        let offs = self.gpu_offs()?;
        let r = crate::backend::hip::try_block_forward_step(
            self.slot,
            x_row,
            dev_in,
            &w,
            &offs,
            self.mlp.up.wq.rows,
            window,
            if seeded { None } else { Some(&hist) },
        );
        if decode_debug_env() { eprintln!("step_gpu: slot={} -> {:?}", self.slot, r.map(|v| v as usize)); }
        r
    }

    /// Inference forward: continue from the mixer's stored input window.
    ///
    /// The MLP runs through the W1.58A8 (int8 activation) path: it is the production inference
    /// path and reaches the HIP GEMM. The f32 path is used only when the layer was explicitly
    /// trained without A8 (`a8 == false`); the two paths are not bit-identical, so the choice
    /// follows the flag the weights were trained with.
    /// Extra recurrent-depth passes at inference: same token row, mixer history must
    /// NOT advance again (the token was already consumed by pass 0). The training
    /// forward with `loops > 1` re-runs the whole stack on the filtered sequence;
    /// the stateful equivalent is: pass 0 consumes the token (advances history),
    /// later passes re-run blocks 1..end on the already-filtered rows. Only the
    /// first block's output feeds the next pass's first block in training semantics,
    /// but here each block's output row is final for that pass — so for `loops > 1`
    /// the correct stateful form is: run pass 0 statefully (history advances once),
    /// then for passes 1.. run the stack with the *training* (non-stateful) forward
    /// on the current rows, which reads no history. That is exactly what
    /// `forward_continue` does via `forward_from_state_inner(.., false)`.
    pub(crate) fn forward_from_state_inner(&mut self, x: &Tensor, advance_state: bool) -> Tensor {
        let a = self.norm1.forward(x);
        let m = if advance_state {
            self.mixer.forward_stateful(&a)
        } else {
            self.mixer.forward(&a)
        };
        let m = match &mut self.norm_mix_out { Some(n) => n.forward(&m), None => m };
        let h = if self.mup_scale == 1.0 { x.add(&m) } else { let mut ms = m.clone(); ms.scale(self.mup_scale); x.add(&ms) };
        let n2 = self.norm2.forward(&h);
        // MoE at inference: freeze the loss-free balance bias (see `MoeMlp::balance_enabled`).
        if let Some(moe) = &mut self.moe { moe.balance_enabled = false; }
        let f = match &mut self.moe {
            Some(moe) => moe.forward(&n2),
            None if self.mlp.up.a8 => self.mlp.forward_quantized(&n2),
            None => self.mlp.forward(&n2),
        };
        if let Some(moe) = &mut self.moe { moe.balance_enabled = true; }
        let f = match &mut self.norm_mlp_out { Some(n) => n.forward(&f), None => f };
        if self.mup_scale == 1.0 { h.add(&f) } else { let mut fs = f.clone(); fs.scale(self.mup_scale); h.add(&fs) }
    }

    pub(crate) fn backward(&mut self, dx: &Tensor) -> Tensor {
        #[cfg(feature = "hip")]
        {
            let tokens = dx.rows();
            let mac = tokens * self.mlp.up.wq.rows * (self.norm1.w.numel().max(1));
            if mac >= crate::backend::dispatch::block_min_mac() {
                if let (Some(w), Some(offs)) = (self.gpu_weights(), self.gpu_offs()) {
                    if let Some(g) = crate::backend::hip::try_block_backward(
                        self.slot,
                        dx,
                        &w,
                        &offs,
                        self.mlp.up.wq.rows,
                    ) {
                        let add_into = |dst: &mut [f32], src: &[f32]| {
                            for (d, s) in dst.iter_mut().zip(src) {
                                *d += *s;
                            }
                        };
                        add_into(&mut self.norm1.w_grad, &g.n1_dw);
                        add_into(&mut self.norm2.w_grad, &g.n2_dw);
                        add_into(&mut self.mlp.up.grad, &g.up_dw);
                        add_into(&mut self.mlp.down.grad, &g.down_dw);
                        if let TokenMixer::Conv(m) = &mut self.mixer {
                            add_into(&mut m.gate_grad, &g.gate_dw);
                            add_into(&mut m.val_grad, &g.val_dw);
                            add_into(&mut m.gain_grad, &g.gain_dw);
                            if m.cfg.tap_gate { add_into(&mut m.sel_grad, &g.sel_dw); }
                        }
                        return g.dx;
                    }
                }
            }
        }
        // f-branch and m-branch both receive `dx` from the residual. With µP the branch
        // outputs enter the residual scaled, so their gradients scale by the same factor.
        let dxb = if self.mup_scale == 1.0 { dx.clone() } else { let mut v = dx.clone(); v.scale(self.mup_scale); v };
        // Peri-LN on the MLP branch output sits between the residual and the MLP.
        let dx_b = match &mut self.norm_mlp_out { Some(n) => n.backward(&dxb), None => dxb };
        let d_f = {
            let _p = crate::profile::scope(crate::profile::Part::MlpBwd);
            match &mut self.moe { Some(moe) => moe.backward(&dx_b), None => self.mlp.backward(&dx_b) }
        };
        let d_n2 = {
            let _p = crate::profile::scope(crate::profile::Part::NormBwd);
            self.norm2.backward(&d_f)
        };
        let mut dh = dx.add(&d_n2);
        // Peri-LN on the mixer branch output: dh flows through it before the mixer.
        let dh_b = match &mut self.norm_mix_out { Some(n) => n.backward(&if self.mup_scale == 1.0 { dh.clone() } else { let mut v = dh.clone(); v.scale(self.mup_scale); v }), None => if self.mup_scale == 1.0 { dh.clone() } else { let mut v = dh.clone(); v.scale(self.mup_scale); v } };

        let d_mixer = {
            let _p = crate::profile::scope(crate::profile::Part::MixerBwd);
            // The mixer output feeds h = x + mixer(...), and dh is dL/dh (dx plus the MLP
            // branch's contribution through norm2). Feeding plain dx here dropped the MLP
            // branch's gradient from the mixer path of every block.
            self.mixer.backward(&dh_b)
        };
        let d_a = {
            let _p = crate::profile::scope(crate::profile::Part::NormBwd);
            self.norm1.backward(&d_mixer)
        };
        dh.add_inplace(&d_a);
        dh
    }

    pub(crate) fn refresh_ternary(&mut self) {
        self.mlp.refresh_ternary();
        if let Some(moe) = &mut self.moe { moe.refresh_ternary(); }
    }

    pub(crate) fn cache_snapshot(&self) -> BlockCache {
        let mixer = match &self.mixer {
            TokenMixer::Conv(m) => MixerCache::Conv(m.cache_snapshot()),
            TokenMixer::Memory(m) => MixerCache::Memory(m.cache_snapshot()),
        };
        BlockCache {
            norm1: self.norm1.cache_snapshot(),
            mixer,
            norm_mix_out: self.norm_mix_out.as_ref().map(|n| n.cache_snapshot()),
            norm2: self.norm2.cache_snapshot(),
            mlp: if self.moe.is_none() { Some(self.mlp.cache_snapshot()) } else { None },
            moe: self.moe.as_ref().map(|m| MoeCache {
                experts: m.experts.iter().map(|e| e.cache_snapshot()).collect(),
                router_x: m.router.cache_snapshot(),
                pick: m.pick_cache.clone(),
                weight: m.weight_cache.clone(),
                logit: m.logit_cache.clone(),
                rows: m.rows_cache.clone(),
                expert_out: m.expert_out.clone(),
            }),
            norm_mlp_out: self.norm_mlp_out.as_ref().map(|n| n.cache_snapshot()),
        }
    }

    pub(crate) fn cache_restore(&mut self, s: BlockCache) {
        self.norm1.cache_restore(s.norm1.0, s.norm1.1);
        match (&mut self.mixer, s.mixer) {
            (TokenMixer::Conv(m), MixerCache::Conv(c)) => m.cache_restore(c),
            (TokenMixer::Memory(m), MixerCache::Memory(c)) => m.cache_restore(c),
            _ => unreachable!("mixer cache kind mismatch"),
        }
        if let (Some(n), Some(r)) = (&mut self.norm_mix_out, s.norm_mix_out) { n.cache_restore(r.0, r.1); }
        self.norm2.cache_restore(s.norm2.0, s.norm2.1);
        if let Some(c) = s.mlp { self.mlp.cache_restore(c); }
        if let (Some(m), Some(c)) = (&mut self.moe, s.moe) {
            for (e, ec) in m.experts.iter_mut().zip(c.experts) { e.cache_restore(ec); }
            m.router.cache_restore(c.router_x);
            m.pick_cache = c.pick;
            m.weight_cache = c.weight;
            m.logit_cache = c.logit;
            m.rows_cache = c.rows;
            m.expert_out = c.expert_out;
        }
        if let (Some(n), Some(r)) = (&mut self.norm_mlp_out, s.norm_mlp_out) { n.cache_restore(r.0, r.1); }
    }
}

impl Module for Block {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        self.norm1.for_each_param(idx, f);
        self.mixer.for_each_param(idx, f);
        if let Some(n) = &mut self.norm_mix_out { n.for_each_param(idx, f); }
        self.norm2.for_each_param(idx, f);
        match &mut self.moe {
            Some(moe) => moe.for_each_param(idx, f),
            None => self.mlp.for_each_param(idx, f),
        }
        if let Some(n) = &mut self.norm_mlp_out { n.for_each_param(idx, f); }
    }
}

// HIP-only single-token decode debug (`AAIE_DECODE_DEBUG`); without the feature the
// helpers below have no callers, so they are cfg-gated instead of allow(dead_code)ed.
#[cfg(feature = "hip")]
pub(crate) fn decode_debug_env() -> bool {
    static DBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DBG.get_or_init(|| std::env::var_os("AAIE_DECODE_DEBUG").is_some())
}

