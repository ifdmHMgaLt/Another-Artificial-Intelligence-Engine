// split from src/model.rs; see the parent file for the module doc.
use super::*;
use super::model::{MiniModel};
/// Which token mixer the blocks use.
///
/// * [`MixerKind::Conv`] — causal dilated convolution + Hadamard mix (no content addressing).
/// * [`MixerKind::Memory`] — soft content-addressed memory over the last `attn_window` tokens:
///   a query/key search with `O(T·W)` cost and no `T×T` matrix (see [`crate::window_attn`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    Conv,
    Memory,
}

/// Model hyper-parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub vocab: usize,
    /// Channel count; must be a power of two for the Hadamard channel mix.
    pub d_model: usize,
    pub n_layers: usize,
    /// Tap offsets of the causal convolution, excluding the current token (`0`).
    pub dilations: [usize; crate::mixer::TAPS - 1],
    pub d_ff: usize,
    /// Scale each convolution tap by an input-dependent scalar (see [`crate::mixer`]).
    pub tap_gate: bool,
    /// BOS/EOS markers (`--bos-eos`): two extra token ids after the BPE vocabulary
    /// (`vocab+2` in the embedding/head table, when `vocab` counts only BPE tokens).
    /// Stored in checkpoint CFG6; old files read as off. Off = historical behaviour.
    pub bos_eos: bool,
    /// Token mixer family.
    pub kind: MixerKind,
    /// Keys per token for [`MixerKind::Memory`] (includes the token itself).
    pub attn_window: usize,
    /// SubLN: an extra RMSNorm inside each MLP, between the activation (SiLU or ReLU²)
    /// and `down(...)`, so the activations entering the second quantization keep a stable
    /// range as depth grows.
    pub subln: bool,
    /// MLP activation: SiLU (default) or ReLU² (BitNet b1.58 2B4T recipe).
    pub act: ActKind,
    /// Per-layer tap offsets when `--tap-schedule pyramid` is used: layer `i` gets a
    /// dilation list scaled down (early layers) or kept (late layers). `None` = every layer
    /// uses `dilations` (the historical behaviour, and what old checkpoints assume).
    pub dilations_by_layer: Option<Vec<[usize; crate::mixer::TAPS - 1]>>,
    /// Tie the output head to the embedding table (`--tied-embed-head`): the head reuses the
    /// embedding matrix as its [vocab, d_model] projection, so the table is stored once and
    /// receives both gradients (input-side scatter and output-side dW). Saves
    /// `vocab * d_model` parameters at large vocab; the head has its own optimizer state
    /// slot only when untied.
    pub tied_embed_head: bool,
    /// maximal-update parameterization (µP, `--mup`): init scales and per-layer learning
    /// multipliers that keep feature learning stable as width/depth grow. When on, hidden
    /// latents init with std `1/sqrt(fan_in)` (unchanged) but the output-side multipliers
    /// `1/fan_in` are applied through `mup_lr_scale` (see `MiniModel::new`); embedding and
    /// head latents init with std `1/sqrt(d_model)` as before. The practical effect here is
    /// depth-scaled residual multipliers (1/sqrt(2*layers)) and width-scaled head logits,
    /// which is the part of µP that transfers a tuned LR across sizes.
    pub mup: bool,
    /// Pooled far-memory levels for the conv mixer (0 = off, see `crate::mixer`).
    /// Stored in checkpoint CFG4; old files read as off.
    pub pool_levels: usize,
    /// Width ratio between pooled levels (level 0 width in tokens).
    pub pool_stride: usize,
    /// Peri-LN: an extra RMSNorm on each sub-block output before the residual add, which
    /// bounds each branch's contribution to the residual stream. Stored in CFG5.
    pub peri_ln: bool,
    /// Recurrent depth (shared-weight loops): the block stack runs `loops` times per
    /// forward with the same weights, so effective depth is `n_layers * loops` at the same
    /// parameter count. `1` = ordinary stack. Applies to training and inference equally.
    pub loops: usize,
    /// Experts per MoE MLP (0 = dense MLP; 1 + routed: one shared expert always on plus
    /// `moe_experts - 1` routed experts, top-`moe_topk` chosen per token). Routed experts
    /// must be >= 1. Stored in CFG5. GPU resident block path is refused while MoE is on
    /// (host fallback), because the device kernels assume one up/down pair per block.
    pub moe_experts: usize,
    /// Routed experts active per token (ignored when `moe_experts == 0`).
    pub moe_topk: usize,
    /// Multi-token prediction heads (0 = off): `mtp_heads` extra ternary heads predict
    /// tokens at offsets +2 and +3 during training only. Stored in CFG5. Inference uses
    /// the main head; the extra heads exist to densify the training signal.
    pub mtp_heads: usize,
}

pub const DEFAULT_MTP_HEADS: usize = 0;
pub const DEFAULT_LOOPS: usize = 1;
pub const DEFAULT_MOE_EXPERTS: usize = 0;
pub const DEFAULT_MOE_TOPK: usize = 2;
/// Tokens per expert for the MoE load-balance bias update (loss-free balancing step).
pub const MOE_BALANCE_EVERY: usize = 32;
/// Tokens observed between expert bias updates reduce to this count per layer.
pub const MOE_BIAS_LR: f32 = 1e-3;

impl Config {
    /// Tiny configuration for smoke tests (AGENTS.md §6: start small, scale later).
    pub fn toy() -> Self {
        Self {
            vocab: 16,
            d_model: 32,
            n_layers: 2,
            dilations: crate::mixer::DEFAULT_DILATIONS,
            d_ff: 64,
            tap_gate: false,
            bos_eos: false,
            kind: MixerKind::Conv,
            attn_window: DEFAULT_WINDOW,
            subln: false,
            act: ActKind::Silu,
            dilations_by_layer: None,
            tied_embed_head: false,
            mup: false,
            pool_levels: 0,
            pool_stride: crate::mixer::DEFAULT_POOL_STRIDE,
            peri_ln: false,
            loops: DEFAULT_LOOPS,
            moe_experts: DEFAULT_MOE_EXPERTS,
            moe_topk: DEFAULT_MOE_TOPK,
            mtp_heads: DEFAULT_MTP_HEADS,
        }
    }

    /// Small configuration for training on real text with a given vocabulary size.
    pub fn text(vocab: usize) -> Self {
        Self {
            vocab,
            d_model: 64,
            n_layers: 2,
            dilations: crate::mixer::DEFAULT_DILATIONS,
            d_ff: 128,
            tap_gate: false,
            bos_eos: false,
            kind: MixerKind::Conv,
            attn_window: DEFAULT_WINDOW,
            subln: false,
            act: ActKind::Silu,
            dilations_by_layer: None,
            tied_embed_head: false,
            mup: false,
            pool_levels: 0,
            pool_stride: crate::mixer::DEFAULT_POOL_STRIDE,
            peri_ln: false,
            loops: DEFAULT_LOOPS,
            moe_experts: DEFAULT_MOE_EXPERTS,
            moe_topk: DEFAULT_MOE_TOPK,
            mtp_heads: DEFAULT_MTP_HEADS,
        }
    }

    pub fn mixer(&self) -> MixerConfig {
        MixerConfig {
            d_model: self.d_model,
            dilations: self.dilations,
            tap_gate: self.tap_gate,
            pool_levels: self.pool_levels,
            pool_stride: self.pool_stride,
        }
    }

    /// Mixer config for block `layer` (pyramid tap schedule when set, else the shared list).
    pub fn mixer_for(&self, layer: usize) -> MixerConfig {
        let dilations = self
            .dilations_by_layer
            .as_ref()
            .and_then(|v| v.get(layer).copied())
            .unwrap_or(self.dilations);
        MixerConfig { d_model: self.d_model, dilations, tap_gate: self.tap_gate, pool_levels: self.pool_levels, pool_stride: self.pool_stride }
    }

    /// Pyramid tap schedule: early layers see a short reach, late layers the full reach.
    /// Layer `i` of `n` scales every offset by `2^-(n-1-i)` (clamped to >=1, kept strictly
    /// increasing by collapsing duplicates onto the next free offset).
    pub fn pyramid_dilations(base: [usize; crate::mixer::TAPS - 1], n_layers: usize) -> Vec<[usize; crate::mixer::TAPS - 1]> {
        (0..n_layers)
            .map(|i| {
                let shift = n_layers.saturating_sub(1 + i);
                let mut out = [0usize; crate::mixer::TAPS - 1];
                let mut prev = 0usize;
                for (j, &d) in base.iter().enumerate() {
                    let mut v = (d >> shift).max(1);
                    if v <= prev { v = prev + 1; }
                    out[j] = v;
                    prev = v;
                }
                out
            })
            .collect()
    }

    pub fn memory(&self) -> MemoryConfig {
        MemoryConfig {
            d_model: self.d_model,
            window: self.attn_window,
        }
    }

    pub fn assert_valid(&self) {
        assert!(self.vocab > 1, "vocab must be > 1");
        assert!(self.n_layers > 0, "n_layers must be > 0");
        assert!(self.d_ff > 0, "d_ff must be > 0");
        assert!(self.loops >= 1 && self.loops <= 16, "loops must be in 1..=16 (got {})", self.loops);
        if self.moe_experts > 0 {
            assert!(self.moe_topk >= 1 && self.moe_topk < self.moe_experts, "moe_topk must be in 1..moe_experts (routed count is moe_experts - 1)");
        }
        assert!(self.mtp_heads <= 2, "mtp_heads must be <= 2 (offsets +2/+3)");
        match self.kind {
            MixerKind::Conv => self.mixer().assert_valid(),
            MixerKind::Memory => self.memory().assert_valid(),
        }
    }
}

