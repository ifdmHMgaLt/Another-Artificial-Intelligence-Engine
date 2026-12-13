//! Token mixing without attention and without a state-space model.
//!
//! # What this is
//!
//! The block mixer is a **causal gated dilated convolution** followed by a **parameter-free
//! Hadamard (Walsh–Hadamard) channel mix**:
//!
//! ```text
//! offsets  o = [0, d₁, d₂, …, d_{K-1}] = [0,1,2,4,8,16,32,64,128,256,512,1024,1536]   (o_{K-1} is the reach)
//! z_t[c]   = Σ_j G[c, j] · x_{t-o_j}[c] · r_{t,j}       gate pre-activation, depthwise
//! v_t[c]   = Σ_j V[c, j] · x_{t-o_j}[c] · r_{t,j}       value, depthwise
//! g_t      = σ(z_t)                                     per-channel sigmoid gate
//! p_t      = v_t ⊙ g_t
//! y_t      = s · H_d(p_t) ⊙ γ                           H_d = Walsh–Hadamard, s = 1/√d
//! ```
//!
//! The optional **input-dependent tap gate** `r_{t,j}` (`MixerConfig::tap_gate`) is
//!
//! ```text
//! s_{t,j} = (1/d) · u_j · x_t          r_{t,j} = 2·σ(s_{t,j})
//! ```
//!
//! so the weight a tap gets depends on the current token, not only on the tap position. With
//! `u_j = 0` both factors are exactly 1, and the mixer is the input-independent convolution.
//! This is the cheapest fix for the known weakness of input-independent convolutions on
//! associative recall (see `context/ARCHITECTURE.md`): `O(T·K·d)` extra work per block.
//!
//! `H_d` mixes channels globally with **zero parameters** and `O(d log d)` work; the depthwise
//! convolution picks up positions with `K` parameters per channel. Token mixing and channel
//! mixing are composed across residual blocks, so information can move along both axes, but no
//! layer ever builds a `T×T` scores matrix and no layer keeps a decaying memory of the past.
//!
//! # Why not attention / SSM
//!
//! * No `T×T` matrix, so cost per token is constant and there is no KV cache.
//! * No recurrence: nothing is carried through time except a **finite window of past inputs**
//!   (the convolution's taps). Inference replays that window row by row, which is exactly the
//!   same arithmetic as the training forward pass — see [`CausalConvMixer::forward_stateful`].
//! * The taps are at exponentially spaced offsets, so `K = 6` taps reach `O(2^K)` tokens with
//!   `O(K·d)` parameters instead of `O(d²)`.
//! * Optional pooled far memory (`pool_levels > 0`): past rows beyond the largest tap are
//!   averaged into aligned blocks at several widths (a multi-resolution cascade, cf. MRConv /
//!   wavelet MRA as inspiration only). Each level keeps `POOL_SLOTS` block means starting at
//!   distance `reach`, so far context is *dense in coverage* (every far token contributes to
//!   some block mean) while state and cost stay bounded. Widths grow geometrically, so the
//!   farthest covered distance is `reach + POOL_SLOTS · stride^levels`. Block means are
//!   causal: a query at `t` only reads blocks that end at or before `t`. Pool columns init
//!   at zero, so enabling the feature on an old checkpoint starts from the old behaviour.
//!
//! # Causality
//!
//! Output `y_t` reads `x_{t-o_j}` with `o_j ≥ 0`, so it never sees the future. For `t < o_j`
//! the tap is outside the sequence and contributes zero. In the stateful path the window starts
//! zeroed, which gives the same values.
//!
//! # Gradient
//!
//! `H_d` is symmetric and `H_d² = d·I`, so the inverse of `y = s·H(p)` is `p = s·H(y)` with the
//! same `s`. The backward pass is therefore the forward pass in reverse order, written by hand
//! (no autodiff), and checked against finite differences in `test/mixer.rs`.

use rayon::prelude::*;

use crate::nn::act::sigmoid;
use crate::nn::{Module, ParamVisitor};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// Number of convolution taps, including the current token (offset 0).
pub const TAPS: usize = 13;

/// Default tap offsets: [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536].
///
/// The first ten offsets are the old layout, kept first so old checkpoints migrate
/// column-by-column (new far columns start at zero). The reach has to stay below the
/// training window (`seq_len`), otherwise the last tap never fires: with the default
/// `seq_len = 2048` a reach of 1536 still trains. Cost stays small: the mixer is
/// `O(T·K·d)` against the MLP's `O(T·d·d_ff)`, so 13 taps instead of 10 is a few
/// percent of a step, while 4 stacked blocks compose to a much wider effective field.
pub const DEFAULT_DILATIONS: [usize; TAPS - 1] =
    [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536];

/// Block-mean slots kept per pooled-memory level.
pub const POOL_SLOTS: usize = 16;
/// Default pooled-memory width ratio between consecutive levels (level 0 width = stride).
pub const DEFAULT_POOL_STRIDE: usize = 8;
/// Hard cap on pooled levels (widths are `stride^(level+1)`; beyond this the farthest
/// level would span more than any realistic training window and never train).
pub const MAX_POOL_LEVELS: usize = 6;

/// Shape of the mixer: channel count plus the offsets of taps `1..TAPS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixerConfig {
    pub d_model: usize,
    /// Offsets of taps `1..TAPS` (tap 0 is always the current token). Must be strictly
    /// increasing and non-zero.
    pub dilations: [usize; TAPS - 1],
    /// Scale every tap by an input-dependent scalar `2·σ((u_j·x_t)/d)`.
    pub tap_gate: bool,
    /// Pooled far-memory levels (0 = off). Level `l` averages aligned blocks of
    /// `pool_stride^(l+1)` past rows beyond `reach()` into `POOL_SLOTS` slots.
    /// Incompatible with `tap_gate` (enforced in `assert_valid`).
    pub pool_levels: usize,
    /// Width ratio between pooled levels; level 0 block width in tokens.
    pub pool_stride: usize,
}

impl MixerConfig {
    /// Tap offsets in order: `[0, d₁, d₂, …]`.
    pub fn offsets(&self) -> [usize; TAPS] {
        let mut out = [0usize; TAPS];
        for (i, &d) in self.dilations.iter().enumerate() {
            out[i + 1] = d;
        }
        out
    }

    /// Largest offset, i.e. how far back the mixer can look.
    pub fn reach(&self) -> usize {
        self.dilations[TAPS - 2]
    }

    /// Number of past rows the stateful path must remember (`reach`).
    pub fn window_len(&self) -> usize {
        self.reach()
    }

    /// Total tap columns in gate/val weights: sparse taps plus pooled slots.
    pub fn cols(&self) -> usize {
        TAPS + self.pool_levels * POOL_SLOTS
    }

    /// Width in tokens of pooled level `level` (0-based).
    pub fn pool_width(&self, level: usize) -> usize {
        self.pool_stride.saturating_pow(level as u32 + 1)
    }

    /// Farthest distance (in tokens back) with any pooled coverage; 0 when pool is off.
    pub fn pool_reach(&self) -> usize {
        if self.pool_levels == 0 {
            0
        } else {
            self.reach() + POOL_SLOTS * self.pool_width(self.pool_levels - 1)
        }
    }

    /// Completed-block ring capacity the stateful path keeps for `level`: the slots plus
    /// the blocks that span the local `reach` window (queries start at distance `reach`).
    pub fn pool_cap(&self, level: usize) -> usize {
        let w = self.pool_width(level).max(1);
        POOL_SLOTS + self.reach() / w + 1
    }

    /// Block id read by slot `k` of `level` at token `t`, if any. Slots start at distance
    /// `reach()`: slot 0 is the aligned block containing token `t - reach`.
    pub fn pool_block(&self, level: usize, k: usize, t: usize) -> Option<usize> {
        if self.pool_levels == 0 || t < self.reach() {
            return None;
        }
        let base = (t - self.reach()) / self.pool_width(level).max(1);
        base.checked_sub(k)
    }

    /// Same lookup by distance: slot 0 is the aligned block containing the token
    /// `span` tokens back. Relative form — no absolute token index needed, which is
    /// what the inference ring uses. Returns the block offset back from the block
    /// containing the reference token.
    pub fn pool_block_from_distance(&self, level: usize, k: usize, span: usize) -> Option<usize> {
        if self.pool_levels == 0 || span < self.reach() {
            return None;
        }
        let w = self.pool_width(level).max(1);
        let back = (span - self.reach()) / w;
        back.checked_sub(k).map(|v| v)
    }

    pub fn assert_valid(&self) {
        assert!(self.d_model > 0, "d_model must be > 0");
        assert!(
            self.d_model.is_power_of_two(),
            "d_model ({}) must be a power of two: the Hadamard channel mix has no padding path",
            self.d_model
        );
        let mut prev = 0usize;
        for (i, &d) in self.dilations.iter().enumerate() {
            assert!(d > prev, "dilations must be strictly increasing (tap {})", i + 1);
            prev = d;
        }
        assert!(
            self.pool_levels <= MAX_POOL_LEVELS,
            "pool_levels {} > {MAX_POOL_LEVELS}",
            self.pool_levels
        );
        if self.pool_levels > 0 {
            assert!(self.pool_stride >= 2, "pool_stride must be >= 2");
            assert!(
                !self.tap_gate,
                "pooled memory does not combine with tap_gate (extend gated_conv_backward first)"
            );
            let widest = self.pool_width(self.pool_levels - 1);
            assert!(
                widest <= self.reach().max(1),
                "widest pool block ({widest}) exceeds reach ({}): its mean could read future rows",
                self.reach()
            );
        }
    }
}

/// In-place fast Walsh–Hadamard transform of `buf` (length must be a power of two).
///
/// Unnormalised: `H·H = n·I`. Scaling by `1/√n` is the caller's job.
pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "fwht: length {n} is not a power of two");
    let mut h = 1usize;
    while h < n {
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let a = buf[j];
                let b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

/// Causal gated dilated convolution + Hadamard channel mix.
#[derive(Clone, Debug)]
pub struct CausalConvMixer {
    pub cfg: MixerConfig,
    /// Gate taps `[d_model, TAPS]`.
    pub gate_w: Tensor,
    pub gate_grad: Vec<f32>,
    /// Value taps `[d_model, TAPS]`.
    pub val_w: Tensor,
    pub val_grad: Vec<f32>,
    /// Per-channel gain applied after the Hadamard mix (`[d_model]`, init 1).
    pub gain: Tensor,
    pub gain_grad: Vec<f32>,
    /// Input-dependent tap gate, one row per tap `[TAPS, d_model]` (unused when disabled).
    pub sel_w: Tensor,
    pub sel_grad: Vec<f32>,
    /// Last `window_len()` input rows, oldest first (inference only — the training
    /// forward never reads it; see `mix_with_history`).
    history: Vec<f32>,
    /// Block-mean tables of the last training `forward`, per level (backward only).
    pool_means: Vec<Vec<f32>>,
    x_cache: Tensor,
    z_cache: Tensor,
    v_cache: Tensor,
    gate_cache: Tensor,
    had_cache: Tensor,
    /// Cached tap gates `[t, TAPS]`, empty when `tap_gate` is off.
    sel_cache: Tensor,
}

impl CausalConvMixer {
    pub fn new(cfg: MixerConfig, rng: &mut Rng) -> Self {
        cfg.assert_valid();
        let d = cfg.d_model;
        let ncols = cfg.cols();
        // Sparse tap columns keep the historical init scale; pool columns start at zero so
        // an enabled pool reproduces the old mixer until training moves them.
        let std = 1.0 / (TAPS as f32).sqrt();
        let mut gate_w = Tensor::zeros(vec![d, ncols]);
        let mut val_w = Tensor::zeros(vec![d, ncols]);
        for c in 0..d {
            for j in 0..TAPS {
                gate_w.data[c * ncols + j] = rng.normal_with_std(std);
                val_w.data[c * ncols + j] = rng.normal_with_std(std);
            }
        }
        Self {
            history: vec![0.0; cfg.window_len() * d],
            x_cache: Tensor::zeros(vec![0, d]),
            z_cache: Tensor::zeros(vec![0, d]),
            v_cache: Tensor::zeros(vec![0, d]),
            gate_cache: Tensor::zeros(vec![0, d]),
            had_cache: Tensor::zeros(vec![0, d]),
            cfg,
            gate_w,
            gate_grad: vec![0.0; d * ncols],
            val_w,
            val_grad: vec![0.0; d * ncols],
            gain: Tensor::filled(vec![d], 1.0),
            gain_grad: vec![0.0; d],
            sel_w: Tensor::zeros(vec![TAPS, d]),
            sel_grad: vec![0.0; TAPS * d],
            sel_cache: Tensor::zeros(vec![0, TAPS]),
            pool_means: Vec::new(),
        }
    }

    /// Backward-cache snapshot for recurrent-depth loop stacks: everything
    /// `backward` reads (not the stateful inference window, which `forward`
    /// rebuilds from the input).
    pub fn cache_snapshot(&self) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Vec<Vec<f32>>) {
        (self.x_cache.clone(), self.z_cache.clone(), self.v_cache.clone(), self.gate_cache.clone(), self.had_cache.clone(), self.sel_cache.clone(), self.pool_means.clone())
    }

    pub fn cache_restore(&mut self, s: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Vec<Vec<f32>>)) {
        (self.x_cache, self.z_cache, self.v_cache, self.gate_cache, self.had_cache, self.sel_cache, self.pool_means) = s;
    }

    /// Window size in floats (independent of sequence length).
    pub fn state_len(&self) -> usize {
        self.history.len()
    }

    /// Clear the input window (start of a new sequence).
    pub fn reset_state(&mut self) {
        self.history.fill(0.0);
    }

    /// Block means over the padded history+input rows, per level. The virtual sequence
    /// starts with `reach()` zero rows (the pre-sequence padding the sparse taps read as
    /// zero), then `hist` rows, then `x`. Block `b` of level `l` covers padded rows
    /// `[b*w, (b+1)*w)`; a slot reading distance `reach + k*w` from token `g` (padded)
    /// lands in block `(g - reach - k*w)/w`, which always ends at or before `g` when the
    /// level width does not exceed `reach` (enforced in `assert_valid`).
    fn pool_tables_for(&self, hist: &[f32], x: &Tensor) -> Vec<Vec<f32>> {
        let d = self.cfg.d_model;
        let t_len = x.rows();
        let hist_rows = hist.len() / d.max(1);
        let pad = self.cfg.reach();
        let total = pad + hist_rows + t_len;
        let mut tables = Vec::with_capacity(self.cfg.pool_levels);
        for l in 0..self.cfg.pool_levels {
            let w = self.cfg.pool_width(l).max(1);
            let nblocks = total.div_ceil(w);
            let mut table = vec![0.0f32; nblocks * d];
            for b in 0..nblocks {
                let start = b * w;
                let end = (start + w).min(total);
                let count = (end - start) as f32;
                for g in start..end {
                    if g < pad {
                        continue; // pre-sequence padding contributes zero
                    }
                    let src_row = g - pad;
                    let src = if src_row < hist_rows {
                        &hist[src_row * d..(src_row + 1) * d]
                    } else {
                        &x.data[(src_row - hist_rows) * d..(src_row - hist_rows + 1) * d]
                    };
                    for c in 0..d {
                        table[b * d + c] += src[c] / count;
                    }
                }
            }
            tables.push(table);
        }
        tables
    }

    pub fn snapshot_state(&self) -> Vec<f32> {
        self.history.clone()
    }

    pub fn restore_state(&mut self, state: &[f32]) {
        assert_eq!(
            state.len(),
            self.history.len(),
            "CausalConvMixer::restore_state: wrong window length"
        );
        self.history.copy_from_slice(state);
    }

    /// Shared mix kernel over the virtual sequence `[reach zero rows | hist | x]`.
    ///
    /// The training `forward` passes an empty `hist` (a fresh sequence starts with zero
    /// taps), so it is a pure function of `x` and never reads the inference window.
    /// `forward_stateful` passes the stored window. Pool tables and the sparse taps use
    /// the same padded coordinates, so both paths agree bit for bit on the same virtual
    /// sequence.
    fn mix_with_history(&self, hist: &[f32], x: &Tensor) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        let t_len = x.rows();
        let d = self.cfg.d_model;
        assert_eq!(x.cols(), d, "CausalConvMixer: input width mismatch");
        let offs = self.cfg.offsets();
        let gated = self.cfg.tap_gate;
        let inv_d = 1.0 / d as f32;

        let mut r = Tensor::zeros(vec![t_len, TAPS]);
        let mut z = Tensor::zeros(vec![t_len, d]);
        let mut v = Tensor::zeros(vec![t_len, d]);

        // Every token is independent: the taps only read *earlier* rows of `x`, and each output
        // element keeps its own accumulator, so splitting by token is bit-identical. The serial
        // version was the hot spot of a training step once the head moved to the GPU
        // (5.8 ms of a 52 ms step for forward alone).
        r.data
            .par_chunks_mut(TAPS)
            .enumerate()
            .for_each(|(ti, slot)| {
                // Tap weights for this token: r_{t,j} = 2·σ((u_j·x_t)/d), or 1 when disabled.
                if gated {
                    for j in 0..TAPS {
                        let mut acc = 0.0f32;
                        for c in 0..d {
                            acc += self.sel_w.data[j * d + c] * x.data[ti * d + c];
                        }
                        slot[j] = 2.0 * sigmoid(acc * inv_d);
                    }
                } else {
                    slot.fill(1.0);
                }
            });

        let ncols = self.cfg.cols();
        let hist_rows = hist.len() / d.max(1);
        let reach = self.cfg.reach();
        // Padded coordinates: the virtual sequence is [reach zero rows | hist | x].
        // Token ti sits at padded row (reach + hist_rows + ti); slot k reads the aligned
        // block containing padded row (that row - reach - k*w), which must end at or
        // before the token (causality check below).
        let pool_tables = self.pool_tables_for(hist, x);
        let (zd, vd, rd) = (&mut z.data, &mut v.data, &r.data);
        let (gw, vw) = (&self.gate_w.data, &self.val_w.data);
        zd.par_chunks_mut(d)
            .zip(vd.par_chunks_mut(d))
            .enumerate()
            .for_each(|(ti, (zrow, vrow))| {
                let g = reach + hist_rows + ti; // padded row in [zeros | history | x]
                let rel = hist_rows + ti; // same row without the zero padding
                for c in 0..d {
                    let mut zz = 0.0f32;
                    let mut vv = 0.0f32;
                    for j in 0..TAPS {
                        let o = offs[j];
                        if o > rel {
                            continue; // tap is before the sequence start: contributes zero
                        }
                        let src_row = rel - o;
                        let xv = if src_row < hist_rows {
                            hist[src_row * d + c]
                        } else {
                            x.data[(src_row - hist_rows) * d + c]
                        } * rd[ti * TAPS + j];
                        zz += gw[c * ncols + j] * xv;
                        vv += vw[c * ncols + j] * xv;
                    }
                    for l in 0..self.cfg.pool_levels {
                        let w = self.cfg.pool_width(l).max(1);
                        for k in 0..POOL_SLOTS {
                            let col = TAPS + l * POOL_SLOTS + k;
                            let Some(base) = g.checked_sub(reach + k * w) else { continue };
                            let blk = base / w;
                            // The block must fully end at or before this token (causality).
                            if (blk + 1) * w > g + 1 || blk * d + d > pool_tables[l].len() {
                                continue;
                            }
                            let mean = pool_tables[l][blk * d + c];
                            zz += gw[c * ncols + col] * mean;
                            vv += vw[c * ncols + col] * mean;
                        }
                    }
                    zrow[c] = zz;
                    vrow[c] = vv;
                }
            });

        let gate = z.map(sigmoid);
        let scale = 1.0 / (d as f32).sqrt();
        let mut had = Tensor::zeros(vec![t_len, d]);
        let (gd, vdd) = (&gate.data, &v.data);
        had.data
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(ti, row)| {
                for c in 0..d {
                    row[c] = vdd[ti * d + c] * gd[ti * d + c];
                }
                fwht_inplace(row);
                for x in row.iter_mut() {
                    *x *= scale;
                }
            });
        (z, v, gate, had, r)
    }

    /// Training forward: `x [t, d_model] -> [t, d_model]`, caching for the backward pass.
    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        // Snapshot the pooled tables before `mix_with_history` borrows immutably; it
        // recomputes the same tables for its reads. One extra Table build per training
        // forward, only when the feature is on. The training path uses an empty history
        // (fresh sequence), matching the zero padding in `mix_with_history`.
        self.pool_means = if self.cfg.pool_levels > 0 {
            self.pool_tables_for(&[], x)
        } else {
            Vec::new()
        };
        let (z, v, gate, had, r) = self.mix_with_history(&[], x);
        let d = self.cfg.d_model;
        let mut out = had.clone();
        let gain = &self.gain.data;
        out.data.par_chunks_mut(d).for_each(|row| {
            for c in 0..d {
                row[c] *= gain[c];
            }
        });
        self.x_cache = x.clone();
        self.z_cache = z;
        self.v_cache = v;
        self.gate_cache = gate;
        self.had_cache = had;
        self.sel_cache = r;
        out
    }

    /// Inference forward: continue from the stored input window.
    ///
    /// Computes only the `t_len` new rows: each tap reads either a row of `x` or a row of the
    /// stored history window, with the same tap order and arithmetic as [`Self::mix`], so the
    /// result is bit-identical to running the full `[window | x]` pass — but the cost is
    /// `O(t_len·TAPS·d)` instead of `O((window+t_len)·TAPS·d)` per call. The old path rebuilt
    /// and recomputed the whole 769-row window for every single generated token (~10 tok/s).
    /// The backward caches are cleared: this path is inference-only and a later `backward`
    /// fails loudly on the row-count assert instead of silently using partial caches.
    pub fn forward_stateful(&mut self, x: &Tensor) -> Tensor {
        let d = self.cfg.d_model;
        let m = self.cfg.window_len();
        let t_len = x.rows();
        assert_eq!(x.cols(), d, "CausalConvMixer: input width mismatch");
        if m == 0 {
            return self.forward(x);
        }
        let offs = self.cfg.offsets();
        let gated = self.cfg.tap_gate;
        let inv_d = 1.0 / d as f32;
        let scale = 1.0 / (d as f32).sqrt();
        let ncols = self.cfg.cols();
        let gw = &self.gate_w.data;
        let vw = &self.val_w.data;
        let gain = &self.gain.data;
        // Row `g` of the virtual `[history | x]` sequence (`g` in `0..m+t_len`).
        let row_at = |g: usize| -> &[f32] {
            if g < m {
                &self.history[g * d..(g + 1) * d]
            } else {
                let i = g - m;
                &x.data[i * d..(i + 1) * d]
            }
        };
        // Pooled tables use the same padded coordinates as `mix_with_history`:
        // [reach zero rows | history | x]. Token ti is padded row reach + m + ti.
        let pool_tables = self.pool_tables_for(&self.history, x);
        let reach = self.cfg.reach();
        let mut out = Tensor::zeros(vec![t_len, d]);
        let mut p = vec![0.0f32; d];
        for ti in 0..t_len {
            let g = m + ti;
            let cur = &x.data[ti * d..(ti + 1) * d];
            let mut r = [1.0f32; TAPS];
            if gated {
                for j in 0..TAPS {
                    let mut acc = 0.0f32;
                    for c in 0..d {
                        acc += self.sel_w.data[j * d + c] * cur[c];
                    }
                    r[j] = 2.0 * sigmoid(acc * inv_d);
                }
            }
            let mut zz = vec![0.0f32; d];
            let mut vv = vec![0.0f32; d];
            for j in 0..TAPS {
                if offs[j] > g { continue; }
                let src = row_at(g - offs[j]);
                let rj = r[j];
                for c in 0..d {
                    let xv = src[c] * rj;
                    zz[c] += gw[c * ncols + j] * xv;
                    vv[c] += vw[c * ncols + j] * xv;
                }
            }
            let gp = reach + g; // padded row, same coordinates as `mix`
            for l in 0..self.cfg.pool_levels {
                let w = self.cfg.pool_width(l).max(1);
                for k in 0..POOL_SLOTS {
                    let col = TAPS + l * POOL_SLOTS + k;
                    let Some(base) = gp.checked_sub(reach + k * w) else { continue };
                    let blk = base / w;
                    if (blk + 1) * w > gp + 1 || blk * d + d > pool_tables[l].len() {
                        continue;
                    }
                    let pool_row = &pool_tables[l][blk * d..(blk + 1) * d];
                    for c in 0..d {
                        zz[c] += gw[c * ncols + col] * pool_row[c];
                        vv[c] += vw[c * ncols + col] * pool_row[c];
                    }
                }
            }
            for c in 0..d {
                p[c] = vv[c] * sigmoid(zz[c]);
            }
            fwht_inplace(&mut p);
            let orow = &mut out.data[ti * d..(ti + 1) * d];
            for c in 0..d {
                orow[c] = p[c] * scale * gain[c];
            }
        }
        // New window: last `m` rows of `[history | x]`.
        if t_len >= m {
            self.history
                .copy_from_slice(&x.data[(t_len - m) * d..t_len * d]);
        } else {
            self.history.copy_within(t_len * d.., 0);
            self.history[(m - t_len) * d..].copy_from_slice(&x.data);
        }
        // Inference-only: no backward caches (see doc comment).
        self.x_cache = Tensor::zeros(vec![0, d]);
        self.z_cache = Tensor::zeros(vec![0, d]);
        self.v_cache = Tensor::zeros(vec![0, d]);
        self.gate_cache = Tensor::zeros(vec![0, d]);
        self.had_cache = Tensor::zeros(vec![0, d]);
        self.sel_cache = Tensor::zeros(vec![0, TAPS]);
        out
    }

    /// Backward: accumulates parameter gradients and returns `dx`.
    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        assert_eq!(dy.rows(), self.x_cache.rows(), "CausalConvMixer: grad rows");
        let t_len = dy.rows();
        let d = self.cfg.d_model;
        let scale = 1.0 / (d as f32).sqrt();

        // dh = dy ⊙ γ;  dγ[c] = Σ_t dy[t,c]·had[t,c]
        let mut dh = Tensor::zeros(vec![t_len, d]);
        let gain = &self.gain.data;
        dh.data
            .par_chunks_mut(d)
            .enumerate()
            .for_each(|(ti, row)| {
                for c in 0..d {
                    row[c] = dy.data[ti * d + c] * gain[c];
                }
            });

        // dγ[c] = Σ_t dy[t,c]·had[t,c]: one channel per thread, tokens still in ascending order,
        // so the float32 sum is exactly the serial one and no partial buffers are needed.
        let (hyd, dyv) = (&self.had_cache.data, &dy.data);
        self.gain_grad.par_iter_mut().enumerate().for_each(|(c, acc)| {
            let mut s = 0.0f32;
            for ti in 0..t_len {
                s += dyv[ti * d + c] * hyd[ti * d + c];
            }
            *acc += s;
        });

        // p = s·H(h) with H symmetric and H² = d·I  ⇒  dp = s·H(dh)
        dh.data.par_chunks_mut(d).for_each(|row| {
            fwht_inplace(row);
            for x in row.iter_mut() {
                *x *= scale;
            }
        });

        // g = σ(z), p = v⊙g
        let mut dv = Tensor::zeros(vec![t_len, d]);
        let mut dz = Tensor::zeros(vec![t_len, d]);
        let (gc, vc) = (&self.gate_cache.data, &self.v_cache.data);
        let (dvd, dzd) = (&mut dv.data, &mut dz.data);
        dvd.par_chunks_mut(d)
            .zip(dzd.par_chunks_mut(d))
            .enumerate()
            .for_each(|(ti, (dvrow, dzrow))| {
                for c in 0..d {
                    let i = ti * d + c;
                    let gp = gc[i];
                    let vv = vc[i];
                    dvrow[c] = dh.data[i] * gp;
                    dzrow[c] = dh.data[i] * vv * gp * (1.0 - gp);
                }
            });

        let offs = self.cfg.offsets();
        let mut dx = Tensor::zeros(vec![t_len, d]);
        if self.cfg.pool_levels > 0 {
            self.pool_backward(&dz, &dv, &mut dx);
        }
        if self.cfg.tap_gate {
            gated_conv_backward(
                &self.gate_w,
                &mut self.gate_grad,
                &self.val_w,
                &mut self.val_grad,
                &dz,
                &dv,
                &self.x_cache,
                &self.sel_cache,
                &mut self.sel_grad,
                &self.sel_w,
                &offs,
                d,
                &mut dx,
            );
            // gated backward already covers all columns it reads (pool is mutually
            // exclusive with tap_gate, enforced in assert_valid).
        } else {
            conv_backward_into(
                &self.gate_w,
                &mut self.gate_grad,
                &dz,
                &self.x_cache,
                &offs,
                d,
                &mut dx,
            );
            conv_backward_into(
                &self.val_w,
                &mut self.val_grad,
                &dv,
                &self.x_cache,
                &offs,
                d,
                &mut dx,
            );
        }
        let _ = &self.z_cache; // z is not needed: σ'(z) = g(1-g) comes from the cached gate
        dx
    }

    /// Backward through the pooled far-memory path (training `forward` only).
    ///
    /// `pool_means[l]` holds the last forward's block means in padded coordinates.
    /// For each token, slot `k` contributes `dz·mean`/`dv·mean` to the slot gradient
    /// and `dz·w + dv·w` (times `1/w`) to every row in that block. Gradients into
    /// history rows are dropped, exactly like sparse taps before the sequence.
    fn pool_backward(&mut self, dz: &Tensor, dv: &Tensor, dx: &mut Tensor) {
        let d = self.cfg.d_model;
        let reach = self.cfg.reach();
        let ncols = self.cfg.cols();
        if self.pool_means.len() != self.cfg.pool_levels {
            return;
        }
        // Pool gradients into block-mean space first (serial over tokens: each token's
        // contribution order matches the forward slot order).
        let mut dmean: Vec<Vec<f32>> = self
            .pool_means
            .iter()
            .map(|tab| vec![0.0f32; tab.len()])
            .collect();
        for ti in 0..dz.rows() {
            let g = reach + ti;
            for l in 0..self.cfg.pool_levels {
                let w = self.cfg.pool_width(l).max(1);
                for k in 0..POOL_SLOTS {
                    let col = TAPS + l * POOL_SLOTS + k;
                    let Some(base) = g.checked_sub(reach + k * w) else { continue };
                    let blk = base / w;
                    if (blk + 1) * w > g + 1 || blk * d + d > self.pool_means[l].len() {
                        continue;
                    }
                    for c in 0..d {
                        let mean = self.pool_means[l][blk * d + c];
                        self.gate_grad[c * ncols + col] += dz.data[ti * d + c] * mean;
                        self.val_grad[c * ncols + col] += dv.data[ti * d + c] * mean;
                        let dq = dz.data[ti * d + c] * self.gate_w.data[c * ncols + col]
                            + dv.data[ti * d + c] * self.val_w.data[c * ncols + col];
                        dmean[l][blk * d + c] += dq;
                    }
                }
            }
        }
        // Scatter block-mean gradients back to rows: each row of block b gets
        // dmean[b] / w. Serial on purpose: the closure over `dmean` cannot borrow
        // across rayon chunks, and the inner loop is tiny next to the token loop.
        for r in 0..dz.rows() {
            let grow = reach + r; // padded row of this x row
            for l in 0..self.cfg.pool_levels {
                let w = self.cfg.pool_width(l).max(1);
                let blk = grow / w;
                if blk * d + d > dmean[l].len() {
                    continue;
                }
                let inv = 1.0 / w as f32;
                for c in 0..d {
                    dx.data[r * d + c] += dmean[l][blk * d + c] * inv;
                }
            }
        }
    }

    /// Fraction of parameters that are taps on the current token (diagnostic).
    pub fn current_token_share(&self) -> f32 {
        let ncols = self.cfg.cols();
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for c in 0..self.cfg.d_model {
            num += self.gate_w.data[c * ncols].abs() + self.val_w.data[c * ncols].abs();
            for j in 0..ncols {
                den += self.gate_w.data[c * ncols + j].abs() + self.val_w.data[c * ncols + j].abs();
            }
        }
        if den == 0.0 {
            0.0
        } else {
            num / den
        }
    }
}

/// Backward of the input-dependent tap gate: accumulate tap weights, `u` and `dx`.
///
/// `r_{t,j} = 2·σ((u_j·x_t)/d)`, so `dr/ds = r·(1 − r/2)` with `s = (u_j·x_t)/d`.
#[allow(clippy::too_many_arguments)]
fn gated_conv_backward(
    gate_w: &Tensor,
    gate_grad: &mut [f32],
    val_w: &Tensor,
    val_grad: &mut [f32],
    dz: &Tensor,
    dv: &Tensor,
    x: &Tensor,
    sel: &Tensor,
    sel_grad: &mut [f32],
    u: &Tensor,
    offs: &[usize; TAPS],
    d: usize,
    dx: &mut Tensor,
) {
    let t_len = dz.rows();
    let inv_d = 1.0 / d as f32;
    let mut dr = vec![0.0f32; t_len * TAPS];

    for ti in 0..t_len {
        for j in 0..TAPS {
            let o = offs[j];
            if o > ti {
                continue;
            }
            let r = sel.data[ti * TAPS + j];
            let xi = (ti - o) * d;
            let si = ti * d;
            let mut dr_t = 0.0f32;
            for c in 0..d {
                let dq = dz.data[si + c] * gate_w.data[c * TAPS + j]
                    + dv.data[si + c] * val_w.data[c * TAPS + j];
                dx.data[xi + c] += dq * r;
                dr_t += dq * x.data[xi + c];
                gate_grad[c * TAPS + j] += dz.data[si + c] * x.data[xi + c] * r;
                val_grad[c * TAPS + j] += dv.data[si + c] * x.data[xi + c] * r;
            }
            let _ = (ti, xi, si);
            dr[ti * TAPS + j] = dr_t;
        }
    }

    for ti in 0..t_len {
        for j in 0..TAPS {
            let r = sel.data[ti * TAPS + j];
            let ds = dr[ti * TAPS + j] * r * (1.0 - 0.5 * r);
            if ds == 0.0 {
                continue;
            }
            for c in 0..d {
                sel_grad[j * d + c] += ds * x.data[ti * d + c] * inv_d;
                dx.data[ti * d + c] += ds * u.data[j * d + c] * inv_d;
            }
        }
    }
}

/// `w[c,j]`-tap convolution backward: accumulate `dw` and `dx` for one of the two tap groups.
fn conv_backward_into(
    w: &Tensor,
    w_grad: &mut [f32],
    dq: &Tensor,
    x: &Tensor,
    offs: &[usize; TAPS],
    d: usize,
    dx: &mut Tensor,
) {
    let t_len = dq.rows();
    let ncols = w.data.len() / d.max(1);
    // One channel per task: it owns its whole tap row, and the tokens are still summed in
    // ascending order, so `w_grad` is bit-identical to the serial loop. Only the sparse
    // tap columns live here; pooled columns are handled by `pool_backward`.
    w_grad.par_chunks_mut(ncols).enumerate().for_each(|(c, g)| {
        for j in 0..TAPS {
            let o = offs[j];
            let mut acc = 0.0f32;
            for ti in o..t_len {
                acc += dq.data[ti * d + c] * x.data[(ti - o) * d + c];
            }
            g[j] += acc;
        }
    });

    // dx[r, c] += Σ_j dq[r+o_j, c]·w[c,j], taps in ascending order — the same additions as the
    // token loop below, but now every output row is owned by one task.
    dx.data.par_chunks_mut(d).enumerate().for_each(|(r, row)| {
        for j in 0..TAPS {
            let ti = r + offs[j];
            if ti >= t_len {
                continue;
            }
            for c in 0..d {
                row[c] += dq.data[ti * d + c] * w.data[c * ncols + j];
            }
        }
    });
}

impl Module for CausalConvMixer {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        f(*idx, &mut self.gate_w, &mut self.gate_grad);
        *idx += 1;
        f(*idx, &mut self.val_w, &mut self.val_grad);
        *idx += 1;
        f(*idx, &mut self.gain, &mut self.gain_grad);
        *idx += 1;
        if self.cfg.tap_gate {
            f(*idx, &mut self.sel_w, &mut self.sel_grad);
            *idx += 1;
        }
    }
}
