//! Native ternary weights — BitNet b1.58 (AGENTS.md §1.2, §1.4).
//!
//! Quantization is absmean, per tensor, exactly as in the paper:
//!
//! ```text
//! γ   = mean(|W|)
//! W_q = clamp(round(W / γ), -1, +1)
//! ```
//!
//! The master weights stay in f32 (`latent`), the forward pass uses only `{-1,0,+1}`, and the
//! gradient is passed straight through the quantizer (STE) — see
//! [`crate::nn::ternary_linear::TernaryLinear`].
//!
//! Two inference forms are supported:
//!
//! 1. **W1.58A8** (production path): int8 activations × trits, `i32` accumulation.
//! 2. **XNOR + popcount**: when both operands are ternary, the dot product is
//!    `popc(x⁺&w⁺) + popc(x⁻&w⁻) - popc(x⁺&w⁻) - popc(x⁻&w⁺)`, which maps to `__popc` on
//!    RDNA3 and needs no multipliers at all. Implemented here for the CPU (u64 words) and in
//!    `kernels/ternary_gemm.hip` for the GPU.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::quant::Int8Matrix;
use crate::tensor::Tensor;

/// Below this many multiply-adds the per-thread setup costs more than it saves.
const PARALLEL_MIN_WORK: usize = 1 << 18;

/// 2-bit code for `-1`.
pub const CODE_NEG: u8 = 0b00;
/// 2-bit code for `0`.
pub const CODE_ZERO: u8 = 0b01;
/// 2-bit code for `+1`.
pub const CODE_POS: u8 = 0b10;

/// A single ternary value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ternary {
    Neg,
    Zero,
    Pos,
}

impl Ternary {
    pub fn from_i8(v: i8) -> Self {
        match v {
            i8::MIN..=-1 => Ternary::Neg,
            1..=i8::MAX => Ternary::Pos,
            _ => Ternary::Zero,
        }
    }

    pub fn to_i8(self) -> i8 {
        match self {
            Ternary::Neg => -1,
            Ternary::Zero => 0,
            Ternary::Pos => 1,
        }
    }

    pub fn to_f32(self) -> f32 {
        self.to_i8() as f32
    }

    pub fn code(self) -> u8 {
        match self {
            Ternary::Neg => CODE_NEG,
            Ternary::Zero => CODE_ZERO,
            Ternary::Pos => CODE_POS,
        }
    }

    pub fn from_code(c: u8) -> Self {
        match c & 0b11 {
            CODE_NEG => Ternary::Neg,
            CODE_POS => Ternary::Pos,
            _ => Ternary::Zero,
        }
    }
}

/// `mean(|W|)` over the whole tensor — the BitNet absmean scale.
pub fn absmean(w: &Tensor) -> f32 {
    let n = w.numel();
    if n == 0 {
        return 0.0;
    }
    // One sequential f64 pass over every weight ran on the training path once per optimizer step
    // (2.4M values, ~2-3 ms of a CPU step). Summing fixed chunks in parallel and adding the chunk
    // results in order keeps the result deterministic — the f64 accumulator is far wider than the
    // f32 weights, so the split changes nothing that survives the cast back to f32 in practice.
    const CHUNK: usize = 1 << 16;
    if n < 2 * CHUNK {
        let mut acc = 0.0f64;
        for &v in &w.data {
            acc += v.abs() as f64;
        }
        return (acc / n as f64) as f32;
    }
    let parts: Vec<f64> = w
        .data
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut acc = 0.0f64;
            for &v in chunk {
                acc += v.abs() as f64;
            }
            acc
        })
        .collect();
    let mut acc = 0.0f64;
    for p in parts {
        acc += p;
    }
    (acc / n as f64) as f32
}

/// Map one latent value to a trit given the absmean scale.
pub fn ternary_from_latent(v: f32, scale: f32) -> i8 {
    if scale == 0.0 || !v.is_finite() {
        return 0;
    }
    let q = (v / scale).round();
    if q >= 1.0 {
        1
    } else if q <= -1.0 {
        -1
    } else {
        0
    }
}

/// Quantize a tensor's values to `{-1, 0, +1}` (f32 storage, same shape).
pub fn quantize_ternary(w: &Tensor) -> Tensor {
    let scale = absmean(w);
    Tensor {
        shape: w.shape.clone(),
        data: w
            .data
            .iter()
            .map(|&v| ternary_from_latent(v, scale) as f32)
            .collect(),
    }
}

/// Quantize a slice to `{-1,0,+1}` using an explicit scale.
pub fn quantize_ternary_values(values: &[f32], scale: f32) -> Vec<i8> {
    values.iter().map(|&v| ternary_from_latent(v, scale)).collect()
}

/// 2-bit packing: 4 trits in one byte, 2 bits each: 0=-1, 1=0, 2=+1 (3 unused).
/// Trit k sits at bits 2k..2k+2. This is the pre-TQ1 format; TQ1_0 (5 trits/byte,
/// base 3) was reverted in session 23 because base-3 decode cost more than it saved.
pub const TRITS_PER_BYTE: usize = 4;

/// Trits in one code byte, in order.
fn decode_byte_tq1(b: u8) -> [i8; 4] {
    let mut out = [0i8; 4];
    for (k, slot) in out.iter_mut().enumerate() {
        let code = (b >> (2 * k)) & 3;
        *slot = match code {
            0 => -1,
            2 => 1,
            _ => 0,
        };
    }
    out
}

/// Encode a slice of trits into one code byte; missing tail trits count as zero.
fn encode_byte_tq1(trits: &[i8]) -> u8 {
    debug_assert!(trits.len() <= 4);
    let mut acc: u8 = 0;
    for (k, &t) in trits.iter().enumerate() {
        let code: u8 = match t {
            -1 => 0,
            1 => 2,
            _ => 1,
        };
        acc |= code << (2 * k);
    }
    acc
}

/// Packed ternary weight matrix `[rows, cols]` in three representations:
///
/// * `codes` — 2-bit codes: 4 trits per byte (0=-1, 1=0, 2=+1), 2 bits per weight,
/// * `pos` / `neg` — bit-planes of width 64 for XNOR+popcount kernels,
/// * `scale` — the absmean scale the trits were produced with (diagnostics only; inference is
///   pure ternary).
#[derive(Clone, Debug)]
pub struct TernaryWeights {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub codes: Vec<u8>,
    pub pos: Vec<u64>,
    pub neg: Vec<u64>,
}

impl TernaryWeights {
    /// Pack a latent `[rows, cols]` matrix with absmean quantization.
    pub fn from_latent(latent: &Tensor) -> Self {
        assert_eq!(latent.rank(), 2, "TernaryWeights requires a matrix");
        let (rows, cols) = (latent.rows(), latent.cols());
        let scale = absmean(latent);
        let data = &latent.data;
        Self::pack_from(rows, cols, scale, move |i| ternary_from_latent(data[i], scale))
    }

    /// Pack an already-quantized trit slice (`rows * cols` values in `{-1,0,+1}`).
    pub fn from_trits(rows: usize, cols: usize, trits: &[i8], scale: f32) -> Self {
        assert_eq!(trits.len(), rows * cols, "trit count mismatch");
        Self::pack_from(rows, cols, scale, move |i| trits[i])
    }

    /// Quantize-and-pack in one pass, one task per 64 rows.
    ///
    /// The previous version materialised a `Vec<i8>` of every trit, then packed codes, then packed
    /// the two bit-planes — three passes and one extra 2.4 MB allocation **per optimizer step**.
    /// Fusing them and giving rayon whole rows (instead of 32-byte byte-rows, which was 8192 tiny
    /// tasks for the head) cut `refresh_ternary` from 7.7 ms to under 2 ms per step on the real
    /// model. Each row owns its output bytes, so the packed words are exactly the serial result.
    fn pack_from<F>(rows: usize, cols: usize, scale: f32, trit: F) -> Self
    where
        F: Fn(usize) -> i8 + Sync + Send,
    {
        let bytes_per_row = cols.div_ceil(TRITS_PER_BYTE);
        let words_per_row = cols.div_ceil(64);
        let mut codes = vec![0u8; rows * bytes_per_row];
        let mut pos = vec![0u64; rows * words_per_row];
        let mut neg = vec![0u64; rows * words_per_row];

        const ROWS_PER_TASK: usize = 64;
        codes
            .par_chunks_mut(bytes_per_row * ROWS_PER_TASK)
            .zip(pos.par_chunks_mut(words_per_row * ROWS_PER_TASK))
            .zip(neg.par_chunks_mut(words_per_row * ROWS_PER_TASK))
            .enumerate()
            .for_each(|(task, ((cbuf, pbuf), nbuf))| {
                let r0 = task * ROWS_PER_TASK;
                let nrows = (rows - r0).min(ROWS_PER_TASK);
                for r in 0..nrows {
                    let row = r0 + r;
                    let cslot = &mut cbuf[r * bytes_per_row..(r + 1) * bytes_per_row];
                    let pslot = &mut pbuf[r * words_per_row..(r + 1) * words_per_row];
                    let nslot = &mut nbuf[r * words_per_row..(r + 1) * words_per_row];
                    for c in 0..cols {
                        let t = trit(row * cols + c);
                        if t > 0 {
                            pslot[c / 64] |= 1u64 << (c % 64);
                        } else if t < 0 {
                            nslot[c / 64] |= 1u64 << (c % 64);
                        }
                    }
                    // 2-bit bytes: group of 4 trits, trit k at bits 2k..2k+2.
                    for (i, chunk) in cslot.iter_mut().enumerate() {
                        let base = i * TRITS_PER_BYTE;
                        let mut group = [0i8; 4];
                        for (k, slot) in group.iter_mut().enumerate() {
                            if base + k < cols {
                                *slot = trit(row * cols + base + k);
                            }
                        }
                        *chunk = encode_byte_tq1(&group);
                    }
                }
            });

        Self {
            rows,
            cols,
            scale,
            codes,
            pos,
            neg,
        }
    }

    pub fn bytes_per_row(&self) -> usize {
        self.cols.div_ceil(TRITS_PER_BYTE)
    }

    pub fn words_per_row(&self) -> usize {
        self.cols.div_ceil(64)
    }

    /// Bits used per weight in the packed `codes` form.
    pub fn bits_per_weight(&self) -> f32 {
        2.0
    }

    /// Total bytes of the packed representation (codes only, no bit-planes).
    pub fn packed_bytes(&self) -> usize {
        self.codes.len()
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> i8 {
        let byte = self.codes[r * self.bytes_per_row() + c / TRITS_PER_BYTE];
        decode_byte_tq1(byte)[c % TRITS_PER_BYTE]
    }

    /// Counts of `[-1, 0, +1]` weights.
    pub fn counts(&self) -> [usize; 3] {
        let mut counts = [0usize; 3];
        for r in 0..self.rows {
            for c in 0..self.cols {
                match self.get(r, c) {
                    -1 => counts[0] += 1,
                    1 => counts[2] += 1,
                    _ => counts[1] += 1,
                }
            }
        }
        counts
    }

    /// Decode row `r` into `buf` (`buf.len() == cols`).
    pub fn decode_row_into(&self, r: usize, buf: &mut [i8]) {
        assert_eq!(buf.len(), self.cols);
        let base = r * self.bytes_per_row();
        let mut c = 0usize;
        for b in &self.codes[base..base + self.bytes_per_row()] {
            for t in decode_byte_tq1(*b) {
                if c < self.cols {
                    buf[c] = t;
                    c += 1;
                }
            }
        }
    }

    pub fn decode_row(&self, r: usize) -> Vec<i8> {
        let mut buf = vec![0i8; self.cols];
        self.decode_row_into(r, &mut buf);
        buf
    }

    /// The scale that actually multiplies the trits in every forward/backward kernel.
    ///
    /// BitNet absmean quantization stores `W_q = γ · trit` with `γ = mean(|W|)`. A matrix packed
    /// from all-zero latents has `γ = 0` and must stay zero; any other matrix uses its `γ`.
    /// Centralised here so CPU, GPU and tests can never disagree about which scale applies.
    pub fn effective_scale(&self) -> f32 {
        self.scale
    }

    /// Unpack to an f32 matrix of trits (diagnostics / weight inspection).
    pub fn unpack(&self) -> Tensor {
        let mut data = Vec::with_capacity(self.rows * self.cols);
        for r in 0..self.rows {
            data.extend(self.decode_row(r).into_iter().map(|v| v as f32));
        }
        Tensor::from_vec(vec![self.rows, self.cols], data)
    }

    /// `y = x · Wᵀ` for f32 activations `x [tokens, cols]` -> `[tokens, rows]`.
    ///
    /// The weight row is decoded once into a scratch buffer; the inner loop is a plain
    /// multiply-add against the trit value. No `f32` copy of the weights is materialised.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.rank(), 2);
        assert_eq!(x.cols(), self.cols, "forward: input width mismatch");
        let tokens = x.rows();
        let (rows, cols) = (self.rows, self.cols);
        let mut out = Tensor::zeros(vec![tokens, rows]);
        let mut wrow = vec![0i8; cols];

        if tokens * rows * cols < PARALLEL_MIN_WORK {
            for r in 0..rows {
                self.decode_row_into(r, &mut wrow);
                for ti in 0..tokens {
                    let xr = x.row(ti);
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += xr[c] * wrow[c] as f32;
                    }
                    out.data[ti * rows + r] = acc * self.scale;
                }
            }
            return out;
        }

        // One token per thread; each output element still sums over `c` in the same order.
        let mut wall = vec![0i8; rows * cols];
        for r in 0..rows {
            self.decode_row_into(r, &mut wrow);
            wall[r * cols..(r + 1) * cols].copy_from_slice(&wrow);
        }
        let gamma = self.scale;
        out.data.par_chunks_mut(rows).enumerate().for_each(|(ti, orow)| {
            let xr = x.row(ti);
            for (r, slot) in orow.iter_mut().enumerate() {
                let wr = &wall[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += xr[c] * wr[c] as f32;
                }
                *slot = acc * gamma;
            }
        });
        out
    }

    /// `x = dy · W` for upstream gradient `dy [tokens, rows]` -> `[tokens, cols]`.
    ///
    /// The trit row is materialised as `f32` once per weight row (the conversion `i8 -> f32` is
    /// exact), and the update is a plain element-wise `out[c] += g · w[c]`. Every output element
    /// is touched by the same sequence of rounded adds as before, so the result is bit-identical
    /// — but the inner loop is now a simple `f32` AXPY that the compiler can vectorise, instead
    /// of doing an int-to-float conversion per token and per column.
    pub fn backward_input(&self, dy: &Tensor) -> Tensor {
        assert_eq!(dy.rank(), 2);
        assert_eq!(dy.cols(), self.rows, "backward_input: grad width mismatch");
        let tokens = dy.rows();
        let (rows, cols) = (self.rows, self.cols);
        let mut out = Tensor::zeros(vec![tokens, cols]);
        let mut wrow = vec![0i8; cols];
        let mut wf = vec![0.0f32; cols];

        if tokens * rows * cols < PARALLEL_MIN_WORK {
            for r in 0..rows {
                self.decode_row_into(r, &mut wrow);
                let gamma = self.scale;
                for (dst, &src) in wf.iter_mut().zip(&wrow) {
                    *dst = src as f32 * gamma;
                }
                for ti in 0..tokens {
                    let g = dy.data[ti * rows + r];
                    if g == 0.0 {
                        continue;
                    }
                    let orow = out.row_mut(ti);
                    for c in 0..cols {
                        orow[c] += g * wf[c];
                    }
                }
            }
            return out;
        }

        // Decode every trit row to f32 once, then give each token to a thread. The rows are
        // still applied in ascending order, so every `out[t, c]` sees the same additions.
        let mut wall = vec![0.0f32; rows * cols];
        for r in 0..rows {
            self.decode_row_into(r, &mut wrow);
            let dst = &mut wall[r * cols..(r + 1) * cols];
            let gamma = self.scale;
            for (d, &src) in dst.iter_mut().zip(&wrow) {
                *d = src as f32 * gamma;
            }
        }
        out.data.par_chunks_mut(cols).enumerate().for_each(|(ti, orow)| {
            for r in 0..rows {
                let g = dy.data[ti * rows + r];
                if g == 0.0 {
                    continue;
                }
                let wr = &wall[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    orow[c] += g * wr[c];
                }
            }
        });
        out
    }

    /// W1.58A8: `y = (x_q · Wᵀ) / x_scale` with exact `i32` accumulation.
    ///
    /// Dispatches to HIP when the `hip` backend is active, otherwise uses the CPU kernel.
    pub fn forward_int8(&self, xq: &Int8Matrix) -> Tensor {
        assert_eq!(xq.cols, self.cols, "forward_int8: input width mismatch");
        crate::backend::dispatch::ternary_gemm_int8(self, xq)
    }
}

/// Build bit-planes (`pos`, `neg`) for a ternary vector; `true` where the value is `+1` / `-1`.
pub fn pack_bitplanes(values: &[i8]) -> (Vec<u64>, Vec<u64>) {
    let words = values.len().div_ceil(64);
    let mut pos = vec![0u64; words];
    let mut neg = vec![0u64; words];
    for (i, &v) in values.iter().enumerate() {
        if v > 0 {
            pos[i / 64] |= 1u64 << (i % 64);
        } else if v < 0 {
            neg[i / 64] |= 1u64 << (i % 64);
        }
    }
    (pos, neg)
}

/// XNOR + popcount dot product of two ternary vectors, accumulated in `i32`.
///
/// ```text
/// dot = popc(x⁺&w⁺) + popc(x⁻&w⁻) − popc(x⁺&w⁻) − popc(x⁻&w⁺)
/// ```
pub fn dot_popcount_planes(xp: &[u64], xn: &[u64], wp: &[u64], wn: &[u64]) -> i32 {
    debug_assert_eq!(xp.len(), xn.len());
    debug_assert_eq!(xp.len(), wp.len());
    debug_assert_eq!(xp.len(), wn.len());
    let mut acc = 0i32;
    for i in 0..xp.len() {
        acc += (xp[i] & wp[i]).count_ones() as i32;
        acc += (xn[i] & wn[i]).count_ones() as i32;
        acc -= (xp[i] & wn[i]).count_ones() as i32;
        acc -= (xn[i] & wp[i]).count_ones() as i32;
    }
    acc
}

/// Popcount dot of row `r` of `w` against a ternary input vector.
pub fn dot_ternary_popcount(w: &TernaryWeights, r: usize, xp: &[u64], xn: &[u64]) -> i32 {
    let words = w.words_per_row();
    let base = r * words;
    dot_popcount_planes(
        xp,
        xn,
        &w.pos[base..base + words],
        &w.neg[base..base + words],
    )
}

/// Cached decode table exposed for kernels that want the same layout.
pub fn decode_table() -> &'static [[i8; 4]; 256] {
    static TABLE: OnceLock<Box<[[i8; 4]; 256]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([[0i8; 4]; 256]);
        for (b, entry) in t.iter_mut().enumerate() {
            *entry = decode_byte_tq1(b as u8);
        }
        t
    })
}

/// Bytes of packed weights versus f32 latent weights (compression ratio, ~20×).
pub fn compression_ratio(cols: usize) -> f32 {
    let packed = cols.div_ceil(TRITS_PER_BYTE) as f32;
    let f32_bytes = (cols * 4) as f32;
    f32_bytes / packed
}
