//! Per-token int8 activation quantization — the **A8** of W1.58A8 (AGENTS.md §1.3).
//!
//! absmax scheme, one scale per token (row):
//!
//! ```text
//! scale = 127 / max(|x|)
//! q     = clamp(round(x * scale), -128, 127)
//! x'    = q / scale
//! ```
//!
//! With ternary `{-1,0,+1}` weights the products `q * w` are exact integers, so the whole
//! dot product can be accumulated in `i32` with no additional rounding: the only accuracy loss
//! comes from quantizing the activation itself. That property is what makes the int8 path worth
//! building — it is verified in `test/quant_activations.rs`.

use crate::tensor::Tensor;

/// A matrix of int8 activations with one absmax scale per row (token).
#[derive(Clone, Debug)]
pub struct Int8Matrix {
    pub rows: usize,
    pub cols: usize,
    /// One dequantization scale per row. `0.0` means "this row was all zeros".
    pub scales: Vec<f32>,
    /// Row-major quantized values.
    pub data: Vec<i8>,
}

impl Int8Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            scales: vec![0.0; rows],
            data: vec![0; rows * cols],
        }
    }

    pub fn row(&self, i: usize) -> &[i8] {
        &self.data[i * self.cols..i * self.cols + self.cols]
    }

    pub fn row_mut(&mut self, i: usize) -> &mut [i8] {
        &mut self.data[i * self.cols..i * self.cols + self.cols]
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

/// `127 / max(|x|)`, or `0.0` for an all-zero slice.
pub fn absmax_scale(x: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    if m == 0.0 {
        0.0
    } else {
        127.0 / m
    }
}

/// Quantize one row in place into `out`, returning the row's scale.
pub fn quantize_row(x: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(x.len(), out.len());
    let scale = absmax_scale(x);
    if scale == 0.0 {
        out.fill(0);
        return 0.0;
    }
    for (dst, &v) in out.iter_mut().zip(x) {
        let q = (v * scale).round();
        *dst = q.clamp(-128.0, 127.0) as i8;
    }
    scale
}

/// Dequantize a row into `out` using `scale`.
pub fn dequantize_row(q: &[i8], scale: f32, out: &mut [f32]) {
    assert_eq!(q.len(), out.len());
    if scale == 0.0 {
        out.fill(0.0);
        return;
    }
    for (dst, &v) in out.iter_mut().zip(q) {
        *dst = v as f32 / scale;
    }
}

/// Quantize every row (token) of a `[rows, cols]` tensor independently.
pub fn quantize_tokens(x: &Tensor) -> Int8Matrix {
    assert_eq!(x.rank(), 2, "quantize_tokens expects [tokens, features]");
    let (rows, cols) = (x.rows(), x.cols());
    let mut out = Int8Matrix::new(rows, cols);
    for i in 0..rows {
        let scale = quantize_row(x.row(i), out.row_mut(i));
        out.scales[i] = scale;
    }
    out
}

/// Reconstruct an f32 tensor from its int8 form.
pub fn dequantize_tokens(q: &Int8Matrix) -> Tensor {
    let mut out = Tensor::zeros(vec![q.rows, q.cols]);
    for i in 0..q.rows {
        dequantize_row(q.row(i), q.scales[i], out.row_mut(i));
    }
    out
}

/// Exact integer dot product of two int8 rows. Accumulates in `i32`.
pub fn dot_i8_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b) {
        acc += x as i32 * y as i32;
    }
    acc
}

/// Exact integer dot product, vectorised when the CPU supports it.
///
/// Returns the **same** value as [`dot_i8_i8`] for every input: the fast path works in exact
/// integers, so there is no tolerance to argue about.
pub fn dot_i8_i8_fast(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_supported() {
            // SAFETY: AVX2 was detected at runtime; both slices have the same length.
            return unsafe { dot_i8_i8_avx2(a, b) };
        }
    }
    dot_i8_i8(a, b)
}

/// Name of the integer dot kernel this build will use (`"avx2"` or `"scalar"`).
pub fn simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_supported() {
            return "avx2 (maddubs, exact i32)";
        }
    }
    "scalar (no SIMD path on this target)"
}

#[cfg(target_arch = "x86_64")]
fn avx2_supported() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

/// AVX2 dot: `Σ (q+128)·w − 128·Σw`, computed exactly.
///
/// `_mm256_maddubs_epi16` multiplies unsigned bytes by signed bytes, so the activation is
/// biased by `+128` (it is never negative) and the bias is removed at the end with a single
/// precomputed sum over the weight row. Each pairwise product is at most `255·1` and each pair
/// sums to at most `510`, far below `i16::MAX` — no saturation can occur, so the result is
/// bit-equal to the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let chunks = n / 32;
    let bias = _mm256_set1_epi8(i8::MIN); // xor with MIN == subtract 128 as u8
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();

    for i in 0..chunks {
        let q = _mm256_loadu_si256(a.as_ptr().add(i * 32) as *const __m256i);
        let w = _mm256_loadu_si256(b.as_ptr().add(i * 32) as *const __m256i);
        let q = _mm256_xor_si256(q, bias);
        let pairs = _mm256_maddubs_epi16(q, w);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
    }

    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum: i32 = lanes.iter().sum();

    let head = chunks * 32;
    let mut wsum = 0i32;
    for &v in &b[..head] {
        wsum += v as i32;
    }
    sum -= 128 * wsum;

    for i in head..n {
        sum += a[i] as i32 * b[i] as i32;
    }
    sum
}

/// Maximum absolute quantization error for a row with the given absmax scale.
///
/// Half a quantization step, or `0.0` for an all-zero row.
pub fn max_quant_error(scale: f32) -> f32 {
    if scale == 0.0 {
        0.0
    } else {
        0.5 / scale
    }
}
