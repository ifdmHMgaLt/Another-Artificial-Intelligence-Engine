//! CPU reference kernels.
//!
//! These are the definitions of correctness: every HIP kernel must reproduce them. They are
//! intentionally written as straightforward loops (no intrinsics, no BLAS) so that a mismatch on
//! GPU points at the GPU kernel and not at a clever CPU optimisation.

use rayon::prelude::*;

use crate::quant::{dot_i8_i8_fast, Int8Matrix};
use crate::tensor::Tensor;
use crate::ternary::TernaryWeights;

/// Below this many trit-multiply-adds the per-thread setup costs more than it saves.
const PARALLEL_MIN_WORK: usize = 1 << 18;

/// W1.58A8 GEMM on the CPU: `y[t, o] = (Σ_i q[t,i] · W[o,i]) / scale[t]`.
///
/// Because trits are exactly `{-1,0,+1}`, the `i32` accumulation is exact — the only error is
/// the activation quantization done by [`crate::quant`].
pub fn ternary_gemm_int8(w: &TernaryWeights, xq: &Int8Matrix) -> Tensor {
    let tokens = xq.rows;
    let rows = w.rows;
    let cols = w.cols;
    assert_eq!(xq.cols, cols, "ternary_gemm_int8: width mismatch");
    let wgamma = w.effective_scale();
    let mut out = Tensor::zeros(vec![tokens, rows]);
    let mut wrow = vec![0i8; cols];

    if tokens * rows * cols < PARALLEL_MIN_WORK {
        for r in 0..rows {
            w.decode_row_into(r, &mut wrow);
            for ti in 0..tokens {
                let acc = dot_i8_i8_fast(xq.row(ti), &wrow);
                let scale = xq.scales[ti];
                out.data[ti * rows + r] = if scale == 0.0 { 0.0 } else { acc as f32 / scale * wgamma };
            }
        }
        return out;
    }

    // Decode the trits once, then run one token per thread. Integer dots are exact, so the
    // result is bit-identical to the serial loop above no matter how the rows are split.
    let mut wall = vec![0i8; rows * cols];
    for r in 0..rows {
        w.decode_row_into(r, &mut wrow);
        wall[r * cols..(r + 1) * cols].copy_from_slice(&wrow);
    }
    out.data
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(ti, orow)| {
            let xr = xq.row(ti);
            let scale = xq.scales[ti];
            for (r, slot) in orow.iter_mut().enumerate() {
                let acc = dot_i8_i8_fast(xr, &wall[r * cols..(r + 1) * cols]);
                *slot = if scale == 0.0 { 0.0 } else { acc as f32 / scale * wgamma };
            }
        });
    out
}
