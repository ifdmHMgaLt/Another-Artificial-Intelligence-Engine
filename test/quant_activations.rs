//! W1.58A8 activation quantization: absmax per-token int8.

use aaie::quant::{
    absmax_scale, dequantize_tokens, dot_i8_i8, dot_i8_i8_fast, max_quant_error, quantize_row,
    quantize_tokens, simd_backend,
};
use aaie::rng::Rng;
use aaie::tensor::Tensor;
use aaie::ternary::TernaryWeights;

#[test]
fn absmax_scale_is_127_over_max() {
    assert_eq!(absmax_scale(&[1.0, -2.0, 0.5]), 63.5);
    assert_eq!(absmax_scale(&[0.0, 0.0]), 0.0, "all-zero row has no scale");
}

#[test]
fn quantization_error_is_bounded_by_half_a_step() {
    let mut rng = Rng::new(21);
    for &len in &[1usize, 5, 64, 257] {
        let mut x = vec![0.0f32; len];
        for v in x.iter_mut() {
            *v = rng.normal() * 3.5;
        }
        let mut q = vec![0i8; len];
        let scale = quantize_row(&x, &mut q);
        let mut deq = vec![0.0f32; len];
        aaie::quant::dequantize_row(&q, scale, &mut deq);
        let bound = max_quant_error(scale) + 1e-6;
        for (a, b) in x.iter().zip(&deq) {
            assert!(
                (a - b).abs() <= bound,
                "error {} exceeds bound {bound} (len {len})",
                (a - b).abs()
            );
        }
    }
}

#[test]
fn all_zero_row_quantizes_to_zeros() {
    let x = vec![0.0f32; 8];
    let mut q = vec![9i8; 8];
    let scale = quantize_row(&x, &mut q);
    assert_eq!(scale, 0.0);
    assert!(q.iter().all(|&v| v == 0));
}

#[test]
fn representable_values_are_exact() {
    // absmax 63.5 -> scale 2.0 -> every value is exactly 0.5 * q
    let x = vec![0.0f32, 1.0, -1.0, 63.5, -63.5, 31.5];
    let mut q = vec![0i8; x.len()];
    let scale = quantize_row(&x, &mut q);
    assert_eq!(scale, 2.0);
    assert_eq!(q, vec![0, 2, -2, 127, -127, 63]);
    let mut deq = vec![0.0f32; x.len()];
    aaie::quant::dequantize_row(&q, scale, &mut deq);
    assert_eq!(deq, x);
}

#[test]
fn per_token_scales_are_independent() {
    let x = Tensor::from_vec(vec![2, 3], vec![1.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
    let q = quantize_tokens(&x);
    assert!((q.scales[0] - 127.0).abs() < 1e-4);
    assert!((q.scales[1] - 1.27).abs() < 1e-4);
    // The small row still uses the full int8 range.
    assert_eq!(q.row(0)[0], 127);
    assert_eq!(q.row(1)[0], 127);
    let deq = dequantize_tokens(&q);
    assert!((deq.data[0] - 1.0).abs() < 1e-5);
    assert!((deq.data[3] - 100.0).abs() < 1e-3);
}

#[test]
fn int8_times_ternary_is_exact_in_i32() {
    let mut rng = Rng::new(22);
    let rows = 3;
    let cols = 40;
    let mut latent = Tensor::zeros(vec![rows, cols]);
    for v in latent.data.iter_mut() {
        *v = rng.normal();
    }
    let w = TernaryWeights::from_latent(&latent);

    let mut x = Tensor::zeros(vec![2, cols]);
    for v in x.data.iter_mut() {
        *v = rng.normal() * 5.0;
    }
    let xq = quantize_tokens(&x);
    let got = w.forward_int8(&xq);

    let trits = w.unpack();
    for t in 0..2 {
        for r in 0..rows {
            let mut acc = 0i32;
            for c in 0..cols {
                acc += xq.row(t)[c] as i32 * trits.data[r * cols + c] as i32;
            }
            let want = acc as f32 / xq.scales[t] * w.effective_scale();
            assert_eq!(
                got.data[t * rows + r].to_bits(),
                want.to_bits(),
                "int8 ternary GEMM must be exact for token {t} row {r}"
            );
        }
    }
}

#[test]
fn int8_path_stays_close_to_f32_path() {
    let mut rng = Rng::new(23);
    let rows = 5;
    let cols = 64;
    let mut latent = Tensor::zeros(vec![rows, cols]);
    for v in latent.data.iter_mut() {
        *v = rng.normal();
    }
    let w = TernaryWeights::from_latent(&latent);

    let mut x = Tensor::zeros(vec![8, cols]);
    for v in x.data.iter_mut() {
        *v = rng.normal();
    }
    let f32_out = w.forward(&x);
    let int8_out = w.forward_int8(&quantize_tokens(&x));

    // Per-element relative error is the wrong metric here: outputs that cancel to ~0 have no
    // meaningful relative error. What matters is the error relative to the *scale* of the row.
    let magnitude = f32_out.max_abs();
    let max_err = f32_out
        .data
        .iter()
        .zip(&int8_out.data)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_err < 0.02 * magnitude,
        "int8 GEMM error {max_err} is more than 2% of the output magnitude {magnitude}"
    );
}

/// The vectorised dot must be bit-equal to the scalar one, including the tail that does not
/// fill a 32-lane block.
#[test]
fn fast_dot_matches_the_scalar_dot_exactly() {
    let mut rng = Rng::new(77);
    for &len in &[1usize, 7, 31, 32, 33, 64, 100, 512] {
        for _ in 0..8 {
            let a: Vec<i8> = (0..len).map(|_| rng.below(256) as i8).collect();
            let b: Vec<i8> = (0..len).map(|_| (rng.below(3) as i32 - 1) as i8).collect();
            assert_eq!(
                dot_i8_i8_fast(&a, &b),
                dot_i8_i8(&a, &b),
                "len {len} ({})",
                simd_backend()
            );
        }
    }

    // Extremes: no i16 saturation is allowed anywhere in the fast path.
    let a = vec![i8::MIN; 1024];
    let b = vec![-1i8; 1024];
    assert_eq!(dot_i8_i8_fast(&a, &b), 128 * 1024);
    let a = vec![i8::MAX; 1024];
    let b = vec![1i8; 1024];
    assert_eq!(dot_i8_i8_fast(&a, &b), 127 * 1024);
}

#[test]
fn dot_i8_i8_is_exact() {
    let a = [127i8, -128, 3, 0];
    let b = [2i8, 1, -4, 99];
    assert_eq!(dot_i8_i8(&a, &b), 127 * 2 - 128 - 12);
}
