//! BitNet b1.58 ternary weights: absmean quantization, packing, popcount dot, STE layer.

use aaie::nn::ternary_linear::TernaryLinear;
use aaie::quant::quantize_tokens;
use aaie::rng::Rng;
use aaie::tensor::Tensor;
use aaie::ternary::{
    absmean, compression_ratio, dot_ternary_popcount, pack_bitplanes, quantize_ternary,
    TernaryWeights,
};

fn rand_tensor(rng: &mut Rng, shape: Vec<usize>) -> Tensor {
    let mut t = Tensor::zeros(shape);
    for v in t.data.iter_mut() {
        *v = rng.normal();
    }
    t
}

#[test]
fn absmean_quantization_known_values() {
    let w = Tensor::from_vec(vec![1, 4], vec![1.0, -2.0, 0.5, 0.0]);
    assert!((absmean(&w) - 0.875).abs() < 1e-6);
    let q = quantize_ternary(&w);
    // 1/0.875=1.14 -> +1, -2/0.875=-2.29 -> -1, 0.5/0.875=0.57 -> +1, 0 -> 0
    assert_eq!(q.data, vec![1.0, -1.0, 1.0, 0.0]);
}

#[test]
fn absmean_threshold_is_half_the_scale() {
    // Values inside |0.5*γ| collapse to zero; everything else saturates to ±1.
    let w = Tensor::from_vec(vec![1, 4], vec![2.0, 0.4, -0.4, 1.2]);
    let gamma = absmean(&w); // (2.0 + 0.4 + 0.4 + 1.2)/4 = 1.0
    assert!((gamma - 1.0).abs() < 1e-6);
    assert_eq!(
        quantize_ternary(&w).data,
        vec![1.0, 0.0, 0.0, 1.0],
        "|0.4| < 0.5*γ must quantize to 0"
    );
}

#[test]
fn quantization_is_scale_invariant() {
    let mut rng = Rng::new(31);
    let w = rand_tensor(&mut rng, vec![6, 10]);
    let scaled = w.map(|v| v * 37.0);

    let a = TernaryWeights::from_latent(&w).unpack();
    let b = TernaryWeights::from_latent(&scaled).unpack();
    assert_eq!(a.data, b.data, "absmean quantization must be scale invariant");
}

#[test]
fn packing_roundtrips_2bit_is_2_bits_per_weight() {
    let mut rng = Rng::new(32);
    let rows = 5;
    let cols = 33; // deliberately not a multiple of 4 or 64
    let trits: Vec<i8> = (0..rows * cols)
        .map(|_| {
            let r = rng.next_f32();
            if r < 0.34 {
                -1
            } else if r < 0.67 {
                0
            } else {
                1
            }
        })
        .collect();

    let w = TernaryWeights::from_trits(rows, cols, &trits, 1.0);
    for r in 0..rows {
        for c in 0..cols {
            assert_eq!(w.get(r, c), trits[r * cols + c], "trit {r},{c}");
        }
    }
    assert_eq!(w.packed_bytes(), rows * cols.div_ceil(4));
    assert_eq!(w.bits_per_weight(), 2.0);
    assert!((compression_ratio(65) - 260.0 / 17.0).abs() < 1e-4);
    assert_eq!(w.unpack().data.len(), rows * cols);
}

#[test]
fn popcount_dot_matches_naive_sum() {
    let mut rng = Rng::new(33);
    let len = 70; // crosses a 64-bit word boundary
    let mut w_trits = vec![0i8; len];
    let mut x_trits = vec![0i8; len];
    for i in 0..len {
        w_trits[i] = match rng.below(3) {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        x_trits[i] = match rng.below(3) {
            0 => -1,
            1 => 0,
            _ => 1,
        };
    }
    let naive: i32 = w_trits
        .iter()
        .zip(&x_trits)
        .map(|(a, b)| *a as i32 * *b as i32)
        .sum();

    let (xp, xn) = pack_bitplanes(&x_trits);
    let w = TernaryWeights::from_trits(1, len, &w_trits, 1.0);
    let fast = dot_ternary_popcount(&w, 0, &xp, &xn);
    assert_eq!(fast, naive);
}

#[test]
fn forward_matches_dense_matmul_with_unpacked_trits() {
    let mut rng = Rng::new(34);
    let latent = rand_tensor(&mut rng, vec![7, 12]);
    let w = TernaryWeights::from_latent(&latent);
    let x = rand_tensor(&mut rng, vec![4, 12]);

    let got = w.forward(&x);
    // The effective weight is W_q = gamma * trit, gamma = absmean scale.
    let gamma = w.effective_scale();
    let want = Tensor::matmul_nt(&x, &w.unpack()).map(|v| v * gamma);
    for (a, b) in got.data.iter().zip(&want.data) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn ste_gradients_match_the_reference_formulas() {
    let mut rng = Rng::new(35);
    let mut layer = TernaryLinear::new(5, 9, &mut rng);
    let x = rand_tensor(&mut rng, vec![3, 9]);
    let dy = rand_tensor(&mut rng, vec![3, 5]);

    let y = layer.forward(&x);
    let gamma = layer.wq.effective_scale();
    let expected_y = Tensor::matmul_nt(&x, &layer.wq.unpack()).map(|v| v * gamma);
    for (a, b) in y.data.iter().zip(&expected_y.data) {
        assert!((a - b).abs() < 1e-5);
    }

    let dx = layer.backward(&dy);

    // dL/dx = dy · W_q, W_q = gamma * trit
    let want_dx = Tensor::matmul(&dy, &layer.wq.unpack()).map(|v| v * gamma);
    for (a, b) in dx.data.iter().zip(&want_dx.data) {
        assert!((a - b).abs() < 1e-5, "dx {a} vs {b}");
    }

    // dL/dW = dyᵀ · x (straight-through: the quantizer is identity in the backward pass)
    let want_dw = Tensor::matmul_tn(&dy, &x);
    for (a, b) in layer.grad.iter().zip(&want_dw.data) {
        assert!((a - b).abs() < 1e-5, "dW {a} vs {b}");
    }
}

#[test]
fn refresh_uses_the_updated_latent_weights() {
    let mut rng = Rng::new(36);
    let mut layer = TernaryLinear::new(2, 2, &mut rng);
    layer.latent = Tensor::from_vec(vec![2, 2], vec![3.0, -3.0, 0.01, -0.01]);
    layer.refresh();
    assert_eq!(layer.wq.unpack().data, vec![1.0, -1.0, 0.0, 0.0]);
    assert!((layer.sparsity() - 0.5).abs() < 1e-6);
}

#[test]
fn quantized_forward_agrees_with_f32_forward() {
    let mut rng = Rng::new(37);
    let mut layer = TernaryLinear::new(6, 16, &mut rng);
    let x = rand_tensor(&mut rng, vec![4, 16]);

    let f32_out = layer.forward(&x);
    let int8_out = layer.forward_quantized(&x);
    assert_eq!(quantize_tokens(&x).scales.len(), x.rows());

    let magnitude = f32_out.max_abs();
    let max_err = f32_out
        .data
        .iter()
        .zip(&int8_out.data)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_err < 0.03 * magnitude,
        "W1.58A8 deviates too much: error {max_err} vs magnitude {magnitude}"
    );
}

#[test]
fn unquantized_layer_of_zeros_is_stable() {
    let mut rng = Rng::new(38);
    let mut layer = TernaryLinear::new(3, 3, &mut rng);
    layer.latent = Tensor::zeros(vec![3, 3]);
    layer.refresh();
    let out = layer.forward(&Tensor::zeros(vec![2, 3]));
    assert!(out.data.iter().all(|v| v.is_finite() && *v == 0.0));
}
