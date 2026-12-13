//! Tensor and GEMM kernel tests.

use aaie::rng::Rng;
use aaie::tensor::{matmul_naive, Tensor};

fn rand_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Tensor {
    let mut t = Tensor::zeros(vec![rows, cols]);
    for v in t.data.iter_mut() {
        *v = rng.normal();
    }
    t
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.shape, b.shape);
    a.data
        .iter()
        .zip(&b.data)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn blocked_matmul_matches_naive_oracle() {
    let mut rng = Rng::new(11);
    for &(m, k, n) in &[(1, 1, 1), (3, 5, 7), (16, 32, 12), (33, 47, 65)] {
        let a = rand_matrix(&mut rng, m, k);
        let b = rand_matrix(&mut rng, k, n);
        let fast = Tensor::matmul(&a, &b);
        let slow = matmul_naive(&a, &b);
        assert!(
            max_abs_diff(&fast, &slow) < 1e-4,
            "matmul mismatch for {m}x{k}x{n}"
        );
    }
}

#[test]
fn matmul_nt_equals_naive_with_transposed_b() {
    let mut rng = Rng::new(12);
    let m = 6;
    let k = 9;
    let n = 4;
    let a = rand_matrix(&mut rng, m, k);
    let b = rand_matrix(&mut rng, n, k);
    let got = Tensor::matmul_nt(&a, &b);
    let want = matmul_naive(&a, &b.transpose());
    assert!(max_abs_diff(&got, &want) < 1e-4);
}

#[test]
fn matmul_tn_equals_naive_with_transposed_a() {
    let mut rng = Rng::new(13);
    let k = 7;
    let m = 5;
    let n = 3;
    let a = rand_matrix(&mut rng, k, m);
    let b = rand_matrix(&mut rng, k, n);
    let got = Tensor::matmul_tn(&a, &b);
    let want = matmul_naive(&a.transpose(), &b);
    assert!(max_abs_diff(&got, &want) < 1e-4);
}

#[test]
fn transpose_roundtrip() {
    let mut rng = Rng::new(14);
    let a = rand_matrix(&mut rng, 4, 7);
    assert_eq!(a.transpose().transpose(), a);
    assert_eq!(a.transpose().shape, vec![7, 4]);
}

#[test]
fn bf16_roundtrip_is_within_bfloat_resolution() {
    let mut rng = Rng::new(15);
    let a = rand_matrix(&mut rng, 8, 8);
    let r = a.to_bf16_roundtrip();
    // BF16 keeps 8 significand bits -> relative error <= 2^-9 for round-to-nearest.
    for (x, y) in a.data.iter().zip(&r.data) {
        if x.abs() > 1e-6 {
            let rel = (x - y).abs() / x.abs();
            assert!(rel <= 1.0 / 128.0, "bf16 relative error {rel} too large");
        }
    }
}

#[test]
fn arithmetic_and_views() {
    let a = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(a.row(1), &[4.0, 5.0, 6.0]);
    assert_eq!(a.sum(), 21.0);
    assert_eq!(a.max_abs(), 6.0);
    assert_eq!(a.argmax_in_row(1), 2);
    let b = a.add(&a);
    assert_eq!(b.sum(), 42.0);
    let c = a.sub(&a);
    assert_eq!(c.sum(), 0.0);
    assert_eq!(a.mul(&a).sum(), 91.0);
    assert_eq!(a.reshape(vec![3, 2]).row(2), &[5.0, 6.0]);
}

#[test]
fn matmul_handles_zero_weights() {
    let a = Tensor::zeros(vec![3, 4]);
    let b = Tensor::filled(vec![4, 2], 7.0);
    let c = Tensor::matmul(&a, &b);
    assert!(c.data.iter().all(|v| *v == 0.0));
}
