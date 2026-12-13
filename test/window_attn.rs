//! Window memory (content-addressed mixer): causality, stepwise/batched equivalence, gradients.

use aaie::rng::Rng;
use aaie::tensor::Tensor;
use aaie::window_attn::{MemoryConfig, WindowMemory};

fn cfg() -> MemoryConfig {
    MemoryConfig {
        d_model: 8,
        window: 5,
    }
}

fn rnd(rows: usize, cols: usize, seed: u64, scale: f32) -> Tensor {
    let mut rng = Rng::new(seed);
    let mut t = Tensor::zeros(vec![rows, cols]);
    for v in t.data.iter_mut() {
        *v = rng.normal() * scale;
    }
    t
}

#[test]
fn stepwise_matches_the_batched_forward_exactly() {
    let mut m = WindowMemory::new(cfg(), &mut Rng::new(11));
    let x = rnd(13, cfg().d_model, 12, 0.8);
    let batched = m.forward(&x);

    m.reset_state();
    for t in 0..x.rows() {
        let step = m.forward_stateful(&Tensor::from_vec(vec![1, 8], x.row(t).to_vec()));
        for (a, b) in batched.row(t).iter().zip(step.row(0)) {
            assert_eq!(a, b, "token {t}: batched vs stepwise");
        }
    }
}

#[test]
fn tokens_outside_the_window_do_not_matter() {
    let mut m = WindowMemory::new(cfg(), &mut Rng::new(21));
    let mut x = rnd(12, cfg().d_model, 22, 0.6);
    let base = m.forward(&x);

    x.data[..8].iter_mut().for_each(|v| *v += 50.0);
    let changed = m.forward(&x);

    let w = cfg().window;
    // Row `w` sees rows 1..=w, so row 0 is out of range.
    for (a, b) in base.row(w).iter().zip(changed.row(w)) {
        assert_eq!(a, b, "distance {w} is outside the window");
    }
    let affected = base
        .row(w - 1)
        .iter()
        .zip(changed.row(w - 1))
        .any(|(a, b)| (a - b).abs() > 1e-6);
    assert!(affected, "distance {} must still matter", w - 1);
}

#[test]
fn window_of_one_is_a_projection() {
    // With a single key the softmax is exactly 1, so the mixer must be y = Wo·(Wv·x).
    let one = MemoryConfig {
        d_model: 8,
        window: 1,
    };
    let mut m = WindowMemory::new(one, &mut Rng::new(31));
    let x = rnd(4, 8, 32, 0.7);
    let y = m.forward(&x);

    for t in 0..x.rows() {
        let mut v = vec![0.0f32; 8];
        for o in 0..8 {
            let mut acc = 0.0f32;
            for i in 0..8 {
                acc += x.data[t * 8 + i] * m.wv.data[o * 8 + i];
            }
            v[o] = acc;
        }
        for c in 0..8 {
            let mut acc = 0.0f32;
            for i in 0..8 {
                acc += v[i] * m.wo.data[c * 8 + i];
            }
            assert!(
                (y.data[t * 8 + c] - acc).abs() < 1e-4,
                "row {t} channel {c}: {} vs {acc}",
                y.data[t * 8 + c]
            );
        }
    }
}

#[test]
fn reset_state_clears_the_window() {
    let mut m = WindowMemory::new(cfg(), &mut Rng::new(41));
    let x = Tensor::filled(vec![3, 8], 0.9);
    let first = m.forward_stateful(&x);
    let _ = m.forward_stateful(&Tensor::filled(vec![10, 8], 0.3));
    m.reset_state();
    let again = m.forward_stateful(&x);
    for (a, b) in first.data.iter().zip(&again.data) {
        assert_eq!(a, b, "reset_state must clear the window");
    }
    // `window - 1` past rows plus the "filled" counter.
    assert_eq!(m.state_len(), 4 * 8 + 1);
}

/// Loss `Σ out·dy` — its gradient w.r.t. `out` is exactly `dy`.
fn probe_loss(m: &mut WindowMemory, x: &Tensor, dy: &Tensor) -> f32 {
    let out = m.forward(x);
    out.data.iter().zip(&dy.data).map(|(a, b)| a * b).sum()
}

fn check_param(
    m: &mut WindowMemory,
    x: &Tensor,
    dy: &Tensor,
    name: &str,
    analytic: &[f32],
    perturb: fn(&mut WindowMemory) -> &mut Tensor,
    sample: usize,
    tol: f32,
) {
    let eps = 1e-2f32;
    let n = analytic.len();
    let stride = (n / sample).max(1);
    for i in (0..n).step_by(stride).take(sample) {
        let original = perturb(m).data[i];
        perturb(m).data[i] = original + eps;
        let plus = probe_loss(m, x, dy);
        perturb(m).data[i] = original - eps;
        let minus = probe_loss(m, x, dy);
        perturb(m).data[i] = original;

        let numeric = (plus - minus) / (2.0 * eps);
        let diff = (numeric - analytic[i]).abs();
        assert!(
            diff <= tol * numeric.abs().max(1.0),
            "{name}[{i}]: numeric {numeric} vs analytic {} (diff {diff})",
            analytic[i]
        );
    }
}

#[test]
fn analytic_backward_matches_finite_differences() {
    let mut m = WindowMemory::new(cfg(), &mut Rng::new(51));
    let x = rnd(7, 8, 52, 0.8);
    let dy = rnd(7, 8, 53, 0.5);

    let _ = m.forward(&x);
    let _ = m.backward(&dy);

    let g_q = m.wq_grad.clone();
    let g_k = m.wk_grad.clone();
    let g_v = m.wv_grad.clone();
    let g_o = m.wo_grad.clone();
    let g_b = m.rel_bias_grad.clone();

    let tol = 3e-1f32;
    check_param(&mut m, &x, &dy, "wq", &g_q, |m| &mut m.wq, 8, tol);
    check_param(&mut m, &x, &dy, "wk", &g_k, |m| &mut m.wk, 8, tol);
    check_param(&mut m, &x, &dy, "wv", &g_v, |m| &mut m.wv, 8, tol);
    check_param(&mut m, &x, &dy, "wo", &g_o, |m| &mut m.wo, 8, tol);
    check_param(&mut m, &x, &dy, "rel_bias", &g_b, |m| &mut m.rel_bias, 5, tol);
}

#[test]
fn config_rejects_a_zero_window() {
    let bad = MemoryConfig {
        d_model: 8,
        window: 0,
    };
    let result = std::panic::catch_unwind(|| bad.assert_valid());
    assert!(result.is_err(), "window = 0 must be rejected");
}
