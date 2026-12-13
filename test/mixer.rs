//! Causal convolution mixer: causality, stepwise/batched equivalence, and finite-difference
//! checks of the hand-written backward pass.

use aaie::mixer::{fwht_inplace, CausalConvMixer, MixerConfig, DEFAULT_DILATIONS, TAPS};
use aaie::rng::Rng;
use aaie::tensor::Tensor;

fn cfg() -> MixerConfig {
    MixerConfig {
        d_model: 8,
        dilations: DEFAULT_DILATIONS,
        tap_gate: false,
        pool_levels: 0,
        pool_stride: aaie::mixer::DEFAULT_POOL_STRIDE,
    }
}

fn gated_cfg() -> MixerConfig {
    MixerConfig {
        tap_gate: true,
        ..cfg()
    }
}

fn rnd_tensor(rows: usize, cols: usize, seed: u64, scale: f32) -> Tensor {
    let mut rng = Rng::new(seed);
    let mut t = Tensor::zeros(vec![rows, cols]);
    for v in t.data.iter_mut() {
        *v = rng.normal() * scale;
    }
    t
}

#[test]
fn fwht_is_its_own_inverse_up_to_the_length() {
    let n = 8usize;
    let original: Vec<f32> = (0..n).map(|i| i as f32 - 3.5).collect();
    let mut buf = original.clone();
    fwht_inplace(&mut buf);
    fwht_inplace(&mut buf);
    for (a, b) in original.iter().zip(&buf) {
        assert!(
            (a * n as f32 - b).abs() < 1e-4,
            "H·H must be {n}·I: {a} vs {b}"
        );
    }
}

#[test]
fn stepwise_matches_the_batched_forward_exactly() {
    let mut mixer = CausalConvMixer::new(cfg(), &mut Rng::new(11));
    let x = rnd_tensor(9, cfg().d_model, 12, 0.7);

    let batched = mixer.forward(&x);

    mixer.reset_state();
    for ti in 0..x.rows() {
        let row = Tensor::from_vec(vec![1, cfg().d_model], x.row(ti).to_vec());
        let step = mixer.forward_stateful(&row);
        for (j, (a, b)) in batched.row(ti).iter().zip(step.row(0)).enumerate() {
            assert_eq!(
                a, b,
                "token {ti} channel {j}: batched {a} vs stepwise {b}"
            );
        }
    }
}

#[test]
fn output_ignores_tokens_beyond_the_largest_tap() {
    // Largest tap is 32, so y_t must not depend on x_s with t - s > 32.
    let mut mixer = CausalConvMixer::new(cfg(), &mut Rng::new(21));
    let mut x = rnd_tensor(40, cfg().d_model, 22, 0.5);

    let base = mixer.forward(&x);
    x.data[..cfg().d_model].iter_mut().for_each(|v| *v += 100.0);
    let changed = mixer.forward(&x);

    for (a, b) in base.row(33).iter().zip(changed.row(33)) {
        assert_eq!(a, b, "token 0 is 33 steps back: it must not matter at t=33");
    }
    // Sanity: the same change must matter one step later.
    let moved = base
        .row(1)
        .iter()
        .zip(changed.row(1))
        .any(|(a, b)| (a - b).abs() > 1e-6);
    assert!(moved, "the tap on the previous token must matter at t=1");
}

/// Loss `Σ out·dy` — its gradient w.r.t. `out` is exactly `dy`.
fn probe_loss(mixer: &mut CausalConvMixer, x: &Tensor, dy: &Tensor) -> f32 {
    let out = mixer.forward(x);
    out.data.iter().zip(&dy.data).map(|(a, b)| a * b).sum()
}

fn check_taps(
    mixer: &mut CausalConvMixer,
    x: &Tensor,
    dy: &Tensor,
    analytic: &[f32],
    name: &str,
    is_gate: bool,
    eps: f32,
    tol: f32,
) {
    let n = analytic.len();
    let stride = (n / 8).max(1);
    for i in (0..n).step_by(stride).take(8) {
        let w = if is_gate {
            &mut mixer.gate_w
        } else {
            &mut mixer.val_w
        };
        let original = w.data[i];

        w.data[i] = original + eps;
        let plus = probe_loss(mixer, x, dy);
        let w = if is_gate {
            &mut mixer.gate_w
        } else {
            &mut mixer.val_w
        };
        w.data[i] = original - eps;
        let minus = probe_loss(mixer, x, dy);
        let w = if is_gate {
            &mut mixer.gate_w
        } else {
            &mut mixer.val_w
        };
        w.data[i] = original;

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
    let mut mixer = CausalConvMixer::new(cfg(), &mut Rng::new(31));
    let x = rnd_tensor(6, cfg().d_model, 32, 0.8);
    let dy = rnd_tensor(6, cfg().d_model, 33, 0.5);

    let _ = mixer.forward(&x);
    let _ = mixer.backward(&dy);

    let g_gate = mixer.gate_grad.clone();
    let g_val = mixer.val_grad.clone();
    let g_gain = mixer.gain_grad.clone();

    let eps = 1e-2;
    let tol = 2e-1;
    check_taps(&mut mixer, &x, &dy, &g_gate, "gate_w", true, eps, tol);
    check_taps(&mut mixer, &x, &dy, &g_val, "val_w", false, eps, tol);

    for i in 0..g_gain.len() {
        let original = mixer.gain.data[i];
        mixer.gain.data[i] = original + eps;
        let plus = probe_loss(&mut mixer, &x, &dy);
        mixer.gain.data[i] = original - eps;
        let minus = probe_loss(&mut mixer, &x, &dy);
        mixer.gain.data[i] = original;

        let numeric = (plus - minus) / (2.0 * eps);
        let diff = (numeric - g_gain[i]).abs();
        assert!(
            diff <= tol * numeric.abs().max(1.0),
            "gain[{i}]: numeric {numeric} vs analytic {} (diff {diff})",
            g_gain[i]
        );
    }
}

#[test]
fn window_size_is_independent_of_sequence_length() {
    let mut mixer = CausalConvMixer::new(cfg(), &mut Rng::new(41));
    let expected = cfg().window_len() * cfg().d_model;
    assert_eq!(mixer.state_len(), expected);

    for t in [1usize, 5, 30] {
        let x = Tensor::filled(vec![t, cfg().d_model], 0.1);
        let _ = mixer.forward_stateful(&x);
        assert_eq!(mixer.state_len(), expected);
        assert_eq!(mixer.snapshot_state().len(), expected);
    }
}

#[test]
fn reset_clears_the_window() {
    let mut mixer = CausalConvMixer::new(cfg(), &mut Rng::new(51));
    let x = Tensor::filled(vec![4, cfg().d_model], 0.9);
    let first = mixer.forward_stateful(&x);

    let _ = mixer.forward_stateful(&Tensor::filled(vec![20, cfg().d_model], 0.4));
    mixer.reset_state();
    let again = mixer.forward_stateful(&x);

    for (a, b) in first.data.iter().zip(&again.data) {
        assert_eq!(a, b, "reset_state must clear every tap");
    }
    assert_eq!(mixer.gate_w.rows(), cfg().d_model);
    assert_eq!(mixer.gate_w.cols(), TAPS);
}

#[test]
fn tap_gate_starts_as_the_plain_convolution() {
    let x = rnd_tensor(7, 8, 0x5EED, 0.6);
    let plain = CausalConvMixer::new(cfg(), &mut Rng::new(61)).forward(&x);
    let gated = CausalConvMixer::new(gated_cfg(), &mut Rng::new(61)).forward(&x);
    for (i, (a, b)) in plain.data.iter().zip(&gated.data).enumerate() {
        assert_eq!(
            a, b,
            "sel_w = 0 must give r = 2σ(0) = 1 exactly, mismatch at {i}"
        );
    }
}

#[test]
fn tap_gate_stepwise_matches_the_batched_forward() {
    let mut mixer = CausalConvMixer::new(gated_cfg(), &mut Rng::new(71));
    let mut rng = Rng::new(701);
    for v in mixer.sel_w.data.iter_mut() {
        *v = rng.normal();
    }
    let x = rnd_tensor(11, 8, 72, 0.8);
    let batched = mixer.forward(&x);

    mixer.reset_state();
    for ti in 0..x.rows() {
        let row = Tensor::from_vec(vec![1, 8], x.row(ti).to_vec());
        let step = mixer.forward_stateful(&row);
        for (a, b) in batched.row(ti).iter().zip(step.row(0)) {
            assert_eq!(a, b, "token {ti}: batched vs stepwise");
        }
    }
}

#[test]
fn tap_gate_gradient_matches_finite_differences() {
    let mut mixer = CausalConvMixer::new(gated_cfg(), &mut Rng::new(81));
    let mut rng = Rng::new(801);
    for v in mixer.sel_w.data.iter_mut() {
        *v = rng.normal();
    }
    let x = rnd_tensor(6, 8, 82, 0.7);
    let dy = rnd_tensor(6, 8, 83, 0.5);

    let _ = mixer.forward(&x);
    let _ = mixer.backward(&dy);
    let analytic = mixer.sel_grad.clone();

    let eps = 1e-2f32;
    let tol = 3e-1f32;
    for i in 0..analytic.len() {
        let original = mixer.sel_w.data[i];
        mixer.sel_w.data[i] = original + eps;
        let plus = probe_loss(&mut mixer, &x, &dy);
        mixer.sel_w.data[i] = original - eps;
        let minus = probe_loss(&mut mixer, &x, &dy);
        mixer.sel_w.data[i] = original;

        let numeric = (plus - minus) / (2.0 * eps);
        let diff = (numeric - analytic[i]).abs();
        assert!(
            diff <= tol * numeric.abs().max(1.0),
            "sel_w[{i}]: numeric {numeric} vs analytic {} (diff {diff})",
            analytic[i]
        );
    }
}

#[test]
fn config_rejects_a_non_power_of_two_width() {
    let bad = MixerConfig {
        d_model: 12,
        dilations: DEFAULT_DILATIONS,
        tap_gate: false,
        pool_levels: 0,
        pool_stride: aaie::mixer::DEFAULT_POOL_STRIDE,
    };
    let result = std::panic::catch_unwind(|| bad.assert_valid());
    assert!(result.is_err(), "d_model=12 must be rejected");
}
