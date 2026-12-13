//! Pooled far-memory mixer: zero-init equivalence, causality, stateful equivalence,
//! and finite-difference checks of pooled gradients.

use aaie::mixer::{CausalConvMixer, MixerConfig, DEFAULT_DILATIONS, DEFAULT_POOL_STRIDE, TAPS};
use aaie::rng::Rng;
use aaie::tensor::Tensor;

fn cfg(pool_levels: usize) -> MixerConfig {
    MixerConfig {
        d_model: 8,
        dilations: DEFAULT_DILATIONS,
        tap_gate: false,
        pool_levels,
        pool_stride: DEFAULT_POOL_STRIDE,
    }
}

/// Small-reach config so pooled blocks land inside a short test sequence.
fn cfg_small(pool_levels: usize) -> MixerConfig {
    MixerConfig {
        d_model: 8,
        dilations: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        tap_gate: false,
        pool_levels,
        pool_stride: 2,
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

/// Loss `Σ out·dy` — its gradient w.r.t. `out` is exactly `dy`.
fn probe_loss(mixer: &mut CausalConvMixer, x: &Tensor, dy: &Tensor) -> f32 {
    let out = mixer.forward(x);
    out.data.iter().zip(&dy.data).map(|(a, b)| a * b).sum()
}

#[test]
fn zero_pool_columns_match_the_plain_mixer_exactly() {
    // Pool columns init at zero, so enabling the pool on a fresh mixer must not change
    // outputs — this is what keeps old checkpoints behaviour-identical after restore.
    let plain = CausalConvMixer::new(cfg(0), &mut Rng::new(31));
    let mut pooled = CausalConvMixer::new(cfg(3), &mut Rng::new(31));
    let x = rnd_tensor(40, 8, 32, 0.5);
    // Same RNG seed: sparse columns are identical; pool columns are zero in `pooled`.
    let a = {
        let mut m = CausalConvMixer::new(cfg(0), &mut Rng::new(31));
        m.forward(&x)
    };
    let b = pooled.forward(&x);
    assert_eq!(plain.gate_w.data.len(), 8 * TAPS);
    assert_eq!(a.data, b.data, "zero-init pool must be a no-op in forward");
}

#[test]
fn pooled_output_is_causal() {
    // Changing a future row must not change earlier outputs, pool included.
    let mut mixer = CausalConvMixer::new(cfg(2), &mut Rng::new(41));
    let mut x = rnd_tensor(48, 8, 42, 0.5);
    let base = mixer.forward(&x);
    x.data[20 * 8..21 * 8].iter_mut().for_each(|v| *v += 10.0);
    let changed = mixer.forward(&x);
    for ti in 0..20 {
        assert_eq!(
            base.row(ti),
            changed.row(ti),
            "token at row {ti} must not see the changed future row 20"
        );
    }
}

#[test]
fn pooled_stepwise_matches_batched_exactly() {
    let mut mixer = CausalConvMixer::new(cfg(2), &mut Rng::new(51));
    let x = rnd_tensor(12, 8, 52, 0.6);
    // Non-zero pool columns, or the comparison would pass trivially.
    for v in mixer.gate_w.data.iter_mut().skip(8 * TAPS) {
        *v = 0.05;
    }
    for v in mixer.val_w.data.iter_mut().skip(8 * TAPS) {
        *v = -0.03;
    }
    let batched = mixer.forward(&x);
    mixer.reset_state();
    for ti in 0..x.rows() {
        let row = Tensor::from_vec(vec![1, 8], x.row(ti).to_vec());
        let step = mixer.forward_stateful(&row);
        for (j, (a, b)) in batched.row(ti).iter().zip(step.row(0)).enumerate() {
            assert_eq!(a, b, "token {ti} channel {j}: batched vs stepwise");
        }
    }
}

#[test]
fn pooled_gradients_match_finite_differences() {
    let mut mixer = CausalConvMixer::new(cfg_small(2), &mut Rng::new(61));
    let x = rnd_tensor(40, 8, 62, 0.5);
    let dy = rnd_tensor(40, 8, 63, 0.4);
    for v in mixer.gate_w.data.iter_mut().skip(8 * TAPS) {
        *v = 0.07;
    }
    for v in mixer.val_w.data.iter_mut().skip(8 * TAPS) {
        *v = -0.04;
    }
    let _ = mixer.forward(&x);
    let dx = mixer.backward(&dy);
    let analytic_g = mixer.gate_grad.clone();
    let analytic_v = mixer.val_grad.clone();
    let eps = 1e-3f32;
    let tol = 2e-2f32;

    let ncols = mixer.cfg.cols();
    // Sample a few pooled columns across levels and channels.
    for &(c, col) in &[(0usize, TAPS), (3, TAPS + 5), (7, TAPS + 16), (2, TAPS + 31)] {
        let i = c * ncols + col;
        let orig = mixer.gate_w.data[i];
        mixer.gate_w.data[i] = orig + eps;
        let plus = probe_loss(&mut mixer, &x, &dy);
        mixer.gate_w.data[i] = orig - eps;
        let minus = probe_loss(&mut mixer, &x, &dy);
        mixer.gate_w.data[i] = orig;
        let numeric = (plus - minus) / (2.0 * eps);
        let diff = (numeric - analytic_g[i]).abs();
        assert!(
            diff <= tol * numeric.abs().max(1.0),
            "gate_w[{i}] (c={c} col={col}): numeric {numeric} vs analytic {} (diff {diff})",
            analytic_g[i]
        );
        let orig = mixer.val_w.data[i];
        mixer.val_w.data[i] = orig + eps;
        let plus = probe_loss(&mut mixer, &x, &dy);
        mixer.val_w.data[i] = orig - eps;
        let minus = probe_loss(&mut mixer, &x, &dy);
        mixer.val_w.data[i] = orig;
        let numeric = (plus - minus) / (2.0 * eps);
        let diff = (numeric - analytic_v[i]).abs();
        assert!(
            diff <= tol * numeric.abs().max(1.0),
            "val_w[{i}] (c={c} col={col}): numeric {numeric} vs analytic {} (diff {diff})",
            analytic_v[i]
        );
    }

    // dx sample: a row well inside the pooled reach (reach=12, widths 2 and 4).
    let (ti, c) = (30usize, 2usize);
    let orig = x.data[ti * 8 + c];
    let mut xp = x.clone();
    xp.data[ti * 8 + c] = orig + eps;
    let plus = probe_loss(&mut mixer, &xp, &dy);
    let mut xm = x.clone();
    xm.data[ti * 8 + c] = orig - eps;
    let minus = probe_loss(&mut mixer, &xm, &dy);
    let numeric = (plus - minus) / (2.0 * eps);
    let diff = (numeric - dx.data[ti * 8 + c]).abs();
    assert!(
        diff <= tol * numeric.abs().max(1.0),
        "dx[{ti},{c}]: numeric {numeric} vs analytic {} (diff {diff})",
        dx.data[ti * 8 + c]
    );
}
