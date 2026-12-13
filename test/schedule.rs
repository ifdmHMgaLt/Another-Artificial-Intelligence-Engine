//! Two-stage weight decay: full decay early, zero after `wd_off_frac` of the run.
//! The cutoff must be exact: step/fraction comparisons, not a blurred ramp, so the
//! published BitNet recipe (decays on, then off) reproduces step-for-step.

use aaie::train::{scheduled_lr, scheduled_wd, Schedule};

fn sched(wd: f32, off_frac: f32) -> Schedule {
    Schedule {
        warmup_steps: 0,
        weight_decay: wd,
        wd_off_frac: off_frac,
        clip_norm: 1.0,
        min_frac: 0.1,
        stable_frac: 1.0,
        opt_kind: aaie::train::OptKind::AdamW,
        chunk_ce: 0,
        z_loss: 0.0,
        embed_head_lr_mult: 1.0,
        hyperball_radius: 0.0,
        mtp_weight: 0.0,
        ema_decay: 0.0,
        loop_seed: 7,
        random_loops: false,
    }
}

#[test]
fn wd_stays_constant_when_off_is_disabled() {
    let s = sched(0.05, 0.0);
    for step in [0usize, 1, 99, 100, 199, 999] {
        assert_eq!(scheduled_wd(step, 1000, &s), 0.05, "step {step}");
    }
    // Off at/after the end also means constant decay for every real step.
    let s = sched(0.05, 1.0);
    assert_eq!(scheduled_wd(999, 1000, &s), 0.05);
}

#[test]
fn wd_drops_to_zero_at_the_cutoff_step() {
    // 1000 steps, off at 0.5: steps 0..500 keep decay, step 500 onward is zero.
    let s = sched(0.05, 0.5);
    assert_eq!(scheduled_wd(0, 1000, &s), 0.05);
    assert_eq!(scheduled_wd(499, 1000, &s), 0.05);
    assert_eq!(scheduled_wd(500, 1000, &s), 0.0);
    assert_eq!(scheduled_wd(999, 1000, &s), 0.0);
    // Non-round totals still cut at the first step past the fraction.
    assert_eq!(scheduled_wd(349, 700, &s), 0.05);
    assert_eq!(scheduled_wd(350, 700, &s), 0.0);
    // A zero-length run never drops (degenerate, but must not panic).
    assert_eq!(scheduled_wd(0, 0, &s), 0.05);
}

#[test]
fn wd_off_does_not_change_the_lr_curve() {
    let plain = sched(0.05, 0.0);
    let staged = sched(0.05, 0.5);
    for step in [0usize, 250, 500, 750, 999] {
        assert_eq!(
            scheduled_lr(step, 1000, 0.01, &plain),
            scheduled_lr(step, 1000, 0.01, &staged),
            "step {step}"
        );
    }
}
