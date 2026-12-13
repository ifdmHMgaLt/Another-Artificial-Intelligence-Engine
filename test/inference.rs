//! Stateful inference (AGENTS.md §2.1): token-step forward, greedy generation, window snapshots.
//!
//! The mixer keeps a finite input window, so stepping one token at a time must produce exactly
//! what a batched forward pass produces. If these tests fail, the "no growing cache" property is
//! broken somewhere.

use aaie::mixer::DEFAULT_DILATIONS;
use aaie::model::{argmax_row, Config, MiniModel};

#[test]
fn step_by_step_matches_the_batched_forward() {
    let mut model = MiniModel::new(Config::toy(), 101);
    let ids = vec![1usize, 4, 2, 9, 0, 3, 7];

    let batched = model.forward(&ids);

    model.reset_state();
    for (i, &id) in ids.iter().enumerate() {
        let step = model.forward_step(id);
        for (j, (a, b)) in batched.row(i).iter().zip(step.row(0)).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "token {i} logit {j}: batched {a} vs stepwise {b}"
            );
        }
    }
}

#[test]
fn greedy_generation_matches_the_argmax_chain() {
    let mut model = MiniModel::new(Config::toy(), 202);
    let prompt = vec![1usize, 2, 3, 4];
    let out = model.generate_greedy(&prompt, 8);

    assert_eq!(out.len(), prompt.len() + 8);
    assert_eq!(&out[..prompt.len()], &prompt[..]);

    // Row `i` of a batched forward predicts token `i + 1`.
    let batched = model.forward(&out[..out.len() - 1]);
    for i in 0..8 {
        let predicted = argmax_row(&batched, prompt.len() - 1 + i);
        assert_eq!(
            out[prompt.len() + i],
            predicted,
            "generated token {i} differs from the batched argmax chain"
        );
    }
}

#[test]
fn generation_is_deterministic_and_respects_max_new() {
    let mut model = MiniModel::new(Config::toy(), 203);
    let prompt = vec![5usize, 6];
    let a = model.generate_greedy(&prompt, 5);
    let b = model.generate_greedy(&prompt, 5);
    assert_eq!(a, b);
    assert_eq!(a.len(), 7);
    assert_eq!(model.generate_greedy(&prompt, 0), prompt);
}

#[test]
fn state_snapshots_are_reproducible() {
    let mut model = MiniModel::new(Config::toy(), 303);
    model.reset_state();
    let _ = model.forward_continue(&[3usize, 1, 4, 1]);
    let snap = model.snapshot_state();

    let run = |m: &mut MiniModel| -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        let mut tok = 5usize;
        for _ in 0..3 {
            let lg = m.forward_step(tok);
            tok = argmax_row(&lg, 0);
            out.push(lg.data.clone());
        }
        out
    };

    let first = run(&mut model);
    model.restore_state(&snap);
    let second = run(&mut model);
    assert_eq!(first, second, "restoring a state must reproduce the logits");
}

#[test]
fn state_size_does_not_grow_with_history() {
    let mut model = MiniModel::new(Config::toy(), 404);
    model.reset_state();
    let initial = model.snapshot_state();
    let sizes: Vec<usize> = initial.iter().map(|s| s.len()).collect();

    for _ in 0..25 {
        let lg = model.forward_step(3);
        assert!(lg.data.iter().all(|v| v.is_finite()));
    }

    let later = model.snapshot_state();
    let later_sizes: Vec<usize> = later.iter().map(|s| s.len()).collect();
    assert_eq!(sizes, later_sizes, "state size must be history-independent");
    assert_eq!(sizes.len(), Config::toy().n_layers);
    assert_eq!(
        sizes[0],
        32 * DEFAULT_DILATIONS.iter().copied().max().unwrap(),
        "window_len (largest tap) * d_model"
    );
}

#[test]
fn resetting_state_reproduces_the_first_logits() {
    let mut model = MiniModel::new(Config::toy(), 505);
    let prompt = vec![2usize, 7, 1];

    model.reset_state();
    let first = model.forward_continue(&prompt);

    // Pollute the state with other tokens, then reset.
    let _ = model.forward_continue(&[9, 9, 9, 9]);
    model.reset_state();
    let again = model.forward_continue(&prompt);

    assert_eq!(first, again, "reset_state must fully clear the recurrence");
}
