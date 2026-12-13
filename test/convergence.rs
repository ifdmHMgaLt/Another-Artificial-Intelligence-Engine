//! Convergence sanity test (AGENTS.md §4.5) plus a checkpoint round-trip.
//!
//! This is the smoke test for the whole chain: data → forward → backward → ternary weight update.
//! A tiny model is trained on a synthetic task; if the loss does not fall, something in the chain
//! is broken even if every unit test passes.

use aaie::checkpoint::Checkpoint;
use aaie::model::{Config, MiniModel};
use aaie::nn::loss::cross_entropy;
use aaie::nn::Module;
use aaie::train::{evaluate, toy_example, train_toy, TrainConfig};
use aaie::rng::Rng;

/// The held-out metric exists so later changes have a number to move: no validation split means
/// nothing can be said about generalisation. This checks the plumbing (measure at step 0, every
/// `eval_every`, and always at the last step) rather than model quality.
#[test]
fn validation_loss_is_measured_on_held_out_batches() {
    use aaie::data::{DataLoader, Dataset, LoaderConfig};
    use aaie::train::train_on_loaders;

    // Two disjoint streams: the validation one is never trained on.
    let train_tokens: Vec<u32> = (0..4096).map(|i| (i % 16) as u32).collect();
    let val_tokens: Vec<u32> = (0..512).map(|i| ((i * 7 + 3) % 16) as u32).collect();
    let mut model = MiniModel::new(Config::toy(), 3);

    let mk = |tokens: Vec<u32>, seed: u64| {
        DataLoader::new(
            Dataset::from_tokens(tokens),
            LoaderConfig {
                batch_size: 2,
                seq_len: 16,
                seed,
                prefetch: 2,
                batches_per_epoch: 4,
            },
        )
    };
    let mut train = mk(train_tokens, 1);
    let mut val = mk(val_tokens, 2);

    let report = train_on_loaders(&mut model, &mut train, Some(&mut val), 6, 1e-2, 3, 2, None);

    assert_eq!(report.history.len(), 6);
    assert!(
        report.val.len() >= 3,
        "expected a measurement at step 0, 3 and 6, got {:?}",
        report.val
    );
    assert_eq!(report.val[0].0, 0, "first validation point precedes any update");
    assert_eq!(
        report.val.last().unwrap().0,
        6,
        "the last step must always be measured"
    );
    assert!(
        report.val.iter().all(|(_, l)| l.is_finite() && *l > 0.0),
        "validation losses must be finite and positive: {:?}",
        report.val
    );
    assert!(report.final_val().is_some());
}

#[test]
fn toy_training_reduces_the_loss() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 7);
    let tc = TrainConfig {
        steps: 150,
        lr: 1e-2,
        seq_len: 16,
        batch: 4,
    };
    let history = train_toy(&mut model, &tc, 1234);

    assert_eq!(history.len(), tc.steps);
    let first = history[0];
    let last = *history.last().unwrap();
    let tail: f32 = history[history.len() - 10..].iter().sum::<f32>() / 10.0;

    assert!(
        history.iter().all(|l| l.is_finite()),
        "training produced a non-finite loss: {:?}",
        &history[..history.len().min(20)]
    );
    assert!(
        tail < first * 0.5,
        "loss did not fall enough: first {first}, tail {tail} (history {history:?})"
    );
    assert!(
        last.is_finite() && last < (cfg.vocab as f32).ln(),
        "final loss {last} should beat the uniform-prediction loss {}",
        (cfg.vocab as f32).ln()
    );
}

#[test]
fn trained_parameters_stay_finite_and_ternary() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 9);
    let tc = TrainConfig {
        steps: 30,
        lr: 1e-2,
        seq_len: 12,
        batch: 2,
    };
    let _ = train_toy(&mut model, &tc, 99);

    let mut idx = 0usize;
    model.for_each_param(&mut idx, &mut |_, w, g| {
        assert!(
            w.data.iter().all(|v| v.is_finite()),
            "parameter went non-finite"
        );
        assert!(g.iter().all(|v| v.is_finite()), "gradient went non-finite");
    });

    for (name, frac) in model.ternary_sparsity() {
        assert!(
            (0.0..=1.0).contains(&frac),
            "{name}: impossible zero fraction {frac}"
        );
    }

    // Every ternary layer must really contain only {-1, 0, 1}.
    for b in &model.blocks {
        for layer in [&b.mlp.up, &b.mlp.down] {
            assert!(layer.wq.unpack().data.iter().all(|v| *v == -1.0
                || *v == 0.0
                || *v == 1.0));
        }
    }
}

#[test]
fn checklist_point_average_beats_uniform() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 11);
    let tc = TrainConfig {
        steps: 100,
        lr: 1e-2,
        seq_len: 16,
        batch: 4,
    };
    let _ = train_toy(&mut model, &tc, 5);

    let mut rng = Rng::new(77);
    let examples: Vec<_> = (0..8)
        .map(|_| toy_example(&mut rng, cfg.vocab, 16))
        .collect();
    let loss = evaluate(&mut model, &examples);
    assert!(
        loss < (cfg.vocab as f32).ln(),
        "held-out loss {loss} should beat uniform {}",
        (cfg.vocab as f32).ln()
    );
}

#[test]
fn forward_is_deterministic() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 3);
    let ids = vec![1usize, 5, 2, 9, 0, 4];
    let a = model.forward(&ids);
    let b = model.forward(&ids);
    assert_eq!(a, b, "forward pass must be deterministic");
}

#[test]
fn checkpoint_roundtrip_preserves_the_forward_pass() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 4);
    let tc = TrainConfig {
        steps: 10,
        lr: 1e-2,
        seq_len: 8,
        batch: 2,
    };
    let _ = train_toy(&mut model, &tc, 1);

    let ids = vec![3usize, 1, 4, 1, 5];
    let before = model.forward(&ids);

    let ckpt = Checkpoint::capture(&mut model, "unit-test");
    let path = std::env::temp_dir().join("aaie_checkpoint_test.bin");
    ckpt.write(&path).expect("write checkpoint");
    let loaded = Checkpoint::read(&path).expect("read checkpoint");
    let _ = std::fs::remove_file(&path);

    assert_eq!(loaded.tag, "unit-test");
    assert_eq!(loaded.tensors.len(), ckpt.tensors.len());

    let mut fresh = MiniModel::new(cfg.clone(), 999);
    loaded.restore(&mut fresh).expect("restore into fresh model");
    let after = fresh.forward(&ids);

    for (a, b) in before.data.iter().zip(&after.data) {
        assert!(
            (a - b).abs() < 1e-6,
            "restored model differs: {a} vs {b}"
        );
    }

    let (loss_a, _) = cross_entropy(&before, &[1, 2, 3, 4, 5]);
    let (loss_b, _) = cross_entropy(&after, &[1, 2, 3, 4, 5]);
    assert!((loss_a - loss_b).abs() < 1e-6);
}

#[test]
fn restore_rejects_a_mismatched_config() {
    let mut small = MiniModel::new(Config::toy(), 5);
    let ckpt = Checkpoint::capture(&mut small, "small");

    let mut big_cfg = Config::toy();
    big_cfg.d_model = 64;
    big_cfg.d_ff = 128;
    let mut big = MiniModel::new(big_cfg, 6);
    assert!(ckpt.restore(&mut big).is_err(), "shape mismatch must fail");
}
