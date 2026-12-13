//! Checkpoint migration: a checkpoint written when the conv mixer had fewer taps
//! (TAPS=7, before the far taps were added) must still load into the current model.
//! Old columns copy one-to-one (the old offsets stay first); new columns start at zero.

use aaie::checkpoint::Checkpoint;
use aaie::mixer::TAPS;
use aaie::model::{Config, MiniModel};
use aaie::nn::Module;
use aaie::tensor::Tensor;

fn shrink_taps(t: &Tensor, new_cols: usize) -> Tensor {
    assert_eq!(t.shape.len(), 2);
    assert_eq!(t.shape[1], TAPS);
    let rows = t.shape[0];
    let mut data = Vec::with_capacity(rows * new_cols);
    for r in 0..rows {
        data.extend_from_slice(&t.data[r * TAPS..r * TAPS + new_cols]);
    }
    Tensor::from_vec(vec![rows, new_cols], data)
}

#[test]
fn old_seven_tap_checkpoint_migrates_to_current_taps() {
    let mut cfg = Config::text(64);
    cfg.d_model = 32;
    cfg.n_layers = 1;
    cfg.d_ff = 64;
    cfg.tap_gate = false;

    let mut src = MiniModel::new(cfg.clone(), 3);
    let mut full = Checkpoint::capture(&mut src, "taps_old");

    // Pretend this checkpoint was written by the old TAPS=7 code: shrink every
    // [d_model, TAPS] mixer matrix (gate_w, val_w) to [d_model, 7].
    let mut migrated_any = false;
    for t in full.tensors.iter_mut() {
        if t.shape.len() == 2 && t.shape[1] == TAPS {
            *t = shrink_taps(t, 7);
            migrated_any = true;
        }
    }
    assert!(migrated_any, "test setup: no tap matrix found to shrink");

    let mut dst = MiniModel::new(cfg.clone(), 99);
    full.restore(&mut dst).expect("7-tap checkpoint must load into the current model");

    // Verify: routed through for_each_param, tap matrices keep cols 0..7 and zero-fill the rest.
    let mut expected_old: Vec<Tensor> = Vec::new();
    let mut idx = 0usize;
    dst.for_each_param(&mut idx, &mut |_, w, _| expected_old.push(w.clone()));
    let got = &expected_old;
    assert_eq!(got.len(), full.tensors.len());
    for (g, s) in got.iter().zip(&full.tensors) {
        if s.shape.len() == 2 && s.shape[1] == 7 {
            assert_eq!(g.shape, vec![s.shape[0], TAPS]);
            for r in 0..s.shape[0] {
                let old_row = &s.data[r * 7..r * 7 + 7];
                let new_row = &g.data[r * TAPS..r * TAPS + TAPS];
                assert_eq!(&new_row[..7], old_row, "old tap columns must copy one-to-one");
                assert!(new_row[7..].iter().all(|&v| v == 0.0), "new tap columns must start at zero");
            }
        } else {
            assert_eq!(g.data, s.data, "non-tap tensors must copy exactly");
            assert_eq!(g.shape, s.shape);
        }
    }
}

#[test]
fn unrelated_shape_mismatch_still_errors() {
    let mut cfg = Config::text(64);
    cfg.d_model = 32;
    cfg.n_layers = 1;

    let mut src = MiniModel::new(cfg.clone(), 3);
    let mut bad = Checkpoint::capture(&mut src, "bad");
    // Corrupt the embedding width: [vocab, d_model] -> [vocab, d_model+1] is not a
    // last-dimension-only growth of a tap matrix we should silently accept if rows differ.
    // Use a clearer break: change a norm vector length.
    let norm = bad.tensors.iter_mut().find(|t| t.shape.len() == 1 && t.shape[0] == cfg.d_model).unwrap();
    norm.data.push(1.0);
    norm.shape = vec![cfg.d_model + 1];

    let mut dst = MiniModel::new(cfg.clone(), 5);
    let err = bad.restore(&mut dst).expect_err("broken shape must still fail loudly");
    assert!(err.contains("checkpoint shape"), "unexpected error text: {err}");
}
