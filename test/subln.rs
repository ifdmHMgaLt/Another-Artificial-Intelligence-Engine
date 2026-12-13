//! SubLN (`Config::subln`): an extra RMSNorm inside the MLP, after SiLU and before `down`.
//! Backward must agree with finite differences, and training must still converge.

use aaie::model::{Config, MiniModel};
use aaie::nn::loss::cross_entropy;
use aaie::nn::Module;
use aaie::train::{evaluate, toy_example, TrainConfig, train_toy};

fn loss_of(model: &mut MiniModel, ids: &[usize], targets: &[usize]) -> f32 {
    let logits = model.forward(ids);
    cross_entropy(&logits, targets).0
}

#[test]
fn subln_backward_matches_finite_differences() {
    let mut cfg = Config::toy();
    cfg.subln = true;
    let mut model = MiniModel::new(cfg.clone(), 11);
    model.set_a8_forward(false);
    let (ids, targets) = toy_example(&mut aaie::rng::Rng::new(3), cfg.vocab, 6);

    model.zero_grad();
    let logits = model.forward(&ids);
    let (_, dlogits) = cross_entropy(&logits, &targets);
    model.backward(&dlogits);

    // Check the SubLN weight of block 0 plus a neighbour on each side.
    let mut idx = 0usize;
    let mut checks: Vec<(usize, usize)> = Vec::new(); // (param index, element)
    model.for_each_param(&mut idx, &mut |i, w, _| {
        if w.numel() == cfg.d_ff && (i == 7 || i == 8 || i == 9) {
            checks.push((i, 0));
            checks.push((i, cfg.d_ff / 2));
        }
    });
    assert!(!checks.is_empty(), "subln parameter not found in traversal");

    for (param_idx, elem) in checks {
        let mut param = None;
        let mut idx = 0usize;
        model.for_each_param(&mut idx, &mut |i, w, g| {
            if i == param_idx {
                param = Some((w.clone(), g[elem]));
            }
        });
        let (orig, analytic) = param.unwrap();
        let eps = 1e-2f32;
        let set = |v: f32, model: &mut MiniModel| {
            let mut idx = 0usize;
            model.for_each_param(&mut idx, &mut |i, w, _| {
                if i == param_idx {
                    w.data[elem] = v;
                }
            });
        };
        set(orig.data[elem] + eps, &mut model);
        let plus = loss_of(&mut model, &ids, &targets);
        set(orig.data[elem] - eps, &mut model);
        let minus = loss_of(&mut model, &ids, &targets);
        set(orig.data[elem], &mut model);
        let numeric = (plus - minus) / (2.0 * eps);
        let tol = 1e-2 + 1e-2 * analytic.abs();
        assert!(
            (numeric - analytic).abs() < tol,
            "param {param_idx} elem {elem}: numeric {numeric} vs analytic {analytic}"
        );
    }
}

#[test]
fn subln_model_still_converges() {
    let mut cfg = Config::toy();
    cfg.subln = true;
    let mut model = MiniModel::new(cfg.clone(), 7);
    let tc = TrainConfig { steps: 150, lr: 1e-2, seq_len: 16, batch: 4 };
    let hist = train_toy(&mut model, &tc, 5);
    assert!(hist.last().unwrap() < &hist[0], "loss did not fall: {:?} -> {:?}", hist[0], hist.last());
    let examples: Vec<_> = (0..4).map(|i| toy_example(&mut aaie::rng::Rng::new(100 + i), cfg.vocab, 16)).collect();
    let l = evaluate(&mut model, &examples);
    assert!(l.is_finite() && l > 0.0);
}
