//! ReLU² activation (BitNet b1.58 2B4T recipe): forward values, gradient vs finite
//! differences through a full model, and the WSD stable-phase LR shape. The CPU path
//! is the oracle; ReLU² deliberately falls back to CPU in the fused HIP block path
//! (see Block::gpu_weights), so no GPU test is implied here.

use aaie::model::{Config, MiniModel};
use aaie::nn::Module;
use aaie::nn::act::{relu2, relu2_grad, ActKind};
use aaie::nn::loss::cross_entropy;
use aaie::train::{scheduled_lr, Schedule};

fn loss_of(model: &mut MiniModel, ids: &[usize], targets: &[usize]) -> f32 {
    let logits = model.forward(ids);
    cross_entropy(&logits, targets).0
}

#[test]
fn relu2_values_and_grad() {
    assert_eq!(relu2(-3.0), 0.0);
    assert_eq!(relu2(0.0), 0.0);
    assert_eq!(relu2(2.0), 4.0);
    assert_eq!(relu2_grad(-3.0), 0.0);
    assert_eq!(relu2_grad(2.0), 4.0);
    assert_eq!(ActKind::parse("relu2").unwrap(), ActKind::Relu2);
    assert_eq!(ActKind::parse("silu").unwrap(), ActKind::Silu);
    assert!(ActKind::parse("gelu").is_err());
}

#[test]
fn relu2_backward_matches_finite_differences() {
    let mut cfg = Config::toy();
    cfg.act = ActKind::Relu2;
    let mut model = MiniModel::new(cfg.clone(), 5);
    model.set_a8_forward(false);
    let ids: Vec<usize> = vec![1, 4, 9, 2, 7, 3];
    let targets: Vec<usize> = vec![4, 9, 2, 7, 3, 1];

    model.zero_grad();
    let logits = model.forward(&ids);
    let (_, dlogits) = cross_entropy(&logits, &targets);
    model.backward(&dlogits);

    // Check a smooth f32 parameter that the activation feeds through: the norm2 weight
    // of block 0 sits right before the MLP, so its gradient flows through ReLU². (Ternary
    // latents are checked indirectly via convergence below: perturbing a latent does not
    // move the loss until it crosses a quantization threshold, so finite differences on
    // latents are identically zero — same reason test/subln.rs checks norms, not latents.)
    let d = cfg.d_model;
    let mut idx = 0usize;
    let mut checks: Vec<(usize, usize)> = Vec::new();
    model.for_each_param(&mut idx, &mut |i, w, _| {
        if w.numel() == d && (i == 3 || i == 4 || i == 5) {
            // norm2 of block 0 is the [d] vector at index 3 in toy traversal order.
            checks.push((i, 0));
            checks.push((i, d / 2));
        }
    });
    assert!(!checks.is_empty(), "relu2: no params checked");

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
        let tol = 2e-2 + 5e-2 * numeric.abs().max(analytic.abs());
        assert!(
            (numeric - analytic).abs() < tol,
            "relu2 param {param_idx} elem {elem}: numeric {numeric} vs analytic {analytic}"
        );
    }
}

#[test]
fn relu2_model_still_converges() {
    use aaie::train::{evaluate, toy_example, train_toy, TrainConfig};
    use aaie::rng::Rng;
    let mut cfg = Config::toy();
    cfg.act = ActKind::Relu2;
    let mut model = MiniModel::new(cfg.clone(), 7);
    let tc = TrainConfig { steps: 150, lr: 1e-2, seq_len: 16, batch: 4 };
    let hist = train_toy(&mut model, &tc, 5);
    assert!(hist.last().unwrap() < &hist[0], "relu2 loss did not fall: {:?} -> {:?}", hist[0], hist.last());
    let examples: Vec<_> = (0..4).map(|i| toy_example(&mut Rng::new(100 + i), cfg.vocab, 16)).collect();
    let l = evaluate(&mut model, &examples);
    assert!(l.is_finite() && l > 0.0);
}

#[test]
fn wsd_holds_peak_through_stable_phase_then_decays() {
    let s = Schedule { warmup_steps: 100, weight_decay: 0.0, wd_off_frac: 0.0, clip_norm: 0.0, min_frac: 0.1, stable_frac: 0.8, opt_kind: aaie::train::OptKind::AdamW, chunk_ce: 0, z_loss: 0.0, embed_head_lr_mult: 1.0, hyperball_radius: 0.0, mtp_weight: 0.0, ema_decay: 0.0, loop_seed: 7, random_loops: false };
    assert!((scheduled_lr(0, 1000, 1.0, &s) - 0.01).abs() < 1e-6);
    assert!((scheduled_lr(99, 1000, 1.0, &s) - 1.0).abs() < 1e-6);
    assert!((scheduled_lr(500, 1000, 1.0, &s) - 1.0).abs() < 1e-6);
    assert!((scheduled_lr(820, 1000, 1.0, &s) - 1.0).abs() < 1e-6);
    let end = scheduled_lr(999, 1000, 1.0, &s);
    assert!(end < 0.11 && end >= 0.1, "WSD tail end={end}");
    let cos = Schedule { stable_frac: 1.0, ..s };
    // step 550 is past warmup (100) but still before the stable end (820) for WSD,
    // while plain cosine has already decayed below peak by then.
    assert!((scheduled_lr(750, 1000, 1.0, &s) - 1.0).abs() < 1e-6);
    assert!(scheduled_lr(750, 1000, 1.0, &cos) < 1.0);
}
