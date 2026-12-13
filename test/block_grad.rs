//! Whole-model backward FD check on the embedding (the only fully smooth input path).
//!
//! The quantized layers make latent FD useless (STE), but the embedding feeds forward
//! directly, so dL/dembed from the analytic backward must match finite differences of the
//! quantized forward. This exercises Block::backward routing end to end: if the mixer branch
//! received the wrong upstream gradient, gradients flowing back through norm1/mixer to the
//! embedding would disagree with FD.

use aaie::model::{Config, MiniModel};
use aaie::nn::loss::cross_entropy;
use aaie::nn::Module;

fn loss_of(model: &mut MiniModel, ids: &[usize], targets: &[usize]) -> f32 {
    let logits = model.forward(ids);
    cross_entropy(&logits, targets).0
}

fn toy() -> (MiniModel, Vec<usize>, Vec<usize>) {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 13);
    model.set_a8_forward(false);
    let ids = vec![1usize, 4, 2, 9, 3, 5];
    let targets = vec![4usize, 2, 9, 3, 5, 1];
    (model, ids, targets)
}

#[test]
fn embedding_grad_matches_fd_through_all_blocks() {
    let (mut model, ids, targets) = toy();
    let d = model.cfg.d_model;
    model.zero_grad();
    let logits = model.forward(&ids);
    let (_, dlogits) = cross_entropy(&logits, &targets);
    model.backward(&dlogits);
    let analytic: Vec<f32> = model.embed_grad[3 * d..4 * d].to_vec();

    let eps = 1e-3f32;
    let mut worst = 0f32;
    let mut worst_j = 0usize;
    for j in 0..d {
        let idx = 3 * d + j;
        let orig = model.embed.data[idx];
        model.embed.data[idx] = orig + eps;
        let lp = loss_of(&mut model, &ids, &targets);
        model.embed.data[idx] = orig - eps;
        let lm = loss_of(&mut model, &ids, &targets);
        model.embed.data[idx] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let diff = (analytic[j] - fd).abs();
        if diff > worst {
            worst = diff;
            worst_j = j;
        }
    }
    assert!(
        worst < 0.02,
        "embedding grad FD mismatch at j={worst_j}: worst |diff| = {worst}, analytic={analytic:?}"
    );
}
