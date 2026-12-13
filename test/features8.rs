// Finite-difference and unit checks for the opt-in features of the 8-point set
// (Peri-LN, recurrent loops, MoE MLP, MTP aux heads, z-loss, HyperBall, CFG5).
// Defaults keep all of them off; these tests pin the analytic gradients where a
// closed form exists and the smoke invariants (finite, changed forward) elsewhere.
// Gradients are probed through the embedding (the only fully smooth input path —
// the quantized latents are STE, so latent FD is meaningless; see block_grad.rs).

use aaie::checkpoint::Checkpoint;
use aaie::model::{Config, MiniModel};
use aaie::nn::loss::{cross_entropy, cross_entropy_z};
use aaie::nn::Module;
use aaie::tensor::Tensor;
use aaie::train::AdamW;

fn loss_of(model: &mut MiniModel, ids: &[usize], targets: &[usize]) -> f32 {
    let logits = model.forward(ids);
    cross_entropy(&logits, targets).0
}

/// Analytic embedding grad for token row `row` after one full backward.
fn embed_grad_row(model: &mut MiniModel, ids: &[usize], targets: &[usize], row: usize) -> Vec<f32> {
    let d = model.cfg.d_model;
    model.zero_grad();
    let logits = model.forward(ids);
    let (_, dlogits) = cross_entropy(&logits, targets);
    model.backward(&dlogits);
    model.embed_grad[row * d..(row + 1) * d].to_vec()
}

fn fd_embed_row(model: &mut MiniModel, ids: &[usize], targets: &[usize], row: usize) -> Vec<f32> {
    let d = model.cfg.d_model;
    let eps = 1e-3f32;
    let mut out = vec![0.0f32; d];
    for j in 0..d {
        let idx = row * d + j;
        let orig = model.embed.data[idx];
        model.embed.data[idx] = orig + eps;
        let lp = loss_of(model, ids, targets);
        model.embed.data[idx] = orig - eps;
        let lm = loss_of(model, ids, targets);
        model.embed.data[idx] = orig;
        out[j] = (lp - lm) / (2.0 * eps);
    }
    out
}

const IDS: &[usize] = &[1, 5, 9, 3, 7, 2];
const TGT: &[usize] = &[5, 9, 3, 7, 2, 10];

#[test]
fn z_loss_gradient_matches_fd() {
    let logits = Tensor::from_vec(vec![2, 5], vec![0.3, -1.0, 2.0, 0.1, -0.5, 1.2, 0.0, -0.2, 0.7, 1.5]);
    let targets = vec![2usize, 4];
    let coef = 0.01f32;
    let (loss, grad) = cross_entropy_z(&logits, &targets, coef);
    assert!(loss.is_finite() && grad.data.iter().all(|v| v.is_finite()));
    let eps = 1e-3f32;
    for i in 0..logits.data.len() {
        let mut plus = logits.clone();
        plus.data[i] += eps;
        let mut minus = logits.clone();
        minus.data[i] -= eps;
        let (lp, _) = cross_entropy_z(&plus, &targets, coef);
        let (lm, _) = cross_entropy_z(&minus, &targets, coef);
        let fd = (lp - lm) / (2.0 * eps);
        assert!((fd - grad.data[i]).abs() < 2e-3, "z-grad[{i}]: analytic {} vs fd {fd}", grad.data[i]);
    }
    let (l0, g0) = cross_entropy_z(&logits, &targets, 0.0);
    let (lc, gc) = cross_entropy(&logits, &targets);
    assert!((l0 - lc).abs() < 1e-6);
    assert!(g0.data.iter().zip(&gc.data).all(|(a, b)| (a - b).abs() < 1e-6));
}

#[test]
fn hyperball_projects_to_radius() {
    let mut t = Tensor::from_vec(vec![3, 4], (0..12).map(|i| i as f32 * 0.25 - 1.0).collect());
    AdamW::hyperball_project(&mut t, 2.0);
    let n: f32 = t.data.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((n - 2.0).abs() < 1e-5, "norm {n}");
    let mut v = Tensor::from_vec(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    AdamW::hyperball_project(&mut v, 1.0);
    assert_eq!(v.data, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn peri_ln_backward_matches_fd_through_embedding() {
    let mut cfg = Config::toy();
    cfg.vocab = 61;
    cfg.peri_ln = true;
    let mut model = MiniModel::new(cfg, 11);
    model.set_a8_forward(false);
    let analytic = embed_grad_row(&mut model, IDS, TGT, 3);
    let fd = fd_embed_row(&mut model, IDS, TGT, 3);
    let worst = analytic.iter().zip(&fd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 0.02, "peri-ln embedding grad FD mismatch: worst {worst}");
}

#[test]
fn loops2_backward_matches_fd_through_embedding() {
    let mut cfg = Config::toy();
    cfg.vocab = 61;
    cfg.loops = 2;
    let mut model = MiniModel::new(cfg, 11);
    model.set_a8_forward(false);
    let analytic = embed_grad_row(&mut model, IDS, TGT, 3);
    let fd = fd_embed_row(&mut model, IDS, TGT, 3);
    let worst = analytic.iter().zip(&fd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 0.02, "loops=2 embedding grad FD mismatch: worst {worst}");
}

#[test]
fn moe_forward_backward_finite_and_router_moves() {
    let mut cfg = Config::toy();
    cfg.vocab = 61;
    cfg.moe_experts = 3;
    cfg.moe_topk = 2;
    let mut model = MiniModel::new(cfg, 13);
    model.set_a8_forward(false);
    let analytic = embed_grad_row(&mut model, IDS, TGT, 3);
    assert!(analytic.iter().all(|v| v.is_finite()));
    let fd = fd_embed_row(&mut model, IDS, TGT, 3);
    let worst = analytic.iter().zip(&fd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 0.05, "moe embedding grad FD mismatch: worst {worst}");
    // Router grads are nonzero somewhere in the traversal: the dense router is
    // [n_routed=2, d_model] = [2, 32] (2-D, cols == d_model, rows == experts-1).
    let mut router_nonzero = false;
    let d_model = model.cfg.d_model;
    model.for_each_param(&mut 0usize, &mut |_, w, g| {
        if w.rank() == 2 && w.cols() == d_model && w.rows() == 2 {
            if g.iter().any(|v| v.abs() > 0.0) { router_nonzero = true; }
        }
    });
    assert!(router_nonzero, "MoE router got zero gradient everywhere");
}

#[test]
fn mtp_aux_step_is_finite_and_moves_grads() {
    let mut cfg = Config::toy();
    cfg.vocab = 61;
    cfg.mtp_heads = 1;
    let mut model = MiniModel::new(cfg, 13);
    model.set_a8_forward(false);
    model.zero_grad();
    let aux = model.mtp_aux_step(IDS, TGT, 0.3);
    assert!(aux.is_finite() && aux > 0.0, "mtp aux loss {aux}");
    assert!(model.embed_grad.iter().any(|v| v.abs() > 0.0), "MTP aux produced no trunk gradient");
    // And the plain forward still trains: aux head does not affect inference logits shape.
    let logits = model.forward(IDS);
    assert_eq!(logits.rows(), IDS.len());
}

#[test]
fn cfg5_tail_roundtrips() {
    let mut cfg = Config::toy();
    cfg.vocab = 61;
    cfg.peri_ln = true;
    cfg.loops = 3;
    cfg.moe_experts = 4;
    cfg.moe_topk = 1;
    cfg.mtp_heads = 2;
    let mut model = MiniModel::new(cfg, 17);
    let ckpt = Checkpoint::capture(&mut model, "features8");
    let dir = std::env::temp_dir().join("aaie_features8_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.ckpt");
    ckpt.write(&path).unwrap();
    let back = Checkpoint::read(&path).unwrap();
    let c = back.cfg.as_ref().expect("cfg restored").clone();
    assert!(c.peri_ln && c.loops == 3 && c.moe_experts == 4 && c.moe_topk == 1 && c.mtp_heads == 2);
    // The restored config builds a working model with matching shapes.
    let mut m2 = MiniModel::new(c.clone(), 18);
    back.restore(&mut m2).expect("restore CFG5 model");
    let logits = m2.forward(IDS);
    assert!(logits.data.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_dir_all(&dir);
}
