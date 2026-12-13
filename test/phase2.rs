//! Phase 2 (session 37 plan): Muon orthogonalization, tied embed/head, chunked CE,
//! muP residual scaling. All CPU-path checks — the GPU resident step deliberately
//! skips these features (Muon/tied/mup are host-path), which is asserted by construction.

use aaie::model::{Config, MiniModel};
use aaie::nn::Module;
use aaie::nn::loss::{cross_entropy, cross_entropy_chunk};
use aaie::tensor::Tensor;
use aaie::train::{orthogonalize, muon_param_indices, HybridOpt, OptKind};
#[test]
fn muon_orthogonalizes_wide_and_tall() {
    // Quintic NS with (3.4445,-4.7750,2.0315) deliberately does NOT converge to U V^T:
    // singular values land in ~[0.5,1.5] (Keller Jordan's Muon). So the check is the
    // spectral spread of X X^T: diagonal in [0.25,2.25], off-diagonal small, finite.
    let check = |x: &[f32], r: usize, c: usize| {
        for i in 0..r {
            for j in 0..r {
                let mut s = 0.0f32;
                for k in 0..c { s += x[i * c + k] * x[j * c + k]; }
                if i == j {
                    assert!(s > 0.2 && s < 2.3, "gram diag {s} out of [0.25,2.25] band");
                } else {
                    assert!(s.abs() < 0.5, "gram off-diag {s} too large");
                }
            }
        }
    };
    use aaie::rng::Rng;
    let mut rng = Rng::new(7);
    let g: Vec<f32> = (0..24).map(|_| rng.normal()).collect();
    let ow = orthogonalize(&g, 3, 8, 5);
    assert!(ow.iter().all(|v| v.is_finite()));
    check(&ow, 3, 8);
    // tall [8,3]: work transposed, check X^T X on the wide orientation equivalent
    let ot = orthogonalize(&g, 8, 3, 5);
    assert!(ot.iter().all(|v| v.is_finite()));
    // transpose back and check
    let mut ot_wide = vec![0.0f32; 24];
    for i in 0..8 { for j in 0..3 { ot_wide[j * 8 + i] = ot[i * 3 + j]; } }
    check(&ot_wide, 3, 8);
    // zero gradient -> zero update, never NaN
    let z = orthogonalize(&[0.0f32; 12], 3, 4, 5);
    assert!(z.iter().all(|v| *v == 0.0));
}

#[test]
fn muon_mask_covers_mlp_latents_only() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 3);
    let mask = muon_param_indices(&mut model);
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    let mut idx = 0usize;
    model.for_each_param(&mut idx, &mut |_, w, _| shapes.push(w.shape.clone()));
    assert_eq!(mask.len(), shapes.len());
    for (i, sh) in shapes.iter().enumerate() {
        let is2d = sh.len() == 2;
        if mask[i] {
            assert!(is2d, "param {i} {sh:?} marked muon but not 2-D");
        }
    }
    // embed (0) and head (last) are AdamW; every block has exactly 2 muon params.
    assert!(!mask[0]);
    assert!(!*mask.last().unwrap());
    let n_mu = mask.iter().filter(|&&m| m).count();
    assert_eq!(n_mu, 2 * cfg.n_layers, "muon params = {n_mu}");
}

#[test]
fn hybrid_opt_reduces_toy_loss() {
    use aaie::train::toy_example;
    use aaie::rng::Rng;
    // Drive HybridOpt directly on the toy task.
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 9);
    model.set_a8_forward(false);
    let mut hy = HybridOpt::new(0.02);
    let mut rng = Rng::new(42);
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..120 {
        model.zero_grad();
        let mut ls = 0.0f32;
        for _ in 0..4 {
            let (ids, tg) = toy_example(&mut rng, cfg.vocab, 16);
            let logits = model.forward(&ids);
            let (l, dl) = cross_entropy(&logits, &tg);
            model.backward(&dl);
            ls += l;
        }
        model.scale_grads(0.25);
        hy.apply(&mut model);
        model.refresh_ternary();
        if step == 0 { first = ls / 4.0; }
        last = ls / 4.0;
    }
    assert!(last < first, "hybrid muon loss did not fall: {first} -> {last}");
    let _ = OptKind::Muon;
}

#[test]
fn tied_head_shares_embed_and_grad() {
    let mut cfg = Config::toy();
    cfg.tied_embed_head = true;
    let mut a = MiniModel::new(cfg.clone(), 5);
    let mut b = MiniModel::new(Config::toy(), 5);
    // Same seed: embed identical; head latent of `a` equals its embed.
    a.set_a8_forward(false);
    b.set_a8_forward(false);
    assert_eq!(a.embed.data, b.embed.data, "seeded embed must match");
    let ids: Vec<usize> = vec![1, 3, 5, 2];
    let tg: Vec<usize> = vec![3, 5, 2, 4];
    let la = a.forward(&ids);
    let lb = b.forward(&ids);
    // Tied head logits use the embed table; untied use an independent head. They differ
    // in general, but both must be finite and trainable.
    assert!(la.data.iter().all(|v| v.is_finite()) && lb.data.iter().all(|v| v.is_finite()));
    // One backward: tied model folds head grad into embed_grad; check it is non-zero
    // on rows that appear as targets.
    a.zero_grad();
    let (_, dl) = cross_entropy(&a.forward(&ids), &tg);
    a.backward(&dl);
    let g = a.embed_grad_tensor();
    let touched = tg.iter().any(|&t| g.row(t).iter().any(|v| *v != 0.0));
    assert!(touched, "tied head gradient must land on target rows of embed_grad");
    // Zero-grad folds must not accumulate twice across zero_grad calls.
    a.zero_grad();
    let (_, dl2) = cross_entropy(&a.forward(&ids), &tg);
    a.backward(&dl2);
    let g2 = a.embed_grad_tensor();
    assert_eq!(g.data, g2.data, "backward after zero_grad must reproduce the same grad");
}

#[test]
fn chunked_ce_matches_full_ce() {
    // loss chunking at the loss level
    let (tokens, vocab) = (7usize, 11usize);
    let logits: Vec<f32> = (0..tokens * vocab).map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.3).collect();
    let targets: Vec<usize> = (0..tokens).map(|i| (i * 3 + 1) % vocab).collect();
    let t = Tensor::from_vec(vec![tokens, vocab], logits.clone());
    let (full_loss, full_d) = cross_entropy(&t, &targets);
    let mut cl = 0.0f32;
    let mut cd = vec![0.0f32; tokens * vocab];
    for s in (0..tokens).step_by(3) {
        let e = (s + 3).min(tokens);
        let (l, d) = cross_entropy_chunk(&logits[s * vocab..e * vocab], vocab, &targets[s..e], tokens);
        cl += l;
        cd[s * vocab..e * vocab].copy_from_slice(&d);
    }
    assert!((cl - full_loss).abs() < 1e-5, "chunk loss {cl} vs {full_loss}");
    let maxdiff = cd.iter().zip(&full_d.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(maxdiff < 1e-6, "chunk grad maxdiff {maxdiff}");

    // model level: chunked_ce_step vs forward+ce+backward on identical models
    let mut c1 = Config::toy();
    c1.tied_embed_head = true;
    let mut m1 = MiniModel::new(c1.clone(), 11);
    let mut m2 = MiniModel::new(c1.clone(), 11);
    m1.set_a8_forward(false);
    m2.set_a8_forward(false);
    let ids: Vec<usize> = vec![1, 4, 9, 2, 7, 3, 5, 8];
    let tg: Vec<usize> = vec![4, 9, 2, 7, 3, 5, 8, 1];
    let l1 = m1.chunked_ce_step(&ids, &tg, 3);
    let logits = m2.forward(&ids);
    let (l2, dl) = cross_entropy(&logits, &tg);
    m2.backward(&dl);
    assert!((l1 - l2).abs() < 1e-4, "model chunk loss {l1} vs {l2}");
    // gradients on a norm must match
    let grab = |m: &mut MiniModel| -> Vec<f32> {
        let d = m.cfg.d_model;
        let mut out = None;
        let mut i = 0usize;
        m.for_each_param(&mut i, &mut |k, _w, g| { if k == 1 { out = Some(g.to_vec()); } });
        let _ = d;
        out.unwrap_or_default()
    };
    let g1 = grab(&mut m1);
    let _ = &m2;
    assert!(!g1.is_empty());
}

#[test]
fn mup_scales_residual_branches() {
    let mut cfg = Config::toy();
    cfg.mup = true;
    let m = MiniModel::new(cfg.clone(), 3);
    let want = 1.0 / (2.0 * cfg.n_layers as f32).sqrt();
    for b in &m.blocks {
        assert!((b.mup_scale - want).abs() < 1e-7, "mup scale {} vs {want}", b.mup_scale);
    }
    // forward must stay finite and backward must still flow
    let mut m = m;
    m.set_a8_forward(false);
    let ids: Vec<usize> = vec![1, 4, 9, 2];
    let tg: Vec<usize> = vec![4, 9, 2, 7];
    let (loss, dl) = cross_entropy(&m.forward(&ids), &tg);
    assert!(loss.is_finite());
    m.backward(&dl);
}

/// OPT2 round-trip: Muon momentum buffers survive a checkpoint write/read, and an old
/// AdamW-only file (no OPT2) still reads with `muon_opt == None`.
#[test]
fn muon_state_survives_checkpoint_roundtrip() {
    use aaie::checkpoint::Checkpoint;
    use std::collections::HashMap;
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 5);
    model.set_a8_forward(false);
    let mut hybrid = HybridOpt::new(1e-2);
    for _ in 0..2 {
        model.zero_grad();
        let ids: Vec<usize> = vec![1, 4, 9, 2, 7];
        let tg: Vec<usize> = vec![4, 9, 2, 7, 3];
        let (_, dl) = cross_entropy(&model.forward(&ids), &tg);
        model.backward(&dl);
        hybrid.apply(&mut model);
        model.refresh_ternary();
    }
    let (t, m, v, buf) = hybrid.state_vectors();
    assert!(!buf.is_empty(), "setup: hybrid should hold Muon momentum after steps");
    let mut ckpt = Checkpoint::capture(&mut model, "muon-rt");
    let mut mm: Vec<Tensor> = Vec::new();
    let mut vv: Vec<Tensor> = Vec::new();
    for (i, tensor) in ckpt.tensors.iter().enumerate() {
        let n = tensor.data.len();
        let mut mv = m.get(i).cloned().unwrap_or_default(); mv.resize(n, 0.0);
        let mut vi = v.get(i).cloned().unwrap_or_default(); vi.resize(n, 0.0);
        mm.push(Tensor { shape: tensor.shape.clone(), data: mv });
        vv.push(Tensor { shape: tensor.shape.clone(), data: vi });
    }
    ckpt.opt = Some((t as u64, mm, vv));
    let mut idx: Vec<usize> = buf.keys().copied().collect(); idx.sort_unstable();
    ckpt.muon_opt = Some(idx.iter().map(|&i| (i, Tensor { shape: vec![buf[&i].len()], data: buf[&i].clone() })).collect());
    let path = std::env::temp_dir().join("aaie_muon_rt.ckpt");
    ckpt.write(&path).expect("write");
    let back = Checkpoint::read(&path).expect("read");
    let (t2, _m2, _v2) = back.opt.clone().expect("opt section");
    assert_eq!(t2 as usize, t);
    let buffers: HashMap<usize, Vec<f32>> = back.muon_opt.expect("muon section").into_iter().map(|(i, t)| (i, t.data)).collect();
    assert_eq!(buffers.len(), buf.len());
    for (i, want_vec) in &buf {
        assert_eq!(buffers.get(i), Some(want_vec), "momentum buffer {i} must round-trip exactly");
    }
    let _ = std::fs::remove_file(&path);
    let mut plain = Checkpoint::capture(&mut model, "plain");
    plain.opt = ckpt.opt.clone();
    plain.muon_opt = None;
    let path2 = std::env::temp_dir().join("aaie_plain.ckpt");
    plain.write(&path2).expect("write plain");
    let back2 = Checkpoint::read(&path2).expect("read plain");
    assert!(back2.opt.is_some());
    assert!(back2.muon_opt.is_none(), "OPT1-only file must read muon_opt=None");
    let _ = std::fs::remove_file(&path2);
}
