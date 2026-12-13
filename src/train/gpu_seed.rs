// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::optim::{AdamW, HybridOpt, muon_param_indices};
use super::resident::{gpu_resident_core_defer_loss, gpu_resident_step};
/// Collect the flat parameter layout in `for_each_param` traversal order:
/// `(rows, cols, is_ternary)` per parameter. Ternary parameters are the MLP up/down
/// projections of every block and the LM head — the only `TernaryLinear`s in the model.
/// Only the HIP paths walk this table; without the feature it is dead code, so gate it.
#[cfg(feature = "hip")]
pub(crate) fn param_layout(model: &mut MiniModel) -> Vec<(usize, usize, bool)> {

    let mut shapes: Vec<(usize, usize)> = Vec::new();

    let mut idx = 0usize;

    model.for_each_param(&mut idx, &mut |_, w, _| {

        let (r, c) = match w.shape.as_slice() {

            [r, c] => (*r, *c),

            [n] => (1, *n),

            _ => (1, w.numel()),

        };

        shapes.push((r, c));

    });

    let mut ternary = vec![false; shapes.len()];

    let mut i = 1usize; // 0 = embed

    for b in &model.blocks {
        i += 1; // norm1
        i += match &b.mixer {
            crate::model::TokenMixer::Conv(m) => 3 + usize::from(m.cfg.tap_gate),
            crate::model::TokenMixer::Memory(_) => 5,
        };
        if b.norm_mix_out.is_some() { i += 1; } // Peri-LN mixer-output norm
        i += 1; // norm2
        // MLP traversal: dense (up, subln?, down) or MoE (each expert, then router).
        match &b.moe {
            Some(moe) => {
                for expert in &moe.experts {
                    ternary[i] = true; // expert up
                    i += 1;
                    if expert.subln.is_some() { i += 1; }
                    ternary[i] = true; // expert down
                    i += 1;
                }
                i += 1; // router (dense)
            }
            None => {
                ternary[i] = true; // mlp.up
                i += 1;
                if b.mlp.subln.is_some() { i += 1; }
                ternary[i] = true; // mlp.down
                i += 1;
            }
        }
        if b.norm_mlp_out.is_some() { i += 1; } // Peri-LN MLP-output norm
    }

    i += 1; // norm_f

    if i < ternary.len() {
        ternary[i] = true; // head
        i += 1;
        while i < ternary.len() {
            ternary[i] = true; // MTP heads (ternary)
            i += 1;
        }
    }

    shapes.into_iter().zip(ternary).map(|((r, c), t)| (r, c, t)).collect()

}



#[cfg(feature = "hip")]

pub(crate) fn gpu_opt_seed(model: &mut MiniModel, opt: &AdamW) -> bool {

    let layout_rc = param_layout(model);

    let mut layout: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(layout_rc.len());

    let mut p: Vec<f32> = Vec::new();

    let mut off = 0usize;

    let mut idx = 0usize;

    model.for_each_param(&mut idx, &mut |_, w, _| {

        let (r, c, t) = layout_rc[off];

        let _ = (r, c, t);

        p.extend_from_slice(&w.data);

    });

    off = 0;

    for (r, c, t) in &layout_rc {

        layout.push((off, *r, *c, *t));

        off += r * c;

    }

    let (_t, mvec, vvec) = opt.state_vectors();

    let flat = |vecs: &[Vec<f32>]| -> Vec<f32> {

        let mut o = Vec::with_capacity(p.len());

        for (k, v) in vecs.iter().enumerate() {

            let want = layout_rc.get(k).map_or(0, |(r, c, _)| r * c);

            o.extend_from_slice(v);

            if v.len() < want {

                o.resize(o.len() + (want - v.len()), 0.0);

            }

        }

        o

    };

    crate::backend::hip::opt_seed(&layout, &p, &flat(&mvec), &flat(&vvec))
}

#[cfg(feature = "hip")]
pub(crate) fn gpu_opt_seed_ex(model: &mut MiniModel, opt: &AdamW, hybrid: &HybridOpt, use_muon: bool) -> bool {
    let layout_rc = param_layout(model);
    let mut layout: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(layout_rc.len());
    let mut p: Vec<f32> = Vec::new();
    let mut idx = 0usize;
    model.for_each_param(&mut idx, &mut |_, w, _| p.extend_from_slice(&w.data));
    let mut off = 0usize;
    for (r, c, t) in &layout_rc { layout.push((off, *r, *c, *t)); off += r * c; }
    let (_t, mvec, vvec) = opt.state_vectors();
    let flat = |vecs: &[Vec<f32>]| -> Vec<f32> {
        let mut o = Vec::with_capacity(p.len());
        for (k, v) in vecs.iter().enumerate() {
            let want = layout_rc.get(k).map_or(0, |(r, c, _)| r * c);
            o.extend_from_slice(v);
            if v.len() < want { o.resize(o.len() + (want - v.len()), 0.0); }
        }
        o
    };
    let total = p.len();
    let mask = if use_muon { muon_param_indices(model) } else { Vec::new() };
    // Flat Muon momentum for resume (zero for non-Muon spans).
    let mut mu_flat = vec![0.0f32; total];
    if use_muon {
        let (_t2, _m2, _v2, bufs) = hybrid.state_vectors();
        let mut o = 0usize;
        for (k, (r, c, _)) in layout_rc.iter().enumerate() {
            let n = r * c;
            if let Some(b) = bufs.get(&k) { mu_flat[o..o + n.min(b.len())].copy_from_slice(&b[..n.min(b.len())]); }
            o += n;
        }
    }
    crate::backend::hip::opt_seed_ex(&layout, &p, &flat(&mvec), &flat(&vvec), &mask, &opt.lr_mult, &mu_flat)
}



#[cfg(feature = "hip")]

pub(crate) fn hipb_seeded(model: &mut MiniModel, opt: &AdamW) -> bool {

    use crate::backend::hip as hipb;

    let _ = (model, opt);

    hipb::opt_seeded()

}



#[cfg(feature = "hip")]

pub(crate) fn gpu_opt_seed_check(model: &mut MiniModel, opt: &AdamW) -> bool {

    gpu_opt_seed(model, opt)

}



/// One whole training step on the device: per sequence [embed gather -> blocks forward ->

/// final norm -> head -> norm backward -> blocks backward -> embed scatter], then scale ->

/// clip -> AdamW + pack. Everything enqueues on one stream; one synchronize at the end.

/// Gradients accumulate in the device flat buffer; latents/codes download once after the

/// pack. Returns the mean loss, or `None` when the resident path is unavailable.

#[cfg(feature = "hip")]

pub(crate) fn gpu_sync_host(model: &mut MiniModel) -> bool {

    use crate::backend::hip as hipb;

    if !hipb::opt_seeded() {

        return true; // host mirrors already current before seeding

    }

    let total = hipb::opt_total();

    let mut flat_p = vec![0f32; total];

    if !hipb::opt_download_latents_flat(&mut flat_p) {

        return false;

    }

    {

        let mut off = 0usize;

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |_, w, _| {

            let n = w.data.len();

            w.data.copy_from_slice(&flat_p[off..off + n]);

            off += n;

        });

    }

    let Some(all) = hipb::opt_download_all_packed() else { return false };

    // Descriptor walk matching param_layout / BO construction in gpu_resident_step.

    let mut pi = 1usize; // 0 = embed

    for b in 0..model.blocks.len() {

        pi += 1; // norm1

        pi += match &model.blocks[b].mixer {

            crate::model::TokenMixer::Conv(m) => 3 + usize::from(m.cfg.tap_gate),

            crate::model::TokenMixer::Memory(_) => 5,

        };

        pi += 1; // norm2

        let up_i = pi; pi += 1;

        if model.blocks[b].mlp.subln.is_some() { pi += 1; }

        let down_i = pi; pi += 1;

        for (pidx, which) in [(up_i, 0usize), (down_i, 1usize)] {

            let (codes, pos, neg, scale) = &all[pidx];

            let tl = if which == 0 { &mut model.blocks[b].mlp.up.wq } else { &mut model.blocks[b].mlp.down.wq };

            if tl.rows == 0 || codes.is_empty() { return false; }

            tl.codes.clone_from(codes);

            tl.pos.clone_from(pos);

            tl.neg.clone_from(neg);

            tl.scale = *scale;

        }

    }

    pi += 1; // norm_f

    let head_i = pi;

    {

        let (codes, pos, neg, scale) = &all[head_i];

        if codes.is_empty() { return false; }

        model.head.wq.codes.clone_from(codes);

        model.head.wq.pos.clone_from(pos);

        model.head.wq.neg.clone_from(neg);

        model.head.wq.scale = *scale;

    }

    true

}



#[cfg(feature = "hip")]

pub(crate) fn gpu_resident_core(

    model: &mut MiniModel,

    sequences: &[&[u32]],

    targets_all: &[&[u32]],

) -> Option<f32> {
    gpu_resident_core_defer_loss(model, sequences, targets_all, false)
}

#[cfg(feature = "hip")]

#[cfg(feature = "hip")]
pub(crate) fn seg_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AAIE_SEGMENT_TIMING").is_some())
}

#[cfg(feature = "hip")]
pub(crate) fn seg_mark(ev: &mut Option<crate::backend::hip::HipEvent>) {
    if !seg_on() { return; }
    if std::env::var_os("AAIE_SEGMENT_SYNC").is_some() {
        let _ = crate::backend::hip::stream_sync();
    }
    if ev.is_none() { *ev = crate::backend::hip::event_timer_new(); }
    if let Some(e) = *ev { crate::backend::hip::event_record(e); }
}

#[cfg(feature = "hip")]
pub(crate) fn seg_elapsed(a: &Option<crate::backend::hip::HipEvent>, b: &Option<crate::backend::hip::HipEvent>) -> f32 {
    match (a, b) {
        (Some(x), Some(y)) => crate::backend::hip::event_elapsed_ms(*x, *y).unwrap_or(0.0),
        _ => 0.0,
    }
}

