// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::optim::{AdamW, HybridOpt};
use super::sched_run::{train_on_loaders_sched};
use super::toy::{RunReport, Schedule};
pub fn train_on_loaders(

    model: &mut MiniModel,

    loader: &mut DataLoader,

    val: Option<&mut DataLoader>,

    steps: usize,

    lr: f32,

    eval_every: usize,

    val_batches: usize,

    save_best: Option<&std::path::Path>,

) -> RunReport {

    train_on_loaders_sched(

        model,

        loader,

        val,

        steps,

        lr,

        eval_every,

        val_batches,

        save_best,

        &Schedule::default(),

        None,

        None,

    )

}



pub(crate) fn attach_opt_state(opt: &AdamW, ckpt: &mut crate::checkpoint::Checkpoint) {

    let (t, m, v) = opt.state_vectors();

    attach_adam_vectors(t, &m, &v, ckpt);

}



/// Pad AdamW moments to the checkpoint tensor layout (same order as `ckpt.tensors`).

pub(crate) fn attach_adam_vectors(

    t: usize,

    m: &[Vec<f32>],

    v: &[Vec<f32>],

    ckpt: &mut crate::checkpoint::Checkpoint,

) {

    let mut mm: Vec<Tensor> = Vec::with_capacity(ckpt.tensors.len());

    let mut vv: Vec<Tensor> = Vec::with_capacity(ckpt.tensors.len());

    for (i, tensor) in ckpt.tensors.iter().enumerate() {

        let n = tensor.data.len();

        let mut mv = m.get(i).cloned().unwrap_or_default();

        mv.resize(n, 0.0);

        let mut vv_i = v.get(i).cloned().unwrap_or_default();

        vv_i.resize(n, 0.0);

        mm.push(Tensor { shape: tensor.shape.clone(), data: mv });

        vv.push(Tensor { shape: tensor.shape.clone(), data: vv_i });

    }

    ckpt.opt = Some((t as u64, mm, vv));

}



/// Like [`attach_opt_state`], but for the hybrid Muon optimizer: AdamW moments for the

/// non-Muon parameters plus the Muon momentum buffers (OPT2), sorted by parameter index

/// so the file is deterministic.

/// Pull device Muon momentum into the host hybrid optimizer before a snapshot.
#[cfg(feature = "hip")]
pub(crate) fn sync_muon_moments(hybrid: &mut HybridOpt) {
    if !crate::backend::hip::opt_seeded() { return; }
    let bufs = crate::backend::hip::opt_download_muon();
    if bufs.is_empty() { return; }
    let mut map: HashMap<usize, Vec<f32>> = HashMap::new();
    for (i, b) in bufs.into_iter().enumerate() {
        if let Some(v) = b { map.insert(i, v); }
    }
    if !map.is_empty() {
        let (t, m, v, _old) = hybrid.state_vectors();
        hybrid.load_state((t, m, v, map));
    }
}

#[cfg(not(feature = "hip"))]
pub(crate) fn sync_muon_moments(_hybrid: &mut HybridOpt) {}

pub(crate) fn attach_hybrid_state(hybrid: &HybridOpt, ckpt: &mut crate::checkpoint::Checkpoint) {

    let (t, m, v, buf) = hybrid.state_vectors();

    attach_adam_vectors(t, &m, &v, ckpt);

    let mut indices: Vec<usize> = buf.keys().copied().collect();

    indices.sort_unstable();

    ckpt.muon_opt = Some(

        indices

            .into_iter()

            .map(|i| (i, Tensor { shape: vec![buf[&i].len()], data: buf[&i].clone() }))

            .collect(),

    );

}



pub(crate) fn attach_ema_state(shadow: &[Vec<f32>], ckpt: &mut crate::checkpoint::Checkpoint) {
    if shadow.is_empty() {
        return;
    }
    ckpt.ema = Some(
        shadow
            .iter()
            .map(|v| Tensor { shape: vec![v.len()], data: v.clone() })
            .collect(),
    );
}

/// Record the LR-schedule position of a snapshot so a later resume continues the
/// cosine/WSD curve instead of restarting warmup. `sched_step` is the global index
/// of the next step; `sched_total` is the plan length it was counted against.
pub(crate) fn attach_sched_state(sched_step: usize, sched_total: usize, ckpt: &mut crate::checkpoint::Checkpoint) {
    ckpt.sched_pos = Some((sched_step as u64, sched_total as u64));
}

/// Resume state for [`train_on_loaders_sched`]: AdamW `(t, m, v)` plus, for a Muon run,
/// the momentum buffers keyed by parameter index. An empty buffer map means a plain
/// AdamW checkpoint (or a Muon checkpoint whose buffers did not fit the current model).

#[derive(Clone, Debug, Default)]

pub struct ResumeState {

    pub t: usize,

    pub m: Vec<Vec<f32>>,

    pub v: Vec<Vec<f32>>,

    pub muon_buf: HashMap<usize, Vec<f32>>,

    /// EMA shadow in traversal order when the checkpoint carried an EMA1 section.
    /// Empty means no shadow was saved (plain run or old file).
    pub ema: Vec<Vec<f32>>,

    /// LR-schedule position from the checkpoint's SCH1 section: `(step, total)`. Zero
    /// means no saved position (old file) and resume restarts the schedule at step 0.
    pub sched_step: usize,

    pub sched_total: usize,

}



impl ResumeState {

    pub fn adamw(state: (usize, Vec<Vec<f32>>, Vec<Vec<f32>>)) -> Self {

        let (t, m, v) = state;

        Self { t, m, v, muon_buf: HashMap::new(), ema: Vec::new(), sched_step: 0, sched_total: 0 }

    }

    pub fn into_adamw(self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {

        (self.t, self.m, self.v)

    }

}





/// Flat snapshot of every parameter's data, in traversal order (for divergence rollback).

pub(crate) fn snapshot_params(model: &mut MiniModel) -> Vec<Vec<f32>> {

    let mut out = Vec::new();

    let mut idx = 0usize;

    model.for_each_param(&mut idx, &mut |_, w, _| out.push(w.data.clone()));

    out

}



pub(crate) fn restore_params(model: &mut MiniModel, snap: &[Vec<f32>]) {

    let mut idx = 0usize;

    model.for_each_param(&mut idx, &mut |i, w, _| {

        if let Some(d) = snap.get(i) {

            if d.len() == w.data.len() { w.data.copy_from_slice(d); }

        }

    });

    model.refresh_ternary();

}

