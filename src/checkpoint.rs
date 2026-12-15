//! A tiny hand-written checkpoint format (no `serde`, no `safetensors` dependency).
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! magic      8 bytes  "AAIECKP1"
//! tag_len    u32
//! tag        tag_len bytes (UTF-8)
//! count      u32                      number of tensors
//! per tensor:
//!   rank     u32
//!   dims     rank × u64
//!   len      u64
//!   data     len × f32
//! ```
//!
//! Tensor order is the model's [`crate::nn::Module::for_each_param`] traversal order, which is
//! deterministic; `restore` validates every shape so a mismatched config fails loudly.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::model::MiniModel;
use crate::nn::Module;
use crate::observe::stats;
use crate::tensor::Tensor;

const MAGIC: &[u8; 8] = b"AAIECKP1";

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub tag: String,
    pub tensors: Vec<Tensor>,
    /// Model config stored in the file (CFG1 section), if present. Old files: None.
    pub cfg: Option<crate::model::Config>,
    /// AdamW state `(t, m, v)` in the same traversal order as `tensors`, if this checkpoint
    /// was written with optimizer state. `None` for old weights-only files.
    pub opt: Option<(u64, Vec<Tensor>, Vec<Tensor>)>,
    /// Muon momentum buffers `(parameter index, buffer)` for the hybrid optimizer's
    /// 2-D hidden matrices (OPT2 section after OPT1). `None` for AdamW-only and old files;
    /// only meaningful together with `opt` (which carries the shared step counter).
    pub muon_opt: Option<Vec<(usize, Tensor)>>,
    /// EMA shadow weights (EMA1 section, written after OPT2 when present) in the same
    /// traversal order as `tensors`. `None` for runs without `--ema-decay` and old files:
    /// a missing section reads as plain live weights, never as an error.
    pub ema: Option<Vec<Tensor>>,
    /// LR-schedule position `(schedule_step, schedule_total)`: the step index the next
    /// training step consumes and the plan length it was counted against (SCH1 section,
    /// written after OPT2/EMA1 when present). `None` for old files and weights-only
    /// captures: resume then restarts the schedule from step 0 (the historical behavior).
    pub sched_pos: Option<(u64, u64)>,
}

/// Magic for the optional optimizer-state section appended after the tensor list.
const OPT_MAGIC: &[u8; 4] = b"OPT1";
/// Magic for the Muon momentum section appended after OPT1 (hybrid optimizer only).
const MUON_OPT_MAGIC: &[u8; 4] = b"OPT2";
/// Magic for the EMA shadow-weights section appended after OPT2 (EMA runs only).
const EMA_MAGIC: &[u8; 4] = b"EMA1";

impl Checkpoint {
    /// Capture every parameter of `model` (weights only, no optimizer state).
    pub fn capture(model: &mut MiniModel, tag: &str) -> Self {
        let mut tensors = Vec::new();
        let mut idx = 0usize;
        model.for_each_param(&mut idx, &mut |_, w, _| tensors.push(w.clone()));
        Self {
            tag: tag.to_string(),
            tensors,
            cfg: Some(model.cfg.clone()),
            opt: None,
            muon_opt: None,
            ema: None,
            sched_pos: None,
        }
    }

    /// Copy the checkpoint into `model`, validating shapes.
    pub fn restore(&self, model: &mut MiniModel) -> Result<(), String> {
        let mut expected = Vec::new();
        let mut idx = 0usize;
        model.for_each_param(&mut idx, &mut |_, w, _| expected.push(w.shape.clone()));

        if expected.len() != self.tensors.len() {
            return Err(format!(
                "checkpoint has {} tensors, model expects {}",
                self.tensors.len(),
                expected.len()
            ));
        }
        let mut migrated = false;
        for (i, (want, got)) in expected.iter().zip(&self.tensors).enumerate() {
            if *want != got.shape {
                // Migration path: a 2-D weight matrix that only grew in its last dimension
                // (the conv mixer gained far taps when TAPS went 7 -> 10). Copy the old
                // columns one-to-one; new columns (taps 64/128/256) start at zero, which
                // equals "tap unused" and keeps the old behaviour until fine-tuning.
                let mig = want.len() == 2
                    && got.shape.len() == 2
                    && want[0] == got.shape[0]
                    && want[1] > got.shape[1]
                    && got.shape[1] > 0;
                if !mig {
                    return Err(format!(
                        "tensor {i}: checkpoint shape {:?} != model shape {:?}",
                        got.shape, want
                    ));
                }
                migrated = true;
            }
        }
        if migrated {
            eprintln!(
                "note: checkpoint {tag:?} predates the far taps (TAPS grew); \
                 new tap columns start at zero",
                tag = self.tag
            );
        }

        let mut k = 0usize;
        model.for_each_param(&mut idx, &mut |_, w, _| {
            let src = &self.tensors[k];
            if src.shape == w.shape {
                w.data.copy_from_slice(&src.data);
            } else {
                // [rows, old_taps] -> [rows, new_taps]: copy column by column. Zero first:
                // the freshly built model holds random init values in the new columns.
                for v in w.data.iter_mut() {
                    *v = 0.0;
                }
                let (rows, old_cols, new_cols) = (src.shape[0], src.shape[1], w.shape[1]);
                for r in 0..rows {
                    let s = r * old_cols;
                    let d = r * new_cols;
                    w.data[d..d + old_cols].copy_from_slice(&src.data[s..s + old_cols]);
                }
            }
            k += 1;
        });
        model.refresh_ternary();
        Ok(())
    }

    pub fn write(&self, path: &Path) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC)?;
        let tag = self.tag.as_bytes();
        w.write_all(&(tag.len() as u32).to_le_bytes())?;
        w.write_all(tag)?;
        w.write_all(&(self.tensors.len() as u32).to_le_bytes())?;
        for t in &self.tensors {
            w.write_all(&(t.shape.len() as u32).to_le_bytes())?;
            for d in &t.shape {
                w.write_all(&(*d as u64).to_le_bytes())?;
            }
            w.write_all(&(t.data.len() as u64).to_le_bytes())?;
            for v in &t.data {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        if let Some(c) = &self.cfg {
            w.write_all(b"CFG1")?;
            let kind: u32 = match c.kind { crate::model::MixerKind::Conv => 0, crate::model::MixerKind::Memory => 1 };
            let vals: [u64; 6] = [c.vocab as u64, c.d_model as u64, c.n_layers as u64, c.d_ff as u64, c.attn_window as u64, kind as u64];
            for v in vals { w.write_all(&v.to_le_bytes())?; }
            w.write_all(&(c.tap_gate as u8).to_le_bytes())?;
            w.write_all(&(c.subln as u8).to_le_bytes())?;
            for d in c.dilations { w.write_all(&(d as u64).to_le_bytes())?; }
            // CFG2 tail: activation kind + per-layer pyramid taps. Readers of old files
            // stop after CFG1 and keep act=Silu, dilations_by_layer=None.
            w.write_all(b"CFG2")?;
            let act_v: u64 = if c.act == crate::nn::act::ActKind::Relu2 { 1 } else { 0 };
            w.write_all(&act_v.to_le_bytes())?;
            match &c.dilations_by_layer {
                Some(by_layer) => {
                    w.write_all(&(by_layer.len() as u32).to_le_bytes())?;
                    for d in by_layer { for v in d { w.write_all(&(*v as u64).to_le_bytes())?; } }
                }
                None => w.write_all(&0u32.to_le_bytes())?,
            }
            // CFG3 tail: tied + mup flags. Old files end after CFG2 (both false).
            w.write_all(b"CFG3")?;
            w.write_all(&[c.tied_embed_head as u8, c.mup as u8])?;
            // CFG4 tail: pooled far-memory (levels, stride). Old files end after CFG3
            // and read as pool off.
            w.write_all(b"CFG4")?;
            w.write_all(&(c.pool_levels as u64).to_le_bytes())?;
            w.write_all(&(c.pool_stride as u64).to_le_bytes())?;
            // CFG5 tail: peri-LN, recurrent depth, MoE, MTP. Old files end after CFG4.
            w.write_all(b"CFG5")?;
            w.write_all(&[c.peri_ln as u8])?;
            w.write_all(&(c.loops as u64).to_le_bytes())?;
            w.write_all(&(c.moe_experts as u64).to_le_bytes())?;
            w.write_all(&(c.moe_topk as u64).to_le_bytes())?;
            w.write_all(&(c.mtp_heads as u64).to_le_bytes())?;
            // CFG6 tail: BOS/EOS markers. Old files end after CFG5 (markers off).
            w.write_all(b"CFG6")?;
            w.write_all(&[c.bos_eos as u8])?;
        }
        if let Some((t, m, v)) = &self.opt {
            w.write_all(OPT_MAGIC)?;
            w.write_all(&t.to_le_bytes())?;
            w.write_all(&(m.len() as u32).to_le_bytes())?;
            for tensor in m.iter().chain(v.iter()) {
                w.write_all(&(tensor.data.len() as u64).to_le_bytes())?;
                for x in &tensor.data {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
        }
        if let Some(buffers) = &self.muon_opt {
            // Sparse (index, buffer) pairs: only Muon-owned parameters carry momentum, and
            // their indices must match the traversal order of `tensors` on restore.
            w.write_all(MUON_OPT_MAGIC)?;
            w.write_all(&(buffers.len() as u32).to_le_bytes())?;
            for (idx, tensor) in buffers {
                w.write_all(&(*idx as u32).to_le_bytes())?;
                w.write_all(&(tensor.data.len() as u64).to_le_bytes())?;
                for x in &tensor.data {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
        }
        if let Some(shadow) = &self.ema {
            // EMA shadow in traversal order, lengths only (shapes live in `tensors`).
            w.write_all(EMA_MAGIC)?;
            w.write_all(&(shadow.len() as u32).to_le_bytes())?;
            for tensor in shadow {
                w.write_all(&(tensor.data.len() as u64).to_le_bytes())?;
                for x in &tensor.data {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
        }
        if let Some((sched_step, sched_total)) = &self.sched_pos {
            // SCH1 tail: where in the LR schedule this snapshot sits. The section is last
            // so older readers stop at OPT1/OPT2/EMA1 and simply never see it.
            w.write_all(b"SCH1")?;
            w.write_all(&sched_step.to_le_bytes())?;
            w.write_all(&sched_total.to_le_bytes())?;
        }
        w.flush()
    }

    pub fn read(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not an AAIE checkpoint (bad magic)",
            ));
        }
        let tag_len = read_u32(&mut r)? as usize;
        let mut tag_bytes = vec![0u8; tag_len];
        r.read_exact(&mut tag_bytes)?;
        let tag = String::from_utf8(tag_bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "tag is not UTF-8"))?;

        let count = read_u32(&mut r)? as usize;
        let mut tensors = Vec::with_capacity(count);
        for _ in 0..count {
            let rank = read_u32(&mut r)? as usize;
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                shape.push(read_u64(&mut r)? as usize);
            }
            let len = read_u64(&mut r)? as usize;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                let mut buf = [0u8; 4];
                r.read_exact(&mut buf)?;
                data.push(f32::from_le_bytes(buf));
            }
            let expect: usize = shape.iter().product();
            if expect != data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("tensor shape {shape:?} does not match {len} values"),
                ));
            }
            tensors.push(Tensor { shape, data });
        }
        let mut opt = None;
        let mut muon_opt: Option<Vec<(usize, Tensor)>> = None;
        let mut cfg: Option<crate::model::Config> = None;
        let mut tail = [0u8; 4];
        let mut have_more = r.read_exact(&mut tail).is_ok();
        if have_more && &tail == b"CFG1" {
            macro_rules! rd_u64 {
                () => {{ let mut b = [0u8; 8]; r.read_exact(&mut b)?; u64::from_le_bytes(b) }};
            }
            let vocab = rd_u64!() as usize;
            let d_model = rd_u64!() as usize;
            let n_layers = rd_u64!() as usize;
            let d_ff = rd_u64!() as usize;
            let attn_window = rd_u64!() as usize;
            let kind_v = rd_u64!();
            let mut flags = [0u8; 2];
            r.read_exact(&mut flags)?;
            let mut dilations = [0usize; crate::mixer::TAPS - 1];
            for d in dilations.iter_mut() { *d = rd_u64!() as usize; }
            // CFG2 tail (optional): act kind + per-layer pyramid taps. Old files end here
            // and keep act=Silu, dilations_by_layer=None (the historical behaviour).
            let (act, dilations_by_layer, tied_embed_head) = match r.read_exact(&mut tail) {
                Ok(()) if &tail == b"CFG2" => {
                    let mut b = [0u8; 8];
                    r.read_exact(&mut b)?;
                    let act_v = u64::from_le_bytes(b);
                    let tied_embed_head = false; // tied/mup live in the CFG3 tail below
                    let act = if act_v == 1 { crate::nn::act::ActKind::Relu2 } else { crate::nn::act::ActKind::Silu };
                    let mut b4 = [0u8; 4];
                    r.read_exact(&mut b4)?;
                    let nlayers = u32::from_le_bytes(b4) as usize;
                    let mut by_layer = Vec::new();
                    for _ in 0..nlayers {
                        let mut d = [0usize; crate::mixer::TAPS - 1];
                        for x in d.iter_mut() { *x = rd_u64!() as usize; }
                        by_layer.push(d);
                    }
                    have_more = r.read_exact(&mut tail).is_ok();
                    (act, Some(by_layer), tied_embed_head)
                }
                _ => (crate::nn::act::ActKind::Silu, None, false),
            };
            cfg = Some(crate::model::Config {
                vocab, d_model, n_layers, dilations, d_ff,
                tap_gate: flags[0] != 0,
                bos_eos: false,
                kind: if kind_v == 1 { crate::model::MixerKind::Memory } else { crate::model::MixerKind::Conv },
                attn_window,
                subln: flags[1] != 0,
                act,
                dilations_by_layer,
                tied_embed_head,
                mup: false,
                pool_levels: 0,
                pool_stride: crate::mixer::DEFAULT_POOL_STRIDE,
                peri_ln: false,
                loops: 1,
                moe_experts: 0,
                moe_topk: crate::model::DEFAULT_MOE_TOPK,
                mtp_heads: 0,
            });
            if &tail == b"CFG3" {
                let mut fl = [0u8; 2];
                if r.read_exact(&mut fl).is_ok() {
                    if let Some(c) = cfg.as_mut() {
                        c.tied_embed_head = fl[0] != 0;
                        c.mup = fl[1] != 0;
                    }
                }
                have_more = r.read_exact(&mut tail).is_ok();
            }
            if &tail == b"CFG4" {
                let lv = rd_u64!() as usize;
                let st = rd_u64!() as usize;
                if let Some(c) = cfg.as_mut() {
                    c.pool_levels = lv;
                    c.pool_stride = st;
                }
                have_more = r.read_exact(&mut tail).is_ok();
            }
            if &tail == b"CFG5" {
                let mut pf = [0u8; 1];
                r.read_exact(&mut pf)?;
                let lp = rd_u64!() as usize;
                let me = rd_u64!() as usize;
                let tk = rd_u64!() as usize;
                let mh = rd_u64!() as usize;
                if let Some(c) = cfg.as_mut() {
                    c.peri_ln = pf[0] != 0;
                    c.loops = lp.max(1);
                    c.moe_experts = me;
                    c.moe_topk = tk.max(1);
                    c.mtp_heads = mh;
                }
                have_more = r.read_exact(&mut tail).is_ok();
            }
            if &tail == b"CFG6" {
                let mut bf = [0u8; 1];
                r.read_exact(&mut bf)?;
                if let Some(c) = cfg.as_mut() { c.bos_eos = bf[0] != 0; }
                have_more = r.read_exact(&mut tail).is_ok();
            }
            if &tail != b"OPT1" { have_more = have_more && &tail == b"OPT1"; }
        }
        if have_more && &tail == OPT_MAGIC {
            let t = read_u64(&mut r)?;
            let n = read_u32(&mut r)? as usize;
            let mut read_group = || -> io::Result<Vec<Tensor>> {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let len = read_u64(&mut r)? as usize;
                    let mut data = Vec::with_capacity(len);
                    for _ in 0..len {
                        let mut buf = [0u8; 4];
                        r.read_exact(&mut buf)?;
                        data.push(f32::from_le_bytes(buf));
                    }
                    out.push(Tensor { shape: vec![len], data });
                }
                Ok(out)
            };
            let m = read_group()?;
            let v = read_group()?;
            opt = Some((t, m, v));
            // OPT2 (Muon momentum) follows OPT1 when this checkpoint was written by a
            // hybrid-optimizer run; old AdamW-only files simply end here.
            have_more = r.read_exact(&mut tail).is_ok();
        }
        if have_more && &tail == MUON_OPT_MAGIC {
            let n = read_u32(&mut r)? as usize;
            let mut buffers = Vec::with_capacity(n);
            for _ in 0..n {
                let idx = read_u32(&mut r)? as usize;
                let len = read_u64(&mut r)? as usize;
                let mut data = Vec::with_capacity(len);
                for _ in 0..len {
                    let mut buf = [0u8; 4];
                    r.read_exact(&mut buf)?;
                    data.push(f32::from_le_bytes(buf));
                }
                buffers.push((idx, Tensor { shape: vec![len], data }));
            }
            muon_opt = Some(buffers);
            have_more = r.read_exact(&mut tail).is_ok();
        }
        let mut ema = None;
        if have_more && &tail == EMA_MAGIC {
            let n = read_u32(&mut r)? as usize;
            let mut tensors = Vec::with_capacity(n);
            for _ in 0..n {
                let len = read_u64(&mut r)? as usize;
                let mut data = Vec::with_capacity(len);
                for _ in 0..len {
                    let mut buf = [0u8; 4];
                    r.read_exact(&mut buf)?;
                    data.push(f32::from_le_bytes(buf));
                }
                tensors.push(Tensor { shape: vec![len], data });
            }
            ema = Some(tensors);
            have_more = r.read_exact(&mut tail).is_ok();
        }
        let mut sched_pos = None;
        if have_more && &tail == b"SCH1" {
            let s = read_u64(&mut r)?;
            let total = read_u64(&mut r)?;
            sched_pos = Some((s, total));
        }
        Ok(Self { tag, tensors, cfg, opt, muon_opt, ema, sched_pos })
    }

    /// One-line summary per tensor (shape, absmax, non-finite count) — checkpoint debugging.
    pub fn describe(&self) -> Vec<String> {
        self.tensors
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let st = stats(&t.data);
                format!(
                    "#{i} shape={:?} len={} absmax={:.4} mean={:.4} non_finite={}",
                    t.shape, st.len, st.absmax, st.mean, st.non_finite
                )
            })
            .collect()
    }
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
