// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::gpu_seed::{param_layout};
#[derive(Clone, Debug)]

pub struct AdamW {

    pub lr: f32,

    pub beta1: f32,

    pub beta2: f32,

    pub eps: f32,

    pub weight_decay: f32,

    pub t: usize,

    pub(crate) m: HashMap<usize, Vec<f32>>,

    pub(crate) v: HashMap<usize, Vec<f32>>,

    /// Per-parameter-index learning-rate multipliers (different speeds for the embedding,

    /// the head and the body). Empty = all 1.0. Index follows traversal order.

    pub lr_mult: Vec<f32>,

    /// Hyperball: after the update, rescale each 2-D latent matrix to a fixed Frobenius

    /// norm (`hyperball_radius`); 0 = off. Replaces weight decay's push toward zero with

    /// a projection onto the sphere, which keeps the ternary scale factor stable.

    pub hyperball_radius: f32,

}



impl AdamW {

    pub fn new(lr: f32) -> Self {

        Self {

            lr,

                        beta1: 0.9,

            // 0.999 is the standard long-run value; 0.95 was the session-98 suspect for
            // noisy updates on the cosine tail, where the second moment forgets too fast.
            beta2: 0.999,

            eps: 1e-8,

            weight_decay: 0.01,

            t: 0,

            m: HashMap::new(),

            v: HashMap::new(),

            lr_mult: Vec::new(),

            hyperball_radius: 0.0,

        }

    }



    /// Hyperball projection: rescale a 2-D latent matrix to the target Frobenius norm.

    pub fn hyperball_project(param: &mut Tensor, radius: f32) {

        if radius <= 0.0 || param.shape.len() != 2 { return; }

        let norm: f32 = param.data.iter().map(|v| v * v).sum::<f32>().sqrt();

        if norm > 0.0 && norm.is_finite() {

            let s = radius / norm;

            for v in &mut param.data { *v *= s; }

        }

    }



    /// Snapshot `(t, m, v)` for every parameter index present, in index order.

    pub fn state_vectors(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {

        let max_idx = self.m.keys().chain(self.v.keys()).max().copied().unwrap_or(0);

        let mut m = Vec::with_capacity(max_idx + 1);

        let mut v = Vec::with_capacity(max_idx + 1);

        for i in 0..=max_idx {

            m.push(self.m.get(&i).cloned().unwrap_or_default());

            v.push(self.v.get(&i).cloned().unwrap_or_default());

        }

        (self.t, m, v)

    }



    /// Restore a snapshot taken with [`Self::state_vectors`]. Vectors shorter than the

    /// parameter are zero-padded; extra indices beyond the model are dropped by the caller.

    pub fn load_state(&mut self, state: (usize, Vec<Vec<f32>>, Vec<Vec<f32>>)) {

        let (t, m, v) = state;

        self.t = t;

        self.m = m.into_iter().enumerate().filter(|(_, x)| !x.is_empty()).collect();

        self.v = v.into_iter().enumerate().filter(|(_, x)| !x.is_empty()).collect();

    }



    /// One optimizer step over every parameter of `model`.

    pub fn apply(&mut self, model: &mut dyn Module) {

        self.t += 1;

        let t = self.t;

        let radius = self.hyperball_radius;

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |i, w, g| {

            self.update(i, t, w, g);

            if radius > 0.0 { Self::hyperball_project(w, radius); }

        });

    }



    pub(crate) fn update(&mut self, idx: usize, t: usize, param: &mut Tensor, grad: &[f32]) {

        let n = param.numel();

        assert_eq!(grad.len(), n, "optimizer: gradient length mismatch");



        let mult = if self.lr_mult.is_empty() { 1.0 } else { self.lr_mult.get(idx).copied().unwrap_or(1.0) };

        let (b1, b2, lr, eps, wd) = (self.beta1, self.beta2, self.lr * mult, self.eps, self.weight_decay);

        let bc1 = 1.0 - b1.powi(t as i32);

        let bc2 = 1.0 - b2.powi(t as i32);



        let m = self

            .m

            .entry(idx)

            .or_insert_with(|| vec![0.0f32; n]);

        let v = self

            .v

            .entry(idx)

            .or_insert_with(|| vec![0.0f32; n]);

        assert_eq!(m.len(), n);



        // Every parameter element is independent, so this is safe to split across threads.

        // Each element still does exactly the same arithmetic, in the same order.

        if n < 4096 {

            for i in 0..n {

                let g = grad[i];

                m[i] = b1 * m[i] + (1.0 - b1) * g;

                v[i] = b2 * v[i] + (1.0 - b2) * g * g;

                let m_hat = m[i] / bc1;

                let v_hat = v[i] / bc2;

                let update = m_hat / (v_hat.sqrt() + eps);

                param.data[i] -= lr * update;

                if wd != 0.0 {

                    param.data[i] -= lr * wd * param.data[i];

                }

            }

        } else {

            param

                .data

                .par_iter_mut()

                .zip(m.par_iter_mut())

                .zip(v.par_iter_mut())

                .enumerate()

                .for_each(|(i, ((p, mi), vi))| {

                    let g = grad[i];

                    *mi = b1 * *mi + (1.0 - b1) * g;

                    *vi = b2 * *vi + (1.0 - b2) * g * g;

                    let m_hat = *mi / bc1;

                    let v_hat = *vi / bc2;

                    let update = m_hat / (v_hat.sqrt() + eps);

                    *p -= lr * update;

                    if wd != 0.0 {

                        *p -= lr * wd * *p;

                    }

                });

        }

    }

}



/// Quintic Newton–Schulz orthogonalization step (Keller Jordan's Muon recipe).

/// Input `x` is a row-major `[rows, cols]` matrix (already transposed so rows <= cols).

/// Five iterations of `A = X X^T; B = b*A + c*A*A; X = a*X + B*X` with

/// `(a, b, c) = (3.4445, -4.7750, 2.0315)`. The result is not exactly `U V^T` but

/// `U S' V^T` with `S'` spread over roughly [0.5, 1.5] — harmless in practice.

pub fn newton_schulz_quintic(x: &mut [f32], rows: usize, cols: usize, iters: usize) {

    assert_eq!(x.len(), rows * cols);

    assert!(rows <= cols, "newton_schulz: work in rows<=cols orientation");

    let (a, b, c) = (3.4445f32, -4.7750f32, 2.0315f32);

    let mut buf = vec![0.0f32; rows * cols]; // A = X X^T stored in top-left rows x rows block via stride cols

    let mut bmat = vec![0.0f32; rows * cols];

    // Rows are independent outputs, so parallelizing over rows only removes the scalar

    // bottleneck (O(rows^2 * cols + rows^3) per matrix). The Gram matrix A = X X^T is

    // symmetric: only its upper triangle is computed, the lower is mirrored. Sums keep

    // their sequential order per element, so results match the scalar version bit for bit.

    for _ in 0..iters {

        // A = X * X^T (symmetric: upper triangle only, then mirror).

        buf.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {

            let xi = &x[i * cols..(i + 1) * cols];

            for j in i..rows {

                let xj = &x[j * cols..(j + 1) * cols];

                row[j] = xi.iter().zip(xj).map(|(a, b)| a * b).sum();

            }

        });

        // Mirror the upper triangle into the lower (single-threaded, O(rows^2) copies).

        for i in 0..rows {

            for j in (i + 1)..rows {

                buf[j * cols + i] = buf[i * cols + j];

            }

        }

        // B = b*A + c*A*A

        bmat.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {

            let bi = &buf[i * cols..(i + 1) * cols];

            let mut acc = vec![0.0f32; rows];

            for k in 0..rows {

                let bk = &buf[k * cols..(k + 1) * cols];

                for j in 0..rows {

                    acc[j] += bi[k] * bk[j];

                }

            }

            for j in 0..rows {

                row[j] = b * bi[j] + c * acc[j];

            }

        });

        // X = a*X + B*X (row-wise axpy: contiguous access to both operands)

        let mut next = vec![0.0f32; rows * cols];

        next.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {

            let bi = &bmat[i * cols..(i + 1) * cols];

            let xi = &x[i * cols..(i + 1) * cols];

            for j in 0..cols {

                row[j] = a * xi[j];

            }

            for k in 0..rows {

                let bk = bi[k];

                if bk != 0.0 {

                    let xk = &x[k * cols..(k + 1) * cols];

                    for j in 0..cols {

                        row[j] += bk * xk[j];

                    }

                }

            }

        });

        x.copy_from_slice(&next);

    }

}



/// Orthogonalize a gradient matrix `[rows, cols]` (any orientation): normalize to unit

/// Frobenius norm, transpose when rows > cols, run quintic NS, transpose back.

pub fn orthogonalize(g: &[f32], rows: usize, cols: usize, iters: usize) -> Vec<f32> {

    assert_eq!(g.len(), rows * cols);

    let norm: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();

    if !(norm > 0.0) || !norm.is_finite() {

        return vec![0.0f32; rows * cols];

    }

    let inv = 1.0 / (norm + 1e-7);

    if rows <= cols {

        let mut x: Vec<f32> = g.iter().map(|v| v * inv).collect();

        newton_schulz_quintic(&mut x, rows, cols, iters);

        x

    } else {

        // Work transposed: X = G^T [cols, rows], rows' = cols <= rows = cols'.

        let mut x = vec![0.0f32; rows * cols];

        for i in 0..rows {

            for j in 0..cols {

                x[j * rows + i] = g[i * cols + j] * inv;

            }

        }

        newton_schulz_quintic(&mut x, cols, rows, iters);

        // Transpose back to [rows, cols].

        let mut out = vec![0.0f32; rows * cols];

        for i in 0..cols {

            for j in 0..rows {

                out[j * cols + i] = x[i * rows + j];

            }

        }

        out

    }

}



/// Which parameters Muon owns, by traversal index. Muon takes the 2-D hidden-layer

/// matrices (MLP up/down latents, and the window-memory projections when present);

/// AdamW keeps the embedding, the head, all 1-D norms/biases and the conv taps.

/// Indices follow [`MiniModel::for_each_param`] order (see `param_layout`).

/// Muon owns 2-D hidden matrices. Peri-LN norms are 1-D (AdamW). MoE experts are
/// ternary 2-D matrices (Muon); the router is 2-D but stays AdamW (small selector).
/// MTP heads are output heads (AdamW), like the main head.
pub fn muon_param_indices(model: &mut MiniModel) -> Vec<bool> {

    let mut n = 0usize;

    model.for_each_param(&mut n, &mut |_, _, _| {});

    let mut muon = vec![false; n];

    let mut i = 1usize; // 0 = embed (AdamW)

    for b in &model.blocks {

        i += 1; // norm1 (AdamW)

        match &b.mixer {

            crate::model::TokenMixer::Conv(m) => {

                i += 3 + usize::from(m.cfg.tap_gate); // gate/val/gain[/sel] (AdamW)

            }

            crate::model::TokenMixer::Memory(_) => {

                // wq,wk,wv,wo are 2-D hidden matrices -> Muon; rel_bias last -> AdamW.

                for k in 0..4 {

                    if i + k < n { muon[i + k] = true; }

                }

                i += 5;

            }

        }

        if b.norm_mix_out.is_some() { i += 1; } // Peri-LN norm (AdamW)
        i += 1; // norm2 (AdamW)
        match &b.moe {
            Some(moe) => {
                for expert in &moe.experts {
                    if i < n { muon[i] = true; } // expert up
                    i += 1;
                    if expert.subln.is_some() { i += 1; }
                    if i < n { muon[i] = true; } // expert down
                    i += 1;
                }
                i += 1; // router (AdamW)
            }
            None => {
                if i < n { muon[i] = true; } // mlp.up latent
                i += 1;
                if b.mlp.subln.is_some() { i += 1; } // subln norm (AdamW)
                if i < n { muon[i] = true; } // mlp.down latent
                i += 1;
            }
        }
        if b.norm_mlp_out.is_some() { i += 1; } // Peri-LN norm (AdamW)

    }

    muon

}



/// Hybrid optimizer: Muon (momentum + Nesterov + quintic Newton–Schulz) for the 2-D

/// hidden matrices, AdamW for everything else. One LR (`lr`) drives both groups;

/// Muon updates are scaled by `sqrt(max(1, rows/cols))` so a single scheduler works

/// for both shapes (Keller Jordan's fan-in rule). Weight decay is decoupled and

/// applied before the update, as in the reference implementations.

///

/// The host HybridOpt runs this on CPU. The resident GPU path runs the same
/// Muon rule on-device (`opt_seed_ex` + device kernels in `kernels/muon.hip`)
/// when the Muon kernels loaded; otherwise training falls back to this host
/// optimizer (loudly, once — never silently).

#[derive(Clone, Debug)]

pub struct HybridOpt {

    pub lr: f32,

    pub momentum: f32,

    pub nesterov: bool,

    pub ns_steps: usize,

    pub weight_decay: f32,

    pub t: usize,

    /// Per-parameter LR multipliers (embedding/head vs body); applied to both the Muon

    /// update scale and the AdamW sub-state. Empty = uniform.

    pub lr_mult: Vec<f32>,

    pub hyperball_radius: f32,

    pub(crate) adam: AdamW,

    /// Momentum buffers per parameter index (Muon params only).

    pub(crate) momentum_buf: HashMap<usize, Vec<f32>>,

    /// Traversal mask, rebuilt whenever the model shape is first seen.

    pub(crate) muon_mask: Vec<bool>,

}



impl HybridOpt {

    pub fn new(lr: f32) -> Self {

        Self {

            lr,

            momentum: 0.95,

            nesterov: true,

            ns_steps: 5,

            weight_decay: 0.01,

            t: 0,

            lr_mult: Vec::new(),

            hyperball_radius: 0.0,

            adam: AdamW::new(lr),

            momentum_buf: HashMap::new(),

            muon_mask: Vec::new(),

        }

    }



    /// Snapshot for checkpointing: `(t, adam_m, adam_v, muon Momentum)`.

    pub fn state_vectors(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>, HashMap<usize, Vec<f32>>) {

        let (_t, m, v) = self.adam.state_vectors();

        (self.t, m, v, self.momentum_buf.clone())

    }



    pub fn load_state(&mut self, state: (usize, Vec<Vec<f32>>, Vec<Vec<f32>>, HashMap<usize, Vec<f32>>)) {

        let (t, m, v, buf) = state;

        self.t = t;

        self.adam.load_state((t, m, v));

        self.momentum_buf = buf;

    }



    pub fn adam(&self) -> &AdamW { &self.adam }

    pub fn adam_mut(&mut self) -> &mut AdamW { &mut self.adam }



    /// One hybrid step. `model` is the full model (Muon mask is derived from it).

    /// AdamW sub-state uses its own step counter, kept in sync here.

    pub fn apply(&mut self, model: &mut MiniModel) {

        self.t += 1;

        self.adam.t = self.t;

        self.adam.lr = self.lr;

        self.adam.weight_decay = self.weight_decay;

        // Refresh the mask when the traversal size changes (first call / shape change).

        let need = {

            let mut n = 0usize;

            model.for_each_param(&mut n, &mut |_, _, _| {});

            n

        };

        if self.muon_mask.len() != need {

            self.muon_mask = muon_param_indices(model);

        }

        let (lr, mom, nesterov, wd, ns_steps) = (self.lr, self.momentum, self.nesterov, self.weight_decay, self.ns_steps);

        let mults = self.lr_mult.clone();

        let radius = self.hyperball_radius;

        self.adam.lr_mult = mults.clone();

        self.adam.hyperball_radius = radius;

        let mask = self.muon_mask.clone();

        let adam = &mut self.adam;

        let bufs = &mut self.momentum_buf;

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |i, w, g| {

            let is_muon = mask.get(i).copied().unwrap_or(false) && w.shape.len() == 2;

            if !is_muon {

                adam.update(i, self.t, w, g);

                return;

            }

            let (rows, cols) = (w.shape[0], w.shape[1]);

            let n = rows * cols;

            let buf = bufs.entry(i).or_insert_with(|| vec![0.0f32; n]);

            if buf.len() != n { buf.resize(n, 0.0); }

            for k in 0..n {

                buf[k] = mom * buf[k] + g[k];

            }

            let upd_dir: Vec<f32> = if nesterov {

                (0..n).map(|k| g[k] + mom * buf[k]).collect()

            } else {

                buf.clone()

            };

            let ortho = orthogonalize(&upd_dir, rows, cols, ns_steps);

            let fan_scale = (rows as f32 / cols as f32).max(1.0).sqrt();

            let mult = if mults.is_empty() { 1.0 } else { mults.get(i).copied().unwrap_or(1.0) };

            for k in 0..n {

                if wd != 0.0 {

                    w.data[k] -= lr * mult * wd * w.data[k];

                }

                w.data[k] -= lr * mult * fan_scale * ortho[k];

            }

            if radius > 0.0 { AdamW::hyperball_project(w, radius); }

        });

    }

}

