//! Content-addressed window memory — a cheap stand-in for attention.
//!
//! # What this is
//!
//! Every token builds a query, the last `W` tokens give keys and values, and the output is a
//! softmax-weighted sum of those values:
//!
//! ```text
//! q_t, k_t, v_t = W_q·x_t, W_k·x_t, W_v·x_t
//! s_{t,j}       = q_t · k_{t-j} / √d + b_j          j = 0..W-1, j ≤ t
//! p_{t,:}       = softmax(s_{t,:})                   masked entries are dropped, not zeroed
//! o_t           = Σ_j p_{t,j} · v_{t-j}
//! y_t           = W_o · o_t
//! ```
//!
//! # Why it is not "attention" in the bad sense
//!
//! * No `T×T` matrix: each token scores exactly `W` keys, so work and memory are `O(T·W)`.
//! * No KV cache growth: the same finite input window as the convolution mixer (`W-1` rows).
//! * No recurrence and no hidden state with decay.
//!
//! The difference from the convolution mixer is that the weights on past tokens are **computed
//! from content** (`q_t · k_{t-j}`) instead of being fixed per channel. That is exactly the
//! ability a fixed-tap convolution lacks: "find the token I saw earlier that looks like this one
//! and copy what followed it".
//!
//! # Backward
//!
//! Written by hand, standard softmax Jacobian:
//! `ds_{t,j} = p_{t,j}·(dp_{t,j} − Σ_j p_{t,j}·dp_{t,j})`, then `dq`/`dk`/`dv` and the four
//! weight gradients. Checked against finite differences in `test/window_attn.rs`.
//!
//! # Stepwise inference
//!
//! The state is the last `W-1` **input rows** plus a count of how many are real. `forward_stateful`
//! builds `[window | x]` and runs the same `mix` kernel with a mask offset, so a token-by-token
//! decode is bit-identical to a batched pass — including the first tokens of a sequence, where the
//! window still contains padding.

use crate::nn::{Module, ParamVisitor};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// Default number of positions a token can look at, including itself.
pub const DEFAULT_WINDOW: usize = 64;

/// Shape of the memory mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryConfig {
    pub d_model: usize,
    /// Keys per token, including the token itself.
    pub window: usize,
}

impl MemoryConfig {
    pub fn assert_valid(&self) {
        assert!(self.d_model > 0, "d_model must be > 0");
        assert!(self.window > 0, "window must be > 0");
    }

    /// Past rows the stateful path must keep (`window - 1`).
    pub fn window_len(&self) -> usize {
        self.window - 1
    }
}

/// Soft, content-addressed memory over the last `window` tokens.
#[derive(Clone, Debug)]
pub struct WindowMemory {
    pub cfg: MemoryConfig,
    /// Query projection `[d_model, d_model]`.
    pub wq: Tensor,
    pub wq_grad: Vec<f32>,
    /// Key projection `[d_model, d_model]`.
    pub wk: Tensor,
    pub wk_grad: Vec<f32>,
    /// Value projection `[d_model, d_model]`.
    pub wv: Tensor,
    pub wv_grad: Vec<f32>,
    /// Output projection `[d_model, d_model]`.
    pub wo: Tensor,
    pub wo_grad: Vec<f32>,
    /// Score bias per relative distance `[window]` (init 0).
    pub rel_bias: Tensor,
    pub rel_bias_grad: Vec<f32>,
    /// Last `window_len()` input rows, oldest first (inference only).
    history: Vec<f32>,
    /// How many of those rows are real tokens (the rest is padding).
    filled: usize,
    x_cache: Tensor,
    q_cache: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    p_cache: Tensor,
    o_cache: Tensor,
    pad_cache: usize,
}

impl WindowMemory {
    pub fn new(cfg: MemoryConfig, rng: &mut Rng) -> Self {
        cfg.assert_valid();
        let d = cfg.d_model;
        let dense = |rng: &mut Rng| {
            let std = 1.0 / (d as f32).sqrt();
            let mut t = Tensor::zeros(vec![d, d]);
            for v in t.data.iter_mut() {
                *v = rng.normal_with_std(std);
            }
            (t, vec![0.0f32; d * d])
        };
        let (wq, wq_grad) = dense(rng);
        let (wk, wk_grad) = dense(rng);
        let (wv, wv_grad) = dense(rng);
        let (wo, wo_grad) = dense(rng);
        let m = cfg.window_len();
        Self {
            cfg,
            wq,
            wq_grad,
            wk,
            wk_grad,
            wv,
            wv_grad,
            wo,
            wo_grad,
            rel_bias: Tensor::zeros(vec![cfg.window]),
            rel_bias_grad: vec![0.0; cfg.window],
            history: vec![0.0; m * d],
            filled: 0,
            x_cache: Tensor::zeros(vec![0, d]),
            q_cache: Tensor::zeros(vec![0, d]),
            k_cache: Tensor::zeros(vec![0, d]),
            v_cache: Tensor::zeros(vec![0, d]),
            p_cache: Tensor::zeros(vec![0, cfg.window]),
            o_cache: Tensor::zeros(vec![0, d]),
            pad_cache: 0,
        }
    }

    /// Window size in floats, plus one slot for the "filled" count.
    pub fn state_len(&self) -> usize {
        self.history.len() + 1
    }

    pub fn reset_state(&mut self) {
        self.history.fill(0.0);
        self.filled = 0;
    }

    pub fn snapshot_state(&self) -> Vec<f32> {
        let mut s = self.history.clone();
        s.push(self.filled as f32);
        s
    }

    pub fn restore_state(&mut self, state: &[f32]) {
        assert_eq!(
            state.len(),
            self.history.len() + 1,
            "WindowMemory::restore_state: wrong window length"
        );
        let (hist, last) = state.split_at(self.history.len());
        self.history.copy_from_slice(hist);
        self.filled = (last[0] as usize).min(self.cfg.window_len());
    }

    /// Backward-cache snapshot for recurrent-depth loop stacks.
    pub fn cache_snapshot(&self) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, usize) {
        (self.x_cache.clone(), self.q_cache.clone(), self.k_cache.clone(), self.v_cache.clone(), self.p_cache.clone(), self.o_cache.clone(), self.pad_cache)
    }

    pub fn cache_restore(&mut self, s: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, usize)) {
        (self.x_cache, self.q_cache, self.k_cache, self.v_cache, self.p_cache, self.o_cache, self.pad_cache) = s;
    }

    /// Scores, softmax and the weighted sum over the last `window` rows.
    ///
    /// `pad` leading rows of `x` are **not** tokens (window padding); a query may not attend to
    /// them. In the training path `pad = 0`.
    fn mix(&self, x: &Tensor, pad: usize)
    -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        let d = self.cfg.d_model;
        let w = self.cfg.window;
        let t_len = x.rows();
        assert_eq!(x.cols(), d, "WindowMemory: input width mismatch");
        assert!(pad <= t_len, "WindowMemory: padding wider than the input");
        let scale = 1.0 / (d as f32).sqrt();

        let q = Tensor::matmul_nt(x, &self.wq);
        let k = Tensor::matmul_nt(x, &self.wk);
        let v = Tensor::matmul_nt(x, &self.wv);

        let mut p = Tensor::zeros(vec![t_len, w]);
        let mut s = vec![0.0f32; t_len * w];
        for t in pad..t_len {
            let jmax = (t - pad).min(w - 1);
            let mut mx = f32::NEG_INFINITY;
            for j in 0..=jmax {
                let pos = t - j;
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += q.data[t * d + c] * k.data[pos * d + c];
                }
                let score = acc * scale + self.rel_bias.data[j];
                s[t * w + j] = score;
                if score > mx {
                    mx = score;
                }
            }
            let mut sum = 0.0f32;
            for j in 0..=jmax {
                let e = (s[t * w + j] - mx).exp();
                s[t * w + j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for j in 0..=jmax {
                p.data[t * w + j] = s[t * w + j] * inv;
            }
        }

        let mut o = Tensor::zeros(vec![t_len, d]);
        for t in pad..t_len {
            let jmax = (t - pad).min(w - 1);
            for c in 0..d {
                let mut acc = 0.0f32;
                for j in 0..=jmax {
                    acc += p.data[t * w + j] * v.data[(t - j) * d + c];
                }
                o.data[t * d + c] = acc;
            }
        }

        let y = Tensor::matmul_nt(&o, &self.wo);
        (q, k, v, p, o, y)
    }

    /// Forward with an explicit padding offset (used by the stateful path).
    fn forward_padded(&mut self, x: &Tensor, pad: usize) -> Tensor {
        let (q, k, v, p, o, y) = self.mix(x, pad);
        self.x_cache = x.clone();
        self.q_cache = q;
        self.k_cache = k;
        self.v_cache = v;
        self.p_cache = p;
        self.o_cache = o;
        self.pad_cache = pad;
        y
    }

    /// Training forward: `x [t, d_model] -> [t, d_model]`.
    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        self.forward_padded(x, 0)
    }

    /// Inference forward: continue from the stored input window.
    pub fn forward_stateful(&mut self, x: &Tensor) -> Tensor {
        let d = self.cfg.d_model;
        let m = self.cfg.window_len();
        let t_len = x.rows();
        assert_eq!(x.cols(), d, "WindowMemory: input width mismatch");
        if m == 0 {
            return self.forward(x);
        }

        let pad = m - self.filled;
        let mut ext = Tensor::zeros(vec![m + t_len, d]);
        ext.data[..m * d].copy_from_slice(&self.history);
        ext.data[m * d..].copy_from_slice(&x.data);

        let out_ext = self.forward_padded(&ext, pad);
        let tail = out_ext.data[m * d..].to_vec();
        self.history.copy_from_slice(&ext.data[t_len * d..]);
        self.filled = (self.filled + t_len).min(m);
        Tensor::from_vec(vec![t_len, d], tail)
    }

    /// Backward: accumulates parameter gradients and returns `dx`.
    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        let d = self.cfg.d_model;
        let w = self.cfg.window;
        let t_len = dy.rows();
        assert_eq!(t_len, self.x_cache.rows(), "WindowMemory: grad rows");
        let pad = self.pad_cache;
        let scale = 1.0 / (d as f32).sqrt();

        // dout = dy·Wo, dWo += Σ_t dyᵀ·o
        let mut dout = Tensor::zeros(vec![t_len, d]);
        for t in 0..t_len {
            for i in 0..d {
                let mut acc = 0.0f32;
                for o in 0..d {
                    acc += dy.data[t * d + o] * self.wo.data[o * d + i];
                }
                dout.data[t * d + i] = acc;
            }
        }
        let dwo = Tensor::matmul_tn(dy, &self.o_cache);
        add_into(&mut self.wo_grad, &dwo.data);

        // dv and dp
        let mut dv = Tensor::zeros(vec![t_len, d]);
        let mut dp = vec![0.0f32; t_len * w];
        for t in pad..t_len {
            let jmax = (t - pad).min(w - 1);
            for j in 0..=jmax {
                let pos = t - j;
                let pj = self.p_cache.data[t * w + j];
                let mut acc = 0.0f32;
                for c in 0..d {
                    dv.data[pos * d + c] += pj * dout.data[t * d + c];
                    acc += dout.data[t * d + c] * self.v_cache.data[pos * d + c];
                }
                dp[t * w + j] = acc;
            }
        }

        // ds and the query/key gradients
        let mut dq = Tensor::zeros(vec![t_len, d]);
        let mut dk = Tensor::zeros(vec![t_len, d]);
        for t in pad..t_len {
            let jmax = (t - pad).min(w - 1);
            let mut dot = 0.0f32;
            for j in 0..=jmax {
                dot += self.p_cache.data[t * w + j] * dp[t * w + j];
            }
            for j in 0..=jmax {
                let pj = self.p_cache.data[t * w + j];
                let ds = pj * (dp[t * w + j] - dot);
                self.rel_bias_grad[j] += ds;
                let pos = t - j;
                for c in 0..d {
                    let qc = self.q_cache.data[t * d + c];
                    let kc = self.k_cache.data[pos * d + c];
                    dq.data[t * d + c] += ds * kc * scale;
                    dk.data[pos * d + c] += ds * qc * scale;
                }
            }
        }

        let x = &self.x_cache;
        let dwq = Tensor::matmul_tn(&dq, x);
        add_into(&mut self.wq_grad, &dwq.data);
        let dwk = Tensor::matmul_tn(&dk, x);
        add_into(&mut self.wk_grad, &dwk.data);
        let dwv = Tensor::matmul_tn(&dv, x);
        add_into(&mut self.wv_grad, &dwv.data);

        let mut dx = Tensor::matmul(&dq, &self.wq);
        dx.add_inplace(&Tensor::matmul(&dk, &self.wk));
        dx.add_inplace(&Tensor::matmul(&dv, &self.wv));
        dx
    }
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "add_into: length mismatch");
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

impl Module for WindowMemory {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        f(*idx, &mut self.wq, &mut self.wq_grad);
        *idx += 1;
        f(*idx, &mut self.wk, &mut self.wk_grad);
        *idx += 1;
        f(*idx, &mut self.wv, &mut self.wv_grad);
        *idx += 1;
        f(*idx, &mut self.wo, &mut self.wo_grad);
        *idx += 1;
        f(*idx, &mut self.rel_bias, &mut self.rel_bias_grad);
        *idx += 1;
    }
}
