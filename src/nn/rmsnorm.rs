//! RMSNorm with a hand-written backward pass.
//!
//! `y = x / rms(x) · w`, `rms(x) = sqrt(mean(x²) + eps)`.
//!
//! Backward (per token, `z = x/rms`):
//! `dz = dy·w`, `dx = (dz − z·mean(dz·z)) / rms`, `dw += Σ_t dy·z`.

use crate::nn::Module;
use crate::nn::ParamVisitor;
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub w: Tensor,
    pub w_grad: Vec<f32>,
    pub eps: f32,
    z_cache: Tensor,
    rms_cache: Vec<f32>,
}

impl RmsNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            w: Tensor::filled(vec![dim], 1.0),
            w_grad: vec![0.0; dim],
            eps: 1e-6,
            z_cache: Tensor::zeros(vec![0, dim]),
            rms_cache: Vec::new(),
        }
    }

    pub fn dim(&self) -> usize {
        self.w.numel()
    }

    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(x.rank(), 2);
        let (tokens, dim) = (x.rows(), x.cols());
        assert_eq!(dim, self.w.numel(), "RmsNorm: feature mismatch");

        self.z_cache = Tensor::zeros(vec![tokens, dim]);
        self.rms_cache = vec![0.0; tokens];
        let mut out = Tensor::zeros(vec![tokens, dim]);

        for t in 0..tokens {
            let row = x.row(t);
            let mut ss = 0.0f32;
            for &v in row {
                ss += v * v;
            }
            let rms = (ss / dim as f32 + self.eps).sqrt();
            self.rms_cache[t] = rms;
            let inv = 1.0 / rms;
            let z = self.z_cache.row_mut(t);
            let o = out.row_mut(t);
            for i in 0..dim {
                z[i] = row[i] * inv;
                o[i] = z[i] * self.w.data[i];
            }
        }
        out
    }

    /// Snapshot of the backward caches (for recurrent-depth loop stacks).
    pub fn cache_snapshot(&self) -> (Tensor, Vec<f32>) {
        (self.z_cache.clone(), self.rms_cache.clone())
    }

    pub fn cache_restore(&mut self, z: Tensor, rms: Vec<f32>) {
        self.z_cache = z;
        self.rms_cache = rms;
    }

    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        let (tokens, dim) = (dy.rows(), dy.cols());
        assert_eq!(dim, self.w.numel());
        let mut dx = Tensor::zeros(vec![tokens, dim]);

        for t in 0..tokens {
            let z = self.z_cache.row(t);
            let g = dy.row(t);
            let inv_rms = 1.0 / self.rms_cache[t];

            // dz = dy·w
            let mut dz = vec![0.0f32; dim];
            for i in 0..dim {
                dz[i] = g[i] * self.w.data[i];
            }
            // mean(dz·z)
            let mut mean = 0.0f32;
            for i in 0..dim {
                mean += dz[i] * z[i];
            }
            mean /= dim as f32;

            let drow = dx.row_mut(t);
            for i in 0..dim {
                drow[i] = (dz[i] - z[i] * mean) * inv_rms;
                self.w_grad[i] += g[i] * z[i];
            }
        }
        dx
    }
}

impl Module for RmsNorm {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        f(*idx, &mut self.w, &mut self.w_grad);
        *idx += 1;
    }
}
