//! Plain f32 linear layer (no bias), used for the SSM projections.
//!
//! Bias is omitted on purpose: RMSNorm + no-bias is the modern default, it removes a parameter
//! family and one gradient path, and the ternary layers below cannot use biases at all without
//! losing the exact-integer GEMM property.

use crate::nn::Module;
use crate::nn::ParamVisitor;
use crate::rng::Rng;
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct Linear {
    /// `[out, in]`
    pub w: Tensor,
    pub w_grad: Vec<f32>,
    x_cache: Tensor,
}

impl Linear {
    pub fn new(out_features: usize, in_features: usize, rng: &mut Rng) -> Self {
        let std = 1.0 / (in_features as f32).sqrt();
        let mut w = Tensor::zeros(vec![out_features, in_features]);
        for v in w.data.iter_mut() {
            *v = rng.normal_with_std(std);
        }
        Self {
            w,
            w_grad: vec![0.0; out_features * in_features],
            x_cache: Tensor::zeros(vec![0, in_features]),
        }
    }

    pub fn in_features(&self) -> usize {
        self.w.cols()
    }

    pub fn out_features(&self) -> usize {
        self.w.rows()
    }

    /// `y = x · Wᵀ`, `x [tokens, in]`.
    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(x.rank(), 2);
        assert_eq!(x.cols(), self.in_features(), "Linear: input width mismatch");
        self.x_cache = x.clone();
        Tensor::matmul_nt(x, &self.w)
    }

    pub fn cache_snapshot(&self) -> Tensor { self.x_cache.clone() }
    pub fn cache_restore(&mut self, x: Tensor) { self.x_cache = x; }

    /// `dx = dy · W`, `dW += dyᵀ · x`.
    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        assert_eq!(dy.rank(), 2);
        assert_eq!(dy.cols(), self.out_features(), "Linear: grad width mismatch");
        let dw = Tensor::matmul_tn(dy, &self.x_cache);
        for (dst, src) in self.w_grad.iter_mut().zip(&dw.data) {
            *dst += *src;
        }
        Tensor::matmul(dy, &self.w)
    }
}

impl Module for Linear {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        f(*idx, &mut self.w, &mut self.w_grad);
        *idx += 1;
    }
}
