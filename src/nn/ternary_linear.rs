//! Ternary linear layer — BitNet b1.58 with a straight-through estimator.
//!
//! ```text
//! forward : y = x · W_qᵀ          W_q ∈ {-1, 0, +1}   (absmean quantization of the latent W)
//! backward: dL/dW_latent += dyᵀ · x      (STE: the quantizer is treated as identity)
//!           dL/dx        = dy · W_q      (the *quantized* weight is used, no STE on x)
//! ```
//!
//! The master copy (`latent`) stays f32 so AdamW keeps its momentum across re-quantization;
//! [`TernaryLinear::refresh`] must be called after each optimizer step.
//!
//! Two forward paths:
//!
//! * [`TernaryLinear::forward`] — f32 activations (used during training and in gradient checks),
//! * [`TernaryLinear::forward_quantized`] — W1.58A8: per-token absmax int8 activations with exact
//!   `i32` accumulation (the inference path on hardware).

use crate::nn::Module;
use crate::nn::ParamVisitor;
use crate::quant::quantize_tokens;
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::ternary::TernaryWeights;

#[derive(Clone, Debug)]
pub struct TernaryLinear {
    /// Master weights `[out, in]`, f32, updated by the optimizer.
    pub latent: Tensor,
    /// Gradient of the master weights (STE).
    pub grad: Vec<f32>,
    /// Packed trits currently used by the forward pass.
    pub wq: TernaryWeights,
    /// Route the forward pass through W1.58A8 (`forward_quantized`) instead of f32 activations.
    ///
    /// Off by default: training in the f32 path is the established baseline, and switching the
    /// forward numerics changes the loss curve. `aaie train-text --a8` turns it on so the GPU
    /// kernel actually executes end to end. Backward is unchanged (STE against `x_cache`).
    pub a8: bool,
    x_cache: Tensor,
}

impl TernaryLinear {
    pub fn new(out_features: usize, in_features: usize, rng: &mut Rng) -> Self {
        let std = 1.0 / (in_features as f32).sqrt();
        let mut latent = Tensor::zeros(vec![out_features, in_features]);
        for v in latent.data.iter_mut() {
            *v = rng.normal_with_std(std);
        }
        let wq = TernaryWeights::from_latent(&latent);
        Self {
            latent,
            grad: vec![0.0; out_features * in_features],
            wq,
            a8: false,
            x_cache: Tensor::zeros(vec![0, in_features]),
        }
    }

    /// Wrap an existing latent matrix (e.g. loaded from a checkpoint).
    pub fn from_latent(latent: Tensor) -> Self {
        assert_eq!(latent.rank(), 2);
        let wq = TernaryWeights::from_latent(&latent);
        let grad = vec![0.0; latent.numel()];
        let x_cache = Tensor::zeros(vec![0, latent.cols()]);
        Self {
            latent,
            grad,
            wq,
            a8: false,
            x_cache,
        }
    }

    /// Re-quantize the latent weights. Call after every optimizer step.
    pub fn refresh(&mut self) {
        self.wq = TernaryWeights::from_latent(&self.latent);
    }

    pub fn in_features(&self) -> usize {
        self.latent.cols()
    }

    pub fn out_features(&self) -> usize {
        self.latent.rows()
    }

    /// Fraction of weights that are exactly zero after quantization.
    pub fn sparsity(&self) -> f32 {
        let counts = self.wq.counts();
        counts[1] as f32 / self.latent.numel() as f32
    }

    /// f32-activation forward. `x [tokens, in] -> [tokens, out]`.
    pub fn forward(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(x.rank(), 2);
        assert_eq!(x.cols(), self.in_features(), "TernaryLinear: input width mismatch");
        self.x_cache = x.clone();
        if self.a8 {
            let xq = quantize_tokens(x);
            return self.wq.forward_int8(&xq);
        }
        self.wq.forward(x)
    }

    /// W1.58A8 forward: int8 activations × trits, exact `i32` accumulation.
    pub fn forward_quantized(&mut self, x: &Tensor) -> Tensor {
        assert_eq!(x.cols(), self.in_features(), "TernaryLinear: input width mismatch");
        self.x_cache = x.clone();
        let xq = quantize_tokens(x);
        self.wq.forward_int8(&xq)
    }

    pub fn cache_snapshot(&self) -> Tensor { self.x_cache.clone() }
    pub fn cache_restore(&mut self, x: Tensor) { self.x_cache = x; }

    /// STE backward: returns `dx`, accumulates `dW_latent`.
    ///
    /// Both matmuls go through the dispatcher, so on a HIP build they run on the device when the
    /// layer is large enough. The device kernels reproduce the CPU reference bit for bit, which is
    /// what lets a GPU run and a CPU run share one truth (`context/TESTS.md`).
    pub fn backward(&mut self, dy: &Tensor) -> Tensor {
        assert_eq!(dy.cols(), self.out_features(), "TernaryLinear: grad width mismatch");
        let dx = crate::backend::dispatch::ternary_backward_input(&self.wq, dy);
        let dw = crate::backend::dispatch::gemm_tn(dy, &self.x_cache);
        for (dst, src) in self.grad.iter_mut().zip(&dw.data) {
            *dst += *src;
        }
        dx
    }
}

impl Module for TernaryLinear {
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>) {
        f(*idx, &mut self.latent, &mut self.grad);
        *idx += 1;
    }
}
