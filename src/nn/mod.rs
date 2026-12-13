//! Neural-network layers with hand-written backward passes.
//!
//! There is no autodiff graph. Every module caches exactly what its analytic backward pass
//! needs, and gradients are accumulated into explicit `grad` buffers that the optimizer walks
//! through [`Module::for_each_param`].

pub mod act;
pub mod dense;
pub mod loss;
pub mod rmsnorm;
pub mod ternary_linear;

pub use dense::Linear;
pub use rmsnorm::RmsNorm;
pub use ternary_linear::TernaryLinear;

/// Visitor signature used to enumerate trainable parameters.
///
/// `idx` is a stable index (traversal order is deterministic), `param` is the weight tensor and
/// `grad` its gradient buffer of the same length.
pub type ParamVisitor<'a> = dyn FnMut(usize, &mut crate::Tensor, &mut Vec<f32>) + 'a;

/// A module that owns trainable parameters.
pub trait Module {
    /// Call `f` once per parameter with its index, weight and gradient buffer.
    fn for_each_param(&mut self, idx: &mut usize, f: &mut ParamVisitor<'_>);

    /// Zero all gradients.
    fn zero_grad(&mut self) {
        let mut idx = 0usize;
        self.for_each_param(&mut idx, &mut |_, _, g| g.fill(0.0));
    }

    /// Total number of scalar parameters.
    fn num_params(&mut self) -> usize {
        let mut idx = 0usize;
        let mut count = 0usize;
        self.for_each_param(&mut idx, &mut |_, w, _| count += w.numel());
        count
    }

    /// Scale every gradient by `factor` (used to average over a batch).
    fn scale_grads(&mut self, factor: f32) {
        let mut idx = 0usize;
        self.for_each_param(&mut idx, &mut |_, _, g| {
            for v in g.iter_mut() {
                *v *= factor;
            }
        });
    }
}
