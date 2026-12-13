//! Scalar activations and derivatives (SiLU / sigmoid / softplus).
//!
//! Written by hand because the layers need both the value *and* the derivative in the same
//! forward pass, and because `tanh`-form softplus is numerically unstable for large inputs.

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU / swish: `x·σ(x)`, the MLP gate activation.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `d/dx SiLU(x) = σ(x)(1 + x(1-σ(x)))`
#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// ReLU²: `max(0, x)²`. The BitNet b1.58 2B4T MLP activation (paired with W1.58A8 + SubLN).
/// Unbounded above, zero for negative inputs: keeps ternary-quantized hidden states sparse.
#[inline]
pub fn relu2(x: f32) -> f32 {
    if x > 0.0 { x * x } else { 0.0 }
}

/// `d/dx ReLU²(x) = 2·max(0, x)`.
#[inline]
pub fn relu2_grad(x: f32) -> f32 {
    if x > 0.0 { 2.0 * x } else { 0.0 }
}

/// MLP activation family. Stored in the checkpoint config, so generation must match training.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ActKind {
    /// SiLU (default; the path all existing checkpoints were trained with).
    #[default]
    Silu,
    /// ReLU² (BitNet b1.58 2B4T recipe).
    Relu2,
}

impl ActKind {
    pub fn forward(&self, x: f32) -> f32 {
        match self { ActKind::Silu => silu(x), ActKind::Relu2 => relu2(x) }
    }
    pub fn grad(&self, x: f32) -> f32 {
        match self { ActKind::Silu => silu_grad(x), ActKind::Relu2 => relu2_grad(x) }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "silu" | "swish" => Ok(ActKind::Silu),
            "relu2" | "relu^2" | "relu-squared" => Ok(ActKind::Relu2),
            other => Err(format!("unknown activation '{other}' (want silu|relu2)")),
        }
    }
    pub fn name(&self) -> &'static str {
        match self { ActKind::Silu => "silu", ActKind::Relu2 => "relu2" }
    }
}

/// `ln(1+e^x)`, computed stably.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// `d/dx softplus(x) = σ(x)`
#[inline]
pub fn softplus_grad(x: f32) -> f32 {
    sigmoid(x)
}

/// In-place row-wise softmax of `[rows, cols]`.
pub fn softmax_inplace(x: &mut crate::Tensor) {
    for r in 0..x.rows() {
        let row = x.row_mut(r);
        let mut max = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > max {
                max = v;
            }
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}
