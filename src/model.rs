//! The mini model: token embedding → [causal convolution mixer + ternary MLP] × N → RMSNorm →
//! ternary head.
//!
//! No attention and no state-space recurrence anywhere. Token mixing is a causal gated dilated
//! convolution plus a Hadamard channel mix ([`crate::mixer`]); the MLP and the output head are
//! BitNet b1.58 ternary layers. The whole thing is small enough to train on a few thousand tokens
//! per second on CPU so that the *pipeline* (data → forward → backward → ternary update) is
//! exercised end to end before scaling anything up.

use crate::mixer::{CausalConvMixer, MixerConfig};
use crate::nn::act::ActKind;
use crate::nn::{Module, ParamVisitor, RmsNorm, TernaryLinear};
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::window_attn::{MemoryConfig, WindowMemory, DEFAULT_WINDOW};


// Split into submodules (each file stays under the 1500-line limit for GitHub).
pub mod config;
pub mod mlp;
pub mod block;
pub mod model;
pub use self::config::{Config, DEFAULT_LOOPS, DEFAULT_MOE_EXPERTS, DEFAULT_MOE_TOPK, DEFAULT_MTP_HEADS, MOE_BALANCE_EVERY, MOE_BIAS_LR, MixerKind};
pub use self::mlp::{Mlp, MoeMlp};
pub use self::block::{Block, TokenMixer};
pub use self::model::{MiniModel, argmax_row};
