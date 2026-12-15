//! AdamW (hand-written) and the training loop pieces.

//!

//! The training loop is synchronous on purpose (AGENTS.md §3.7): I/O goes off-thread later, the

//! math path stays predictable and debuggable.

//!

//! Optimization target: the **latent f32** weights. The ternary layers are re-quantized after

//! every step (`refresh_ternary`), which is exactly the BitNet training scheme: quantize in the

//! forward pass, update the latent weights with the STE gradient, repeat.



use std::collections::HashMap;



use rayon::prelude::*;



use crate::data::DataLoader;

use crate::model::MiniModel;

use crate::nn::loss::cross_entropy;

use crate::nn::Module;

use crate::rng::Rng;

use crate::tensor::Tensor;




// Split into submodules (each file stays under the 1500-line limit for GitHub).
pub mod dpo;
pub mod gpu_seed;
pub mod resident;
pub mod optim;
pub mod toy;
pub mod loop_run;
pub mod sched_run;
pub use self::optim::{AdamW, HybridOpt, muon_param_indices, newton_schulz_quintic, orthogonalize};
pub use self::toy::{OptKind, RunReport, Schedule, TrainConfig, clip_grad_norm, evaluate_fixed, scheduled_lr, scheduled_wd, toy_example, train_on_loader, train_toy};
pub use self::loop_run::{ResumeState, train_on_loaders};
pub use self::sched_run::{evaluate, numeric_grad, train_on_loaders_sched};
pub use self::dpo::{DpoConfig, PrefPair, dpo_step, ref_logprobs, seq_logprob, train_dpo};
