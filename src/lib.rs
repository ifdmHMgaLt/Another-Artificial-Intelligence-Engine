//! # AAIE — Another Artificial Intelligence Engine
//!
//! A from-scratch neural engine for a **causal dilated convolution + BitNet b1.58** hybrid
//! model. The GPU backend targets AMD HIP/ROCm broadly — gaming RDNA3/RDNA4
//! (RX 7000/9000) and server CDNA (Instinct) — with the RX 7600 (RDNA3, gfx1102) as the
//! verified development card. See `build.rs` for the target table.
//!
//! The default token mixer is a causal convolution; `--mixer attn` swaps it for a
//! content-addressed window memory (a softmax over `W` candidate keys, `O(T·W)`, no `T×T`
//! matrix). There is no recurrence with a decaying state, no PyTorch, no CUDA, and no autodiff
//! framework. Every kernel here — GEMM, ternary GEMM (W1.58A8), the causal convolution and the
//! Hadamard mix, RMSNorm, BPE, the optimizer, the checkpoint format — is written by hand in this
//! crate.
//!
//! ## Layout
//!
//! * [`tokenizer`] — byte-level BPE trained from scratch (linked-list merges, rayon batches).
//! * [`data`] — token dataset and a prefetching batch loader.
//! * [`corpus`] — corpus loading directly from txt / gzip / JSONL / Parquet, no conversion.
//! * [`tensor`] — dense f32 tensor, hand-written blocked GEMM / matmul variants, BF16 round-trip.
//! * [`quant`] — per-token absmax int8 activation quantization (W1.58**A8**).
//! * [`ternary`] — BitNet b1.58 ternary weights: absmean quantization, 2-bit packing,
//!   bit-plane pack/unpack and the XNOR+popcount dot product.
//! * [`nn`] — `Module` trait (hand-rolled backward, no autodiff), RMSNorm, dense and ternary
//!   linear layers, cross-entropy.
//! * [`mixer`] — the default token mixer: a causal gated dilated convolution with exponentially
//!   spaced taps, plus a parameter-free Hadamard channel mix and a hand-written backward pass.
//! * [`window_attn`] — optional token mixer: query/key softmax over the last `W` tokens, i.e.
//!   content-addressed memory with a fixed window, `O(T·W)` work and a hand-written backward
//!   pass. Slower and (so far) worse than the convolution on our corpus — see `context/`.
//! * [`model`] — the mini model: embedding → [mixer + ternary MLP] × N → RMSNorm → ternary
//!   head.
//! * [`train`] — AdamW and the training loop pieces.
//! * [`observe`] — JSON-lines observability (activation/weight statistics) and occlusion
//!   input attribution. Making the black box less black (§8 of AGENTS.md).
//! * [`dataset_format`] — `.aaie-ds` files: prepared tokens, document index, CRC.
//! * [`checkpoint`] — hand-written binary checkpoint format.
//! * [`backend`] — kernel dispatch: CPU reference kernels (default) and the HIP backend
//!   (`--features hip`, RDNA3/RDNA4 + CDNA; arch detected at runtime).
//!
//! ## Honesty rules
//!
//! Nothing in this crate has been verified on GPU hardware unless a test says so. See
//! `context/TESTS.md` for exactly what has and has not been run.

pub mod backend;
pub mod checkpoint;
pub mod corpus;
pub mod data;
pub mod dataset_format;
pub mod mixer;
pub mod model;
pub mod nn;
pub mod observe;
pub mod profile;
pub mod quant;
pub mod rng;
pub mod speculative;
pub mod tensor;
pub mod tokenizer;
pub mod token_store;
pub mod ternary;
pub mod train;
pub mod window_attn;

pub use model::{Config, MiniModel};
pub use tensor::Tensor;
pub use ternary::TernaryWeights;
