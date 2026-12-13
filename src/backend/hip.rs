//! HIP/ROCm backend. Multi-arch by construction: gaming RDNA3/RDNA4 (RX 7000/9000) and
//! server CDNA (Instinct MI100/MI210/MI250/MI300/MI325/MI350) — see `build.rs` for the
//! target table. The device architecture is read at runtime from `hipGetDeviceProperties`
//! (`gcnArchName` + `warpSize`), never assumed at compile time.
//!
//! **Status: verified on an RX 7600 (RDNA3, gfx1102) on 2026-12-08.** Other targets are
//! compile-checked only until a test runs on them — see `context/TESTS.md`. `test/hip_kernels.rs` runs the
//! W1.58A8 GEMM on the GPU and requires bit-exact agreement with the CPU reference; a full
//! `train-text` run produces the same losses with and without `AAIE_USE_HIP=1`. Only the ternary
//! GEMM is dispatched so far — `kernels/rmsnorm.hip` compiles and is
//! loaded by `build.rs`, but no Rust call site reaches them yet. See `context/TESTS.md`.
//!
//! Design:
//!
//! * `build.rs` compiles `kernels/*.hip` to `.hsaco` code objects per target
//!   (`--offload-arch=gfxNNNN`) and exposes them through `AAIE_KERNEL_*` env vars: one path
//!   for a single target, or `gfxXXXX=path,gfxYYYY=path` for a multi-target build. This
//!   module picks the entry for the device's `gcnArchName` (`hsaco_for` below).
//! * This module loads them with `hipModuleLoad`, resolves the kernels, and launches them.
//! * `AAIE_USE_HIP=1` opts in; without it (or on an unsupported device) everything falls back to the CPU reference kernels so a
//!   GPU build on a machine without a device still runs.
//!
//! ## Persistent device buffers (measured, not assumed)
//!
//! The first GPU version did `hipMalloc` ×4 + copies + kernel + `hipFree` ×4 for **every** GEMM.
//! For toy-sized matrices that allocator traffic is the whole cost, so the buffers now live in a
//! per-process [`Arena`] that only grows: activations, scales, packed weights and output are
//! device-resident between calls, and the host side stages activations/output through *pinned*
//! memory (`hipHostMalloc`).
//!
//! Weight **contents** are still re-uploaded on every call. Ternary codes change every optimizer
//! step during training, so caching the bytes would silently train on stale weights — the copy is
//! required for correctness, the allocation was not.
//!
//! Every phase is timed ([`stats`]) so the next optimization is chosen from a number instead of a
//! guess: allocation, host→device, kernel, sync-wait, device→host.
//!
//! ## One stream, one synchronize
//!
//! The measured cost was the *fixed* price of every synchronous transfer (~0.1 ms per call on this
//! driver, independent of size at 9–45 KB), so all work of one GEMM now goes onto a single
//! non-blocking stream: `hipMemcpyAsync` H2D → kernel → `hipMemcpyAsync` D2H → **one**
//! `hipStreamSynchronize`. The stream ordering is what makes the intermediate waits unnecessary;
//! one sync per GEMM replaces two blocking copies plus `hipDeviceSynchronize`. The wait itself is
//! measured in its own `sync_ns` slot, so "kernel" stays enqueue/launch time and the two are not
//! conflated. Without pinned host memory the async path is not used (it would degrade to the same
//! blocking copies) and the old synchronous sequence runs.
//!
//! Only the *transport* comes from the HIP runtime: allocation, copies, kernel enqueue. Every
//! kernel body is hand-written in `kernels/`.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::quant::Int8Matrix;
use crate::tensor::Tensor;
use crate::ternary::TernaryWeights;

type HipError = c_int;
pub type HipDevicePtr = *mut c_void;
type HipFunction = *mut c_void;
type HipModule = *mut c_void;
type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;

const HIP_SUCCESS: HipError = 0;

extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> HipError;
    fn hipGetDeviceProperties(prop: *mut c_void, device: c_int) -> HipError;
    fn hipSetDevice(device: c_int) -> HipError;
    fn hipMalloc(ptr: *mut HipDevicePtr, size: usize) -> HipError;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipError;
    fn hipPointerGetAttributes(attributes: *mut c_void, ptr: *const c_void) -> HipError;
    fn hipFree(ptr: HipDevicePtr) -> HipError;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> HipError;
    fn hipFreeHost(ptr: *mut c_void) -> HipError;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: c_int) -> HipError;
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
        stream: HipStream,
    ) -> HipError;
    fn hipStreamCreate(stream: *mut HipStream) -> HipError;
    fn hipEventCreate(event: *mut HipEvent) -> HipError;
    fn hipEventDestroy(event: HipEvent) -> HipError;
    fn hipEventRecord(event: HipEvent, stream: HipStream) -> HipError;
    fn hipEventSynchronize(event: HipEvent) -> HipError;
    fn hipEventElapsedTime(ms: *mut f32, start: HipEvent, end: HipEvent) -> HipError;
    fn hipStreamSynchronize(stream: HipStream) -> HipError;
    fn hipStreamQuery(stream: HipStream) -> HipError;
    fn hipEventQuery(event: HipEvent) -> HipError;
    fn hipDeviceSynchronize() -> HipError;
    fn hipModuleLoad(module: *mut HipModule, fname: *const c_char) -> HipError;
    fn hipModuleGetFunction(func: *mut HipFunction, module: HipModule, name: *const c_char)
        -> HipError;
    fn hipModuleLaunchKernel(
        func: HipFunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: HipStream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> HipError;
}

// Offsets into `hipDeviceProp_t`, **measured against the running driver** (2026-12-10, RX 7600):
// a static layout computation from the SDK 7.2 header read warpSize from a totalGlobalMem-sized
// field and gcnArchName from an empty slot. So the accepted values are validated below
// (warpSize must be 32 or 64, arch must look like `gfx...`), and a mismatch degrades to the
// CPU reference instead of silently launching wrong-width kernels. We spell the layout out
// instead of mirroring the whole struct: only the fields below are read.
const PROP_NAME_OFF: usize = 0; // char name[256]
const PROP_WARP_OFF: usize = 276; // int warpSize — measured, see device_info
const PROP_GCN_OFF: usize = 396; // char gcnArchName[256] — measured, see device_info
const PROP_BYTES: usize = 1600;

const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

// Split into submodules (each file stays under the 1500-line limit for GitHub).
pub mod runtime;
pub mod init;
pub mod gemm;
pub mod stage;
pub mod head;
pub mod launch;
pub mod block;
pub mod block_bwd;
pub mod step;
pub mod opt;
pub mod block_misc;
pub mod sync;
pub mod decode;
pub use self::runtime::{HipStats, reset_stats, stats};
pub use self::init::{device_label, device_ready, set_device};
pub use self::gemm::{try_gemm_tn, try_ternary_backward_input, try_ternary_gemm_int8};
pub use self::head::{HeadResident, try_head_loss, try_head_step};
pub use self::block::{BlockDenseDev, BlockGrads, BlockWeights, block_forward_res, block_forward_res_seg, try_block_forward};
pub use self::block_bwd::{block_backward_res, block_backward_res_seg, try_block_backward};
pub use self::step::{device_mem_info, dw_sk_allowed, fast_bwd, fused_growth_bytes, step_clip_enqueue, step_embed_gather, step_embed_scatter, step_final_norm_bwd, step_final_norm_fwd, step_norm_out_ptr, step_ready, step_upload_ids, step_upload_ids_u32, step_upload_norm_w, wmma_gemm_usable};
pub use self::opt::{BlockGradTgts, OptStep, ResidentBlockW, muon_ready, opt_download_all_packed, opt_download_latents, opt_download_latents_flat, opt_download_moments, opt_download_muon, opt_download_packed, opt_enabled, opt_grad_ptr, opt_param_off, opt_seed, opt_seed_ex, opt_seeded, opt_step_range, opt_step_range_defer, opt_total, opt_upload_grad, opt_upload_grad_flat, opt_zero_grad};
pub use self::block_misc::{block_prepare_slot, block_seg_named, block_seg_ptr, debug_dev_stats, opt_grad_stats, opt_grad_stats_per, opt_p_ptr, opt_pack_now, opt_packed_ptr, opt_param_p_ptr};
pub use self::sync::{event_elapsed_ms, event_record, event_timer_drop, event_timer_new, head_dx_ptr, head_tloss_dev_ptr, opt_scale_grads, step_copy_tloss, step_download_tloss, step_download_tloss_d2h, step_prepare_batch, stream_query, stream_sync, timed_on_stream, try_head_step_res};
pub use self::decode::{copy_row_to_host, invalidate_decode, is_decode_seeded, try_block_forward_step, try_decode_head_logits};
