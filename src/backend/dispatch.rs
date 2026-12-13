//! Runtime kernel dispatch.
//!
//! Every call site goes through here so that switching backends never touches model code.
//!
//! The dispatcher also counts what actually ran. Before this existed, `describe_ternary_gemm()`
//! reported `hip::…` whenever a device was merely *ready*, which made `train-text` claim GPU
//! execution while every GEMM ran on the CPU (training used the f32 forward path). A label that
//! is not derived from executed calls is a lie waiting to happen, so the counters below are the
//! only source for it.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::quant::Int8Matrix;
use crate::tensor::Tensor;
use crate::ternary::TernaryWeights;

static HIP_CALLS: AtomicU64 = AtomicU64::new(0);
static CPU_CALLS: AtomicU64 = AtomicU64::new(0);
static BWD_HIP_CALLS: AtomicU64 = AtomicU64::new(0);
static BWD_CPU_CALLS: AtomicU64 = AtomicU64::new(0);

/// Below this many multiply-adds a device call costs more than the CPU work does.
///
/// The fixed price of one call (staging, copy, sync) is ~0.1–0.2 ms on this driver, and the
/// CPU kernels run at ~4.4 G trit-op/s, so a few million MACs is the break-even point measured
/// in `context/CHANGELOG.md` (session 6). Small layers therefore stay on the CPU even when the
/// device is active. Both paths are exact, so mixing them cannot change the numbers.
pub const MIN_GPU_MAC: usize = 1 << 27;

/// Gate of the fused device head, overridable with `AAIE_HEAD_MIN_MAC`.
///
/// Separate from [`min_gpu_mac`] on purpose: the fused head replaces a whole group of CPU
/// steps (projection + softmax + two gradients) with one exchange, so it pays off far earlier
/// than a single layer GEMM does. Measured on `--batch 8 --seq-len 64`: with this gate at
/// `1<<22` the run takes 26 s against 42 s on the CPU, while sending the MLP layers to the
/// device at that size makes it slower, not faster.
pub fn head_min_mac() -> usize {
    use std::sync::OnceLock;
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("AAIE_HEAD_MIN_MAC")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1 << 22)
    })
}

/// Gate of the fused device block, overridable with `AAIE_BLOCK_MIN_MAC`.
///
/// One block replaces ~24 CPU sub-steps plus every per-layer round trip with one exchange per
/// direction, so its break-even is far below the single-GEMM gate: it is measured on the real
/// workload, not assumed. The check is done by the model (it owns the block shapes); this only
/// supplies the threshold.
pub fn block_min_mac() -> usize {
    // Read on every call (no cache): the parse is trivial next to a block, and tests need
    // to flip CPU vs GPU in one process.
    std::env::var("AAIE_BLOCK_MIN_MAC")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(1 << 22)
}

/// Threshold actually used, overridable with `AAIE_GPU_MIN_MAC` so the break-even point can be
/// measured on the real workload without a rebuild.
pub fn min_gpu_mac() -> usize {
    use std::sync::OnceLock;
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("AAIE_GPU_MIN_MAC")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(MIN_GPU_MAC)
    })
}

/// `(hip_calls, cpu_calls)` of the backward kernels.
pub fn backward_counts() -> (u64, u64) {
    (
        BWD_HIP_CALLS.load(Ordering::Relaxed),
        BWD_CPU_CALLS.load(Ordering::Relaxed),
    )
}

/// `(hip_calls, cpu_calls)` for every ternary GEMM dispatched in this process.
pub fn ternary_gemm_counts() -> (u64, u64) {
    (
        HIP_CALLS.load(Ordering::Relaxed),
        CPU_CALLS.load(Ordering::Relaxed),
    )
}

/// W1.58A8 ternary GEMM: GPU when the `hip` backend is active and initialised, else the CPU
/// reference kernel.
///
/// The `AAIE_GPU_FORCE=1` env var drops the size gate entirely (used by single-token decode,
/// where a 1-token GEMM is far below the gate but there are 17 of them per token and the CPU
/// alternative is the slow path). Both kernels are exact in `i32`, so the choice cannot change
/// the numbers.
pub fn ternary_gemm_int8(w: &TernaryWeights, xq: &Int8Matrix) -> Tensor {
    let force = std::env::var("AAIE_GPU_FORCE").ok().as_deref() == Some("1");
    if force || xq.rows * w.rows * w.cols >= min_gpu_mac() {
        #[cfg(feature = "hip")]
        {
            if let Some(out) = crate::backend::hip::try_ternary_gemm_int8(w, xq) {
                HIP_CALLS.fetch_add(1, Ordering::Relaxed);
                return out;
            }
        }
    }
    CPU_CALLS.fetch_add(1, Ordering::Relaxed);
    crate::backend::cpu::ternary_gemm_int8(w, xq)
}

/// `dx = dy · W_q` for the STE backward. Device when active and the layer is big enough, else
/// the CPU reference. Both are bit-identical.
pub fn ternary_backward_input(w: &TernaryWeights, dy: &Tensor) -> Tensor {
    if dy.rows() * w.rows * w.cols >= min_gpu_mac() {
        #[cfg(feature = "hip")]
        {
            if let Some(out) = crate::backend::hip::try_ternary_backward_input(w, dy) {
                BWD_HIP_CALLS.fetch_add(1, Ordering::Relaxed);
                return out;
            }
        }
    }
    BWD_CPU_CALLS.fetch_add(1, Ordering::Relaxed);
    w.backward_input(dy)
}

/// `dW = dyᵀ · x` for the STE backward, device-or-CPU with the same bit-exact result.
pub fn gemm_tn(a: &Tensor, b: &Tensor) -> Tensor {
    if a.rows() * a.cols() * b.cols() >= min_gpu_mac() {
        #[cfg(feature = "hip")]
        {
            if let Some(out) = crate::backend::hip::try_gemm_tn(a, b) {
                BWD_HIP_CALLS.fetch_add(1, Ordering::Relaxed);
                return out;
            }
        }
    }
    BWD_CPU_CALLS.fetch_add(1, Ordering::Relaxed);
    Tensor::matmul_tn(a, b)
}

/// Which kernel executed the backward matmuls of this process.
pub fn describe_backward() -> String {
    let (hip, cpu) = backward_counts();
    if hip > 0 {
        format!("hip::backward kernels ({hip} calls, {cpu} on cpu)")
    } else if cpu > 0 {
        format!("cpu::backward kernels ({cpu} calls)")
    } else {
        "backward kernels: no call yet".to_string()
    }
}

/// Which kernel actually executed the ternary GEMMs of this process.
///
/// Before any GEMM has run this says so explicitly instead of guessing from device presence.
pub fn describe_ternary_gemm() -> String {
    let (hip_calls, cpu_calls) = ternary_gemm_counts();
    #[cfg(feature = "hip")]
    let device_ready = crate::backend::hip::device_ready();
    #[cfg(not(feature = "hip"))]
    let device_ready = false;

    if hip_calls > 0 {
        #[cfg(feature = "hip")]
        let label = crate::backend::hip::device_label().unwrap_or("hip");
        #[cfg(not(feature = "hip"))]
        let label = "hip";
        return format!("hip::aaie_ternary_gemm_int8 ({label}, {hip_calls} calls)");
    }
    if cpu_calls > 0 {
        if device_ready {
            return format!(
                "cpu::ternary_gemm_int8 ({cpu_calls} calls; hip device ready but not used by this path)"
            );
        }
        return format!("cpu::ternary_gemm_int8 ({cpu_calls} calls)");
    }
    if device_ready {
        #[cfg(feature = "hip")]
        let label = crate::backend::hip::device_label().unwrap_or("hip");
        #[cfg(not(feature = "hip"))]
        let label = "hip";
        format!("hip::aaie_ternary_gemm_int8 ({label}; device ready, no GEMM dispatched yet)")
    } else {
        "cpu::ternary_gemm_int8 (no GEMM dispatched yet)".to_string()
    }
}
