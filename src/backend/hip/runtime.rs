// split from hip.rs
use super::*;
use super::init::{Runtime, runtime};
use super::launch::{launch};

pub(crate) const S_CALLS: usize = 0;
pub(crate) const S_ALLOC_NS: usize = 1;
pub(crate) const S_H2D_NS: usize = 2;
pub(crate) const S_KERNEL_NS: usize = 3;
pub(crate) const S_SYNC_NS: usize = 4;
pub(crate) const S_D2H_NS: usize = 5;
pub(crate) const S_H2D_BYTES: usize = 6;
pub(crate) const S_D2H_BYTES: usize = 7;
pub(crate) const S_EVENT_NS: usize = 8;
pub(crate) const S_SLOTS: usize = 9;

pub(crate) static PHASE_NS: [AtomicU64; S_SLOTS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

pub(crate) fn add(slot: usize, amount: u64) {
    PHASE_NS[slot].fetch_add(amount, Ordering::Relaxed);
}

pub(crate) fn get(slot: usize) -> u64 {
    PHASE_NS[slot].load(Ordering::Relaxed)
}

/// Where the time of the dispatched ternary GEMMs actually went.
///
/// All durations are nanoseconds summed over every call since [`reset_stats`] (or process start).
///
/// `h2d_ns`, `kernel_ns` and `d2h_ns` are *enqueue* costs on the async path (microseconds), while
/// `sync_ns` is the wait that actually executes the kernel and copies. Keeping them apart is the
/// point: a single blended "kernel" number would hide which half the time is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HipStats {
    /// GEMMs that reached the device (and returned a result).
    pub calls: u64,
    /// Growing the persistent buffers (should be ~0 after warm-up).
    pub alloc_ns: u64,
    /// Host→device submission: activations + packed weights + scales.
    pub h2d_ns: u64,
    /// Kernel launch submission.
    pub kernel_ns: u64,
    /// Waiting for the stream: kernel execution plus both async transfers.
    pub sync_ns: u64,
    /// Device→host submission of the result.
    pub d2h_ns: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    /// Device time measured by hipEvent pairs around whole steps (session 33).
    pub event_ns: u64,
}

impl HipStats {
    pub fn total_ns(&self) -> u64 {
        self.alloc_ns + self.h2d_ns + self.kernel_ns + self.sync_ns + self.d2h_ns
    }

    /// Device work that the stream actually executed (kernel + transfers), i.e. everything except
    /// host-side packing and driver submission.
    pub fn device_ns(&self) -> u64 {
        self.sync_ns
    }

    /// Share of the measured time in `[0, 1]`; `0.0` when nothing was measured.
    pub fn share(&self, part: u64) -> f32 {
        let total = self.total_ns();
        if total == 0 {
            0.0
        } else {
            part as f32 / total as f32
        }
    }

    /// One-line breakdown, e.g. `alloc 0% · h2d 3% · kernel 2% · sync 91% · d2h 4%`.
    pub fn breakdown(&self) -> String {
        format!(
            "alloc {:.0}% · h2d {:.0}% · kernel {:.0}% · sync {:.0}% · d2h {:.0}%",
            self.share(self.alloc_ns) * 100.0,
            self.share(self.h2d_ns) * 100.0,
            self.share(self.kernel_ns) * 100.0,
            self.share(self.sync_ns) * 100.0,
            self.share(self.d2h_ns) * 100.0
        )
    }
}

/// Phase totals since the last [`reset_stats`]; `None` when no device is active.
pub fn stats() -> Option<HipStats> {
    runtime()?;
    Some(HipStats {
        calls: get(S_CALLS),
        alloc_ns: get(S_ALLOC_NS),
        h2d_ns: get(S_H2D_NS),
        kernel_ns: get(S_KERNEL_NS),
        sync_ns: get(S_SYNC_NS),
        d2h_ns: get(S_D2H_NS),
        h2d_bytes: get(S_H2D_BYTES),
        d2h_bytes: get(S_D2H_BYTES),
        event_ns: get(S_EVENT_NS),
    })
}

/// Zero the phase counters so the next measurement is isolated.
pub fn reset_stats() {
    for slot in &PHASE_NS {
        slot.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------------------------
// Runtime, arena
// ---------------------------------------------------------------------------------------------

/// Segment alignment inside the packed input buffer. 256 bytes is enough for any vector load
/// the kernel might use, and keeps every segment cache-line aligned.
pub(crate) const SEG_ALIGN: usize = 256;

#[inline]
pub(crate) fn align_up(n: usize) -> usize {
    (n + SEG_ALIGN - 1) & !(SEG_ALIGN - 1)
}

/// Device buffers that survive between calls, plus pinned host staging.
///
/// The three inputs (packed weights, int8 activations, per-token scales) live in **one** device
/// buffer and are uploaded with a **single** `hipMemcpy`. Measurement drove this: at ~9 KB per
/// GEMM the cost was not bandwidth but the fixed ~0.1 ms each synchronous copy costs on this
/// driver, and three of them per call were 64% of the whole GPU time.
pub(crate) struct Arena {
    /// `[codes | pad | activations | pad | scales]`
    pub(crate) dev_in: HipDevicePtr,
    pub(crate) cap_in: usize,
    pub(crate) dev_c: HipDevicePtr,
    pub(crate) cap_c: usize,
    pub(crate) host_in: *mut u8,
    pub(crate) cap_host_in: usize,
    pub(crate) host_c: *mut u8,
    pub(crate) cap_host_c: usize,
    /// `false` when `hipHostMalloc` is unavailable; copies then go straight from/to the caller's
    /// slices in three transfers (slower, still correct).
    pub(crate) pinned: bool,
}

impl Arena {
    pub(crate) const fn empty() -> Self {
        Self {
            dev_in: std::ptr::null_mut(),
            cap_in: 0,
            dev_c: std::ptr::null_mut(),
            cap_c: 0,
            host_in: std::ptr::null_mut(),
            cap_host_in: 0,
            host_c: std::ptr::null_mut(),
            cap_host_c: 0,
            pinned: true,
        }
    }

    /// Make every buffer large enough for this call. Returns `false` if the device refuses.
    ///
    /// SAFETY: builder must hold the arena mutex; buffers are only grown, never shrunk.
    pub(crate) unsafe fn prepare(&mut self, in_bytes: usize, c: usize) -> bool {
        unsafe {
            if !grow_dev(&mut self.dev_in, &mut self.cap_in, in_bytes)
                || !grow_dev(&mut self.dev_c, &mut self.cap_c, c)
            {
                return false;
            }
            if self.pinned
                && (!grow_pinned(&mut self.host_in, &mut self.cap_host_in, in_bytes)
                    || !grow_pinned(&mut self.host_c, &mut self.cap_host_c, c))
            {
                // Pinning is an optimization only; degrade instead of failing.
                self.pinned = false;
            }
            true
        }
    }
}

// The arena is owned by a `Mutex` and only ever touched under that lock.
unsafe impl Send for Arena {}

pub(crate) unsafe fn grow_dev(slot: &mut HipDevicePtr, cap: &mut usize, need: usize) -> bool {
    if *cap >= need {
        return true;
    }
    let __gp = std::env::var_os("AAIE_GROW2").is_some() && need > 200_000_000;
    if !slot.is_null() {
        let __fst = unsafe { hipFree(*slot) };
        if __gp { eprintln!("grow2 dev: hipFree({:p}) st={}", *slot, __fst as i32); }
        *slot = std::ptr::null_mut();
        *cap = 0;
    }
    let mut ptr: HipDevicePtr = std::ptr::null_mut();
    let __mst = unsafe { hipMalloc(&mut ptr, need) };
    if __gp { eprintln!("grow2 dev: hipMalloc({}) st={} ptr={:p}", need, __mst as i32, ptr); }
    if __mst != HIP_SUCCESS || ptr.is_null() {
        return false;
    }
    *slot = ptr;
    *cap = need;
    true
}

pub(crate) unsafe fn grow_pinned(slot: &mut *mut u8, cap: &mut usize, need: usize) -> bool {
    if *cap >= need {
        return true;
    }
    let __gp = std::env::var_os("AAIE_GROW2").is_some() && need > 200_000_000;
    if !slot.is_null() {
        let __fst = unsafe { hipFreeHost(*slot as *mut c_void) };
        if __gp { eprintln!("grow2 pinned: hipFreeHost({:p}) st={}", *slot, __fst as i32); }
        *slot = std::ptr::null_mut();
        *cap = 0;
    }
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let __st = unsafe { hipHostMalloc(&mut ptr, need, 0) };
    if std::env::var_os("AAIE_UPLOAD_PROBE").is_some() { eprintln!("growpinned: need={} st={} ptr={:p}", need, __st as i32, ptr); }
    if __st != HIP_SUCCESS || ptr.is_null() {
        return false;
    }
    *slot = ptr as *mut u8;
    *cap = need;
    true
}

/// Kernel handles of `kernels/block.hip` (fused residual block). All null when the module is
/// absent: the block path then always falls back to the CPU reference.
pub(crate) struct BlockKernels {
    #[allow(dead_code)]
    pub(crate) module: HipModule,
    pub(crate) rms_fwd: HipFunction,
    pub(crate) rms_bwd_dx: HipFunction,
    pub(crate) rms_bwd_dw: HipFunction,
    pub(crate) mixer_zv: HipFunction,
    pub(crate) mixer_step: HipFunction,
    pub(crate) front_step: HipFunction,
    pub(crate) silu_quantize: HipFunction,
    pub(crate) gemv1: HipFunction,
    pub(crate) step_mega: HipFunction,
    pub(crate) fwht_gain: HipFunction,
    pub(crate) fwht_scale: HipFunction,
    pub(crate) rms_fwd_lds: HipFunction,
    pub(crate) rms_bwd_dx_lds: HipFunction,
    pub(crate) fwht_gain_lds: HipFunction,
    pub(crate) fwht_scale_lds: HipFunction,
    pub(crate) add2: HipFunction,
    pub(crate) mul_gain: HipFunction,
    pub(crate) silu: HipFunction,
    pub(crate) silu_bwd: HipFunction,
    pub(crate) quantize: HipFunction,
    pub(crate) gemm: HipFunction,
    pub(crate) gemm_wmma: HipFunction,
    pub(crate) bwd_dx: HipFunction,
    pub(crate) bwd_dx_wmma: HipFunction,
    pub(crate) gemm_tn8: HipFunction,
    pub(crate) gemm_tn8_sk: HipFunction,
    pub(crate) dv_dz: HipFunction,
    pub(crate) conv_dw: HipFunction,
    pub(crate) conv_dx_gate: HipFunction,
    pub(crate) conv_dx_val: HipFunction,
    pub(crate) gain_dw: HipFunction,
    /// Tap-gate kernels (session 104): `null` keeps the plain conv path.
    pub(crate) sel_fwd: HipFunction,
    pub(crate) mixer_zv_gated: HipFunction,
    pub(crate) conv_dw_gated: HipFunction,
    pub(crate) conv_dx_gate_gated: HipFunction,
    pub(crate) sel_bwd: HipFunction,
}

impl BlockKernels {
    pub(crate) fn empty() -> Self {
        let n = std::ptr::null_mut();
        Self {
            module: n,
            rms_fwd: n,
            rms_bwd_dx: n,
            rms_bwd_dw: n,
            mixer_zv: n,
            mixer_step: n,
            front_step: n,
            silu_quantize: n,
            gemv1: n,
            step_mega: n,
            fwht_gain: n,
            fwht_scale: n,
            rms_fwd_lds: n,
            rms_bwd_dx_lds: n,
            fwht_gain_lds: n,
            fwht_scale_lds: n,
            add2: n,
            mul_gain: n,
            silu: n,
            silu_bwd: n,
            quantize: n,
            gemm: n,
            gemm_wmma: n,
            bwd_dx: n,
            bwd_dx_wmma: n,
            gemm_tn8: n,
            gemm_tn8_sk: n,
            dv_dz: n,
            conv_dw: n,
            conv_dx_gate: n,
            conv_dx_val: n,
            gain_dw: n,
            sel_fwd: n,
            mixer_zv_gated: n,
            conv_dw_gated: n,
            conv_dx_gate_gated: n,
            sel_bwd: n,
        }
    }

    pub(crate) fn present(&self) -> bool {
        !self.module.is_null() && !self.rms_fwd.is_null()
    }
}

/// Device-resident packed ternary weights for single-token decode (`AAIE_GPU_FORCE=1`).
///
/// Decode reuses the same 17 weight matrices for every token, but the plain GEMM path re-uploads
/// the packed codes on every call (~5 MB per token in total), and that upload is most of the
/// per-call sync wait. The first decode call uploads a matrix once; later calls point the kernel
/// straight at the device copy. Keyed by host slice address + shape + scale: safe only because
/// this mode is gated to frozen inference weights (chat/generate), never to training, where an
/// optimizer step rewrites the codes in place under a possibly reused allocation.
pub(crate) struct DecodeCache {
    pub(crate) dev: HipDevicePtr,
    pub(crate) cap: usize,
    pub(crate) end: usize,
    pub(crate) map: std::collections::HashMap<(usize, usize, usize, usize, u32), usize>,
    /// Waste copied to a replacement buffer during growth. Keeps the next append from walking
    /// past the live end, while earlier matrices in the same segment stay at their old offsets.
    pub(crate) grow_pad: usize,
}

impl DecodeCache {
    pub(crate) fn empty() -> Self {
        Self { dev: std::ptr::null_mut(), cap: 0, end: 0, map: std::collections::HashMap::new(), grow_pad: 0 }
    }
}

unsafe impl Send for DecodeCache {}
