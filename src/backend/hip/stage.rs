// split from hip.rs
use super::*;
use super::init::{Runtime};
use super::launch::{launch};
use super::runtime::{S_ALLOC_NS, S_CALLS, S_D2H_BYTES, S_D2H_NS, S_H2D_BYTES, S_H2D_NS, S_KERNEL_NS, S_SYNC_NS, add, align_up, grow_dev, grow_pinned};
pub(crate) struct Stage {
    pub(crate) dev_in: HipDevicePtr,
    pub(crate) cap_in: usize,
    pub(crate) dev_out: HipDevicePtr,
    pub(crate) cap_out: usize,
    pub(crate) host_in: *mut u8,
    pub(crate) cap_host_in: usize,
    pub(crate) host_out: *mut u8,
    pub(crate) cap_host_out: usize,
    pub(crate) pinned: bool,
}

impl Stage {
    pub(crate) const fn empty() -> Self {
        Self {
            dev_in: std::ptr::null_mut(),
            cap_in: 0,
            dev_out: std::ptr::null_mut(),
            cap_out: 0,
            host_in: std::ptr::null_mut(),
            cap_host_in: 0,
            host_out: std::ptr::null_mut(),
            cap_host_out: 0,
            pinned: true,
        }
    }

    /// SAFETY: caller must hold the staging buffer.
    pub(crate) unsafe fn prepare(&mut self, in_bytes: usize, out_bytes: usize) -> bool {
        unsafe {
            if !grow_dev(&mut self.dev_in, &mut self.cap_in, in_bytes.max(1))
                || !grow_dev(&mut self.dev_out, &mut self.cap_out, out_bytes.max(1))
            {
                return false;
            }
            if self.pinned
                && (!grow_pinned(&mut self.host_in, &mut self.cap_host_in, in_bytes.max(1))
                    || !grow_pinned(&mut self.host_out, &mut self.cap_host_out, out_bytes.max(1)))
            {
                self.pinned = false;
            }
            true
        }
    }
}

unsafe impl Send for Stage {}

/// Upload `segs` (packed back to back, 256-byte aligned), launch `func` with the argument layout
/// `(seg0, seg1, out, int0, int1, int2)`, and return the `out_bytes` output.
///
/// Both backward kernels use that exact layout, which is why one launcher serves them.
pub(crate) unsafe fn stage_launch(
    rt: &Runtime,
    stage: &mut Stage,
    func: HipFunction,
    segs: &[&[u8]],
    out_bytes: usize,
    ints: [c_int; 3],
    grid: (u32, u32),
    block: u32,
    gamma: f32,
) -> Option<Vec<u8>> {
    let mut offs = [0usize; 2];
    let mut in_bytes = 0usize;
    for (i, s) in segs.iter().enumerate().take(2) {
        offs[i] = align_up(in_bytes);
        in_bytes = offs[i] + align_up(s.len());
    }

    let t_alloc = Instant::now();
    if !unsafe { stage.prepare(in_bytes, out_bytes) } {
        return None;
    }
    add(S_ALLOC_NS, t_alloc.elapsed().as_nanos() as u64);

    let async_mode = !rt.stream.is_null() && stage.pinned && !rt.force_sync;

    let t_h2d = Instant::now();
    let mut ok = true;
    // SAFETY: offsets and sizes were computed from the slices and fit inside the buffers that
    // `prepare` just checked, and the staging buffer is held for the whole call.
    unsafe {
        if stage.pinned {
            for (i, s) in segs.iter().enumerate().take(2) {
                std::ptr::copy_nonoverlapping(s.as_ptr(), stage.host_in.add(offs[i]), s.len());
            }
            let status = if async_mode {
                hipMemcpyAsync(
                    stage.dev_in,
                    stage.host_in as *const c_void,
                    in_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    rt.stream,
                )
            } else {
                hipMemcpy(
                    stage.dev_in,
                    stage.host_in as *const c_void,
                    in_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            ok &= status == HIP_SUCCESS;
        } else {
            for (i, s) in segs.iter().enumerate().take(2) {
                ok &= hipMemcpy(
                    (stage.dev_in as *mut u8).add(offs[i]) as HipDevicePtr,
                    s.as_ptr() as *const c_void,
                    s.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ) == HIP_SUCCESS;
            }
        }
    }
    let h2d = t_h2d.elapsed().as_nanos() as u64;
    add(S_H2D_NS, h2d);
    add(S_H2D_BYTES, in_bytes as u64);
    if !ok {
        return None;
    }

    let mut p0 = (stage.dev_in as *mut u8).add(offs[0]) as HipDevicePtr;
    let mut p1 = (stage.dev_in as *mut u8).add(offs[1]) as HipDevicePtr;
    let mut pout = stage.dev_out;
    let [i0, i1, i2] = ints;
    let (i0, i1, i2) = (i0 as c_int, i1 as c_int, i2 as c_int);
    let mut args: [*mut c_void; 8] = [
        &mut p0 as *mut _ as *mut c_void,
        &mut p1 as *mut _ as *mut c_void,
        &mut pout as *mut _ as *mut c_void,
        &i0 as *const _ as *mut c_void,
        &i1 as *const _ as *mut c_void,
        &i2 as *const _ as *mut c_void,
        &gamma as *const _ as *mut c_void,
        &std::ptr::null::<f32>() as *const _ as *mut c_void,
    ];

    // SAFETY: pointers are the device buffers prepared above; every status is checked.
    unsafe {
        let t_kernel = Instant::now();
        let status = hipModuleLaunchKernel(
            func,
            grid.0,
            grid.1,
            1,
            block,
            1,
            1,
            0,
            rt.stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        add(S_KERNEL_NS, t_kernel.elapsed().as_nanos() as u64);
        if status != HIP_SUCCESS {
            return None;
        }

        let mut submitted = true;
        let t_d2h = Instant::now();
        if async_mode {
            submitted = hipMemcpyAsync(
                stage.host_out as *mut c_void,
                stage.dev_out,
                out_bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
                rt.stream,
            ) == HIP_SUCCESS;
        }
        add(S_D2H_NS, t_d2h.elapsed().as_nanos() as u64);

        let t_sync = Instant::now();
        let synced = if async_mode {
            hipStreamSynchronize(rt.stream) == HIP_SUCCESS
        } else {
            hipDeviceSynchronize() == HIP_SUCCESS
        };
        add(S_SYNC_NS, t_sync.elapsed().as_nanos() as u64);
        if !synced || !submitted {
            return None;
        }

        let mut out = vec![0u8; out_bytes];
        let copied = if stage.pinned {
            let st = if async_mode {
                HIP_SUCCESS
            } else {
                hipMemcpy(
                    stage.host_out as *mut c_void,
                    stage.dev_out,
                    out_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            };
            if st == HIP_SUCCESS {
                std::ptr::copy_nonoverlapping(stage.host_out, out.as_mut_ptr(), out_bytes);
                true
            } else {
                false
            }
        } else {
            hipMemcpy(
                out.as_mut_ptr() as *mut c_void,
                stage.dev_out,
                out_bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
            ) == HIP_SUCCESS
        };
        add(S_D2H_BYTES, out_bytes as u64);
        if !copied {
            return None;
        }
        add(S_CALLS, 1);
        Some(out)
    }
}
