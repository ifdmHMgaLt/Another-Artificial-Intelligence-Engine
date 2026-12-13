// split from hip.rs
use super::*;
use super::init::{Runtime, runtime};
use super::launch::{launch};
use super::runtime::{Arena, S_ALLOC_NS, S_CALLS, S_D2H_BYTES, S_D2H_NS, S_H2D_BYTES, S_H2D_NS, S_KERNEL_NS, S_SYNC_NS, add, align_up, get, grow_dev};
use super::stage::{stage_launch};
use super::step::{wmma_allowed};
pub fn try_ternary_gemm_int8(w: &TernaryWeights, xq: &Int8Matrix) -> Option<Tensor> {
    let rt = runtime()?;

    let tokens = xq.rows;
    let rows = w.rows;
    let cols = w.cols;

    // 2-bit kernel masks the tail group, so any cols > 0 works; CPU stays the fallback
    // only for empty shapes.
    if cols == 0 || rows == 0 || tokens == 0 {
        return None;
    }
    if w.codes.is_empty() || xq.data.is_empty() || xq.scales.len() < tokens {
        return None;
    }

    let mut arena = rt.arena.lock().ok()?;
    // SAFETY: all sizes come from the slices, the arena is held for the whole call, and every HIP
    // status is checked before its result is used.
    unsafe { gemm_locked(rt, &mut arena, w, xq) }
}

pub(super) unsafe fn gemm_locked(
    rt: &Runtime,
    arena: &mut Arena,
    w: &TernaryWeights,
    xq: &Int8Matrix,
) -> Option<Tensor> {
    let tokens = xq.rows;
    let rows = w.rows;
    let cols = w.cols;
    let a_bytes = xq.data.len();
    let w_bytes = w.codes.len();
    let s_bytes = tokens * 4;
    let c_bytes = tokens * rows * 4;

    // In forced decode mode the codes stay resident after their first upload. The kernel then
    // reads them straight from the cache buffer and only the 1-row activation + scale go up,
    // which cuts most of the per-call H2D bytes (and the sync wait they cause).
    let decode_mode = std::env::var("AAIE_GPU_FORCE").ok().as_deref() == Some("1");
    let mut cached_w: HipDevicePtr = std::ptr::null_mut();
    if decode_mode {
        let key = (
            w.codes.as_ptr() as usize,
            w.codes.len(),
            w.rows,
            w.cols,
            w.scale.to_bits(),
        );
        if let Ok(mut cache) = rt.decode_cache.lock() {
            let hit = cache.map.get(&key).copied();
            if let Some(off) = hit {
                cached_w = unsafe { (cache.dev as *mut u8).add(off) as HipDevicePtr };
            } else {
                // Grow in place without reallocating after the first matrix: reserve the whole
                // decode model once (25M weights -> ~6.3 MB packed) so offsets recorded in the
                // map stay valid. A reallocation would silently move every cached matrix.
                let want = (cache.end + w_bytes.max(1)).max(8 << 20);
                let prefix = cache.end;
                let overhang = (align_up(prefix) - prefix) + cache.grow_pad;
                let append_off = prefix + overhang;
                let want = ((append_off + w_bytes).max(8 << 20)).max(want);
                let grown = if cache.cap >= want {
                    true
                } else {
                    let cap_ptr = std::ptr::addr_of_mut!(cache.cap);
                    // SAFETY: both slots live in the cache struct held by the lock; grow_dev only
                    // replaces them with a larger allocation of the requested size. On the FIRST
                    // growth there is nothing cached to move, so reallocating is harmless.
                    unsafe { grow_dev(&mut cache.dev, &mut *cap_ptr, want) }
                };
                if grown {
                let off = append_off;
                let dst = unsafe { (cache.dev as *mut u8).add(off) as HipDevicePtr };
                let st = unsafe { hipMemcpy(dst, w.codes.as_ptr() as *const c_void, w_bytes, HIP_MEMCPY_HOST_TO_DEVICE) };
                if st == HIP_SUCCESS {
                    cache.map.insert(key, off);
                    cached_w = dst;
                    cache.end = off + w_bytes;
                    cache.grow_pad = 0;
                }
                }
            }
        }
    }
    let use_cached = !cached_w.is_null();
    let (w_off, a_off, s_off) = if use_cached {
        (0, 0, align_up(a_bytes))
    } else {
        let a_off = align_up(w_bytes);
        (0, a_off, a_off + align_up(a_bytes))
    };
    let in_bytes = s_off + align_up(s_bytes);

    let t_alloc = Instant::now();
    if !unsafe { arena.prepare(in_bytes, c_bytes) } {
        return None;
    }
    add(S_ALLOC_NS, t_alloc.elapsed().as_nanos() as u64);

    // Async needs pinned host memory; on pageable memory `hipMemcpyAsync` degrades to the same
    // blocking copies, so that case keeps the synchronous path.
    let async_mode = !rt.stream.is_null() && arena.pinned && !rt.force_sync;

    let t_h2d = Instant::now();
    let mut ok = true;
    // SAFETY: the arena is held for the whole call, and every segment offset was checked against
    // `in_bytes` above, so the writes stay inside the pinned buffer / device allocation.
    unsafe {
        if arena.pinned {
            // Pack the segments into the pinned staging buffer, then move them with one
            // transfer. On a cache hit the weights are already on the device, so only the
            // activation and scale segments are packed (at offsets 0 and align_up(a_bytes)).
            let base = arena.host_in;
            let (w_host_off, w_host_bytes) = if use_cached { (0, 0) } else { (w_off, w_bytes) };
            if w_host_bytes > 0 {
                std::ptr::copy_nonoverlapping(w.codes.as_ptr(), base.add(w_host_off), w_host_bytes);
            }
            std::ptr::copy_nonoverlapping(xq.data.as_ptr(), base.add(a_off) as *mut i8, a_bytes);
            std::ptr::copy_nonoverlapping(
                xq.scales.as_ptr() as *const u8,
                base.add(s_off),
                s_bytes,
            );
            let status = if async_mode {
                hipMemcpyAsync(
                    arena.dev_in,
                    base as *const c_void,
                    in_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    rt.stream,
                )
            } else {
                hipMemcpy(
                    arena.dev_in,
                    base as *const c_void,
                    in_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                )
            };
            ok &= status == HIP_SUCCESS;
        } else {
            // Unpinned fallback: direct blocking copies. On a cache hit the weights skip the
            // upload entirely.
            if !use_cached {
            ok &= hipMemcpy(
                arena.dev_in,
                w.codes.as_ptr() as *const c_void,
                w_bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            ) == HIP_SUCCESS;
            }
            ok &= hipMemcpy(
                (arena.dev_in as *mut u8).add(a_off) as HipDevicePtr,
                xq.data.as_ptr() as *const c_void,
                a_bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            ) == HIP_SUCCESS;
            ok &= hipMemcpy(
                (arena.dev_in as *mut u8).add(s_off) as HipDevicePtr,
                xq.scales.as_ptr() as *const c_void,
                s_bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            ) == HIP_SUCCESS;
        }
    }
    add(S_H2D_NS, t_h2d.elapsed().as_nanos() as u64);
    add(S_H2D_BYTES, in_bytes as u64);
    if !ok {
        return None;
    }

    let dev_w = if use_cached { cached_w } else { (arena.dev_in as *mut u8).add(w_off) as HipDevicePtr };
    let dev_a = (arena.dev_in as *mut u8).add(a_off) as HipDevicePtr;
    let dev_s = (arena.dev_in as *mut u8).add(s_off) as HipDevicePtr;

    // SAFETY: as above; the kernel and the transfers below are enqueued on `rt.stream` (or
    // submitted synchronously) and every status is checked.
    unsafe {
        let tokens_i = tokens as c_int;
        let rows_i = rows as c_int;
        let cols_i = cols as c_int;
        // Argument order must match `kernels/ternary_gemm.hip`:
        // (acts, codes, scales, out, tokens, rows, cols, wgamma, wgamma_dev, wave_width).
        // The WMMA kernel takes the same first 9 args (no wave_width), so the extra slot is
        // only read on the scalar path.
        let gamma = w.effective_scale();
        let wave = rt.warp_size;
        let mut args: [*mut c_void; 10] = [
            &dev_a as *const _ as *mut c_void,
            &dev_w as *const _ as *mut c_void,
            &dev_s as *const _ as *mut c_void,
            &mut arena.dev_c as *mut _ as *mut c_void,
            &tokens_i as *const _ as *mut c_void,
            &rows_i as *const _ as *mut c_void,
            &cols_i as *const _ as *mut c_void,
            &gamma as *const _ as *mut c_void,
            &std::ptr::null::<f32>() as *const _ as *mut c_void,
            &wave as *const _ as *mut c_void,
        ];

        let t_kernel = Instant::now();
        // One full wavefront: the kernel reduces with shuffles at the device wave width
        // (32 on RDNA, 64 on CDNA), passed in above. Same stream as the copies: ordering is
        // what removes the intermediate waits.
        //
        // WMMA (session 23): when the shape is a multiple of the 8x16x16 tile, the matrix-core
        // kernel replaces the scalar one. Integer accumulation is exact, so the result is
        // bit-identical; `AAIE_NO_WMMA=1` forces the scalar kernel for A/B measurement.
        let use_wmma = !rt.wmma_gemm.is_null()
            && tokens % 8 == 0
            && rows % 16 == 0
            && cols % 16 == 0
            && wmma_allowed();
        // 2x2 multitile (128 threads) when the shape divides by 16 tokens / 32 rows,
        // else the single-tile launch below; both run the same kernel binary.
        let mt_wmma = use_wmma && tokens % 16 == 0 && rows % 32 == 0;
        let (func, grid_x, grid_y, block_x): (HipFunction, u32, u32, u32) = if mt_wmma {
            (rt.wmma_gemm, (rows / 32) as u32, (tokens / 16) as u32, 128)
        } else if use_wmma {
            (rt.wmma_gemm, (rows / 16) as u32, (tokens / 8) as u32, rt.warp_size as u32)
        } else {
            (rt.ternary_gemm, rows.div_ceil(4) as u32, tokens as u32, rt.warp_size as u32)
        };
        let status = hipModuleLaunchKernel(
            func,
            grid_x,
            grid_y,
            1,
            block_x,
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

        let mut out = Tensor::zeros(vec![tokens, rows]);

        // Submit the result copy before waiting: on the async path it is ordered after the kernel,
        // so one `hipStreamSynchronize` covers kernel + both transfers.
        let t_d2h = Instant::now();
        let mut submitted = true;
        if async_mode {
            submitted = hipMemcpyAsync(
                arena.host_c as *mut c_void,
                arena.dev_c,
                c_bytes,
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
        let t_copy = Instant::now();
        let copied = if async_mode || arena.pinned {
            // On the async path the pinned buffer is already filled; on the synchronous pinned
            // path the blocking copy into it still has to happen.
            let st = if async_mode {
                HIP_SUCCESS
            } else {
                hipMemcpy(
                    arena.host_c as *mut c_void,
                    arena.dev_c,
                    c_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            };
            if st == HIP_SUCCESS {
                std::ptr::copy_nonoverlapping(
                    arena.host_c,
                    out.data.as_mut_ptr() as *mut u8,
                    c_bytes,
                );
                true
            } else {
                false
            }
        } else {
            hipMemcpy(
                out.data.as_mut_ptr() as *mut c_void,
                arena.dev_c,
                c_bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
            ) == HIP_SUCCESS
        };
        add(S_D2H_NS, t_copy.elapsed().as_nanos() as u64);
        add(S_D2H_BYTES, c_bytes as u64);
        if !copied {
            return None;
        }

        add(S_CALLS, 1);
        Some(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Backward kernels (ternary_bwd.hip)
// ---------------------------------------------------------------------------------------------

/// Upload/download staging for the backward kernels: one device input buffer, one device output
/// buffer, plus pinned host mirrors. Grown only, like [`Arena`].
pub fn try_ternary_backward_input(w: &TernaryWeights, dy: &Tensor) -> Option<Tensor> {
    let rt = runtime()?;
    let (tokens, rows, cols) = (dy.rows(), w.rows, w.cols);
    if tokens == 0 || rows == 0 || cols == 0 || dy.rank() != 2 || dy.cols() != rows {
        return None;
    }
    if w.codes.is_empty() || dy.data.len() != tokens * rows {
        return None;
    }

    let dy_bytes: &[u8] = bytemuck::cast_slice(&dy.data);
    let mut stage = rt.bwd_stage.lock().ok()?;
    // SAFETY: sizes come from the slices, the staging buffer is held for the call.
    let bytes = unsafe {
        stage_launch(
            rt,
            &mut stage,
            rt.bwd_input,
            &[dy_bytes, &w.codes],
            tokens * cols * 4,
            [tokens as c_int, rows as c_int, cols as c_int],
            (cols.div_ceil(32) as u32, tokens as u32),
            32,
            w.effective_scale(),
        )
    }?;

    let mut out = Tensor::zeros(vec![tokens, cols]);
    let raw: &mut [u8] = bytemuck::cast_slice_mut(&mut out.data);
    raw.copy_from_slice(&bytes);
    Some(out)
}

/// `dW = dyᵀ · x` on the device (`a [k, m]`, `b [k, n]` -> `[m, n]`), bit-identical to
/// [`crate::tensor::gemm_tn`].
pub fn try_gemm_tn(a: &Tensor, b: &Tensor) -> Option<Tensor> {
    let rt = runtime()?;
    if a.rank() != 2 || b.rank() != 2 {
        return None;
    }
    let (k, m) = (a.rows(), a.cols());
    let n = b.cols();
    if k == 0 || m == 0 || n == 0 || b.rows() != k {
        return None;
    }

    let a_bytes: &[u8] = bytemuck::cast_slice(&a.data);
    let b_bytes: &[u8] = bytemuck::cast_slice(&b.data);
    let mut stage = rt.bwd_stage.lock().ok()?;
    // SAFETY: as above; both inputs are plain contiguous f32 slices.
    let bytes = unsafe {
        stage_launch(
            rt,
            &mut stage,
            rt.gemm_tn,
            &[a_bytes, b_bytes],
            m * n * 4,
            [m as c_int, k as c_int, n as c_int],
            (n.div_ceil(32) as u32, m as u32),
            32,
            1.0,
        )
    }?;

    let mut out = Tensor::zeros(vec![m, n]);
    let raw: &mut [u8] = bytemuck::cast_slice_mut(&mut out.data);
    raw.copy_from_slice(&bytes);
    Some(out)
}
