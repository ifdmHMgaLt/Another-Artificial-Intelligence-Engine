// split from hip.rs
use super::*;
use super::init::{runtime};
use super::launch::{launch};
use super::runtime::{S_ALLOC_NS, S_CALLS, S_D2H_BYTES, S_D2H_NS, S_H2D_BYTES, S_H2D_NS, S_SYNC_NS, add, align_up, grow_dev, grow_pinned};
use super::step::{dw_sk_allowed, fast_bwd, wmma_allowed};
pub(super) struct HeadBuf {
    pub(crate) dev: HipDevicePtr,
    pub(crate) cap: usize,
    pub(crate) host: *mut u8,
    pub(crate) cap_host: usize,
    pub(crate) pinned: bool,
    /// Decode-head codes residency: key of the codes slice currently in the codes segment.
    pub(crate) decode_codes_key: (usize, usize, usize, usize, u32),
    pub(crate) decode_codes_ready: bool,
    /// Offset of the codes segment in the decode-head layout (set on grow).
    pub(crate) decode_codes_off: usize,
}

impl HeadBuf {
    pub(crate) const fn empty() -> Self {
        Self {
            dev: std::ptr::null_mut(),
            cap: 0,
            host: std::ptr::null_mut(),
            cap_host: 0,
            pinned: true,
            decode_codes_key: (0, 0, 0, 0, 0),
            decode_codes_ready: false,
            decode_codes_off: 0,
        }
    }

    /// SAFETY: caller must hold the buffer.
    pub(crate) unsafe fn prepare(&mut self, need: usize) -> bool {
        unsafe {
            if !grow_dev(&mut self.dev, &mut self.cap, need.max(1)) {
                return false;
            }
            if self.pinned && !grow_pinned(&mut self.host, &mut self.cap_host, need.max(1)) {
                self.pinned = false;
            }
            true
        }
    }
}

unsafe impl Send for HeadBuf {}

/// Block GEMM dispatch (session 23): WMMA when shapes fit the 8x16x16 tile, else the scalar
/// kernel. `rows`/`cols` are the weights shape; grid for WMMA is (rows/16, tokens/8) with a
/// 32-lane block; scalar keeps its 256-thread linear grid.
pub fn try_head_step(
    w: &TernaryWeights,
    x: &Tensor,
    targets: &[u32],
) -> Option<(f32, Tensor, Tensor)> {
    head_run(w, x, targets, true)
}

/// Same pipeline without the gradients: forward, softmax loss, nothing written back.
///
/// Validation uses this so it does not pay for `dW` it would throw away.
pub fn try_head_loss(w: &TernaryWeights, x: &Tensor, targets: &[u32]) -> Option<f32> {
    head_run(w, x, targets, false).map(|(loss, _, _)| loss)
}

/// Resident attachments for [`head_run`]: when set, the head reads `x` and `codes` from device
/// pointers instead of host slices (skipping their uploads), and accumulates `dW` into the
/// device buffer at `dw_add` (bit-identical `+=` chain next to an `axpy`), and returns
/// without synchronizing when `defer_sync` is set — the caller owns the final synchronize.
pub struct HeadResident {
    pub dev_x: Option<HipDevicePtr>,
    pub dev_codes: Option<HipDevicePtr>,
    pub scale_dev: Option<HipDevicePtr>,
    pub dw_add: Option<HipDevicePtr>,
    pub defer_sync: bool,
    /// A device pointer written by the CE kernel (`tloss` segment) the caller reads later.
    pub tloss_dev: Option<HipDevicePtr>,
}

/// The shared body of [`try_head_step`] and [`try_head_loss`].
pub(super) fn head_run(
    w: &TernaryWeights,
    x: &Tensor,
    targets: &[u32],
    grads: bool,
) -> Option<(f32, Tensor, Tensor)> {
    head_run_res(w, x, targets, grads, None)
}

thread_local! {
    pub(super) static HEAD_TLOSS_OFF: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static HEAD_DX_OFF: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn head_run_res(
    w: &TernaryWeights,
    x: &Tensor,
    targets: &[u32],
    grads: bool,
    res: Option<&HeadResident>,
) -> Option<(f32, Tensor, Tensor)> {
    let rt = runtime()?;
    if x.rank() != 2 {
        return None;
    }
    let (tokens, cols, rows) = (x.rows(), x.cols(), w.rows);
    if tokens == 0 || rows == 0 || cols == 0 {
        return None;
    }
    if w.cols != cols || w.codes.is_empty() || targets.len() != tokens {
        return None;
    }
    if targets.iter().any(|&t| t as usize >= rows) {
        return None;
    }

    let x_bytes = tokens * cols * 4;
    let acts_bytes = tokens * cols;
    let scales_bytes = tokens * 4;
    let codes_bytes = w.codes.len();
    let targets_bytes = tokens * 4;
    let logits_bytes = tokens * rows * 4;
    let dw_bytes = rows * cols * 4;
    let dx_bytes = tokens * cols * 4;
    let tloss_bytes = tokens * 4;

    // Device layout: [x | acts | scales | codes | targets | logits | dlogits | dW | dx | tloss].
    // The upload fills the first three segments **at their device offsets**, so one contiguous
    // copy covers all of them; the download goes after that region on the host side.
    let dev_off_x = 0usize;
    let dev_off_acts = align_up(x_bytes);
    let dev_off_scales = dev_off_acts + align_up(acts_bytes);
    let dev_off_codes = dev_off_scales + align_up(scales_bytes);
    let dev_off_targets = dev_off_codes + align_up(codes_bytes);
    let dev_off_logits = dev_off_targets + align_up(targets_bytes);
    let dev_off_dlogits = dev_off_logits + align_up(logits_bytes);
    let dev_off_dw = dev_off_dlogits + align_up(logits_bytes);
    let dev_off_dx = dev_off_dw + align_up(dw_bytes);
    let dev_off_tloss = dev_off_dx + align_up(dx_bytes);
    // Fast-backward scratch (training path only; layout stays stable for all callers).
    let actdy_bytes = tokens * rows;
    let dwpart_bytes = 4 * rows * cols * 4;
    let dev_off_actdy = dev_off_tloss + align_up(tloss_bytes);
    let dev_off_scalesdy = dev_off_actdy + align_up(actdy_bytes);
    let dev_off_dwpart = dev_off_scalesdy + align_up(scales_bytes);
    let dev_bytes = dev_off_dwpart + align_up(dwpart_bytes);
    // Recorded for the resident-step pointer getters (single-threaded training loop).
    HEAD_TLOSS_OFF.with(|c| c.set(dev_off_tloss));
    HEAD_DX_OFF.with(|c| c.set(dev_off_dx));

    // Host upload region covers [x .. targets]; download region follows it.
    let in_bytes = dev_off_targets + align_up(targets_bytes);
    let off_dx_out = 0usize;
    let off_dw_out = align_up(dx_bytes);
    let off_tloss_out = off_dw_out + align_up(dw_bytes);
    let out_bytes = if grads {
        off_tloss_out + align_up(tloss_bytes)
    } else {
        align_up(tloss_bytes)
    };

    let mut buf = rt.head.lock().ok()?;
    // SAFETY: every size is derived from the caller's slices, the buffers stay locked for the
    // whole call, and every HIP status is checked before its result is used.
    unsafe {
        // The host buffer holds the upload region and, after it, the download region.
        let dl = in_bytes;
        let need = dev_bytes.max(dl + out_bytes);

        let t_alloc = Instant::now();
        if !buf.prepare(need) {
            return None;
        }
        add(S_ALLOC_NS, t_alloc.elapsed().as_nanos() as u64);

        let async_mode = !rt.stream.is_null() && buf.pinned && !rt.force_sync;

        // ---- upload x, codes, targets ------------------------------------------------
        let t_h2d = Instant::now();
        let mut ok = true;
        let dev_x = res.and_then(|r| r.dev_x);
        let dev_codes = res.and_then(|r| r.dev_codes);
        if buf.pinned {
            if dev_x.is_none() && !x.data.is_empty() {
                std::ptr::copy_nonoverlapping(
                    x.data.as_ptr() as *const u8,
                    buf.host.add(dev_off_x),
                    x_bytes,
                );
            }
            if dev_codes.is_none() && !w.codes.is_empty() {
                std::ptr::copy_nonoverlapping(
                    w.codes.as_ptr(),
                    buf.host.add(dev_off_codes),
                    codes_bytes,
                );
            }
            // Targets arrive as u32; device layout is i32 bits — same bytes, no staging vec.
            if async_mode && std::env::var_os("AAIE_HEAD_TARGETS_SYNC").is_some() {
                let _ = hipStreamSynchronize(rt.stream);
            }
            std::ptr::copy_nonoverlapping(
                targets.as_ptr() as *const u8,
                buf.host.add(dev_off_targets),
                targets_bytes,
            );
            // Span: targets always; x/codes only when not resident on the device.
            let up_end = {
                let mut e = dev_off_targets + align_up(targets_bytes);
                if dev_x.is_none() { e = e.max(dev_off_x + align_up(x_bytes)); }
                if dev_codes.is_none() { e = e.max(dev_off_codes + align_up(codes_bytes)); }
                e
            };
            ok &= if async_mode {
                hipMemcpyAsync(
                    buf.dev,
                    buf.host as *const c_void,
                    up_end,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    rt.stream,
                ) == HIP_SUCCESS
            } else {
                hipMemcpy(
                    buf.dev,
                    buf.host as *const c_void,
                    up_end,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ) == HIP_SUCCESS
            };
        } else {
            ok &= dev_x.is_some()
                || hipMemcpy(
                    buf.dev,
                    x.data.as_ptr() as *const c_void,
                    x_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ) == HIP_SUCCESS;
            ok &= dev_codes.is_some()
                || hipMemcpy(
                    (buf.dev as *mut u8).add(dev_off_codes) as HipDevicePtr,
                    w.codes.as_ptr() as *const c_void,
                    codes_bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ) == HIP_SUCCESS;
            let tgt: Vec<i32> = targets.iter().map(|&t| t as i32).collect();
            ok &= hipMemcpy(
                (buf.dev as *mut u8).add(dev_off_targets) as HipDevicePtr,
                tgt.as_ptr() as *const c_void,
                targets_bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            ) == HIP_SUCCESS;
        }
        add(S_H2D_NS, t_h2d.elapsed().as_nanos() as u64);
        add(S_H2D_BYTES, in_bytes as u64);
        if !ok {
            return None;
        }

        let base = buf.dev as *mut u8;
        let mut p_x = dev_x.unwrap_or_else(|| base.add(dev_off_x) as HipDevicePtr);
        let mut p_acts = base.add(dev_off_acts) as HipDevicePtr;
        let mut p_scales = base.add(dev_off_scales) as HipDevicePtr;
        let mut p_codes = dev_codes.unwrap_or_else(|| base.add(dev_off_codes) as HipDevicePtr);
        let mut p_targets = base.add(dev_off_targets) as HipDevicePtr;
        let mut p_logits = base.add(dev_off_logits) as HipDevicePtr;
        let mut p_dlogits = base.add(dev_off_dlogits) as HipDevicePtr;
        let mut p_dw = base.add(dev_off_dw) as HipDevicePtr;
        let mut p_dx = base.add(dev_off_dx) as HipDevicePtr;
        let mut p_tloss = base.add(dev_off_tloss) as HipDevicePtr;
        let mut p_actdy = base.add(dev_off_actdy) as HipDevicePtr;
        let mut p_scalesdy = base.add(dev_off_scalesdy) as HipDevicePtr;
        let mut p_dwpart = base.add(dev_off_dwpart) as HipDevicePtr;

        let mut tokens_i = tokens as c_int;
        let mut rows_i = rows as c_int;
        let mut cols_i = cols as c_int;

        // `AAIE_HEAD_TRACE=1` waits after every kernel and prints its cost. The launches are
        // async, so without a wait only the last kernel's time shows up in `sync_ns`.
        let trace = std::env::var("AAIE_HEAD_TRACE").is_ok();
        let t_stage = Instant::now();
        macro_rules! mark {
            ($name:expr) => {
                if trace {
                    let status = hipStreamSynchronize(rt.stream);
                    eprintln!(
                        "head kernel {:>8}: {:?} (sync {})",
                        $name,
                        t_stage.elapsed(),
                        status
                    );
                }
            };
        }

        // 1. per-token absmax quantization: x -> acts + scales
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_x as *mut _ as *mut c_void,
                &mut p_acts as *mut _ as *mut c_void,
                &mut p_scales as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.h_quantize, (tokens as u32, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
            mark!("quantize");
        }
        // 2. W1.58A8 logits
        {
            let gamma = w.effective_scale();
            let mut gamma_dev: HipDevicePtr = res.and_then(|r| r.scale_dev).unwrap_or(std::ptr::null_mut());
            let mut args: [*mut c_void; 9] = [
                &mut p_acts as *mut _ as *mut c_void,
                &mut p_codes as *mut _ as *mut c_void,
                &mut p_scales as *mut _ as *mut c_void,
                &mut p_logits as *mut _ as *mut c_void,
                &mut tokens_i as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &gamma as *const _ as *mut c_void,
                &mut gamma_dev as *mut _ as *mut c_void,
            ];
            // WMMA when the shape is a multiple of the 8x16x16 tile (identical math), else
            // one lane per `(token, row)` output.
            if !rt.h_logits_wmma.is_null()
                && tokens % 8 == 0
                && rows % 16 == 0
                && cols % 16 == 0
                && wmma_allowed()
            {
                let (grid, blk_x) = if tokens % 16 == 0 && rows % 32 == 0 {
                    (((rows / 32) as u32, (tokens / 16) as u32, 1), 128)
                } else {
                    (((rows / 16) as u32, (tokens / 8) as u32, 1), 32)
                };
                if !launch(rt, rt.h_logits_wmma, grid, (blk_x, 1, 1), &mut args) {
                    return None;
                }
            } else {
                let dots = tokens.saturating_mul(rows);
                let grid = (dots.div_ceil(256) as u32, 1, 1);
                if !launch(rt, rt.h_logits, grid, (256, 1, 1), &mut args) {
                    return None;
                }
            }
            mark!("logits");
        }
        // 3. cross-entropy + dlogits
        {
            let mut args: [*mut c_void; 6] = [
                &mut p_logits as *mut _ as *mut c_void,
                &mut p_targets as *mut _ as *mut c_void,
                &mut p_dlogits as *mut _ as *mut c_void,
                &mut p_tloss as *mut _ as *mut c_void,
                &mut tokens_i as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
            ];
            // One workgroup per token, 256 lanes over the vocabulary.
            let grid = (tokens as u32, 1, 1);
            if !launch(rt, rt.h_ce, grid, (256, 1, 1), &mut args) {
                return None;
            }
            mark!("ce");
        }
        // 4. dx = dlogits · W (fast WMMA path in training; reference kernel under AAIE_REF_BWD=1)
        if grads {
            let mut gamma = w.effective_scale();
            let mut gamma_dev: HipDevicePtr = res.and_then(|r| r.scale_dev).unwrap_or(std::ptr::null_mut());
            let use_fast = fast_bwd() && !rt.h_bwd_dx_wmma.is_null() && tokens % 8 == 0 && rows % 16 == 0 && cols % 16 == 0 && wmma_allowed();
            if use_fast {
                // quantize dlogits [tokens, rows] -> actdy + scalesdy
                {
                    let mut a: [*mut c_void; 4] = [
                        &mut p_dlogits as *mut _ as *mut c_void,
                        &mut p_actdy as *mut _ as *mut c_void,
                        &mut p_scalesdy as *mut _ as *mut c_void,
                        &mut rows_i as *mut _ as *mut c_void,
                    ];
                    if !launch(rt, rt.h_quantize, (tokens as u32, 1, 1), (64, 1, 1), &mut a) { return None; }
                }
                let mut args: [*mut c_void; 8] = [
                    &mut p_actdy as *mut _ as *mut c_void,
                    &mut p_codes as *mut _ as *mut c_void,
                    &mut p_scalesdy as *mut _ as *mut c_void,
                    &mut p_dx as *mut _ as *mut c_void,
                    &mut tokens_i as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                    &mut gamma as *mut _ as *mut c_void,
                ];
                // wmma kernel takes 9 args (gamma_dev appended): use 9-slot array
                let mut args9: [*mut c_void; 9] = [
                    &mut p_actdy as *mut _ as *mut c_void,
                    &mut p_codes as *mut _ as *mut c_void,
                    &mut p_scalesdy as *mut _ as *mut c_void,
                    &mut p_dx as *mut _ as *mut c_void,
                    &mut tokens_i as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                    &mut gamma as *mut _ as *mut c_void,
                    &mut gamma_dev as *mut _ as *mut c_void,
                ];
                let _ = &mut args;
                let (grid, blk_x) = if tokens % 16 == 0 && cols % 32 == 0 {
                    (((cols / 32) as u32, (tokens / 16) as u32, 1), 128)
                } else {
                    (((cols / 16) as u32, (tokens / 8) as u32, 1), 32)
                };
                if !launch(rt, rt.h_bwd_dx_wmma, grid, (blk_x, 1, 1), &mut args9) { return None; }
                // No sync here: dx stays on the shared stream, the following dW kernel is
                // stream-ordered after it. The old sync waited for the whole head chain
                // to drain mid-step and stopped the host from enqueueing ahead.
            } else {
                let mut args: [*mut c_void; 7] = [
                    &mut p_dlogits as *mut _ as *mut c_void,
                    &mut p_codes as *mut _ as *mut c_void,
                    &mut p_dx as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                    &gamma as *const _ as *mut c_void,
                    &mut gamma_dev as *mut _ as *mut c_void,
                ];
                let grid = (cols.div_ceil(32) as u32, tokens as u32, 1);
                if !launch(rt, rt.h_bwd_dx, grid, (32, 1, 1), &mut args) { return None; }
            }
            mark!("bwd_dx");
        }
        // 5. dW = dlogitsᵀ x (split-K over tokens when fast; slices summed in order)
        if grads {
            let use_sk = fast_bwd() && dw_sk_allowed() && !rt.h_bwd_dw_sk.is_null() && tokens >= 256;
            let block = cols.div_ceil(32).saturating_mul(32).clamp(32, 1024) as u32;
            if use_sk {
                let grid = (rows.div_ceil(8) as u32, 1, 1);
                // zero dw, then add 4 partials
                {
                    let mut zero = 0.0f32;
                    let mut nl = (rows * cols) as i64;
                    let mut za: [*mut c_void; 3] = [&mut p_dw as *mut _ as *mut c_void, &mut zero as *mut _ as *mut c_void, &mut nl as *mut _ as *mut c_void];
                    if !launch(rt, rt.st_scale, (((rows * cols).div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut za) { return None; }
                }
                let slice = tokens.div_ceil(4);
                for sidx in 0..4usize {
                    let tb = (sidx * slice) as c_int;
                    let te = ((sidx + 1) * slice).min(tokens) as c_int;
                    if te <= tb { continue; }
                    let mut tbm = tb; let mut tem = te;
                    let mut args: [*mut c_void; 6] = [
                        &mut p_dlogits as *mut _ as *mut c_void,
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_dwpart as *mut _ as *mut c_void,
                        &mut tbm as *mut _ as *mut c_void,
                        &mut tem as *mut _ as *mut c_void,
                        &mut rows_i as *mut _ as *mut c_void,
                    ];
                    let mut args7: [*mut c_void; 7] = [
                        &mut p_dlogits as *mut _ as *mut c_void,
                        &mut p_x as *mut _ as *mut c_void,
                        &mut p_dwpart as *mut _ as *mut c_void,
                        &mut tbm as *mut _ as *mut c_void,
                        &mut tem as *mut _ as *mut c_void,
                        &mut rows_i as *mut _ as *mut c_void,
                        &mut cols_i as *mut _ as *mut c_void,
                    ];
                    let _ = &mut args;
                    if !launch(rt, rt.h_bwd_dw_sk, grid, (256,1,1), &mut args7) { return None; }
                    // dw += dwpart
                    if rt.st_axpy.is_null() { return None; }
                    let mut p_dst = p_dw; let mut p_src = p_dwpart;
                    let mut one = 1.0f32; let mut nl2 = (rows * cols) as i64;
                    let mut aa: [*mut c_void; 4] = [&mut p_dst as *mut _ as *mut c_void, &mut p_src as *mut _ as *mut c_void, &mut one as *mut _ as *mut c_void, &mut nl2 as *mut _ as *mut c_void];
                    if !launch(rt, rt.st_axpy, (((rows*cols).div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut aa) { return None; }
                }
            } else {
                let mut args: [*mut c_void; 6] = [
                    &mut p_dlogits as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_dw as *mut _ as *mut c_void,
                    &mut tokens_i as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                ];
                let grid = (rows.div_ceil(8) as u32, 1, 1);
                if !launch(rt, rt.h_bwd_dw, grid, (block, 1, 1), &mut args) { return None; }
            }
            mark!("bwd_dw");
        }
        // Resident accumulation: dW += dw (the host then never sees the matrix).
        if let Some(addp) = res.and_then(|r| r.dw_add) {
            if rt.st_axpy.is_null() {
                return None;
            }
            let mut p_dst = addp;
            let mut p_src = p_dw;
            let mut one = 1.0f32;
            let mut n_l = (rows * cols) as i64;
            let mut args: [*mut c_void; 4] = [
                &mut p_dst as *mut _ as *mut c_void,
                &mut p_src as *mut _ as *mut c_void,
                &mut one as *mut _ as *mut c_void,
                &mut n_l as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.st_axpy, (((rows * cols).div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args) {
                return None;
            }
        }

        // ---- one download: (dx, dW,) per-token losses --------------------------------
        let t_d2h = Instant::now();
        let mut submitted = true;
        let tgt_off = if grads { off_tloss_out } else { 0 };
        if async_mode {
            if grads && !res.map_or(false, |r| r.defer_sync) {
                submitted &= hipMemcpyAsync(
                    buf.host.add(dl + off_dx_out) as *mut c_void,
                    p_dx,
                    dx_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    rt.stream,
                ) == HIP_SUCCESS;
                submitted &= hipMemcpyAsync(
                    buf.host.add(dl + off_dw_out) as *mut c_void,
                    p_dw,
                    dw_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    rt.stream,
                ) == HIP_SUCCESS;
            }
            submitted &= hipMemcpyAsync(
                buf.host.add(dl + tgt_off) as *mut c_void,
                p_tloss,
                tloss_bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
                rt.stream,
            ) == HIP_SUCCESS;
        }
        add(S_D2H_NS, t_d2h.elapsed().as_nanos() as u64);

        let t_sync = Instant::now();
        let defer = res.map_or(false, |r| r.defer_sync);
        let synced = if defer {
            true
        } else if async_mode {
            hipStreamSynchronize(rt.stream) == HIP_SUCCESS
        } else {
            hipDeviceSynchronize() == HIP_SUCCESS
        };
        add(S_SYNC_NS, t_sync.elapsed().as_nanos() as u64);
        if !synced || !submitted {
            return None;
        }
        if res.map_or(false, |r| r.defer_sync) {
            // Caller owns the synchronize; per-token losses sit in the pinned download region
            // and dx/dW were consumed on the device (dw accumulate) or stay for the caller.
            return Some((0.0, Tensor::zeros(vec![0, 0]), Tensor::zeros(vec![0, 0])));
        }

        let t_copy = Instant::now();
        let mut dx = Tensor::zeros(vec![tokens, cols]);
        let mut dw = Tensor::zeros(vec![rows, cols]);
        let mut tloss = vec![0.0f32; tokens];
        let copied = if buf.pinned {
            let src = buf.host.add(dl);
            if grads {
                std::ptr::copy_nonoverlapping(
                    src.add(off_dx_out),
                    dx.data.as_mut_ptr() as *mut u8,
                    dx_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    src.add(off_dw_out),
                    dw.data.as_mut_ptr() as *mut u8,
                    dw_bytes,
                );
            }
            std::ptr::copy_nonoverlapping(
                src.add(tgt_off),
                tloss.as_mut_ptr() as *mut u8,
                tloss_bytes,
            );
            true
        } else {
            let ok1 = !grads
                || hipMemcpy(
                    dx.data.as_mut_ptr() as *mut c_void,
                    p_dx,
                    dx_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ) == HIP_SUCCESS;
            let ok2 = !grads
                || hipMemcpy(
                    dw.data.as_mut_ptr() as *mut c_void,
                    p_dw,
                    dw_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ) == HIP_SUCCESS;
            let ok3 = hipMemcpy(
                tloss.as_mut_ptr() as *mut c_void,
                p_tloss,
                tloss_bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
            ) == HIP_SUCCESS;
            ok1 && ok2 && ok3
        };
        add(S_D2H_NS, t_copy.elapsed().as_nanos() as u64);
        add(
            S_D2H_BYTES,
            (if grads { dx_bytes + dw_bytes } else { 0 } + tloss_bytes) as u64,
        );
        if !copied {
            return None;
        }

        // Mean of the per-token losses, summed in token order — the same order the CPU uses,
        // so the only possible difference is `expf` itself.
        let mut sum = 0.0f32;
        for v in &tloss {
            sum += *v;
        }
        let loss = sum * (1.0 / tokens as f32);
        add(S_CALLS, 1);
        if grads {
            Some((loss, dx, dw))
        } else {
            Some((loss, Tensor::zeros(vec![0, 0]), Tensor::zeros(vec![0, 0])))
        }
    }
}
