// split from hip.rs
use super::*;
use super::block::{block_layout, lds_block, lds_rows_ok};
use super::block_misc::{opt_p_ptr};
use super::head::{head_run_res};
use super::init::{hsaco_step_path, hsaco_wmma_gemm_path, resolve, runtime};
use super::launch::{launch};
use super::opt::{opt_grad_ptr};
use super::runtime::{S_H2D_BYTES, S_H2D_NS, add, align_up, get, grow_dev, grow_pinned};
use super::sync::{stream_sync};
#[allow(dead_code)]
pub(crate) struct StepKernels {
    pub(crate) module: HipModule,
    pub(crate) rms_fwd: HipFunction,
    pub(crate) rms_bwd_dx: HipFunction,
    pub(crate) rms_fwd_lds: HipFunction,
    pub(crate) rms_bwd_dx_lds: HipFunction,
    pub(crate) rms_bwd_dw: HipFunction,
    pub(crate) embed_gather: HipFunction,
    pub(crate) embed_scatter: HipFunction,
    pub(crate) axpy: HipFunction,
    pub(crate) partial_sq: HipFunction,
    pub(crate) scale: HipFunction,
    pub(crate) scale_ptr: HipFunction,
    pub(crate) seq_bump: HipFunction,
    pub(crate) clip_factor: HipFunction,
}

/// Load `kernels/wmma_gemm.hip`. Optional: any failure yields null handles and the scalar GEMM
/// runs (correct on every shape).
pub(crate) unsafe fn load_wmma_gemm(arch: &str) -> (HipModule, HipFunction) {
    let n = std::ptr::null_mut();
    let Some(path) = hsaco_wmma_gemm_path(arch) else { return (n, n) };
    let Ok(cpath) = CString::new(path) else { return (n, n) };
    let mut module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut module, cpath.as_ptr()) } != HIP_SUCCESS || module.is_null() {
        return (n, n);
    }
    let func = unsafe { resolve(module, "aaie_wmma_gemm_int8") }.unwrap_or_else(|_| n);
    if func.is_null() {
        return (n, n);
    }
    (module, func)
}

/// WMMA shape gate shared by every dispatch site. `AAIE_NO_WMMA=1` forces the scalar kernels
/// (A/B measurement and escape hatch). The RDNA-only part of the gate is the null handle:
/// on CDNA the WMMA functions are never resolved, so this only sees the env override.
/// Fast training backward (WMMA dx + split-K dW). On by default in training paths; the
/// reference f32 kernels stay for tests via `AAIE_REF_BWD=1` (bit-exact vs CPU).
pub fn fast_bwd() -> bool {
    std::env::var_os("AAIE_REF_BWD").is_none()
}

/// Split-K dW (4 token slices + axpy) is opt-in via `AAIE_DW_SK=1`: its cost vs the single
/// full-tokens `gemm_tn8`/`h_bwd_dw` launch was never measured without the drain artifact of
/// BLOCK_TRACE2, so it stays off until the A/B says otherwise.
pub fn dw_sk_allowed() -> bool {
    // Split-K dw is ON by default since session 54: on a 200-step A/B it gave
    // 13034 vs 9481 tok/s (+37%) with val 4.4158 vs 4.6858 (better, not worse).
    // AAIE_NO_DW_SK=1 restores the single-pass dw. AAIE_DW_SK=1 is accepted for
    // compatibility but no longer required.
    std::env::var_os("AAIE_NO_DW_SK").is_none()
}

/// Free/total device memory, or `None` when HIP refuses. Used BEFORE the fused-batch
/// slot growth: a growth that runs out of VRAM mid-step poisons the stream (hip=719 on the
/// first fused launch), so the caller must fall back to the per-seq loop instead.
pub fn device_mem_info() -> Option<(usize, usize)> {
    runtime()?;
    let (mut fr, mut tot) = (0usize, 0usize);
    let st = unsafe { hipMemGetInfo(&mut fr, &mut tot) };
    if st != HIP_SUCCESS { return None; }
    Some((fr, tot))
}

/// Bytes the fused batch would newly allocate at `bt` tokens: block-slot growth over
/// `[0, n_slots)` (existing capacity counts as free; buffers only grow), plus the fused
/// head buffer growth (`[x|acts|scales|codes|targets|logits|dlogits|dw|dx|tloss|actdy|
/// scalesdy|dwpart]`, the `head_run_res` layout with `cols=dim`, `rows=vocab`). The caller
/// compares this against free device memory BEFORE growing anything.
pub fn fused_growth_bytes(n_slots: usize, bt: usize, dim: usize, d_ff: usize, taps: usize, vocab: usize) -> usize {
    let Some(rt) = runtime() else { return usize::MAX };
    let lay = block_layout(bt, dim, d_ff, taps);
    let td_bytes = bt * dim * 4;
    let need = lay.dev_end.max(lay.in_end + td_bytes);
    let Ok(blocks) = rt.blocks.lock() else { return usize::MAX };
    let mut fresh = 0usize;
    for i in 0..n_slots {
        let cap = blocks.slots.get(i).map_or(0, |s| s.cap);
        fresh = fresh.saturating_add(need.saturating_sub(cap));
    }
    drop(blocks);
    let (tokens, cols, rows) = (bt, dim, vocab);
    let x_bytes = tokens * cols * 4;
    let acts_bytes = tokens * cols;
    let scales_bytes = tokens * 4;
    let head_need = align_up(x_bytes)
        + align_up(acts_bytes)
        + align_up(scales_bytes)
        + align_up(cols.div_ceil(4) * rows)
        + align_up(tokens * 4)
        + align_up(tokens * rows * 4) * 2
        + align_up(rows * cols * 4)
        + align_up(tokens * cols * 4)
        + align_up(rows * cols * 4) * 4
        + align_up(tokens * rows)
        + align_up(scales_bytes);
    match rt.head.lock() {
        Ok(hb) => fresh.saturating_add(head_need.saturating_sub(hb.cap)),
        Err(_) => usize::MAX,
    }
}

pub(crate) fn wmma_allowed() -> bool {
    std::env::var_os("AAIE_NO_WMMA").is_none()
}

/// Whether the WMMA GEMM can serve `(tokens, rows, cols)`: tiles are 8x16x16, so every
/// dimension must be a multiple of its tile size.
pub fn wmma_gemm_usable(tokens: usize, rows: usize, cols: usize) -> bool {
    let rt = match runtime() {
        Some(r) => r,
        None => return false,
    };
    !rt.wmma_gemm.is_null() && tokens % 8 == 0 && rows % 16 == 0 && cols % 16 == 0
}

/// Load `kernels/step.hip`. Optional like the head/block/opt modules: any failure yields null
/// handles and the resident step falls back to the ordinary path.
pub(crate) unsafe fn load_step_kernels(arch: &str) -> StepKernels {
    let n = std::ptr::null_mut();
    let empty = StepKernels {
        module: n,
        rms_fwd: n,
        rms_bwd_dx: n,
        rms_fwd_lds: n,
        rms_bwd_dx_lds: n,
        rms_bwd_dw: n,
        embed_gather: n,
        embed_scatter: n,
        axpy: n,
        partial_sq: n,
        scale: n,
        scale_ptr: n,
        seq_bump: n,
        clip_factor: n,
    };
    let Some(path) = hsaco_step_path(arch) else {
        return empty;
    };
    let Ok(cpath) = CString::new(path) else { return empty };
    let mut module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut module, cpath.as_ptr()) } != HIP_SUCCESS || module.is_null() {
        return empty;
    }
    let get = |name: &str| unsafe { resolve(module, name) }.unwrap_or_else(|_| std::ptr::null_mut());
    let k = StepKernels {
        module,
        rms_fwd: get("aaie_step_rms_fwd"),
        rms_bwd_dx: get("aaie_step_rms_bwd_dx"),
        rms_fwd_lds: get("aaie_step_rms_fwd_lds"),
        rms_bwd_dx_lds: get("aaie_step_rms_bwd_dx_lds"),
        rms_bwd_dw: get("aaie_step_rms_bwd_dw"),
        embed_gather: get("aaie_step_embed_gather"),
        embed_scatter: get("aaie_step_embed_scatter_add"),
        axpy: get("aaie_step_axpy"),
        partial_sq: get("aaie_step_partial_sq"),
        scale: get("aaie_step_scale_inplace"),
        seq_bump: get("aaie_step_seq_bump"),
        scale_ptr: get("aaie_step_scale_ptr"),
        clip_factor: get("aaie_step_clip_factor"),
    };
    if k.rms_fwd.is_null()
        || k.rms_bwd_dx.is_null()
        || k.rms_bwd_dw.is_null()
        || k.embed_gather.is_null()
        || k.embed_scatter.is_null()
        || k.axpy.is_null()
        || k.partial_sq.is_null()
        || k.scale.is_null()
        || k.scale_ptr.is_null()
        || k.clip_factor.is_null()
    {
        return StepKernels {
            module: std::ptr::null_mut(),
            ..k
        };
    }
    k
}

/// Whether the resident-step kernels loaded. Null handles mean "CPU only" for the whole step.
pub fn step_ready() -> bool {
    let Some(rt) = runtime() else { return false };
    !rt.step_module.is_null() && !rt.st_rms_fwd.is_null()
}

/// Scratch of the device-resident step: final-norm workspace (`nf_x`, `nf_z`, `nf_rms`),
/// the per-token loss vector of one sequence, and the clip reduction buffers (partials +
/// total + factor). Grown only, like the other buffers.
pub(crate) struct StepBuf {
    pub(crate) dev: HipDevicePtr,
    pub(crate) cap: usize,
    pub(crate) off_nf_x: usize,
    pub(crate) off_nf_z: usize,
    pub(crate) off_nf_rms: usize,
    pub(crate) off_nf_w: usize,
    pub(crate) off_partials: usize,
    pub(crate) off_total: usize,
    pub(crate) off_factor: usize,
    pub(crate) off_ids: usize,
    pub(crate) off_tloss: usize,
    /// Pinned host staging for ids uploads. hipMemcpyAsync from pageable memory is not
    /// actually async (the driver stages it synchronously), and a blocking hipMemcpy
    /// here implies a sync of the whole stream — in the per-sequence resident loop that
    /// waited for all earlier kernels of this sequence before the next upload could even
    /// be submitted, while already-submitted work kept running. Staging through pinned
    /// memory keeps the copy on the stream, ordered before the gather that reads it.
    pub(crate) ids_host: *mut u8,
    pub(crate) ids_host_cap: usize,
    pub(crate) ids_pinned: bool,
    pub(crate) need: usize,
    pub(crate) nf_td: usize,
    pub(crate) nf_tokens: usize,
    pub(crate) nf_dim: usize,
    pub(crate) tloss_bytes: usize,
}

impl StepBuf {
    pub(crate) const fn empty() -> Self {
        Self {
            dev: std::ptr::null_mut(),
            cap: 0,
            off_nf_x: 0,
            off_nf_z: 0,
            off_nf_rms: 0,
            off_nf_w: 0,
            off_partials: 0,
            off_total: 0,
            off_factor: 0,
            off_ids: 0,
            off_tloss: 0,
            ids_host: std::ptr::null_mut(),
            ids_host_cap: 0,
            ids_pinned: true,
            need: 0,
            nf_td: 0,
            nf_tokens: 0,
            nf_dim: 0,
            tloss_bytes: 0,
        }
    }

    /// SAFETY: caller must hold the owning mutex. Layout (bytes, aligned):
    /// [nf_z | nf_x | nf_rms | nf_w | ids(1 seq) | partials | total | factor |
    ///  tloss_acc (nseq segments of tokens*f32 each, for the resident step)]
    /// Monotone: the layout is derived from the LARGEST shape ever prepared. A small call
    /// (upload ids, upload norm weights) must never shrink offsets out from under pointers
    /// the caller already holds, so the recorded segments only ever grow.
    pub(crate) unsafe fn prepare(&mut self, tokens: usize, dim: usize, nseq: usize) -> bool {
        let td = tokens * dim * 4;
        let mut cur = 0usize;
        let mut seg = |n: usize| {
            let o = cur;
            cur += align_up(n.max(1));
            o
        };
        // grow-only fields
        let want_td = td.max(1);
        self.nf_td = self.nf_td.max(want_td);
        self.nf_tokens = self.nf_tokens.max(tokens.max(1));
        self.nf_dim = self.nf_dim.max(dim.max(1));
        let td = self.nf_td;
        let off_nf_z = seg(td);
        let off_nf_x = seg(td);
        let off_nf_rms = seg(self.nf_tokens * 4);
        let off_nf_w = seg(self.nf_dim * 4);
        let off_ids = seg(self.nf_tokens * 4);
        let off_partials = seg(256 * 4);
        let off_total = seg(4);
        let off_factor = seg(4);
        let need_tloss = tokens * 4 * nseq.max(1);
        self.tloss_bytes = self.tloss_bytes.max(need_tloss);
        let off_tloss = seg(self.tloss_bytes);
        self.off_nf_x = off_nf_x;
        self.off_nf_z = off_nf_z;
        self.off_nf_rms = off_nf_rms;
        self.off_nf_w = off_nf_w;
        self.off_partials = off_partials;
        self.off_total = off_total;
        self.off_factor = off_factor;
        self.off_ids = off_ids;
        self.off_tloss = off_tloss;
        self.need = cur;
        unsafe { grow_dev(&mut self.dev, &mut self.cap, cur.max(1)) }
    }

    /// Per-sequence layout (one sequence): needs only ids + nf workspace.
    pub(crate) unsafe fn prepare_seq(&mut self, tokens: usize, dim: usize) -> bool {
        // SAFETY: forwarded with nseq=1; the tloss segment is at least one sequence.
        unsafe { self.prepare(tokens, dim, 1) }
    }
}

/// One block's worth of weights for the resident step, resolved against the device optimizer's
/// flat buffers: host codes for the forward upload, flat offsets for gradient accumulation.
pub fn step_upload_ids(ids: &[usize]) -> Option<HipDevicePtr> {
    let rt = runtime()?;
    let mut sb = rt.step_buf.lock().ok()?;
    unsafe {
        if !sb.prepare_seq(ids.len(), 1) {
            return None;
        }
        let tgt: Vec<i32> = ids.iter().map(|&t| t.min(i32::MAX as usize) as i32).collect();
        if hipMemcpy(
            (sb.dev as *mut u8).add(sb.off_ids) as *mut c_void,
            tgt.as_ptr() as *const c_void,
            ids.len() * 4,
            HIP_MEMCPY_HOST_TO_DEVICE,
        ) != HIP_SUCCESS
        {
            return None;
        }
        Some((sb.dev as *mut u8).add(sb.off_ids) as HipDevicePtr)
    }
}

/// Upload `ids` as `u32` token ids directly (no `Vec<i32>` staging).
///
/// The loader's `Batch` stores `u32`; converting to `Vec<usize>` and then to
/// `Vec<i32>` on every resident step was two full copies of the batch ids per
/// step for nothing. `prepare_seq` is called with the token count so the
/// device buffer is sized before the copy.
pub fn step_upload_ids_u32(ids: &[u32]) -> Option<HipDevicePtr> {
    let __uprobe = std::env::var_os("AAIE_UPLOAD_PROBE").is_some();
    if __uprobe { eprintln!("uploadprobe2: enter len={}", ids.len()); }
    let rt = runtime()?;
    // Hold step_buf across the copy: the device segment offset is only valid while the
    // layout cannot grow under us. The copy itself is enqueued on the shared stream
    // (pinned staging), so the following embed gather is ordered after it without any
    // host-side wait.
    let mut sb = rt.step_buf.lock().ok()?;
    unsafe {
        let __prep_ok = sb.prepare_seq(ids.len(), 1);
        if __uprobe { eprintln!("uploadprobe2: prep ok={} dev={:p} cap={} need={} off_ids={} pinned={}", __prep_ok, sb.dev, sb.cap, sb.need, sb.off_ids, sb.ids_pinned); }
        if !__prep_ok {
            return None;
        }
        let bytes = ids.len() * 4;
        let dst = (sb.dev as *mut u8).add(sb.off_ids) as *mut c_void;
        let async_ok = !rt.stream.is_null() && !rt.force_sync && sb.ids_pinned;
        if async_ok {
            if bytes > 0 {
                let mut host = sb.ids_host;
                let mut cap = sb.ids_host_cap;
                if __uprobe { eprintln!("uploadprobe2: async_ok pinned_host={:p} cap={}", host, cap); }
                if !grow_pinned(&mut host, &mut cap, bytes) {
                    sb.ids_host = host;
                    sb.ids_host_cap = cap;
                    sb.ids_pinned = false;
                    // Pinned staging could not grow: after the fused slot growth pinned
                    // ~5.7 GB of host memory, hipHostMalloc(32768) returned hip=719 and the
                    // step died here. Fall back to one blocking copy from pageable memory
                    // instead of failing: 32 KB, ordered by the blocking call itself, and
                    // the following gather reads it on the same stream afterwards.
                    let ok = hipMemcpy(dst, ids.as_ptr() as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE) == HIP_SUCCESS;
                    add(S_H2D_BYTES, bytes as u64);
                    return if ok { Some(dst as HipDevicePtr) } else { None };
                }
                sb.ids_host = host;
                sb.ids_host_cap = cap;
                let __uprobe = std::env::var_os("AAIE_UPLOAD_PROBE").is_some();
                if __uprobe { eprintln!("uploadprobe: len={} bytes={} dst={:p} host={:p} pinned={}", ids.len(), bytes, dst, sb.ids_host, sb.ids_pinned); }
                std::ptr::copy_nonoverlapping(ids.as_ptr(), sb.ids_host as *mut u32, ids.len());
                // The staging buffer is reused across sequences while the stream keeps
                // running ahead; overwriting it before the previous async copy executed reads
                // the NEXT sequence's ids into the last step (loss 4.7055 on step 0). Sync
                // the stream here: one wait per sequence, hidden under its own kernels.
                let __syncst = hipStreamSynchronize(rt.stream);
                if __uprobe { eprintln!("uploadprobe: syncst={}", __syncst as i32); }
                if hipMemcpyAsync(dst, sb.ids_host as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE, rt.stream) != HIP_SUCCESS {
                    if __uprobe { eprintln!("uploadprobe: memcpyasync failed"); }
                    return None;
                }
                add(S_H2D_BYTES, bytes as u64);
            }
            return Some(dst as HipDevicePtr);
        }
        // Forced-sync / no-stream fallback: one blocking copy, same bytes, same order.
        let t = Instant::now();
        let ok = if bytes == 0 {
            true
        } else {
            hipMemcpy(dst, ids.as_ptr() as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE) == HIP_SUCCESS
        };
        add(S_H2D_NS, t.elapsed().as_nanos() as u64);
        add(S_H2D_BYTES, bytes as u64);
        if !ok {
            return None;
        }
        Some(dst as HipDevicePtr)
    }
}

/// Enqueue the embedding gather: `x[t] = embed[ids[t]]` reading latents `p` at flat offset
/// `embed_off`. No sync.
pub fn step_embed_gather(ids_dev: HipDevicePtr, x_out: HipDevicePtr, embed_off: i64, tokens: usize, dim: usize, vocab: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    let p_embed = opt_p_ptr(embed_off);
    if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() && tokens >= 8192 { eprintln!("gather-args embed={p_embed:p} ids={ids_dev:p} x={x_out:p} tokens={tokens} dim={dim} vocab={vocab} embed_off={embed_off}"); }
    if std::env::var_os("AAIE_PTRATTR_PROBE").is_some() && tokens >= 8192 {
        // hipPointerAttributes_t layout for the installed SDK (hip_runtime_api.h):
        //   int device; void* devicePointer; void* hostPointer; int isManaged; int isPersisting;
        //   ... allocationFlags/size fields differ across versions, so print raw words and
        //   decode only the stable prefix (device, devicePointer, hostPointer).
        for (label, ptr) in [("embed", p_embed), ("ids", ids_dev), ("x", x_out)] {
            let mut buf = [0usize; 16];
            let st = unsafe { hipPointerGetAttributes(buf.as_mut_ptr() as *mut c_void, ptr as *const c_void) };
            let dev = buf[0] as i32;
            let devp = buf[1];
            let hostp = buf[2];
            eprintln!("ptrattr {label}={ptr:p} st={} dev={dev} devp={devp:#x} hostp={hostp:#x} w3={:#x} w4={:#x} w5={:#x} w6={:#x}", st as i32, buf[3], buf[4], buf[5], buf[6]);
        }
    }
    if std::env::var_os("AAIE_IDS_PROBE").is_some() && tokens >= 8192 {
        let mut host = vec![0i32; tokens];
        let st = unsafe { hipMemcpy(host.as_mut_ptr() as *mut c_void, ids_dev as *const c_void, tokens * 4, 2) };
        if st == HIP_SUCCESS {
            let mut mn = i32::MAX; let mut mx = i32::MIN; let mut neg = 0usize; let mut oob = 0usize;
            for &v in &host { mn = mn.min(v); mx = mx.max(v); if v < 0 { neg += 1; } if v < 0 || v as usize >= vocab { oob += 1; } }
            eprintln!("idsprobe first8={:?} min={} max={} neg={} oob={} vocab={}", &host[..8.min(tokens)], mn, mx, neg, oob, vocab);
        } else {
            eprintln!("idsprobe: download st={}", st as i32);
        }
    }
    if std::env::var_os("AAIE_IDS_PROBE2").is_some() && tokens >= 8192 {
        // Sync first: the fused upload is async on the same stream; without a sync the
        // download races the copy. This probe runs after the caller synced, so the
        // blocking copy below sees stable ids.
        let _ = stream_sync();
        let mut host = vec![0i32; tokens];
        let st = unsafe { hipMemcpy(host.as_mut_ptr() as *mut c_void, ids_dev as *const c_void, tokens * 4, 2) };
        if st == HIP_SUCCESS {
            let mut mn = i32::MAX; let mut mx = i32::MIN; let mut oob = 0usize;
            for &v in &host { mn = mn.min(v); mx = mx.max(v); if v < 0 || v as usize >= vocab { oob += 1; } }
            eprintln!("idsprobe2 first8={:?} min={} max={} oob={} vocab={}", &host[..8.min(tokens)], mn, mx, oob, vocab);
        } else {
            eprintln!("idsprobe2: download st={}", st as i32);
        }
    }
    if p_embed.is_null() || ids_dev.is_null() || x_out.is_null() {
        return false;
    }
    unsafe {
        let mut a = p_embed;
        let mut b = ids_dev;
        let mut c = x_out;
        let mut t_i = tokens as c_int;
        let mut d_i = dim as c_int;
        let mut v_i = vocab as c_int;
        let mut args: [*mut c_void; 6] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_embed_gather, (tokens as u32, 1, 1), (dim.min(256).max(1) as u32, 1, 1), &mut args)
    }
}

/// Enqueue the embedding scatter-add: `eg[ids[t]] += dx[t]`, `eg` = flat grads at `eg_off`.
pub fn step_embed_scatter(dx_dev: HipDevicePtr, ids_dev: HipDevicePtr, eg_off: i64, tokens: usize, dim: usize, vocab: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    let p_eg = opt_grad_ptr(eg_off);
    if p_eg.is_null() || ids_dev.is_null() || dx_dev.is_null() {
        return false;
    }
    unsafe {
        let mut a = dx_dev;
        let mut b = ids_dev;
        let mut c = p_eg;
        let mut t_i = tokens as c_int;
        let mut d_i = dim as c_int;
        let mut v_i = vocab as c_int;
        let mut args: [*mut c_void; 6] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_embed_scatter, (tokens as u32, 1, 1), (dim.min(256).max(1) as u32, 1, 1), &mut args)
    }
}

/// Enqueue the final RMSNorm forward into the step buffer (`nf_z`/`nf_rms` kept for backward,
/// output `nf_x`). `w_dev` is the host-uploaded norm weight copy in the step buffer; the
/// caller uploads it once per step via [`step_upload_norm_w`].
pub fn step_final_norm_fwd(x_dev: HipDevicePtr, w_dev: HipDevicePtr, tokens: usize, dim: usize, eps: f32) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(mut sb) = rt.step_buf.lock() else { return false };
    unsafe {
        if !sb.prepare_seq(tokens, dim) || sb.dev.is_null() || x_dev.is_null() || w_dev.is_null() {
            return false;
        }
        let base = sb.dev as *mut u8;
        let mut p_x = x_dev;
        let mut p_w = w_dev;
        let mut p_out = base.add(sb.off_nf_x) as HipDevicePtr;
        let mut p_z = base.add(sb.off_nf_z) as HipDevicePtr;
        let mut p_rms = base.add(sb.off_nf_rms) as HipDevicePtr;
        let mut t_i = tokens as c_int;
        let mut d_i = dim as c_int;
        let mut eps_f = eps;
        let mut args: [*mut c_void; 8] = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_z as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps_f as *mut _ as *mut c_void,
        ];
if lds_rows_ok(dim) && !rt.st_rms_fwd_lds.is_null() { launch(rt, rt.st_rms_fwd_lds, (tokens as u32, 1, 1), (lds_block(dim), 1, 1), &mut args) } else { launch(rt, rt.st_rms_fwd, ((tokens.div_ceil(64)) as u32, 1, 1), (64, 1, 1), &mut args) }
    }
}

/// Device pointer of the final-norm output (`nf_x` segment).
pub fn step_norm_out_ptr() -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(sb) = rt.step_buf.lock() else { return std::ptr::null_mut() };
    if sb.dev.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { (sb.dev as *mut u8).add(sb.off_nf_x) as HipDevicePtr }
}

/// Enqueue the final RMSNorm backward: `dx` from `dy`, plus `dw` accumulated into the flat
/// grad buffer at `dw_off`. No sync.
pub fn step_final_norm_bwd(dy_dev: HipDevicePtr, w_dev: HipDevicePtr, dx_out: HipDevicePtr, dw_off: i64, tokens: usize, dim: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    if dy_dev.is_null() || dx_out.is_null() {
        return false;
    }
    let p_dw = opt_grad_ptr(dw_off);
    if p_dw.is_null() {
        return false;
    }
    let Ok(sb) = rt.step_buf.lock() else { return false };
    unsafe {
        let base = sb.dev as *mut u8;
        let mut p_dy = dy_dev;
        let mut p_z = base.add(sb.off_nf_z) as HipDevicePtr;
        let mut p_rms = base.add(sb.off_nf_rms) as HipDevicePtr;
        let mut p_w = w_dev;
        let mut p_dx = dx_out;
        let mut t_i = tokens as c_int;
        let mut d_i = dim as c_int;
        let mut args: [*mut c_void; 7] = [
            &mut p_dy as *mut _ as *mut c_void,
            &mut p_z as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_dx as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
let lds_bk = if lds_rows_ok(dim) && !rt.st_rms_bwd_dx_lds.is_null() { Some(lds_block(dim)) } else { None };
        let bk_ok = match lds_bk { Some(lb) => launch(rt, rt.st_rms_bwd_dx_lds, (tokens as u32, 1, 1), (lb, 1, 1), &mut args), None => launch(rt, rt.st_rms_bwd_dx, ((tokens.div_ceil(64)) as u32, 1, 1), (64, 1, 1), &mut args) };
        if !bk_ok {
            return false;
        }
        // dw accumulate (ascending token order, in-place add on the flat grad).
        let mut p_dw2 = p_dw;
        let mut args2: [*mut c_void; 5] = [
            &mut p_dy as *mut _ as *mut c_void,
            &mut p_z as *mut _ as *mut c_void,
            &mut p_dw2 as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_rms_bwd_dw, ((dim.div_ceil(64)) as u32, 1, 1), (64, 1, 1), &mut args2)
    }
}

/// Upload the final-norm weights into the step buffer once per step; returns the pointer.
pub fn step_upload_norm_w(w: &[f32]) -> Option<HipDevicePtr> {
    let rt = runtime()?;
    let mut sb = rt.step_buf.lock().ok()?;
    unsafe {
        if !sb.prepare_seq(1, w.len()) {
            return None;
        }
        if hipMemcpy(
            (sb.dev as *mut u8).add(sb.off_nf_w) as *mut c_void,
            w.as_ptr() as *const c_void,
            w.len() * 4,
            HIP_MEMCPY_HOST_TO_DEVICE,
        ) != HIP_SUCCESS
        {
            return None;
        }
        Some((sb.dev as *mut u8).add(sb.off_nf_w) as HipDevicePtr)
    }
}

/// Enqueue the whole clip chain over the flat grad buffer: partial sums of squares →
/// reduce → factor → scale. `max_norm <= 0` means "no clip" (skip, well-defined).
/// No sync: the caller synchronizes at step end (the factor is only read on the device).
pub fn step_clip_enqueue(max_norm: f32) -> bool {
    let Some(rt) = runtime() else { return false };
    if max_norm <= 0.0 || !max_norm.is_finite() {
        return true;
    }
    let (n, p_g) = {
        let Ok(st) = rt.opt_state.lock() else { return false };
        if !st.seeded || st.n == 0 {
            return false;
        }
        (st.n, st.dev_g)
    };
    let Ok(mut sb) = rt.step_buf.lock() else { return false };
    unsafe {
        if !sb.prepare_seq(1, 1) || sb.dev.is_null() {
            return false;
        }
        let base = sb.dev as *mut u8;
        let mut p_part = base.add(sb.off_partials) as HipDevicePtr;
        let mut p_tot = base.add(sb.off_total) as HipDevicePtr;
        let mut p_fac = base.add(sb.off_factor) as HipDevicePtr;
        let mut p_g2 = p_g;
        let n_l = n as i64;
        let grid: i64 = (((n_l + 65535) / 65536).min(256)) as i64;
        let chunk = (n_l + grid - 1) / grid.max(1);
        let mut g_i = grid as c_int;
        let mut ch_l = chunk;
        let mut nn = n_l;
        // partials: grid workgroups of 256
        let mut args: [*mut c_void; 4] = [
            &mut p_g2 as *mut _ as *mut c_void,
            &mut p_part as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut ch_l as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.st_partial_sq, (grid as u32, 1, 1), (256, 1, 1), &mut args) {
            return false;
        }
        // reduce partials -> total (one workgroup reads <=256 floats)
        let mut args2: [*mut c_void; 4] = [
            &mut p_part as *mut _ as *mut c_void,
            &mut p_tot as *mut _ as *mut c_void,
            &mut g_i as *mut _ as *mut c_void,
            &mut ch_l as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.st_partial_sq, (1, 1, 1), (256, 1, 1), &mut args2) {
            return false;
        }
        // factor = ...
        let mut mx = max_norm;
        let mut args3: [*mut c_void; 3] = [
            &mut p_tot as *mut _ as *mut c_void,
            &mut p_fac as *mut _ as *mut c_void,
            &mut mx as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.st_clip_factor, (1, 1, 1), (1, 1, 1), &mut args3) {
            return false;
        }
        // scale grads by factor: factor is device-resident; copy scalar via a tiny kernel
        // trick is not available, so multiply with the device factor pointer.
        let mut p_g3 = p_g;
        let mut p_fac2 = p_fac;
        let mut nn2 = n_l;
        let mut args4: [*mut c_void; 3] = [
            &mut p_g3 as *mut _ as *mut c_void,
            &mut p_fac2 as *mut _ as *mut c_void,
            &mut nn2 as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_scale_ptr, (((n_l + 255) / 256) as u32, 1, 1), (256, 1, 1), &mut args4)
    }
}
