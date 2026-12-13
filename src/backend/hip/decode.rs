// split from hip.rs
use super::*;
use super::block::{BlockWeights, block_layout, lds_block, lds_rows_ok};
use super::gemm::{gemm_locked};
use super::init::{Runtime, runtime};
use super::launch::{launch, wmma_block_launch};
use super::runtime::{S_CALLS, S_D2H_BYTES, S_D2H_NS, add, align_up, get};
use super::sync::{StageTimer, stream_sync};
pub(crate) fn decode_block_codes(
    rt: &Runtime,
    codes: &[u8],
    rows: usize,
    cols: usize,
    scale_bits: u32,
) -> Option<HipDevicePtr> {
    let key = (codes.as_ptr() as usize, codes.len(), rows, cols, scale_bits);
    let mut cache = rt.decode_cache_blk.lock().ok()?;
    if let Some(&off) = cache.map.get(&key) {
        return Some(unsafe { (cache.dev as *mut u8).add(off) as HipDevicePtr });
    }
    let need = cache.end + align_up(codes.len().max(1));
    if cache.cap < need {
        let want = need.max(8 << 20);
        let mut ptr: HipDevicePtr = std::ptr::null_mut();
        if unsafe { hipMalloc(&mut ptr, want) } != HIP_SUCCESS || ptr.is_null() {
            return None;
        }
        if cache.end > 0 && !cache.dev.is_null() {
            // HIP_MEMCPY_DEVICE_TO_DEVICE = 3.
            if unsafe { hipMemcpy(ptr, cache.dev, cache.end, 3) } != HIP_SUCCESS {
                unsafe { hipFree(ptr) };
                return None;
            }
        }
        if !cache.dev.is_null() {
            unsafe { hipFree(cache.dev) };
        }
        cache.dev = ptr;
        cache.cap = want;
    }
    let off = cache.end;
    let dst = unsafe { (cache.dev as *mut u8).add(off) as HipDevicePtr };
    if unsafe { hipMemcpy(dst, codes.as_ptr() as *const c_void, codes.len(), HIP_MEMCPY_HOST_TO_DEVICE) } != HIP_SUCCESS {
        return None;
    }
    cache.map.insert(key, off);
    cache.end = off + align_up(codes.len().max(1));
    cache.grow_pad = 0;
    Some(dst)
}

/// Drop every slot's ring history so the next GPU decode step reseeds from the host history.
/// Called on sequence reset / state restore. Dense weights stay staged (they are frozen).
/// True when the slot's ring history is already seeded on the device. Callers skip the
/// host-side history copy (a full window alloc per token) in that case.
pub fn is_decode_seeded(slot_idx: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(blocks) = rt.blocks.lock() else { return false };
    blocks.slots.get(slot_idx).map(|s| s.decode_seeded).unwrap_or(false)
}

pub fn invalidate_decode() {
    let Some(rt) = runtime() else { return };
    if let Ok(mut blocks) = rt.blocks.lock() {
        for slot in blocks.slots.iter_mut() {
            slot.decode_seeded = false;
            slot.decode_step = 0;
        }
    }
}

/// One block forward for a single token. `dev_in` (previous block's `out` segment) replaces the
/// host input upload. `hist_host` (the mixer's CPU history, `window * dim` floats) is needed
/// only for the seeding call. Returns the device pointer of this block's `out` segment.
#[allow(clippy::too_many_arguments)]
/// `AAIE_DECODE_DEBUG` read once per process (the decode hot path must not stat the
/// environment on every launch).
pub(crate) fn decode_debug() -> bool {
    static DBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DBG.get_or_init(|| std::env::var_os("AAIE_DECODE_DEBUG").is_some())
}

pub fn try_block_forward_step(
    slot_idx: usize,
    x_row: &[f32],
    dev_in: Option<HipDevicePtr>,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
    window: usize,
    hist_host: Option<&[f32]>,
) -> Option<HipDevicePtr> {
    let dbg = decode_debug();
    if dbg { eprintln!("step: enter slot={slot_idx} window={window} d_ff={d_ff} xlen={}", x_row.len()); }
    let rt = runtime()?;
    if !rt.blk.present() || rt.blk.mixer_step.is_null() || window == 0 || d_ff == 0 {
        if dbg { eprintln!("step: blk.present={} mixer_step_null={} window={window} d_ff={d_ff}", rt.blk.present(), rt.blk.mixer_step.is_null()); }
        return None;
    }
    let taps = offs.len();
    let max_off = offs.iter().copied().max().unwrap_or(0) as usize;
    if max_off > window {
        if dbg { eprintln!("step: max_off {max_off} > window {window}"); }
        return None;
    }
    let dim = w.n1_w.len();
    if dim == 0 || x_row.len() != dim {
        if dbg { eprintln!("step: dim {dim} x_row {} ", x_row.len()); }
        return None;
    }
    // Codes go to the resident decode cache before any launch of this block.
    let up_codes_dev = match decode_block_codes(rt, w.up_codes, d_ff, dim, w.up_scale.to_bits()) { Some(v) => v, None => { if dbg { eprintln!("step: up codes None slot={slot_idx}"); } return None; } };
    let down_codes_dev = match decode_block_codes(rt, w.down_codes, dim, d_ff, w.down_scale.to_bits()) { Some(v) => v, None => { if dbg { eprintln!("step: down codes None slot={slot_idx}"); } return None; } };

    if dbg { eprintln!("step: past guards"); }
    let _ = dbg;
    let lay = block_layout(1, dim, d_ff, taps);
    let td_bytes = dim * 4;
    let hist_off = lay.dev_end;
    let hist_bytes = window * dim * 4;
    let need = (hist_off + align_up(hist_bytes)).max(lay.in_end + td_bytes);

    if dbg { eprintln!("step: past codes"); }
    let mut blocks = rt.blocks.lock().ok()?;
    // SAFETY: sizes come from checked shapes; the slot stays locked for staging, and every HIP
    // status is checked. Device pointers handed out (out segment) stay valid because slots only
    // grow and the allocation is never freed.
    unsafe {
        let slot = blocks.slot(slot_idx)?;
        let cap_before = slot.cap;
        // Decode stages dense weights [n1w..offs) and ring history at hist_off=dev_end.
        let host_need = (hist_off + align_up(hist_bytes)).max(lay.in_end + td_bytes);
        if !slot.prepare_capped(need, host_need) || !slot.pinned {
            if dbg { eprintln!("step: prepare fail/pinned=false slot={slot_idx}"); }
            return None;
        }
        if slot.cap != cap_before {
            // Buffer replaced: staged dense weights and ring history are gone.
            slot.decode_weights_ready = false;
            slot.decode_seeded = false;
            slot.decode_step = 0;
        }
        if dbg { eprintln!("step: past prepare"); }
        let async_mode = !rt.stream.is_null() && !rt.force_sync;
        if !async_mode {
            if dbg { eprintln!("step: not async stream_null={} force_sync={}", rt.stream.is_null(), rt.force_sync); }
            return None;
        }
        let base_h = slot.host;
        if dev_in.is_none() {
            std::ptr::copy_nonoverlapping(x_row.as_ptr() as *const u8, base_h.add(lay.in_x), td_bytes);
        }
        let stage_dense = !slot.decode_weights_ready;
        if stage_dense {
            std::ptr::copy_nonoverlapping(w.n1_w.as_ptr() as *const u8, base_h.add(lay.n1w), dim * 4);
            std::ptr::copy_nonoverlapping(w.gate_w.as_ptr() as *const u8, base_h.add(lay.gatew), dim * taps * 4);
            std::ptr::copy_nonoverlapping(w.val_w.as_ptr() as *const u8, base_h.add(lay.valw), dim * taps * 4);
            std::ptr::copy_nonoverlapping(w.gain.as_ptr() as *const u8, base_h.add(lay.gain), dim * 4);
            std::ptr::copy_nonoverlapping(w.n2_w.as_ptr() as *const u8, base_h.add(lay.n2w), dim * 4);
            std::ptr::copy_nonoverlapping(offs.as_ptr() as *const u8, base_h.add(lay.offs), taps * 4);
        }
        let stage_hist = !slot.decode_seeded;
        if stage_hist {
            let hist = match hist_host { Some(h) => h, None => { if dbg { eprintln!("step: hist_host None slot={slot_idx}"); } return None; } };
            if hist.len() != window * dim {
                if dbg { eprintln!("step: hist len {} != {} slot={slot_idx}", hist.len(), window * dim); }
                return None;
            }
            std::ptr::copy_nonoverlapping(hist.as_ptr() as *const u8, base_h.add(hist_off), hist_bytes);
        }
        // Uploads: dense+offs span (first call), ring history (seeding call), input row (host in).
        let dev = slot.dev as *mut u8;
        let mut ok = true;
        if stage_dense {
            ok &= hipMemcpyAsync(dev.add(lay.n1w) as *mut c_void, base_h.add(lay.n1w) as *const c_void, lay.offs + align_up(taps * 4) - lay.n1w, HIP_MEMCPY_HOST_TO_DEVICE, rt.stream) == HIP_SUCCESS;
        }
        if stage_hist {
            ok &= hipMemcpyAsync(dev.add(hist_off) as *mut c_void, base_h.add(hist_off) as *const c_void, hist_bytes, HIP_MEMCPY_HOST_TO_DEVICE, rt.stream) == HIP_SUCCESS;
            slot.decode_seeded = true;
            slot.decode_step = 0;
        }
        if dev_in.is_none() {
            ok &= hipMemcpyAsync(dev.add(lay.in_x) as *mut c_void, base_h.add(lay.in_x) as *const c_void, td_bytes, HIP_MEMCPY_HOST_TO_DEVICE, rt.stream) == HIP_SUCCESS;
        }
        if stage_dense {
            slot.decode_weights_ready = true;
        }
        if !ok {
            if dbg { eprintln!("step: upload fail slot={slot_idx}"); }
            return None;
        }
        if dbg { eprintln!("step: past uploads"); }
        let mut pos = (slot.decode_step % window) as c_int;
        slot.decode_step += 1;

        macro_rules! p {
            ($f:ident) => {
                dev.add(lay.$f) as HipDevicePtr
            };
        }
        let (mut p_in, mut p_n1w, mut p_gatew, mut p_valw, mut p_gain, mut p_n2w) =
            (p!(in_x), p!(n1w), p!(gatew), p!(valw), p!(gain), p!(n2w));
        if let Some(d) = dev_in {
            p_in = d;
        }
        let (mut p_a, mut p_z1, mut p_rms1, mut p_mz, mut p_v, mut p_gate, mut p_had, mut p_m, mut p_h1) =
            (p!(a), p!(z1), p!(rms1), p!(mz), p!(v), p!(gate), p!(had), p!(m), p!(h1));
        let (mut p_n2out, mut p_z2, mut p_rms2, mut p_acts_up, mut p_scales_up, mut p_hup, mut p_gact) =
            (p!(n2out), p!(z2), p!(rms2), p!(acts_up), p!(scales_up), p!(hup), p!(gact));
        let (mut p_acts_down, mut p_scales_down, mut p_fout, mut p_out) =
            (p!(acts_down), p!(scales_down), p!(fout), p!(out));
        let mut p_upc = up_codes_dev;
        let mut p_downc = down_codes_dev;
        let mut p_offs = p!(offs);
        let mut p_hist = dev.add(hist_off) as HipDevicePtr;
        let mut p_up_scale: HipDevicePtr = std::ptr::null_mut();
        let mut p_down_scale: HipDevicePtr = std::ptr::null_mut();
        let blk = &rt.blk;
        let mut t_i = 1 as c_int;
        let mut d_i = dim as c_int;
        let mut f_i = d_ff as c_int;
        let mut k_i = taps as c_int;
        let mut w_i = window as c_int;
        let mut eps_f = w.eps;
        let mut scale_f = 1.0f32 / (dim as f32).sqrt();
        let mut up_gamma = w.up_scale;
        let mut down_gamma = w.down_scale;
        let mut n_td = dim as i64;
        let mut n_tf = d_ff as i64;
        let grid256 = |n: usize| ((n.div_ceil(256)) as u32, 1u32, 1u32);

        if dbg { eprintln!("step: at launches"); }
        let mut st = StageTimer::new();
        // Front fusion: norm1 + ring mixer + FWHT*gain + add + norm2 in ONE launch.
        let used_front = !blk.front_step.is_null()
            && dim.is_power_of_two()
            && dim <= 1024;
        if used_front {
            let mut args: [*mut c_void; 15] = [
                &mut p_in as *mut _ as *mut c_void,
                &mut p_n1w as *mut _ as *mut c_void,
                &mut p_n2w as *mut _ as *mut c_void,
                &mut p_hist as *mut _ as *mut c_void,
                &mut p_gatew as *mut _ as *mut c_void,
                &mut p_valw as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_gain as *mut _ as *mut c_void,
                &mut p_n2out as *mut _ as *mut c_void,
                &mut p_h1 as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.front_step, (1, 1, 1), (256, 1, 1), &mut args) {
                if dbg { eprintln!("launch fail: blk.front_step"); }
                return None;
            }
        } else {

        // Mega path: whole block in ONE launch when shapes fit the shared buffers.
        if false && !blk.step_mega.is_null()
            && dim.is_power_of_two()
            && dim <= 1024
            && d_ff <= 2048
        {
            let mut args: [*mut c_void; 19] = [
                &mut p_in as *mut _ as *mut c_void,
                &mut p_n1w as *mut _ as *mut c_void,
                &mut p_n2w as *mut _ as *mut c_void,
                &mut p_hist as *mut _ as *mut c_void,
                &mut p_gatew as *mut _ as *mut c_void,
                &mut p_valw as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_gain as *mut _ as *mut c_void,
                &mut p_upc as *mut _ as *mut c_void,
                &mut p_downc as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut up_gamma as *mut _ as *mut c_void,
                &mut down_gamma as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.step_mega, (1, 1, 1), (256, 1, 1), &mut args) {
                if dbg { eprintln!("launch fail: blk.step_mega"); }
                return None;
            }
            add(S_CALLS, 1);
            return Some(p_out);
        }
        // 1. norm1: x -> a
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_in as *mut _ as *mut c_void,
                &mut p_n1w as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_z1 as *mut _ as *mut c_void,
                &mut p_rms1 as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            if lds_rows_ok(dim) && !blk.rms_fwd_lds.is_null() {
                let lb = lds_block(dim);
                if !launch(rt, blk.rms_fwd_lds, (1, 1, 1), (lb, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.rms_fwd_lds"); } return None; }
            } else if !launch(rt, blk.rms_fwd, (1, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        // 2. mixer step: ring history + current row -> mz, v, gate, p (into had); publishes a_cur
        {
            let mut args: [*mut c_void; 13] = [
                &mut p_hist as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_gatew as *mut _ as *mut c_void,
                &mut p_valw as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_mz as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_gate as *mut _ as *mut c_void,
                &mut p_had as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut w_i as *mut _ as *mut c_void,
                &mut pos as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.mixer_step, grid256(dim), (256, 1, 1), &mut args) {
                if dbg { eprintln!("launch fail: blk.mixer_step multiline"); }
                return None;
            }
        }
        // 3. had = scale * H(p); m = had * gain
        {
            let mut args: [*mut c_void; 6] = [
                &mut p_had as *mut _ as *mut c_void,
                &mut p_gain as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut scale_f as *mut _ as *mut c_void,
            ];
            if lds_rows_ok(dim) && !blk.fwht_gain_lds.is_null() {
                let lb = lds_block(dim);
                if !launch(rt, blk.fwht_gain_lds, (1, 1, 1), (lb, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.fwht_gain_lds"); } return None; }
            } else if !launch(rt, blk.fwht_gain, (1, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        // 4. h1 = x + m
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_in as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_h1 as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.add2, grid256(dim), (256, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.add2"); } return None; }
        }
        // 5. norm2: h1 -> n2out
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_h1 as *mut _ as *mut c_void,
                &mut p_n2w as *mut _ as *mut c_void,
                &mut p_n2out as *mut _ as *mut c_void,
                &mut p_z2 as *mut _ as *mut c_void,
                &mut p_rms2 as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            if lds_rows_ok(dim) && !blk.rms_fwd_lds.is_null() {
                let lb = lds_block(dim);
                if !launch(rt, blk.rms_fwd_lds, (1, 1, 1), (lb, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.rms_fwd_lds"); } return None; }
            } else if !launch(rt, blk.rms_fwd, (1, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        }
        if let Some(t) = &mut st { t.mark0("after_front_q_up"); }
        // 6. quantize n2out -> acts_up
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_n2out as *mut _ as *mut c_void,
                &mut p_acts_up as *mut _ as *mut c_void,
                &mut p_scales_up as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.quantize, (1, 1, 1), (64, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.quantize"); } return None; }
        }
        // 7. up GEMM -> hup (warp-per-row GEMV when available)
        if !blk.gemv1.is_null() && dim <= 4096 {
            let mut args: [*mut c_void; 7] = [
                &mut p_acts_up as *mut _ as *mut c_void,
                &mut p_upc as *mut _ as *mut c_void,
                &mut p_scales_up as *mut _ as *mut c_void,
                &mut p_hup as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut up_gamma as *mut _ as *mut c_void,
            ];
            let grid = ((d_ff.div_ceil(8)) as u32, 1, 1);
            if !launch(rt, blk.gemv1, grid, (256, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.gemv1 up"); } return None; }
        } else {
        // 7. up GEMM -> hup (scalar kernel: one token never fits the WMMA tile)
        {
            let mut args: [*mut c_void; 9] = [
                &mut p_acts_up as *mut _ as *mut c_void,
                &mut p_upc as *mut _ as *mut c_void,
                &mut p_scales_up as *mut _ as *mut c_void,
                &mut p_hup as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut up_gamma as *mut _ as *mut c_void,
                &mut p_up_scale as *mut _ as *mut c_void,
            ];
            let (f, grid, block) = wmma_block_launch(rt, blk.gemm, blk.gemm_wmma, 1, d_ff, dim);
            if !launch(rt, f, grid, block, &mut args) { if dbg { eprintln!("launch fail: gemm-or-wmma (f)"); } return None; }
        }
        }
        if let Some(t) = &mut st { t.mark0("after_up"); }
        // 8+9. silu + quantize fused (one launch when available)
        if !blk.silu_quantize.is_null() && d_ff <= 256 * 64 {
            let mut args: [*mut c_void; 4] = [
                &mut p_hup as *mut _ as *mut c_void,
                &mut p_acts_down as *mut _ as *mut c_void,
                &mut p_scales_down as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.silu_quantize, (1, 1, 1), (256, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.silu_quantize"); } return None; }
        } else {
        // 8. gact = silu(hup)
        {
            let mut args: [*mut c_void; 3] = [
                &mut p_hup as *mut _ as *mut c_void,
                &mut p_gact as *mut _ as *mut c_void,
                &mut n_tf as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.silu, grid256(d_ff), (256, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.silu"); } return None; }
        }
        // 9. quantize gact -> acts_down
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_gact as *mut _ as *mut c_void,
                &mut p_acts_down as *mut _ as *mut c_void,
                &mut p_scales_down as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.quantize, (1, 1, 1), (64, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.quantize"); } return None; }
        }
        }
        // 10. down GEMM -> fout (warp-per-row GEMV when available)
        if !blk.gemv1.is_null() && d_ff <= 4096 {
            let mut args: [*mut c_void; 7] = [
                &mut p_acts_down as *mut _ as *mut c_void,
                &mut p_downc as *mut _ as *mut c_void,
                &mut p_scales_down as *mut _ as *mut c_void,
                &mut p_fout as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
                &mut down_gamma as *mut _ as *mut c_void,
            ];
            let grid = ((dim.div_ceil(8)) as u32, 1, 1);
            if !launch(rt, blk.gemv1, grid, (256, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.gemv1 down"); } return None; }
        } else {
        // 10. down GEMM -> fout
        {
            let mut args: [*mut c_void; 9] = [
                &mut p_acts_down as *mut _ as *mut c_void,
                &mut p_downc as *mut _ as *mut c_void,
                &mut p_scales_down as *mut _ as *mut c_void,
                &mut p_fout as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
                &mut down_gamma as *mut _ as *mut c_void,
                &mut p_down_scale as *mut _ as *mut c_void,
            ];
            let (f, grid, block) = wmma_block_launch(rt, blk.gemm, blk.gemm_wmma, 1, dim, d_ff);
            if !launch(rt, f, grid, block, &mut args) { if dbg { eprintln!("launch fail: gemm-or-wmma (f)"); } return None; }
        }
        }
        if let Some(t) = &mut st { t.mark0("after_down"); }
        // 11. out = h1 + fout
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_h1 as *mut _ as *mut c_void,
                &mut p_fout as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.add2, grid256(dim), (256, 1, 1), &mut args) { if dbg { eprintln!("launch fail: blk.add2"); } return None; }
        }
        if let Some(t) = st { t.report(&format!("block{slot_idx}")); }
        add(S_CALLS, 1);
        Some(p_out)
    }
}

/// Copy one device row (a block output segment) into a host slice. Async on the shared stream:
/// pairs with `stream_sync`. Returns false on any HIP error.
pub fn copy_row_to_host(dev: HipDevicePtr, dst: &mut [f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    if dev.is_null() || dst.is_empty() {
        return false;
    }
    let bytes = dst.len() * 4;
    // SAFETY: caller passes the device segment of exactly this block output row; dst is sized by
    // the caller to dim floats. The copy is ordered after all prior stream work.
    unsafe {
        let t = Instant::now();
        let ok = if rt.stream.is_null() {
            hipMemcpy(dst.as_mut_ptr() as *mut c_void, dev, bytes, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS
        } else {
            hipMemcpyAsync(dst.as_mut_ptr() as *mut c_void, dev, bytes, HIP_MEMCPY_DEVICE_TO_HOST, rt.stream) == HIP_SUCCESS
        };
        add(S_D2H_NS, t.elapsed().as_nanos() as u64);
        add(S_D2H_BYTES, bytes as u64);
        ok
    }
}

/// Decode head for one token: final RMSNorm (device kernel) + quantize + logits GEMM on the
/// shared stream, reading the last block's device row `dev_x` (no download of the row) and the
/// resident head codes; only the logits row [rows] is downloaded, one stream sync at the end.
/// Returns the logits tensor [1, rows]. `None` -> caller uses the CPU/gemm path.
///
/// Buffer layout (head buffer, 4-byte aligned segments):
/// [x | xn | normw | rms | acts | scales | logits | codes] in the head buffer.
pub fn try_decode_head_logits(
    dev_x: HipDevicePtr,
    norm_w: &[f32],
    eps: f32,
    codes: &[u8],
    rows: usize,
    cols: usize,
    gamma: f32,
) -> Option<crate::Tensor> {
    let rt = runtime()?;
    if dev_x.is_null() || rt.stream.is_null() || rt.force_sync || !rt.blk.present() {
        return None;
    }
    if rt.h_logits.is_null() || rt.h_quantize.is_null() {
        return None;
    }
    let f = |n: usize| align_up(n * 4);
    let off_x = 0usize;
    let off_xn = off_x + f(cols);
    let off_normw = off_xn + f(cols);
    let off_rms = off_normw + f(cols);
    let off_acts = align_up(off_rms + 4);
    let off_scales = off_acts + align_up(cols);
    let off_logits = align_up(off_scales + 4);
    let codes_off = align_up(off_logits + rows * 4);
    let codes_bytes = codes.len();
    let need = codes_off + align_up(codes_bytes.max(1));

    let mut buf = rt.head.lock().ok()?;
    // SAFETY: sizes come from checked shapes; the buffer stays locked for staging; every HIP
    // status is checked. The codes segment is re-seeded when the key changes or after a grow.
    unsafe {
        let cap_before = buf.cap;
        if !buf.prepare(need) || !buf.pinned {
            return None;
        }
        if buf.cap != cap_before {
            buf.decode_codes_ready = false;
        }
        let base_h = buf.host;
        let base_d = buf.dev as *mut u8;
        let key = (codes.as_ptr() as usize, codes.len(), rows, cols, gamma.to_bits());
        let need_codes = !buf.decode_codes_ready || buf.decode_codes_key != key || buf.decode_codes_off != codes_off;
        let mut ok = true;
        if need_codes {
            std::ptr::copy_nonoverlapping(codes.as_ptr(), base_h.add(codes_off), codes_bytes);
            ok &= hipMemcpyAsync(
                base_d.add(codes_off) as *mut c_void,
                base_h.add(codes_off) as *const c_void,
                codes_bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
                rt.stream,
            ) == HIP_SUCCESS;
            buf.decode_codes_ready = true;
            buf.decode_codes_key = key;
            buf.decode_codes_off = codes_off;
        }
        std::ptr::copy_nonoverlapping(norm_w.as_ptr() as *const u8, base_h.add(off_normw), norm_w.len() * 4);
        ok &= hipMemcpyAsync(
            base_d.add(off_normw) as *mut c_void,
            base_h.add(off_normw) as *const c_void,
            norm_w.len() * 4,
            HIP_MEMCPY_HOST_TO_DEVICE,
            rt.stream,
        ) == HIP_SUCCESS;
        ok &= hipMemcpyAsync(
            base_d.add(off_x) as *mut c_void,
            dev_x,
            cols * 4,
            3, // HIP_MEMCPY_DEVICE_TO_DEVICE
            rt.stream,
        ) == HIP_SUCCESS;
        if !ok {
            return None;
        }
        let (mut p_x, mut p_xn, mut p_nw, mut p_rms, mut p_acts, mut p_scales, mut p_logits, mut p_codes) = (
            base_d.add(off_x) as HipDevicePtr,
            base_d.add(off_xn) as HipDevicePtr,
            base_d.add(off_normw) as HipDevicePtr,
            base_d.add(off_rms) as HipDevicePtr,
            base_d.add(off_acts) as HipDevicePtr,
            base_d.add(off_scales) as HipDevicePtr,
            base_d.add(off_logits) as HipDevicePtr,
            base_d.add(codes_off) as HipDevicePtr,
        );
        let mut t_i = 1 as c_int;
        let mut d_i = cols as c_int;
        let mut r_i = rows as c_int;
        let mut eps_f = eps;
        // 1+2. final norm + quantize in ONE launch when available (x -> acts directly).
        let used_hnq = !rt.h_norm_quantize.is_null() && cols <= 2048;
        if used_hnq {
            let mut args: [*mut c_void; 6] = [
                &mut p_x as *mut _ as *mut c_void,
                &mut p_nw as *mut _ as *mut c_void,
                &mut p_acts as *mut _ as *mut c_void,
                &mut p_scales as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.h_norm_quantize, (1, 1, 1), (256, 1, 1), &mut args) {
                return None;
            }
        } else {
        // 1. final norm: x -> xn (z scratch reuses rms slot row: rms kernel writes z [tokens,dim];
        //    give it the xn-adjacent... z needs dim floats: use codes segment? No. Use p_xn as out
        //    and the acts segment as z scratch (dim bytes only - too small). Correct: z = logits
        //    segment is rows floats (8192 >= 512) but logits not yet computed - safe scratch.
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_x as *mut _ as *mut c_void,
                &mut p_nw as *mut _ as *mut c_void,
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_logits as *mut _ as *mut c_void,
                &mut p_rms as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            if lds_rows_ok(cols) && !rt.blk.rms_fwd_lds.is_null() {
                let lb = lds_block(cols);
                if !launch(rt, rt.blk.rms_fwd_lds, (1, 1, 1), (lb, 1, 1), &mut args) {
                    return None;
                }
            } else if !launch(rt, rt.blk.rms_fwd, (1, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        // 2. quantize xn -> acts, scales
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_acts as *mut _ as *mut c_void,
                &mut p_scales as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.h_quantize, (1, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        }
        // 3. logits GEMM (scalar kernel: tokens=1 never fits the WMMA tile)
        {
            let mut gamma_v = gamma;
            let mut gamma_dev: HipDevicePtr = std::ptr::null_mut();
            let mut args: [*mut c_void; 9] = [
                &mut p_acts as *mut _ as *mut c_void,
                &mut p_codes as *mut _ as *mut c_void,
                &mut p_scales as *mut _ as *mut c_void,
                &mut p_logits as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut gamma_v as *mut _ as *mut c_void,
                &mut gamma_dev as *mut _ as *mut c_void,
            ];
            let dots = rows;
            let grid = (dots.div_ceil(256) as u32, 1, 1);
            if !launch(rt, rt.h_logits, grid, (256, 1, 1), &mut args) {
                return None;
            }
        }
        let mut out = crate::Tensor::zeros(vec![1, rows]);
        // Download into pinned host region, sync, copy out (same pattern as gemm_locked).
        let dl_off = need;
        ok = hipMemcpyAsync(
            base_h.add(dl_off) as *mut c_void,
            p_logits,
            rows * 4,
            HIP_MEMCPY_DEVICE_TO_HOST,
            rt.stream,
        ) == HIP_SUCCESS;
        if !ok {
            return None;
        }
        if hipStreamSynchronize(rt.stream) != HIP_SUCCESS {
            return None;
        }
        std::ptr::copy_nonoverlapping(base_h.add(dl_off) as *const u8, out.data.as_mut_ptr() as *mut u8, rows * 4);
        add(S_CALLS, 1);
        Some(out)
    }
}
