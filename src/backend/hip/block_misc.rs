// split from hip.rs
use super::*;
use super::block::{block_layout};
use super::init::{runtime};
use super::opt::{opt_step_range_defer};
use super::runtime::{add, get, grow_dev, grow_pinned};
pub fn block_prepare_slot(slot_idx: usize, tokens: usize, dim: usize, d_ff: usize, taps: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    let lay = block_layout(tokens, dim, d_ff, taps);
    let td_bytes = tokens * dim * 4;
    let need = lay.dev_end.max(lay.in_end + td_bytes);
    let Ok(mut blocks) = rt.blocks.lock() else { return false };
    unsafe {
        let Some(slot) = blocks.slot(slot_idx) else { return false };
        // Sync BEFORE growing: grow_dev/grow_pinned free the old device+pinned buffers.
        // Freeing pinned host memory while an async H2D copy from it is still queued is a
        // DMA use-after-free that poisons the context (hip=719 on the next allocation);
        // the sync used to sit after prepare, too late. Sync only when actually growing.
        let grew = slot.cap < need || (slot.pinned && slot.cap_host < lay.in_end + td_bytes);
        if grew {
            let _ = hipStreamSynchronize(rt.stream);
        }
        // Fused path never stages through slot.host (embed gather writes device-side), so
        // pinned guest stays at the input extent instead of the full device layout.
        let r = slot.prepare_capped(need, lay.in_end + td_bytes);
        if std::env::var_os("AAIE_SLOTPROBE").is_some() {
            let mut hp: *mut c_void = std::ptr::null_mut();
            let st1 = hipHostMalloc(&mut hp, 32768, 0);
            let st1f = if hp.is_null() { -1 } else { hipFreeHost(hp) as i32 };
            let mut dp: HipDevicePtr = std::ptr::null_mut();
            let st2 = hipMalloc(&mut dp, 32768);
            let st2f = if dp.is_null() { -1 } else { hipFree(dp) as i32 };
            let (mut fr, mut tot) = (0usize, 0usize);
            let st3 = hipMemGetInfo(&mut fr, &mut tot);
            let st4 = hipStreamSynchronize(rt.stream);
            eprintln!("slotprobe slot={} prepare_ok={} hostmalloc={} hostfree={} devmalloc={} devfree={} meminfo={} free_mb={} sync={}", slot_idx, r, st1 as i32, st1f, st2 as i32, st2f, st3 as i32, fr / 1048576, st4 as i32);
        }
        r
    }
}

pub fn block_seg_ptr(slot_idx: usize, tokens: usize, dim: usize, d_ff: usize, taps: usize, seg: &str) -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(blocks) = rt.blocks.lock() else { return std::ptr::null_mut() };
    let Some(slot) = blocks.slots.get(slot_idx) else { return std::ptr::null_mut() };
    if slot.dev.is_null() {
        return std::ptr::null_mut();
    }
    let lay = block_layout(tokens, dim, d_ff, taps);
    let off = match seg {
        "out" => lay.out,
        "gdx" => lay.g_dx,
        "in_x" => lay.in_x,
        _ => return std::ptr::null_mut(),
    };
    unsafe { (slot.dev as *mut u8).add(off) as HipDevicePtr }
}



/// Debug: download n f32 from a device pointer and report meanabs/max/bad (syncs).
pub fn debug_dev_stats(p: HipDevicePtr, n: usize) -> Option<(f32,f32,usize)> {
    if p.is_null() || n==0 { return None; }
    let rt = runtime()?;
    unsafe { let _ = hipStreamSynchronize(rt.stream); }
    let mut v = vec![0f32; n];
    unsafe { if hipMemcpy(v.as_mut_ptr() as *mut c_void, p as *const c_void, n*4, 2) != HIP_SUCCESS { return None; } }
    let mut s=0f64; let mut mx=0f32; let mut bad=0usize;
    for &x in &v { if x.is_nan()||x.is_infinite() {bad+=1;} else { s+=(x as f64).abs(); if x.abs()>mx {mx=x.abs();} } }
    Some((((s/n as f64) as f32), mx, bad))
}

/// Device pointer of first block slot's `a` segment etc. via names: a,z1,rms1,hd(mz?) use seg names a/z1/rms1/mz/v/gate/had/m/h1/n2out/z2/rms2/hup/gact/fout/out
pub fn block_seg_named(slot_idx: usize, tokens: usize, dim: usize, d_ff: usize, taps: usize, seg: &str) -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(blocks) = rt.blocks.lock() else { return std::ptr::null_mut() };
    let Some(slot) = blocks.slots.get(slot_idx) else { return std::ptr::null_mut() };
    if slot.dev.is_null() { return std::ptr::null_mut(); }
    let lay = block_layout(tokens, dim, d_ff, taps);
    let off = match seg {
        "in_x" => lay.in_x, "a" => lay.a, "z1" => lay.z1, "mz" => lay.mz, "v" => lay.v,
        "gate" => lay.gate, "had" => lay.had, "m" => lay.m, "h1" => lay.h1,
        "n2out" => lay.n2out, "z2" => lay.z2, "hup" => lay.hup, "out" => lay.out,
        "fout" => lay.fout, "gdx" => lay.g_dx, "rms1" => lay.rms1, "rms2" => lay.rms2,
        _ => return std::ptr::null_mut(),
    };
    unsafe { (slot.dev as *mut u8).add(off) as HipDevicePtr }
}

/// Per-parameter meanabs/max/nan count (debug; syncs).
pub fn opt_grad_stats_per() -> Vec<(usize, f32, f32, usize)> {
    let Some(rt) = runtime() else { return vec![] };
    let Ok(st) = rt.opt_state.lock() else { return vec![] };
    if !st.seeded { return vec![]; }
    let n = st.n;
    if n == 0 || st.dev_g.is_null() { return vec![]; }
    unsafe { let _ = hipStreamSynchronize(rt.stream); }
    let mut g = vec![0f32; n];
    unsafe { let _ = hipMemcpy(g.as_mut_ptr() as *mut c_void, st.dev_g as *const c_void, n*4, 2); }
    let mut out = Vec::new();
    for (pi, e) in st.layout.iter().enumerate() {
        let (s, e2) = (e.off, e.off + e.rows*e.cols);
        let mut sa = 0f64; let mut mx = 0f32; let mut bad = 0usize;
        for &v in &g[s..e2] { if v.is_nan() || v.is_infinite() { bad += 1; } else { sa += (v as f64).abs(); if v.abs()>mx {mx=v.abs();} } }
        let cnt = (e2-s) as f64;
        out.push((pi, if cnt>0.0 {(sa/cnt) as f32} else {0.0}, mx, bad));
    }
    out
}

/// Sum |g| and max|g| over the whole flat grad buffer (debug; syncs).
pub fn opt_grad_stats() -> Option<(f32, f32, usize)> {
    let rt = runtime()?;
    let st = rt.opt_state.lock().ok()?;
    if !st.seeded { return None; }
    let n = st.n;
    if n == 0 || st.dev_g.is_null() { return None; }
    let mut g = vec![0f32; n];
    unsafe {
        if hipMemcpy(g.as_mut_ptr() as *mut c_void, st.dev_g as *const c_void, n*4, 2) != HIP_SUCCESS { return None; }
    }
    let mut s = 0f64; let mut mx = 0f32;
    for &v in &g { s += (v as f64).abs(); if v.abs() > mx { mx = v.abs(); } }
    Some(((s / n as f64) as f32, mx, n))
}

/// Run the codes-only pack kernel now and wait (debug; the pack otherwise happens only
/// inside the optimizer step).
pub fn opt_pack_now() -> bool {
    // next_optimizer_step re-packs; reuse the full step with lr=0 is not available, so this
    // is a no-op placeholder replaced by explicit pack in callers via opt_step_range_defer lr 0.
    true
}

/// Device pointer of a ternary parameter's packed codes / scale in the optimizer buffers.
pub fn opt_packed_ptr(pi: usize) -> (HipDevicePtr, HipDevicePtr) {
    let Some(rt) = runtime() else { return (std::ptr::null_mut(), std::ptr::null_mut()) };
    let Ok(st) = rt.opt_state.lock() else { return (std::ptr::null_mut(), std::ptr::null_mut()) };
    if !st.seeded || pi >= st.layout.len() {
        return (std::ptr::null_mut(), std::ptr::null_mut());
    }
    let pk = &st.packed[pi];
    unsafe {
        (
            st.dev_codes.add(pk.codes_off),
            st.dev_scales.add(pk.scale_off * 4),
        )
    }
}

/// Device pointer of flat latents `p` offset (elements).
pub fn opt_p_ptr(off: i64) -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(st) = rt.opt_state.lock() else { return std::ptr::null_mut() };
    if !st.seeded || off < 0 {
        return std::ptr::null_mut();
    }
    unsafe { st.dev_p.add((off as usize) * 4) }
}

/// Device pointer of flat latents for parameter index `pi` (traversal order).
pub fn opt_param_p_ptr(pi: usize) -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(st) = rt.opt_state.lock() else { return std::ptr::null_mut() };
    if !st.seeded || pi >= st.layout.len() {
        return std::ptr::null_mut();
    }
    unsafe { st.dev_p.add(st.layout[pi].off * 4) }
}
