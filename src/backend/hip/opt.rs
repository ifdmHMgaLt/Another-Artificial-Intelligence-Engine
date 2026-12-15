// split from hip.rs
use super::*;
use super::block::{BlockWeights};
use super::init::{Runtime, hsaco_muon_path, hsaco_opt_path, init, resolve, runtime};
use super::launch::{launch};
use super::runtime::{S_CALLS, S_D2H_BYTES, S_D2H_NS, S_H2D_BYTES, S_H2D_NS, S_SYNC_NS, add, align_up, get, grow_dev};
pub struct ResidentBlockW<'a> {
    pub slot: usize,
    pub w: BlockWeights<'a>,
    pub offs: [i32; crate::mixer::TAPS],
    pub d_ff: usize,
    pub g_off_n1: i64,
    pub g_off_gate: i64,
    pub g_off_val: i64,
    pub g_off_gain: i64,
    pub g_off_n2: i64,
    pub g_off_up: i64,
    pub g_off_down: i64,
}

/// Register one block's parameter-gradient segments into `try_block_backward_aug`'s launch list
/// would need eight extra pointer arguments; instead the wrapper versions below take a small
/// struct. Kept internal: callers build this from the optimizer layout.
pub struct BlockGradTgts {
    pub up_scale_dev: HipDevicePtr,
    pub down_scale_dev: HipDevicePtr,
    pub n1: i64,
    pub gate: i64,
    pub val: i64,
    pub gain: i64,
    pub sel: i64,
    pub n2: i64,
    pub up: i64,
    pub down: i64,
}

/// Device pointer of `off` (in elements) inside the resident flat gradient buffer, or null
/// when the optimizer is not seeded. Caller holds no lock: the buffer address is stable while
/// seeded (grown only, never moved by a seed change — a re-seed drops the pointer, and the
/// resident step re-resolves every step).
pub fn opt_grad_ptr(off: i64) -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(st) = rt.opt_state.lock() else { return std::ptr::null_mut() };
    if !st.seeded || off < 0 {
        return std::ptr::null_mut();
    }
    unsafe { st.dev_g.add((off as usize) * 4) }
}

/// Flat offset (in elements) of parameter `pi` in traversal order, or -1 when unseeded.
pub fn opt_param_off(pi: usize) -> i64 {
    let Some(rt) = runtime() else { return -1 };
    let Ok(st) = rt.opt_state.lock() else { return -1 };
    if !st.seeded || pi >= st.layout.len() {
        return -1;
    }
    st.layout[pi].off as i64
}

/// Number of flat elements in the resident optimizer buffers.
pub fn opt_total() -> usize {
    let Some(rt) = runtime() else { return 0 };
    let Ok(st) = rt.opt_state.lock() else { return 0 };
    if !st.seeded { return 0 }
    st.n
}

/// Zero the resident flat gradient buffer on the stream (no sync). One launch kernel.
pub fn opt_zero_grad() -> bool {
    let Some(rt) = runtime() else { return false };
    if !opt_ready(rt) {
        return false;
    }
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded || st.n == 0 {
        return false;
    }
    if rt.st_partial_sq.is_null() {
        // `aaie_step_scale_inplace` with factor 0 is the zeroer; it lives in step.hip.
        return false;
    }
    unsafe {
        let mut p_g = st.dev_g;
        let mut zero = 0.0f32;
        let mut n_l = st.n as i64;
        let mut args: [*mut c_void; 3] = [
            &mut p_g as *mut _ as *mut c_void,
            &mut zero as *mut _ as *mut c_void,
            &mut n_l as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_scale, ((st.n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args)
    }
}

// ---------------------------------------------------------------------------------------------
// Device-side optimizer + re-pack (`opt.hip`)
// ---------------------------------------------------------------------------------------------

pub(crate) struct MuonKernels {
    pub(crate) module: HipModule,
    pub(crate) momentum: HipFunction,
    pub(crate) frob: HipFunction,
    pub(crate) gram: HipFunction,
    pub(crate) poly: HipFunction,
    pub(crate) apply: HipFunction,
    pub(crate) transpose: HipFunction,
    pub(crate) update: HipFunction,
    pub(crate) hyperball: HipFunction,
}

pub(crate) unsafe fn load_muon_kernels(arch: &str) -> MuonKernels {
    let empty = MuonKernels {
        module: std::ptr::null_mut(),
        momentum: std::ptr::null_mut(),
        frob: std::ptr::null_mut(),
        gram: std::ptr::null_mut(),
        poly: std::ptr::null_mut(),
        apply: std::ptr::null_mut(),
        transpose: std::ptr::null_mut(),
        update: std::ptr::null_mut(),
        hyperball: std::ptr::null_mut(),
    };
    let Some(path) = hsaco_muon_path(arch) else { return empty };
    let Ok(cpath) = CString::new(path) else { return empty };
    let mut module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut module, cpath.as_ptr()) } != HIP_SUCCESS || module.is_null() {
        return empty;
    }
    let get = |name: &str| unsafe { resolve(module, name) }.unwrap_or_else(|_| std::ptr::null_mut());
    let k = MuonKernels {
        module,
        momentum: get("aaie_muon_momentum"),
        frob: get("aaie_muon_frob"),
        gram: get("aaie_muon_gram"),
        poly: get("aaie_muon_poly"),
        apply: get("aaie_muon_apply"),
        transpose: get("aaie_muon_transpose"),
        update: get("aaie_muon_update"),
        hyperball: get("aaie_opt_hyperball"),
    };
    if k.momentum.is_null() || k.frob.is_null() || k.gram.is_null() || k.poly.is_null()
        || k.apply.is_null() || k.transpose.is_null() || k.update.is_null() || k.hyperball.is_null() {
        return MuonKernels {
            module: std::ptr::null_mut(),
            momentum: std::ptr::null_mut(),
            frob: std::ptr::null_mut(),
            gram: std::ptr::null_mut(),
            poly: std::ptr::null_mut(),
            apply: std::ptr::null_mut(),
            transpose: std::ptr::null_mut(),
            update: std::ptr::null_mut(),
            hyperball: std::ptr::null_mut(),
        };
    }
    k
}

pub(crate) struct OptKernels {
    pub(crate) module: HipModule,
    pub(crate) adamw: HipFunction,
    pub(crate) adamw8: HipFunction,
    pub(crate) rowsum: HipFunction,
    pub(crate) scale: HipFunction,
    pub(crate) pack: HipFunction,
    pub(crate) pack_codes: HipFunction,
}

pub(crate) unsafe fn load_opt_kernels(arch: &str) -> OptKernels {
    let empty = OptKernels {
        module: std::ptr::null_mut(),
        adamw: std::ptr::null_mut(),
        adamw8: std::ptr::null_mut(),
        rowsum: std::ptr::null_mut(),
        scale: std::ptr::null_mut(),
        pack: std::ptr::null_mut(),
        pack_codes: std::ptr::null_mut(),
    };
    let Some(path) = hsaco_opt_path(arch) else {
        return empty;
    };
    let Ok(cpath) = CString::new(path) else { return empty };
    let mut module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut module, cpath.as_ptr()) } != HIP_SUCCESS || module.is_null() {
        return empty;
    }
    let get = |name: &str| unsafe { resolve(module, name) }.unwrap_or_else(|_| std::ptr::null_mut());
    let k = OptKernels {
        module,
        adamw: get("aaie_opt_adamw"),
        adamw8: get("aaie_opt_adamw8"),
        rowsum: get("aaie_opt_rowsum"),
        scale: get("aaie_opt_scale"),
        pack: get("aaie_opt_pack"),
        pack_codes: get("aaie_opt_pack_codes"),
    };
    if k.adamw.is_null() || k.rowsum.is_null() || k.scale.is_null() || k.pack.is_null() {
        return OptKernels {
            module: std::ptr::null_mut(),
            adamw: std::ptr::null_mut(),
            adamw8: std::ptr::null_mut(),
            rowsum: std::ptr::null_mut(),
            scale: std::ptr::null_mut(),
            pack: std::ptr::null_mut(),
            pack_codes: std::ptr::null_mut(),
        };
    }
    k
}

pub(crate) struct OptState {
    pub(crate) dev_p: HipDevicePtr,
    pub(crate) dev_g: HipDevicePtr,
    pub(crate) dev_m: HipDevicePtr,
    pub(crate) dev_v: HipDevicePtr,
    /// 8-bit moments (session 23, AAIE_OPT8=1): mq[i8]/vq[u8] + [m_scale, v_scale].
    pub(crate) dev_mq: HipDevicePtr,
    pub(crate) dev_vq: HipDevicePtr,
    pub(crate) dev_mscales: HipDevicePtr,
    pub(crate) dev_vscales: HipDevicePtr,
    pub(crate) cap_mq: usize,
    pub(crate) cap_vq: usize,
    pub(crate) cap_mscales: usize,
    pub(crate) cap_vscales: usize,
    pub(crate) nblocks: usize,
    /// Opt8 lazy init: env on, but needs this many full-range f32 steps first
    /// (0 = init done / disabled). Set at seed.
    pub(crate) opt8_warmup: u32,
    /// Steps since last opt8 rescale (every 50 full steps: recompute block scales
    /// from current quantized moments so growth past the seed range cannot saturate).
    pub(crate) opt8_since_scale: u32,
    pub(crate) cap: usize,
    pub(crate) cap_g: usize,
    pub(crate) cap_m: usize,
    pub(crate) cap_v: usize,
    pub(crate) n: usize,
    pub(crate) layout: Vec<OptParam>,
    pub(crate) seeded: bool,
    pub(crate) opt8: bool,
    /// Per-parameter offsets into the flat packed arrays, allocated at seed time.
    pub(crate) packed: Vec<OptPacked>,
    pub(crate) dev_codes: HipDevicePtr,
    pub(crate) dev_pos: HipDevicePtr,
    pub(crate) dev_neg: HipDevicePtr,
    pub(crate) dev_scales: HipDevicePtr,
    pub(crate) cap_codes_all: usize,
    pub(crate) cap_pos_all: usize,
    pub(crate) cap_neg_all: usize,
    pub(crate) cap_scales_all: usize,
    /// Scratch for row sums.
    pub(crate) dev_rowsum: HipDevicePtr,
    pub(crate) cap_scratch: usize,
    /// Device Muon (opt-in): momentum buffer, direction scratch, working matrix
    /// and Frobenius-scale scalar. `muon_mask[pi]` is true for Muon parameters.
    pub(crate) dev_mu_buffer: HipDevicePtr,
    pub(crate) dev_mu_dir: HipDevicePtr,
    pub(crate) dev_mu_work: HipDevicePtr,
    pub(crate) dev_mu_work2: HipDevicePtr,
    pub(crate) dev_mu_inv: HipDevicePtr,
    pub(crate) dev_mu_aux: HipDevicePtr,
    pub(crate) cap_mu_buffer: usize,
    pub(crate) cap_mu_dir: usize,
    pub(crate) cap_mu_work: usize,
    pub(crate) cap_mu_work2: usize,
    pub(crate) cap_mu_inv: usize,
    pub(crate) cap_mu_aux: usize,
    pub(crate) muon_mask: Vec<bool>,
    /// Per-parameter LR multipliers for the device step (embed/head vs body).
    pub(crate) lr_mult: Vec<f32>,
}

pub(crate) struct OptPacked {
    /// Byte offsets into the flat codes/pos/neg device arrays (0 for dense params).
    pub(crate) codes_off: usize,
    pub(crate) pos_off: usize,
    pub(crate) neg_off: usize,
    /// Index into the flat scales array (valid when the parameter is ternary).
    pub(crate) scale_off: usize,
}

impl OptPacked {
    pub(crate) const fn empty() -> Self {
        Self { codes_off: 0, pos_off: 0, neg_off: 0, scale_off: 0 }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct OptParam {
    pub(crate) off: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) ternary: bool,
}

impl OptState {
    pub(crate) const fn empty() -> Self {
        Self {
            dev_p: std::ptr::null_mut(),
            dev_g: std::ptr::null_mut(),
            dev_m: std::ptr::null_mut(),
            dev_v: std::ptr::null_mut(),
            dev_mq: std::ptr::null_mut(),
            dev_vq: std::ptr::null_mut(),
            dev_mscales: std::ptr::null_mut(),
            dev_vscales: std::ptr::null_mut(),
            cap_mq: 0,
            cap_vq: 0,
            cap_mscales: 0,
            cap_vscales: 0,
            nblocks: 0,
            opt8_warmup: 0,
            opt8_since_scale: 0,
            cap: 0,
            cap_g: 0,
            cap_m: 0,
            cap_v: 0,
            n: 0,
            layout: Vec::new(),
            seeded: false,
            opt8: false,
            packed: Vec::new(),
            dev_codes: std::ptr::null_mut(),
            dev_pos: std::ptr::null_mut(),
            dev_neg: std::ptr::null_mut(),
            dev_scales: std::ptr::null_mut(),
            cap_codes_all: 0,
            cap_pos_all: 0,
            cap_neg_all: 0,
            cap_scales_all: 0,
            dev_rowsum: std::ptr::null_mut(),
            cap_scratch: 0,
            dev_mu_buffer: std::ptr::null_mut(),
            dev_mu_dir: std::ptr::null_mut(),
            dev_mu_work: std::ptr::null_mut(),
            dev_mu_work2: std::ptr::null_mut(),
            dev_mu_inv: std::ptr::null_mut(),
            dev_mu_aux: std::ptr::null_mut(),
            cap_mu_buffer: 0,
            cap_mu_dir: 0,
            cap_mu_work: 0,
            cap_mu_work2: 0,
            cap_mu_inv: 0,
            cap_mu_aux: 0,
            muon_mask: Vec::new(),
            lr_mult: Vec::new(),
        }
    }
}

unsafe impl Send for OptState {}

/// AdamW hyper-parameters for one device step. `t` is the counter after increment.
#[derive(Clone, Copy)]
pub struct OptStep {
    pub t: usize,
    pub b1: f32,
    pub b2: f32,
    pub lr: f32,
    pub eps: f32,
    pub wd: f32,
    /// Hyperball target Frobenius norm for 2-D latents (0 = off).
    pub hyperball: f32,
}

pub(crate) fn opt_ready(rt: &Runtime) -> bool {
    !rt.opt_adamw.is_null()
}

/// Seed resident buffers. `layout[i] = (offset, rows, cols, is_ternary)` in traversal
/// order; `p` flat latents; `m`/`v` flat moments (shorter = zero-filled).
/// Packed ternary codes are derived from the latents on the device with the pack
/// kernels before returning, so the first resident step reads correct codes.

/// Quantize host f32 moments m/v (len>=`total`) into the resident int8/uint8 buffers with
/// per-block (2048) scales, uploaded to device. Used at seed. Caller holds the lock.
pub(crate) fn opt8_init_from_host(st: &mut OptState, m: &[f32], v: &[f32], total: usize) {
    let nb = st.nblocks.max(1);
    let mut mq = vec![0i8; total];
    let mut vq = vec![0u8; total];
    let mut ms = vec![1.0f32; nb];
    let mut vs = vec![1.0f32; nb];
    for b in 0..nb {
        let lo = b * 2048;
        let hi = (lo + 2048).min(total);
        let mut mmax = 0.0f32;
        let mut vmax = 0.0f32;
        for i in lo..hi {
            mmax = mmax.max(m[i].abs());
            vmax = vmax.max(v[i]);
        }
        ms[b] = if mmax > 0.0 { mmax / 127.0 } else { 1e-3 };
        vs[b] = if vmax > 0.0 { vmax / 2040.0 } else { 1e-4 };
    }
    for i in 0..total {
        let b = i >> 11;
        mq[i] = (m[i] / ms[b]).round().clamp(-127.0, 127.0) as i8;
        vq[i] = (v[i] / vs[b]).round().clamp(1.0, 255.0) as u8;
    }
    unsafe {
        let _ = hipMemcpy(st.dev_mq, mq.as_ptr() as *const c_void, total, HIP_MEMCPY_HOST_TO_DEVICE);
        let _ = hipMemcpy(st.dev_vq, vq.as_ptr() as *const c_void, total, HIP_MEMCPY_HOST_TO_DEVICE);
        let _ = hipMemcpy(st.dev_mscales, ms.as_ptr() as *const c_void, nb * 4, HIP_MEMCPY_HOST_TO_DEVICE);
        let _ = hipMemcpy(st.dev_vscales, vs.as_ptr() as *const c_void, nb * 4, HIP_MEMCPY_HOST_TO_DEVICE);
    }
}

/// Lazy opt8 init: download resident f32 m/v, quantize per-block, upload. Called once
/// warmup elapses (after a full-range f32 step, before the next step). Caller holds lock.

/// Periodic opt8 rescale: download quantized moments + current block scales, grow any
/// block scale whose values saturate (max code at the clamp) by 2x, requantize that
/// block to the new scale, upload. Keeps fixed-between-rescales scales from clipping
/// as moments grow; runs once per 50 full steps (cheap: a few MB through PCIe).
pub(crate) fn opt8_rescale(st: &mut OptState, rt: &Runtime) {
    let total = st.n;
    let nb = st.nblocks.max(1);
    if total == 0 || st.dev_mq.is_null() { return; }
    let _ = unsafe { hipStreamSynchronize(rt.stream) };
    let mut mq = vec![0i8; total];
    let mut vq = vec![0u8; total];
    let mut ms = vec![0.0f32; nb];
    let mut vs = vec![0.0f32; nb];
    unsafe {
        if hipMemcpy(mq.as_mut_ptr() as *mut c_void, st.dev_mq, total, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS
            || hipMemcpy(vq.as_mut_ptr() as *mut c_void, st.dev_vq, total, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS
            || hipMemcpy(ms.as_mut_ptr() as *mut c_void, st.dev_mscales, nb * 4, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS
            || hipMemcpy(vs.as_mut_ptr() as *mut c_void, st.dev_vscales, nb * 4, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return;
        }
    }
    let mut changed = false;
    for b in 0..nb {
        let lo = b * 2048;
        let hi = (lo + 2048).min(total);
        let mmax = (lo..hi).map(|i| (mq[i] as i32).abs()).max().unwrap_or(0);
        let vmax = (lo..hi).map(|i| vq[i] as i32).max().unwrap_or(0);
        if mmax >= 127 {
            ms[b] *= 2.0;
            changed = true;
            for i in lo..hi {
                mq[i] = (((mq[i] as f32) * 0.5).round()).clamp(-127.0, 127.0) as i8;
            }
        }
        if vmax >= 255 {
            vs[b] *= 2.0;
            changed = true;
            for i in lo..hi {
                vq[i] = (((vq[i] as f32) * 0.5).round()).clamp(0.0, 255.0) as u8;
            }
        }
    }
    if !changed { return; }
    unsafe {
        let _ = hipMemcpy(st.dev_mq, mq.as_ptr() as *const c_void, total, HIP_MEMCPY_HOST_TO_DEVICE);
        let _ = hipMemcpy(st.dev_vq, vq.as_ptr() as *const c_void, total, HIP_MEMCPY_HOST_TO_DEVICE);
        let _ = hipMemcpy(st.dev_mscales, ms.as_ptr() as *const c_void, nb * 4, HIP_MEMCPY_HOST_TO_DEVICE);
        let _ = hipMemcpy(st.dev_vscales, vs.as_ptr() as *const c_void, nb * 4, HIP_MEMCPY_HOST_TO_DEVICE);
    }
}

pub(crate) fn opt8_init_from_device(st: &mut OptState, rt: &Runtime) {
    let total = st.n;
    if total == 0 { st.opt8 = false; return; }
    let _ = unsafe { hipStreamSynchronize(rt.stream) };
    let mut m = vec![0.0f32; total];
    let mut v = vec![0.0f32; total];
    unsafe {
        if hipMemcpy(m.as_mut_ptr() as *mut c_void, st.dev_m, total * 4, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS
            || hipMemcpy(v.as_mut_ptr() as *mut c_void, st.dev_v, total * 4, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            st.opt8 = false;
            return;
        }
    }
    opt8_init_from_host(st, &m, &v, total);
}

pub fn opt_seed_ex(
    layout: &[(usize, usize, usize, bool)], p: &[f32], m: &[f32], v: &[f32],
    muon_mask: &[bool], lr_mult: &[f32], muon_buffer: &[f32],
) -> bool {
    let ok = opt_seed(layout, p, m, v);
    if !ok { return false; }
    let Some(rt) = runtime() else { return false };
    let Ok(mut st) = rt.opt_state.lock() else { return false };
    st.muon_mask = muon_mask.to_vec();
    st.lr_mult = lr_mult.to_vec();
    // Muon scratch: sized for the largest Muon matrix (work buffer + transpose buffer).
    let total = st.n.max(1);
    let max_elems = st.layout.iter().enumerate()
        .filter(|(i, _)| st.muon_mask.get(*i).copied().unwrap_or(false))
        .map(|(_, lp)| lp.rows * lp.cols).max().unwrap_or(0);
    unsafe {
        let (mut db, mut cb) = (st.dev_mu_buffer, st.cap_mu_buffer);
        let (mut dd, mut cd) = (st.dev_mu_dir, st.cap_mu_dir);
        let (mut dw, mut cw) = (st.dev_mu_work, st.cap_mu_work);
        let (mut dw2, mut cw2) = (st.dev_mu_work2, st.cap_mu_work2);
        let (mut di, mut ci) = (st.dev_mu_inv, st.cap_mu_inv);
        let (mut da, mut ca) = (st.dev_mu_aux, st.cap_mu_aux);
        let okk = grow_dev(&mut db, &mut cb, align_up(total * 4))
            && grow_dev(&mut dd, &mut cd, align_up(total * 4))
            && grow_dev(&mut dw, &mut cw, align_up(max_elems.max(1) * 4))
            && grow_dev(&mut dw2, &mut cw2, align_up(max_elems.max(1) * 4))
            && grow_dev(&mut di, &mut ci, align_up(4))
            && grow_dev(&mut da, &mut ca, align_up(4));
        st.dev_mu_buffer = db; st.cap_mu_buffer = cb;
        st.dev_mu_dir = dd; st.cap_mu_dir = cd;
        st.dev_mu_work = dw; st.cap_mu_work = cw;
        st.dev_mu_work2 = dw2; st.cap_mu_work2 = cw2;
        st.dev_mu_inv = di; st.cap_mu_inv = ci;
        st.dev_mu_aux = da; st.cap_mu_aux = ca;
        if !okk { return false; }
        // Zero momentum buffers, then upload the host momentum when resuming.
        let nbytes = align_up(total * 4);
        let zero = vec![0u8; nbytes];
        if hipMemcpy(st.dev_mu_buffer, zero.as_ptr() as *const c_void, nbytes, HIP_MEMCPY_HOST_TO_DEVICE) != HIP_SUCCESS
            || hipMemcpy(st.dev_mu_dir, zero.as_ptr() as *const c_void, nbytes, HIP_MEMCPY_HOST_TO_DEVICE) != HIP_SUCCESS {
            return false;
        }
        if muon_buffer.len() >= total {
            if hipMemcpy(st.dev_mu_buffer, muon_buffer.as_ptr() as *const c_void, total * 4, HIP_MEMCPY_HOST_TO_DEVICE) != HIP_SUCCESS {
                return false;
            }
        }
        hipStreamSynchronize(rt.stream) == HIP_SUCCESS
    }
}

/// Whether the device Muon kernels loaded (for `train.rs` to pick the resident path).
pub fn muon_ready() -> bool {
    let Some(rt) = runtime() else { return false };
    !rt.muon_momentum.is_null() && !rt.muon_frob.is_null() && !rt.muon_gram.is_null()
}

pub fn opt_seed(layout: &[(usize, usize, usize, bool)], p: &[f32], m: &[f32], v: &[f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    if !opt_ready(rt) {
        return false;
    }
    let total: usize = layout.last().map_or(0, |(off, r, c, _)| off + r * c);
    if total == 0 || p.len() < total {
        return false;
    }
    let Ok(mut st) = rt.opt_state.lock() else { return false };
    unsafe {
        let nbytes = align_up(total * 4);
        let (mut dp, mut dg, mut dm, mut dv) = (st.dev_p, st.dev_g, st.dev_m, st.dev_v);
        let (mut cp, mut cg, mut cm, mut cv) = (st.cap, st.cap_g, st.cap_m, st.cap_v);
        let okk = grow_dev(&mut dp, &mut cp, nbytes)
            && grow_dev(&mut dg, &mut cg, nbytes)
            && grow_dev(&mut dm, &mut cm, nbytes)
            && grow_dev(&mut dv, &mut cv, nbytes);
        st.dev_p = dp; st.dev_g = dg; st.dev_m = dm; st.dev_v = dv;
        st.cap = cp; st.cap_g = cg; st.cap_m = cm; st.cap_v = cv;
        if !okk {
            return false;
        }
        let zero = vec![0u8; nbytes];
        for ptr in [st.dev_p, st.dev_g, st.dev_m, st.dev_v] {
            if hipMemcpy(ptr, zero.as_ptr() as *const c_void, nbytes, HIP_MEMCPY_HOST_TO_DEVICE) != HIP_SUCCESS {
                return false;
            }
        }
        let up = |dst: HipDevicePtr, src: &[f32]| {
            hipMemcpy(dst, src.as_ptr() as *const c_void, total * 4, HIP_MEMCPY_HOST_TO_DEVICE) == HIP_SUCCESS
        };
        if !up(st.dev_p, p) {
            return false;
        }
        if m.len() >= total && !up(st.dev_m, m) {
            return false;
        }
        if v.len() >= total && !up(st.dev_v, v) {
            return false;
        }
        // Flat packed arrays for all ternary matrices: one base pointer + per-param
        // offsets, so the post-step download is a handful of memcpys total.
        st.packed.clear();
        st.packed.reserve(layout.len());
        let mut codes_total = 0usize;
        let mut planes_total = 0usize;
        let mut scale_i = 0usize;
        for &(_, rows, cols, ternary) in layout {
            let mut pk = OptPacked::empty();
            if ternary && rows > 0 && cols > 0 {
                pk.codes_off = codes_total;
                pk.pos_off = planes_total;
                pk.neg_off = planes_total;
                pk.scale_off = scale_i;
                codes_total += align_up(rows * cols.div_ceil(4));
                planes_total += align_up(rows * cols.div_ceil(64) * 8) / 8;
                scale_i += 1;
            }
            st.packed.push(pk);
        }
        let (mut dc, mut dpos, mut dneg, mut dsc) = (st.dev_codes, st.dev_pos, st.dev_neg, st.dev_scales);
        let (mut cc, mut cp, mut cn, mut csc) = (st.cap_codes_all, st.cap_pos_all, st.cap_neg_all, st.cap_scales_all);
        let mut okk = grow_dev(&mut dc, &mut cc, align_up(codes_total.max(1)))
            && grow_dev(&mut dpos, &mut cp, align_up((planes_total * 8).max(1)))
            && grow_dev(&mut dneg, &mut cn, align_up((planes_total * 8).max(1)))
            && grow_dev(&mut dsc, &mut csc, align_up(scale_i.max(1) * 4));
        st.dev_codes = dc; st.dev_pos = dpos; st.dev_neg = dneg; st.dev_scales = dsc;
        st.cap_codes_all = cc; st.cap_pos_all = cp; st.cap_neg_all = cn; st.cap_scales_all = csc;
        let max_rows = layout.iter().map(|&(_, r, _, _)| r).max().unwrap_or(0);
        let scratch = align_up((max_rows + 1) * 4);
        let (mut dr2, mut cr2) = (st.dev_rowsum, st.cap_scratch);
        okk &= grow_dev(&mut dr2, &mut cr2, scratch);
        st.dev_rowsum = dr2; st.cap_scratch = cr2;
        if !okk {
            return false;
        }
        st.n = total;
        st.layout = layout.iter().map(|&(off, rows, cols, ternary)| OptParam { off, rows, cols, ternary }).collect();
        st.seeded = true;
        // 8-bit moments (AAIE_OPT8=1): per-block (2048 elem) scales from the SEED moments.
        // Lazy: if the seed moments are empty (fresh start) or tiny, run f32 steps first so
        // scales come from real populated moments; opt8_warmup counts down full-range steps.
        // Block=2048 -> block index (global_off + i) >> 11, matches kernels/opt.hip.
        // OPT8 auto for large models (>25M params, session 33 step 6); AAIE_OPT8=1 forces,
        // AAIE_NO_OPT8=1 disables. Warmup/rescale machinery below is unchanged.
        st.opt8 = (std::env::var_os("AAIE_NO_OPT8").is_none()
            && (std::env::var_os("AAIE_OPT8").is_some() || total > 25_000_000))
            && !rt.opt_adamw8.is_null();
        st.opt8_warmup = 0;
        st.opt8_since_scale = 0;
        if st.opt8 {
            st.nblocks = (total + 2047) / 2048;
            let nb = st.nblocks.max(1);
            let (mut dmq, mut dvq, mut dms, mut dvs) = (st.dev_mq, st.dev_vq, st.dev_mscales, st.dev_vscales);
            let (mut cmq, mut cvq, mut cms, mut cvs) = (st.cap_mq, st.cap_vq, st.cap_mscales, st.cap_vscales);
            let ok8 = grow_dev(&mut dmq, &mut cmq, align_up(total.max(1)))
                && grow_dev(&mut dvq, &mut cvq, align_up(total.max(1)))
                && grow_dev(&mut dms, &mut cms, align_up(nb * 4))
                && grow_dev(&mut dvs, &mut cvs, align_up(nb * 4));
            st.dev_mq = dmq; st.dev_vq = dvq; st.dev_mscales = dms; st.dev_vscales = dvs;
            st.cap_mq = cmq; st.cap_vq = cvq; st.cap_mscales = cms; st.cap_vscales = cvs;
            if !ok8 {
                st.opt8 = false;
            } else if m.len() < total || v.len() < total
                || m.iter().take(total).all(|&x| x == 0.0)
                || v.iter().take(total).all(|&x| x == 0.0) {
                // No real seed moments: stay f32 for warmup steps, then init from device f32.
                st.opt8_warmup = 50;
            } else {
                opt8_init_from_host(&mut st, m, v, total);
            }
        }
        // Pack every ternary parameter from the seeded latents. The pack kernels read
        // `dev_p` and write the flat codes/planes/scales; without this the device codes
        // buffers stay whatever memory they were, and the first resident forward is garbage.
        let mut ok_pack = true;
        for pi in 0..st.layout.len() {
            if st.layout[pi].ternary {
                ok_pack &= opt_pack_launch(rt, &st, pi);
            }
        }
        if ok_pack && hipStreamSynchronize(rt.stream) == HIP_SUCCESS {
            true
        } else {
            st.seeded = false;
            false
        }
    }
}

/// Upload a flat gradient span for the range starting at parameter `param`.
pub fn opt_upload_grad(param: usize, grad: &[f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded {
        return false;
    }
    let Some(lp) = st.layout.get(param) else { return false };
    if lp.off + grad.len() > st.n {
        return false;
    }
    unsafe {
        hipMemcpy(st.dev_g.add(lp.off * 4), grad.as_ptr() as *const c_void, grad.len() * 4, HIP_MEMCPY_HOST_TO_DEVICE)
            == HIP_SUCCESS
    }
}

/// One AdamW step over parameters `[lo, hi)`, then re-pack every ternary parameter in
/// the range. Gradients must be uploaded first. One sync at the end.
pub fn opt_step_range(lo: usize, hi: usize, step: OptStep) -> bool {
    opt_step_range_defer(lo, hi, step, false)
}

/// Same as [`opt_step_range`] but, with `defer`, only enqueues: the caller synchronizes.
/// Device Hyperball projection helper: rescale one flat span of `n` elements to the
/// target Frobenius norm. Used by the Muon/AdamW device step when enabled.
pub(crate) unsafe fn hyperball_launch(rt: &Runtime, st: &OptState, off: usize, n: usize, radius: f32) -> bool {
    if n == 0 || radius <= 0.0 || rt.opt_hyperball.is_null() { return true; }
    unsafe {
        let mut ptr = st.dev_p.add(off * 4);
        let mut aux = st.dev_mu_aux;
        let mut nl = n as i64;
        let mut rad = radius;
        let mut mode0 = 0i32;
        let mut args: [*mut c_void; 5] = [
            &mut ptr as *mut _ as *mut c_void,
            &mut aux as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
            &mut rad as *mut _ as *mut c_void,
            &mut mode0 as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.opt_hyperball, (1, 1, 1), (256, 1, 1), &mut args) { return false; }
        let mut mode1 = 1i32;
        args[4] = &mut mode1 as *mut _ as *mut c_void;
        launch(rt, rt.opt_hyperball, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args)
    }
}

/// One Muon matrix on the device: momentum + quintic NS + in-place update into
/// `dev_p[off..]`. `rows/cols` is the matrix shape; the NS runs on the
/// [min, max] orientation exactly as the host `orthogonalize` (transpose when
/// rows > cols). Coefficients and the Frobenius scale match `train.rs`.
pub(crate) unsafe fn muon_launch(rt: &Runtime, st: &OptState, pi: usize, lr_scaled: f32, wd: f32) -> bool {
    let lp = st.layout[pi];
    let (rows, cols) = (lp.rows, lp.cols);
    if rows == 0 || cols == 0 || lr_scaled == 0.0 { return true; }
    let n = rows * cols;
    let off = lp.off;
    unsafe {
        // 1) momentum: buf = mom*buf + g; dir = g + mom*buf (Nesterov, host default).
        let mut p_buf = st.dev_mu_buffer.add(off * 4);
        let mut p_g = st.dev_g.add(off * 4);
        let mut p_dir = st.dev_mu_dir.add(off * 4);
        let mut nl = n as i64;
        let mut mom = 0.95f32;
        let mut nes = 1i32;
        let mut args_m: [*mut c_void; 6] = [
            &mut p_buf as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_dir as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
            &mut mom as *mut _ as *mut c_void,
            &mut nes as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.muon_momentum, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args_m) { return false; }
        // 2) working copy on the [min_dim, max_dim] orientation.
        let work = st.dev_mu_work;
        let work2 = st.dev_mu_work2;
        let dirp = st.dev_mu_dir.add(off * 4);
        let (rows_t, cols_t, transposed) = if rows <= cols { (rows, cols, false) } else { (cols, rows, true) };
        if transposed {
            let mut pin = dirp;
            let mut pout = work;
            let mut ri = rows as c_int;
            let mut ci = cols as c_int;
            let mut args_t: [*mut c_void; 4] = [
                &mut pin as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut ri as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.muon_transpose, (((n.div_ceil(256))) as u32, 1, 1), (256, 1, 1), &mut args_t) { return false; }
        } else {
            let psrc = dirp;
            let pdst = work;
            let nb = (n * 4) as u32;
            if hipMemcpyAsync(pdst, psrc, nb as usize, HIP_MEMCPY_DEVICE_TO_DEVICE, rt.stream) != HIP_SUCCESS { return false; }
        }
        // 3) Frobenius scale + quintic NS. One buffer holds X after the inv scale;
        // work2 holds A (Gram). For each of the 5 iterations:
        //   A = X X^T ; B = b*A + c*A@A ; Xn = a*X + B@X ; X = Xn (work2 as Xn scratch
        //   after saving B into work's head is unsafe, so use dir scratch as B).
        // Buffers: work = X_t (transposed orientation), work2 = A, dir_off = B scratch
        // (the dir span [off..off+n] is free after the working copy was made).
        let b_scratch = st.dev_mu_dir.add(off * 4);
        // Scale work *= inv (inv in dev_mu_inv, computed by muon_frob). The scale pass
        // reuses opt_hyperball mode semantics: norm->aux, then multiply by 1/norm.
        // The host divides by (norm+1e-7); the device divides by norm (rel. diff < 1e-7).
        {
            let mut p_x = work;
            let mut aux = st.dev_mu_aux;
            let mut rad = 1.0f32;
            let mut mode0 = 0i32;
            let mut mode1 = 1i32;
            let mut args_h: [*mut c_void; 5] = [
                &mut p_x as *mut _ as *mut c_void,
                &mut aux as *mut _ as *mut c_void,
                &mut nl as *mut _ as *mut c_void,
                &mut rad as *mut _ as *mut c_void,
                &mut mode0 as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.opt_hyperball, (1, 1, 1), (256, 1, 1), &mut args_h) { return false; }
            args_h[4] = &mut mode1 as *mut _ as *mut c_void;
            if !launch(rt, rt.opt_hyperball, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args_h) { return false; }
        }
        // Host quintic coefficients (train.rs newton_schulz_quintic):
        //   X <- a*X + B*X, B = b*A + c*A^2, A = X^T X on the [min,max] orientation below.
        let (acoef, bcoef, ccoef) = (3.4445f32, -4.7750f32, 2.0315f32);
        let mut rt_i = rows_t as c_int;
        let mut ct_i = cols_t as c_int;
        let mut acol = acoef;
        let mut bcol = bcoef;
        let mut ccol = ccoef;
        for _it in 0..5 {
            // A = X X^T into work2 (row stride cols_t).
            let mut px = work;
            let mut pa = work2;
            let mut args_g: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut rt_i as *mut _ as *mut c_void,
                &mut ct_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.muon_gram, (rows_t as u32, 1, 1), (256, 1, 1), &mut args_g) { return false; }
            // B = b*A + c*A@A into the dir scratch (stride cols_t).
            let mut pb = b_scratch;
            let mut args_p: [*mut c_void; 6] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut rt_i as *mut _ as *mut c_void,
                &mut ct_i as *mut _ as *mut c_void,
                &mut bcol as *mut _ as *mut c_void,
                &mut ccol as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.muon_poly, (rows_t as u32, 1, 1), (256, 1, 1), &mut args_p) { return false; }
            // Xn = a*X + B@X into work2, then copy back into work (device->device).
            let mut px2 = work;
            let mut pb2 = b_scratch;
            let mut pn = work2;
            let mut args_a: [*mut c_void; 6] = [
                &mut px2 as *mut _ as *mut c_void,
                &mut pb2 as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut rt_i as *mut _ as *mut c_void,
                &mut ct_i as *mut _ as *mut c_void,
                &mut acol as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.muon_apply, (rows_t as u32, 1, 1), (256, 1, 1), &mut args_a) { return false; }
            if hipMemcpyAsync(work, work2, n * 4, HIP_MEMCPY_DEVICE_TO_DEVICE, rt.stream) != HIP_SUCCESS { return false; }
        }
        // 5) back to the original orientation into dir, then the latent update.
        let ortho = b_scratch;
        if transposed {
            let mut pin = work;
            let mut pout = ortho;
            let mut ri = rows_t as c_int;
            let mut ci = cols_t as c_int;
            let mut args_t: [*mut c_void; 4] = [
                &mut pin as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut ri as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            if !launch(rt, rt.muon_transpose, (((n.div_ceil(256))) as u32, 1, 1), (256, 1, 1), &mut args_t) { return false; }
        } else if hipMemcpyAsync(ortho, work, n * 4, HIP_MEMCPY_DEVICE_TO_DEVICE, rt.stream) != HIP_SUCCESS {
            return false;
        }
        let fan_scale = (rows as f32 / cols as f32).max(1.0).sqrt();
        let mut p_lat = st.dev_p.add(off * 4);
        let mut p_ort = ortho;
        let mut lrs = lr_scaled;
        let mut wdv2 = wd;
        let mut fan = fan_scale;
        // aaie_muon_update(p, ortho, n, lr_scaled, wd, fan_scale) — 6 args.
        let mut args_u6: [*mut c_void; 6] = [
            &mut p_lat as *mut _ as *mut c_void,
            &mut p_ort as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
            &mut lrs as *mut _ as *mut c_void,
            &mut wdv2 as *mut _ as *mut c_void,
            &mut fan as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.muon_update, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args_u6) { return false; }
        true
    }
}


pub fn opt_step_range_defer(lo: usize, hi: usize, step: OptStep, defer: bool) -> bool {
    let Some(rt) = runtime() else { return false };
    if !opt_ready(rt) {
        return false;
    }
    let Ok(mut st) = rt.opt_state.lock() else { return false };
    if !st.seeded || lo >= hi || hi > st.layout.len() {
        return false;
    }
    let off_lo = st.layout[lo].off;
    let last = &st.layout[hi - 1];
    let off_hi = last.off + last.rows * last.cols;
    let n = off_hi - off_lo;
    if n == 0 {
        return true;
    }
    let bc1 = 1.0 - step.b1.powi(step.t as i32);
    let bc2 = 1.0 - step.b2.powi(step.t as i32);
    let mut submitted = true;
    unsafe {
        let mut p_p = st.dev_p.add(off_lo * 4);
        let mut p_g = st.dev_g.add(off_lo * 4);
        let mut p_m = st.dev_m.add(off_lo * 4);
        let mut p_v = st.dev_v.add(off_lo * 4);
        let mut n_l = n as i64;
        let mut b1 = step.b1;
        let mut b2 = step.b2;
        let mut bc1v = bc1;
        let mut bc2v = bc2;
        let mut lrv = step.lr;
        let mut epsv = step.eps;
        let mut wdv = step.wd;
        let mut args: [*mut c_void; 12] = [
            &mut p_p as *mut _ as *mut c_void,
            &mut p_g as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut n_l as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut bc1v as *mut _ as *mut c_void,
            &mut bc2v as *mut _ as *mut c_void,
            &mut lrv as *mut _ as *mut c_void,
            &mut epsv as *mut _ as *mut c_void,
            &mut wdv as *mut _ as *mut c_void,
        ];
        // Per-group LR: split the range into runs of equal multiplier so each run
        // launches with its own scaled lr. Muon parameters (mask) take the Muon path
        // when the mux kernels loaded; AdamW parameters take the AdamW path. The
        // historical fast path (uniform mult, no Muon) is one run — same launches.
        let has_muon = st.muon_mask.iter().any(|&m| m) && muon_ready();
        let has_mult = st.lr_mult.iter().any(|&m| m != 1.0);
        let radius = step.hyperball;
        if has_muon || has_mult || radius > 0.0 {
            let mut pi = lo;
            let mut run_start = lo;
            let mut run_mult = if st.lr_mult.is_empty() { 1.0 } else { st.lr_mult.get(lo).copied().unwrap_or(1.0) };
            let mut run_muon = has_muon && st.muon_mask.get(lo).copied().unwrap_or(false);
            let flush = |st: &OptState, rt: &Runtime, a: usize, b: usize, mult: f32, muon: bool, submitted: &mut bool| {
                if a >= b { return; }
                let o = st.layout[a].off;
                let lp_last = st.layout[b - 1];
                let n_run = (lp_last.off + lp_last.rows * lp_last.cols) - o;
                if n_run == 0 { return; }
                if muon {
                    for pj in a..b {
                        *submitted &= muon_launch(rt, st, pj, step.lr * mult, step.wd);
                    }
                } else {
                    let mut p_p2 = st.dev_p.add(o * 4);
                    let mut p_g2 = st.dev_g.add(o * 4);
                    let mut p_m2 = st.dev_m.add(o * 4);
                    let mut p_v2 = st.dev_v.add(o * 4);
                    let mut nl2 = n_run as i64;
                    let mut b1_2 = step.b1;
                    let mut b2_2 = step.b2;
                    let mut bc1_2 = bc1;
                    let mut bc2_2 = bc2;
                    let mut lr2 = step.lr * mult;
                    let mut eps2 = step.eps;
                    let mut wd2 = step.wd;
                    let mut a2: [*mut c_void; 12] = [
                        &mut p_p2 as *mut _ as *mut c_void,
                        &mut p_g2 as *mut _ as *mut c_void,
                        &mut p_m2 as *mut _ as *mut c_void,
                        &mut p_v2 as *mut _ as *mut c_void,
                        &mut nl2 as *mut _ as *mut c_void,
                        &mut b1_2 as *mut _ as *mut c_void,
                        &mut b2_2 as *mut _ as *mut c_void,
                        &mut bc1_2 as *mut _ as *mut c_void,
                        &mut bc2_2 as *mut _ as *mut c_void,
                        &mut lr2 as *mut _ as *mut c_void,
                        &mut eps2 as *mut _ as *mut c_void,
                        &mut wd2 as *mut _ as *mut c_void,
                    ];
                    *submitted &= launch(rt, rt.opt_adamw, ((n_run.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut a2);
                }
                if radius > 0.0 {
                    for pj in a..b {
                        let lpj = st.layout[pj];
                        // Hyperball applies to 2-D latents only (rows x cols both > 1).
                        if lpj.rows > 1 && lpj.cols > 1 {
                            *submitted &= hyperball_launch(rt, st, lpj.off, lpj.rows * lpj.cols, radius);
                        }
                    }
                }
            };
            while pi < hi {
                let m_pi = if st.lr_mult.is_empty() { 1.0 } else { st.lr_mult.get(pi).copied().unwrap_or(1.0) };
                let mu_pi = has_muon && st.muon_mask.get(pi).copied().unwrap_or(false);
                if pi == lo || m_pi != run_mult || mu_pi != run_muon {
                    flush(&st, rt, run_start, pi, run_mult, run_muon, &mut submitted);
                    run_start = pi;
                    run_mult = m_pi;
                    run_muon = mu_pi;
                }
                pi += 1;
            }
            flush(&st, rt, run_start, hi, run_mult, run_muon, &mut submitted);
        } else if st.opt8 && st.opt8_warmup == 0 {
            let use8 = true;
            if use8 {
}
            let mut p_mq = st.dev_mq.add(off_lo);
            let mut p_vq = st.dev_vq.add(off_lo);
            let mut p_ms = st.dev_mscales;
            let mut p_vs = st.dev_vscales;
            let mut base_l = off_lo as i64;
            let mut args8: [*mut c_void; 15] = [
                &mut p_p as *mut _ as *mut c_void,
                &mut p_g as *mut _ as *mut c_void,
                &mut p_mq as *mut _ as *mut c_void,
                &mut p_vq as *mut _ as *mut c_void,
                &mut p_ms as *mut _ as *mut c_void,
                &mut p_vs as *mut _ as *mut c_void,
                &mut n_l as *mut _ as *mut c_void,
                &mut base_l as *mut _ as *mut c_void,
                &mut b1 as *mut _ as *mut c_void,
                &mut b2 as *mut _ as *mut c_void,
                &mut bc1v as *mut _ as *mut c_void,
                &mut bc2v as *mut _ as *mut c_void,
                &mut lrv as *mut _ as *mut c_void,
                &mut epsv as *mut _ as *mut c_void,
                &mut wdv as *mut _ as *mut c_void,
            ];
            submitted &= launch(rt, rt.opt_adamw8, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args8);
        } else {
            submitted &= launch(rt, rt.opt_adamw, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args);
        }
        let __t_pre_pack = std::time::Instant::now();
        let __t_pack = std::time::Instant::now();
        for pi in lo..hi {
            let lp = st.layout[pi];
            if !lp.ternary {
                continue;
            }
            submitted &= opt_pack_launch(rt, &st, pi);
        }
        if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: pack_wall={:.1}ms", __t_pack.elapsed().as_secs_f64() * 1e3); eprintln!("step: adamw_wall={:.1}ms", __t_pre_pack.elapsed().as_secs_f64() * 1e3); }
        // Warmup bookkeeping: a full-range f32 step counts down; at zero, seed opt8
        // from the resident f32 moments (needs a sync, so do it only when the step
        // itself syncs (defer=false) or on the first deferred full-range step we can
        // still read back safely after launching pack but before returning... packs
        // only touch codes, so moments are stable; still, sync here once).
        if st.opt8 && st.opt8_warmup > 0 && lo == 0 && hi == st.layout.len() && submitted {
            if !defer {
                let _ = hipStreamSynchronize(rt.stream);
            }
            st.opt8_warmup -= 1;
            if st.opt8_warmup == 0 {
                if defer {
                    let _ = hipStreamSynchronize(rt.stream);
                }
                opt8_init_from_device(&mut st, rt);
            }
        }
        // Periodic rescale once opt8 is live: every 50 full steps, grow saturated
        // block scales x2 (moments outgrow the seed range; fixed scales would clip).
        if st.opt8 && st.opt8_warmup == 0 && lo == 0 && hi == st.layout.len() && submitted {
            st.opt8_since_scale += 1;
            if st.opt8_since_scale >= 25 {
                st.opt8_since_scale = 0;
                if defer {
                    let _ = hipStreamSynchronize(rt.stream);
                }
                opt8_rescale(&mut st, rt);
            }
        }
    }
    if defer {
        if submitted {
            add(S_CALLS, 1);
        }
        return submitted;
    }
    let ts0 = Instant::now();
    let okk = submitted && unsafe { hipStreamSynchronize(rt.stream) } == HIP_SUCCESS;
    add(S_SYNC_NS, ts0.elapsed().as_nanos() as u64);
    if okk {
        add(S_CALLS, 1);
    }
    okk
}

pub(crate) unsafe fn opt_pack_launch(rt: &Runtime, st: &OptState, pi: usize) -> bool {
    let lp = st.layout[pi];
    let pk = &st.packed[pi];
    if lp.rows == 0 || lp.cols == 0 || !lp.ternary {
        return false;
    }
    let block = 256u32.min(lp.cols.max(32) as u32).max(32);
    unsafe {
        let mut p_lat = st.dev_p.add(lp.off * 4);
        let mut p_rowsum = st.dev_rowsum;
        let mut rows_i = lp.rows as c_int;
        let mut cols_i = lp.cols as c_int;
        let mut args3: [*mut c_void; 4] = [
            &mut p_lat as *mut _ as *mut c_void,
            &mut p_rowsum as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.opt_rowsum, (lp.rows as u32, 1, 1), (block, 1, 1), &mut args3) {
            return false;
        }
        let mut p_scale = st.dev_scales.add(pk.scale_off * 4);
        let mut args2: [*mut c_void; 4] = [
            &mut p_rowsum as *mut _ as *mut c_void,
            &mut p_scale as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
        ];
        if !launch(rt, rt.opt_scale, (1, 1, 1), (block, 1, 1), &mut args2) {
            return false;
        }
        let mut p_codes = st.dev_codes.add(pk.codes_off);
        let mut p_pos = st.dev_pos.add(pk.pos_off * 8);
        let mut p_neg = st.dev_neg.add(pk.neg_off * 8);
        let mut args6: [*mut c_void; 6] = [
            &mut p_lat as *mut _ as *mut c_void,
            &mut p_codes as *mut _ as *mut c_void,
            &mut p_pos as *mut _ as *mut c_void,
            &mut p_neg as *mut _ as *mut c_void,
            &mut p_scale as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
        ];
        // kernel takes 7 args: append cols via a 7-slot array
        let mut args7: [*mut c_void; 7] = [
            &mut p_lat as *mut _ as *mut c_void,
            &mut p_codes as *mut _ as *mut c_void,
            &mut p_pos as *mut _ as *mut c_void,
            &mut p_neg as *mut _ as *mut c_void,
            &mut p_scale as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
        ];
        let _ = &mut args6;
        let full_pack = std::env::var_os("AAIE_FULL_PACK").is_some();
        if !full_pack && !rt.opt_pack_codes.is_null() {
            let mut args5: [*mut c_void; 5] = [
                &mut p_lat as *mut _ as *mut c_void,
                &mut p_codes as *mut _ as *mut c_void,
                &mut p_scale as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            launch(rt, rt.opt_pack_codes, (lp.rows as u32, 1, 1), (block, 1, 1), &mut args5)
        } else {
            launch(rt, rt.opt_pack, (lp.rows as u32, 1, 1), (block, 1, 1), &mut args7)
        }
    }
}

/// Download device Muon momentum buffers for the parameters with `muon_mask` set.
/// Non-Muon parameters yield `None` in the parallel vector (callers skip them).
pub fn opt_download_muon() -> Vec<Option<Vec<f32>>> {
    let Some(rt) = runtime() else { return Vec::new() };
    let Ok(st) = rt.opt_state.lock() else { return Vec::new() };
    if !st.seeded || st.muon_mask.is_empty() {
        return vec![None; st.layout.len()];
    }
    if unsafe { hipStreamSynchronize(rt.stream) } != HIP_SUCCESS {
        return vec![None; st.layout.len()];
    }
    let mut out: Vec<Option<Vec<f32>>> = Vec::with_capacity(st.layout.len());
    for (pi, lp) in st.layout.iter().enumerate() {
        if !st.muon_mask.get(pi).copied().unwrap_or(false) || st.dev_mu_buffer.is_null() {
            out.push(None);
            continue;
        }
        let n = lp.rows * lp.cols;
        let mut buf = vec![0.0f32; n];
        let okk = unsafe {
            hipMemcpy(buf.as_mut_ptr() as *mut c_void, st.dev_mu_buffer.add(lp.off * 4), n * 4, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS
        };
        out.push(okk.then_some(buf));
    }
    out
}

/// Download latents for parameters `[lo, hi)` (flat, concatenated). Host `out` gets one
/// slice per parameter in the range.
pub fn opt_download_latents(lo: usize, hi: usize, out: &mut [&mut [f32]]) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded || hi > st.layout.len() || out.len() != hi - lo {
        return false;
    }
    if unsafe { hipStreamSynchronize(rt.stream) } != HIP_SUCCESS {
        return false;
    }
    let mut okk = true;
    for (k, pi) in (lo..hi).enumerate() {
        let lp = st.layout[pi];
        let n = lp.rows * lp.cols;
        if out[k].len() != n {
            return false;
        }
        unsafe {
            let stt = hipMemcpy(
                out[k].as_mut_ptr() as *mut c_void,
                st.dev_p.add(lp.off * 4),
                n * 4,
                HIP_MEMCPY_DEVICE_TO_HOST,
            );
            okk &= stt == HIP_SUCCESS;
        }
    }
    okk
}

/// Download flat moments `(m, v)` for parameters `[lo, hi)`.
pub fn opt_download_moments(lo: usize, hi: usize, m_out: &mut [&mut [f32]], v_out: &mut [&mut [f32]]) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded || hi > st.layout.len() || m_out.len() != hi - lo || v_out.len() != hi - lo {
        return false;
    }
    if unsafe { hipStreamSynchronize(rt.stream) } != HIP_SUCCESS {
        return false;
    }
    let mut okk = true;
    for (k, pi) in (lo..hi).enumerate() {
        let lp = st.layout[pi];
        let n = lp.rows * lp.cols;
        if m_out[k].len() != n || v_out[k].len() != n {
            return false;
        }
        unsafe {
            if st.opt8 && st.opt8_warmup == 0 {
                // Dequantize on the host from the int8/uint8 buffers (download is rare).
                let mut mq = vec![0i8; n];
                let mut vq = vec![0u8; n];
                // Per-block scales (2048): fetch the handful of blocks overlapping [off, off+n).
                let b0 = lp.off >> 11;
                let b1 = (lp.off + n + 2047) >> 11;
                let nb = (b1 - b0).max(1);
                let mut ms = vec![0.0f32; nb];
                let mut vs = vec![0.0f32; nb];
                okk &= hipMemcpy(mq.as_mut_ptr() as *mut c_void, st.dev_mq.add(lp.off), n, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
                okk &= hipMemcpy(vq.as_mut_ptr() as *mut c_void, st.dev_vq.add(lp.off), n, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
                okk &= hipMemcpy(ms.as_mut_ptr() as *mut c_void, st.dev_mscales.add(b0 * 4), nb * 4, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
                okk &= hipMemcpy(vs.as_mut_ptr() as *mut c_void, st.dev_vscales.add(b0 * 4), nb * 4, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
                for i in 0..n {
                    let b = ((lp.off + i) >> 11) - b0;
                    m_out[k][i] = mq[i] as f32 * ms[b];
                    v_out[k][i] = vq[i] as f32 * vs[b];
                }
            } else {
                okk &= hipMemcpy(m_out[k].as_mut_ptr() as *mut c_void, st.dev_m.add(lp.off * 4), n * 4, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
                okk &= hipMemcpy(v_out[k].as_mut_ptr() as *mut c_void, st.dev_v.add(lp.off * 4), n * 4, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
            }
        }
    }
    okk
}

/// Download the packed codes/planes/scale produced for parameter `pi` by the last pack.
/// The caller compares with the CPU `TernaryWeights` fields.
pub fn opt_download_packed(pi: usize) -> Option<(Vec<u8>, Vec<u64>, Vec<u64>, f32)> {
    let rt = runtime()?;
    let st = rt.opt_state.lock().ok()?;
    if !st.seeded || pi >= st.layout.len() {
        return None;
    }
    let lp = st.layout[pi];
    let pk = &st.packed[pi];
    if !lp.ternary {
        return None;
    }
    if unsafe { hipStreamSynchronize(rt.stream) } != HIP_SUCCESS {
        return None;
    }
    let codes_len = lp.rows * lp.cols.div_ceil(4);
    let planes_len = lp.rows * lp.cols.div_ceil(64);
    let mut codes = vec![0u8; codes_len];
    let mut pos = vec![0u64; planes_len];
    let mut neg = vec![0u64; planes_len];
    let mut scale = 0.0f32;
    unsafe {
        if hipMemcpy(codes.as_mut_ptr() as *mut c_void, st.dev_codes.add(pk.codes_off), codes_len, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
        if hipMemcpy(pos.as_mut_ptr() as *mut u64 as *mut c_void, st.dev_pos.add(pk.pos_off * 8), planes_len * 8, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
        if hipMemcpy(neg.as_mut_ptr() as *mut u64 as *mut c_void, st.dev_neg.add(pk.neg_off * 8), planes_len * 8, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
        if hipMemcpy(&mut scale as *mut f32 as *mut c_void, st.dev_scales.add(pk.scale_off * 4), 4, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
    }
    Some((codes, pos, neg, scale))
}

/// Whether the resident optimizer buffers hold `total` flat elements with this layout
/// fingerprint (parameter count + total). Used to avoid a re-seed every step.
pub fn opt_seeded() -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(st) = rt.opt_state.lock() else { return false };
    st.seeded
}

/// Upload the whole flat gradient vector (all parameters, traversal order) in one copy.
pub fn opt_upload_grad_flat(grad: &[f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded || grad.len() != st.n {
        return false;
    }
    let t = Instant::now();
    let okk = unsafe {
        hipMemcpy(st.dev_g, grad.as_ptr() as *const c_void, st.n * 4, HIP_MEMCPY_HOST_TO_DEVICE) == HIP_SUCCESS
    };
    if okk {
        add(S_H2D_NS, t.elapsed().as_nanos() as u64);
        add(S_H2D_BYTES, (st.n * 4) as u64);
    }
    okk
}

/// Download the whole flat latent vector (all parameters, traversal order) in one copy.
pub fn opt_download_latents_flat(out: &mut [f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded || out.len() != st.n {
        return false;
    }
    if unsafe { hipStreamSynchronize(rt.stream) } != HIP_SUCCESS {
        return false;
    }
    let t = Instant::now();
    let okk = unsafe {
        hipMemcpy(out.as_mut_ptr() as *mut c_void, st.dev_p, st.n * 4, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS
    };
    if okk {
        add(S_D2H_NS, t.elapsed().as_nanos() as u64);
        add(S_D2H_BYTES, (st.n * 4) as u64);
    }
    okk
}

/// Download every ternary parameter's packed codes/planes/scale in four flat copies.
/// Returns one `(codes, pos, neg, scale)` per parameter index (dense ones are empty).
pub fn opt_download_all_packed() -> Option<Vec<(Vec<u8>, Vec<u64>, Vec<u64>, f32)>> {
    let rt = runtime()?;
    let st = rt.opt_state.lock().ok()?;
    if !st.seeded {
        return None;
    }
    if unsafe { hipStreamSynchronize(rt.stream) } != HIP_SUCCESS {
        return None;
    }
    let codes_total: usize = st.packed.iter().map(|pk| pk.codes_off).max().unwrap_or(0);
    let _ = codes_total;
    let mut out: Vec<(Vec<u8>, Vec<u64>, Vec<u64>, f32)> = Vec::with_capacity(st.layout.len());
    for (lp, pk) in st.layout.iter().zip(st.packed.iter()) {
        if lp.ternary {
            out.push((
                vec![0u8; lp.rows * lp.cols.div_ceil(4)],
                vec![0u64; lp.rows * lp.cols.div_ceil(64)],
                vec![0u64; lp.rows * lp.cols.div_ceil(64)],
                0.0f32,
            ));
        } else {
            out.push((Vec::new(), Vec::new(), Vec::new(), 0.0));
        }
        let _ = pk;
    }
    // One flat copy per kind into scratch vectors, then split by offsets. The flat
    // arrays are laid out in parameter order with align_up gaps; recompute the same
    // offsets from the layout (identical arithmetic to opt_seed).
    let (mut coff, mut poff, mut soff) = (0usize, 0usize, 0usize);
    // Flat sizes: last ternary parameter's offset + its byte length.
    let (mut codes_len, mut planes_len) = (0usize, 0usize);
    for (lp, pk) in st.layout.iter().zip(st.packed.iter()) {
        if lp.ternary {
            codes_len = pk.codes_off + lp.rows * lp.cols.div_ceil(4);
            planes_len = pk.pos_off + lp.rows * lp.cols.div_ceil(64);
        }
    }
    let mut flat_codes = vec![0u8; codes_len];
    let mut flat_pos = vec![0u64; planes_len];
    let mut flat_neg = vec![0u64; planes_len];
    let mut scales = vec![0f32; st.packed.iter().map(|p| p.scale_off + 1).max().unwrap_or(0)];
    unsafe {
        let t = Instant::now();
        if hipMemcpy(flat_codes.as_mut_ptr() as *mut c_void, st.dev_codes, flat_codes.len(), HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
        add(S_D2H_NS, t.elapsed().as_nanos() as u64);
        let t = Instant::now();
        if hipMemcpy(flat_pos.as_mut_ptr() as *mut u64 as *mut c_void, st.dev_pos, flat_pos.len() * 8, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
        add(S_D2H_NS, t.elapsed().as_nanos() as u64);
        let t = Instant::now();
        if hipMemcpy(flat_neg.as_mut_ptr() as *mut u64 as *mut c_void, st.dev_neg, flat_neg.len() * 8, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
        add(S_D2H_NS, t.elapsed().as_nanos() as u64);
        if hipMemcpy(scales.as_mut_ptr() as *mut c_void, st.dev_scales, scales.len() * 4, HIP_MEMCPY_DEVICE_TO_HOST) != HIP_SUCCESS {
            return None;
        }
    }
    for (i, lp) in st.layout.iter().enumerate() {
        if !lp.ternary {
            continue;
        }
        let pk = &st.packed[i];
        let clen = lp.rows * lp.cols.div_ceil(4);
        let plen = lp.rows * lp.cols.div_ceil(64);
        out[i].0.copy_from_slice(&flat_codes[pk.codes_off..pk.codes_off + clen]);
        out[i].1.copy_from_slice(&flat_pos[pk.pos_off..pk.pos_off + plen]);
        out[i].2.copy_from_slice(&flat_neg[pk.neg_off..pk.neg_off + plen]);
        out[i].3 = scales[pk.scale_off];
        let _ = (coff, poff, soff);
        coff = pk.codes_off; poff = pk.pos_off; soff = pk.scale_off;
    }
    Some(out)
}

/// Whether the device optimizer is enabled (env `AAIE_NO_GPU_OPT=1` forces the CPU path).
pub fn opt_enabled() -> bool {
    std::env::var_os("AAIE_NO_GPU_OPT").is_none()
}
