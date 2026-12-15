// split from hip.rs
use super::*;
use super::block_bwd::{try_block_backward};
use super::decode::{invalidate_decode};
use super::init::{hsaco_block_path, resolve, runtime};
use super::launch::{launch, wmma_block_launch};
use super::runtime::{BlockKernels, S_ALLOC_NS, S_CALLS, S_D2H_BYTES, S_D2H_NS, S_H2D_BYTES, S_H2D_NS, S_SYNC_NS, add, align_up, get, grow_dev, grow_pinned};
pub(crate) unsafe fn load_block_kernels(arch: &str) -> BlockKernels {
    let Some(path) = hsaco_block_path(arch) else {
        return BlockKernels::empty();
    };
    let Ok(cpath) = CString::new(path) else {
        return BlockKernels::empty();
    };
    let mut module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut module, cpath.as_ptr()) } != HIP_SUCCESS || module.is_null() {
        return BlockKernels::empty();
    }
    let get = |name: &str| unsafe { resolve(module, name) }.unwrap_or_else(|_| std::ptr::null_mut());
    let mut blk = BlockKernels {
        module,
        rms_fwd: get("aaie_blk_rms_fwd"),
        rms_bwd_dx: get("aaie_blk_rms_bwd_dx"),
        rms_bwd_dw: get("aaie_blk_rms_bwd_dw"),
        mixer_zv: get("aaie_blk_mixer_zv"),
        mixer_step: get("aaie_blk_mixer_step"),
        front_step: get("aaie_blk_front_step"),
        silu_quantize: get("aaie_blk_silu_quantize"),
        gemv1: get("aaie_blk_gemv1"),
        step_mega: get("aaie_blk_step_mega"),
        fwht_gain: get("aaie_blk_fwht_gain"),
        fwht_scale: get("aaie_blk_fwht_scale"),
        rms_fwd_lds: get("aaie_blk_rms_fwd_lds"),
        rms_bwd_dx_lds: get("aaie_blk_rms_bwd_dx_lds"),
        fwht_gain_lds: get("aaie_blk_fwht_gain_lds"),
        fwht_scale_lds: get("aaie_blk_fwht_scale_lds"),
        add2: get("aaie_blk_add2"),
        mul_gain: get("aaie_blk_mul_gain"),
        silu: get("aaie_blk_silu"),
        silu_bwd: get("aaie_blk_silu_bwd"),
        quantize: get("aaie_blk_quantize"),
        gemm: get("aaie_blk_gemm"),
        gemm_wmma: get("aaie_blk_gemm_wmma"),
        bwd_dx: get("aaie_blk_bwd_dx"),
        bwd_dx_wmma: get("aaie_blk_bwd_dx_wmma"),
        gemm_tn8: get("aaie_blk_gemm_tn8"),
        gemm_tn8_sk: get("aaie_blk_gemm_tn8_sk"),
        dv_dz: get("aaie_blk_dv_dz"),
        conv_dw: get("aaie_blk_conv_dw"),
        conv_dx_gate: get("aaie_blk_conv_dx_gate"),
        conv_dx_val: get("aaie_blk_conv_dx_val"),
        gain_dw: get("aaie_blk_gain_dw"),
        sel_fwd: get("aaie_blk_sel_fwd"),
        mixer_zv_gated: get("aaie_blk_mixer_zv_gated"),
        conv_dw_gated: get("aaie_blk_conv_dw_gated"),
        conv_dx_gate_gated: get("aaie_blk_conv_dx_gate_gated"),
        sel_bwd: get("aaie_blk_sel_bwd"),
    };
    // A module with any missing symbol is unusable; report it as absent so the caller falls back.
    if blk.rms_fwd.is_null()
        || blk.rms_bwd_dx.is_null()
        || blk.rms_bwd_dw.is_null()
        || blk.mixer_zv.is_null()
        || blk.fwht_gain.is_null()
        || blk.fwht_scale.is_null()
        || blk.add2.is_null()
        || blk.mul_gain.is_null()
        || blk.silu.is_null()
        || blk.silu_bwd.is_null()
        || blk.quantize.is_null()
        || blk.gemm.is_null()
        || blk.bwd_dx.is_null()
        || blk.gemm_tn8.is_null()
        || blk.dv_dz.is_null()
        || blk.conv_dw.is_null()
        || blk.conv_dx_gate.is_null()
        || blk.conv_dx_val.is_null()
        || blk.gain_dw.is_null()
    {
        blk.module = std::ptr::null_mut();
        blk.rms_fwd = std::ptr::null_mut();
    }
    blk
}

/// Per-block device storage. Activations written by the forward call stay resident in the block's
/// slot until its backward call reads them, so backward uploads no activations.
pub(crate) struct BlockSlot {
    pub(crate) dev: HipDevicePtr,
    pub(crate) cap: usize,
    pub(crate) host: *mut u8,
    pub(crate) cap_host: usize,
    pub(crate) pinned: bool,
    /// Decode (single-token) state: dense weights staged in this slot, ring history seeded,
    /// and the ring step counter. Reset by `invalidate_decode` on sequence reset/restore.
    pub(crate) decode_weights_ready: bool,
    pub(crate) decode_seeded: bool,
    pub(crate) decode_step: usize,
}

impl BlockSlot {
    pub(crate) const fn empty() -> Self {
        Self {
            dev: std::ptr::null_mut(),
            cap: 0,
            host: std::ptr::null_mut(),
            cap_host: 0,
            pinned: true,
            decode_weights_ready: false,
            decode_seeded: false,
            decode_step: 0,
        }
    }

    /// SAFETY: caller must hold the owning `BlockBuf` mutex.
    pub(crate) unsafe fn prepare(&mut self, need: usize) -> bool {
        unsafe {
            if self.prepare_capped(need, need) {
                true
            } else {
                false
            }
        }
    }

    /// Like `prepare`, but the pinned host staging grows only to `host_need` bytes.
    ///
    /// Why: the host staging is written only in the input segments [0..in_end) (uploads)
    /// and the download tail starting at `in_end`, never across the whole device layout.
    /// Growing pinned to the full fused layout (718 MB x 8 slots) exhausted the driver's
    /// pinned pool and the next small hipHostMalloc returned hip=719, poisoning the step.
    /// SAFETY: caller must hold the owning `BlockBuf` mutex.
    pub(crate) unsafe fn prepare_capped(&mut self, need: usize, host_need: usize) -> bool {
        unsafe {
            if std::env::var_os("AAIE_GROW_PROBE").is_some() {
                let old = self.dev;
                let oldcap = self.cap;
                let ok = grow_dev(&mut self.dev, &mut self.cap, need.max(1));
                eprintln!("growprobe slotdev need={} oldcap={} ok={} new={:p} old={:p}", need, oldcap, ok, self.dev, old);
            }
            if !grow_dev(&mut self.dev, &mut self.cap, need.max(1)) {
                return false;
            }
            if self.pinned && !grow_pinned(&mut self.host, &mut self.cap_host, host_need.max(1)) {
                self.pinned = false;
            }
            true
        }
    }
}

unsafe impl Send for BlockSlot {}

/// One slot per block. Slots are grown only and indexed by block position in the model.
pub(crate) struct BlockBuf {
    pub(crate) slots: Vec<BlockSlot>,
}

impl BlockBuf {
    pub(crate) fn empty() -> Self {
        Self { slots: Vec::new() }
    }

    /// SAFETY: caller must hold the mutex.
    pub(crate) unsafe fn slot(&mut self, idx: usize) -> Option<&mut BlockSlot> {
        while self.slots.len() <= idx {
            self.slots.push(BlockSlot::empty());
        }
        self.slots.get_mut(idx)
    }
}

/// Weights of one residual block, as slices. `*_codes` are the packed trits of the MLP layers.
#[derive(Clone, Copy)]
pub struct BlockDenseDev {
    pub n1_w: HipDevicePtr,
    pub gate_w: HipDevicePtr,
    pub val_w: HipDevicePtr,
    pub gain_w: HipDevicePtr,
    pub sel_w: HipDevicePtr,
    pub n2_w: HipDevicePtr,
}

pub struct BlockWeights<'a> {
    /// Input-dependent tap gate `u [TAPS, dim]`, host copy (`None` = plain conv).
    /// In resident mode the device-accurate pointer lives in `dense_dev.sel_w`.
    pub sel_w: Option<&'a [f32]>,
    pub tap_gate: bool,
    /// Resident packed codes (from the device optimizer pack), forwarded instead of the host
    /// codes when present. `None` keeps the host upload, bit-identical to the old path.
    pub up_codes_dev: Option<HipDevicePtr>,
    pub down_codes_dev: Option<HipDevicePtr>,
    /// Same codes as one packed device option for the backward path.
    pub up_down_codes_dev: Option<(HipDevicePtr, HipDevicePtr)>,
    /// Resident flat latent pointers for dense weights, when supplied by resident training.
    /// `None` keeps the host upload in the in-block staging segment.
    pub dense_dev: Option<BlockDenseDev>,
    /// Device pointer to this layer's absmean scale in the optimizer buffers (resident path).
    /// `None` -> the host `up_scale`/`down_scale` f32 below is passed instead.
    pub up_scale_dev: Option<HipDevicePtr>,
    pub down_scale_dev: Option<HipDevicePtr>,
    pub up_scale: f32,
    pub down_scale: f32,
    pub n1_w: &'a [f32],
    pub eps: f32,
    pub gate_w: &'a [f32],
    pub val_w: &'a [f32],
    pub gain: &'a [f32],
    pub n2_w: &'a [f32],
    pub up_codes: &'a [u8],
    pub down_codes: &'a [u8],
}

/// Gradients produced by [`try_block_backward`]; shapes mirror the block parameters.
pub struct BlockGrads {
    pub dx: Tensor,
    pub n1_dw: Vec<f32>,
    pub gate_dw: Vec<f32>,
    pub val_dw: Vec<f32>,
    pub gain_dw: Vec<f32>,
    pub n2_dw: Vec<f32>,
    pub up_dw: Vec<f32>,
    pub down_dw: Vec<f32>,
    /// Tap-gate gradient (empty when plain conv).
    pub sel_dw: Vec<f32>,
}

/// Device segment layout of one block slot. `td` = tokens*dim, `tf` = tokens*d_ff elements.
pub(crate) struct BlockLayout {
    pub(crate) in_x: usize,
    pub(crate) n1w: usize,
    pub(crate) gatew: usize,
    pub(crate) valw: usize,
    pub(crate) gain: usize,
    pub(crate) selw: usize,
    pub(crate) n2w: usize,
    pub(crate) up_codes: usize,
    pub(crate) down_codes: usize,
    pub(crate) offs: usize,
    pub(crate) a: usize,
    pub(crate) z1: usize,
    pub(crate) rms1: usize,
    pub(crate) mz: usize,
    pub(crate) v: usize,
    pub(crate) gate: usize,
    pub(crate) had: usize,
    pub(crate) m: usize,
    pub(crate) h1: usize,
    pub(crate) n2out: usize,
    pub(crate) z2: usize,
    pub(crate) rms2: usize,
    pub(crate) acts_up: usize,
    pub(crate) sel_cache: usize,
    pub(crate) scales_up: usize,
    pub(crate) hup: usize,
    pub(crate) gact: usize,
    pub(crate) acts_down: usize,
    pub(crate) scales_down: usize,
    pub(crate) fout: usize,
    pub(crate) out: usize,
    // backward segments / scratch
    pub(crate) dg: usize,
    pub(crate) dh_acts: usize,
    pub(crate) dn2: usize,
    pub(crate) dhblk: usize,
    pub(crate) dhmix: usize,
    pub(crate) dv: usize,
    pub(crate) dz: usize,
    pub(crate) da: usize,
    pub(crate) tmp: usize,
    pub(crate) dr: usize,
    pub(crate) gselw: usize,
    // gradient outputs
    pub(crate) g_n1w: usize,
    pub(crate) g_gatew: usize,
    pub(crate) g_valw: usize,
    pub(crate) g_gain: usize,
    pub(crate) g_n2w: usize,
    pub(crate) g_up: usize,
    pub(crate) g_down: usize,
    pub(crate) g_dx: usize,
    pub(crate) dwpart: usize,
    pub(crate) in_end: usize,
    pub(crate) dev_end: usize,
}

/// LDS row kernels serve power-of-two dims 64..=2048 (shared row fits). Else serial is used.
pub(crate) fn lds_rows_ok(dim: usize) -> bool {
    // AAIE_NO_LDS_RMS=1: force scalar rms/fwht kernels (fused hip=719 isolation probe).
    // The LDS row kernels are the first launches after gather in the fused path; forcing
    // scalar selects the serial fallbacks so a fault in gather execution separates from
    // a fault in the LDS launch itself. Bench-only, default off.
    if std::env::var_os("AAIE_NO_LDS_RMS").is_some() { return false; }
    dim.is_power_of_two() && dim >= 64 && dim <= 2048
}
pub(crate) fn lds_block(dim: usize) -> u32 { if dim >= 256 { 256 } else { 64 } }


pub(crate) fn block_layout(tokens: usize, dim: usize, d_ff: usize, taps: usize) -> BlockLayout {
    let td = tokens * dim * 4;
    let tf = tokens * d_ff * 4;
    let mut cur = 0usize;
    macro_rules! seg {
        ($bytes:expr) => {{
            let o = cur;
            cur += align_up($bytes.max(1));
            o
        }};
    }
    // Upload segments first, so one contiguous copy starting at offset 0 carries them all.
    let in_x = seg!(td);
    let n1w = seg!(dim * 4);
    let gatew = seg!(dim * taps * 4);
    let valw = seg!(dim * taps * 4);
    let gain = seg!(dim * 4);
    let selw = seg!(taps * dim * 4);
    let n2w = seg!(dim * 4);
    let up_codes = seg!(d_ff * dim.div_ceil(4));
    let down_codes = seg!(dim * d_ff.div_ceil(4));
    let offs = seg!(taps * 4);
    let in_end = cur;
    // Activations that must survive forward -> backward.
    let a = seg!(td);
    let z1 = seg!(td);
    let rms1 = seg!(tokens * 4);
    let mz = seg!(td);
    let v = seg!(td);
    let gate = seg!(td);
    let had = seg!(td);
    let m = seg!(td);
    let h1 = seg!(td);
    let n2out = seg!(td);
    let z2 = seg!(td);
    let rms2 = seg!(tokens * 4);
    let acts_up = seg!(tokens * dim);
    let sel_cache = seg!(tokens * taps * 4);
    let scales_up = seg!(tokens * 4);
    let hup = seg!(tf);
    let gact = seg!(tf);
    let acts_down = seg!(tokens * d_ff);
    let scales_down = seg!(tokens * 4);
    let fout = seg!(td);
    let out = seg!(td);
    // Backward scratch.
    let dg = seg!(tf);
    let dh_acts = seg!(tf);
    let dn2 = seg!(td);
    let dhblk = seg!(td);
    let dhmix = seg!(td);
    let dv = seg!(tf.max(td));
    let dz = seg!(td);
    let da = seg!(td);
    let tmp = seg!(td);
    let dr = seg!(tokens * taps * 4);
    let gselw = seg!(taps * dim * 4);
    // Gradient outputs (downloaded segment by segment).
    let g_n1w = seg!(dim * 4);
    let g_gatew = seg!(dim * taps * 4);
    let g_valw = seg!(dim * taps * 4);
    let g_gain = seg!(dim * 4);
    let g_n2w = seg!(dim * 4);
    let g_up = seg!(d_ff * dim * 4);
    let g_down = seg!(dim * d_ff * 4);
    let g_dx = seg!(td);
    let mat = (d_ff * dim * 4).max(1);
    let dwpart = seg!(4 * mat);
    BlockLayout {
        in_x,
        n1w,
        gatew,
        valw,
        gain,
        selw,
        n2w,
        up_codes,
        down_codes,
        offs,
        a,
        z1,
        rms1,
        mz,
        v,
        gate,
        had,
        m,
        h1,
        n2out,
        z2,
        rms2,
        acts_up,
        sel_cache,
        scales_up,
        hup,
        gact,
        acts_down,
        scales_down,
        fout,
        out,
        dg,
        dh_acts,
        dn2,
        dhblk,
        dhmix,
        dv,
        dz,
        da,
        tmp,
        dr,
        gselw,
        g_n1w,
        g_gatew,
        g_valw,
        g_gain,
        g_n2w,
        g_up,
        g_down,
        g_dx,
        dwpart,
        in_end,
        dev_end: cur,
    }
}

pub(crate) fn hip_block_debug_fail(place: &str, code: i32) {
    if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {
        eprintln!("block fail {place}: hip={code}");
    }
}

pub(crate) fn block_dims_ok(x: &Tensor, w: &BlockWeights<'_>, taps: usize) -> bool {
    x.rank() == 2
        && x.rows() > 0
        && x.cols() > 0
        && x.cols().is_power_of_two()
        && x.cols() % 4 == 0
        && w.n1_w.len() == x.cols()
        && w.n2_w.len() == x.cols()
        && w.gain.len() == x.cols()
        && w.gate_w.len() == x.cols() * taps
        && w.val_w.len() == x.cols() * taps
        && !w.up_codes.is_empty()
        && !w.down_codes.is_empty()
}

/// d_ff is recoverable from the up codes only through the caller's shapes, so the caller passes
/// the block dimensions explicitly. `offs` are the tap offsets (tap 0 = 0) as `i32`.
#[allow(clippy::too_many_arguments)]
pub fn try_block_forward(
    slot_idx: usize,
    x: &Tensor,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
) -> Option<Tensor> {
    block_forward_res_seg(slot_idx, x, w, offs, d_ff, None, false, 0)
}

/// Forward with a device-resident input (previous block's `out` segment or the embed gather)
/// and/or a deferred final synchronize. `Some(dev_ptr)` replaces the host input upload and
/// the codes uploads; the caller owns the synchronize when `defer` is set.
#[allow(clippy::too_many_arguments)]
pub fn block_forward_res(
    slot_idx: usize,
    x: &Tensor,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
    dev_in_codes: Option<(HipDevicePtr, HipDevicePtr, HipDevicePtr, HipDevicePtr, HipDevicePtr)>,
    defer: bool,
) -> Option<Tensor> {
    block_forward_res_seg(slot_idx, x, w, offs, d_ff, dev_in_codes, defer, 0)
}

#[allow(clippy::too_many_arguments)]
pub fn block_forward_res_seg(
    slot_idx: usize,
    x: &Tensor,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
    dev_in_codes: Option<(HipDevicePtr, HipDevicePtr, HipDevicePtr, HipDevicePtr, HipDevicePtr)>,
    defer: bool,
    seg_len: usize,
) -> Option<Tensor> {
    let rt = runtime()?;
    if !rt.blk.present() {
        return None;
    }
    let seg_i = seg_len as i32;
    let taps = offs.len();
    if !block_dims_ok(x, w, taps) || d_ff == 0 {
        return None;
    }
    let (tokens, dim) = (x.rows(), x.cols());
    if w.up_codes.len() != d_ff * dim.div_ceil(4) || w.down_codes.len() != dim * d_ff.div_ceil(4) {
        return None;
    }
    let lay = block_layout(tokens, dim, d_ff, taps);
    let td_bytes = tokens * dim * 4;
    let need = lay.dev_end.max(lay.in_end + td_bytes);

    let mut blocks = rt.blocks.lock().ok()?;
    // SAFETY: sizes come from the caller's slices and are checked against the layout above; the
    // slot stays locked for the whole call and every HIP status is checked.
    unsafe {
        let slot = blocks.slot(slot_idx)?;
        let t_alloc = Instant::now();
        // Host staging extent: upload segments [0..in_end) plus the output download tail at
        // in_end (td_bytes). Never the full device layout (see prepare_capped).
        let host_need = lay.in_end + td_bytes;
        if !slot.prepare_capped(need, host_need) || !slot.pinned {
            if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() { eprintln!("block fail prepare: need={need} cap={} pinned={} host_null={}", slot.cap, slot.pinned, slot.host.is_null()); }
            return None;
        }
        add(S_ALLOC_NS, t_alloc.elapsed().as_nanos() as u64);
        let async_mode = !rt.stream.is_null() && !rt.force_sync;
        let base_h = slot.host;
        let copy_in = |dst_off: usize, src: *const u8, n: usize, base_h: *mut u8| {
            std::ptr::copy_nonoverlapping(src, base_h.add(dst_off), n);
        };
        // Resident inputs: when `dev_in_codes` is set, the block input lives in the previous
        // block's `out` segment and the codes in the optimizer pack buffers — all three
        // uploads are skipped; the scalar weights still upload.
        let (dev_in, dev_upc, dev_downc, dev_up_scale, dev_down_scale) = match dev_in_codes {
            Some((a, b, c, d, e)) if !a.is_null() && !b.is_null() && !c.is_null() && !d.is_null() && !e.is_null() => (Some(a), Some(b), Some(c), Some(d), Some(e)),
            _ => (None, None, None, None, None),
        };
        if dev_in.is_none() {
            copy_in(lay.in_x, x.data.as_ptr() as *const u8, td_bytes, base_h);
        }
        if w.dense_dev.is_none() {
            copy_in(lay.n1w, w.n1_w.as_ptr() as *const u8, dim * 4, base_h);
            copy_in(lay.gatew, w.gate_w.as_ptr() as *const u8, dim * taps * 4, base_h);
            copy_in(lay.valw, w.val_w.as_ptr() as *const u8, dim * taps * 4, base_h);
            copy_in(lay.gain, w.gain.as_ptr() as *const u8, dim * 4, base_h);
            if let Some(s) = w.sel_w { copy_in(lay.selw, s.as_ptr() as *const u8, taps * dim * 4, base_h); }
            copy_in(lay.n2w, w.n2_w.as_ptr() as *const u8, dim * 4, base_h);
        }
        if dev_upc.is_none() {
            copy_in(lay.up_codes, w.up_codes.as_ptr(), w.up_codes.len(), base_h);
        }
        if dev_downc.is_none() {
            copy_in(lay.down_codes, w.down_codes.as_ptr(), w.down_codes.len(), base_h);
        }
        copy_in(lay.offs, offs.as_ptr() as *const u8, taps * 4, base_h);

        // Upload span: everything up to the last segment we actually staged. With a
        // resident input (dev_in) the [tokens,dim] tensor is skipped, so the span starts
        // at the scalar weights instead of re-sending in_end bytes of holes/stale data.
        let up_end = {
            let mut e = lay.offs + align_up(taps * 4);
            if w.dense_dev.is_none() {
                e = e.max(lay.n2w + align_up(dim * 4));
            }
            if dev_upc.is_none() { e = e.max(lay.up_codes + align_up(w.up_codes.len())); }
            if dev_downc.is_none() { e = e.max(lay.down_codes + align_up(w.down_codes.len())); }
            if dev_in.is_none() { e = e.max(lay.in_x + td_bytes); }
            e
        };
        let t_h2d = Instant::now();
        // CRITICAL (session 33): the span starts at 0, which INCLUDES in_x [0..td]. With a
        // resident input the host staging for in_x is stale/zeros (copy_in skipped), so this
        // copy would overwrite the device-resident input (embed gather) with zeros. Upload
        // from the first staged segment after in_x instead; in_x is staged only when
        // dev_in.is_none() (then its host copy is fresh and the span must start at 0).
        let up_start = if dev_in.is_some() { align_up(td_bytes) } else { 0 };
        let h2d_st = if async_mode {
            hipMemcpyAsync((slot.dev as *mut u8).add(up_start) as *mut c_void, base_h.add(up_start) as *const c_void, up_end.saturating_sub(up_start), HIP_MEMCPY_HOST_TO_DEVICE, rt.stream)
        } else {
            hipMemcpy((slot.dev as *mut u8).add(up_start) as *mut c_void, base_h.add(up_start) as *const c_void, up_end.saturating_sub(up_start), HIP_MEMCPY_HOST_TO_DEVICE)
        };
        let ok = h2d_st == HIP_SUCCESS;
        add(S_H2D_NS, t_h2d.elapsed().as_nanos() as u64);
        add(S_H2D_BYTES, up_end as u64);
        if !ok {
            hip_block_debug_fail("h2d", h2d_st);
            return None;
        }

        let dev = slot.dev as *mut u8;
        macro_rules! p {
            ($f:ident) => {
                dev.add(lay.$f) as HipDevicePtr
            };
        }
        let (mut p_in, mut p_n1w, mut p_gatew, mut p_valw, mut p_gain, mut p_selw, mut p_n2w) =
            (p!(in_x), p!(n1w), p!(gatew), p!(valw), p!(gain), p!(selw), p!(n2w));
        if let Some(d) = w.dense_dev {
            p_n1w = d.n1_w;
            p_gatew = d.gate_w;
            p_valw = d.val_w;
            p_gain = d.gain_w;
            p_selw = d.sel_w;
            p_n2w = d.n2_w;
        }
        let (mut p_upc, mut p_downc, mut p_offs) = (p!(up_codes), p!(down_codes), p!(offs));
        if let Some(d) = dev_in {
            p_in = d;
        }
        if let Some(d) = dev_upc {
            p_upc = d;
        }
        if let Some(d) = dev_downc {
            p_downc = d;
        }
        let mut p_up_scale: HipDevicePtr =
            dev_up_scale.unwrap_or(std::ptr::null_mut());
        let mut p_down_scale: HipDevicePtr =
            dev_down_scale.unwrap_or(std::ptr::null_mut());
        let mut up_gamma = w.up_scale;
        let mut down_gamma = w.down_scale;
        let (mut p_a, mut p_z1, mut p_rms1, mut p_mz, mut p_v, mut p_gate, mut p_had, mut p_m, mut p_h1) = (
            p!(a), p!(z1), p!(rms1), p!(mz), p!(v), p!(gate), p!(had), p!(m), p!(h1),
        );
        let (mut p_n2out, mut p_z2, mut p_rms2, mut p_acts_up, mut p_scales_up, mut p_hup, mut p_gact) = (
            p!(n2out), p!(z2), p!(rms2), p!(acts_up), p!(scales_up), p!(hup), p!(gact),
        );
        let (mut p_acts_down, mut p_scales_down, mut p_fout, mut p_out) = (
            p!(acts_down), p!(scales_down), p!(fout), p!(out),
        );
        let blk = &rt.blk;
        if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() { let (mut fr, mut tot) = (0usize, 0usize); let mst = unsafe { hipMemGetInfo(&mut fr, &mut tot) }; eprintln!("fwd slot {slot_idx} tokens={tokens} dim={dim} dff={d_ff} taps={taps} need={need} dev_null={} host_null={} cap={} meminfo_st={mst} free_mb={} total_mb={}", slot.dev.is_null(), slot.host.is_null(), slot.cap, fr / (1 << 20), tot / (1 << 20)); }
        let mut t_i = tokens as c_int;
        let mut d_i = dim as c_int;
        let mut f_i = d_ff as c_int;
        let mut k_i = taps as c_int;
        let mut eps_f = w.eps;
        let mut scale_f = 1.0f32 / (dim as f32).sqrt();
        let mut n_td = (tokens * dim) as i64;
        let mut n_tf = (tokens * d_ff) as i64;
        let grid256 = |n: usize| ((n.div_ceil(256)) as u32, 1u32, 1u32);

        // 1. norm1: x -> a, z1, rms1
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
                if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() { eprintln!("rms1 slot={slot_idx} tokens={tokens} p_in={p_in:p} p_n1w={p_n1w:p} p_a={p_a:p} p_z1={p_z1:p} p_rms1={p_rms1:p} dev={dev:p} cap={} need={need}", slot.cap); }
                if !launch(rt, blk.rms_fwd_lds, (tokens as u32, 1, 1), (lb, 1, 1), &mut args) { return None; }
            } else if !launch(rt, blk.rms_fwd, (tokens.div_ceil(64) as u32, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        // 2. conv mixer: a -> mz, v, gate, p (into had); tap-gate adds sel_fwd -> sel_cache.
        if w.tap_gate {
            if blk.sel_fwd.is_null() || blk.mixer_zv_gated.is_null() || p_selw.is_null() { return None; }
            let mut p_selc = p!(sel_cache);
            let mut args: [*mut c_void; 6] = [
                &mut p_a as *mut _ as *mut c_void,
                &mut p_selw as *mut _ as *mut c_void,
                &mut p_selc as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.sel_fwd, grid256(tokens), (256, 1, 1), &mut args) { return None; }
        }
        {
            let mut seg_v = seg_i;
            if w.tap_gate {
                let mut p_selc2 = p!(sel_cache);
                let mut args: [*mut c_void; 13] = [
                    &mut p_a as *mut _ as *mut c_void,
                    &mut p_gatew as *mut _ as *mut c_void,
                    &mut p_valw as *mut _ as *mut c_void,
                    &mut p_offs as *mut _ as *mut c_void,
                    &mut p_selc2 as *mut _ as *mut c_void,
                    &mut p_mz as *mut _ as *mut c_void,
                    &mut p_v as *mut _ as *mut c_void,
                    &mut p_gate as *mut _ as *mut c_void,
                    &mut p_had as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut seg_v as *mut _ as *mut c_void,
                ];
                if !launch(rt, blk.mixer_zv_gated, grid256(tokens * dim), (256, 1, 1), &mut args) { return None; }
            } else {
                let mut args: [*mut c_void; 12] = [
                    &mut p_a as *mut _ as *mut c_void,
                    &mut p_gatew as *mut _ as *mut c_void,
                    &mut p_valw as *mut _ as *mut c_void,
                    &mut p_offs as *mut _ as *mut c_void,
                    &mut p_mz as *mut _ as *mut c_void,
                    &mut p_v as *mut _ as *mut c_void,
                    &mut p_gate as *mut _ as *mut c_void,
                    &mut p_had as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut seg_v as *mut _ as *mut c_void,
                ];
                if !launch(rt, blk.mixer_zv, grid256(tokens * dim), (256, 1, 1), &mut args) { return None; }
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
                if !launch(rt, blk.fwht_gain_lds, (tokens as u32, 1, 1), (lb, 1, 1), &mut args) { return None; }
            } else if !launch(rt, blk.fwht_gain, (tokens.div_ceil(64) as u32, 1, 1), (64, 1, 1), &mut args) {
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
            if !launch(rt, blk.add2, grid256(tokens * dim), (256, 1, 1), &mut args) {
                return None;
            }
        }
        // 5. norm2: h1 -> n2out, z2, rms2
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
                if !launch(rt, blk.rms_fwd_lds, (tokens as u32, 1, 1), (lb, 1, 1), &mut args) { return None; }
            } else if !launch(rt, blk.rms_fwd, (tokens.div_ceil(64) as u32, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
        // 6+7. quantize n2out, up GEMM -> hup
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_n2out as *mut _ as *mut c_void,
                &mut p_acts_up as *mut _ as *mut c_void,
                &mut p_scales_up as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.quantize, (tokens as u32, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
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
            let (f, grid, block) = wmma_block_launch(rt, blk.gemm, blk.gemm_wmma, tokens, d_ff, dim);
            if !launch(rt, f, grid, block, &mut args) {
                return None;
            }
        }

        // 8. gact = silu(hup)
        {
            let mut args: [*mut c_void; 3] = [
                &mut p_hup as *mut _ as *mut c_void,
                &mut p_gact as *mut _ as *mut c_void,
                &mut n_tf as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.silu, grid256(tokens * d_ff), (256, 1, 1), &mut args) {
                return None;
            }
        }
        // 9+10. quantize gact, down GEMM -> fout
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_gact as *mut _ as *mut c_void,
                &mut p_acts_down as *mut _ as *mut c_void,
                &mut p_scales_down as *mut _ as *mut c_void,
                &mut f_i as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.quantize, (tokens as u32, 1, 1), (64, 1, 1), &mut args) {
                return None;
            }
        }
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
            let (f, grid, block) = wmma_block_launch(rt, blk.gemm, blk.gemm_wmma, tokens, dim, d_ff);
            if !launch(rt, f, grid, block, &mut args) {
                return None;
            }
        }
        // 11. out = h1 + fout
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_h1 as *mut _ as *mut c_void,
                &mut p_fout as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
            ];
            if !launch(rt, blk.add2, grid256(tokens * dim), (256, 1, 1), &mut args) {
                return None;
            }
        }

        // One download of the block output.
        let dl = lay.in_end;
        let t_d2h = Instant::now();
        let mut submitted = true;
        if async_mode && !defer {
            submitted = hipMemcpyAsync(base_h.add(dl) as *mut c_void, p_out, td_bytes, HIP_MEMCPY_DEVICE_TO_HOST, rt.stream) == HIP_SUCCESS;
        }
        add(S_D2H_NS, t_d2h.elapsed().as_nanos() as u64);
        if defer {
            // Caller owns the synchronize; the output stays in the `out` segment.
            return Some(Tensor::zeros(vec![0, 0]));
        }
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
        let mut out = Tensor::zeros(vec![tokens, dim]);
        let copied = if async_mode {
            std::ptr::copy_nonoverlapping(base_h.add(dl), out.data.as_mut_ptr() as *mut u8, td_bytes);
            true
        } else {
            hipMemcpy(out.data.as_mut_ptr() as *mut c_void, p_out, td_bytes, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS
        };
        add(S_D2H_BYTES, td_bytes as u64);
        if !copied {
            return None;
        }
        add(S_CALLS, 1);
        if std::env::var_os("AAIE_BLOCK_TRACE").is_some() {
            eprintln!("block fwd slot {slot_idx} ok");
        }
        Some(out)
    }
}
