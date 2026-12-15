// split from hip.rs
use super::*;
use super::block::{BlockGrads, BlockWeights, block_dims_ok, block_layout, lds_block, lds_rows_ok, try_block_forward};
use super::init::{runtime};
use super::launch::{launch};
use super::opt::{BlockGradTgts, opt_grad_ptr};
use super::runtime::{S_ALLOC_NS, S_CALLS, S_D2H_BYTES, S_D2H_NS, S_H2D_BYTES, S_H2D_NS, S_SYNC_NS, add, align_up};
use super::step::{dw_sk_allowed, fast_bwd, wmma_allowed};
use super::sync::{event_elapsed_ms, event_record, event_timer_drop, event_timer_new};
pub fn try_block_backward(
    slot_idx: usize,
    dy: &Tensor,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
) -> Option<BlockGrads> {
    block_backward_res_seg(slot_idx, dy, w, offs, d_ff, None, None, false, 0)
}

/// Backward with device-resident `dy` and gradient accumulation into the flat device grad
/// buffer. `dev` = (dy pointer, grad offsets per parameter in flat-element units, dx out
/// pointer). When `dev` is set, no download happens and no synchronize is issued; the
/// caller reads `dx` later from its own buffer.
#[allow(clippy::too_many_arguments)]
pub fn block_backward_res(
    slot_idx: usize,
    dy: &Tensor,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
    dev_dy: Option<HipDevicePtr>,
    tgts: Option<&BlockGradTgts>,
    defer: bool,
) -> Option<BlockGrads> {
    block_backward_res_seg(slot_idx, dy, w, offs, d_ff, dev_dy, tgts, defer, 0)
}

#[allow(clippy::too_many_arguments)]
pub fn block_backward_res_seg(
    slot_idx: usize,
    dy: &Tensor,
    w: &BlockWeights<'_>,
    offs: &[i32],
    d_ff: usize,
    dev_dy: Option<HipDevicePtr>,
    tgts: Option<&BlockGradTgts>,
    defer: bool,
    seg_len: usize,
) -> Option<BlockGrads> {
    let rt = runtime()?;
    if !rt.blk.present() {
        return None;
    }
    let mut seg_i = seg_len as i32;
    let taps = offs.len();
    if !block_dims_ok(dy, w, taps) || d_ff == 0 {
        return None;
    }
    let (tokens, dim) = (dy.rows(), dy.cols());
    if w.up_codes.len() != d_ff * dim.div_ceil(4) || w.down_codes.len() != dim * d_ff.div_ceil(4) {
        return None;
    }
    let lay = block_layout(tokens, dim, d_ff, taps);
    let td_bytes = tokens * dim * 4;
    let out_total = td_bytes
        + align_up(dim * 4)
        + align_up(dim * taps * 4) * 2
        + align_up(dim * 4)
        + align_up(dim * 4)
        + align_up(d_ff * dim * 4) * 2
        + align_up(td_bytes)
        + if w.tap_gate { align_up(taps * dim * 4) } else { 0 };
    let need = lay.dev_end.max(lay.in_end + out_total);

    let mut blocks = rt.blocks.lock().ok()?;
    // SAFETY: as in `try_block_forward`.
    unsafe {
        let slot = blocks.slot(slot_idx)?;
        let t_alloc = Instant::now();
        // Host staging extent: downloaded grads tail starting at in_end (out_total bytes).
        // Never the full device layout (see prepare_capped).
        let host_need = lay.in_end + out_total;
        if !slot.prepare_capped(need, host_need) || !slot.pinned {
            return None;
        }
        add(S_ALLOC_NS, t_alloc.elapsed().as_nanos() as u64);
        let async_mode = !rt.stream.is_null() && !rt.force_sync;
        let base_h = slot.host;
        let copy_in = |dst_off: usize, src: *const u8, n: usize, base_h: *mut u8| {
            std::ptr::copy_nonoverlapping(src, base_h.add(dst_off), n);
        };
        // Only `dy` is uploaded: the weights are already resident in this slot from the forward
        // call, and the rest of the host buffer holds stale forward staging that must NOT be
        // copied over the activations the backward still needs.
        if dev_dy.is_none() {
            copy_in(lay.in_x, dy.data.as_ptr() as *const u8, td_bytes, base_h);
        }

        let t_h2d = Instant::now();
        // Resident dy (dev_dy = Some): nothing to upload — the gradient already lives on
        // the device and the slot's activations must not be overwritten.
        let ok = if dev_dy.is_some() {
            HIP_SUCCESS
        } else if async_mode {
            hipMemcpyAsync(slot.dev, base_h as *const c_void, td_bytes, HIP_MEMCPY_HOST_TO_DEVICE, rt.stream)
        } else {
            hipMemcpy(slot.dev, base_h as *const c_void, td_bytes, HIP_MEMCPY_HOST_TO_DEVICE)
        } == HIP_SUCCESS;
        add(S_H2D_NS, t_h2d.elapsed().as_nanos() as u64);
        if dev_dy.is_none() { add(S_H2D_BYTES, td_bytes as u64); }
        if !ok {
            return None;
        }

        let dev = slot.dev as *mut u8;
        macro_rules! p {
            ($f:ident) => {
                dev.add(lay.$f) as HipDevicePtr
            };
        }
        let (mut p_dy, mut p_n1w, mut p_gatew, mut p_valw, mut p_gain, mut p_selw, mut p_n2w) =
            (p!(in_x), p!(n1w), p!(gatew), p!(valw), p!(gain), p!(selw), p!(n2w));
        if let Some(d) = w.dense_dev {
            p_n1w = d.n1_w;
            p_gatew = d.gate_w;
            p_valw = d.val_w;
            p_gain = d.gain_w;
            p_selw = d.sel_w;
            p_n2w = d.n2_w;
        }
        if let Some(d) = dev_dy {
            p_dy = d;
        }
        let (mut p_upc, mut p_downc, mut p_offs) = (p!(up_codes), p!(down_codes), p!(offs));
        if let Some((upc, downc)) = w.up_down_codes_dev {
            p_upc = upc;
            p_downc = downc;
        }
        let mut up_gamma = w.up_scale;
        let mut down_gamma = w.down_scale;
        let mut p_up_scale: HipDevicePtr = tgts.map(|t| t.up_scale_dev).unwrap_or(std::ptr::null_mut());
        let mut p_down_scale: HipDevicePtr = tgts.map(|t| t.down_scale_dev).unwrap_or(std::ptr::null_mut());
        let (mut p_a, mut p_z1, mut p_rms1, mut p_v, mut p_gate, mut p_had, mut p_n2out, mut p_z2, mut p_rms2) = (
            p!(a), p!(z1), p!(rms1), p!(v), p!(gate), p!(had), p!(n2out), p!(z2), p!(rms2),
        );
        let (mut p_hup, mut p_gact, mut p_dg, mut p_dh_acts, mut p_dn2, mut p_dhblk, mut p_dhmix) = (
            p!(hup), p!(gact), p!(dg), p!(dh_acts), p!(dn2), p!(dhblk), p!(dhmix),
        );
        let (mut p_dv, mut p_dz, mut p_da, mut p_tmp) = (p!(dv), p!(dz), p!(da), p!(tmp));
        let (mut p_gn1, mut p_ggate, mut p_gval, mut p_ggain, mut p_gsel, mut p_gn2, mut p_gup, mut p_gdown, mut p_gdx) = (
            p!(g_n1w), p!(g_gatew), p!(g_valw), p!(g_gain), p!(gselw), p!(g_n2w), p!(g_up), p!(g_down), p!(g_dx),
        );
        let mut p_dr = p!(dr);
        let mut p_selc = p!(sel_cache);
        let mut inv_d_f = 1.0f32 / dim as f32;
        let mut mode0 = 0 as c_int;
        let mut mode1 = 1 as c_int;
        let mut mode2 = 2 as c_int;
        let mut p_dwpart = p!(dwpart);
        let mat = d_ff * dim;
        let blk = &rt.blk;
        let mut t_i = tokens as c_int;
        let mut d_i = dim as c_int;
        let mut f_i = d_ff as c_int;
        let mut k_i = taps as c_int;
        let mut n_td = (tokens * dim) as i64;
        let mut n_tf = (tokens * d_ff) as i64;
        let mut scale_f = 1.0f32 / (dim as f32).sqrt();
        let grid256 = |n: usize| ((n.div_ceil(256)) as u32, 1u32, 1u32);
        let bwd_dx_grid = |cols: usize| ((cols.div_ceil(32)) as u32, tokens as u32, 1u32);
        let tn_grid = |rows: usize, cols: usize| ((rows.div_ceil(8)) as u32, 1u32, 1u32);
        let tn_block = |cols: usize| cols.div_ceil(32).saturating_mul(32).clamp(32, 1024) as u32;

        macro_rules! run {
            ($func:ident, $grid:expr, $block:expr, $args:expr) => {
                if !launch(rt, blk.$func, $grid, $block, &mut $args) {
                    return None;
                }
            };
        }
        let bt_trace = std::env::var_os("AAIE_BLOCK_TRACE2").is_some();
        let mut bt_t0 = Instant::now();
        // Event phase timing (AAIE_BWD_SEG=1, slot 0): records events without syncing, so
        // the numbers are device time, not launch+drain. Events are queried lazily at the
        // end of this call by a blocking elapsed query (one sync per traced step).
        let bwd_seg_on = std::env::var_os("AAIE_BWD_SEG").is_some() && slot_idx == 0;
        let mut bwd_ev: [Option<HipEvent>; 8] = [None, None, None, None, None, None, None, None];
        macro_rules! bmark_ev {
            ($i:expr) => {
                if bwd_seg_on {
                    if bwd_ev[$i].is_none() { bwd_ev[$i] = event_timer_new(); }
                    if let Some(e) = bwd_ev[$i] { event_record(e); }
                }
            };
        }
        bmark_ev!(0);
        macro_rules! bmark {
            ($name:expr) => {
                if bt_trace && slot_idx == 0 {
                    let _ = hipStreamSynchronize(rt.stream);
                    eprintln!("bwd2 {:>12} {:.3}ms", $name, bt_t0.elapsed().as_secs_f64() * 1e3);
                    bt_t0 = Instant::now();
                }
            };
        }

        // MLP backward: down -> silu -> up (CPU order).
        // Fast path (training): quantize dy to acts_up/scales_up, WMMA dx into dg.
        let use_fast_blk = fast_bwd() && !blk.bwd_dx_wmma.is_null() && tokens % 8 == 0 && dim % 16 == 0 && d_ff % 16 == 0 && wmma_allowed();
        {
            if use_fast_blk {
                let mut qa: [*mut c_void; 4] = [
                    &mut p_dy as *mut _ as *mut c_void,
                    &mut p!(acts_up) as *mut _ as *mut c_void,
                    &mut p!(scales_up) as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                // quantize writes scales_up; but forward scales_up must stay for backward dw? dw uses f32 dy/x, not scales. OK to reuse after forward.
                if !launch(rt, blk.quantize, (tokens as u32, 1, 1), (64, 1, 1), &mut qa) { return None; }
                let mut a_acts = p!(acts_up); let mut a_sc = p!(scales_up);
                let mut args9: [*mut c_void; 9] = [
                    &mut a_acts as *mut _ as *mut c_void,
                    &mut p_downc as *mut _ as *mut c_void,
                    &mut a_sc as *mut _ as *mut c_void,
                    &mut p_dg as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut f_i as *mut _ as *mut c_void,
                    &mut down_gamma as *mut _ as *mut c_void,
                    &mut p_down_scale as *mut _ as *mut c_void,
                ];
                { let (gx, gy, bx) = if tokens % 16 == 0 && d_ff % 32 == 0 { ((d_ff/32) as u32, (tokens/16) as u32, 128) } else { ((d_ff/16) as u32, (tokens/8) as u32, 32) }; if !launch(rt, blk.bwd_dx_wmma, (gx, gy, 1), (bx, 1, 1), &mut args9) { return None; } }
                bmark!("quant+wmma-down");
            } else {
                let mut args: [*mut c_void; 8] = [
                    &mut p_dy as *mut _ as *mut c_void,
                    &mut p_downc as *mut _ as *mut c_void,
                    &mut p_dg as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut f_i as *mut _ as *mut c_void,
                    &mut down_gamma as *mut _ as *mut c_void,
                    &mut p_down_scale as *mut _ as *mut c_void,
                ];
                run!(bwd_dx, bwd_dx_grid(d_ff), (32, 1, 1), args);
            }
        }
        {
            // dg is stored in the `tf`-sized `dg` segment; silu' reads hup.
            let mut args: [*mut c_void; 4] = [
                &mut p_dg as *mut _ as *mut c_void,
                &mut p_hup as *mut _ as *mut c_void,
                &mut p_dh_acts as *mut _ as *mut c_void,
                &mut n_tf as *mut _ as *mut c_void,
            ];
            run!(silu_bwd, grid256(tokens * d_ff), (256, 1, 1), args);
            bmark_ev!(1);
            bmark!("wmma-down");
        }
        {
            if use_fast_blk && dw_sk_allowed() && !blk.gemm_tn8_sk.is_null() && tokens >= 256 {
                // zero g_up then add 4 partial slices
                { let mut zero=0.0f32; let mut nl=mat as i64; let mut za:[*mut c_void;3]=[&mut p_gup as *mut _ as *mut c_void,&mut zero as *mut _ as *mut c_void,&mut nl as *mut _ as *mut c_void]; if !launch(rt, rt.st_scale, ((mat.div_ceil(256)) as u32,1,1),(256,1,1),&mut za){return None;} }
                let slice = tokens.div_ceil(4);
                for sidx in 0..4usize { let tb=(sidx*slice) as c_int; let te=((sidx+1)*slice).min(tokens) as c_int; if te<=tb{continue;} let mut tbm=tb; let mut tem=te;
                    let mut a7:[*mut c_void;7]=[&mut p_dh_acts as *mut _ as *mut c_void,&mut p_n2out as *mut _ as *mut c_void,&mut p_dwpart as *mut _ as *mut c_void,&mut tbm as *mut _ as *mut c_void,&mut tem as *mut _ as *mut c_void,&mut f_i as *mut _ as *mut c_void,&mut d_i as *mut _ as *mut c_void];
                    if !launch(rt, blk.gemm_tn8_sk, tn_grid(d_ff, dim), (256,1,1), &mut a7){return None;}
                    bmark!("dw-up-sk");
                    { let mut p_dst=p_gup; let mut p_src=p_dwpart; let mut one=1.0f32; let mut nl2=mat as i64; let mut aa:[*mut c_void;4]=[&mut p_dst as *mut _ as *mut c_void,&mut p_src as *mut _ as *mut c_void,&mut one as *mut _ as *mut c_void,&mut nl2 as *mut _ as *mut c_void]; if !launch(rt, rt.st_axpy, ((mat.div_ceil(256)) as u32,1,1),(256,1,1),&mut aa){return None;} }
                }
            } else {
                let mut args: [*mut c_void; 6] = [
                    &mut p_dh_acts as *mut _ as *mut c_void,
                    &mut p_n2out as *mut _ as *mut c_void,
                    &mut p_gup as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut f_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                run!(gemm_tn8, tn_grid(d_ff, dim), (tn_block(dim), 1, 1), args);
            bmark!("up-or-tn8");
            }
        }
        bmark_ev!(2);
        {
            if use_fast_blk {
                let mut qa: [*mut c_void; 4] = [&mut p_dh_acts as *mut _ as *mut c_void, &mut p!(acts_down) as *mut _ as *mut c_void, &mut p!(scales_down) as *mut _ as *mut c_void, &mut f_i as *mut _ as *mut c_void];
                if !launch(rt, blk.quantize, (tokens as u32, 1, 1), (64, 1, 1), &mut qa) { return None; }
                let mut a_acts = p!(acts_down); let mut a_sc = p!(scales_down);
                let mut args9: [*mut c_void; 9] = [
                    &mut a_acts as *mut _ as *mut c_void,
                    &mut p_upc as *mut _ as *mut c_void,
                    &mut a_sc as *mut _ as *mut c_void,
                    &mut p_dn2 as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut f_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut up_gamma as *mut _ as *mut c_void,
                    &mut p_up_scale as *mut _ as *mut c_void,
                ];
                { let (gx, gy, bx) = if tokens % 16 == 0 && dim % 32 == 0 { ((dim/32) as u32, (tokens/16) as u32, 128) } else { ((dim/16) as u32, (tokens/8) as u32, 32) }; if !launch(rt, blk.bwd_dx_wmma, (gx, gy, 1), (bx, 1, 1), &mut args9) { return None; } }
            } else {
                let mut args: [*mut c_void; 8] = [
                    &mut p_dh_acts as *mut _ as *mut c_void,
                    &mut p_upc as *mut _ as *mut c_void,
                    &mut p_dn2 as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut f_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut up_gamma as *mut _ as *mut c_void,
                    &mut p_up_scale as *mut _ as *mut c_void,
                ];
                run!(bwd_dx, bwd_dx_grid(dim), (32, 1, 1), args);
            }
        }
        {
            if use_fast_blk && dw_sk_allowed() && !blk.gemm_tn8_sk.is_null() && tokens >= 256 {
                { let mut zero=0.0f32; let mut nl=mat as i64; let mut za:[*mut c_void;3]=[&mut p_gdown as *mut _ as *mut c_void,&mut zero as *mut _ as *mut c_void,&mut nl as *mut _ as *mut c_void]; if !launch(rt, rt.st_scale, ((mat.div_ceil(256)) as u32,1,1),(256,1,1),&mut za){return None;} }
                let slice = tokens.div_ceil(4);
                for sidx in 0..4usize { let tb=(sidx*slice) as c_int; let te=((sidx+1)*slice).min(tokens) as c_int; if te<=tb{continue;} let mut tbm=tb; let mut tem=te;
                    let mut a7:[*mut c_void;7]=[&mut p_dy as *mut _ as *mut c_void,&mut p_gact as *mut _ as *mut c_void,&mut p_dwpart as *mut _ as *mut c_void,&mut tbm as *mut _ as *mut c_void,&mut tem as *mut _ as *mut c_void,&mut d_i as *mut _ as *mut c_void,&mut f_i as *mut _ as *mut c_void];
                    if !launch(rt, blk.gemm_tn8_sk, tn_grid(dim, d_ff), (256,1,1), &mut a7){return None;}
                    { let mut p_dst=p_gdown; let mut p_src=p_dwpart; let mut one=1.0f32; let mut nl2=mat as i64; let mut aa:[*mut c_void;4]=[&mut p_dst as *mut _ as *mut c_void,&mut p_src as *mut _ as *mut c_void,&mut one as *mut _ as *mut c_void,&mut nl2 as *mut _ as *mut c_void]; if !launch(rt, rt.st_axpy, ((mat.div_ceil(256)) as u32,1,1),(256,1,1),&mut aa){return None;} }
                }
            } else {
                let mut args: [*mut c_void; 6] = [
                    &mut p_dy as *mut _ as *mut c_void,
                    &mut p_gact as *mut _ as *mut c_void,
                    &mut p_gdown as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut f_i as *mut _ as *mut c_void,
                ];
                run!(gemm_tn8, tn_grid(dim, d_ff), (tn_block(d_ff), 1, 1), args);
            }
        }
        bmark_ev!(3);
        bmark!("mlp-bwd");
        // norm2 backward: dn2 -> dh contribution; dw from z2.
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut p_z2 as *mut _ as *mut c_void,
                &mut p_rms2 as *mut _ as *mut c_void,
                &mut p_n2w as *mut _ as *mut c_void,
                &mut p_tmp as *mut _ as *mut c_void,
                &mut p_tmp as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            // rms_bwd_dx writes dx and a dz scratch: dx must not alias tmp, so use dhblk as dx
            // and tmp as scratch, then dhblk holds d(norm2 out input). Rebuild with that split:
            let mut args2: [*mut c_void; 8] = [
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut p_z2 as *mut _ as *mut c_void,
                &mut p_rms2 as *mut _ as *mut c_void,
                &mut p_n2w as *mut _ as *mut c_void,
                &mut p_dhblk as *mut _ as *mut c_void,
                &mut p_tmp as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            let _ = &mut args;
            if lds_rows_ok(dim) && !blk.rms_bwd_dx_lds.is_null() { let lb = lds_block(dim); run!(rms_bwd_dx_lds, (tokens as u32, 1, 1), (lb, 1, 1), args2); } else { run!(rms_bwd_dx, (tokens.div_ceil(64) as u32, 1, 1), (64, 1, 1), args2); }
        }
        {
            let mut args: [*mut c_void; 5] = [
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut p_z2 as *mut _ as *mut c_void,
                &mut p_gn2 as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            run!(rms_bwd_dw, (dim.div_ceil(64) as u32, 1, 1), (64, 1, 1), args);
        }
        // dhblk = dy + d(norm2): reuse dn2 segment as the sum output, then it is the residual grad.
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_dy as *mut _ as *mut c_void,
                &mut p_dhblk as *mut _ as *mut c_void,
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
            ];
            run!(add2, grid256(tokens * dim), (256, 1, 1), args);
        }
        bmark_ev!(4);
        bmark!("norm2-bwd");
        // Mixer backward from dh (= p_dn2 after the add2 above: dy + d(norm2)).
        // CPU reference: self.mixer.backward(&dh). Feeding dy here was the same routing bug
        // as the CPU Block::backward (mixer got dx instead of dh).
        {
            let mut args: [*mut c_void; 5] = [
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut p_gain as *mut _ as *mut c_void,
                &mut p_dhmix as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            run!(mul_gain, grid256(tokens * dim), (256, 1, 1), args);
        }
        {
            // gain_dw kernel: (dh, had, dw, tokens, dim) — mixer input is dh, as on CPU.
            let mut args: [*mut c_void; 5] = [
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut p_had as *mut _ as *mut c_void,
                &mut p_ggain as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            run!(gain_dw, (dim.div_ceil(64) as u32, 1, 1), (64, 1, 1), args);
        }
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_dhmix as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut scale_f as *mut _ as *mut c_void,
            ];
            if lds_rows_ok(dim) && !blk.fwht_scale_lds.is_null() { let lb = lds_block(dim); run!(fwht_scale_lds, (tokens as u32, 1, 1), (lb, 1, 1), args); } else { run!(fwht_scale, (tokens.div_ceil(64) as u32, 1, 1), (64, 1, 1), args); }
        }
        {
            let mut args: [*mut c_void; 6] = [
                &mut p_dhmix as *mut _ as *mut c_void,
                &mut p_gate as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_dz as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
            ];
            run!(dv_dz, grid256(tokens * dim), (256, 1, 1), args);
        }
        if w.tap_gate {
            if blk.conv_dw_gated.is_null() || blk.conv_dx_gate_gated.is_null() || blk.sel_bwd.is_null() || p_selw.is_null() { return None; }
            let mut args: [*mut c_void; 9] = [
                &mut p_dz as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_selc as *mut _ as *mut c_void,
                &mut p_ggate as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            run!(conv_dw_gated, grid256(dim * taps), (256, 1, 1), args);
            let mut args: [*mut c_void; 9] = [
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_selc as *mut _ as *mut c_void,
                &mut p_gval as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            run!(conv_dw_gated, grid256(dim * taps), (256, 1, 1), args);
            let mut args11: [*mut c_void; 11] = [
                &mut p_dz as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_gatew as *mut _ as *mut c_void,
                &mut p_valw as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_selc as *mut _ as *mut c_void,
                &mut p_da as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            run!(conv_dx_gate_gated, grid256(tokens * dim), (256, 1, 1), args11);
            let mut a0: [*mut c_void; 17] = [
                &mut p_dz as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_gatew as *mut _ as *mut c_void,
                &mut p_valw as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_selc as *mut _ as *mut c_void,
                &mut p_selw as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_dr as *mut _ as *mut c_void,
                &mut p_gsel as *mut _ as *mut c_void,
                &mut p_da as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
                &mut inv_d_f as *mut _ as *mut c_void,
                &mut mode0 as *mut _ as *mut c_void,
            ];
            run!(sel_bwd, grid256(tokens * taps), (256, 1, 1), a0);
            let mut a1 = a0; a1[16] = &mut mode1 as *mut _ as *mut c_void;
            run!(sel_bwd, grid256(taps * dim), (256, 1, 1), a1);
            let mut a2 = a0; a2[16] = &mut mode2 as *mut _ as *mut c_void;
            run!(sel_bwd, grid256(tokens * dim), (256, 1, 1), a2);
        } else {
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_dz as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_ggate as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            run!(conv_dw, grid256(dim * taps), (256, 1, 1), args);
        }
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_gval as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            run!(conv_dw, grid256(dim * taps), (256, 1, 1), args);
        }
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_dz as *mut _ as *mut c_void,
                &mut p_gatew as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_da as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            run!(conv_dx_gate, grid256(tokens * dim), (256, 1, 1), args);
        }
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_valw as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_da as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut seg_i as *mut _ as *mut c_void,
            ];
            // conv_dx_val signature: (dq, w, offs, dx, tokens, dim, taps)
            run!(conv_dx_val, grid256(tokens * dim), (256, 1, 1), args);
            bmark_ev!(5);
            bmark!("convdxval");
        }
        }
        bmark_ev!(6);
        // norm1 backward: da -> dx1 (into tmp segment reuse: dx1 into dhblk is taken, use dg? )
        // dhblk currently holds d(norm2 input). p_dn2 segment holds dh (residual grad) and must
        // stay. Use the `dg` segment (tf-sized, >= td when d_ff>=dim; d_ff is 2*dim here, and the
        // layout sized dv to max(tf,td)) — safest is the dedicated `da` neighbour `tmp` is the
        // rms scratch, so write dx1 into `p_dv` segment (no longer needed after conv passes).
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_da as *mut _ as *mut c_void,
                &mut p_z1 as *mut _ as *mut c_void,
                &mut p_rms1 as *mut _ as *mut c_void,
                &mut p_n1w as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_tmp as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            if lds_rows_ok(dim) && !blk.rms_bwd_dx_lds.is_null() { let lb = lds_block(dim); run!(rms_bwd_dx_lds, (tokens as u32, 1, 1), (lb, 1, 1), args); } else { run!(rms_bwd_dx, (tokens.div_ceil(64) as u32, 1, 1), (64, 1, 1), args); }
        }
        {
            let mut args: [*mut c_void; 5] = [
                &mut p_da as *mut _ as *mut c_void,
                &mut p_z1 as *mut _ as *mut c_void,
                &mut p_gn1 as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            run!(rms_bwd_dw, (dim.div_ceil(64) as u32, 1, 1), (64, 1, 1), args);
        }
        // dx = dh (in p_dn2) + dx1 (in p_dv)
        {
            let mut args: [*mut c_void; 4] = [
                &mut p_dn2 as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_gdx as *mut _ as *mut c_void,
                &mut n_td as *mut _ as *mut c_void,
            ];
            run!(add2, grid256(tokens * dim), (256, 1, 1), args);
        }

        bmark!("all-kernels");
        // Resident accumulation: flat_g[off..] += grad segment, for all seven parameters.
        if let Some(t) = tgts {
            if rt.st_axpy.is_null() {
                return None;
            }
            let pairs: [(HipDevicePtr, i64, usize); 8] = [
                (p_gn1, t.n1, dim),
                (p_ggate, t.gate, dim * taps),
                (p_gval, t.val, dim * taps),
                (p_ggain, t.gain, dim),
                (p_gsel, t.sel, if w.tap_gate { taps * dim } else { 0 }),
                (p_gn2, t.n2, dim),
                (p_gup, t.up, d_ff * dim),
                (p_gdown, t.down, dim * d_ff),
            ];
            for (src, off, n) in pairs {
                if off < 0 || n == 0 {
                    continue;
                }
                let mut p_dst = opt_grad_ptr(off);
                if p_dst.is_null() {
                    return None;
                }
                let mut p_src = src;
                let mut one = 1.0f32;
                let mut nn = n as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut p_dst as *mut _ as *mut c_void,
                    &mut p_src as *mut _ as *mut c_void,
                    &mut one as *mut _ as *mut c_void,
                    &mut nn as *mut _ as *mut c_void,
                ];
                if !launch(rt, rt.st_axpy, ((n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args) {
                    return None;
                }
            }
            // dx stays in the g_dx segment; the next block's backward reads dy from there via
            // `block_out_ptr(..., g_dx)`. Codes/scales for the previous block's backward were
            // already uploaded by its forward (resident in the slot).
        }

        bmark_ev!(7);
        if bwd_seg_on {
            let ms = |i: usize, j: usize| -> f32 {
                match (bwd_ev[i], bwd_ev[j]) {
                    (Some(a), Some(b)) => event_elapsed_ms(a, b).unwrap_or(-1.0),
                    _ => -1.0,
                }
            };
            eprintln!("bwdseg slot0: q+wmmaD+silu={:.3} dw_up={:.3} q+wmmaU+dw_down={:.3} norm2={:.3} mixer={:.3} norm1={:.3}",
                ms(0,1), ms(1,2), ms(2,3), ms(3,4), ms(4,5), ms(5,6));
            // tail (ev6->ev7) is norm1 backward tail; print it too
            eprintln!("bwdseg slot0: norm1tail={:.3} total={:.3}", ms(6,7), ms(0,7));
            for e in bwd_ev.iter_mut() { if let Some(ev) = e.take() { event_timer_drop(ev); } }
        }

        // One download: dx + all parameter gradients.
        let dl = lay.in_end;
        let segs: [(HipDevicePtr, usize, usize); 9] = [
            (p_gdx, dl, td_bytes),
            (p_gn1, dl + align_up(td_bytes), dim * 4),
            (p_ggate, dl + align_up(td_bytes) + align_up(dim * 4), dim * taps * 4),
            (p_gval, dl + align_up(td_bytes) + align_up(dim * 4) + align_up(dim * taps * 4), dim * taps * 4),
            (p_ggain, dl + align_up(td_bytes) + align_up(dim * 4) + align_up(dim * taps * 4) * 2, dim * 4),
            (p_gn2, dl + align_up(td_bytes) + align_up(dim * 4) + align_up(dim * taps * 4) * 2 + align_up(dim * 4), dim * 4),
            (p_gup, dl + align_up(td_bytes) + align_up(dim * 4) + align_up(dim * taps * 4) * 2 + align_up(dim * 4) * 2, d_ff * dim * 4),
            (p_gdown, dl + align_up(td_bytes) + align_up(dim * 4) + align_up(dim * taps * 4) * 2 + align_up(dim * 4) * 2 + align_up(d_ff * dim * 4), dim * d_ff * 4),
            (p_gsel, dl + align_up(td_bytes) + align_up(dim * 4) + align_up(dim * taps * 4) * 2 + align_up(dim * 4) * 2 + align_up(d_ff * dim * 4) * 2, if w.tap_gate { taps * dim * 4 } else { 0 }),
        ];
        let t_d2h = Instant::now();
        let mut submitted = true;
        if defer {
            // Caller owns the synchronize; dx and the grad segments stay on the device.
            return Some(BlockGrads {
                dx: Tensor::zeros(vec![0, 0]),
                n1_dw: Vec::new(),
                gate_dw: Vec::new(),
                val_dw: Vec::new(),
                gain_dw: Vec::new(),
                n2_dw: Vec::new(),
                up_dw: Vec::new(),
                down_dw: Vec::new(),
                sel_dw: Vec::new(),
            });
        }
        if async_mode {
            for (src, off, n) in segs {
                submitted &= hipMemcpyAsync(base_h.add(off) as *mut c_void, src, n, HIP_MEMCPY_DEVICE_TO_HOST, rt.stream) == HIP_SUCCESS;
            }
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
        let bytes_out = segs.iter().map(|s| s.2).sum::<usize>();
        let mut out = BlockGrads {
            dx: Tensor::zeros(vec![tokens, dim]),
            n1_dw: vec![0.0; dim],
            gate_dw: vec![0.0; dim * taps],
            val_dw: vec![0.0; dim * taps],
            gain_dw: vec![0.0; dim],
            n2_dw: vec![0.0; dim],
            up_dw: vec![0.0; d_ff * dim],
            down_dw: vec![0.0; dim * d_ff],
            sel_dw: vec![0.0; if w.tap_gate { taps * dim } else { 0 }],
        };
        let copied = if async_mode {
            let dsts: [*mut u8; 9] = [
                out.dx.data.as_mut_ptr() as *mut u8,
                out.n1_dw.as_mut_ptr() as *mut u8,
                out.gate_dw.as_mut_ptr() as *mut u8,
                out.val_dw.as_mut_ptr() as *mut u8,
                out.gain_dw.as_mut_ptr() as *mut u8,
                out.n2_dw.as_mut_ptr() as *mut u8,
                out.up_dw.as_mut_ptr() as *mut u8,
                out.down_dw.as_mut_ptr() as *mut u8,
                out.sel_dw.as_mut_ptr() as *mut u8,
            ];
            for (i, (_, off, n)) in segs.iter().enumerate() {
                std::ptr::copy_nonoverlapping(base_h.add(*off), dsts[i], *n);
            }
            true
        } else {
            let mut okk = true;
            let dsts: [*mut u8; 9] = [
                out.dx.data.as_mut_ptr() as *mut u8,
                out.n1_dw.as_mut_ptr() as *mut u8,
                out.gate_dw.as_mut_ptr() as *mut u8,
                out.val_dw.as_mut_ptr() as *mut u8,
                out.gain_dw.as_mut_ptr() as *mut u8,
                out.n2_dw.as_mut_ptr() as *mut u8,
                out.up_dw.as_mut_ptr() as *mut u8,
                out.down_dw.as_mut_ptr() as *mut u8,
                out.sel_dw.as_mut_ptr() as *mut u8,
            ];
            for (i, (src, _, n)) in segs.iter().enumerate() {
                okk &= hipMemcpy(dsts[i] as *mut c_void, *src, *n, HIP_MEMCPY_DEVICE_TO_HOST) == HIP_SUCCESS;
            }
            okk
        };
        add(S_D2H_BYTES, bytes_out as u64);
        if !copied {
            return None;
        }
        add(S_CALLS, 1);
        if std::env::var_os("AAIE_BLOCK_TRACE").is_some() {
            eprintln!("block bwd slot {slot_idx} ok");
        }
        Some(out)
    }
}
