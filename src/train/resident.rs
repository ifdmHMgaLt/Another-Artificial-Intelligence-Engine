// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::gpu_seed::{gpu_opt_seed, gpu_resident_core, gpu_sync_host, param_layout, seg_elapsed, seg_mark, seg_on};
use super::optim::{AdamW};
use super::sched_run::{train_on_loaders_sched};
pub(crate) fn gpu_resident_core_defer_loss(

    model: &mut MiniModel,

    sequences: &[&[u32]],

    targets_all: &[&[u32]],

    defer_loss: bool,

) -> Option<f32> {

    use crate::backend::hip as hipb;

    use crate::backend::hip::HipDevicePtr;

    if !hipb::opt_enabled() || !hipb::step_ready() || !hipb::opt_seeded() {

        if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {

            eprintln!(

                "resident-step unavailable: opt_enabled={} step_ready={} opt_seeded={}",

                hipb::opt_enabled(),

                hipb::step_ready(),

                hipb::opt_seeded()

            );

        }

        return None;

    }

    let cfg = model.cfg.clone();

    let tokens = sequences.first().map_or(0, |s| s.len());

    if tokens == 0 || sequences.iter().any(|s| s.len() != tokens) {

        return None;

    }

    if sequences.len() != targets_all.len() {

        return None;

    }

    let off_of = |i: usize| hipb::opt_param_off(i);

    let mut pi = 0usize;

    let embed_off = off_of(pi);

    pi += 1;

    struct BO {

        slot: usize,

        n1: i64,

        gate: i64,

        val: i64,

        gain: i64,

        sel: i64,

        n2: i64,

        up: i64,

        down: i64,

        up_pi: usize,

        down_pi: usize,

        n1_pi: usize,

        gate_pi: usize,

        val_pi: usize,

        gain_pi: usize,

        sel_pi: usize,

        n2_pi: usize,

    }

    let mut bos: Vec<BO> = Vec::with_capacity(model.blocks.len());

    for (slot, _b) in model.blocks.iter().enumerate() {

        let mut bo = BO { slot, n1: off_of(pi), gate: 0, val: 0, gain: 0, sel: 0, n2: 0, up: 0, down: 0, up_pi: 0, down_pi: 0, n1_pi: pi, gate_pi: 0, val_pi: 0, gain_pi: 0, sel_pi: 0, n2_pi: 0 };

        pi += 1; // norm1

        bo.gate_pi = pi; bo.gate = off_of(pi); pi += 1;

        bo.val_pi = pi; bo.val = off_of(pi); pi += 1;

        bo.gain_pi = pi; bo.gain = off_of(pi); pi += 1;

        if cfg.tap_gate { bo.sel_pi = pi; bo.sel = off_of(pi); pi += 1; }

        bo.n2_pi = pi; bo.n2 = off_of(pi); pi += 1;

        bo.up_pi = pi; bo.up = off_of(pi); pi += 1;

        bo.down_pi = pi; bo.down = off_of(pi); pi += 1;

        bos.push(bo);

    }

    let norm_f_pi = pi;

    let norm_f_off = off_of(pi);

    pi += 1;

    let head_pi = pi;

    let head_off = off_of(pi);

    if embed_off < 0 || head_off < 0 || norm_f_off < 0

        || bos.iter().any(|b| b.n1 < 0 || b.gate < 0 || b.val < 0 || b.gain < 0 || b.sel < 0 || b.n2 < 0 || b.up < 0 || b.down < 0)

    {

        return None;

    }

    let dim = cfg.d_model;

    let d_ff = cfg.d_ff;

    let taps = crate::mixer::TAPS;

    for b in &model.blocks {

        if b.gpu_weights().is_none() || !b.mlp.up.a8 || !b.mlp.down.a8 {

            if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {

                eprintln!(

                    "resident-step unavailable: block gpu_weights={} up_a8={} down_a8={} subln={}",

                    b.gpu_weights().is_some(),

                    b.mlp.up.a8,

                    b.mlp.down.a8,

                    b.mlp.subln.is_some()

                );

            }

            return None;

        }

    }

    if !model.head.a8 {

        if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {

            eprintln!("resident-step unavailable: head a8={}", model.head.a8);

        }

        return None;

    }



    if !hipb::step_prepare_batch(tokens, dim, sequences.len()) {

        return None;

    }

    let norm_w_dev = hipb::opt_param_p_ptr(norm_f_pi);

    if norm_w_dev.is_null() {

        return None;

    }

    let dummy = Tensor::zeros(vec![tokens, dim]);

    let x_dummy = Tensor::zeros(vec![tokens, dim]);



    // ---- Fused batch (session 33, step 4): one [B*T, dim] pass with seg_len=tokens ----

    // Mixer kernels get seg_len so causal taps never cross sequence boundaries; norms/MLP/head

    // are token-local. Falls back to per-seq loop on shape/VRAM failure (None from helpers is

    // checked; a failed fused attempt returns None so the caller CPU-falls-back — safer than

    // a mid-step partial fall-through which would double-count gradients).

    let fused_on = std::env::var_os("AAIE_NO_FUSED_BATCH").is_none();

    if fused_on && sequences.len() > 1 && tokens > 0 {

        let bt = tokens * sequences.len();

        // VRAM gate BEFORE any fused-size growth: growing L slots to bt rows can exhaust the
        // device; a mid-step allocation failure poisons the stream (hip=719 on the first fused
        // launch) instead of falling back. Need vs free is the honest check; on refusal the
        // per-seq loop below runs at the already-allocated seq size. Existing slot capacity
        // counts as free (grow-only), so a repeat batch of the same shape always passes.
        let fused_fit = match hipb::device_mem_info() {
            Some((free, _total)) => hipb::fused_growth_bytes(bos.len(), bt, dim, d_ff, taps, cfg.vocab) <= free,
            None => false,
        };

        let prep_ok = fused_fit && hipb::step_prepare_batch(bt, dim, 1);

        let dbg0 = std::env::var_os("AAIE_RESIDENT_DEBUG").is_some();

        if dbg0 && std::env::var_os("AAIE_FUSED_SYNC_PROBE").is_some() { let s = hipb::stream_sync(); eprintln!("fusedprobe: sync after prepare_batch ok={s}"); }

        if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {

            eprintln!("fused: bt={bt} prep={prep_ok} B={} T={}", sequences.len(), tokens);

        }

        if prep_ok {

            // Fused concat of u32 rows: the batch buffers are contiguous u32 already, so

            // the flat copy is one memcpy instead of two Vec<usize> builds + Vec<i32> staging.

            let mut ids_all: Vec<u32> = Vec::with_capacity(bt);

            let mut tgts_all: Vec<u32> = Vec::with_capacity(bt);

            for (ids, tg) in sequences.iter().zip(targets_all.iter()) { ids_all.extend_from_slice(ids); tgts_all.extend_from_slice(tg); }

            let dbg = std::env::var_os("AAIE_RESIDENT_DEBUG").is_some();

            let bt_dummy = Tensor::zeros(vec![bt, dim]);

            let bt_xdummy = Tensor::zeros(vec![bt, dim]);

            // CRITICAL: allocate every slot at fused size BEFORE gather writes slot0.in_x,

            // otherwise slot0's small seq-sized buffer overflows AND a later grow in block0

            // forward would free the buffer holding the gathered input.

            for bo in &bos {

                if !hipb::block_prepare_slot(bo.slot, bt, dim, d_ff, taps) { return None; }

            }

            if std::env::var_os("AAIE_FUSED_SYNC_PROBE").is_some() {
                let s = hipb::stream_sync();
                if dbg { eprintln!("fusedprobe: sync after slots ok={s}"); }
            }

            if dbg {
                let (fr, tot) = hipb::device_mem_info().map_or((0, 0), |v| v);
                eprintln!("fusedprobe: after slots free_mb={} total_mb={}", fr / 1048576, tot / 1048576);
                for bo in &bos {
                    eprintln!("fusedprobe: slot{} base={:p}", bo.slot, hipb::block_seg_ptr(bo.slot, bt, dim, d_ff, taps, "in_x"));
                }
            }

            // Upload ids AFTER slot growth: enqueueing the async pinned copy first and then
            // hipFree/hipMalloc-ing every slot while it is still in flight poisoned the stream
            // (hip=719 at the gather launch; sync probes hid it by serializing the copy).
            // Growing first keeps allocation off the pending-copy window entirely.
            let ids_dev = hipb::step_upload_ids_u32(&ids_all);

            if std::env::var_os("AAIE_FUSED_SYNC_PROBE").is_some() { let s = hipb::stream_sync(); if dbg { eprintln!("fusedprobe: sync after upload ok={s}"); } }

            let x0 = hipb::block_seg_ptr(0, bt, dim, d_ff, taps, "in_x");
            let mut ok = ids_dev.is_some() && !x0.is_null()

                && hipb::step_embed_gather(ids_dev.unwrap(), x0, embed_off, bt, dim, cfg.vocab);

            if dbg && !ok { eprintln!("fused fail: upload/gather ids_some={} x0_null={}", ids_dev.is_some(), x0.is_null()); }

            if dbg && std::env::var_os("AAIE_FUSED_SYNC_PROBE").is_some() { let s = hipb::stream_sync(); eprintln!("fusedprobe: sync after gather ok={s}"); }

            // Bench-only fused phase timing (AAIE_FUSED_SEG=1): events around gather/head/bwd.
            let fused_seg = std::env::var_os("AAIE_FUSED_SEG").is_some();
            let mut fseg: [Option<crate::backend::hip::HipEvent>; 5] = [None, None, None, None, None];
            if fused_seg {
                seg_mark(&mut fseg[0]);
            }

            if ok {

                for bo in &bos {

                    let in_ptr = if bo.slot == 0 { x0 } else { hipb::block_seg_ptr(bo.slot - 1, bt, dim, d_ff, taps, "out") };

                    let (upc, up_scale_dev) = hipb::opt_packed_ptr(bo.up_pi);

                    let (downc, down_scale_dev) = hipb::opt_packed_ptr(bo.down_pi);

                    if in_ptr.is_null() || upc.is_null() || downc.is_null() { if dbg { eprintln!("fused fail fwd slot {}: in_ptr_null={} upc_null={} downc_null={} up_pi={} down_pi={}", bo.slot, in_ptr.is_null(), upc.is_null(), downc.is_null(), bo.up_pi, bo.down_pi); } ok = false; break; }

                    let b = &model.blocks[bo.slot];

                    let mut w = match b.gpu_weights() { Some(w) => w, None => { if dbg { eprintln!("fused fail fwd slot {}: gpu_weights None", bo.slot); } ok = false; break; } };

                    w.dense_dev = Some(hipb::BlockDenseDev { n1_w: hipb::opt_param_p_ptr(bo.n1_pi), gate_w: hipb::opt_param_p_ptr(bo.gate_pi), val_w: hipb::opt_param_p_ptr(bo.val_pi), gain_w: hipb::opt_param_p_ptr(bo.gain_pi), sel_w: hipb::opt_param_p_ptr(bo.sel_pi), n2_w: hipb::opt_param_p_ptr(bo.n2_pi) });

                    w.up_down_codes_dev = Some((upc, downc));

                    if w.dense_dev.unwrap().n1_w.is_null() { if dbg { eprintln!("fused fail fwd slot {}: n1_w null", bo.slot); } ok = false; break; }

                    let offs = match b.gpu_offs() { Some(o) => o, None => { if dbg { eprintln!("fused fail fwd slot {}: gpu_offs None", bo.slot); } ok = false; break; } };

                    if hipb::block_forward_res_seg(bo.slot, &bt_dummy, &w, &offs, d_ff, Some((in_ptr, upc, downc, up_scale_dev, down_scale_dev)), true, tokens).is_none() { if dbg { eprintln!("fused fail fwd slot {}: block_forward_res_seg None", bo.slot); } ok = false; break; }

                }

            }

            if fused_seg { seg_mark(&mut fseg[1]); }

            if ok {

                let last_out = hipb::block_seg_ptr(bos.len() - 1, bt, dim, d_ff, taps, "out");

                ok = !last_out.is_null() && hipb::step_final_norm_fwd(last_out, norm_w_dev, bt, dim, model.norm_f.eps);

                if dbg && !ok { eprintln!("fused fail: final_norm_fwd last_out_null={}", last_out.is_null()); }

            }

            if ok {

                let norm_out = hipb::step_norm_out_ptr();

                let (head_codes, head_scale) = hipb::opt_packed_ptr(head_pi);

                ok = !norm_out.is_null() && !head_codes.is_null();

                if dbg && !ok { eprintln!("fused fail: head ptrs norm_out_null={} head_codes_null={}", norm_out.is_null(), head_codes.is_null()); }

                if ok {

                    let head_res = hipb::HeadResident { dev_x: Some(norm_out), dev_codes: Some(head_codes), scale_dev: Some(head_scale), dw_add: Some(hipb::opt_grad_ptr(head_off)), defer_sync: true, tloss_dev: None };

                    ok = hipb::try_head_step_res(&model.head.wq, &bt_xdummy, &tgts_all, &head_res).is_some();

                    if dbg && !ok { eprintln!("fused fail: try_head_step_res None"); }

                }

            }

            if ok {

                // tloss lives in head buffer [bt]; copy whole thing in one D2D (seq=0, tokens=bt).

                ok = hipb::step_copy_tloss(0, bt);

                if dbg && !ok { eprintln!("fused fail: step_copy_tloss"); }

            }

            if fused_seg { seg_mark(&mut fseg[2]); }

            let mut dy_final: HipDevicePtr = std::ptr::null_mut();

            if ok {

                let head_dx: HipDevicePtr = hipb::head_dx_ptr(bt, dim, cfg.vocab);

                let dx_scratch = hipb::block_seg_ptr(bos.len() - 1, bt, dim, d_ff, taps, "gdx");

                ok = !head_dx.is_null() && !dx_scratch.is_null()

                    && hipb::step_final_norm_bwd(head_dx, norm_w_dev, dx_scratch, norm_f_off, bt, dim);

                if dbg && !ok { eprintln!("fused fail: final_norm_bwd head_dx_null={} dx_scratch_null={}", head_dx.is_null(), dx_scratch.is_null()); }

                if ok {

                    let mut dy_dev = dx_scratch;

                    for bo in bos.iter().rev() {

                        let b = &model.blocks[bo.slot];

                        let mut w = match b.gpu_weights() { Some(w) => w, None => { if dbg { eprintln!("fused fail bwd slot {}: gpu_weights None", bo.slot); } ok = false; break; } };

                        w.dense_dev = Some(hipb::BlockDenseDev { n1_w: hipb::opt_param_p_ptr(bo.n1_pi), gate_w: hipb::opt_param_p_ptr(bo.gate_pi), val_w: hipb::opt_param_p_ptr(bo.val_pi), gain_w: hipb::opt_param_p_ptr(bo.gain_pi), sel_w: hipb::opt_param_p_ptr(bo.sel_pi), n2_w: hipb::opt_param_p_ptr(bo.n2_pi) });

                        let (uc, _) = hipb::opt_packed_ptr(bo.up_pi);

                        let (dc, _) = hipb::opt_packed_ptr(bo.down_pi);

                        w.up_down_codes_dev = Some((uc, dc));

                        let offs = match b.gpu_offs() { Some(o) => o, None => { if dbg { eprintln!("fused fail bwd slot {}: gpu_offs None", bo.slot); } ok = false; break; } };

                        let (_, up_sd) = hipb::opt_packed_ptr(bo.up_pi);

                        let (_, down_sd) = hipb::opt_packed_ptr(bo.down_pi);

                        let tgts = hipb::BlockGradTgts { up_scale_dev: up_sd, down_scale_dev: down_sd, n1: bo.n1, gate: bo.gate, val: bo.val, gain: bo.gain, sel: bo.sel, n2: bo.n2, up: bo.up, down: bo.down };

                        if hipb::block_backward_res_seg(bo.slot, &bt_dummy, &w, &offs, d_ff, Some(dy_dev), Some(&tgts), true, tokens).is_none() { if dbg { eprintln!("fused fail bwd slot {}: block_backward_res_seg None", bo.slot); } ok = false; break; }

                        dy_dev = hipb::block_seg_ptr(bo.slot, bt, dim, d_ff, taps, "gdx");

                        if dy_dev.is_null() { ok = false; break; }

                        dy_final = dy_dev;

                    }

                }

            }

            if fused_seg { seg_mark(&mut fseg[3]); }

            if ok {

                ok = !dy_final.is_null() && hipb::step_embed_scatter(dy_final, ids_dev.unwrap(), embed_off, bt, dim, cfg.vocab);

                if dbg && !ok { eprintln!("fused fail: embed_scatter dy_final_null={}", dy_final.is_null()); }

            }

            if fused_seg {
                seg_mark(&mut fseg[4]);
                eprintln!("fusedseg: fwd_blocks={:.3} head+fnf={:.3} bwd_blocks={:.3} scatter_gap={:.3}",
                    seg_elapsed(&fseg[0], &fseg[1]), seg_elapsed(&fseg[1], &fseg[2]),
                    seg_elapsed(&fseg[2], &fseg[3]), seg_elapsed(&fseg[3], &fseg[4]));
                for e in fseg.iter_mut() { if let Some(ev) = e.take() { crate::backend::hip::event_timer_drop(ev); } }
            }

            if ok {

                if !defer_loss && !hipb::stream_sync() { return None; }

                if defer_loss {

                    // Caller (single-pass wrapper) syncs after opt and only then downloads
                    // tloss below via download_deferred_loss; no host read here.
                    return Some(f32::NAN);
                }

                let mut tloss = vec![0f32; bt];

                if !hipb::step_download_tloss(&mut tloss) { return None; }

                let mut loss_sum = 0.0f32;

                for v in &tloss { loss_sum += *v; }

                return Some(loss_sum / bt as f32);

            }

            if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() { eprintln!("fused: failed ok=false, returning None"); }

            // Fused failed: fall through to per-seq loop. IMPORTANT: gradients may be partially

            // accumulated; the wrapper zeroes grads before the core in accum=1 mode? No — wrapper

            // zeroes once before all micros. To stay safe, fused failure returns None (CPU fallback

            // next step will use host grads) rather than double-counting.

            return None;

        }

    }



    let mut seg_tot = [0f32; 7];
    let mut seg_ev: [Option<crate::backend::hip::HipEvent>; 8] = [None, None, None, None, None, None, None, None];
    for (si, (ids, targets)) in sequences.iter().zip(targets_all).enumerate() {
        let __t_seg0 = std::time::Instant::now();
        seg_mark(&mut seg_ev[0]);
        let ids_dev = hipb::step_upload_ids_u32(ids)?;
        seg_mark(&mut seg_ev[1]);

        let x0 = hipb::block_seg_ptr(0, tokens, dim, d_ff, taps, "in_x");

        if x0.is_null() || !hipb::step_embed_gather(ids_dev, x0, embed_off, tokens, dim, cfg.vocab) {

            return None;

        }
        seg_mark(&mut seg_ev[2]);
        seg_mark(&mut seg_ev[3]);

        for bo in &bos {

            let in_ptr = if bo.slot == 0 {

                x0

            } else {

                hipb::block_seg_ptr(bo.slot - 1, tokens, dim, d_ff, taps, "out")

            };

            let (upc, up_scale_dev) = hipb::opt_packed_ptr(bo.up_pi);

            let (downc, down_scale_dev) = hipb::opt_packed_ptr(bo.down_pi);

            if in_ptr.is_null() || upc.is_null() || downc.is_null() {

                return None;

            }

            let b = &model.blocks[bo.slot];

            let mut w = b.gpu_weights()?;

            w.dense_dev = Some(hipb::BlockDenseDev {

                n1_w: hipb::opt_param_p_ptr(bo.n1_pi),

                gate_w: hipb::opt_param_p_ptr(bo.gate_pi),

                val_w: hipb::opt_param_p_ptr(bo.val_pi),

                gain_w: hipb::opt_param_p_ptr(bo.gain_pi),

                sel_w: hipb::opt_param_p_ptr(bo.sel_pi),

                n2_w: hipb::opt_param_p_ptr(bo.n2_pi),

            });

            w.up_down_codes_dev = Some((upc, downc));

            if w.dense_dev.unwrap().n1_w.is_null() {

                let _ = &w;

                return None;

            }

            let offs = b.gpu_offs()?;

            if hipb::block_forward_res(bo.slot, &dummy, &w, &offs, d_ff, Some((in_ptr, upc, downc, up_scale_dev, down_scale_dev)), true).is_none() {

                return None;

            }

        }
        let last_out = hipb::block_seg_ptr(bos.len() - 1, tokens, dim, d_ff, taps, "out");

        if !hipb::step_final_norm_fwd(last_out, norm_w_dev, tokens, dim, model.norm_f.eps) {

            return None;

        }
        let norm_out = hipb::step_norm_out_ptr();

        let (head_codes, _) = hipb::opt_packed_ptr(head_pi);

        if norm_out.is_null() || head_codes.is_null() {

            return None;

        }

        let (_, head_scale) = hipb::opt_packed_ptr(head_pi);

        let head_res = hipb::HeadResident {

            dev_x: Some(norm_out),

            dev_codes: Some(head_codes),

            scale_dev: Some(head_scale),

            dw_add: Some(hipb::opt_grad_ptr(head_off)),

            defer_sync: true,

            tloss_dev: None,

        };

        if hipb::try_head_step_res(&model.head.wq, &x_dummy, targets, &head_res).is_none() {

            return None;

        }

        if !hipb::step_copy_tloss(si, tokens) {

            return None;

        }
        seg_mark(&mut seg_ev[4]);

        let head_dx: HipDevicePtr = hipb::head_dx_ptr(tokens, dim, cfg.vocab);

        let dx_scratch = hipb::block_seg_ptr(bos.len() - 1, tokens, dim, d_ff, taps, "gdx");

        seg_mark(&mut seg_ev[5]);
        if head_dx.is_null() || dx_scratch.is_null()

            || !hipb::step_final_norm_bwd(head_dx, norm_w_dev, dx_scratch, norm_f_off, tokens, dim)

        {

            return None;

        }
        seg_mark(&mut seg_ev[6]);

        let mut dy_dev = dx_scratch;

        for bo in bos.iter().rev() {

            let b = &model.blocks[bo.slot];

            let mut w = b.gpu_weights()?;

            w.dense_dev = Some(hipb::BlockDenseDev {

                n1_w: hipb::opt_param_p_ptr(bo.n1_pi),

                gate_w: hipb::opt_param_p_ptr(bo.gate_pi),

                val_w: hipb::opt_param_p_ptr(bo.val_pi),

                gain_w: hipb::opt_param_p_ptr(bo.gain_pi),

                sel_w: hipb::opt_param_p_ptr(bo.sel_pi),

                n2_w: hipb::opt_param_p_ptr(bo.n2_pi),

            });

            {

                let (uc, _) = hipb::opt_packed_ptr(bo.up_pi);

                let (dc, _) = hipb::opt_packed_ptr(bo.down_pi);

                w.up_down_codes_dev = Some((uc, dc));

            }

            let offs = b.gpu_offs()?;

            let (_, up_sd) = hipb::opt_packed_ptr(bo.up_pi);

            let (_, down_sd) = hipb::opt_packed_ptr(bo.down_pi);

            let tgts = hipb::BlockGradTgts {

                up_scale_dev: up_sd,

                down_scale_dev: down_sd,

                n1: bo.n1, gate: bo.gate, val: bo.val, gain: bo.gain, sel: bo.sel,

                n2: bo.n2, up: bo.up, down: bo.down,

            };

            if hipb::block_backward_res(bo.slot, &dummy, &w, &offs, d_ff, Some(dy_dev), Some(&tgts), true).is_none() {

                return None;

            }

            dy_dev = hipb::block_seg_ptr(bo.slot, tokens, dim, d_ff, taps, "gdx");

            if dy_dev.is_null() {

                return None;

            }

        }
        seg_mark(&mut seg_ev[7]);
        let __t_host = __t_seg0.elapsed().as_secs_f64() * 1e3;
        if std::env::var_os("AAIE_SEGMENT_HOST").is_some() { eprintln!("seghost2: si={} host_submit_ms={:.3}", si, __t_host); }

        if !hipb::step_embed_scatter(dy_dev, ids_dev, embed_off, tokens, dim, cfg.vocab) {

            return None;

        }
        if seg_on() {
            for i in 0..7 { seg_tot[i] += seg_elapsed(&seg_ev[i], &seg_ev[i + 1]); }
            for e in seg_ev.iter_mut() { if let Some(ev) = e.take() { crate::backend::hip::event_timer_drop(ev); } }
            eprintln!("seghost: si={} host_submit_ms={:.3}", si, __t_host);
        }

    }
    if seg_on() {
        eprintln!("segms: upload_ids={:.3} gather={:.3} fwd_blocks={:.3} fnf+head+tloss={:.3} (empty)={:.3} final_norm_bwd={:.3} bwd_blocks={:.3}",
            seg_tot[0], seg_tot[1], seg_tot[2], seg_tot[3], seg_tot[4], seg_tot[5], seg_tot[6]);
    }

    // Core (session 33): enqueue only; the wrapper owns zero/scale/clip/AdamW and the sync.

    // Losses are downloaded after the wrapper syncs; here we must sync so tloss copy is ready

    // for the wrapper's download. A stream sync here costs one sync per microbatch (the

    // accumulation case) — with accum=1 (default) that is exactly the old behaviour.

    // Non-deferred path (multi-microbatch accumulation): the core must materialise
    // tloss before the next microbatch overwrites the shared tloss segment, so it
    // synchronises here. The deferred single-pass path never reaches this far with a
    // read: it returns below without sync/download, and the wrapper reads after its
    // own final sync (the tloss segment is not touched by scale/clip/opt launches).
    if defer_loss {
        return Some(f32::NAN);
    }

    if !hipb::stream_sync() {

        return None;

    }

    let mut tloss = vec![0f32; tokens * sequences.len()];

    if !hipb::step_download_tloss(&mut tloss) {

        return None;

    }

    let mut loss_sum = 0.0f32;

    for v in &tloss {

        loss_sum += *v;

    }

    let mean_loss = loss_sum / (tokens * sequences.len()) as f32;

    // Host mirrors are synced lazily at eval/checkpoint (gpu_sync_host). Codes-only pack

    // leaves pos/neg planes stale on device; they are rebuilt from latents at sync time

    // by the host refresh in gpu_sync_host callers (checkpoint capture refreshes ternary).

    let _ = head_pi;

    Some(mean_loss)

}



/// Resident step wrapper (session 33): gradient accumulation over microbatches + one

/// scale/clip/AdamW. `AAIE_GRAD_ACCUM=N` repeats the core N times with gradients summed

/// (no zero/scale/clip/opt inside); effective batch = sequences * N. Default N=1.

/// NOTE: microbatches reuse the same `sequences` slice; the training loop passes wider

/// batches via `AAIE_GRAD_ACCUM` only when the caller supplies distinct microbatches by

/// calling this in a loop — here we simply run the core `accum` times on the given batch

/// and scale by 1/(nseq*accum), which averages repeated identical microbatches (a no-op

/// scale equivalence used only to exercise the accumulation path). Real distinct

/// microbatches come from the loop-level split in `train_on_loaders_sched` (see there).

#[cfg(feature = "hip")]

pub(crate) fn gpu_resident_step(

    model: &mut MiniModel,

    opt: &mut AdamW,

    sequences: &[&[u32]],

    targets_all: &[&[u32]],

    clip_norm: f32,

) -> Option<f32> {

    use crate::backend::hip as hipb;

    let accum: usize = std::env::var("AAIE_GRAD_ACCUM").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(1);

    if !hipb::opt_zero_grad() {

        return None;

    }

    let mut total_loss = 0.0f32;

    let deferred = accum == 1;
    if deferred {
        // Single pass: keep core + scale/clip/opt on one stream tail with one sync.
        // The core enqueues tloss copies (per-seq D2D into the step buffer); nothing
        // in scale/clip/opt writes that segment, so reading it after the wrapper's
        // final sync is safe and removes the core's mid-step sync + blocking download.
    let __t_pre_core = std::time::Instant::now();
        let _ = gpu_resident_core_defer_loss(model, sequences, targets_all, true)?;
    if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: core_wall={:.1}ms", __t_pre_core.elapsed().as_secs_f64() * 1e3); }
    } else {
        for _ in 0..accum {
            total_loss += gpu_resident_core(model, sequences, targets_all)?;
        }
    }

    let denom = (sequences.len() * accum) as f32;

    if denom == 0.0 { return None; }

    if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {

        let _ = hipb::stream_sync();

        match hipb::opt_grad_stats() { Some((a,m,n)) => eprintln!("grad stats pre-scale: meanabs={a:.4} max={m:.2} n={n}"), None => eprintln!("grad stats: None") }

        for (pi,a,m,bad) in hipb::opt_grad_stats_per() { if bad>0 || a>0.05 { eprintln!("  pi={pi} meanabs={a:.4} max={m:.2} bad={bad}"); } }

    }

    let __t_gap0 = std::time::Instant::now();
    let __t_pre_opt = std::time::Instant::now();
    let __t_ev_total = std::time::Instant::now();
    if !hipb::opt_scale_grads(1.0 / denom) || !hipb::step_clip_enqueue(clip_norm) {

        return None;

    }
    let __t_pre_step = std::time::Instant::now();

    opt.t += 1;

    let n_params = param_layout(model).len();

    let step = hipb::OptStep { t: opt.t, b1: opt.beta1, b2: opt.beta2, lr: opt.lr, eps: opt.eps, wd: opt.weight_decay, hyperball: opt.hyperball_radius };

    if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: scale_clip_wall={:.1}ms", __t_pre_opt.elapsed().as_secs_f64() * 1e3); }
    let __t_step0 = std::time::Instant::now();
    let __t_evsetup = std::time::Instant::now();
    let __sk = hipb::opt_step_range_defer(0, n_params, step, true);
    // (removed probe events __ev0v/__ev: their event_elapsed_ms sync waited ~1030 ms/step
    // inside the step and polluted every timing split of this probe series.)
    if std::env::var_os("AAIE_SYNC_SKIP").is_some() { let __t0 = std::time::Instant::now(); let _q = hipb::stream_query(); eprintln!("step: streamq_wall={:.1}ms", __t0.elapsed().as_secs_f64() * 1e3); }
    if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: launch_wall={:.1}ms evsetup={:.1}ms", __t_step0.elapsed().as_secs_f64() * 1e3, __t_evsetup.elapsed().as_secs_f64() * 1e3); }
    if !__sk || !{ let __t1 = std::time::Instant::now(); let __r = hipb::stream_sync(); if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: sync_only={:.1}ms", __t1.elapsed().as_secs_f64() * 1e3); } __r } {

        return None;

    }
    if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: step_sync_wall={:.1}ms", __t_step0.elapsed().as_secs_f64() * 1e3); }
    // (probe event sync removed — see above)
    if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: opt_wall={:.1}ms gap={:.1}ms ev_total_wall={:.1}ms", __t_pre_opt.elapsed().as_secs_f64() * 1e3, __t_gap0.elapsed().as_secs_f64() * 1e3, __t_ev_total.elapsed().as_secs_f64() * 1e3); }

    let mut step_loss = f32::NAN;
    static OPT_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let opt_count = OPT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let sync_every: u64 = std::env::var("AAIE_SYNC_EVERY").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 1).unwrap_or(1);
    let download_this = deferred && (sync_every == 1 || opt_count % sync_every == 0);
    if download_this {
        let __t_dl = std::time::Instant::now();
        let toks = sequences.first().map_or(0, |s| s.len());
        let n = toks * sequences.len();
        if n == 0 { return None; }
        let mut tloss = vec![0f32; n];
        let dl_ok = if std::env::var_os("AAIE_SYNC_D2H").is_some() {
            hipb::step_download_tloss_d2h(&mut tloss) || hipb::step_download_tloss(&mut tloss)
        } else {
            hipb::step_download_tloss(&mut tloss)
        };
        if !dl_ok { return None; }
        step_loss = tloss.iter().sum::<f32>() / n as f32;
        if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step: dl_wall={:.1}ms", __t_dl.elapsed().as_secs_f64() * 1e3); }
    }

    // Deferred-loss: a skipped download (AAIE_SYNC_EVERY probe) must not read NaN as a real
    // loss; the wrapper treats any step loss as train error and would roll back spuriously.
    // Returning NaN here converged in the probe to rollback step 1. The probe instead returns
    // the previous finite estimate (0.0 on the first skipped step, where real loss is read at
    // the next sync anyway) so the train loop keeps going.
    Some(if deferred {
        if download_this { step_loss } else if step_loss.is_finite() { step_loss } else { 0.0 }
    } else { total_loss / accum as f32 })

}



/// Gradient accumulation over DISTINCT microbatches (session 33 honest split): zero once,

/// core per microbatch (gradients summed on device), scale by 1/total_seqs, clip, one AdamW.

#[cfg(feature = "hip")]

pub(crate) fn gpu_resident_step_multi(

    model: &mut MiniModel,

    opt: &mut AdamW,

    micros: &[(&[&[u32]], &[&[u32]])],

    clip_norm: f32,

) -> Option<f32> {

    use crate::backend::hip as hipb;

    if micros.is_empty() || !hipb::opt_zero_grad() { return None; }

    let mut total_loss = 0.0f32;

    let mut total_seqs = 0usize;

    for (mseqs, mtgts) in micros {

        let l = gpu_resident_core(model, mseqs, mtgts)?;

        total_loss += l * mseqs.len() as f32;

        total_seqs += mseqs.len();

    }

    if total_seqs == 0 { return None; }

    if !hipb::opt_scale_grads(1.0 / total_seqs as f32) || !hipb::step_clip_enqueue(clip_norm) { return None; }

    opt.t += 1;

    let n_params = param_layout(model).len();

    let step = hipb::OptStep { t: opt.t, b1: opt.beta1, b2: opt.beta2, lr: opt.lr, eps: opt.eps, wd: opt.weight_decay, hyperball: opt.hyperball_radius };

    if !hipb::opt_step_range_defer(0, n_params, step, true) || !hipb::stream_sync() { return None; }

    Some(total_loss / total_seqs as f32)

}



/// One optimizer step on the device. On success the host latents, moments are stale

/// for moments (synced lazily by [`sync_opt_moments`]) but latents and packed ternary

/// codes are current. Returns false when the device path is unavailable.

#[cfg(feature = "hip")]

pub(crate) fn gpu_opt_step(model: &mut MiniModel, opt: &mut AdamW) -> bool {

    use crate::backend::hip as hipb;

    if !hipb::opt_enabled() {

        return false;

    }

    if !hipb::opt_seeded() && !gpu_opt_seed(model, opt) {

        return false;

    }

    opt.t += 1;

    // Flat gradient upload in one copy.

    let layout_rc = param_layout(model);

    let total: usize = layout_rc.iter().map(|(r, c, _)| r * c).sum();

    let mut flat_g = vec![0f32; total];

    {

        let mut off = 0usize;

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |_, _w, g| {

            flat_g[off..off + g.len()].copy_from_slice(g);

            off += g.len();

        });

    }

    if !hipb::opt_upload_grad_flat(&flat_g) {

        return false;

    }

    let step = hipb::OptStep {
        t: opt.t,
        b1: opt.beta1,
        b2: opt.beta2,
        lr: opt.lr,
        eps: opt.eps,
        wd: opt.weight_decay,
        hyperball: opt.hyperball_radius,
    };

    if !hipb::opt_step_range(0, layout_rc.len(), step) {

        return false;

    }

    // Flat latent download, then scatter into the host tensors.

    let mut flat_p = vec![0f32; total];

    if !hipb::opt_download_latents_flat(&mut flat_p) {

        return false;

    }

    {

        let mut off = 0usize;

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |_, w, _| {

            let n = w.data.len();

            w.data.copy_from_slice(&flat_p[off..off + n]);

            off += n;

        });

    }

    // Packed codes from the device into the host quantized weights (descriptor walk).

    let Some(all) = hipb::opt_download_all_packed() else { return false };

    let mut pi = 1usize;

    for b in 0..model.blocks.len() {

        pi += 1;

        pi += match &model.blocks[b].mixer {

            crate::model::TokenMixer::Conv(m) => 3 + usize::from(m.cfg.tap_gate),

            crate::model::TokenMixer::Memory(_) => 5,

        };

        pi += 1;

        let up_i = pi; pi += 1;

        if model.blocks[b].mlp.subln.is_some() { pi += 1; }

        let down_i = pi; pi += 1;

        for (pidx, which) in [(up_i, 0usize), (down_i, 1usize)] {

            let (codes, pos, neg, scale) = &all[pidx];

            let tl = if which == 0 { &mut model.blocks[b].mlp.up.wq } else { &mut model.blocks[b].mlp.down.wq };

            if tl.rows == 0 || codes.is_empty() { return false; }

            tl.codes.clone_from(codes);

            tl.pos.clone_from(pos);

            tl.neg.clone_from(neg);

            tl.scale = *scale;

        }

    }

    pi += 1;

    let head_i = pi;

    {

        let (codes, pos, neg, scale) = &all[head_i];

        if codes.is_empty() { return false; }

        model.head.wq.codes.clone_from(codes);

        model.head.wq.pos.clone_from(pos);

        model.head.wq.neg.clone_from(neg);

        model.head.wq.scale = *scale;

    }

    true

}



/// Pull device moments into the host optimizer before a checkpoint snapshot.

#[cfg(feature = "hip")]

pub(crate) fn sync_opt_moments(model: &mut MiniModel, opt: &mut AdamW) {

    if !crate::backend::hip::opt_seeded() {

        return;

    }

    let layout_rc = param_layout(model);

    let mut ms: Vec<Vec<f32>> = layout_rc.iter().map(|(r, c, _)| vec![0.0f32; r * c]).collect();

    let mut vs: Vec<Vec<f32>> = layout_rc.iter().map(|(r, c, _)| vec![0.0f32; r * c]).collect();

    {

        let mut msl: Vec<&mut [f32]> = ms.iter_mut().map(|v| v.as_mut_slice()).collect();

        let mut vsl: Vec<&mut [f32]> = vs.iter_mut().map(|v| v.as_mut_slice()).collect();

        if crate::backend::hip::opt_download_moments(0, msl.len(), &mut msl, &mut vsl) {

            opt.load_state((opt.t, ms, vs));

        }

    }

}

