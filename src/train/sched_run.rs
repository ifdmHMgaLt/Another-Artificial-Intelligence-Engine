// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::gpu_seed::{gpu_opt_seed_check, gpu_opt_seed_ex, gpu_sync_host, hipb_seeded};
use super::loop_run::{ResumeState, attach_ema_state, attach_hybrid_state, attach_opt_state, attach_sched_state, restore_params, snapshot_params, sync_muon_moments};
use super::optim::{AdamW, HybridOpt};
use super::resident::{gpu_opt_step, gpu_resident_step, gpu_resident_step_multi, sync_opt_moments};
use super::toy::{OptKind, RunReport, Schedule, clip_grad_norm, evaluate_fixed, scheduled_lr, scheduled_wd};
pub fn train_on_loaders_sched(

    model: &mut MiniModel,

    loader: &mut DataLoader,

    val: Option<&mut DataLoader>,

    steps: usize,

    lr: f32,

    eval_every: usize,

    val_batches: usize,

    save_best: Option<&std::path::Path>,

    sched: &Schedule,

    save_every: Option<&std::path::Path>,

    resume_state: Option<ResumeState>,

) -> RunReport {

    let mut resume = resume_state.unwrap_or_default();

    let mut opt = AdamW::new(lr);

    opt.load_state((resume.t, resume.m.clone(), resume.v.clone()));

    opt.weight_decay = sched.weight_decay;

    // Per-group LR multipliers (embed/head vs body) by traversal index.

    let make_mult = |model: &mut MiniModel| -> Vec<f32> {

        let m = sched.embed_head_lr_mult;

        if m == 1.0 { return Vec::new(); }

        let mut count = 0usize;

        model.for_each_param(&mut count, &mut |_, _, _| {});

        let mut v = vec![1.0f32; count];

        if !v.is_empty() { v[0] = m; }

        // Head (and any MTP heads) are the last parameters: give them the embed multiplier too.

        let nhead = 1 + model.mtp_heads.len();

        for k in 0..nhead {

            if count > k { v[count - 1 - k] = m; }

        }

        v

    };

    let lr_mult = make_mult(model);

    opt.lr_mult = lr_mult.clone();

    opt.hyperball_radius = sched.hyperball_radius;

    // EMA shadow weights (flat, traversal order). Zero decay = off. On resume a saved
    // shadow (EMA1 section) is restored only when its shapes still fit the model;
    // otherwise the shadow restarts from the live weights (same rule as the moments).
    let mut ema_shadow: Vec<Vec<f32>> = if sched.ema_decay > 0.0 {
        let mut want: Vec<usize> = Vec::new();
        {
            let mut idx = 0usize;
            model.for_each_param(&mut idx, &mut |_, w, _| want.push(w.data.len()));
        }
        let fits = !resume.ema.is_empty()
            && resume.ema.len() == want.len()
            && resume.ema.iter().zip(&want).all(|(s, &n)| s.len() == n);
        if fits {
            std::mem::take(&mut resume.ema)
        } else {
            let mut out = Vec::new();
            let mut idx = 0usize;
            model.for_each_param(&mut idx, &mut |_, w, _| out.push(w.data.clone()));
            out
        }
    } else { Vec::new() };

    // EMA steps are applied every EMA_EVERY steps with decay**EMA_EVERY, which keeps the
    // same averaging horizon (on the order of 1/(1-decay) steps) but needs one host sync of
    // the live weights per EMA_EVERY steps instead of one per step. On the resident GPU path
    // a per-step sync stalls the stream and costs far more than the arithmetic it saves.
    const EMA_EVERY: usize = 16;
    let mut steps_since_ema: usize = 0;

    let ema_apply = |model: &mut MiniModel, shadow: &[Vec<f32>]| {

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |i, w, _| {

            if let Some(s) = shadow.get(i) { if s.len() == w.data.len() { w.data.copy_from_slice(s); } }

        });

        model.refresh_ternary();

    };

    let use_muon = sched.opt_kind == OptKind::Muon;

    let mut hybrid = HybridOpt::new(lr);

    hybrid.weight_decay = sched.weight_decay;

    hybrid.lr_mult = lr_mult.clone();

    hybrid.hyperball_radius = sched.hyperball_radius;

    if use_muon && !resume.muon_buf.is_empty() {

        // Muon momentum continues from the checkpoint instead of restarting at zero.

        let buf = std::mem::take(&mut resume.muon_buf);

        hybrid.load_state((resume.t, resume.m, resume.v, buf));

    }

    #[cfg(feature = "hip")]
    let muon_device_ready = {
        if use_muon {
            let ready = crate::backend::hip::muon_ready();
            if ready {
                eprintln!("optimizer           : muon (Muon on 2-D hidden matrices, AdamW elsewhere; device Muon on resident step)");
            } else {
                eprintln!("optimizer           : muon (device kernels unavailable; host path)");
            }
            ready
        } else { false }
    };
    #[cfg(not(feature = "hip"))]
    let muon_device_ready = false;
    if use_muon && !muon_device_ready {
        eprintln!("optimizer           : muon (host hybrid optimizer)");
    }
    // Features the resident device step does not implement yet. Without this gate the
    // run silently trained a different objective: `z_loss` is host-only (device head
    // has no z term) and MTP heads are host-only (extra `backward_hidden` passes).
    // Force the host path and say so once, instead of dropping the terms quietly.
    let resident_blocked_by: Option<&str> = if sched.z_loss > 0.0 {
        Some("z-loss (host-only; device head has no z term)")
    } else if sched.mtp_weight > 0.0 && !model.mtp_heads.is_empty() {
        Some("MTP auxiliary heads (host-only)")
    } else {
        None
    };
    if let Some(why) = resident_blocked_by {
        eprintln!("resident step       : disabled, host training path ({why})");
    }

    let mut history = Vec::with_capacity(steps);

    let mut val_curve = Vec::new();

    let mut best: Option<(usize, f32)> = None;

    let vocab = model.cfg.vocab;



    let val_fixed: Vec<crate::data::Batch> = match (val.as_deref(), val_batches > 0) {

        (Some(v), true) if v.dataset_len() >= 2 => {

            // seq_len from the val loader config; batches capped by what fits.

            v.val_batches(val_batches)

        }

        _ => Vec::new(),

    };

    if !val_fixed.is_empty() {

        if let Some(loss) = evaluate_fixed(model, &val_fixed) {

            val_curve.push((0usize, loss));

        }

    }



    let mut last_good: Option<Vec<Vec<f32>>> = None;

    // LR-schedule resume point: the loop variable below stays 0-based inside this run
    // (eval points, save-every cadence and history all count within the run), so the
    // schedule reads a separate global counter that continues the saved position.
    // Old checkpoints carry no position: `sched_step` starts at 0, the old behavior.
    let mut sched_step = resume.sched_step;

    // Schedule horizon: the saved plan length when the checkpoint carried one, else this
    // run's length (old checkpoints restart the schedule, the historical behavior).
    // `steps` stays the number of iterations in THIS run; pass the remaining count on
    // resume and the saved total keeps the cosine curve on its original course.
    let sched_total = if resume.sched_total > 0 { resume.sched_total } else { steps };

    for step in 0..steps {

        let __t_loop = std::time::Instant::now();
        let __step_timing = std::env::var_os("AAIE_STEP_TIMING").is_some();
        let Some(batch) = loader.next_batch() else {

            break;

        };
        if __step_timing { eprintln!("step {step}: nextbatch_wall={:.1}ms", __t_loop.elapsed().as_secs_f64() * 1e3); }

        for r in 0..batch.batch_size {

            for &t in batch.input_slice(r).iter().chain(batch.target_slice(r)) {

                assert!(

                    (t as usize) < vocab,

                    "batch token {t} is outside the model vocabulary ({vocab})"

                );

            }

        }




        let mut loss_sum = 0.0f32;

        // Mutated only inside the `#[cfg(feature = "hip")]` block below; without the
        // feature it stays false and the host path always runs, so `mut` is unused there.
        #[allow(unused_mut)]
        let mut resident_done = false;

                #[cfg(feature = "hip")]
        {
            if resident_blocked_by.is_none() {
            let seqs: Vec<&[u32]> = (0..batch.batch_size).map(|r| batch.input_slice(r)).collect();

            let tgts: Vec<&[u32]> = (0..batch.batch_size).map(|r| batch.target_slice(r)).collect();

            opt.lr = scheduled_lr(sched_step, sched_total, lr, sched);

            opt.weight_decay = scheduled_wd(sched_step, sched_total, sched);

            if !hipb_seeded(model, &opt) {
                // Seed once: plain AdamW state, or the extended Muon/mask/multipliers.
                if use_muon && muon_device_ready {
                    let _ = gpu_opt_seed_ex(model, &opt, &hybrid, true);
                } else {
                    let _ = gpu_opt_seed_check(model, &opt);
                }
            }

            // Honest gradient accumulation (session 33): AAIE_GRAD_ACCUM=N splits the batch

            // into N distinct microbatches; zero/scale/clip/AdamW run once in the wrapper.

            // Without the env var accum=1 (the pre-existing behaviour, unchanged).

            let accum_n: usize = std::env::var("AAIE_GRAD_ACCUM").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0 && n <= seqs.len()).unwrap_or(1);

            let __t_pre_res = std::time::Instant::now();
            let (res_loss, ev_ms) = {

                #[cfg(feature = "hip")]

                {

                    if use_muon && !muon_device_ready {
                        (None, None)
                    } else if accum_n > 1 {

                        let chunk = seqs.len().div_ceil(accum_n);

                        let micros: Vec<(&[&[u32]], &[&[u32]])> = seqs.chunks(chunk).zip(tgts.chunks(chunk)).collect();

                        crate::backend::hip::timed_on_stream(|| gpu_resident_step_multi(model, &mut opt, &micros, sched.clip_norm))

                    } else {

                        { let __w0 = std::time::Instant::now(); let __r = crate::backend::hip::timed_on_stream(|| gpu_resident_step(model, &mut opt, &seqs, &tgts, sched.clip_norm)); if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step {step}: resident_wall={:.1}ms", __w0.elapsed().as_secs_f64() * 1e3); } __r }

                    }

                }

                #[cfg(not(feature = "hip"))]

                { (gpu_resident_step(model, &mut opt, &seqs, &tgts, sched.clip_norm), None) }

            };

            if std::env::var_os("AAIE_EVENT_TIMING").is_some() {

                if let Some(ms) = ev_ms { eprintln!("hipEvent step: {ms:.3} ms"); }

            }
            if std::env::var_os("AAIE_STEP_TIMING").is_some() { eprintln!("step {step}: post_resident_wall={:.1}ms", __t_pre_res.elapsed().as_secs_f64() * 1e3); }

            if let Some(loss) = res_loss {

                loss_sum = loss * batch.batch_size as f32;

                resident_done = true;

            } else if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() && step < 3 {

                eprintln!("resident-step returned None at step {step}");

            }
            }

        }

        if !resident_done {
        model.zero_grad();

        for r in 0..batch.batch_size {

            let ids = batch.input_ids(r);

            let targets_row = batch.target_slice(r);

            // With a device active the vocabulary projection, its loss and both gradients run

            // there in one exchange; otherwise this returns `None` and the ordinary path runs.

            if sched.chunk_ce > 0 {

                let targets_usize: Vec<usize> = targets_row.iter().map(|&t| t as usize).collect();

                loss_sum += model.chunked_ce_step(&ids, &targets_usize, sched.chunk_ce);

                continue;

            }

            if let Some(loss) = model.head_step(&ids, targets_row) {

                loss_sum += loss;

                continue;

            }

            // Recurrent-depth training: draw a pass count per row when asked. The model

            // temporarily uses fewer loops for this row; training at every depth is what

            // makes extra inference loops useful later.

            let saved_loops = model.cfg.loops;

            if sched.random_loops && saved_loops > 1 {

                let draw = 1 + (((step as u64) * 2654435761 + (r as u64) * 40503 + sched.loop_seed) % saved_loops as u64) as usize;

                model.cfg.loops = draw;

            }

            let logits = model.forward(&ids);

            let targets_usize: Vec<usize> = targets_row.iter().map(|&t| t as usize).collect();

            let (loss, dlogits) = {

                let _p = crate::profile::scope(crate::profile::Part::Loss);

                crate::nn::loss::cross_entropy_z(&logits, &targets_usize, sched.z_loss)

            };

            model.backward(&dlogits);

            model.cfg.loops = saved_loops;

            loss_sum += loss;

            // MTP auxiliary losses (host path only): extra heads predict tokens +2/+3

            // from the same hidden states. Their gradients flow into the shared trunk

            // through a second backward-like pass (the norm_f cache still holds the MLP

            // outputs, so a targeted backward from the MTP head still reaches the trunk).

            if sched.mtp_weight > 0.0 && !model.mtp_heads.is_empty() {

                loss_sum += model.mtp_aux_step(&ids, &targets_usize, sched.mtp_weight);

            }

        }

        model.scale_grads(1.0 / batch.batch_size as f32);

        let _gnorm = clip_grad_norm(model, sched.clip_norm);

        opt.lr = scheduled_lr(sched_step, sched_total, lr, sched);

        opt.weight_decay = scheduled_wd(sched_step, sched_total, sched);

        #[cfg(feature = "hip")]
        let gpu_opt_done = if use_muon && !muon_device_ready { false } else if resident_done { true } else { gpu_opt_step(model, &mut opt) };

        #[cfg(not(feature = "hip"))]

        let gpu_opt_done = false;

        if gpu_opt_done {

            // Device AdamW + re-pack done; latents and codes already on the host.

        } else if use_muon {

            hybrid.lr = scheduled_lr(sched_step, sched_total, lr, sched);

            hybrid.weight_decay = scheduled_wd(sched_step, sched_total, sched);

            {

                let _p = crate::profile::scope(crate::profile::Part::Opt);

                hybrid.apply(model);

            }

            {

                let _p = crate::profile::scope(crate::profile::Part::Requant);

                model.refresh_ternary();

            }

        } else {

            {

                let _p = crate::profile::scope(crate::profile::Part::Opt);

                opt.apply(model);

            }

            {

                let _p = crate::profile::scope(crate::profile::Part::Requant);

                model.refresh_ternary();

            }

        }

        }

        // EMA shadow update (after a successful optimizer step, resident or host), throttled
        // to one sync per EMA_EVERY steps; the decay is raised to the same power so the
        // horizon in steps is unchanged.

        steps_since_ema += 1;
        if sched.ema_decay > 0.0 && !ema_shadow.is_empty() && steps_since_ema >= EMA_EVERY {

            #[cfg(feature = "hip")]

            if resident_done { let _ = gpu_sync_host(model); }

            let d = sched.ema_decay.powi(steps_since_ema as i32);
            steps_since_ema = 0;

            let mut idx = 0usize;

            model.for_each_param(&mut idx, &mut |i, w, _| {

                if let Some(s) = ema_shadow.get_mut(i) {

                    if s.len() == w.data.len() {

                        for (sv, wv) in s.iter_mut().zip(&w.data) { *sv = d * *sv + (1.0 - d) * *wv; }

                    }

                }

            });

        }

        #[cfg(not(feature = "hip"))]

        let _ = resident_done;

        let step_loss = loss_sum / batch.batch_size as f32;

        if !step_loss.is_finite() {

            // Divergence guard: roll back to the last finite-loss weights and stop.

            eprintln!("rollback            : non-finite loss at step {} (loss={step_loss}); restoring last good weights", step + 1);

            if let Some(snap) = &last_good {

                restore_params(model, snap);

            }

            history.push(step_loss);

            break;

        }

        let finite_then_rollback = step_loss.is_finite() && {

            // Snapshot only when the next step might diverge: a full params copy per step

            // (7.4M floats) costs host RAM bandwidth but no GPU time, and the rollback

            // it feeds has never fired in any recorded run. Take the snapshot only in

            // the first 20 steps (where divergence actually appears) and every 500th

            // step thereafter, so a later blow-up still restores a recent good state.

            step < 20 || (step + 1) % 500 == 0

        };

        if finite_then_rollback && !resident_done {

            last_good = Some(snapshot_params(model));

        }
        if __step_timing { eprintln!("step {step}: loop_wall={:.1}ms", __t_loop.elapsed().as_secs_f64() * 1e3); }

        history.push(step_loss);

        sched_step += 1;

        if let Some(path) = save_every {

            if (step + 1) % 500 == 0 || step + 1 == steps {

                #[cfg(feature = "hip")]

                if resident_done {

                    let _ = gpu_sync_host(model);

                    model.refresh_ternary();

                }

                let tag = format!("step{}", step + 1);

                let mut ckpt = crate::checkpoint::Checkpoint::capture(model, &tag);

                #[cfg(feature = "hip")]

                sync_opt_moments(model, &mut opt);
                if use_muon && muon_device_ready { sync_muon_moments(&mut hybrid); }

                if use_muon {

                    attach_hybrid_state(&hybrid, &mut ckpt);

                } else {

                    attach_ema_state(&ema_shadow, &mut ckpt);

                    attach_opt_state(&opt, &mut ckpt);

                }

                attach_sched_state(sched_step, sched_total, &mut ckpt);

                match ckpt.write(path) {

                    Ok(()) => eprintln!(

                        "checkpoint          : step {} -> {}",

                        step + 1,

                        path.display()

                    ),

                    Err(e) => eprintln!("checkpoint          : write failed at step {}: {e}", step + 1),

                }

            }

        }



        let is_last = step + 1 == steps;

        if !val_fixed.is_empty() {

            if eval_every > 0 && (is_last || (step + 1) % eval_every == 0) {

                #[cfg(feature = "hip")]

                if resident_done {

                    let _ = gpu_sync_host(model);

                    model.refresh_ternary();

                }

                // EMA eval: swap the shadow weights in, measure, swap the live ones back.

                let mut live_backup: Vec<Vec<f32>> = Vec::new();

                if sched.ema_decay > 0.0 && !ema_shadow.is_empty() {

                    let mut idx = 0usize;

                    model.for_each_param(&mut idx, &mut |_, w, _| live_backup.push(w.data.clone()));

                    ema_apply(model, &ema_shadow);

                }

                let eval_loss = evaluate_fixed(model, &val_fixed);

                if !live_backup.is_empty() {

                    // Restore live weights (shadow stays untouched: it is the EMA state).

                    let mut idx = 0usize;

                    model.for_each_param(&mut idx, &mut |i, w, _| {

                        if let Some(s) = live_backup.get(i) { if s.len() == w.data.len() { w.data.copy_from_slice(s); } }

                    });

                    model.refresh_ternary();

                }

                if let Some(loss) = eval_loss {

                    val_curve.push((step + 1, loss));

                    if let Some(path) = save_best {

                        if best.map_or(true, |(_, b)| loss < b) {

                            let tag = format!("best-val{loss:.4}-step{}", step + 1);

                            let mut ckpt = crate::checkpoint::Checkpoint::capture(model, &tag);

                            #[cfg(feature = "hip")]

                sync_opt_moments(model, &mut opt);
                if use_muon && muon_device_ready { sync_muon_moments(&mut hybrid); }

                if use_muon {

                    attach_hybrid_state(&hybrid, &mut ckpt);

                } else {

                    attach_ema_state(&ema_shadow, &mut ckpt);

                    attach_opt_state(&opt, &mut ckpt);

                }

                attach_sched_state(sched_step, sched_total, &mut ckpt);

                            match ckpt.write(path) {

                                Ok(()) => {

                                    best = Some((step + 1, loss));

                                    eprintln!(

                                        "best checkpoint   : val {loss:.4} @ step {} -> {}",

                                        step + 1,

                                        path.display()

                                    );

                                }

                                Err(e) => eprintln!(

                                    "best checkpoint   : write failed at step {}: {e}",

                                    step + 1

                                ),

                            }

                        }

                    }

                }

            }

        }

    }



    RunReport {

        history,

        val: val_curve,

        best,

    }

}



/// Mean loss of the current model on `examples`.

pub fn evaluate(model: &mut MiniModel, examples: &[(Vec<usize>, Vec<usize>)]) -> f32 {

    let mut total = 0.0f32;

    for (ids, targets) in examples {

        let logits = model.forward(ids);

        let (loss, _) = cross_entropy(&logits, targets);

        total += loss;

    }

    total / examples.len().max(1) as f32

}



/// Finite-difference gradient check helper (used by the subsystem tests).

///

/// Perturbs `param[i]` by `±eps`, re-evaluates `loss_fn` and returns the central difference.

pub fn numeric_grad(loss_fn: &mut dyn FnMut() -> f32, param: &mut Tensor, i: usize, eps: f32) -> f32 {

    let original = param.data[i];

    param.data[i] = original + eps;

    let plus = loss_fn();

    param.data[i] = original - eps;

    let minus = loss_fn();

    param.data[i] = original;

    (plus - minus) / (2.0 * eps)

}

