// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::loop_run::{train_on_loaders};
use super::optim::{AdamW, HybridOpt};
use super::sched_run::{train_on_loaders_sched};
#[derive(Clone, Copy, Debug)]

pub struct TrainConfig {

    pub steps: usize,

    pub lr: f32,

    pub seq_len: usize,

    pub batch: usize,

}



impl Default for TrainConfig {

    fn default() -> Self {

        Self {

            steps: 200,

            lr: 1e-2,

            seq_len: 24,

            batch: 4,

        }

    }

}



/// One toy example: predict `(token + 1) % vocab`, which needs no long-range memory but does

/// exercise the entire data → forward → backward → ternary-update chain.

pub fn toy_example(rng: &mut Rng, vocab: usize, seq_len: usize) -> (Vec<usize>, Vec<usize>) {

    let ids: Vec<usize> = (0..seq_len).map(|_| rng.below(vocab)).collect();

    let targets: Vec<usize> = ids.iter().map(|&t| (t + 1) % vocab).collect();

    (ids, targets)

}



/// Train on the toy task, returning the loss history (one entry per optimizer step).

pub fn train_toy(model: &mut MiniModel, tc: &TrainConfig, seed: u64) -> Vec<f32> {

    let mut rng = Rng::new(seed);

    let mut opt = AdamW::new(tc.lr);

    let mut history = Vec::with_capacity(tc.steps);



    for _ in 0..tc.steps {


        model.zero_grad();
        let mut loss_sum = 0.0f32;

        for _ in 0..tc.batch {

            let (ids, targets) = toy_example(&mut rng, model.cfg.vocab, tc.seq_len);

            let logits = model.forward(&ids);

            let (loss, dlogits) = cross_entropy(&logits, &targets);

            model.backward(&dlogits);

            loss_sum += loss;

        }

        model.scale_grads(1.0 / tc.batch as f32);

        opt.apply(model);

        model.refresh_ternary();

        history.push(loss_sum / tc.batch as f32);

    }

    history

}



/// Train on batches from a [`crate::data::DataLoader`] (real token streams).

///

/// The loader runs its own thread, so batches are usually already waiting when the loop asks.

/// Token ids are validated against the model vocabulary instead of being silently clamped.

pub fn train_on_loader(

    model: &mut MiniModel,

    loader: &mut DataLoader,

    steps: usize,

    lr: f32,

) -> Vec<f32> {

    train_on_loaders(model, loader, None, steps, lr, 0, 0, None).history

}



/// Result of [`train_on_loaders`]: the training curve plus the held-out curve.

#[derive(Clone, Debug, Default)]

pub struct RunReport {

    /// Mean training loss per optimizer step.

    pub history: Vec<f32>,

    /// `(step, validation loss)` pairs, measured **after** that step's update.

    pub val: Vec<(usize, f32)>,

    /// `(step, validation loss)` of the checkpoint written to `save_best`, if any.

    ///

    /// Only measurements taken **after** an optimizer step can become "best": the step-0 number

    /// is the untrained model and saving it would just record the initialisation.

    pub best: Option<(usize, f32)>,

}



impl RunReport {

    /// Last measured validation loss, if a validation loader was supplied.

    pub fn final_val(&self) -> Option<f32> {

        self.val.last().map(|&(_, v)| v)

    }



    /// Best (lowest) validation loss seen after a step, and the step it was seen at.

    pub fn best_val(&self) -> Option<(usize, f32)> {

        self.best

    }

}



/// Deterministic validation on a fixed set of evenly spaced windows (see

/// `Dataset::val_batches`). Same windows at every evaluation: the val curve then measures

/// the model, not the sampler. `tokens`/`targets` come from `Dataset::val_batches`.

pub fn evaluate_fixed(model: &mut MiniModel, batches: &[crate::data::Batch]) -> Option<f32> {

    let vocab = model.cfg.vocab;

    let mut total = 0.0f32;

    let mut rows = 0usize;

    for batch in batches {

        for r in 0..batch.batch_size {

            for &t in batch.input_slice(r).iter().chain(batch.target_slice(r)) {

                assert!(

                    (t as usize) < vocab,

                    "validation token {t} is outside the model vocabulary ({vocab})"

                );

            }

            let ids = batch.input_ids(r);

            let targets_u32 = batch.target_slice(r);

            let loss = match model.head_loss(&ids, targets_u32) {

                Some(loss) => loss,

                None => {

                    let targets: Vec<usize> = targets_u32.iter().map(|&t| t as usize).collect();

                    let logits = model.forward(&ids);

                    cross_entropy(&logits, &targets).0

                }

            };

            total += loss;

            rows += 1;

        }

    }

    if rows == 0 { None } else { Some(total / rows as f32) }

}



/// Training schedule knobs. Default shape: warmup, then stable (constant peak),

/// then a short decay — the WSD schedule. With `stable_frac = 0.8` and

/// `min_frac = 0.1` this is close to cosine but lets you branch a fine-tune out of the

/// stable phase and finish with decay without restarting the whole run.

#[derive(Clone, Copy, Debug)]

pub struct Schedule {

    pub warmup_steps: usize,

    pub weight_decay: f32,

    /// Drop weight decay to zero after this fraction of the run (0.0 = never; 1.0 = at the end).

    /// Decoupled decay keeps latent ternary weights from ballooning early, but late it shoves

    /// settled weights back across the ±0.5γ quantization threshold into zero. BitNet recipes

    /// turn it off for the second half; keep it opt-in so old runs stay reproducible.

    pub wd_off_frac: f32,

    pub clip_norm: f32,

    pub min_frac: f32,

    /// Fraction of the post-warmup run spent at constant peak LR before decay starts.

    /// `1.0` = no stable phase (historical cosine-to-end behaviour).

    pub stable_frac: f32,

    /// Optimizer kind: `adamw` (default) or `muon` (hybrid Muon+AdamW, see [`HybridOpt`]).

    pub opt_kind: OptKind,

    /// Chunked cross-entropy rows per chunk (0 = full-token logits, historical path).

    pub chunk_ce: usize,

    /// z-loss coefficient on `logsumexp(logits)^2` (0 = off). CPU path only for now:

    /// the device head kernel has no z term, so a nonzero value forces the host path.

    pub z_loss: f32,

    /// Learning-rate multiplier for the embedding table (index 0) and the main head.

    /// `1.0` = uniform (historical). Only the host AdamW/HybridOpt honour it today;

    /// the resident device step keeps one LR (see train_on_loaders_sched).

    pub embed_head_lr_mult: f32,

    /// Hyperball radius for 2-D latents (0 = off). Host optimizer / device AdamW both

    /// project. When on, weight decay is typically set to 0 by the caller.

    pub hyperball_radius: f32,

    /// Weight of the MTP auxiliary losses (0 = off). MTP runs on the host path only.

    pub mtp_weight: f32,

    /// EMA decay for the shadow weights (0 = off; e.g. 0.999). When on, checkpoints and

    /// validation use the EMA copy (swapped in at eval, restored after).

    pub ema_decay: f32,

    /// Seed for the per-row loop-count draw when `--loops` > 1 trains with a random

    /// number of passes per row (recurrent-depth training). 0 = fixed full loops.

    pub loop_seed: u64,

    /// When true and `Config::loops > 1`, each training row draws its pass count from

    /// 1..=loops (and the loss is measured at that depth): the stack learns to be

    /// useful at every depth, which is what makes inference-time loop scaling work.

    pub random_loops: bool,

}



#[derive(Clone, Copy, Debug, PartialEq, Eq)]

pub enum OptKind {

    AdamW,

    Muon,

}



impl OptKind {

    pub fn parse(s: &str) -> Result<Self, String> {

        match s.trim().to_ascii_lowercase().as_str() {

            "adamw" | "adam" => Ok(OptKind::AdamW),

            "muon" => Ok(OptKind::Muon),

            other => Err(format!("unknown optimizer '{other}': use adamw | muon")),

        }

    }

    pub fn name(&self) -> &'static str {

        match self { OptKind::AdamW => "adamw", OptKind::Muon => "muon" }

    }

}



impl Default for Schedule {

    fn default() -> Self {

        Self {

            warmup_steps: 0,

            weight_decay: 0.01,

            wd_off_frac: 0.0,

            clip_norm: 1.0,

            min_frac: 0.1,

            stable_frac: 1.0,

            opt_kind: OptKind::AdamW,

            chunk_ce: 0,

            z_loss: 0.0,

            embed_head_lr_mult: 1.0,

            hyperball_radius: 0.0,

            mtp_weight: 0.0,

            ema_decay: 0.0,

            loop_seed: 7,

            random_loops: false,

        }

    }

}



/// Weight decay to use at `step` of `total`: full decay, then 0.0 once the step reaches

/// `wd_off_frac` of the run. A fraction of 0.0 (or >= 1.0) means constant decay.

pub fn scheduled_wd(step: usize, total: usize, sched: &Schedule) -> f32 {

    let f = sched.wd_off_frac;

    if f > 0.0 && f < 1.0 && total > 0 && (step as f32) >= f * total as f32 {

        0.0

    } else {

        sched.weight_decay

    }

}



pub fn scheduled_lr(step: usize, total: usize, peak: f32, sched: &Schedule) -> f32 {

    let total = total.max(1) as f32;

    let s = step as f32;

    if sched.warmup_steps > 0 && step < sched.warmup_steps {

        return peak * (s + 1.0) / sched.warmup_steps as f32;

    }

    let decay_span = (total - sched.warmup_steps as f32).max(1.0);

    let progress = ((s - sched.warmup_steps as f32) / decay_span).clamp(0.0, 1.0);

    // WSD: hold the peak for `stable_frac` of the post-warmup run, then cosine-decay

    // to `min_frac` over the remaining tail. stable_frac >= 1.0 is the old behaviour

    // (cosine over the whole post-warmup span) — return-peak must not swallow it.

    let stable = sched.stable_frac.clamp(0.0, 1.0);

    if stable < 1.0 && progress < stable {

        return peak;

    }

    let tail = if stable >= 1.0 {

        progress

    } else {

        ((progress - stable) / (1.0 - stable).max(1e-6)).clamp(0.0, 1.0)

    };

    let cos = 0.5 * (1.0 + (std::f32::consts::PI * tail).cos());

    peak * (sched.min_frac + (1.0 - sched.min_frac) * cos)

}



/// Global-norm gradient clipping over every parameter of `model`. Returns the pre-clip norm.

pub fn clip_grad_norm(model: &mut MiniModel, max_norm: f32) -> f32 {

    if max_norm <= 0.0 || !max_norm.is_finite() {

        return 0.0;

    }

    let mut total_sq = 0.0f64;

    let mut idx = 0usize;

    model.for_each_param(&mut idx, &mut |_, _w, g| {

        for &v in g.iter() {

            total_sq += (v as f64) * (v as f64);

        }

    });

    let norm = total_sq.sqrt() as f32;

    if norm > max_norm && norm > 0.0 {

        let scale = max_norm / norm;

        let mut idx = 0usize;

        model.for_each_param(&mut idx, &mut |_, _w, g| {

            for v in g.iter_mut() {

                *v *= scale;

            }

        });

    }

    norm

}

