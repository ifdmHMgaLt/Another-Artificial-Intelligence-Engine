//! Architecture probes v2 (CPU only, small models). Loss is measured ONLY on
//! answer positions: the copy target at distance D, and the induction answer
//! token. Filler positions are ignored, so the number reads directly as
//! "did the model retrieve the token from D steps ago".
//! Random baseline for a 48-token answer alphabet is ln(48) = 3.87; perfect
//! retrieval tends to 0.

use std::time::Instant;

use aaie::model::{Config, MiniModel, MixerKind};
use aaie::nn::loss::cross_entropy;
use aaie::nn::Module;
use aaie::rng::Rng;

const VOCAB: usize = 64;
const ANSWER_LO: usize = 8;
const ANSWER_HI: usize = 56; // answers drawn from [8, 56)
const FILL_LO: usize = 1;
const FILL_HI: usize = 7; // fillers [1, 7)

fn cfg(kind: MixerKind, dil: [usize; 12], window: usize, tap_gate: bool) -> Config {
    Config {
        vocab: VOCAB,
        d_model: 64,
        n_layers: 2,
        dilations: dil,
        d_ff: 128,
        tap_gate,
        bos_eos: false,
        kind,
        attn_window: window,
        subln: false,
        act: aaie::nn::act::ActKind::Silu,
        dilations_by_layer: None,
        tied_embed_head: false,
        mup: false,
        pool_levels: 0,
        pool_stride: aaie::mixer::DEFAULT_POOL_STRIDE,
        peri_ln: false,
        loops: aaie::model::DEFAULT_LOOPS,
        moe_experts: aaie::model::DEFAULT_MOE_EXPERTS,
        moe_topk: aaie::model::DEFAULT_MOE_TOPK,
        mtp_heads: aaie::model::DEFAULT_MTP_HEADS,
    }
}

fn ans(r: &mut Rng) -> usize {
    ANSWER_LO + r.below(ANSWER_HI - ANSWER_LO)
}

fn fill(r: &mut Rng) -> usize {
    FILL_LO + r.below(FILL_HI - FILL_LO)
}

/// Sequence: key, (dist-1) fillers, key, then fillers to pad. Answer position is
/// the second key (predicting it needs the first at distance `dist`).
/// Variable-distance copy: distance drawn per example from a set, answer masked.
/// Prevents overfitting to one dilation layout.
fn copy_var_example(r: &mut Rng, len: usize) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
    let dists = [8usize, 33, 97, 250, 384, 460];
    let dist = dists[r.below(dists.len())];
    copy_example(r, dist, len)
}

/// Multi-key retrieval: seq holds key1..keyK answers, then a query key repeats
/// one of them later; only the queried answer counts.
fn multikey_example(r: &mut Rng, len: usize) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
    let mut ids: Vec<usize> = Vec::new();
    let mut mask: Vec<bool> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    // plant K pairs
    for _ in 0..6 {
        let (a, b) = (ans(r), ans(r));
        pairs.push((a, b));
        for v in [a, b] { ids.push(v); mask.push(false); }
        for _ in 0..3 { ids.push(fill(r)); mask.push(false); }
    }
    // query one planted key at a random later position (after >=50 fillers)
    let (qa, qb) = pairs[r.below(pairs.len())];
    for _ in 0..50 { ids.push(fill(r)); mask.push(false); }
    ids.push(qa); mask.push(false);
    ids.push(qb); mask.push(true);
    while ids.len() < len { ids.push(fill(r)); mask.push(false); }
    ids.truncate(len); mask.truncate(len);
    let mut targets = ids.clone();
    targets.rotate_left(1);
    if !targets.is_empty() { *targets.last_mut().unwrap() = 0; }
    let mut mask2 = mask.clone();
    for p in 1..ids.len() { if mask[p] { mask2[p - 1] = true; } mask2[p] = false; }
    (ids, targets, mask2)
}

/// Noisy copy: copy at distance D but filler alphabet widened with noise tokens
/// drawn from the answer range (harder distractors).
fn copy_noise_example(r: &mut Rng, dist: usize, len: usize) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
    let mut ids = Vec::with_capacity(len);
    let mut mask = Vec::with_capacity(len);
    while ids.len() < len {
        let k = ans(r);
        ids.push(k); mask.push(false);
        for _ in 1..dist {
            if ids.len() >= len { break; }
            // 30% answer-range noise, else filler
            let v = if r.next_f32() < 0.3 { ans(r) } else { fill(r) };
            ids.push(v); mask.push(false);
        }
        if ids.len() >= len { break; }
        ids.push(k); mask.push(true);
    }
    ids.truncate(len); mask.truncate(len);
    let mut targets = ids.clone();
    targets.rotate_left(1);
    if !targets.is_empty() { *targets.last_mut().unwrap() = 0; }
    let mut mask2 = mask.clone();
    for p in 1..ids.len() { if mask[p] { mask2[p - 1] = true; } mask2[p] = false; }
    (ids, targets, mask2)
}

fn copy_example(r: &mut Rng, dist: usize, len: usize) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
    let mut ids = Vec::with_capacity(len);
    let mut mask = Vec::with_capacity(len);
    while ids.len() < len {
        let k = ans(r);
        ids.push(k);
        mask.push(false);
        for _ in 1..dist {
            if ids.len() >= len { break; }
            ids.push(fill(r));
            mask.push(false);
        }
        if ids.len() >= len { break; }
        ids.push(k);
        mask.push(true);
    }
    ids.truncate(len);
    mask.truncate(len);
    // Targets are the NEXT token (standard LM shift). A copy answer at position p
    // is scored at position p-1, where the model must recall the key from dist back.
    let mut targets = ids.clone();
    targets.rotate_left(1);
    if !targets.is_empty() { *targets.last_mut().unwrap() = 0; }
    let mut mask2 = mask.clone();
    for p in 1..ids.len() {
        if mask[p] { mask2[p - 1] = true; }
        mask2[p] = false;
    }
    (ids, targets, mask2)
}

/// Induction: pair (a,b); a repeats later, b must follow. Only the repeated b
/// counts.
fn induction_example(r: &mut Rng, len: usize) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
    let mut ids: Vec<usize> = Vec::new();
    let mut mask: Vec<bool> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    while ids.len() < len {
        if !pairs.is_empty() && r.next_f32() < 0.5 {
            let (a, b) = pairs[r.below(pairs.len())];
            ids.push(a);
            mask.push(false);
            if ids.len() < len {
                ids.push(b);
                mask.push(true); // shifted to the preceding `a` below
            }
        } else {
            let (a, b) = (ans(r), ans(r));
            pairs.push((a, b));
            ids.push(a);
            mask.push(false);
            if ids.len() < len {
                ids.push(b);
                mask.push(false);
            }
        }
    }
    ids.truncate(len);
    mask.truncate(len);
    let mut targets = ids.clone();
    targets.rotate_left(1);
    if !targets.is_empty() { *targets.last_mut().unwrap() = 0; }
    let mut mask2 = mask.clone();
    for p in 1..ids.len() { if mask[p] { mask2[p - 1] = true; } mask2[p] = false; }
    (ids, targets, mask2)
}

/// Masked cross-entropy over answer positions only.
fn masked_loss(model: &mut MiniModel, ids: &[usize], targets: &[usize], mask: &[bool]) -> f32 {
    let logits = model.forward(ids);
    let rows = logits.rows();
    let cols = logits.cols();
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for t in 0..rows {
        if mask.get(t).copied().unwrap_or(false) {
            let row = &logits.data[t * cols..(t + 1) * cols];
            let y = targets[t].min(cols - 1);
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let s: f32 = row.iter().map(|v| (v - mx).exp()).sum();
            sum += mx + s.ln() - row[y];
            n += 1;
        }
    }
    if n == 0 { f32::NAN } else { sum / n as f32 }
}

fn run_batch(
    model: &mut MiniModel,
    gen: &dyn Fn(&mut Rng) -> (Vec<usize>, Vec<usize>, Vec<bool>),
    rng: &mut Rng,
    batch: usize,
    train: bool,
    lr: f32,
) -> f32 {
    let mut total = 0.0f32;
    model.zero_grad();
    for _ in 0..batch {
        let (ids, targets, mask) = gen(rng);
        if train {
            let logits = model.forward(&ids);
            let (_full, dlogits) = cross_entropy(&logits, &targets);
            // Zero gradients on non-answer positions before backward.
            let mut d = dlogits;
            let cols = d.cols();
            for t in 0..d.rows() {
                let keep = mask.get(t).copied().unwrap_or(false);
                if !keep {
                    for v in &mut d.data[t * cols..(t + 1) * cols] {
                        *v = 0.0;
                    }
                }
            }
            model.backward(&d);
        }
        total += masked_loss(model, &ids, &targets, &mask);
    }
    if train {
        model.scale_grads(1.0 / batch as f32);
        aaie::train::AdamW::new(lr).apply(model);
        model.refresh_ternary();
    }
    total / batch as f32
}

fn probe(
    name: &str,
    c: Config,
    gen: &dyn Fn(&mut Rng) -> (Vec<usize>, Vec<usize>, Vec<bool>),
    steps: usize,
) {
    let mut model = MiniModel::new(c, 3);
    let mut rng = Rng::new(11);
    let t0 = Instant::now();
    let mut last = f32::NAN;
    for _ in 0..steps {
        last = run_batch(&mut model, gen, &mut rng, 8, true, 3e-3);
    }
    let mut vrng = Rng::new(1234);
    let mut acc = 0.0f32;
    let reps = 12;
    for _ in 0..reps {
        acc += run_batch(&mut model, gen, &mut vrng, 8, false, 0.0);
    }
    let dt = t0.elapsed().as_secs_f32();
    println!(
        "{name:<40} steps={steps:<5} answer_val={:.4} (random 3.87) time={dt:.1}s train_last={last:.4}",
        acc / reps as f32
    );
}

fn main() {
    let steps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    println!("arch bench v2: steps={steps} vocab={VOCAB} d_model=64 layers=2 batch=8 seq=512");
    let near = [1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
    let far = aaie::mixer::DEFAULT_DILATIONS;

    for dist in [8usize, 32, 128, 384, 700] {
        let g = move |r: &mut Rng| copy_example(r, dist, 512);
        probe(&format!("copy d={dist} conv-far"), cfg(MixerKind::Conv, far, 64, false), &g, steps);
        probe(&format!("copy d={dist} conv-near"), cfg(MixerKind::Conv, near, 64, false), &g, steps);
        if dist == 700 {
            probe("copy d=700 attn-w64", cfg(MixerKind::Memory, far, 64, false), &g, steps);
            probe("copy d=700 conv-far tapgate", cfg(MixerKind::Conv, far, 64, true), &g, steps);
        }
    }
    let gi = |r: &mut Rng| induction_example(r, 512);
    probe("induction conv-far", cfg(MixerKind::Conv, far, 64, false), &gi, steps);
    probe("induction attn-w64", cfg(MixerKind::Memory, far, 64, false), &gi, steps);
    let gv = |r: &mut Rng| copy_var_example(r, 512);
    probe("copy var-dist conv-far", cfg(MixerKind::Conv, far, 64, false), &gv, steps);
    probe("copy var-dist conv-near", cfg(MixerKind::Conv, near, 64, false), &gv, steps);
    let gm = |r: &mut Rng| multikey_example(r, 512);
    probe("multikey conv-far", cfg(MixerKind::Conv, far, 64, false), &gm, steps);
    probe("multikey attn-w64", cfg(MixerKind::Memory, far, 64, false), &gm, steps);
    let gn = |r: &mut Rng| copy_noise_example(r, 128, 512);
    probe("copy noisy d128 conv-far", cfg(MixerKind::Conv, far, 64, false), &gn, steps);
    probe("copy noisy d128 attn-w64", cfg(MixerKind::Memory, far, 64, false), &gn, steps);
    println!("done");
}
