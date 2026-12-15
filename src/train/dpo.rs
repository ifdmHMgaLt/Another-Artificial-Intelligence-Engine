// split from src/train.rs; see the parent file for the module doc.
use super::*;
use super::optim::AdamW;

/// One preference pair: the same prompt, a chosen (good) completion and a
/// rejected (bad) completion, already tokenized. Log-probs are over the
/// completion tokens only; the prompt is the shared prefix.
#[derive(Clone, Debug)]
pub struct PrefPair {
    pub prompt: Vec<usize>,
    pub chosen: Vec<usize>,
    pub rejected: Vec<usize>,
}

/// DPO training knobs. `beta` scales the implicit-reward gap; `sft_weight`
/// adds a plain next-token loss on the chosen completion (a small anchor that
/// stops likelihood displacement, where the chosen answer's absolute
/// probability falls while the margin grows).
#[derive(Clone, Copy, Debug)]
pub struct DpoConfig {
    pub beta: f32,
    pub lr: f32,
    pub weight_decay: f32,
    pub sft_weight: f32,
    pub clip_norm: f32,
}

impl Default for DpoConfig {
    fn default() -> Self {
        Self { beta: 0.1, lr: 5e-7, weight_decay: 0.0, sft_weight: 1.0, clip_norm: 1.0 }
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softplus(x: f32) -> f32 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Sum of `log p(token_t)` over the completion positions of one (prompt,
/// completion) pair under the model's current weights. The last prompt token
/// predicts the first completion token, so positions `prompt_len-1 ..`
/// of the shifted stream carry the completion log-probs. Empty completion
/// returns 0.0 (no signal; the caller skips such pairs).
pub fn seq_logprob(model: &mut MiniModel, prompt: &[usize], completion: &[usize]) -> f32 {
    if completion.is_empty() || prompt.is_empty() {
        return 0.0;
    }
    let mut ids: Vec<usize> = Vec::with_capacity(prompt.len() + completion.len());
    ids.extend_from_slice(prompt);
    ids.extend_from_slice(completion);
    let logits = model.forward(&ids);
    let mut sum = 0.0f32;
    for (k, &tok) in completion.iter().enumerate() {
        let row = logits.row(prompt.len() - 1 + k);
        let mut max = f32::NEG_INFINITY;
        for &v in row {
            if v > max {
                max = v;
            }
        }
        let mut s = 0.0f32;
        for &v in row {
            s += (v - max).exp();
        }
        let lse = max + s.ln();
        sum += row[tok.min(row.len() - 1)] - lse;
    }
    sum
}

/// dlogits for `sum log p(completion)` along one sequence, with the CTRL
/// sign convention of the DPO gradient: increasing a chosen completion's
/// log-prob and decreasing a rejected one's. `coef` already carries the
/// `-beta * sigmoid(-z)` factor, so this returns `coef * d(-sumlogp)`.
fn completion_dlogits(
    logits: &Tensor,
    prompt_len: usize,
    completion: &[usize],
    coef: f32,
) -> Tensor {
    let tokens = logits.rows();
    let vocab = logits.cols();
    let mut d = Tensor::zeros(vec![tokens, vocab]);
    if completion.is_empty() {
        return d;
    }
    for (k, &tok) in completion.iter().enumerate() {
        let t = prompt_len - 1 + k;
        if t >= tokens {
            break;
        }
        let row = logits.row(t);
        let mut max = f32::NEG_INFINITY;
        for &v in row {
            if v > max {
                max = v;
            }
        }
        let mut s = 0.0f32;
        for &v in row {
            s += (v - max).exp();
        }
        let lse = max + s.ln();
        let drow = d.row_mut(t);
        for j in 0..vocab {
            drow[j] += coef * (row[j] - lse).exp();
        }
        drow[tok.min(vocab - 1)] -= coef;
    }
    d
}

/// One DPO step on a batch of pairs. `reference` supplies frozen log-probs
/// per pair (same order); returns `(mean_loss, mean_margin, accuracy)`.
/// The implicit-reward margin per pair is
/// `beta * [(logp_chosen - ref_chosen) - (logp_rejected - ref_rejected)]`
/// and accuracy is the share of pairs with margin > 0.
pub fn dpo_step(
    model: &mut MiniModel,
    _reference: &mut MiniModel,
    pairs: &[PrefPair],
    ref_logp: &[(f32, f32)],
    cfg: &DpoConfig,
    opt: &mut AdamW,
) -> (f32, f32, f32) {
    assert_eq!(pairs.len(), ref_logp.len(), "dpo_step: pair/ref count mismatch");
    model.zero_grad();
    let mut loss_sum = 0.0f32;
    let mut margin_sum = 0.0f32;
    let mut correct = 0usize;
    let n = pairs.len().max(1);
    for (pair, &(ref_c, ref_r)) in pairs.iter().zip(ref_logp.iter()) {
        if pair.chosen.is_empty() || pair.rejected.is_empty() || pair.prompt.is_empty() {
            continue;
        }
        // Policy log-probs (forward only; backward below uses its own forward
        // so the caches match the gradient we hand back).
        let pol_c = seq_logprob(model, &pair.prompt, &pair.chosen);
        let pol_r = seq_logprob(model, &pair.prompt, &pair.rejected);
        let z = cfg.beta * ((pol_c - ref_c) - (pol_r - ref_r));
        loss_sum += softplus(-z);
        margin_sum += z;
        if z > 0.0 {
            correct += 1;
        }
        // dL/dlogp_chosen = -beta*sigmoid(-z)/n, dL/dlogp_rejected = +beta*sigmoid(-z)/n.
        // completion_dlogits with coef c yields c * d(-sumlogp/dlogits); for the
        // chosen side we want -beta*sig/n * d(sumlogp).dlogits = (+beta*sig/n) * d(-sumlogp).
        let w = cfg.beta * sigmoid(-z) / n as f32;
        // Chosen: forward + backward with coef +w (pushes logp up). Rejected: coef -w.
        {
            let mut ids: Vec<usize> = Vec::with_capacity(pair.prompt.len() + pair.chosen.len());
            ids.extend_from_slice(&pair.prompt);
            ids.extend_from_slice(&pair.chosen);
            let logits = model.forward(&ids);
            let dlog = completion_dlogits(&logits, pair.prompt.len(), &pair.chosen, w);
            model.backward(&dlog);
        }
        {
            let mut ids: Vec<usize> = Vec::with_capacity(pair.prompt.len() + pair.rejected.len());
            ids.extend_from_slice(&pair.prompt);
            ids.extend_from_slice(&pair.rejected);
            let logits = model.forward(&ids);
            let dlog = completion_dlogits(&logits, pair.prompt.len(), &pair.rejected, -w);
            model.backward(&dlog);
        }
        // Optional SFT anchor on the chosen completion (mean CE, weight sft_weight).
        if cfg.sft_weight > 0.0 {
            let mut ids: Vec<usize> = Vec::with_capacity(pair.prompt.len() + pair.chosen.len());
            ids.extend_from_slice(&pair.prompt);
            ids.extend_from_slice(&pair.chosen);
            // Targets: next token at every position; only completion positions
            // count, so build the full shifted target stream and zero the rest
            // via a masked cross-entropy computed by hand below.
            let logits = model.forward(&ids);
            // Cross-entropy gradient restricted to completion positions.
            let mut d = Tensor::zeros(vec![ids.len(), logits.cols()]);
            let inv = cfg.sft_weight / (n as f32 * pair.chosen.len().max(1) as f32);
            for (k, &tok) in pair.chosen.iter().enumerate() {
                let t = pair.prompt.len() - 1 + k;
                if t >= logits.rows() {
                    break;
                }
                let row = logits.row(t);
                let mut max = f32::NEG_INFINITY;
                for &v in row {
                    if v > max {
                        max = v;
                    }
                }
                let mut s = 0.0f32;
                for &v in row {
                    s += (v - max).exp();
                }
                let lse = max + s.ln();
                let drow = d.row_mut(t);
                for j in 0..logits.cols() {
                    drow[j] += inv * (row[j] - lse).exp();
                }
                drow[tok.min(logits.cols() - 1)] -= inv;
            }
            model.backward(&d);
        }
    }
    if cfg.clip_norm > 0.0 {
        clip_grad_norm(model, cfg.clip_norm);
    }
    opt.lr = cfg.lr;
    opt.weight_decay = cfg.weight_decay;
    opt.apply(model);
    model.refresh_ternary();
    (loss_sum / n as f32, margin_sum / n as f32, correct as f32 / n as f32)
}

/// Precompute reference log-probs for every pair (frozen model, no gradients).
pub fn ref_logprobs(reference: &mut MiniModel, pairs: &[PrefPair]) -> Vec<(f32, f32)> {
    pairs
        .iter()
        .map(|p| {
            (
                seq_logprob(reference, &p.prompt, &p.chosen),
                seq_logprob(reference, &p.prompt, &p.rejected),
            )
        })
        .collect()
}

/// Train DPO for `steps` optimizer steps over `pairs` (cycling). Returns
/// `(mean_loss_last_step, mean_margin_last_step, accuracy_last_step)`.
pub fn train_dpo(
    model: &mut MiniModel,
    reference: &mut MiniModel,
    pairs: &[PrefPair],
    cfg: &DpoConfig,
    steps: usize,
    batch: usize,
) -> (f32, f32, f32) {
    assert!(!pairs.is_empty(), "train_dpo: no preference pairs");
    let refs = ref_logprobs(reference, pairs);
    let mut opt = AdamW::new(cfg.lr);
    opt.weight_decay = cfg.weight_decay;
    let batch = batch.max(1).min(pairs.len());
    let mut rng = Rng::new(1234);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let mut last = (0.0f32, 0.0f32, 0.0f32);
    for _ in 0..steps.max(1) {
        rng.shuffle(&mut order);
        let sel: Vec<PrefPair> = order[..batch].iter().map(|&i| pairs[i].clone()).collect();
        let sel_ref: Vec<(f32, f32)> = order[..batch].iter().map(|&i| refs[i]).collect();
        last = dpo_step(model, reference, &sel, &sel_ref, cfg, &mut opt);
    }
    last
}
