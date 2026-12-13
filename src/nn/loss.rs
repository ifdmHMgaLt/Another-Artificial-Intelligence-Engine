//! Cross-entropy over per-token logits, with the analytic gradient used by the backward pass.

use rayon::prelude::*;

use crate::tensor::Tensor;

/// Below this many logits the parallel path costs more than it saves.
const PARALLEL_MIN_WORK: usize = 1 << 14;

/// Mean cross-entropy of `logits [tokens, vocab]` against `targets [tokens]`.
///
/// Returns `(loss, dlogits)` where `dlogits = (softmax(logits) − onehot(target)) / tokens`.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> (f32, Tensor) {
    cross_entropy_z(logits, targets, 0.0)
}

/// Cross-entropy plus an optional z-loss term: `coef * mean(logsumexp(logits)^2)`.
///
/// The z-loss gradient is `2*coef*lse/tokens` added to every logit of the row (the same
/// direction the softmax already pushes), which keeps logits from growing without bound.
/// `coef = 0` reproduces [`cross_entropy`] exactly.
pub fn cross_entropy_z(logits: &Tensor, targets: &[usize], z_coef: f32) -> (f32, Tensor) {
    assert_eq!(logits.rank(), 2, "cross_entropy expects [tokens, vocab]");
    let tokens = logits.rows();
    let vocab = logits.cols();
    assert_eq!(targets.len(), tokens, "cross_entropy: target count mismatch");

    let mut dlogits = Tensor::zeros(vec![tokens, vocab]);
    let inv_tokens = 1.0 / tokens.max(1) as f32;

    // Each row of the softmax is independent: one row of 
    // `dlogits` per token, so it is safe to give rows to threads. The per-row losses are
    // summed in row order afterwards, which keeps the result bit-identical.
    let row_loss = |t: usize, drow: &mut [f32]| -> f32 {
        let row = logits.row(t);
        let mut max = f32::NEG_INFINITY;
        for &v in row {
            if v > max {
                max = v;
            }
        }
        let mut sum = 0.0f32;
        for &v in row {
            sum += (v - max).exp();
        }
        let log_sum_exp = max + sum.ln();
        let target = targets[t].min(vocab - 1);

        // d/dlogits_j [coef * lse^2] = 2 * coef * lse * softmax_j — the softmax factor is
        // essential (a constant addend would drive every logit down equally and is not the
        // gradient of the stated loss). The CE part keeps its 1/tokens mean scaling.
        let z_add = if z_coef > 0.0 { 2.0 * z_coef * log_sum_exp * inv_tokens } else { 0.0 };
        for j in 0..vocab {
            let p = (row[j] - log_sum_exp).exp();
            drow[j] = p * inv_tokens + z_add * p;
        }
        drow[target] -= inv_tokens;
        let ce = log_sum_exp - row[target];
        if z_coef > 0.0 { ce + z_coef * log_sum_exp * log_sum_exp } else { ce }
    };

    let loss = if tokens * vocab < PARALLEL_MIN_WORK {
        let mut acc = 0.0f32;
        for t in 0..tokens {
            let drow = dlogits.row_mut(t);
            acc += row_loss(t, drow);
        }
        acc
    } else {
        let parts: Vec<f32> = dlogits
            .data
            .par_chunks_mut(vocab)
            .enumerate()
            .map(|(t, drow)| row_loss(t, drow))
            .collect();
        let mut acc = 0.0f32;
        for v in parts {
            acc += v;
        }
        acc
    };

    (loss * inv_tokens, dlogits)
}

/// Per-token cross-entropy (no mean) — useful for attribution and reporting.
pub fn cross_entropy_per_token(logits: &Tensor, targets: &[usize]) -> Vec<f32> {
    let vocab = logits.cols();
    let mut out = Vec::with_capacity(targets.len());
    for (t, &target) in targets.iter().enumerate() {
        let row = logits.row(t);
        let mut max = f32::NEG_INFINITY;
        for &v in row {
            if v > max {
                max = v;
            }
        }
        let mut sum = 0.0f32;
        for &v in row {
            sum += (v - max).exp();
        }
        out.push((max + sum.ln()) - row[target.min(vocab - 1)]);
    }
    out
}

/// Cross-entropy + gradient **in chunks of rows**: the caller computes logits chunk by
/// chunk and this turns each chunk into (loss contribution, dlogits chunk) without ever
/// materializing the full `[tokens, vocab]` tensor. Peak logits memory drops from
/// `tokens*vocab` to `chunk*vocab` floats.
///
/// Returns `(sum_loss, dlogits [chunk, vocab])` for rows `[start, end)`, with the same
/// 1/tokens mean scaling as [`cross_entropy`], so chunk results add up bit-for-bit the
/// same way (per-row work is identical; only the loop tiling changed).
pub fn cross_entropy_chunk(logits: &[f32], vocab: usize, targets: &[usize], total_tokens: usize) -> (f32, Vec<f32>) {
    assert!(vocab > 0 && total_tokens > 0);
    let rows = logits.len() / vocab;
    assert_eq!(targets.len(), rows, "cross_entropy_chunk: target count mismatch");
    let inv = 1.0 / total_tokens as f32;
    let mut dlogits = vec![0.0f32; logits.len()];
    let mut loss_sum = 0.0f32;
    for t in 0..rows {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let drow = &mut dlogits[t * vocab..(t + 1) * vocab];
        let mut max = f32::NEG_INFINITY;
        for &v in row { if v > max { max = v; } }
        let mut sum = 0.0f32;
        for &v in row { sum += (v - max).exp(); }
        let lse = max + sum.ln();
        let target = targets[t].min(vocab - 1);
        for j in 0..vocab { drow[j] = (row[j] - lse).exp() * inv; }
        drow[target] -= inv;
        loss_sum += lse - row[target];
    }
    (loss_sum * inv, dlogits)
}
