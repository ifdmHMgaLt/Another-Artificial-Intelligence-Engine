// split from src/bin/aaie.rs; see the parent file for the cli doc.
use super::*;

/// DPO (direct preference optimization): nudge the policy toward chosen
/// completions and away from rejected ones, with the starting checkpoint as
/// the frozen reference. Pairs file: three non-empty lines per pair
/// (prompt, chosen, rejected), UTF-8 text. One trailing newline on each part
/// is stripped only in the sense that lines carry no newline; add a trailing
/// space at the end of the prompt yourself if you want one.
pub(super) fn dpo_train(
    pairs_path: &Path,
    checkpoint: &Path,
    vocab_file: &Path,
    out: &Path,
    beta: f32,
    lr: f32,
    steps: usize,
    batch: usize,
    sft_weight: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    apply_device("cpu");
    let bpe = Bpe::load(vocab_file)?;
    let ckpt = Checkpoint::read(checkpoint)?;
    let mut cfg = ckpt.cfg.clone().ok_or("checkpoint has no CFG section; cannot rebuild the model")?;
    cfg.vocab = bpe.vocab_size();
    cfg.assert_valid();
    let mut model = MiniModel::new(cfg.clone(), 7);
    ckpt.restore(&mut model)?;
    let mut reference = MiniModel::new(cfg.clone(), 7);
    ckpt.restore(&mut reference)?;

    let text = std::fs::read_to_string(pairs_path)?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() % 3 != 0 {
        return Err(format!(
            "pairs file must have a multiple of 3 non-empty lines (prompt/chosen/rejected), got {}",
            lines.len()
        )
        .into());
    }
    if lines.is_empty() {
        return Err("pairs file is empty".into());
    }
    let enc = |s: &str| -> Vec<usize> { bpe.encode(s).iter().map(|&t| t as usize).collect() };
    let mut pairs: Vec<aaie::train::PrefPair> = Vec::new();
    for tri in lines.chunks_exact(3) {
        let prompt = enc(tri[0]);
        let chosen = enc(tri[1]);
        let rejected = enc(tri[2]);
        if prompt.is_empty() || chosen.is_empty() || rejected.is_empty() {
            continue;
        }
        pairs.push(aaie::train::PrefPair { prompt, chosen, rejected });
    }
    if pairs.is_empty() {
        return Err("no usable preference pairs after tokenization".into());
    }
    println!("pairs              : {}", pairs.len());
    println!("beta / lr / steps  : {beta} / {lr} / {steps}");
    let dc = aaie::train::DpoConfig { beta, lr, weight_decay: 0.0, sft_weight, clip_norm: 1.0 };
    let (loss, margin, acc) = aaie::train::train_dpo(&mut model, &mut reference, &pairs, &dc, steps, batch);
    println!("last step          : loss {loss:.4} · margin {margin:.4} · pair acc {acc:.3}");
    let snap = Checkpoint::capture(&mut model, &format!("dpo-beta{beta}"));
    snap.write(out)?;
    println!("saved              : {}", out.display());
    Ok(())
}
