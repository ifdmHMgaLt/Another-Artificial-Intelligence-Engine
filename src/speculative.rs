//! Speculative decoding (AGENTS.md §2.3): a small draft model proposes K tokens, the target model
//! verifies them all in **one** forward pass.
//!
//! ## Why this is lossless
//!
//! Greedy speculative decoding only ever emits a token the *target* model would have emitted:
//! a proposal is accepted only when it equals the target's argmax at that position, and the first
//! mismatch is replaced by the target's own token. The output is therefore token-for-token
//! identical to `MiniModel::generate_greedy` on the target — verified in `test/speculative.rs`.
//!
//! ## Why the state trick works
//!
//! Each mixer keeps only a finite window of past inputs (one row per tap), so a snapshot is a few
//! hundred floats per block. Verification consumes the proposals (advancing the target window); the
//! window is then restored to the pre-verification snapshot and re-advanced by exactly the accepted
//! tokens.
//!
//! That re-feed is *not* how a fast implementation would do it (it should rewind only the rejected
//! tail of the window). Correctness first: this harness exists to prove the accept/reject logic and
//! to produce the acceptance statistics. It is not yet faster than plain greedy decoding on CPU —
//! see `context/TODO.md`.

use crate::model::{argmax_row, MiniModel};

/// Counters for one [`SpeculativeDecoder::decode`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Number of propose→verify rounds.
    pub rounds: usize,
    /// Draft tokens proposed (lookahead × rounds).
    pub proposed: usize,
    /// Proposals accepted by the target.
    pub accepted: usize,
    /// Target forward passes performed (one verification + one resync per round).
    pub target_forwards: usize,
    /// Tokens emitted per round that came free from the target's own argmax.
    pub corrections: usize,
}

impl SpeculativeStats {
    /// Fraction of proposals the target accepted. `0.0` when nothing was proposed.
    pub fn acceptance_rate(&self) -> f32 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f32 / self.proposed as f32
        }
    }

    /// Tokens emitted per target forward pass (the quantity that should improve with acceptance).
    pub fn tokens_per_target_forward(&self) -> f32 {
        let emitted = self.accepted + self.corrections;
        if self.target_forwards == 0 {
            0.0
        } else {
            emitted as f32 / (self.target_forwards + self.rounds) as f32
        }
    }
}

/// Greedy draft/verify decoder.
#[derive(Clone, Debug)]
pub struct SpeculativeDecoder {
    /// Tokens proposed per round (`K`).
    pub lookahead: usize,
    pub stats: SpeculativeStats,
}

impl SpeculativeDecoder {
    pub fn new(lookahead: usize) -> Self {
        Self {
            lookahead: lookahead.max(1),
            stats: SpeculativeStats::default(),
        }
    }

    /// Decode `max_new` tokens after `prompt`, returning `prompt + generated`.
    ///
    /// Both models must share the vocabulary; they may differ in size and weights.
    pub fn decode(
        &mut self,
        draft: &mut MiniModel,
        target: &mut MiniModel,
        prompt: &[usize],
        max_new: usize,
    ) -> Vec<usize> {
        assert!(!prompt.is_empty(), "speculative decode: empty prompt");
        assert_eq!(
            draft.cfg.vocab, target.cfg.vocab,
            "speculative decode: draft and target vocabularies differ"
        );

        self.stats = SpeculativeStats::default();
        let k = self.lookahead.max(1);

        draft.reset_state();
        target.reset_state();
        let t_logits = target.forward_continue(prompt);
        let d_logits = draft.forward_continue(prompt);
        let mut next_target = argmax_row(&t_logits, t_logits.rows() - 1);
        let mut next_draft = argmax_row(&d_logits, d_logits.rows() - 1);

        let mut out = prompt.to_vec();
        let limit = prompt.len() + max_new;

        while out.len() < limit {
            // ---- 1. the draft proposes up to K tokens, one step each ----
            let draft_snap = draft.snapshot_state();
            let mut proposals = Vec::with_capacity(k);
            let mut guess = next_draft;
            for _ in 0..k {
                proposals.push(guess);
                let lg = draft.forward_continue(std::slice::from_ref(&guess));
                guess = argmax_row(&lg, 0);
            }
            self.stats.proposed += k;

            // ---- 2. the target verifies every proposal in a single forward pass ----
            let target_snap = target.snapshot_state();
            let verified = target.forward_continue(&proposals);
            self.stats.target_forwards += 1;

            let mut accepted: Vec<usize> = Vec::with_capacity(k + 1);
            let mut i = 0usize;
            loop {
                // Row `i - 1` of the verification output is the target's distribution after
                // consuming `proposals[i-1]`; row 0 is checked against the pre-computed token.
                let tgt = if i == 0 {
                    next_target
                } else {
                    argmax_row(&verified, i - 1)
                };
                if i < k && proposals[i] == tgt {
                    accepted.push(tgt);
                    self.stats.accepted += 1;
                    i += 1;
                } else {
                    // Correction (mismatch) or the free bonus token when everything matched.
                    accepted.push(tgt);
                    self.stats.corrections += 1;
                    break;
                }
            }

            // ---- 3. resynchronise both models on exactly the accepted tokens ----
            target.restore_state(&target_snap);
            let tl = target.forward_continue(&accepted);
            next_target = argmax_row(&tl, tl.rows() - 1);

            draft.restore_state(&draft_snap);
            let dl = draft.forward_continue(&accepted);
            next_draft = argmax_row(&dl, dl.rows() - 1);

            self.stats.rounds += 1;
            out.extend(accepted);
        }

        out.truncate(limit);
        out
    }
}
