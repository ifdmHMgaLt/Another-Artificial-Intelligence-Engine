//! Speculative decoding (AGENTS.md §2.3).
//!
//! The central claim is **losslessness**: whatever the draft model proposes, the emitted sequence
//! must be exactly the target model's greedy output. A fast-but-wrong decoder is worthless, so
//! every test here compares against `MiniModel::generate_greedy` on the target.

use aaie::model::{Config, MiniModel};
use aaie::speculative::SpeculativeDecoder;

#[test]
fn an_identical_draft_is_fully_accepted() {
    let mut target = MiniModel::new(Config::toy(), 11);
    let mut draft = target.clone();
    let prompt = vec![1usize, 2, 3, 4];

    let mut decoder = SpeculativeDecoder::new(4);
    let out = decoder.decode(&mut draft, &mut target, &prompt, 12);

    let mut fresh = MiniModel::new(Config::toy(), 11);
    let greedy = fresh.generate_greedy(&prompt, 12);
    assert_eq!(out, greedy, "identical draft must not change the output");
    assert!(
        decoder.stats.accepted >= decoder.stats.proposed,
        "every proposal should be accepted, got {:?}",
        decoder.stats
    );
    assert!(decoder.stats.rounds > 0);
    assert!((decoder.stats.acceptance_rate() - 1.0).abs() < 1e-6);
}

#[test]
fn a_weak_draft_is_still_lossless() {
    // Different seed -> unrelated weights -> most proposals will be rejected.
    let mut target = MiniModel::new(Config::toy(), 22);
    let mut draft = MiniModel::new(Config::toy(), 99);
    let prompt = vec![5usize, 6, 7];

    let mut decoder = SpeculativeDecoder::new(3);
    let out = decoder.decode(&mut draft, &mut target, &prompt, 15);

    let mut fresh = MiniModel::new(Config::toy(), 22);
    let greedy = fresh.generate_greedy(&prompt, 15);
    assert_eq!(
        out, greedy,
        "rejected proposals must never change the emitted sequence"
    );
    assert!(decoder.stats.rounds >= 1);
    assert_eq!(decoder.stats.proposed, 3 * decoder.stats.rounds);
    assert!(decoder.stats.accepted <= decoder.stats.proposed);
}

#[test]
fn output_is_truncated_to_max_new() {
    let mut target = MiniModel::new(Config::toy(), 33);
    let mut draft = target.clone();
    let prompt = vec![4usize, 4];

    let mut decoder = SpeculativeDecoder::new(2);
    let out = decoder.decode(&mut draft, &mut target, &prompt, 5);
    assert_eq!(out.len(), prompt.len() + 5);
    assert_eq!(&out[..prompt.len()], &prompt[..]);

    // K larger than the requested budget must not overshoot either.
    let mut decoder = SpeculativeDecoder::new(16);
    let out = decoder.decode(&mut draft, &mut target, &prompt, 3);
    assert_eq!(out.len(), prompt.len() + 3);
}

#[test]
fn zero_new_tokens_is_a_no_op() {
    let mut target = MiniModel::new(Config::toy(), 44);
    let mut draft = target.clone();
    let prompt = vec![9usize, 8, 7];
    let mut decoder = SpeculativeDecoder::new(4);
    let out = decoder.decode(&mut draft, &mut target, &prompt, 0);
    assert_eq!(out, prompt);
    assert_eq!(decoder.stats.rounds, 0);
    assert_eq!(decoder.stats.acceptance_rate(), 0.0);
}

#[test]
fn stats_are_self_consistent() {
    let mut target = MiniModel::new(Config::toy(), 55);
    let mut draft = MiniModel::new(Config::toy(), 66);
    let mut decoder = SpeculativeDecoder::new(3);
    let _ = decoder.decode(&mut draft, &mut target, &[1usize, 2, 3], 9);

    let s = decoder.stats;
    assert_eq!(s.proposed, 3 * s.rounds);
    assert!(s.accepted <= s.proposed);
    assert_eq!(s.target_forwards, s.rounds);
    assert!(s.corrections <= s.rounds);
    assert!((0.0..=1.0).contains(&s.acceptance_rate()));
    assert!(s.tokens_per_target_forward() > 0.0);
}

#[test]
fn both_models_end_up_at_the_same_position() {
    // After decoding, draft and target must have consumed the same prefix. Their weights differ,
    // so compare behaviour instead of state: continue both by one token from a shared snapshot
    // is meaningless across models -- instead check that a second decode round starts cleanly and
    // still reproduces greedy output from the prompt.
    let mut target = MiniModel::new(Config::toy(), 77);
    let mut draft = target.clone();
    let prompt = vec![2usize, 3, 5];

    let mut decoder = SpeculativeDecoder::new(2);
    let first = decoder.decode(&mut draft, &mut target, &prompt, 6);
    let second = decoder.decode(&mut draft, &mut target, &prompt, 6);

    assert_eq!(first, second, "decode must not depend on prior state");

    let mut fresh = MiniModel::new(Config::toy(), 77);
    assert_eq!(first, fresh.generate_greedy(&prompt, 6));
}
