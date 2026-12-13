//! Byte-level BPE (AGENTS.md §3.2): lossless round-trip, deterministic training, serialisation.

use aaie::tokenizer::{pretokenize, Bpe, BASE_VOCAB};

const CORPUS: &str = "\
the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.
the quick brown fox is quick, a lazy dog is lazy.
привет мир. привет мир. мир это мир. троичные веса и селективный скан.
троичные веса, троичные активации, троичные слои. селективный скан и состояние.
fn main() { println!(\"hello\"); } fn main() { println!(\"bye\"); }
";

fn trained() -> Bpe {
    Bpe::train(CORPUS, 384)
}

#[test]
fn roundtrip_is_lossless_for_ascii_and_utf8() {
    let bpe = trained();
    let probes = [
        CORPUS,
        "",
        "привет, мир!",
        "0x80 bytes: \u{1F600} emoji \u{00e9} accents",
        "a",
        "   ",
        "line\nbreak\ttab",
    ];
    for p in probes {
        let ids = bpe.encode(p);
        let bytes = bpe.decode(&ids);
        assert_eq!(
            bytes,
            p.as_bytes(),
            "round-trip failed for {p:?} (ids {ids:?})"
        );
        assert_eq!(bpe.decode_str(&ids), p);
    }
}

#[test]
fn vocabulary_respects_the_requested_size() {
    let bpe = Bpe::train(CORPUS, 320);
    assert!(bpe.vocab_size() <= 320, "vocab {}", bpe.vocab_size());
    assert_eq!(
        bpe.vocab_size(),
        BASE_VOCAB + bpe.merges().len(),
        "every token above the byte range must come from a merge"
    );
    assert_eq!(bpe.merges().len(), bpe.vocab_size() - BASE_VOCAB);
}

#[test]
fn training_stops_when_no_pair_repeats() {
    // A corpus with no repeated adjacent pair cannot support any merge.
    let bpe = Bpe::train("xy", 1000);
    assert_eq!(bpe.vocab_size(), BASE_VOCAB, "nothing to merge here");
    assert!(bpe.merges().is_empty());
}

#[test]
fn merging_compresses_repetitive_text() {
    let bpe = trained();
    let (bytes, tokens) = bpe.measure(CORPUS);
    assert!(
        tokens < bytes / 2,
        "expected better than 2x compression on the training corpus: {tokens} tokens for {bytes} bytes"
    );
    // Re-encoding the corpus through the vocabulary is lossless, so this is a fair ratio.
    assert_eq!(bpe.decode(&bpe.encode(CORPUS)), CORPUS.as_bytes());
}

#[test]
fn training_is_deterministic() {
    let a = Bpe::train(CORPUS, 300);
    let b = Bpe::train(CORPUS, 300);
    assert_eq!(a.merges(), b.merges());
    assert_eq!(a.vocab_size(), b.vocab_size());
    assert_eq!(a.encode("троичные веса"), b.encode("троичные веса"));
}

#[test]
fn save_and_load_preserve_encodings() {
    let bpe = trained();
    let path = std::env::temp_dir().join("aaie_bpe_test.vocab");
    bpe.save(&path).expect("save vocab");

    let loaded = Bpe::load(&path).expect("load vocab");
    let _ = std::fs::remove_file(&path);

    assert_eq!(loaded.vocab_size(), bpe.vocab_size());
    assert_eq!(loaded.merges(), bpe.merges());
    for probe in [CORPUS, "привет мир", "the quick brown fox"] {
        assert_eq!(loaded.encode(probe), bpe.encode(probe));
    }
}

#[test]
fn a_corrupt_vocabulary_file_is_rejected() {
    let path = std::env::temp_dir().join("aaie_bpe_corrupt.vocab");
    std::fs::write(&path, "definitely not a vocab\n").unwrap();
    let result = Bpe::load(&path);
    let _ = std::fs::remove_file(&path);
    assert!(result.is_err(), "bad magic must be rejected");
}

#[test]
fn batch_encoding_matches_single_encoding() {
    let bpe = trained();
    let texts = ["the quick brown fox", "привет мир", "", "fn main() {}"];
    let batch = bpe.encode_batch(&texts);
    for (text, ids) in texts.iter().zip(&batch) {
        assert_eq!(*ids, bpe.encode(text));
    }
}

#[test]
fn empty_input_produces_no_tokens() {
    let bpe = trained();
    assert!(bpe.encode("").is_empty());
    assert!(bpe.decode(&[]).is_empty());
}

#[test]
fn pretokenization_partitions_the_input_exactly() {
    let probes = [
        "hello world",
        "привет, мир!",
        "   ",
        "a1b2 c3",
        "",
        "fn main() { x += 1; }",
    ];
    for p in probes {
        let bytes = p.as_bytes();
        let chunks = pretokenize(bytes);
        let joined: Vec<u8> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
        assert_eq!(joined, bytes, "pre-tokenisation lost bytes for {p:?}");
        assert!(
            chunks.iter().all(|c| !c.is_empty()),
            "empty pre-token emitted for {p:?}"
        );
    }
}

#[test]
fn merge_ids_are_consistent_with_token_bytes() {
    let bpe = trained();
    for (k, &(l, r)) in bpe.merges().iter().enumerate() {
        let expected: Vec<u8> = bpe
            .token_bytes(l)
            .iter()
            .chain(bpe.token_bytes(r).iter())
            .copied()
            .collect();
        assert_eq!(
            bpe.token_bytes(BASE_VOCAB as u32 + k as u32),
            expected.as_slice(),
            "merge {k} does not match its token bytes"
        );
    }
}
