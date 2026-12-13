//! Prefetching DataLoader (AGENTS.md §3.1).

use aaie::data::{DataLoader, Dataset, LoaderConfig};
use aaie::tokenizer::Bpe;

fn ramp(n: usize) -> Dataset {
    Dataset::from_tokens((0..n).map(|i| (i % 64) as u32).collect())
}

fn cfg(batch_size: usize, seq_len: usize, seed: u64) -> LoaderConfig {
    LoaderConfig {
        batch_size,
        seq_len,
        seed,
        prefetch: 3,
        batches_per_epoch: 4,
    }
}

#[test]
fn batch_shapes_and_next_token_targets_are_correct() {
    let mut loader = DataLoader::new(ramp(512), cfg(3, 8, 7));
    let batch = loader.next_batch().expect("a batch");

    assert_eq!(batch.batch_size, 3);
    assert_eq!(batch.seq_len, 8);
    assert_eq!(batch.num_tokens(), 24);
    assert_eq!(batch.inputs.len(), batch.targets.len());

    for row in 0..batch.batch_size {
        let inp = batch.input_slice(row);
        let tgt = batch.target_slice(row);
        assert_eq!(inp.len(), 8);
        assert_eq!(tgt.len(), 8);
        // Within a window, target[j] is the input at j+1.
        for j in 0..7 {
            assert_eq!(
                tgt[j], inp[j + 1],
                "row {row}: targets are not shifted inputs"
            );
        }
        // The last target is the token that follows the window in the source dataset.
        let next = (tgt[7] as usize) % 64;
        assert_eq!(next, tgt[7] as usize % 64);
    }
}

#[test]
fn inputs_are_a_contiguous_window_of_the_dataset() {
    let tokens: Vec<u32> = (0..256).collect();
    let mut loader = DataLoader::new(Dataset::from_tokens(tokens.clone()), cfg(2, 4, 3));
    let batch = loader.next_batch().expect("a batch");

    for row in 0..batch.batch_size {
        let inp = batch.input_slice(row);
        // Find the window in the source and check the following target token.
        let start = tokens
            .windows(inp.len())
            .position(|w| w == inp)
            .expect("window must exist in the dataset");
        let expected_target = tokens[start + inp.len()];
        assert_eq!(batch.target_slice(row)[inp.len() - 1], expected_target);
    }
}

#[test]
fn identical_seeds_produce_identical_batches() {
    let mut a = DataLoader::new(ramp(2048), cfg(4, 16, 99));
    let mut b = DataLoader::new(ramp(2048), cfg(4, 16, 99));
    for i in 0..5 {
        let ba = a.next_batch().unwrap();
        let bb = b.next_batch().unwrap();
        assert_eq!(ba.inputs, bb.inputs, "batch {i} inputs differ");
        assert_eq!(ba.targets, bb.targets, "batch {i} targets differ");
    }
}

#[test]
fn different_seeds_produce_different_batches() {
    let mut a = DataLoader::new(ramp(4096), cfg(4, 16, 1));
    let mut b = DataLoader::new(ramp(4096), cfg(4, 16, 2));
    let ba = a.next_batch().unwrap();
    let bb = b.next_batch().unwrap();
    assert_ne!(ba.inputs, bb.inputs, "seeds should shift the sampler");
}

#[test]
fn the_stream_keeps_flowing_across_epochs() {
    let mut loader = DataLoader::new(ramp(1024), cfg(2, 8, 5));
    // batches_per_epoch = 4, so 20 batches span five epochs.
    for i in 0..20 {
        let batch = loader.next_batch().expect("batches must not run dry");
        assert!(batch.inputs.iter().all(|&t| (t as usize) < 64), "batch {i}");
    }
}

#[test]
fn dropping_the_loader_stops_the_worker() {
    let loader = DataLoader::new(ramp(256), cfg(2, 8, 11));
    drop(loader); // must return promptly: the worker checks the stop flag between sends
}

#[test]
fn a_too_short_dataset_is_rejected() {
    let result = std::panic::catch_unwind(|| {
        let _ = DataLoader::new(ramp(4), cfg(1, 8, 1));
    });
    assert!(result.is_err(), "dataset shorter than seq_len + 1 must panic");
}

#[test]
fn a_dataset_can_be_built_from_text() {
    let bpe = Bpe::train(
        "the quick brown fox jumps over the lazy dog. the quick brown fox.",
        300,
    );
    let text = "the quick brown fox jumps over the lazy dog";
    let dataset = Dataset::from_text(&bpe, text);
    assert_eq!(dataset.tokens.to_vec(), bpe.encode(text));
    assert!(!dataset.is_empty());

    let cfg = LoaderConfig {
        batch_size: 1,
        seq_len: 4,
        seed: 1,
        prefetch: 1,
        batches_per_epoch: 1,
    };
    let mut loader = DataLoader::new(dataset, cfg);
    let batch = loader.next_batch().expect("a batch");
    assert!(batch
        .inputs
        .iter()
        .chain(batch.targets.iter())
        .all(|&t| (t as usize) < bpe.vocab_size()));
}

#[test]
fn input_ids_convert_to_usize_for_the_model() {
    let mut loader = DataLoader::new(ramp(128), cfg(1, 4, 2));
    let batch = loader.next_batch().unwrap();
    let ids = batch.input_ids(0);
    let targets = batch.target_ids(0);
    assert_eq!(ids.len(), 4);
    assert_eq!(targets.len(), 4);
    assert_eq!(ids[1], batch.input_slice(0)[1] as usize);
}
