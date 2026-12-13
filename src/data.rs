//! Data pipeline (AGENTS.md §3.1): a token `Dataset` and a prefetching `DataLoader`.

//!

//! The loader runs a dedicated worker thread with a bounded channel, so the training loop never

//! waits on the filesystem/tokenizer while it could be computing — the prefetch queue keeps the

//! next batches ready. Backpressure is explicit: when the queue is full the worker sleeps instead

//! of blocking forever, which keeps `Drop` from hanging.

//!

//! **Why `std::thread` and not `tokio` (yet):** every source we read today is a small in-memory

//! token stream, so there is no asynchronous I/O to overlap. A thread plus a bounded channel is the

//! whole mechanism tokio would provide here, without a runtime in the training loop.

//!

//! The dataset itself no longer has to fit in RAM: it sits in a [`TokenStore`]

//! (RAM for small streams, an NVMe file for large ones, chosen automatically).

//! The worker reads only the windows of the batches it builds. The file path

//! uses positioned reads, so the OS page cache does the caching — no mmap needed.



use std::sync::atomic::{AtomicBool, Ordering};

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};

use std::sync::Arc;

use std::thread::{self, JoinHandle};

use std::time::Duration;



use crate::rng::Rng;

use crate::token_store::{StoreBuilder, TokenStore};

use crate::tokenizer::Bpe;



/// A flat stream of token ids, backed by a [`TokenStore`] (RAM or NVMe file).

#[derive(Clone, Debug)]

pub struct Dataset {
    pub tokens: TokenStore,
    /// Document boundaries from the `.aaie-ds` index, when present. Rows then
    /// start at document starts (or seq_len offsets inside long docs), are
    /// always full length, never padded; short docs are never dropped.
    /// None = legacy flat stream (aligned windows, old behaviour).
    pub docs: Option<Arc<Vec<crate::dataset_format::DocSpan>>>,
}



impl Dataset {

    pub fn from_tokens(tokens: Vec<u32>) -> Self {

        Self { tokens: TokenStore::from_vec(tokens), docs: None }

    }



    pub fn from_store(tokens: TokenStore) -> Self {

        Self { tokens, docs: None }

    }



    /// Dataset whose stream carries document boundaries (packed `.aaie-ds`).

    /// Windows stay inside one document; see the `docs` field for the rules.

    pub fn with_docs(tokens: TokenStore, docs: Vec<crate::dataset_format::DocSpan>) -> Self {

        Self { tokens, docs: Some(Arc::new(docs)) }

    }



    pub fn has_docs(&self) -> bool { self.docs.is_some() }



    pub fn from_text(bpe: &Bpe, text: &str) -> Self {

        Self { tokens: TokenStore::from_vec(bpe.encode(text)), docs: None }

    }



    /// Encode a large corpus in parallel: split on document boundaries (`\n\n`) into

    /// multi-MiB chunks, encode with rayon, concatenate in order. Single-threaded encoding

    /// of a gigabyte-scale corpus took longer than the training it fed; this keeps the exact

    /// same token stream whenever a chunk boundary falls between documents, which is where

    /// the split prefers to land.

    pub fn from_text_parallel(bpe: &Bpe, text: &str) -> Self {

        use rayon::prelude::*;

        const CHUNK: usize = 4 << 20;

        let mut bounds: Vec<usize> = vec![0];

        let mut i = 0usize;

        while i < text.len() {

            let mut end = (i + CHUNK).min(text.len());

            if end < text.len() {

                // Search backwards on ASCII bytes (no str slicing yet, `end` itself may land

                // inside a multi-byte character).

                let bytes = text.as_bytes();

                let limit = end;

                let mut split = None;

                let mut j = limit.saturating_sub(2);

                while j > i {

                    if bytes[j] == b'\n' && bytes[j + 1] == b'\n' {

                        split = Some(j + 2);

                        break;

                    }

                    j -= 1;

                }

                if let Some(s2) = split {

                    end = s2;

                } else {

                    while end < text.len() && !text.is_char_boundary(end) {

                        end += 1;

                    }

                }

            }

            if end <= i {

                end = (i + 1).min(text.len());

                while end < text.len() && !text.is_char_boundary(end) {

                    end += 1;

                }

            }

            bounds.push(end);

            i = end;

        }

        let parts: Vec<Vec<u32>> = bounds

            .windows(2)

            .collect::<Vec<_>>()

            .par_iter()

            .map(|w| bpe.encode(&text[w[0]..w[1]]))

            .collect();

        let total: usize = parts.iter().map(Vec::len).sum();

        let mut tokens = Vec::with_capacity(total);

        for p in parts {

            tokens.extend(p);

        }

        Self { tokens: TokenStore::from_vec(tokens), docs: None }

    }



    /// Sink: encode one streamed document into the store. Documents join with

    /// "\n\n" exactly as the old joined-text pipeline did (one encode call per

    /// document on `"{text}\n\n"`), so the stream matches `from_text_parallel`

    /// whenever documents are split the same way.

    pub fn encode_doc(bpe: &Bpe, builder: &mut StoreBuilder, text: &str, with_sep: bool) -> std::io::Result<usize> {

        let toks = if with_sep {

            let mut t = String::with_capacity(text.len() + 2);

            t.push_str(text);

            t.push_str("\n\n");

            bpe.encode(&t)

        } else {

            bpe.encode(text)

        };

        let n = toks.len();

        builder.push(&toks)?;

        Ok(n)

    }



    pub fn len(&self) -> usize {

        self.tokens.len()

    }



    /// Read one window of `span` tokens starting at `start` (inputs = [..span-1],

    /// targets shifted by one are produced by the caller from the same buffer).

    fn window(&self, start: usize, span: usize) -> Vec<u32> {

        self.tokens

            .slice(start, span)

            .expect("dataset window read failed")

    }



    /// Deterministic validation batches: evenly spaced windows over the whole stream.

    /// Unlike the training loader (random starts, worker thread), evaluating on the SAME

    /// windows at every evaluation removes sampling noise from the val curve, so "best

    /// checkpoint" selection compares model quality, not luck of the draw.

    pub fn val_batches(&self, batch_size: usize, seq_len: usize, batches: usize) -> Vec<Batch> {

        // Document-aware validation: same fixed doc-start windows every call,

        // evenly spaced over the doc-start list (deterministic, low noise).

        // Why: flat evenly-spaced windows fall at arbitrary offsets; with docs

        // present we keep the comparison honest by starting on real boundaries.

        if let Some(docs) = &self.docs {

            let span = seq_len + 1;

            let total = self.len();

            let mut starts: Vec<usize> = Vec::new();

            for d in docs.iter() {

                let mut st = d.start as usize;

                let end = d.end as usize;

                while st + span <= total && st < end {

                    starts.push(st);

                    if end - st > seq_len { st += seq_len; } else { break; }

                }

            }

            assert!(!starts.is_empty(), "val_batches: no document starts fit one window");

            let total_rows = batches * batch_size;

            let mut inputs = Vec::with_capacity(total_rows * seq_len);

            let mut targets = Vec::with_capacity(total_rows * seq_len);

            for i in 0..total_rows {

                let start = starts[((i as f64 + 0.5) * starts.len() as f64 / total_rows as f64) as usize % starts.len()];

                let w = self.window(start, span);

                inputs.extend_from_slice(&w[..seq_len]);

                targets.extend_from_slice(&w[1..]);

            }

            return (0..batches).map(|b| {

                let s0 = b * batch_size * seq_len;

                let e0 = s0 + batch_size * seq_len;

                Batch { batch_size, seq_len, inputs: inputs[s0..e0].to_vec(), targets: targets[s0..e0].to_vec() }

            }).collect();

        }

        let span = seq_len + 1;

        assert!(batch_size > 0 && seq_len > 0 && batches > 0, "val_batches: bad shape");

        assert!(self.len() >= span, "val_batches: dataset shorter than one window");

        let windows = self.len() - span + 1;

        let total = batches * batch_size;

        let mut inputs = Vec::with_capacity(total * seq_len);

        let mut targets = Vec::with_capacity(total * seq_len);

        for i in 0..total {

            // Centered, evenly spaced start: window i sits at (i + 0.5) * windows / total.

            let start = (((i as f64 + 0.5) * windows as f64 / total as f64) as usize).min(windows - 1);

            let w = self.window(start, span);

            inputs.extend_from_slice(&w[..seq_len]);

            targets.extend_from_slice(&w[1..]);

        }

        (0..batches)

            .map(|b| {

                let s = b * batch_size * seq_len;

                let e = s + batch_size * seq_len;

                Batch {

                    batch_size,

                    seq_len,

                    inputs: inputs[s..e].to_vec(),

                    targets: targets[s..e].to_vec(),

                }

            })

            .collect()

    }



    pub fn is_empty(&self) -> bool {

        self.tokens.is_empty()

    }

}



/// Sampling / prefetch configuration.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]

pub struct LoaderConfig {

    pub batch_size: usize,

    pub seq_len: usize,

    /// Seed for the start-offset sampler; identical seeds give identical batches.

    pub seed: u64,

    /// Queue depth: how many batches the worker may run ahead.

    pub prefetch: usize,

    /// Batches per epoch; the loader then starts a new epoch (infinite stream).

    pub batches_per_epoch: usize,

}



impl Default for LoaderConfig {

    fn default() -> Self {

        Self {

            batch_size: 4,

            seq_len: 32,

            seed: 1,

            prefetch: 4,

            batches_per_epoch: 8,

        }

    }

}



/// One batch: `batch_size` sequences of `seq_len` tokens, inputs and next-token targets.

#[derive(Clone, Debug)]

pub struct Batch {

    pub batch_size: usize,

    pub seq_len: usize,

    pub inputs: Vec<u32>,

    pub targets: Vec<u32>,

}



impl Batch {

    pub fn num_tokens(&self) -> usize {

        self.inputs.len()

    }



    pub fn input_slice(&self, row: usize) -> &[u32] {

        let s = row * self.seq_len;

        &self.inputs[s..s + self.seq_len]

    }



    pub fn target_slice(&self, row: usize) -> &[u32] {

        let s = row * self.seq_len;

        &self.targets[s..s + self.seq_len]

    }



    /// Input row as `usize` ids (what the model's `forward` takes).

    pub fn input_ids(&self, row: usize) -> Vec<usize> {

        self.input_slice(row).iter().map(|&t| t as usize).collect()

    }



    pub fn target_ids(&self, row: usize) -> Vec<usize> {

        self.target_slice(row).iter().map(|&t| t as usize).collect()

    }

}



/// Prefetching batch stream backed by one worker thread.

pub struct DataLoader {

    rx: Receiver<Batch>,

    stop: Arc<AtomicBool>,

    handle: Option<JoinHandle<()>>,

    cfg: LoaderConfig,

    tokens: TokenStore,

    /// Kept so val_batches can build document-aware windows too; None = flat.

    docs: Option<Arc<Vec<crate::dataset_format::DocSpan>>>,

}



impl DataLoader {

    /// Spawn the prefetch worker. Panics if the dataset is shorter than `seq_len + 1`.

    pub fn new(dataset: Dataset, cfg: LoaderConfig) -> Self {

        let span = cfg.seq_len + 1;

        assert!(cfg.batch_size > 0, "loader: batch_size must be > 0");

        assert!(cfg.seq_len > 0, "loader: seq_len must be > 0");

        assert!(

            dataset.len() >= span,

            "loader: dataset has {} tokens, need at least {span} (seq_len + 1)",

            dataset.len()

        );



        let stop = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::sync_channel::<Batch>(cfg.prefetch.max(1));

        let tokens = dataset.tokens;

        let docs = dataset.docs;

        let tokens_for_loader = tokens.clone();

        let docs_for_loader = docs.clone();

        let worker_stop = Arc::clone(&stop);

        let handle = thread::Builder::new()

            .name("aaie-dataloader".to_string())

            .spawn(move || worker(tokens, docs, cfg, worker_stop, tx))

            .expect("failed to spawn data loader thread");



        Self {

            rx,

            stop,

            handle: Some(handle),

            cfg,

            tokens: tokens_for_loader,

            docs: docs_for_loader,

        }

    }



    pub fn config(&self) -> LoaderConfig {

        self.cfg

    }



    /// Fixed, evenly spaced validation batches over this loader's dataset (same windows on

    /// every call). Use for validation instead of `next_batch`, whose worker draws random

    /// starts: random val batches made the val curve (and best-checkpoint choice) a lottery.

    pub fn val_batches(&self, batches: usize) -> Vec<Batch> {

        Dataset { tokens: self.tokens.clone(), docs: self.docs.clone() }

            .val_batches(self.cfg.batch_size, self.cfg.seq_len, batches)

    }



    /// Token stream length (for sizing checks before building val batches).

    pub fn dataset_len(&self) -> usize {

        self.tokens.len()

    }



    /// Next batch, blocking until the worker produces one (`None` when the worker is gone).

    pub fn next_batch(&mut self) -> Option<Batch> {

        self.rx.recv().ok()

    }



    pub fn stopped(&self) -> bool {

        self.stop.load(Ordering::Relaxed)

    }

}



impl Drop for DataLoader {

    fn drop(&mut self) {

        self.stop.store(true, Ordering::Relaxed);

        // The worker uses try_send + sleep, so it notices the flag without needing the receiver.

        if let Some(h) = self.handle.take() {

            let _ = h.join();

        }

    }

}



/// Document-aware worker: every row starts at a document start and is a full

/// seq_len row. Rows are never padded and short documents are never dropped.

///

/// Why this shape: the flat worker aligned rows to global multiples of seq_len,

/// so most rows began mid-document. This worker starts each row at a document

/// start and reads seq_len+1 tokens forward, so a row may contain whole

/// documents after the first, but always begins at a real boundary and always

/// ends mid-stream with real targets — never at a padded tail. Document breaks

/// inside a row are marked by the separators the packer already wrote

/// (pack-dataset appends the document separator before encoding), so no token

/// is invented. A long document contributes further rows at its own

/// seq_len-multiples only when it is selected again as a start; to keep every

/// token reachable, long documents are also started at their seq_len offsets:

/// the start list is every doc start plus doc_start + k*seq_len inside docs

/// longer than seq_len. Reads stay near-sequential: rows are served in shuffled

/// blocks of nearby starts, at most a few MB of span per block.

fn worker_docs(tokens: TokenStore, docs: &Arc<Vec<crate::dataset_format::DocSpan>>, cfg: LoaderConfig, stop: Arc<AtomicBool>, tx: SyncSender<Batch>) {

    let mut rng = Rng::new(cfg.seed);

    let span = cfg.seq_len + 1;

    let total = tokens.len();

    // All valid row starts, ascending: doc starts and in-doc seq_len multiples.

    let mut starts: Vec<usize> = Vec::new();

    for d in docs.iter() {

        let mut s = d.start as usize;

        let end = d.end as usize;

        while s + span <= total && s < end {

            starts.push(s);

            // Next start inside this doc; a doc longer than one row is also

            // entered at its own seq_len offsets so its tail is reachable.

            if end - s > cfg.seq_len { s += cfg.seq_len; } else { break; }

        }

        if starts.is_empty() { break; }

    }

    if starts.is_empty() { return; }

    let mut order: Vec<usize> = Vec::new();

    let mut pos = 0usize;

    let mut block_begin = 0usize;

    loop {

        if stop.load(Ordering::Relaxed) { return; }

        let mut inputs: Vec<u32> = Vec::with_capacity(cfg.batch_size * cfg.seq_len);

        let mut targets: Vec<u32> = Vec::with_capacity(cfg.batch_size * cfg.seq_len);

        for _ in 0..cfg.batch_size {

            if pos >= order.len() {

                // New shuffled block: a random contiguous run of starts,

                // shuffled, so positioned reads stay local to the page cache.

                block_begin = rng.below(starts.len());

                let take = (starts.len() - block_begin).min(4096);

                order.clear();

                order.extend(block_begin..block_begin + take);

                rng.shuffle(&mut order);

                pos = 0;

            }

            let start = starts[order[pos]];

            pos += 1;

            let w = tokens.slice(start, span).expect("loader doc read failed");

            inputs.extend_from_slice(&w[..cfg.seq_len]);

            targets.extend_from_slice(&w[1..]);

        }

        let mut batch = Batch { batch_size: cfg.batch_size, seq_len: cfg.seq_len, inputs, targets };

        loop {

            match tx.try_send(batch) {

                Ok(()) => break,

                Err(TrySendError::Full(returned)) => {

                    if stop.load(Ordering::Relaxed) { return; }

                    batch = returned;

                    thread::sleep(Duration::from_millis(1));

                }

                Err(TrySendError::Disconnected(_)) => return,

            }

        }

    }

}



fn worker(tokens: TokenStore, docs: Option<Arc<Vec<crate::dataset_format::DocSpan>>>, cfg: LoaderConfig, stop: Arc<AtomicBool>, tx: SyncSender<Batch>) {

    if let Some(docs) = &docs {

        worker_docs(tokens, docs, cfg, stop, tx);

        return;

    }

    let mut rng = Rng::new(cfg.seed);

    let span = cfg.seq_len + 1;

    let windows = tokens.len() - span + 1;

    // Aligned window starts: 0, seq_len, 2*seq_len, ... Two served windows share at most

    // the one boundary token (a target), so an epoch-sized pass over a chunk trains on

    // each token once. The old sampler drew a fresh random start per row inside the chunk

    // and only drained a prefix afterwards, so neighbouring rows mostly re-trained on the

    // same ~1024-token span: same step count, far fewer distinct tokens seen.

    let aligned_starts = windows / cfg.seq_len + 1;

    const CHUNK_TOKENS: usize = 262144;

    // One positioned read fills a chunk (~1 MiB). Its aligned windows are served in shuffled

    // order from memory, so shuffling costs no extra seeks and no per-row memmove (the old

    // chunk.drain(..) shifted the remainder of the chunk on every row).

    let mut chunk: Vec<u32> = Vec::new();

    let mut order: Vec<usize> = Vec::new();

    let mut next = 0usize;



    let load_chunk = |rng: &mut Rng, chunk: &mut Vec<u32>, order: &mut Vec<usize>| {

        *chunk = Vec::new();

        order.clear();

        let chunk_start = rng.below(aligned_starts) * cfg.seq_len;

        let len = CHUNK_TOKENS.min(tokens.len() - chunk_start);

        *chunk = tokens.slice(chunk_start, len).expect("loader chunk read failed");

        let mut off = 0usize;

        while off + span <= chunk.len() {

            order.push(off);

            off += cfg.seq_len;

        }

        rng.shuffle(order);

    };



    while !stop.load(Ordering::Relaxed) {

        let mut inputs = Vec::with_capacity(cfg.batch_size * cfg.seq_len);

        let mut targets = Vec::with_capacity(cfg.batch_size * cfg.seq_len);

        for _ in 0..cfg.batch_size {

            if next >= order.len() {

                load_chunk(&mut rng, &mut chunk, &mut order);

                next = 0;

                if order.is_empty() {

                    // Tiny tail chunk: fall back to one direct aligned window.

                    let start = rng.below(aligned_starts) * cfg.seq_len;

                    let w = tokens.slice(start, span).expect("loader window read failed");

                    inputs.extend_from_slice(&w[..cfg.seq_len]);

                    targets.extend_from_slice(&w[1..]);

                    continue;

                }

            }

            let off = order[next];

            next += 1;

            let w = &chunk[off..off + span];

            inputs.extend_from_slice(&w[..cfg.seq_len]);

            targets.extend_from_slice(&w[1..]);

        }



        let mut batch = Batch {

            batch_size: cfg.batch_size,

            seq_len: cfg.seq_len,

            inputs,

            targets,

        };



        // Bounded hand-off with an escape hatch for shutdown.

        loop {

            match tx.try_send(batch) {

                Ok(()) => break,

                Err(TrySendError::Full(returned)) => {

                    if stop.load(Ordering::Relaxed) {

                        return;

                    }

                    batch = returned;

                    thread::sleep(Duration::from_millis(1));

                }

                Err(TrySendError::Disconnected(_)) => return,

            }

        }

    }



}

