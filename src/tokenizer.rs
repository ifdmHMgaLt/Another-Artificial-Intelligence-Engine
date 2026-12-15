//! Byte-level BPE tokenizer, written from scratch (AGENTS.md §3.2).
//!
//! Design choices, and why:
//!
//! * **Byte level, not character level.** The base vocabulary is the 256 byte values, so *any*
//!   input round-trips losslessly — including Cyrillic, emoji and invalid UTF-8 — without needing
//!   a Unicode table or a dependency. This matters because the project's own text is Russian.
//! * **Linked-list merging, not `Vec` splicing.** Training merges the same pair thousands of times;
//!   a symbol sequence stored as an arena of `next`/`prev` indices makes each merge O(occurrences)
//!   instead of O(length) per splice. `Vec<u32>` is used only for the *encoding* path, where the
//!   sequences are single pre-tokens and therefore short.
//! * **Deterministic.** Word counts live in a `BTreeMap`, ties are broken by the smallest
//!   `(left, right)` pair, so the same corpus always produces the same vocabulary.
//! * **Serialisable.** Vocab is stored as merge rules only (`AAIEBPE1`), so loading rebuilds the
//!   token byte strings instead of storing them redundantly.
//!
//! Not done yet (see `context/TODO.md`): SIMD pre-tokenisation scanners, and a faster encoder that
//! avoids rescanning the whole pre-token after every merge.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use rayon::prelude::*;

/// Number of byte tokens at the bottom of the vocabulary.
pub const BASE_VOCAB: usize = 256;

/// BOS token id in a BOS/EOS model: `bpe_vocab` (first id after the BPE table).
pub fn bos_id(bpe_vocab: usize) -> u32 { bpe_vocab as u32 }
/// EOS token id in a BOS/EOS model: `bpe_vocab + 1`.
pub fn eos_id(bpe_vocab: usize) -> u32 { bpe_vocab as u32 + 1 }
/// Full model vocabulary with the two marker rows appended.
pub fn model_vocab(bpe_vocab: usize, bos_eos: bool) -> usize {
    bpe_vocab + if bos_eos { 2 } else { 0 }
}

/// Magic header of the on-disk vocabulary format.
const MAGIC: &str = "AAIEBPE1";

/// A trained byte-level BPE vocabulary.
#[derive(Clone, Debug)]
pub struct Bpe {
    /// `tokens[id]` — byte string of token `id`. Ids `0..256` are the raw bytes.
    tokens: Vec<Vec<u8>>,
    /// Merge rules in application order; `merges[k]` produced token id `256 + k`.
    merges: Vec<(u32, u32)>,
    /// `(left, right) -> rank` lookup used by the encoder.
    ranks: HashMap<(u32, u32), u32>,
    // Pre-token cache lives in thread-local storage (see encode).
}

impl Bpe {
    /// Train a vocabulary of at most `vocab_size` tokens on `corpus`.
    ///
    /// Stops early when no pair occurs at least twice. `vocab_size` is clamped to `>= 257`.
    pub fn train(corpus: &str, vocab_size: usize) -> Self {
        let target = vocab_size.max(BASE_VOCAB + 1);
        // Train merges on a prefix sample: past ~64 MiB the merge ranking barely changes,
        // while counting over gigabytes dominates time and RAM. Encoding still covers the
        // full corpus; only vocabulary estimation is sampled (standard BPE practice).
        const SAMPLE_BYTES: usize = 32 << 20;
        let sample: String = if corpus.len() <= SAMPLE_BYTES {
            corpus.to_string()
        } else {
            // Stratified sample: documents (separated by blank lines) spread evenly over the
            // whole corpus, ~SAMPLE_BYTES total. A plain prefix put all early merges on the
            // first documents — on sorted corpora (by source/host/size) the vocabulary then
            // never learns the vocabulary of the rest.
            let mut docs: Vec<(usize, usize)> = Vec::new();
            let bytes = corpus.as_bytes();
            let mut start = 0usize;
            let mut i = 0usize;
            while i + 1 < bytes.len() {
                if bytes[i] == b'\n' && bytes[i + 1] == b'\n' {
                    if i + 2 > start {
                        docs.push((start, i + 2));
                    }
                    start = i + 2;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if start < corpus.len() {
                docs.push((start, corpus.len()));
            }
            if docs.is_empty() {
                corpus[..SAMPLE_BYTES].to_string()
            } else {
                let want_docs = ((SAMPLE_BYTES as f64 / corpus.len() as f64) * docs.len() as f64)
                    .ceil()
                    .max(1.0) as usize;
                let mut out = String::with_capacity(SAMPLE_BYTES.min(corpus.len()) + 2);
                let mut picked = 0usize;
                for k in 0..want_docs {
                    let di = (((k as f64 + 0.5) * docs.len() as f64 / want_docs as f64) as usize)
                        .min(docs.len() - 1);
                    let (s, e) = docs[di];
                    if out.len() + (e - s) > SAMPLE_BYTES && picked > 0 {
                        continue;
                    }
                    out.push_str(&corpus[s..e]);
                    picked += 1;
                    if out.len() >= SAMPLE_BYTES {
                        break;
                    }
                }
                if out.is_empty() { corpus[..SAMPLE_BYTES].to_string() } else { out }
            }
        };
        let mut words = Self::build_words(&sample);

        // Incremental pair statistics. The old implementation re-counted every pair in every
        // word for every merge: O(merges * corpus_pairs), which is minutes-to-hours at 64 MiB.
        // Here `counts` holds exact weighted pair totals and `pair_words` maps a pair to the
        // words containing it, so a merge only touches words that actually contain the pair.
        // Before merging a word we subtract its old pair counts; after merging we add the new
        // ones. Counts therefore stay exact, and tie-breaking (largest count, then smallest
        // pair) is unchanged -- the heap just avoids rescanning all pairs to find the best.
        let mut counts: HashMap<(u32, u32), u64> = HashMap::new();
        let mut pair_words: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (wi, w) in words.iter().enumerate() {
            let mut seen: Vec<(u32, u32)> = Vec::new();
            for win in w.sym.windows(2) {
                let pair = (win[0], win[1]);
                *counts.entry(pair).or_insert(0) += w.count as u64;
                if !seen.contains(&pair) {
                    seen.push(pair);
                }
            }
            for pair in seen {
                pair_words.entry(pair).or_default().push(wi);
            }
        }
        let mut heap: std::collections::BinaryHeap<HeapItem> = std::collections::BinaryHeap::new();
        for (&pair, &c) in &counts {
            if c >= 2 {
                heap.push(HeapItem { count: c, pair });
            }
        }

        let mut tokens: Vec<Vec<u8>> = (0..BASE_VOCAB).map(|b| vec![b as u8]).collect();
        let mut merges: Vec<(u32, u32)> = Vec::new();

        while tokens.len() < target {
            // Pop until the top entry matches the current exact count (lazy heap deletion).
            let pair = loop {
                let Some(top) = heap.pop() else { break None };
                if counts.get(&top.pair).copied().unwrap_or(0) == top.count && top.count >= 2 {
                    break Some(top.pair);
                }
            };
            let Some(pair) = pair else { break };
            let new_id = tokens.len() as u32;
            let mut bytes = tokens[pair.0 as usize].clone();
            bytes.extend_from_slice(&tokens[pair.1 as usize]);
            tokens.push(bytes);
            merges.push(pair);

            let mut affected = pair_words.remove(&pair).unwrap_or_default();
            affected.sort_unstable();
            affected.dedup();
            // Pairs whose counts changed during this merge; one heap entry each afterwards.
            let mut touched: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
            for wi in affected {
                let w = &mut words[wi];
                if w.sym.len() < 2 {
                    continue;
                }
                // Stale index entries are possible (a word may have been pushed here earlier
                // and later changed): skip words that no longer contain the pair.
                if !w.sym.windows(2).any(|win| win[0] == pair.0 && win[1] == pair.1) {
                    continue;
                }
                for win in w.sym.windows(2) {
                    let pr = (win[0], win[1]);
                    touched.insert(pr);
                    if let Some(c) = counts.get_mut(&pr) {
                        *c = c.saturating_sub(w.count as u64);
                    }
                }
                // Merge non-overlapping occurrences, left to right (same rule as before).
                let mut out: Vec<u32> = Vec::with_capacity(w.sym.len());
                let mut i = 0usize;
                while i < w.sym.len() {
                    if i + 1 < w.sym.len() && w.sym[i] == pair.0 && w.sym[i + 1] == pair.1 {
                        out.push(new_id);
                        i += 2;
                    } else {
                        out.push(w.sym[i]);
                        i += 1;
                    }
                }
                w.sym = out;
                let mut seen2: Vec<(u32, u32)> = Vec::new();
                for win in w.sym.windows(2) {
                    let pr = (win[0], win[1]);
                    touched.insert(pr);
                    *counts.entry(pr).or_insert(0) += w.count as u64;
                    if !seen2.contains(&pr) {
                        seen2.push(pr);
                    }
                }
                for pr in seen2 {
                    pair_words.entry(pr).or_default().push(wi);
                }
            }
            for pr in touched {
                let c = counts.get(&pr).copied().unwrap_or(0);
                if c >= 2 {
                    heap.push(HeapItem { count: c, pair: pr });
                }
            }
        }

        Self::from_merges(tokens, merges)
    }

    /// Rebuild a vocabulary from merge rules (used by `load`).
    fn from_merges(tokens: Vec<Vec<u8>>, merges: Vec<(u32, u32)>) -> Self {
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, &pair) in merges.iter().enumerate() {
            ranks.insert(pair, rank as u32);
        }
        Self {
            tokens,
            merges,
            ranks,

        }
    }

    /// Unique pre-tokens with their corpus counts, in a deterministic order.
    fn build_words(corpus: &str) -> Vec<Word> {
        let bytes = corpus.as_bytes();
        let mut counts: BTreeMap<Vec<u8>, u32> = BTreeMap::new();
        for chunk in pretokenize(bytes) {
            match counts.get_mut(chunk) {
                Some(c) => *c += 1,
                None => {
                    counts.insert(chunk.to_vec(), 1);
                }
            }
        }
        counts
            .into_iter()
            .map(|(bytes, count)| Word::from_bytes(&bytes, count))
            .collect()
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }

    /// Byte string of a token. Marker ids (`>= vocab_size`) yield an empty slice instead
    /// of panicking — they have no byte representation.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Encode text to token ids (byte-pair merges applied by ascending rank).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        thread_local! {
            static CACHE: std::cell::RefCell<HashMap<Vec<u8>, Vec<u32>>> =
                std::cell::RefCell::new(HashMap::new());
        }
        for chunk in pretokenize(text.as_bytes()) {
            let hit = CACHE.with(|c| c.borrow().get(chunk).cloned());
            if let Some(hit) = hit {
                out.extend_from_slice(&hit);
                continue;
            }
            let mut syms: Vec<u32> = chunk.iter().map(|&b| b as u32).collect();
            loop {
                // Find the adjacent pair with the lowest merge rank.
                let mut best: Option<(usize, u32)> = None;
                for i in 0..syms.len().saturating_sub(1) {
                    if let Some(&rank) = self.ranks.get(&(syms[i], syms[i + 1])) {
                        if best.is_none_or(|(_, r)| rank < r) {
                            best = Some((i, rank));
                        }
                    }
                }
                let Some((i, rank)) = best else { break };
                syms[i] = BASE_VOCAB as u32 + rank;
                syms.remove(i + 1);
            }
            CACHE.with(|c| {
                let mut m = c.borrow_mut();
                if m.len() < 262144 {
                    m.insert(chunk.to_vec(), syms.clone());
                }
            });
            out.extend(syms);
        }
        out
    }

    /// Encode many strings in parallel (rayon). Order is preserved.
    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    /// Decode token ids back to bytes (lossless: exact inverse of `encode`).
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id));
        }
        out
    }

    /// Decode to a `String`, replacing invalid UTF-8 (tokens may split real bytes).
    pub fn decode_str(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode(ids)).into_owned()
    }

    /// `(bytes, tokens)` for a text — the compression numbers used in reports.
    pub fn measure(&self, text: &str) -> (usize, usize) {
        (text.len(), self.encode(text).len())
    }

    /// Write the vocabulary (`AAIEBPE1`, merge rules only).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut out = String::new();
        out.push_str(MAGIC);
        out.push('\n');
        out.push_str(&format!("{}\n", self.tokens.len()));
        out.push_str(&format!("{}\n", self.merges.len()));
        for (l, r) in &self.merges {
            out.push_str(&format!("{l} {r}\n"));
        }
        let mut f = fs::File::create(path)?;
        f.write_all(out.as_bytes())
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not an AAIE BPE vocabulary (bad magic)",
            ));
        }
        let vocab: usize = lines
            .next()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing vocab size"))?;
        let merge_count: usize = lines
            .next()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing merge count"))?;

        let mut merges = Vec::with_capacity(merge_count);
        for _ in 0..merge_count {
            let line = lines
                .next()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated merges"))?;
            let mut parts = line.split_whitespace();
            let l: u32 = parts
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad merge left id"))?;
            let r: u32 = parts
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad merge right id"))?;
            if l as usize >= BASE_VOCAB + merges.len() || r as usize >= BASE_VOCAB + merges.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "merge references an undefined token",
                ));
            }
            merges.push((l, r));
        }
        if vocab != BASE_VOCAB + merges.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "vocab size does not match the merge list",
            ));
        }

        // Rebuild the token byte strings by replaying the merges.
        let mut tokens: Vec<Vec<u8>> = (0..BASE_VOCAB).map(|b| vec![b as u8]).collect();
        for &(l, r) in &merges {
            let mut bytes = tokens[l as usize].clone();
            bytes.extend_from_slice(&tokens[r as usize]);
            tokens.push(bytes);
        }
        Ok(Self::from_merges(tokens, merges))
    }
}

/// A pre-token: symbol sequence plus its corpus frequency. Merging uses plain `Vec` scans:
/// pre-tokens are short, and the pair->words index in `train` means only words containing the
/// merged pair are ever rescanned (the old linked-list arena won only when every word was
/// rescanned for every merge, which the index now avoids).
#[derive(Clone, Debug)]
struct Word {
    sym: Vec<u32>,
    /// How often this pre-token occurs in the corpus.
    count: u32,
}

impl Word {
    fn from_bytes(bytes: &[u8], count: u32) -> Self {
        Self {
            sym: bytes.iter().map(|&b| b as u32).collect(),
            count,
        }
    }
}

/// Heap entry for the best-pair search: largest `count` first, ties by smallest pair.
#[derive(Eq, PartialEq)]
struct HeapItem {
    count: u64,
    pair: (u32, u32),
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse pair order so the smallest pair wins a count tie.
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Split text into pre-tokens: runs of ASCII alphanumerics, runs of non-ASCII bytes (UTF-8
/// sequences stay together), runs of whitespace, and every other byte on its own.
///
/// The chunks partition the input exactly: concatenating them reproduces the original bytes.
pub fn pretokenize(bytes: &[u8]) -> Vec<&[u8]> {
    #[derive(PartialEq, Clone, Copy)]
    enum Class {
        Alnum,
        NonAscii,
        Space,
        Other,
    }

    fn class(b: u8) -> Class {
        if b.is_ascii_alphanumeric() {
            Class::Alnum
        } else if b >= 0x80 {
            Class::NonAscii
        } else if b.is_ascii_whitespace() {
            Class::Space
        } else {
            Class::Other
        }
    }

    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let c = class(bytes[i]);
        if c == Class::Other {
            if start < i {
                out.push(&bytes[start..i]);
            }
            out.push(&bytes[i..i + 1]);
            i += 1;
            start = i;
            continue;
        }
        let mut j = i + 1;
        while j < bytes.len() && class(bytes[j]) == c {
            j += 1;
        }
        out.push(&bytes[start..j]);
        i = j;
        start = j;
    }
    if start < bytes.len() {
        out.push(&bytes[start..]);
    }
    out
}
