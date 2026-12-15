// split from src/bin/aaie.rs; see the parent file for the cli doc.
use super::*;
/// Greedy when `temperature <= 0`, otherwise a softmax sample.
///
/// `rep_penalty > 1` divides the logit of every token already present in
/// `recent` (the unit is meaningless at logit 0, so positive logits shrink
/// and negative ones grow — the standard CTRL formulation), `<= 1` disables
/// it. `recent` is capped by the caller to the last 128 tokens.
pub(super) fn pick_token(
    logits: &Tensor,
    row: usize,
    temperature: f32,
    rng: &mut Rng,
    rep_penalty: f32,
    recent: &[usize],
) -> usize {
    let penalize = |v: f32, seen: bool| -> f32 {
        if !seen || rep_penalty <= 1.0 {
            return v;
        }
        if v > 0.0 { v / rep_penalty } else { v * rep_penalty }
    };
    let mut seen: Vec<bool> = Vec::new();
    if rep_penalty > 1.0 && !recent.is_empty() {
        let width = logits.row(row).len();
        seen = vec![false; width];
        for &t in recent {
            if t < width {
                seen[t] = true;
            }
        }
    }
    let r = logits.row(row);
    if temperature <= 0.0 {
        let mut best = 0usize;
        let mut best_v = penalize(r[0], seen.get(0).copied().unwrap_or(false));
        for (i, &v) in r.iter().enumerate().skip(1) {
            let pv = penalize(v, seen.get(i).copied().unwrap_or(false));
            if pv > best_v {
                best = i;
                best_v = pv;
            }
        }
        return best;
    }
    let mut max = f32::NEG_INFINITY;
    for (i, &v) in r.iter().enumerate() {
        let pv = penalize(v, seen.get(i).copied().unwrap_or(false));
        if pv > max {
            max = pv;
        }
    }
    let weights: Vec<f32> = r
        .iter()
        .enumerate()
        .map(|(i, &v)| ((penalize(v, seen.get(i).copied().unwrap_or(false)) - max) / temperature).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    let mut u = rng.next_f32() * total;
    for (i, w) in weights.iter().enumerate() {
        u -= *w;
        if u <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

pub(super) fn bpe_command(
    corpus: PathBuf,
    vocab: usize,
    out: Option<PathBuf>,
    encode: Option<String>,
    format: &str,
    column: Option<String>,
    min_doc_bytes: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // Read only a prefix of the corpus. `Bpe::train` already samples 32 MiB for merges;
    // loading gigabytes here only to measure them blew up RAM on the 4.2 GB corpus
    // (17 GB allocation failed). A 64 MiB prefix is enough for training and measuring.
    const PREFIX: usize = 64 << 20;
    let fmt = CorpusFormat::parse(format)?;
    let opts = CorpusOpts {
        column,
        min_doc_bytes,
        max_bytes: Some(PREFIX),
        ..Default::default()
    };
    let (text, source) = load_train_text(&corpus, fmt, &opts)?;
    let total_bytes = if corpus.is_dir() {
        0
    } else {
        std::fs::metadata(&corpus).map(|m| m.len()).unwrap_or(0)
    };
    let t0 = Instant::now();
    let bpe = Bpe::train(&text, vocab);
    let elapsed = t0.elapsed().as_secs_f32();
    let (bytes, tokens) = bpe.measure(&text);

    println!("corpus             : {} ({} of {} bytes read)", source, bytes, total_bytes);
    println!(
        "vocab              : {} tokens ({} merges)",
        bpe.vocab_size(),
        bpe.merges().len()
    );
    println!(
        "tokens on corpus   : {tokens} ({:.2} bytes/token, {:.2}x smaller than bytes)",
        bytes as f32 / tokens.max(1) as f32,
        bytes as f32 / tokens.max(1) as f32
    );
    println!("tokenizer train    : {elapsed:.3} s");

    if let Some(path) = out {
        bpe.save(&path)?;
        println!("vocab written      : {}", path.display());
    }
    if let Some(text) = encode {
        let ids = bpe.encode(&text);
        println!("encode             : {ids:?}");
        println!("decode             : {:?}", bpe.decode_str(&ids));
    }
    Ok(())
}

/// Split routing for one streamed document: train, val, or skip.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    Train,
    Val,
}

/// Encode one corpus into a token store, streaming document by document.
///
/// Pass 1 (no vocab file): collect a stratified BPE sample — every Nth document
/// is kept until ~32 MiB of text, spread over the whole corpus. Pass 2: encode
/// train docs into the train store and val docs into the val store. The text
/// is never held whole; the token stream lands in the store (RAM or NVMe file).
/// Returns (bpe, train dataset, val dataset, corpus label, train bytes, val bytes).
pub(super) fn tmp_sibling(out: &Path) -> PathBuf {
    let mut p = out.to_path_buf();
    let name = format!("{}.tmp-{}", out.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), std::process::id());
    p.set_file_name(name);
    p
}

pub(super) fn pack_dataset(
    corpus: &Path, format: &str, column: Option<String>, min_doc_bytes: usize,
    vocab_file: &Path, out: &Path, val_every_n: usize, val_out: &Option<PathBuf>, bos_eos: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use aaie::corpus::{for_each_document, CorpusFormat, CorpusOpts, DocSink};
    use aaie::dataset_format::{DatasetWriter, QUALITY_UNRATED};
    let fmt = CorpusFormat::parse(format)?;
    let bpe = aaie::tokenizer::Bpe::load(vocab_file)?;
    let opts = CorpusOpts { column, min_doc_bytes, ..Default::default() };
    let tmp = tmp_sibling(out);
    let tmp_val = val_out.as_ref().map(|v| tmp_sibling(v));
    struct Sink<'a> {
        bpe: &'a aaie::tokenizer::Bpe,
        bos_eos: bool,
        train: DatasetWriter,
        val: Option<DatasetWriter>,
        idx: usize,
        val_every_n: usize,
        min_doc_bytes: usize,
        buf: Vec<(String, bool)>,
        buf_bytes: usize,
    }
    impl Sink<'_> {
        fn flush(&mut self) -> Result<(), String> {
            if self.buf.is_empty() { return Ok(()); }
            let refs: Vec<&str> = self.buf.iter().map(|(t, _)| t.as_str()).collect();
            let encoded = self.bpe.encode_batch(&refs);
            let vv = self.bpe.vocab_size();
            for ((_, is_val), toks) in self.buf.iter().zip(encoded.iter()) {
                let w = if *is_val { self.val.as_mut() } else { Some(&mut self.train) };
                let wrapped;
                let toks = if self.bos_eos {
                    wrapped = {
                        let mut v = Vec::with_capacity(toks.len() + 2);
                        v.push(aaie::tokenizer::bos_id(vv));
                        v.extend_from_slice(toks);
                        v.push(aaie::tokenizer::eos_id(vv));
                        v
                    };
                    &wrapped
                } else { toks };
                match w {
                    Some(w) => w.push_doc(toks, QUALITY_UNRATED).map_err(|e| e.to_string())?,
                    None => {}
                }
            }
            self.buf.clear();
            self.buf_bytes = 0;
            Ok(())
        }
    }
    impl DocSink for Sink<'_> {
        fn on_doc(&mut self, text: &str, _split: Option<&str>) -> Result<bool, String> {
            if text.len() < self.min_doc_bytes { return Ok(false); }
            let is_val = self.val_every_n > 0 && self.idx % self.val_every_n == self.val_every_n - 1;
            self.idx += 1;
            let extra = if self.bos_eos { 0 } else { 2 };
            let mut t = String::with_capacity(text.len() + extra);
            t.push_str(text);
            if !self.bos_eos { t.push_str("\n\n"); }
            self.buf_bytes += t.len();
            self.buf.push((t, is_val));
            if self.buf_bytes >= (16 << 20) { self.flush()?; }
            Ok(false)
        }
    }
    let hdr_vocab = aaie::tokenizer::model_vocab(bpe.vocab_size(), bos_eos) as u64;
    let train_w = DatasetWriter::create(&tmp, hdr_vocab)?;
    let val_w = match (&tmp_val, val_out) {
        (Some(tv), Some(_)) => Some(DatasetWriter::create(tv, hdr_vocab)?),
        _ => None,
    };
    let mut sink = Sink { bpe: &bpe, bos_eos, train: train_w, val: val_w, idx: 0, val_every_n, min_doc_bytes, buf: Vec::new(), buf_bytes: 0 };
    let (n, bytes) = for_each_document(corpus, fmt, &opts, &mut sink)?;
    sink.flush()?;
    let info = sink.train.finish()?;
    std::fs::rename(&tmp, out)?;
    if let (Some(vw), Some(tv), Some(vo)) = (sink.val.take(), &tmp_val, val_out) {
        let vinfo = vw.finish()?;
        std::fs::rename(tv, vo)?;
        println!("packed val        : {} tokens, {} docs, crc {:#010x} -> {}", vinfo.token_count, vinfo.doc_count, vinfo.crc32, vo.display());
    }
    println!("packed            : {} seen, {bytes} bytes -> {} tokens, {} docs, crc {:#010x} -> {}",
        n, info.token_count, info.doc_count, info.crc32, out.display());
    Ok(())
}

pub(super) fn verify_dataset(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let info = aaie::dataset_format::verify(path)?;
    println!("ok: {} tokens, {} docs, vocab {}, crc {:#010x}", info.token_count, info.doc_count, info.vocab, info.crc32);
    Ok(())
}

pub(super) fn encode_corpus_streaming(
    path: &Path,
    fmt: CorpusFormat,
    opts: &CorpusOpts,
    val_every_n: usize,
    bpe_opt: Option<&Bpe>,
    vocab_size: usize,
    mode: aaie::token_store::DataStoreMode,
    budget: usize,
    dir: &Path,
    collect_val: bool,
    bos_eos: bool,
) -> Result<(Bpe, aaie::data::Dataset, Option<aaie::data::Dataset>, String, usize, usize), Box<dyn std::error::Error>>
{
    use aaie::corpus::{for_each_document, DocSink};
    use aaie::token_store::StoreBuilder;
    use aaie::data::Dataset;

    // ---- pass 1: BPE sample (only when no ready vocabulary) ----
    let bpe_owned: Option<Bpe> = if bpe_opt.is_none() {
        struct Sampler {
            buf: String,
            keep_every: usize,
            idx: usize,
            acc: usize,
        }
        impl DocSink for Sampler {
            fn on_doc(&mut self, text: &str, _split: Option<&str>) -> Result<bool, String> {
                let take = self.keep_every <= 1 || self.idx % self.keep_every == 0;
                self.idx += 1;
                if take {
                    self.buf.push_str(text);
                    self.buf.push_str("\n\n");
                    self.acc += text.len() + 2;
                    if self.acc >= (32 << 20) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
        // Stratified sample over the whole corpus, bounded: first count the
        // documents in one light pass (metadata-ish walk, no text kept), then
        // keep every Nth document until ~32 MiB. Two extra walks are cheap
        // next to encoding the token stream.
        struct Counter(usize);
        impl DocSink for Counter {
            fn on_doc(&mut self, _t: &str, _s: Option<&str>) -> Result<bool, String> {
                self.0 += 1;
                Ok(false)
            }
        }
        let mut counter = Counter(0);
        let (total_docs, _) = for_each_document(path, fmt, opts, &mut counter)?;
        let avg_doc = 1024usize.max(1);
        let want_docs = ((32usize << 20) / avg_doc).max(1);
        let keep_every = if total_docs == 0 {
            1
        } else {
            (total_docs / want_docs).max(1)
        };
        let mut sampler = Sampler {
            buf: String::new(),
            keep_every,
            idx: 0,
            acc: 0,
        };
        for_each_document(path, fmt, opts, &mut sampler)?;
        Some(Bpe::train(&sampler.buf, vocab_size))
    } else {
        None
    };
    let bpe: &Bpe = match (bpe_opt, &bpe_owned) {
        (Some(b), _) => b,
        (_, Some(b)) => b,
        _ => unreachable!(),
    };

    // ---- pass 2: encode ----
    // Documents are buffered (~16 MiB of text) and encoded in parallel with
    // `Bpe::encode_batch` (rayon), then pushed to the stores in file order.
    // Single-threaded per-document encoding of a multi-GB corpus took minutes
    // on one core while the other 11 sat idle; the token stream is identical
    // because each buffered document is encoded as "{text}\n\n" exactly like
    // `Dataset::encode_doc`, and the flush preserves order.
    struct Encoder<'a> {
        bpe: &'a Bpe,
        bos_eos: bool,
        train: StoreBuilder,
        val: Option<StoreBuilder>,
        val_every_n: usize,
        idx: usize,
        min_doc_bytes: usize,
        val_column: bool,
        train_bytes: usize,
        val_bytes: usize,
        collect_val: bool,
        buf: Vec<(String, Route)>,
        buf_bytes: usize,
    }
    impl<'a> Encoder<'a> {
        fn flush(&mut self) -> Result<(), String> {
            if self.buf.is_empty() {
                return Ok(());
            }
            let refs: Vec<&str> = self.buf.iter().map(|(t, _)| t.as_str()).collect();
            let encoded = self.bpe.encode_batch(&refs);
            let vv = self.bpe.vocab_size();
            for ((_, route), toks) in self.buf.iter().zip(encoded.iter()) {
                let wrapped;
                let toks = if self.bos_eos {
                    wrapped = {
                        let mut v = Vec::with_capacity(toks.len() + 2);
                        v.push(aaie::tokenizer::bos_id(vv));
                        v.extend_from_slice(toks);
                        v.push(aaie::tokenizer::eos_id(vv));
                        v
                    };
                    &wrapped
                } else { toks };
                match route {
                    Route::Train => self.train.push(toks).map_err(|e| e.to_string())?,
                    Route::Val => {
                        if let Some(v) = &mut self.val {
                            v.push(toks).map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
            self.buf.clear();
            self.buf_bytes = 0;
            Ok(())
        }
    }
    impl DocSink for Encoder<'_> {
        fn on_doc(&mut self, text: &str, split_value: Option<&str>) -> Result<bool, String> {
            if text.len() < self.min_doc_bytes {
                return Ok(false);
            }
            let idx = self.idx;
            self.idx += 1;
            let route = route_doc(self.val_column, split_value, idx, self.val_every_n, self.collect_val);
            match route {
                Route::Train => {
                    self.train_bytes += text.len() + 2;
                    let mut owned = String::with_capacity(text.len() + 2);
                    owned.push_str(text);
                    if !self.bos_eos { owned.push_str("\n\n"); }
                    self.buf_bytes += owned.len();
                    self.buf.push((owned, route));
                    if self.buf_bytes >= (16 << 20) {
                        self.flush()?;
                    }
                    Ok(false)
                }
                Route::Val => {
                    self.val_bytes += text.len() + 2;
                    let mut owned = String::with_capacity(text.len() + 2);
                    owned.push_str(text);
                    if !self.bos_eos { owned.push_str("\n\n"); }
                    self.buf_bytes += owned.len();
                    self.buf.push((owned, route));
                    if self.buf_bytes >= (16 << 20) {
                        self.flush()?;
                    }
                    Ok(false)
                }
            }
        }
    }
    fn route_doc(
        val_column: bool,
        split: Option<&str>,
        idx: usize,
        val_every_n: usize,
        collect_val: bool,
    ) -> Route {
        if !collect_val {
            return Route::Train;
        }
        if val_column {
            if let Some(v) = split {
                let lower = v.to_ascii_lowercase();
                if lower == "val" || lower == "validation" || lower.ends_with("/val") {
                    return Route::Val;
                }
                if lower == "train" || lower.ends_with("/train") {
                    return Route::Train;
                }
            }
        }
        if val_every_n > 0 && idx % val_every_n == val_every_n - 1 {
            Route::Val
        } else {
            Route::Train
        }
    }

    let train_b = StoreBuilder::new(mode, budget, dir)?;
    let val_b = if collect_val {
        Some(StoreBuilder::new(mode, budget, dir)?)
    } else {
        None
    };
    let mut enc = Encoder {
        bpe,
        bos_eos,
        train: train_b,
        val: val_b,
        val_every_n,
        idx: 0,
        min_doc_bytes: opts.min_doc_bytes,
        val_column: opts.val_column.is_some(),
        train_bytes: 0,
        val_bytes: 0,
        collect_val,
        buf: Vec::new(),
        buf_bytes: 0,
    };
    let (docs, _bytes) = for_each_document(path, fmt, opts, &mut enc)?;
    enc.flush()?;
    let train_bytes = enc.train_bytes;
    let val_bytes = enc.val_bytes;
    let train_store = enc.train.finish()?;
    let val_ds = match enc.val {
        Some(v) => Some(Dataset::from_store(v.finish()?)),
        None => None,
    };
    let label = corpus_label(path, docs);
    let bpe_out = match bpe_owned {
        Some(b) => b,
        None => bpe.clone(),
    };
    Ok((
        bpe_out,
        Dataset::from_store(train_store),
        val_ds,
        label,
        train_bytes,
        val_bytes,
    ))
}

pub(super) fn corpus_label(path: &Path, docs: usize) -> String {
    format!("{} ({docs} docs)", path.display())
}

/// Encode a separate validation corpus: every document goes to the val store.
pub(super) fn encode_val_only(
    path: &Path,
    fmt: CorpusFormat,
    opts: &CorpusOpts,
    mode: aaie::token_store::DataStoreMode,
    budget: usize,
    dir: &Path,
    bpe: &Bpe,
    bos_eos: bool,
) -> Result<(aaie::data::Dataset, usize), Box<dyn std::error::Error>> {
    use aaie::corpus::{for_each_document, DocSink};
    use aaie::token_store::StoreBuilder;
    use aaie::data::Dataset;
        struct Enc<'a> {
        bpe: &'a Bpe,
        bos_eos: bool,
        store: StoreBuilder,
        min_doc_bytes: usize,
        bytes: usize,
        buf: Vec<String>,
        buf_bytes: usize,
    }
    impl<'a> Enc<'a> {
        fn flush(&mut self) -> Result<(), String> {
            if self.buf.is_empty() {
                return Ok(());
            }
            let refs: Vec<&str> = self.buf.iter().map(|t| t.as_str()).collect();
            let encoded = self.bpe.encode_batch(&refs);
            let vv = self.bpe.vocab_size();
            for toks in &encoded {
                if self.bos_eos {
                    let mut v = Vec::with_capacity(toks.len() + 2);
                    v.push(aaie::tokenizer::bos_id(vv));
                    v.extend_from_slice(toks);
                    v.push(aaie::tokenizer::eos_id(vv));
                    self.store.push(&v).map_err(|e| e.to_string())?;
                } else {
                    self.store.push(toks).map_err(|e| e.to_string())?;
                }
            }
            self.buf.clear();
            self.buf_bytes = 0;
            Ok(())
        }
    }
    impl DocSink for Enc<'_> {
        fn on_doc(&mut self, text: &str, _split: Option<&str>) -> Result<bool, String> {
            if text.len() < self.min_doc_bytes {
                return Ok(false);
            }
            self.bytes += text.len() + 2;
            let mut owned = String::with_capacity(text.len() + 2);
            owned.push_str(text);
            if !self.bos_eos { owned.push_str("\n\n"); }
            self.buf_bytes += owned.len();
            self.buf.push(owned);
            if self.buf_bytes >= (16 << 20) {
                self.flush()?;
            }
            Ok(false)
        }
    }
    let store = StoreBuilder::new(mode, budget, dir)?;
    let mut enc = Enc {
        bpe,
        bos_eos,
        store,
        min_doc_bytes: opts.min_doc_bytes,
        bytes: 0,
        buf: Vec::new(),
        buf_bytes: 0,
    };
    for_each_document(path, fmt, opts, &mut enc)?;
    enc.flush()?;
    let bytes = enc.bytes;
    Ok((Dataset::from_store(enc.store.finish()?), bytes))
}

