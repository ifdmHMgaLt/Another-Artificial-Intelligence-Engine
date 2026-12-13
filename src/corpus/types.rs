// split from src/corpus.rs; see the parent file for the module doc.
use super::*;
use super::files::{collect_files};
use super::walk::{DocSink, for_each_document};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorpusFormat {
    Auto,
    Text,
    Jsonl,
    Parquet,
}

impl CorpusFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "text" | "txt" => Ok(Self::Text),
            "jsonl" | "ndjson" | "json" => Ok(Self::Jsonl),
            "parquet" | "pq" => Ok(Self::Parquet),
            other => Err(format!(
                "unknown corpus format '{other}' (want auto, text, jsonl or parquet)"
            )),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CorpusOpts {
    /// Parquet column to read as documents. `"text"` is tried first when `None`.
    pub column: Option<String>,
    /// Parquet only: a second column whose value routes the row to validation when it ends
    /// with `/val` (Hugging Face `split` column). `None` splits by document index instead.
    pub val_column: Option<String>,
    /// Minimum document length in bytes; shorter documents are skipped. `0` keeps everything.
    pub min_doc_bytes: usize,
    /// Stop after roughly this many bytes of document text (BPE vocabulary sample budget).
    pub max_bytes: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct CorpusData {
    pub train: Vec<String>,
    pub val: Vec<String>,
    pub docs_total: usize,
    pub source: String,
}

impl CorpusData {
    pub fn train_bytes(&self) -> usize {
        self.train.iter().map(|d| d.len() + 2).sum()
    }

    pub fn val_bytes(&self) -> usize {
        self.val.iter().map(|d| d.len() + 2).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.train.is_empty()
    }

    pub fn train_text(&self) -> String {
        join_docs(&self.train)
    }

    pub fn val_text(&self) -> String {
        join_docs(&self.val)
    }
}

pub(crate) fn join_docs(docs: &[String]) -> String {
    let mut out = String::new();
    for d in docs {
        out.push_str(d);
        out.push_str("\n\n");
    }
    out
}

#[derive(Clone, Debug)]
pub(crate) struct Doc {
    pub(crate) text: String,
    pub(crate) split_value: Option<String>,
}

/// Read a corpus and route documents into train/val. `val_every_n == 0` disables the split;
/// otherwise every Nth document (index % N == N-1) goes to validation, matching the old
/// `docs % 100 == 99` scripts. An explicit `--val-column` value ending in `/val` wins.
pub fn load_corpus(
    path: &Path,
    format: CorpusFormat,
    val_every_n: usize,
    opts: &CorpusOpts,
) -> Result<CorpusData, String> {
    let source = corpus_source_label(path)?;
    let mut data = CorpusData {
        source,
        ..Default::default()
    };
    {
        let mut collector = DocCollector {
            train: &mut data.train,
            val: &mut data.val,
            total: &mut data.docs_total,
            val_every_n,
            opts,
        };
        for_each_document(path, format, opts, &mut collector)?;
    }
    Ok(data)
}

pub(crate) fn corpus_source_label(path: &Path) -> Result<String, String> {
    let files = collect_files(path, CorpusFormat::Auto)?;
    Ok(if files.len() == 1 {
        files[0].display().to_string()
    } else {
        format!("{} ({} files)", path.display(), files.len())
    })
}

pub(crate) struct DocCollector<'a> {
    pub(crate) train: &'a mut Vec<String>,
    pub(crate) val: &'a mut Vec<String>,
    pub(crate) total: &'a mut usize,
    pub(crate) val_every_n: usize,
    pub(crate) opts: &'a CorpusOpts,
}

impl DocSink for DocCollector<'_> {
    fn on_doc(&mut self, text: &str, split_value: Option<&str>) -> Result<bool, String> {
        if text.len() < self.opts.min_doc_bytes {
            return Ok(false);
        }
        let doc = Doc {
            text: text.to_string(),
            split_value: split_value.map(str::to_string),
        };
        let idx = *self.total;
        *self.total += 1;
        if route_to_val(&doc, idx, self.val_every_n, self.opts) {
            self.val.push(doc.text);
        } else {
            self.train.push(doc.text);
        }
        Ok(false)
    }
}

/// Training text only (used by `bpe`, which has no validation split).
pub fn load_train_text(
    path: &Path,
    format: CorpusFormat,
    opts: &CorpusOpts,
) -> Result<(String, String), String> {
    let data = load_corpus(path, format, 0, opts)?;
    Ok((data.train_text(), data.source))
}

pub(crate) fn route_to_val(doc: &Doc, doc_index: usize, val_every_n: usize, opts: &CorpusOpts) -> bool {
    if opts.val_column.is_some() {
        if let Some(v) = &doc.split_value {
            let lower = v.to_ascii_lowercase();
            if lower == "val" || lower == "validation" || lower.ends_with("/val") {
                return true;
            }
            if lower == "train" || lower.ends_with("/train") {
                return false;
            }
        }
    }
    val_every_n > 0 && doc_index % val_every_n == val_every_n - 1
}

