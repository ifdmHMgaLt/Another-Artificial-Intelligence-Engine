//! Corpus loading without an intermediate plain-text conversion step.
//!
//! `train-text` and `bpe` take a corpus path directly. Supported inputs:
//!
//! * plain text (`.txt`, `.md`, extensionless) — read as UTF-8, invalid bytes replaced;
//! * gzip (`.gz`) over any of the above — decoded with `flate2` (already in the local cargo
//!   cache; crates.io itself is unreachable from this machine, TLS fails on fetch);
//! * JSON Lines (`.jsonl`, `.ndjson`, `.json`) — the `"text"` / `"content"` / `"body"` string
//!   field of each line, or the raw line when it has no such field;
//! * Parquet (`.parquet`, `.pq`) — files downloaded from Hugging Face, read in place: the
//!   `text` column by default (or `--column`). A directory path reads every `*.parquet`
//!   inside it, sorted by name.
//!
//! The Parquet reader is hand-written for the shapes these corpora actually have: top-level
//! BYTE_ARRAY (string) columns, plain or dictionary encoding, `UNCOMPRESSED` / `SNAPPY` /
//! `GZIP` / `LZ4_RAW` page compression, required or optional fields, data pages v1 and v2.
//! It is not a general Parquet library: nested types, other codecs and other physical types
//! return a clear error instead of silently producing garbage.
//!
//! Documents come back in file order. Joining them with `"\n\n"` gives exactly the text the
//! old Python `parquet_to_text*.py` scripts wrote, so BPE encoding matches the old pipeline.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

// Split into submodules (each file stays under the 1500-line limit for GitHub).
pub mod walk;
pub mod types;
pub mod files;
pub mod parquet;
pub mod parquet2;
pub use self::walk::{DocSink, for_each_document};
pub use self::types::{CorpusData, CorpusFormat, CorpusOpts, load_corpus, load_train_text};
