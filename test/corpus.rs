//! Corpus loading from txt / gzip / JSONL / Parquet without a conversion step.
//!
//! Parquet fixtures are tiny files written by pyarrow with the four combinations we must
//! support: dictionary / plain encoding × snappy / gzip / uncompressed. They are embedded
//! as bytes generated once (see `scripts` history) so the test needs no Python at runtime.

use aaie::corpus::{load_corpus, load_train_text, CorpusFormat, CorpusOpts};
use std::io::Write;
use std::path::PathBuf;

/// Write `bytes` to a temp file with the given suffix and return its path.
fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join("aaie-corpus-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(bytes).unwrap();
    path
}

fn opts() -> CorpusOpts {
    CorpusOpts::default()
}

#[test]
fn plain_text_splits_on_blank_lines() {
    let p = temp_file("plain.txt", b"first doc\n\nsecond doc here\n\n\nthird");
    let data = load_corpus(&p, CorpusFormat::Auto, 0, &opts()).unwrap();
    assert_eq!(data.train.len(), 3);
    assert_eq!(data.train[0], "first doc");
    assert_eq!(data.train[2], "third");
}

#[test]
fn every_nth_document_goes_to_validation() {
    let p = temp_file("split.txt", b"a\n\nb\n\nc\n\nd\n\ne");
    let data = load_corpus(&p, CorpusFormat::Text, 2, &opts()).unwrap();
    // index % 2 == 1 -> b, d
    assert_eq!(data.train, vec!["a", "c", "e"]);
    assert_eq!(data.val, vec!["b", "d"]);
}

#[test]
fn jsonl_reads_text_field_and_falls_back_to_raw_line() {
    let src = "{\"text\": \"hello jsonl\", \"id\": 1}\n{\"other\": 2}\nplain line\n";
    let p = temp_file("data.jsonl", src.as_bytes());
    let (text, _src) = load_train_text(&p, CorpusFormat::Auto, &opts()).unwrap();
    assert!(text.contains("hello jsonl"), "got: {text:?}");
    assert!(text.contains("\"other\": 2"), "raw line kept: {text:?}");
    assert!(text.contains("plain line"), "got: {text:?}");
}

#[test]
fn gzip_text_is_decoded() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(b"from gzip\n\nsecond").unwrap();
    let bytes = enc.finish().unwrap();
    let p = temp_file("data.txt.gz", &bytes);
    let data = load_corpus(&p, CorpusFormat::Auto, 0, &opts()).unwrap();
    assert_eq!(data.train.len(), 2);
    assert_eq!(data.train[0], "from gzip");
}

#[test]
fn missing_column_gives_a_clear_error() {
    let p = temp_file("x.txt", b"hello");
    let o = CorpusOpts {
        column: Some("nope".to_string()),
        ..Default::default()
    };
    let err = load_corpus(&p, CorpusFormat::Parquet, 0, &o).unwrap_err();
    assert!(err.contains("PAR1") || err.contains("not a Parquet"), "got: {err}");
}

// Parquet fixtures (written by pyarrow once; same table in all four):
//   text = ["hello world from parquet", "second document here", ""], src = ["a", "b", "c"]

const SNAPPY_DICT: &[u8] = include_bytes!("fixtures/small_snappy.parquet");
const PLAIN: &[u8] = include_bytes!("fixtures/small_plain.parquet");
const GZIP_DICT: &[u8] = include_bytes!("fixtures/small_gzip.parquet");
const PLAIN_DICT: &[u8] = include_bytes!("fixtures/small_uncomp_dict.parquet");

fn check_parquet(name: &str, bytes: &[u8]) {
    let p = temp_file(name, bytes);
    let data = load_corpus(&p, CorpusFormat::Auto, 0, &opts()).unwrap();
    let texts: Vec<&str> = data.train.iter().map(|s| s.as_str()).collect();
    assert_eq!(
        texts,
        vec!["hello world from parquet", "second document here", ""],
        "{name}"
    );
}

#[test]
fn parquet_snappy_dictionary() {
    check_parquet("small_snappy.parquet", SNAPPY_DICT);
}

#[test]
fn parquet_plain_uncompressed() {
    check_parquet("small_plain.parquet", PLAIN);
}

#[test]
fn parquet_gzip_dictionary() {
    check_parquet("small_gzip.parquet", GZIP_DICT);
}

#[test]
fn parquet_plain_dictionary() {
    check_parquet("small_uncomp_dict.parquet", PLAIN_DICT);
}

#[test]
fn parquet_explicit_column_and_val_column() {
    let p = temp_file("small_snappy2.parquet", SNAPPY_DICT);
    let o = CorpusOpts {
        column: Some("src".to_string()),
        val_column: Some("src".to_string()),
        ..Default::default()
    };
    let data = load_corpus(&p, CorpusFormat::Parquet, 100, &o).unwrap();
    // src values a/b/c: none ends with /val, so the every-100th rule applies: all train.
    assert_eq!(data.train, vec!["a", "b", "c"]);
}

#[test]
fn parquet_directory_reads_all_shards_in_order() {
    let dir = std::env::temp_dir().join("aaie-corpus-shards");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("train-00001.parquet"), PLAIN).unwrap();
    std::fs::write(dir.join("train-00000.parquet"), SNAPPY_DICT).unwrap();
    let data = load_corpus(&dir, CorpusFormat::Auto, 0, &opts()).unwrap();
    assert_eq!(data.train.len(), 6);
    assert_eq!(data.train[0], "hello world from parquet");
    assert_eq!(data.train[3], "hello world from parquet");
}

#[test]
fn budget_stops_early() {
    let p = temp_file("budget.txt", b"0123456789\n\nabcdefghij\n\nXYZ");
    let o = CorpusOpts {
        max_bytes: Some(12),
        ..Default::default()
    };
    let data = load_corpus(&p, CorpusFormat::Text, 0, &o).unwrap();
    // first doc takes 10, second takes 2 of budget then stops.
    assert_eq!(data.train.len(), 2);
}
