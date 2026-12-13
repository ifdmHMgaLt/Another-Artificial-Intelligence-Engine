//! .aaie-ds format: round-trip, doc index tiling, CRC catches corruption,
//! vocab mismatch is a hard error, legacy files have no dataset magic.

use aaie::dataset_format::{inspect, open, verify, DatasetWriter, QUALITY_UNRATED};
use std::io::Write;

fn pack(path: &std::path::Path, vocab: u64, docs: &[(Vec<u32>, u8)]) -> aaie::dataset_format::DatasetInfo {
    let mut w = DatasetWriter::create(path, vocab).unwrap();
    for (toks, q) in docs {
        w.push_doc(toks, *q).unwrap();
    }
    w.finish().unwrap()
}

#[test]
fn roundtrip_and_open() {
    let dir = std::env::temp_dir().join(format!("aaie-ds-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.aaie-ds");
    let info = pack(&path, 8192, &[
        (vec![1, 2, 3], QUALITY_UNRATED),
        (vec![], 200),
        (vec![4, 5, 6, 7, 8], 0),
    ]);
    assert_eq!(info.token_count, 8);
    assert_eq!(info.doc_count, 3);
    verify(&path).unwrap();

    let (info2, spans) = inspect(&path).unwrap();
    assert_eq!(info2, info);
    assert_eq!(spans.len(), 3);
    assert_eq!((spans[0].start, spans[0].end, spans[0].quality), (0, 3, QUALITY_UNRATED));
    assert_eq!((spans[1].start, spans[1].end), (3, 3));
    assert_eq!((spans[2].start, spans[2].end, spans[2].quality), (3, 8, 0));

    let (store, _docs, _) = open(&path, Some(8192)).unwrap();
    assert_eq!(store.to_vec(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn vocab_mismatch_is_error() {
    let dir = std::env::temp_dir().join(format!("aaie-ds-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("v.aaie-ds");
    pack(&path, 8192, &[(vec![1], QUALITY_UNRATED)]);
    assert!(open(&path, Some(4096)).is_err());
    assert!(open(&path, Some(8192)).is_ok());
}

#[test]
fn crc_catches_corruption() {
    let dir = std::env::temp_dir().join(format!("aaie-ds-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.aaie-ds");
    pack(&path, 100, &[(vec![9, 9, 9], QUALITY_UNRATED)]);
    // Flip one payload byte (past the 44-byte header).
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[44] ^= 0xFF;
    std::fs::write(&path, &bytes).unwrap();
    assert!(verify(&path).is_err(), "corrupt payload must fail CRC");
}

#[test]
fn truncated_and_foreign_files_rejected() {
    let dir = std::env::temp_dir().join(format!("aaie-ds-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("raw.bin");
    // Legacy raw u32 store: no dataset magic, verify/inspect must reject it.
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(&1u32.to_le_bytes()).unwrap();
    f.write_all(&2u32.to_le_bytes()).unwrap();
    assert!(inspect(&path).is_err());
    assert!(!aaie::dataset_format::has_magic(&path));
    let _ = std::fs::remove_dir_all(&dir);
}
