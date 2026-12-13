//! TokenStore: RAM vs NVMe file homes, auto budget switch, range reads.

use aaie::token_store::{DataStoreMode, StoreBuilder, TokenStore};

fn tmpdir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("aaie-tokstore-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn ram_store_range_reads() {
    let s = TokenStore::from_vec((0..1000u32).collect());
    assert!(s.is_ram());
    assert_eq!(s.slice(10, 5).unwrap(), vec![10, 11, 12, 13, 14]);
    assert_eq!(s.to_vec().len(), 1000);
}

#[test]
fn file_store_range_reads_match_ram() {
    let dir = tmpdir("file");
    let data: Vec<u32> = (0..100_000u32).map(|i| i.wrapping_mul(2654435761) % 100000).collect();
    let mut b = StoreBuilder::new(DataStoreMode::File, 0, &dir).unwrap();
    b.push(&data[..50_000]).unwrap();
    b.push(&data[50_000..]).unwrap();
    let s = b.finish().unwrap();
    assert!(!s.is_ram());
    assert_eq!(s.len(), data.len());
    assert_eq!(s.slice(0, 100).unwrap(), data[..100]);
    assert_eq!(s.slice(99_900, 100).unwrap(), data[99_900..]);
    for start in [1usize, 12345, 50_000, 77_777] {
        assert_eq!(s.slice(start, 257).unwrap(), data[start..start + 257]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn auto_mode_small_stays_ram_big_goes_file() {
    let dir = tmpdir("auto");
    let mut b = StoreBuilder::new(DataStoreMode::Auto, 1 << 20, &dir).unwrap();
    b.push(&vec![7u32; 1000]).unwrap();
    let s = b.finish().unwrap();
    assert!(s.is_ram(), "small auto store must stay in RAM");

    let mut b = StoreBuilder::new(DataStoreMode::Auto, 1 << 20, &dir).unwrap();
    b.push(&vec![9u32; 300_000]).unwrap();
    let s = b.finish().unwrap();
    assert!(!s.is_ram(), "big auto store must go to file");
    assert_eq!(s.slice(299_999, 1).unwrap(), vec![9]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ram_mode_never_touches_disk() {
    let dir = tmpdir("rammode");
    let mut b = StoreBuilder::new(DataStoreMode::Ram, 0, &dir).unwrap();
    b.push(&[1, 2, 3]).unwrap();
    let s = b.finish().unwrap();
    assert!(s.is_ram());
    assert_eq!(s.to_vec(), vec![1, 2, 3]);
    let leftovers: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
    assert!(leftovers.is_empty(), "RAM mode wrote files");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_file_roundtrip_and_bad_size() {
    let dir = tmpdir("open");
    let path = dir.join("toks.bin");
    std::fs::write(&path, bytemuck::cast_slice(&[10u32, 20, 30][..])).unwrap();
    let s = TokenStore::open_file(path.clone()).unwrap();
    assert_eq!(s.to_vec(), vec![10, 20, 30]);
    std::fs::write(&path, b"abc").unwrap();
    assert!(TokenStore::open_file(path).is_err(), "size not multiple of 4 must error");
    let _ = std::fs::remove_dir_all(&dir);
}
