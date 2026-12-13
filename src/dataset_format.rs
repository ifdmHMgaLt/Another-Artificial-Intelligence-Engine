//! AADI dataset file (`.aaie-ds`, format v1): prepared tokens plus the document
//! index, so training never re-tokenizes and document boundaries survive.
//!
//! Layout (all integers little-endian):
//! ```text
//! header  44 B: magic "AAIEDS01", version u32, vocab u64, token_count u64,
//!               doc_count u64, flags u32 (bit0 = has doc index), reserved u32
//! tokens        token_count * u32 token id (same stream as the legacy raw files)
//! doc index     doc_count * 24 B: start u64, end u64, quality u8, reserved 7 B
//! footer  40 B: magic "AAIEIDX1", token_count u64, doc_count u64,
//!               index_offset u64, crc32 u32 (over token bytes + index), reserved u32
//! ```
//! Why a doc index at the end, not interleaved records: the token payload stays
//! byte-identical to the legacy raw u32 stream, so one positional read serves both
//! formats, and the index is read once at open (a few MB per million docs).
//! Why CRC32 over payload+index only: header fields are duplicated in the footer,
//! and excluding them keeps the checksum computable in one streaming pass.
//! Quality: 0..=255 per document, 128 = unrated (the value `pack-dataset` writes
//! today). It is stored now so later selection/filtering needs no format change.
//! No compression: decompression during training would spend CPU the loader
//! thread does not have; the page cache is the cache.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::token_store::TokenStore;

pub const MAGIC: &[u8; 8] = b"AAIEDS01";
pub const FOOTER_MAGIC: &[u8; 8] = b"AAIEIDX1";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: u64 = 44;
pub const FOOTER_SIZE: u64 = 40;
pub const DOC_RECORD_SIZE: u64 = 24;
pub const FLAG_HAS_DOCS: u32 = 1;
/// Quality written for documents whose source gave no quality signal.
pub const QUALITY_UNRATED: u8 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocSpan {
    pub start: u64,
    pub end: u64,
    pub quality: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DatasetInfo {
    pub vocab: u64,
    pub token_count: u64,
    pub doc_count: u64,
    pub has_docs: bool,
    pub crc32: u32,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

// CRC-32/IEEE, table generated at compile time (verify walks GB-scale files).
const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

struct Crc32(u32);
impl Crc32 {
    fn new() -> Self { Self(0xFFFF_FFFF) }
    fn update(&mut self, bytes: &[u8]) {
        let mut c = self.0;
        for &b in bytes {
            c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
        }
        self.0 = c;
    }
    fn finish(&self) -> u32 { self.0 ^ 0xFFFF_FFFF }
}

/// Streaming writer. Writes to the target path directly; the caller picks a
/// temp name and renames, so a crashed pack never leaves a plausible file.
pub struct DatasetWriter {
    out: BufWriter<File>,
    vocab: u64,
    tokens: u64,
    docs: Vec<DocSpan>,
    crc: Crc32,
}

impl DatasetWriter {
    pub fn create(path: &Path, vocab: u64) -> io::Result<Self> {
        let file = File::create(path)?;
        let mut w = Self { out: BufWriter::with_capacity(1 << 20, file), vocab, tokens: 0, docs: Vec::new(), crc: Crc32::new() };
        w.out.write_all(&[0u8; HEADER_SIZE as usize])?; // real header at finish (counts known only then)
        Ok(w)
    }

    pub fn token_count(&self) -> u64 { self.tokens }
    pub fn doc_count(&self) -> usize { self.docs.len() }

    /// Append one document's tokens. Documents must arrive in stream order and
    /// tile the payload without gaps — enforced here, cheap, once.
    pub fn push_doc(&mut self, tokens: &[u32], quality: u8) -> io::Result<()> {
        let start = self.tokens;
        // Hosts are little-endian (same assumption as token_store); write bytes explicitly anyway.
        let mut buf = vec![0u8; tokens.len() * 4];
        for (i, &t) in tokens.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
        }
        self.out.write_all(&buf)?;
        self.crc.update(&buf);
        self.tokens += tokens.len() as u64;
        self.docs.push(DocSpan { start, end: self.tokens, quality });
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<DatasetInfo> {
        let index_offset = HEADER_SIZE + self.tokens * 4;
        for d in &self.docs {
            let mut rec = [0u8; DOC_RECORD_SIZE as usize];
            rec[0..8].copy_from_slice(&d.start.to_le_bytes());
            rec[8..16].copy_from_slice(&d.end.to_le_bytes());
            rec[16] = d.quality;
            self.out.write_all(&rec)?;
            self.crc.update(&rec);
        }
        let crc = self.crc.finish();
        let mut foot = [0u8; FOOTER_SIZE as usize];
        foot[0..8].copy_from_slice(FOOTER_MAGIC);
        foot[8..16].copy_from_slice(&self.tokens.to_le_bytes());
        foot[16..24].copy_from_slice(&(self.docs.len() as u64).to_le_bytes());
        foot[24..32].copy_from_slice(&index_offset.to_le_bytes());
        foot[32..36].copy_from_slice(&crc.to_le_bytes());
        self.out.write_all(&foot)?;
        self.out.flush()?;
        // Backfill the header now that counts are final.
        let mut head = [0u8; HEADER_SIZE as usize];
        head[0..8].copy_from_slice(MAGIC);
        head[8..12].copy_from_slice(&VERSION.to_le_bytes());
        head[12..20].copy_from_slice(&self.vocab.to_le_bytes());
        head[20..28].copy_from_slice(&self.tokens.to_le_bytes());
        head[28..36].copy_from_slice(&(self.docs.len() as u64).to_le_bytes());
        head[36..40].copy_from_slice(&FLAG_HAS_DOCS.to_le_bytes());
        self.out.seek(SeekFrom::Start(0))?;
        self.out.write_all(&head)?;
        self.out.flush()?;
        Ok(DatasetInfo { vocab: self.vocab, token_count: self.tokens, doc_count: self.docs.len() as u64, has_docs: true, crc32: crc })
    }
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        // seek_read may return short reads; File::read_exact_at is unix-only, loop here.
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "dataset file truncated")); }
            done += n;
        }
    }
    #[cfg(not(any(unix, windows)))]
    { let _ = (file, buf, offset); return Err(bad("unsupported platform")); }
    Ok(())
}

struct Header { info: DatasetInfo, index_offset: u64 }

fn read_header(file: &File, path: &Path) -> io::Result<Header> {
    let size = file.metadata()?.len();
    if size < HEADER_SIZE + FOOTER_SIZE {
        return Err(bad(format!("{}: truncated dataset ({size} bytes)", path.display())));
    }
    let mut head = [0u8; HEADER_SIZE as usize];
    read_exact_at(file, &mut head, 0)?;
    if &head[0..8] != MAGIC {
        return Err(bad(format!("{}: bad magic (not an AAIE dataset)", path.display())));
    }
    let version = u32::from_le_bytes(head[8..12].try_into().unwrap());
    if version != VERSION {
        return Err(bad(format!("{}: dataset version {version}, this build reads v{VERSION}", path.display())));
    }
    let vocab = u64::from_le_bytes(head[12..20].try_into().unwrap());
    let token_count = u64::from_le_bytes(head[20..28].try_into().unwrap());
    let doc_count = u64::from_le_bytes(head[28..36].try_into().unwrap());
    let flags = u32::from_le_bytes(head[36..40].try_into().unwrap());
    let mut foot = [0u8; FOOTER_SIZE as usize];
    read_exact_at(file, &mut foot, size - FOOTER_SIZE)?;
    if &foot[0..8] != FOOTER_MAGIC {
        return Err(bad(format!("{}: bad footer magic", path.display())));
    }
    let ftok = u64::from_le_bytes(foot[8..16].try_into().unwrap());
    let fdoc = u64::from_le_bytes(foot[16..24].try_into().unwrap());
    let index_offset = u64::from_le_bytes(foot[24..32].try_into().unwrap());
    let crc = u32::from_le_bytes(foot[32..36].try_into().unwrap());
    if ftok != token_count || fdoc != doc_count {
        return Err(bad(format!("{}: header/footer counts disagree", path.display())));
    }
    if index_offset != HEADER_SIZE + token_count * 4 || size != index_offset + doc_count * DOC_RECORD_SIZE + FOOTER_SIZE {
        return Err(bad(format!("{}: file size {size} does not match header counts", path.display())));
    }
    Ok(Header { info: DatasetInfo { vocab, token_count, doc_count, has_docs: flags & FLAG_HAS_DOCS != 0, crc32: crc }, index_offset })
}

fn read_docs(file: &File, info: &DatasetInfo, index_offset: u64, path: &Path) -> io::Result<Vec<DocSpan>> {
    if info.doc_count > (1 << 31) {
        return Err(bad(format!("{}: implausible doc count {}", path.display(), info.doc_count)));
    }
    let mut bytes = vec![0u8; (info.doc_count * DOC_RECORD_SIZE) as usize];
    if !bytes.is_empty() {
        read_exact_at(file, &mut bytes, index_offset)?;
    }
    let mut docs = Vec::with_capacity(info.doc_count as usize);
    let mut expect_start = 0u64;
    for chunk in bytes.chunks_exact(DOC_RECORD_SIZE as usize) {
        let start = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let end = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        if start != expect_start || end < start || end > info.token_count {
            return Err(bad(format!("{}: doc index gap/overlap at token {start} (expected {expect_start})", path.display())));
        }
        docs.push(DocSpan { start, end, quality: chunk[16] });
        expect_start = end;
    }
    Ok(docs)
}

/// Cheap open: header/footer agreement + doc-index validation. No payload read.
pub fn inspect(path: &Path) -> io::Result<(DatasetInfo, Vec<DocSpan>)> {
    let file = File::open(path)?;
    let h = read_header(&file, path)?;
    let docs = read_docs(&file, &h.info, h.index_offset, path)?;
    Ok((h.info, docs))
}

/// Full check: structure plus CRC32 over tokens + index. Walks the whole file.
pub fn verify(path: &Path) -> io::Result<DatasetInfo> {
    let (info, _docs) = inspect(path)?;
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(HEADER_SIZE))?;
    let payload = info.token_count * 4 + info.doc_count * DOC_RECORD_SIZE;
    let mut crc = Crc32::new();
    let mut left = payload;
    let mut buf = vec![0u8; 1 << 20];
    while left > 0 {
        let want = buf.len().min(left as usize);
        file.read_exact(&mut buf[..want])?;
        crc.update(&buf[..want]);
        left -= want as u64;
    }
    if crc.finish() != info.crc32 {
        return Err(bad(format!("{}: CRC mismatch (file corrupt or truncated)", path.display())));
    }
    Ok(info)
}

/// Open for training: a token store positioned at the payload plus the doc index.
/// `expect_vocab`, when set, rejects a dataset tokenized with another vocabulary —
/// training on mismatched ids would be silent garbage, so it is a hard error.
pub fn open(path: &Path, expect_vocab: Option<u64>) -> io::Result<(TokenStore, Vec<DocSpan>, DatasetInfo)> {
    let (info, docs) = inspect(path)?;
    if let Some(v) = expect_vocab {
        if v != info.vocab {
            return Err(bad(format!("{}: dataset vocab {v2} != vocab file {v}", path.display(), v2 = info.vocab)));
        }
    }
    let store = TokenStore::open_file_at(PathBuf::from(path), HEADER_SIZE, info.token_count as usize)?;
    Ok((store, docs, info))
}

/// True when the file starts with the dataset magic (vs a legacy raw token file).
pub fn has_magic(path: &Path) -> bool {
    let mut f = match File::open(path) { Ok(f) => f, Err(_) => return false };
    let mut m = [0u8; 8];
    f.read_exact(&mut m).is_ok() && &m == MAGIC
}
