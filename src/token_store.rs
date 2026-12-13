//! Token storage that does not force the whole dataset into RAM.
//!
//! A corpus is first encoded into a flat `u32` token stream. That stream is large:
//! 4 bytes per token. A 50 GB text corpus becomes tens of billions of tokens, i.e.
//! well over 100 GB as `u32` — and even a 5 GB corpus does not fit next to the model
//! in a 16 GB machine. So the store picks a home for the stream automatically:
//!
//! * small stream (fits the RAM budget): kept as `Vec<u32>` in RAM, fastest;
//! * large stream: kept in a plain file on the NVMe disk (`u32` little-endian),
//!   and every read touches only the window that one batch row needs.
//!
//! The file is written once during encoding (streaming, bounded buffers), then read
//! back with positioned reads (`read_at` / `seek_read`) from the loader worker
//! thread. Only one batch is ever materialised in RAM at a time, and the GPU gets
//! only that batch's ids per step, as before — the dataset itself never lives on
//! the card, which would waste VRAM and buy nothing for random-window sampling.
//!
//! The budget is automatic by default: `AAIE_DATA_RAM_MB` (or `--data-ram-mb`)
//! megabytes of tokens may stay in RAM; anything bigger goes to disk. Forced modes
//! exist for experiments (`--data-store ram|file|auto`).

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

/// Where the token stream lives. `Auto` (the default) means: RAM while it fits the
/// budget, file past it — decided from the final size, after encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DataStoreMode {
    #[default]
    Auto,
    Ram,
    File,
}

impl DataStoreMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ram" | "memory" => Ok(Self::Ram),
            "file" | "disk" | "nvme" => Ok(Self::File),
            other => Err(format!(
                "unknown data store '{other}' (want auto, ram or file)"
            )),
        }
    }
}

/// Default RAM budget for the token stream when nothing overrides it: 2 GiB.
/// The model, optimiser state and activations also live in RAM; the token stream
/// must not starve them. Env `AAIE_DATA_RAM_MB` overrides; the CLI flag wins last.
pub const DEFAULT_RAM_BUDGET_MB: usize = 2048;

pub fn ram_budget_bytes(cli_mb: Option<usize>) -> usize {
    if let Some(mb) = cli_mb {
        return mb << 20;
    }
    if let Ok(v) = std::env::var("AAIE_DATA_RAM_MB") {
        if let Ok(mb) = v.trim().parse::<usize>() {
            return mb << 20;
        }
    }
    DEFAULT_RAM_BUDGET_MB << 20
}

enum Inner {
    Ram(Vec<u32>),
    // `offset` is the byte position of token 0 in the file: 0 for legacy raw
    // stores, HEADER_SIZE for `.aaie-ds` datasets whose tokens follow a header.
    File { path: PathBuf, len: usize, file: File, offset: u64 },
}

/// The token stream. Cheap to clone (one `Arc`); reads fetch only the asked range.
#[derive(Clone)]
pub struct TokenStore {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for TokenStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &*self.inner {
            Inner::Ram(v) => write!(f, "TokenStore::Ram({} tokens)", v.len()),
            Inner::File { path, len, .. } => {
                write!(f, "TokenStore::File({} tokens @ {})", len, path.display())
            }
        }
    }
}

impl TokenStore {
    pub fn len(&self) -> usize {
        match &*self.inner {
            Inner::Ram(v) => v.len(),
            Inner::File { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_ram(&self) -> bool {
        matches!(&*self.inner, Inner::Ram(_))
    }

    /// Backing file, when the stream lives on disk.
    pub fn path(&self) -> Option<&Path> {
        match &*self.inner {
            Inner::Ram(_) => None,
            Inner::File { path, .. } => Some(path),
        }
    }

    /// Bytes the stream occupies (RAM or disk).
    pub fn bytes(&self) -> usize {
        self.len() * 4
    }

    /// Human label for logs: `ram` or `file <path>`.
    pub fn describe(&self) -> String {
        match self.path() {
            None => "ram".to_string(),
            Some(p) => format!("file {}", p.display()),
        }
    }

    pub fn from_vec(tokens: Vec<u32>) -> Self {
        Self { inner: Arc::new(Inner::Ram(tokens)) }
    }

        /// Open an existing token file written by [`StoreBuilder`] (u32 little-endian).
    pub fn open_file(path: PathBuf) -> io::Result<Self> {
        Self::open_file_at(path, 0, usize::MAX)
    }

    /// Open a token payload starting `byte_offset` into a file (dataset format),
    /// with `max_tokens` bounding the readable stream past that point.
    pub fn open_file_at(path: PathBuf, byte_offset: u64, max_tokens: usize) -> io::Result<Self> {
        let meta = std::fs::metadata(&path)?;
        if meta.len() < byte_offset {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: token file size {} is before offset {byte_offset}", path.display(), meta.len()),
            ));
        }
        let avail = (meta.len() - byte_offset) as usize;
        if avail % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: token file payload size {avail} is not a multiple of 4", path.display()),
            ));
        }
        let file = File::open(&path)?;
        Ok(Self { inner: Arc::new(Inner::File { path, len: (avail / 4).min(max_tokens), file, offset: byte_offset }) })
    }

    /// Read `buf.len()` tokens starting at `start` into `buf`.
    pub fn read_range(&self, start: usize, buf: &mut [u32]) -> io::Result<()> {
        match &*self.inner {
            Inner::Ram(v) => {
                buf.copy_from_slice(&v[start..start + buf.len()]);
                Ok(())
            }
            Inner::File { file, len, offset, .. } => {
                if start + buf.len() > *len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("read_range {start}..{} past end {len}", start + buf.len()),
                    ));
                }
                let bytes: &mut [u8] = bytemuck::cast_slice_mut(buf);
                let mut done = 0usize;
                #[cfg(unix)]
                while done < bytes.len() {
                    let n = file.read_at(bytes, (*offset + start as u64 * 4 + done as u64))?;
                    if n == 0 {
                        break;
                    }
                    done += n;
                }
                #[cfg(windows)]
                while done < bytes.len() {
                    let n = file.seek_read(&mut bytes[done..], (*offset + start as u64 * 4 + done as u64))?;
                    if n == 0 {
                        break;
                    }
                    done += n;
                }
                if done < bytes.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short token read"));
                }
                // File is little-endian u32; both supported hosts are little-endian, and the
                // tokens were written by this same machine. On a big-endian host this would
                // need a byte-swap pass — there is none in the target list.
                Ok(())
            }
        }
    }

    /// One range as an owned vec (allocates only the range).
    pub fn slice(&self, start: usize, len: usize) -> io::Result<Vec<u32>> {
        let mut out = vec![0u32; len];
        self.read_range(start, &mut out)?;
        Ok(out)
    }

    /// The whole stream as a vec. Only sane for RAM stores / small files (tests).
    pub fn to_vec(&self) -> Vec<u32> {
        match &*self.inner {
            Inner::Ram(v) => v.clone(),
            Inner::File { len, .. } => self.slice(0, *len).expect("token store read failed"),
        }
    }
}

enum Target {
    Ram(Vec<u32>),
    File { path: PathBuf, writer: BufWriter<File>, pending: Vec<u32> },
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_token_path(dir: &Path) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("aaie-tokens-{}-{}.bin", std::process::id(), n))
}

/// Streaming writer for one token stream. RAM mode accumulates a `Vec`; file and
/// auto modes stream through a fixed buffer to disk, so encoding a corpus of any
/// size never holds more than the buffer in memory.
pub struct StoreBuilder {
    target: Target,
    mode: DataStoreMode,
    budget: usize,
    len: usize,
}

impl StoreBuilder {
    pub fn new(mode: DataStoreMode, budget: usize, dir: &Path) ->
 io::Result<Self> {
        match mode {
            DataStoreMode::Ram => Ok(Self {
                target: Target::Ram(Vec::new()),
                mode,
                budget,
                len: 0,
            }),
            DataStoreMode::Auto | DataStoreMode::File => {
                std::fs::create_dir_all(dir)?;
                let path = temp_token_path(dir);
                let file = File::create(&path)?;
                Ok(Self {
                    target: Target::File {
                        path,
                        writer: BufWriter::with_capacity(1 << 20, file),
                        pending: Vec::new(),
                    },
                    mode,
                    budget,
                    len: 0,
                })
            }
        }
    }

    pub fn push(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.len += tokens.len();
        match &mut self.target {
            Target::Ram(v) => v.extend_from_slice(tokens),
            Target::File { writer, pending, .. } => {
                pending.extend_from_slice(tokens);
                if pending.len() >= (1 << 20) {
                    let bytes: &[u8] = bytemuck::cast_slice(pending);
                    writer.write_all(bytes)?;
                    pending.clear();
                }
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Flush and finish. In auto mode a stream that fits the budget is pulled
    /// into RAM and the temp file removed; a bigger one stays on disk.
    ///
    /// The auto-pull reads the file back with `fs::read` and a chunk-by-chunk
    /// LE decode — correct, but it walks up to the budget (2 GiB) a second time
    /// for nothing. When the stream fits the RAM budget, collect the tokens
    /// that were streamed into the file buffer directly: `pending` already
    /// holds the tail, and the file holds exactly the flushed `pending` copies
    /// in order, so the in-memory prefix is `file_bytes[..len - pending.len()]`
    /// read once into a properly aligned Vec — one pass, no temp decode vec.
    /// The file is deleted because the RAM store owns the tokens now.
    pub fn finish(mut self) -> io::Result<TokenStore> {
        // Take the file target out so the writer drops (closes) before reopen.
        let (path, mut writer, mut pending) = match std::mem::replace(
            &mut self.target,
            Target::Ram(Vec::new()),
        ) {
            Target::Ram(v) => return Ok(TokenStore::from_vec(v)),
            Target::File { path, writer, pending } => (path, writer, pending),
        };
        if !pending.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&pending[..]);
            writer.write_all(bytes)?;
            pending.clear();
        }
        writer.flush()?;
        drop(writer);
        if self.mode == DataStoreMode::Auto && self.len * 4 <= self.budget && self.len > 0 {
            // Streamed prefix is on disk; the RAM tokens are the file contents.
            // Read them into an aligned Vec<u32> (no fs::read + decode pass).
            let mut tokens = vec![0u32; self.len];
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut tokens);
            let mut f = std::fs::File::open(&path)?;
            let mut done = 0usize;
            while done < bytes.len() {
                let n = f.read(bytes.get_mut(done..).expect("read bounds"))?;
                if n == 0 { break; }
                done += n;
            }
            let _ = std::fs::remove_file(&path);
            return Ok(TokenStore::from_vec(tokens));
        }
        TokenStore::open_file(path)
    }
}

impl Drop for StoreBuilder {
    fn drop(&mut self) {
        // Clean up an unfinished temp file (finished ones are owned by TokenStore).
        if let Target::File { path, .. } = &self.target {
            if self.len == 0 {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}
