// split from src/corpus.rs; see the parent file for the module doc.
use super::*;
use super::files::{collect_files, json_text_field, resolve_format, spend_budget};
use super::parquet::{PgRowGroup, decompress, pick_leaf, read_page_header};
use super::parquet2::{decode_data_page_v1, decode_data_page_v2, decode_plain_strings, parse_footer};
use super::types::{CorpusFormat, CorpusOpts, load_corpus};
/// Callback for [`for_each_document`]: one document; return true to stop the walk.
pub trait DocSink {
    fn on_doc(&mut self, text: &str, split_value: Option<&str>) -> Result<bool, String>;
}

/// Streaming corpus walk: documents are produced one at a time, never all in RAM.
///
/// This is the path `train-text` uses for real corpora. `load_corpus` (all docs in
/// RAM) stays for tests and tiny inputs. Text is read in bounded chunks and split
/// on blank lines; JSONL is read line by line; Parquet is read page by page
/// (offset reads, file never fully loaded). `opts.max_bytes` caps the total
/// document bytes walked (used by `bpe` sampling). Returns (docs seen, bytes).
pub fn for_each_document(
    path: &Path,
    format: CorpusFormat,
    opts: &CorpusOpts,
    sink: &mut dyn DocSink,
) -> Result<(usize, usize), String> {
    let files = collect_files(path, format)?;
    let fmt = resolve_format(format, &files);
    let mut budget = opts.max_bytes;
    let mut seen = 0usize;
    let mut walked = 0usize;
    for file in &files {
        let stop = walk_file(file, fmt, opts, &mut budget, &mut seen, &mut walked, sink)?;
        if stop || budget == Some(0) {
            break;
        }
    }
    Ok((seen, walked))
}

pub(crate) fn emit(
    sink: &mut dyn DocSink,
    text: &str,
    split: Option<&str>,
    budget: &mut Option<usize>,
    seen: &mut usize,
    walked: &mut usize,
) -> Result<bool, String> {
    let t = text.trim();
    if t.is_empty() {
        return Ok(false);
    }
    if !spend_budget(budget, t.len()) {
        return Ok(true);
    }
    *seen += 1;
    *walked += t.len();
    sink.on_doc(t, split)
}

pub(crate) fn walk_file(
    path: &Path,
    format: CorpusFormat,
    opts: &CorpusOpts,
    budget: &mut Option<usize>,
    seen: &mut usize,
    walked: &mut usize,
    sink: &mut dyn DocSink,
) -> Result<bool, String> {
    match format {
        CorpusFormat::Parquet => walk_parquet(path, opts, budget, seen, walked, sink),
        CorpusFormat::Jsonl => walk_lines(path, true, budget, seen, walked, sink),
        CorpusFormat::Text | CorpusFormat::Auto => {
            walk_lines(path, false, budget, seen, walked, sink)
        }
    }
}

/// Text / JSONL streaming: bounded reads, blank-line (text) or per-line (JSONL)
/// documents. A single huge document can still grow in `pending`, capped at 64 MiB
/// pieces (byte-level BPE tolerates a split after a space).
pub(crate) fn walk_lines(
    path: &Path,
    jsonl: bool,
    budget: &mut Option<usize>,
    seen: &mut usize,
    walked: &mut usize,
    sink: &mut dyn DocSink,
) -> Result<bool, String> {
    let f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let is_gz = path.to_string_lossy().to_ascii_lowercase().ends_with(".gz");
    let mut rd: Box<dyn Read> = if is_gz {
        Box::new(flate2::read::GzDecoder::new(f))
    } else {
        Box::new(f)
    };
    let mut buf = vec![0u8; 1 << 20];
    let mut pending: Vec<u8> = Vec::new();
    loop {
        let n = rd.read(&mut buf).map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        pending.extend_from_slice(&buf[..n]);
        if jsonl {
            let mut start = 0usize;
            let mut i = 0usize;
            while i < pending.len() {
                if pending[i] == b'\n' {
                    let line = String::from_utf8_lossy(&pending[start..i]).into_owned();
                    let t = line.trim();
                    let doc = json_text_field(t).unwrap_or_else(|| t.to_string());
                    let doc = doc.trim().to_string();
                    if emit(sink, &doc, None, budget, seen, walked)? {
                        return Ok(true);
                    }
                    start = i + 1;
                }
                i += 1;
            }
            pending.drain(..start);
            while pending.len() > (64 << 20) {
                let cut = force_cut(&pending);
                let doc = String::from_utf8_lossy(&pending[..cut]).into_owned();
                pending.drain(..cut);
                if emit(sink, &doc, None, budget, seen, walked)? {
                    return Ok(true);
                }
            }
        } else {
            loop {
                match find_blank_line(&pending) {
                    Some((doc_end, rest_start)) => {
                        let doc = String::from_utf8_lossy(&pending[..doc_end]).into_owned();
                        pending.drain(..rest_start);
                        if emit(sink, &doc, None, budget, seen, walked)? {
                            return Ok(true);
                        }
                    }
                    None => break,
                }
            }
            while pending.len() > (64 << 20) {
                let cut = force_cut(&pending);
                let doc = String::from_utf8_lossy(&pending[..cut]).into_owned();
                pending.drain(..cut);
                if emit(sink, &doc, None, budget, seen, walked)? {
                    return Ok(true);
                }
            }
        }
    }
    if !pending.is_empty() {
        if jsonl {
            let line = String::from_utf8_lossy(&pending).into_owned();
            let t = line.trim();
            let doc = json_text_field(t).unwrap_or_else(|| t.to_string());
            if emit(sink, &doc, None, budget, seen, walked)? {
                return Ok(true);
            }
        } else {
            let doc = String::from_utf8_lossy(&pending).into_owned();
            if emit(sink, &doc, None, budget, seen, walked)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub(crate) fn find_blank_line(b: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0usize;
    while i + 1 < b.len() {
        if b[i] == b'\n' && b[i + 1] == b'\n' {
            return Some((i, i + 2));
        }
        if b[i] == b'\n' && i + 2 < b.len() && b[i + 1] == b'\r' && b[i + 2] == b'\n' {
            return Some((i, i + 3));
        }
        i += 1;
    }
    None
}

pub(crate) fn force_cut(b: &[u8]) -> usize {
    let cap = 64 << 20;
    let mut i = cap.min(b.len());
    while i > 1 && b[i - 1] != b' ' {
        i -= 1;
    }
    if i <= 1 { cap.min(b.len()) } else { i }
}

/// Parquet, streamed: footer and one column chunk at a time via offset reads.
/// Only one page (and its dictionary) is in RAM at once.
pub(crate) fn walk_parquet(
    path: &Path,
    opts: &CorpusOpts,
    budget: &mut Option<usize>,
    seen: &mut usize,
    walked: &mut usize,
    sink: &mut dyn DocSink,
) -> Result<bool, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let flen = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len() as usize;
    if flen < 12 {
        return Err(format!("{}: not a Parquet file (too small)", path.display()));
    }
    let tail = read_exact_at(&mut file, flen, flen - 8, 8)?;
    if &tail[4..] != b"PAR1" {
        return Err(format!("{}: not a Parquet file (missing PAR1 magic)", path.display()));
    }
    let footer_len = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
    if footer_len + 8 > flen {
        return Err(format!("{}: Parquet footer length out of range", path.display()));
    }
    let footer = read_exact_at(&mut file, flen, flen - 8 - footer_len, footer_len)?;
    let meta = parse_footer(&footer).map_err(|e| format!("{}: {e}", path.display()))?;
    let leaf_pos = pick_leaf(&meta, opts.column.as_deref())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let col = &meta.schema[meta.leaves[leaf_pos]];
    if col.ptype != 6 {
        return Err(format!(
            "{}: column '{}' is not BYTE_ARRAY (physical type {}); only string columns are supported",
            path.display(),
            col.name,
            col.ptype
        ));
    }
    let split_leaf = match &opts.val_column {
        Some(name) => Some(
            meta.leaves
                .iter()
                .position(|&si| meta.schema[si].name == *name)
                .ok_or_else(|| {
                    format!("{}: val column '{name}' not found in schema", path.display())
                })?,
        ),
        None => None,
    };
    for group in &meta.groups {
        if group.columns.len() != meta.leaves.len() {
            return Err(format!(
                "{}: row group has {} columns, schema has {} leaves",
                path.display(),
                group.columns.len(),
                meta.leaves.len()
            ));
        }
        // Split values are needed per row; buffer that one column of this group.
        let splits: Vec<Option<String>> = match split_leaf {
            Some(sp) => read_split_column(
                &mut file,
                flen,
                group,
                sp,
                meta.schema[meta.leaves[sp]].rept != 0,
            )?,
            None => Vec::new(),
        };
        let mut row = 0usize;
        let stop = read_column_stream(
            &mut file,
            flen,
            group,
            leaf_pos,
            col.rept != 0,
            &mut |text| {
                let sp = splits.get(row).cloned().flatten();
                row += 1;
                // Nulls arrive as "". Keep the old behaviour (an empty document),
                // which `emit` would drop after trimming: spend no budget for it.
                if text.is_empty() {
                    *seen += 1;
                    return sink.on_doc("", sp.as_deref());
                }
                emit(sink, text, sp.as_deref(), budget, seen, walked)
            },
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        if stop {
            return Ok(true);
        }
        if *budget == Some(0) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn read_exact_at(file: &mut fs::File, flen: usize, off: usize, len: usize) -> Result<Vec<u8>, String> {
    if off + len > flen {
        return Err(format!("read at {off} len {len} past end of file ({flen})"));
    }
    file.seek(SeekFrom::Start(off as u64))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

pub(crate) fn read_split_column(
    file: &mut fs::File,
    flen: usize,
    group: &PgRowGroup,
    leaf_pos: usize,
    nullable: bool,
) -> Result<Vec<Option<String>>, String> {
    let mut out = Vec::new();
    read_column_stream(file, flen, group, leaf_pos, nullable, &mut |t| {
        out.push(Some(t.to_string()));
        Ok(false)
    })?;
    Ok(out)
}

/// Stream one column chunk page by page; nulls arrive as empty strings.
/// Returns Ok(true) when the callback asked to stop.
pub(crate) fn read_column_stream(
    file: &mut fs::File,
    flen: usize,
    group: &PgRowGroup,
    leaf_pos: usize,
    nullable: bool,
    f: &mut dyn FnMut(&str) -> Result<bool, String>,
) -> Result<bool, String> {
    let col = &group.columns[leaf_pos];
    if col.total_compressed_size < 0 || col.data_page_offset < 0 {
        return Err("negative column offset in metadata".to_string());
    }
    let has_dict = col.dictionary_page_offset > 0;
    let mut offset = if has_dict {
        col.dictionary_page_offset
    } else {
        col.data_page_offset
    } as usize;
    let end = (col.data_page_offset + col.total_compressed_size) as usize;
    if end > flen {
        return Err(format!("column chunk ends at {end} but file is {flen} bytes"));
    }
    let mut dictionary: Vec<String> = Vec::new();
    let mut seen_vals = 0i64;
    while offset < end && seen_vals < col.num_values {
        let hdr_win = read_exact_at(file, flen, offset, (end - offset).min(8192))?;
        let page = read_page_header(&hdr_win, 0)?;
        let page_end = offset + page.header_len + page.compressed_page_size as usize;
        if page_end > flen {
            return Err("page extends past end of file".to_string());
        }
        let payload = read_exact_at(
            file,
            flen,
            offset + page.header_len,
            page.compressed_page_size as usize,
        )?;
        let body = if page.page_type == 5 && !page.is_compressed {
            payload
        } else {
            decompress(&payload, col.codec, page.uncompressed_page_size as usize)?
        };
        let values: Vec<String> = match page.page_type {
            2 => {
                dictionary = decode_plain_strings(&body)?;
                Vec::new()
            }
            0 => decode_data_page_v1(&body, &dictionary, nullable, col.num_values)?,
            5 => decode_data_page_v2(&body, &dictionary, nullable, &page)?,
            other => {
                return Err(format!(
                    "unsupported page type {other} (want DATA_PAGE, DATA_PAGE_V2 or DICTIONARY_PAGE)"
                ))
            }
        };
        seen_vals += values.len() as i64;
        for v in &values {
            if f(v.as_str())? {
                return Ok(true);
            }
        }
        offset = page_end;
    }
    Ok(false)
}

