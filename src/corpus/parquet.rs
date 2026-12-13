// split from src/corpus.rs; see the parent file for the module doc.
use super::*;
use super::parquet2::{ThriftReader, read_struct};
#[derive(Clone, Debug, Default)]
pub(crate) struct PgCol {
    pub(crate) name: String,
    pub(crate) ptype: i64, // -1 when absent (root). BYTE_ARRAY = 6.
    pub(crate) rept: i64,  // -1 absent. REQUIRED=0, OPTIONAL=1, REPEATED=2.
    pub(crate) children: i64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PgColumnMeta {
    pub(crate) codec: i64,
    pub(crate) num_values: i64,
    pub(crate) total_compressed_size: i64,
    pub(crate) data_page_offset: i64,
    pub(crate) dictionary_page_offset: i64, // -1 when absent
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PgRowGroup {
    pub(crate) columns: Vec<PgColumnMeta>,
    pub(crate) num_rows: i64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PgFileMeta {
    pub(crate) schema: Vec<PgCol>,
    pub(crate) leaves: Vec<usize>,
    pub(crate) groups: Vec<PgRowGroup>,
}

pub(crate) fn pick_leaf(meta: &PgFileMeta, wanted: Option<&str>) -> Result<usize, String> {
    let names: Vec<&str> = meta
        .leaves
        .iter()
        .map(|&si| meta.schema[si].name.as_str())
        .collect();
    if let Some(w) = wanted {
        return names
            .iter()
            .position(|&n| n == w)
            .ok_or_else(|| format!("column '{w}' not found (columns: {})", names.join(", ")));
    }
    if let Some(p) = names.iter().position(|&n| n == "text") {
        return Ok(p);
    }
    for (p, &si) in meta.leaves.iter().enumerate() {
        if meta.schema[si].ptype == 6 {
            return Ok(p);
        }
    }
    Err(format!(
        "no BYTE_ARRAY column found (columns: {})",
        names.join(", ")
    ))
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PageHeader {
    pub(crate) page_type: i64,
    pub(crate) uncompressed_page_size: i64,
    pub(crate) compressed_page_size: i64,
    pub(crate) header_len: usize,
    pub(crate) num_values: i64,
    pub(crate) num_nulls: i64,
    pub(crate) def_len: i32,
    pub(crate) rep_len: i32,
    pub(crate) is_compressed: bool,
}

pub(crate) fn read_page_header(bytes: &[u8], offset: usize) -> Result<PageHeader, String> {
    let mut rd = ThriftReader::new(&bytes[offset..]);
    let mut h = PageHeader {
        is_compressed: true,
        ..Default::default()
    };
    read_struct(&mut rd, |id, tr, ty| {
        // Bool fields carry the value in the header type nibble: 1=true, 2=false.
        match id {
            1 => h.page_type = tr.read_i64()?,
            2 => h.uncompressed_page_size = tr.read_i64()?,
            3 => h.compressed_page_size = tr.read_i64()?,
            // PageHeader 5 = DataPageHeader (v1): 1 num_values, 2 num_nulls, others skipped.
            5 => read_struct(tr, |sid, sr, _| {
                match sid {
                    1 => h.num_values = sr.read_i64()?,
                    2 => h.num_nulls = sr.read_i64()?,
                    _ => {}
                }
                Ok(())
            })?,
            // PageHeader 8 = DataPageHeaderV2: 1 num_values, 2 num_nulls, 3 num_rows,
            // 4 encoding, 5 def_len, 6 rep_len, 7 is_compressed (bool in the type nibble).
            8 => read_struct(tr, |sid, sr, sty| {
                match sid {
                    1 => h.num_values = sr.read_i64()?,
                    2 => h.num_nulls = sr.read_i64()?,
                    5 => h.def_len = sr.read_i32()?,
                    6 => h.rep_len = sr.read_i32()?,
                    7 => h.is_compressed = sty == 1,
                    _ => {}
                }
                Ok(())
            })?,
            _ => {}
        }
        let _ = ty;
        Ok(())
    })?;
    h.header_len = rd.pos();
    Ok(h)
}

pub(crate) fn decompress(data: &[u8], codec: i64, expected: usize) -> Result<Vec<u8>, String> {
    match codec {
        0 => Ok(data.to_vec()),
        1 => snappy_decompress(data, expected),
        2 => {
            let mut dec = flate2::read::GzDecoder::new(data);
            let mut out = Vec::with_capacity(expected);
            dec.read_to_end(&mut out)
                .map_err(|e| format!("parquet gzip page: {e}"))?;
            Ok(out)
        }
        3 => lz4_raw_decompress(data, expected),
        _ => Err(format!(
            "unsupported Parquet compression codec {codec} (supported: UNCOMPRESSED, SNAPPY, GZIP, LZ4_RAW)"
        )),
    }
}

pub(crate) fn snappy_decompress(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let (mut pos, _declared) = read_uvarint(data, 0)?;
    let mut out: Vec<u8> = Vec::with_capacity(expected.max(64));
    while pos < data.len() {
        let tag = data[pos];
        pos += 1;
        match tag & 0x03 {
            0 => {
                let mut len = (tag >> 2) as usize;
                if len >= 60 {
                    let nbytes = len - 59;
                    if pos + nbytes > data.len() {
                        return Err("snappy: literal length truncated".to_string());
                    }
                    len = 0;
                    for i in 0..nbytes {
                        len |= (data[pos + i] as usize) << (8 * i);
                    }
                    pos += nbytes;
                }
                len += 1;
                if pos + len > data.len() {
                    return Err("snappy: literal past end".to_string());
                }
                out.extend_from_slice(&data[pos..pos + len]);
                pos += len;
            }
            1 => {
                let len = 4 + ((tag >> 2) & 0x7) as usize;
                if pos >= data.len() {
                    return Err("snappy: copy-1 truncated".to_string());
                }
                let off = (((tag >> 5) as usize) << 8) | data[pos] as usize;
                pos += 1;
                snappy_copy(&mut out, off, len)?;
            }
            2 => {
                let len = 1 + (tag >> 2) as usize;
                if pos + 2 > data.len() {
                    return Err("snappy: copy-2 truncated".to_string());
                }
                let off = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
                pos += 2;
                snappy_copy(&mut out, off, len)?;
            }
            _ => {
                let len = 1 + (tag >> 2) as usize;
                if pos + 4 > data.len() {
                    return Err("snappy: copy-4 truncated".to_string());
                }
                let off = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                snappy_copy(&mut out, off, len)?;
            }
        }
    }
    Ok(out)
}

pub(crate) fn snappy_copy(out: &mut Vec<u8>, off: usize, len: usize) -> Result<(), String> {
    if off == 0 || off > out.len() {
        return Err(format!("snappy: bad copy offset {off}"));
    }
    let start = out.len() - off;
    for i in 0..len {
        let b = out[start + i];
        out.push(b);
    }
    Ok(())
}

pub(crate) fn read_uvarint(data: &[u8], mut pos: usize) -> Result<(usize, u64), String> {
    let mut result: u64 = 0;
    let mut shift = 0;
    loop {
        if pos >= data.len() {
            return Err("varint truncated".to_string());
        }
        let b = data[pos];
        pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err("varint too long".to_string());
        }
    }
    Ok((pos, result))
}

pub(crate) fn lz4_raw_decompress(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(expected.max(64));
    let mut pos = 0usize;
    while pos < data.len() {
        let token = data[pos];
        pos += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if pos >= data.len() {
                    return Err("lz4: literal length truncated".to_string());
                }
                let b = data[pos];
                pos += 1;
                lit_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        if pos + lit_len > data.len() {
            return Err("lz4: literals past end".to_string());
        }
        out.extend_from_slice(&data[pos..pos + lit_len]);
        pos += lit_len;
        if pos >= data.len() {
            break;
        }
        if pos + 2 > data.len() {
            return Err("lz4: match offset truncated".to_string());
        }
        let off = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if off == 0 || off > out.len() {
            return Err(format!("lz4: bad match offset {off}"));
        }
        let mut match_len = (token & 0x0f) as usize + 4;
        if (token & 0x0f) == 15 {
            loop {
                if pos >= data.len() {
                    return Err("lz4: match length truncated".to_string());
                }
                let b = data[pos];
                pos += 1;
                match_len += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        let start = out.len() - off;
        for i in 0..match_len {
            let b = out[start + i];
            out.push(b);
        }
    }
    Ok(out)
}

