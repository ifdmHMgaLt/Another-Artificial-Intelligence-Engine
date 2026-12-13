// split from src/corpus.rs; see the parent file for the module doc.
use super::*;
use super::parquet::{PageHeader, PgCol, PgColumnMeta, PgFileMeta, PgRowGroup, read_uvarint};
pub(crate) fn decode_plain_strings(data: &[u8]) -> Result<Vec<String>, String> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < data.len() {
        if pos + 4 > data.len() {
            return Err("plain BYTE_ARRAY: truncated length".to_string());
        }
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > data.len() {
            return Err("plain BYTE_ARRAY: truncated payload".to_string());
        }
        out.push(String::from_utf8_lossy(&data[pos..pos + len]).into_owned());
        pos += len;
    }
    Ok(out)
}

pub(crate) fn decode_data_page_v1(
    body: &[u8],
    dictionary: &[String],
    nullable: bool,
    max_values: i64,
) -> Result<Vec<String>, String> {
    let mut pos = 0usize;
    let mut null_flags: Vec<bool> = Vec::new();
    if nullable {
        let (levels, used) = read_rle_levels_prefixed(body, max_values)?;
        pos += used;
        null_flags = levels.iter().map(|&l| l == 0).collect();
    }
    let vals = if dictionary.is_empty() {
        decode_plain_strings(&body[pos..])?
    } else {
        read_bitpacked_indices(&body[pos..], defined_count(max_values, &null_flags), dictionary)?
            .into_iter()
            .map(|i| dictionary[i as usize].clone())
            .collect()
    };
    Ok(interleave_nulls(vals, &null_flags))
}

pub(crate) fn decode_data_page_v2(
    body: &[u8],
    dictionary: &[String],
    nullable: bool,
    header: &PageHeader,
) -> Result<Vec<String>, String> {
    let rep_len = header.rep_len.max(0) as usize;
    let def_len = header.def_len.max(0) as usize;
    let mut pos = rep_len;
    let mut null_flags: Vec<bool> = Vec::new();
    if nullable && def_len > 0 {
        let (levels, _) = read_rle_hybrid(&body[pos..pos + def_len], header.num_values)?;
        null_flags = levels.iter().map(|&l| l == 0).collect();
    }
    pos += def_len;
    let defined = if nullable && !null_flags.is_empty() {
        null_flags.iter().filter(|&&n| !n).count() as i64
    } else {
        header.num_values
    };
    let vals = if dictionary.is_empty() {
        let mut v = decode_plain_strings(&body[pos..])?;
        v.truncate(defined.max(0) as usize);
        v
    } else {
        read_bitpacked_indices(&body[pos..], defined, dictionary)?
            .into_iter()
            .map(|i| dictionary[i as usize].clone())
            .collect()
    };
    Ok(interleave_nulls(vals, &null_flags))
}

pub(crate) fn defined_count(total: i64, null_flags: &[bool]) -> i64 {
    if null_flags.is_empty() {
        total
    } else {
        null_flags.iter().filter(|&&n| !n).count() as i64
    }
}

pub(crate) fn interleave_nulls(vals: Vec<String>, null_flags: &[bool]) -> Vec<String> {
    if null_flags.is_empty() {
        return vals;
    }
    let mut it = vals.into_iter();
    let mut out = Vec::with_capacity(null_flags.len());
    for is_null in null_flags {
        if *is_null {
            out.push(String::new());
        } else {
            out.push(it.next().unwrap_or_default());
        }
    }
    out
}

pub(crate) fn read_rle_levels_prefixed(data: &[u8], expected: i64) -> Result<(Vec<i32>, usize), String> {
    if data.len() < 4 {
        return Err("rle levels: truncated length prefix".to_string());
    }
    let len = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
    if 4 + len > data.len() {
        return Err("rle levels: length past end".to_string());
    }
    let (levels, _) = read_rle_hybrid(&data[4..4 + len], expected)?;
    Ok((levels, 4 + len))
}

/// RLE/bit-packed hybrid for 1-bit levels.
pub(crate) fn read_rle_hybrid(data: &[u8], expected: i64) -> Result<(Vec<i32>, usize), String> {
    let mut levels: Vec<i32> = Vec::new();
    let mut pos = 0usize;
    let want = expected.max(0) as usize;
    while pos < data.len() && levels.len() < want {
        let (next, header) = read_uvarint(data, pos)?;
        pos = next;
        if header & 1 == 0 {
            let count = (header >> 1) as usize;
            if pos >= data.len() {
                return Err("rle run truncated".to_string());
            }
            let value = (data[pos] & 1) as i32;
            pos += 1;
            levels.extend(std::iter::repeat(value).take(count));
        } else {
            let total = ((header >> 1) as usize) * 8;
            let nbytes = (total + 7) / 8;
            if pos + nbytes > data.len() {
                return Err("bit-packed run truncated".to_string());
            }
            for i in 0..total {
                let bit = (data[pos + i / 8] >> (i % 8)) & 1;
                levels.push(bit as i32);
            }
            pos += nbytes;
        }
    }
    levels.truncate(want);
    Ok((levels, pos))
}

/// Dictionary indices: 1-byte bit width prefix, then RLE/bit-packed hybrid groups.
pub(crate) fn read_bitpacked_indices(data: &[u8], count: i64, _dict: &[String]) -> Result<Vec<i32>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let bit_width = data[0] as usize;
    let want = count.max(0) as usize;
    if bit_width == 0 {
        return Ok(vec![0; want]);
    }
    let mut pos = 1usize;
    let mut out: Vec<i32> = Vec::with_capacity(want);
    while pos < data.len() && out.len() < want {
        let (next, header) = read_uvarint(data, pos)?;
        pos = next;
        if header & 1 == 0 {
            let run = (header >> 1) as usize;
            let nbytes = (bit_width + 7) / 8;
            if pos + nbytes > data.len() {
                return Err("index rle run truncated".to_string());
            }
            let mut v: u64 = 0;
            for i in 0..nbytes {
                v |= (data[pos + i] as u64) << (8 * i);
            }
            pos += nbytes;
            let take = run.min(want - out.len());
            out.extend(std::iter::repeat(v as i32).take(take));
        } else {
            let total = ((header >> 1) as usize) * 8;
            let nbytes = (total * bit_width + 7) / 8;
            if pos + nbytes > data.len() {
                return Err("index bit-packed run truncated".to_string());
            }
            let packed = &data[pos..pos + nbytes];
            let mask: u64 = if bit_width >= 64 {
                u64::MAX
            } else {
                (1u64 << bit_width) - 1
            };
            for i in 0..total {
                if out.len() >= want {
                    break;
                }
                let bitpos = i * bit_width;
                let byte = bitpos / 8;
                let shift = bitpos % 8;
                let mut v: u64 = 0;
                for b in 0..8 {
                    if byte + b < packed.len() {
                        v |= (packed[byte + b] as u64) << (8 * b);
                    }
                }
                out.push(((v >> shift) & mask) as i32);
            }
            pos += nbytes;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Thrift compact protocol (subset) for the footer and page headers. Struct fields are
// visited with a callback that receives (field_id, type_nibble). Bool fields carry their
// value in the nibble (1=true, 2=false) and have no payload; every other field the
// callback must consume exactly, or skip with `skip_value(type)`.
// ---------------------------------------------------------------------------

pub(crate) struct ThriftReader<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) pos: usize,
    pub(crate) last_id: i64,
}

impl<'a> ThriftReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            last_id: 0,
        }
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn byte(&mut self) -> Result<u8, String> {
        if self.pos >= self.data.len() {
            return Err("thrift: truncated".to_string());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("thrift: truncated".to_string());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(crate) fn varint(&mut self) -> Result<u64, String> {
        let mut result: u64 = 0;
        let mut shift = 0;
        loop {
            let b = self.byte()?;
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift >= 64 {
                return Err("thrift: varint too long".to_string());
            }
        }
        Ok(result)
    }

    pub(crate) fn zigzag(&mut self) -> Result<i64, String> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32, String> {
        Ok(self.zigzag()? as i32)
    }

    pub(crate) fn read_i64(&mut self) -> Result<i64, String> {
        self.zigzag()
    }

    pub(crate) fn read_string(&mut self) -> Result<String, String> {
        let len = self.varint()? as usize;
        Ok(String::from_utf8_lossy(self.bytes(len)?).into_owned())
    }

    pub(crate) fn field_header(&mut self) -> Result<(i64, u8), String> {
        let b = self.byte()?;
        if b == 0 {
            return Ok((0, 0));
        }
        let delta = (b >> 4) as i64;
        let ttype = b & 0x0f;
        let fid = if delta == 0 {
            self.read_i32()? as i64
        } else {
            self.last_id + delta
        };
        self.last_id = fid;
        Ok((fid, ttype))
    }

    pub(crate) fn skip_value(&mut self, ttype: u8) -> Result<(), String> {
        match ttype {
            1 | 2 => {} // bool: value already in the header nibble
            3 => {
                self.byte()?;
            }
            4 => {
                self.bytes(2)?;
            }
            5 | 6 => {
                self.varint()?;
            }
            7 => {
                // double: 8 bytes, little-endian (not varint)
                self.bytes(8)?;
            }
            8 => {
                // binary: varint length + that many bytes
                let n = self.varint()? as usize;
                self.bytes(n)?;
            }
            // Thrift compact types: 1/2 bool, 3 byte, 4 i16, 5 i32, 6 i64,
            // 7 double, 8 binary, 9 list, 10 set, 11 map, 12 struct.
            9 | 10 => {
                // list / set: one header byte (size nibble + element type nibble).
                let b = self.byte()?;
                let size = (b >> 4) as usize;
                let elem = b & 0x0f;
                let n = if size == 15 {
                    self.varint()? as usize
                } else {
                    size
                };
                for _ in 0..n {
                    self.skip_value(elem)?;
                }
            }
            11 => {
                // map: varint size; when non-empty, one key/value type byte follows.
                let n = self.varint()? as usize;
                if n > 0 {
                    let kv = self.byte()?;
                    let kt = kv >> 4;
                    let vt = kv & 0x0f;
                    for _ in 0..n {
                        self.skip_value(kt)?;
                        self.skip_value(vt)?;
                    }
                }
            }
            12 => {
                // struct: nest with fresh field-id base
                let saved = self.last_id;
                self.last_id = 0;
                loop {
                    let (_fid, ft) = self.field_header()?;
                    if ft == 0 {
                        break;
                    }
                    self.skip_value(ft)?;
                }
                self.last_id = saved;
            }
            // 13..15 are not valid Thrift compact types; reaching one means the stream
            // desynced earlier. Report it instead of guessing.
            t => return Err(format!("thrift: unsupported type {t}")),
        }
        Ok(())
    }
}

/// Visit each struct field: `f(field_id, type_nibble, reader)` with the reader positioned
/// at the value. For bool fields (nibble 1/2) there is no payload to read.
pub(crate) fn read_struct<F>(rd: &mut ThriftReader, mut f: F) -> Result<(), String>
where
    F: FnMut(i64, &mut ThriftReader, u8) -> Result<(), String>,
{
    let saved = rd.last_id;
    rd.last_id = 0;
    loop {
        let (fid, ft) = rd.field_header()?;
        if ft == 0 {
            break;
        }
        let before = rd.pos();
        f(fid, rd, ft)?;
        // The callback must consume the value. If it did not (an ignored field), skip it
        // here so one unknown field cannot desync the whole struct. Bool fields (types
        // 1/2) carry their value in the header and have no payload.
        if rd.pos() == before && ft != 1 && ft != 2 {
            rd.skip_value(ft)?;
        }
    }
    rd.last_id = saved;
    Ok(())
}

/// Read a list header: (element type, count). Element struct = 12.
pub(crate) fn read_list_header(rd: &mut ThriftReader) -> Result<(u8, usize), String> {
    let b = rd.byte()?;
    let size = (b >> 4) as usize;
    let elem = b & 0x0f;
    let n = if size == 15 {
        rd.varint()? as usize
    } else {
        size
    };
    Ok((elem, n))
}

pub(crate) fn parse_footer(footer: &[u8]) -> Result<PgFileMeta, String> {
    let mut rd = ThriftReader::new(footer);
    let mut meta = PgFileMeta::default();
    read_struct(&mut rd, |id, r, _| {
        match id {
            2 => meta.schema = read_schema_list(r)?,
            4 => meta.groups = read_row_groups(r)?,
            _ => {}
        }
        Ok(())
    })?;
    meta.leaves = meta
        .schema
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, e)| e.children == 0 && e.ptype >= 0)
        .map(|(i, _)| i)
        .collect();
    if meta.leaves.is_empty() {
        // Flat schemas sometimes omit children; fall back to "every non-root element".
        meta.leaves = (1..meta.schema.len()).collect();
    }
    Ok(meta)
}

pub(crate) fn read_schema_list(rd: &mut ThriftReader) -> Result<Vec<PgCol>, String> {
    let (elem, n) = read_list_header(rd)?;
    if elem != 12 {
        return Err(format!("schema list: element type {elem}, want struct"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut col = PgCol {
            ptype: -1,
            rept: -1,
            ..Default::default()
        };
        read_struct(rd, |id, r, _| {
            // SchemaElement: 1=type, 3=repetition_type, 4=name, 5=num_children.
            match id {
                1 => col.ptype = r.read_i32()? as i64,
                3 => col.rept = r.read_i32()? as i64,
                4 => col.name = r.read_string()?,
                5 => col.children = r.read_i32()? as i64,
                _ => {}
            }
            Ok(())
        })?;
        out.push(col);
    }
    Ok(out)
}

pub(crate) fn read_row_groups(rd: &mut ThriftReader) -> Result<Vec<PgRowGroup>, String> {
    let (elem, n) = read_list_header(rd)?;
    if elem != 12 {
        return Err(format!("row group list: element type {elem}, want struct"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut group = PgRowGroup::default();
        read_struct(rd, |id, r, _| {
            // RowGroup: 1=columns, 2=total_byte_size, 3=num_rows.
            match id {
                1 => group.columns = read_column_chunks(r)?,
                3 => group.num_rows = r.read_i64()?,
                _ => {}
            }
            Ok(())
        })?;
        out.push(group);
    }
    Ok(out)
}

pub(crate) fn read_column_chunks(rd: &mut ThriftReader) -> Result<Vec<PgColumnMeta>, String> {
    let (elem, n) = read_list_header(rd)?;
    if elem != 12 {
        return Err(format!("column list: element type {elem}, want struct"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut meta = PgColumnMeta {
            dictionary_page_offset: -1,
            ..Default::default()
        };
        // ColumnChunk: field 3 = meta_data (ColumnMetaData struct).
        read_struct(rd, |id, r, _| {
            if id == 3 {
                read_struct(r, |mid, mr, _| {
                    // ColumnMetaData: 1=type, 2=encodings, 3=path, 4=codec, 5=num_values,
                    // 6=total_uncompressed_size, 7=total_compressed_size, 9=data_page_offset,
                    // 11=dictionary_page_offset.
                    match mid {
                        4 => meta.codec = mr.read_i32()? as i64,
                        5 => meta.num_values = mr.read_i64()?,
                        7 => meta.total_compressed_size = mr.read_i64()?,
                        9 => meta.data_page_offset = mr.read_i64()?,
                        11 => meta.dictionary_page_offset = mr.read_i64()?,
                        _ => {}
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        out.push(meta);
    }
    Ok(out)
}

