// split from src/corpus.rs; see the parent file for the module doc.
use super::*;
use super::types::{CorpusFormat};
pub(crate) fn collect_files(path: &Path, format: CorpusFormat) -> Result<Vec<PathBuf>, String> {
    if path.is_dir() {
        let mut files: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file())
            .filter(|p| {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                match format {
                    CorpusFormat::Parquet => name.ends_with(".parquet"),
                    CorpusFormat::Jsonl => name.ends_with(".jsonl") || name.ends_with(".ndjson"),
                    CorpusFormat::Text => {
                        name.ends_with(".txt") || name.ends_with(".md") || name.ends_with(".txt.gz")
                    }
                    CorpusFormat::Auto => {
                        name.ends_with(".parquet")
                            || name.ends_with(".txt")
                            || name.ends_with(".md")
                            || name.ends_with(".jsonl")
                            || name.ends_with(".ndjson")
                            || name.ends_with(".txt.gz")
                    }
                }
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!(
                "{}: no corpus files found inside (looked for *.parquet / *.txt / *.jsonl)",
                path.display()
            ));
        }
        return Ok(files);
    }
    if !path.exists() {
        return Err(format!("{}: no such file", path.display()));
    }
    Ok(vec![path.to_path_buf()])
}

pub(crate) fn resolve_format(format: CorpusFormat, files: &[PathBuf]) -> CorpusFormat {
    match format {
        CorpusFormat::Auto => files
            .first()
            .map(|p| format_for_path(p))
            .unwrap_or(CorpusFormat::Text),
        other => other,
    }
}

pub(crate) fn format_for_path(path: &Path) -> CorpusFormat {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let stem = name.strip_suffix(".gz").unwrap_or(&name);
    if stem.ends_with(".parquet") || stem.ends_with(".pq") {
        CorpusFormat::Parquet
    } else if stem.ends_with(".jsonl") || stem.ends_with(".ndjson") || stem.ends_with(".json") {
        CorpusFormat::Jsonl
    } else {
        CorpusFormat::Text
    }
}

pub(crate) fn spend_budget(budget: &mut Option<usize>, n: usize) -> bool {
    match budget {
        None => true,
        Some(b) => {
            if *b == 0 {
                return false;
            }
            *b = b.saturating_sub(n);
            true
        }
    }
}

/// First string value of a `"text"` / `"content"` / `"body"` field, JSON escapes resolved.
pub(crate) fn json_text_field(line: &str) -> Option<String> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            for key in ["text", "content", "body"] {
                let pat = format!("\"{key}\"");
                if line[i..].starts_with(&pat) {
                    let mut j = i + pat.len();
                    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        j += 1;
                        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b'"' {
                            return json_string_value(&line[j..]);
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

pub(crate) fn json_string_value(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    let _ = chars.next(); // opening quote
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'u' => {
                    let mut cp: u32 = 0;
                    for _ in 0..4 {
                        cp = cp * 16 + chars.next()?.to_digit(16)?;
                    }
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Parquet reader (subset). File: "PAR1" + column chunks + Thrift-compact footer +
// footer_len (u32 LE) + "PAR1". We parse just enough of the footer to locate the
// chosen string column's pages, then decode plain/dictionary pages.
// ---------------------------------------------------------------------------

