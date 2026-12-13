//! Observability — making the black box *less* black (AGENTS.md §8).
//!
//! What this module does, and nothing more:
//!
//! * **§8.1 state logging** — [`stats`] summarises a tensor (mean/std/absmax/L2/zero count) and
//!   [`Recorder`] writes one JSON object per line, per layer, per step.
//! * **§8.2 input attribution** — [`occlusion_attribution`] measures how much each input token
//!   matters by substituting it and re-evaluating a caller-supplied loss.
//! * **§8.3 weight inspection** — [`ternary_histogram_row`] and [`ternary_html_report`] render the
//!   `{-1,0,+1}` distribution per layer.
//!
//! It does **not** claim to explain the network. See `context/INTERPRETABILITY.md` for what these
//! numbers have and have not shown.

use std::io::{self, Write};

use crate::tensor::Tensor;
use crate::ternary::TernaryWeights;

/// Summary statistics of a flat buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub len: usize,
    pub mean: f32,
    pub std: f32,
    pub absmax: f32,
    pub l2: f32,
    pub zeros: usize,
    /// NaN or ±inf entries — a bad sign, always logged explicitly.
    pub non_finite: usize,
}

impl Stats {
    pub fn finite(&self) -> bool {
        self.non_finite == 0
    }
}

/// Compute [`Stats`] for a slice. Never panics on empty input.
pub fn stats(x: &[f32]) -> Stats {
    let len = x.len();
    if len == 0 {
        return Stats::default();
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut absmax = 0.0f32;
    let mut l2 = 0.0f64;
    let mut zeros = 0usize;
    let mut non_finite = 0usize;
    for &v in x {
        if !v.is_finite() {
            non_finite += 1;
            continue;
        }
        if v == 0.0 {
            zeros += 1;
        }
        sum += v as f64;
        sum_sq += (v as f64) * (v as f64);
        l2 += (v as f64) * (v as f64);
        if v.abs() > absmax {
            absmax = v.abs();
        }
    }
    let n = len as f64;
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    Stats {
        len,
        mean: mean as f32,
        std: var.sqrt() as f32,
        absmax,
        l2: l2.sqrt() as f32,
        zeros,
        non_finite,
    }
}

/// Escape a string for JSON (hand-rolled: no serde dependency).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn num(v: f32) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

/// One JSON line describing a tensor.
///
/// If any value was non-finite, the derived statistics are written as `null` rather than as an
/// average over the surviving values: a layer that produced NaNs must never look healthy.
pub fn stats_json(step: usize, section: &str, name: &str, st: &Stats) -> String {
    let (mean, std, absmax, l2) = if st.finite() {
        (
            num(st.mean),
            num(st.std),
            num(st.absmax),
            num(st.l2),
        )
    } else {
        (
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
        )
    };
    format!(
        "{{\"step\":{step},\"section\":\"{}\",\"name\":\"{}\",\"kind\":\"activation\",\"len\":{},\"mean\":{mean},\"std\":{std},\"absmax\":{absmax},\"l2\":{l2},\"zeros\":{},\"non_finite\":{}}}",
        json_escape(section),
        json_escape(name),
        st.len,
        st.zeros,
        st.non_finite
    )
}

/// One JSON line describing a ternary weight matrix.
pub fn ternary_json(step: usize, section: &str, name: &str, w: &TernaryWeights) -> String {
    let counts = w.counts();
    let total = (w.rows * w.cols).max(1) as f32;
    format!(
        "{{\"step\":{step},\"section\":\"{}\",\"name\":\"{}\",\"kind\":\"ternary\",\"rows\":{},\"cols\":{},\"neg\":{},\"zero\":{},\"pos\":{},\"zero_frac\":{},\"absmean_scale\":{},\"packed_bytes\":{}}}",
        json_escape(section),
        json_escape(name),
        w.rows,
        w.cols,
        counts[0],
        counts[1],
        counts[2],
        num(counts[1] as f32 / total),
        num(w.scale),
        w.packed_bytes()
    )
}

/// Write-one-line-per-observation recorder (JSON lines, append-friendly).
pub struct Recorder<W: Write> {
    out: W,
    step: usize,
    lines: usize,
}

impl<W: Write> Recorder<W> {
    pub fn new(out: W) -> Self {
        Self {
            out,
            step: 0,
            lines: 0,
        }
    }

    pub fn set_step(&mut self, step: usize) {
        self.step = step;
    }

    pub fn step(&self) -> usize {
        self.step
    }

    pub fn lines_written(&self) -> usize {
        self.lines
    }

    pub fn record(&mut self, section: &str, name: &str, t: &Tensor) -> io::Result<()> {
        let line = stats_json(self.step, section, name, &stats(&t.data));
        self.write_line(&line)
    }

    pub fn record_slice(&mut self, section: &str, name: &str, data: &[f32]) -> io::Result<()> {
        let line = stats_json(self.step, section, name, &stats(data));
        self.write_line(&line)
    }

    pub fn record_ternary(
        &mut self,
        section: &str,
        name: &str,
        w: &TernaryWeights,
    ) -> io::Result<()> {
        let line = ternary_json(self.step, section, name, w);
        self.write_line(&line)
    }

    fn write_line(&mut self, line: &str) -> io::Result<()> {
        writeln!(self.out, "{line}")?;
        self.lines += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }

    pub fn into_inner(self) -> W {
        self.out
    }
}

/// Occlusion attribution: the loss increase when each token is replaced by `mask_token`.
///
/// Positive values mean "this token helped"; near-zero means the model did not use it. This is a
/// coarse tool — it says *where to look*, not *why* (AGENTS.md §8.2).
pub fn occlusion_attribution(
    ids: &[usize],
    mask_token: usize,
    loss_fn: &mut dyn FnMut(&[usize]) -> f32,
) -> Vec<f32> {
    let baseline = loss_fn(ids);
    let mut out = Vec::with_capacity(ids.len());
    let mut probe = ids.to_vec();
    for i in 0..ids.len() {
        let original = probe[i];
        probe[i] = mask_token;
        out.push(loss_fn(&probe) - baseline);
        probe[i] = original;
    }
    out
}

/// One row of the ternary report: layer name plus `[-1, 0, +1]` counts.
pub fn ternary_histogram_row(name: &str, w: &TernaryWeights) -> (String, [usize; 3]) {
    (name.to_string(), w.counts())
}

/// Minimal HTML report of the ternary weight distribution, layer by layer.
pub fn ternary_html_report(rows: &[(String, [usize; 3])]) -> String {
    let mut html = String::from(
        "<!doctype html><meta charset=\"utf-8\"><title>AAIE ternary weights</title>\
<style>body{font-family:system-ui,sans-serif;margin:2rem;background:#111;color:#eee}\
table{border-collapse:collapse}td,th{padding:.35rem .7rem;border-bottom:1px solid #333}\
.bar{display:inline-block;height:.8rem}</style>\
<h1>AAIE — ternary weight distribution</h1>\
<table><tr><th>layer</th><th>-1</th><th>0</th><th>+1</th><th>zero&nbsp;frac</th><th>shape</th></tr>\n",
    );
    for (name, counts) in rows {
        let total = (counts[0] + counts[1] + counts[2]).max(1) as f32;
        let frac = counts[1] as f32 / total;
        html.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.3}</td><td>\
<span class=\"bar\" style=\"width:{}px;background:#c33\"></span>\
<span class=\"bar\" style=\"width:{}px;background:#666\"></span>\
<span class=\"bar\" style=\"width:{}px;background:#3c6\"></span></td></tr>\n",
            name,
            counts[0],
            counts[1],
            counts[2],
            frac,
            (counts[0] as f32 / total * 120.0) as usize,
            (counts[1] as f32 / total * 120.0) as usize,
            (counts[2] as f32 / total * 120.0) as usize,
        ));
    }
    html.push_str("</table>\n");
    html
}

/// Encode a loss history as JSON lines (one `{"step":..,"loss":..}` per step).
pub fn loss_history_jsonl(losses: &[f32]) -> String {
    let mut out = String::new();
    for (i, &l) in losses.iter().enumerate() {
        out.push_str(&format!("{{\"step\":{i},\"loss\":{}}}\n", num(l)));
    }
    out
}
