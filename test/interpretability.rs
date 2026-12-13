//! Observability tools (AGENTS.md §8): state logging, input attribution, weight visualisation.
//!
//! These tests prove the *instruments* work. They are not a claim that the network is understood.

use aaie::model::{Config, MiniModel};
use aaie::nn::loss::cross_entropy;
use aaie::nn::Module;
use aaie::observe::{
    json_escape, loss_history_jsonl, occlusion_attribution, stats, stats_json, ternary_html_report,
    ternary_json, Recorder,
};
use aaie::rng::Rng;
use aaie::tensor::Tensor;
use aaie::ternary::TernaryWeights;

#[test]
fn stats_on_empty_and_zero_input_is_safe() {
    let empty = stats(&[]);
    assert_eq!(empty.len, 0);
    assert_eq!(empty.mean, 0.0);

    let zeros = stats(&[0.0; 64]);
    assert_eq!(zeros.zeros, 64);
    assert_eq!(zeros.absmax, 0.0);
    assert!(zeros.finite());
}

#[test]
fn stats_detects_non_finite_values() {
    let s = stats(&[1.0, f32::NAN, f32::INFINITY, -2.0]);
    assert_eq!(s.non_finite, 2);
    assert!(!s.finite());
}

#[test]
fn stats_are_correct_on_a_known_vector() {
    let s = stats(&[1.0, -1.0, 2.0, -2.0]);
    assert_eq!(s.len, 4);
    assert!((s.mean - 0.0).abs() < 1e-6);
    assert!((s.absmax - 2.0).abs() < 1e-6);
    assert!((s.l2 - (10.0f32).sqrt()).abs() < 1e-5);
    assert!((s.std - (2.5f32).sqrt()).abs() < 1e-5);
}

#[test]
fn json_escaping_handles_quotes_and_newlines() {
    assert_eq!(json_escape("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    let line = stats_json(3, "block\"0", "x_in", &stats(&[1.0, 2.0]));
    assert!(line.starts_with('{') && line.ends_with('}'));
    // Count only *unescaped* quotes: every JSON string delimiter must be unescaped.
    let mut unescaped = 0usize;
    let bytes = line.as_bytes();
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            unescaped += 1;
        }
    }
    assert_eq!(unescaped % 2, 0, "quotes must stay balanced: {line}");
    assert!(line.contains("\\\"0"));
}

#[test]
fn non_finite_numbers_are_written_as_json_null() {
    let line = stats_json(0, "s", "n", &stats(&[f32::NAN]));
    assert!(line.contains("\"mean\":null"), "inspect {line}");
}

#[test]
fn recorder_writes_one_line_per_observation() {
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut rec = Recorder::new(&mut buf);
        rec.set_step(5);
        rec.record("forward", "embed", &Tensor::zeros(vec![2, 3]))
            .unwrap();
        rec.record_slice("forward", "loss", &[0.5]).unwrap();
        let mut rng = Rng::new(1);
        let w = TernaryWeights::from_latent(&Tensor::from_vec(
            vec![2, 4],
            vec![1.0, -1.0, 0.0, 0.2, rng.normal(), rng.normal(), 0.0, 0.0],
        ));
        rec.record_ternary("block0", "mlp.up", &w).unwrap();
        rec.flush().unwrap();
        assert_eq!(rec.lines_written(), 3);
    }
    let text = String::from_utf8(buf).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3);
    for line in &lines {
        assert!(line.starts_with('{') && line.ends_with('}'), "{line}");
        assert!(line.contains("\"step\":5"));
    }
    assert!(lines[2].contains("\"kind\":\"ternary\""));
}

#[test]
fn ternary_histogram_sums_to_the_weight_count() {
    let mut rng = Rng::new(2);
    let mut values = Vec::new();
    for _ in 0..12 {
        values.push(rng.normal());
    }
    let w = TernaryWeights::from_latent(&Tensor::from_vec(vec![3, 4], values));
    let counts = w.counts();
    assert_eq!(counts.iter().sum::<usize>(), 12);
    let row = aaie::observe::ternary_histogram_row("layer", &w);
    assert_eq!(row.0, "layer");
    let line = ternary_json(1, "block0", "layer", &w);
    assert!(line.contains("\"rows\":3"));
    assert!(line.contains("\"cols\":4"));
}

#[test]
fn html_report_works_on_an_empty_model() {
    let html = ternary_html_report(&[]);
    assert!(html.contains("<table>"));
    assert!(html.contains("ternary"));

    let mut rng = Rng::new(3);
    let w = TernaryWeights::from_latent(&Tensor::filled(vec![2, 2], rng.next_f32()));
    let html = ternary_html_report(&[aaie::observe::ternary_histogram_row("x", &w)]);
    assert!(html.contains("<td>x</td>"));
}

#[test]
fn occlusion_attribution_points_at_the_used_token() {
    // A loss that only depends on token index 2.
    let ids = [4usize, 5, 6, 7, 8];
    let mut loss_fn = |tokens: &[usize]| -> f32 {
        if tokens[2] == 6 {
            0.0
        } else {
            10.0
        }
    };
    let scores = occlusion_attribution(&ids, 0, &mut loss_fn);
    assert_eq!(scores.len(), ids.len());
    assert!(scores.iter().all(|s| s.is_finite()));
    let (best, _) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    assert_eq!(best, 2, "the only influential token must score highest");
    assert!(scores[0].abs() < 1e-6);
}

#[test]
fn model_trace_exposes_every_layer() {
    let mut model = MiniModel::new(Config::toy(), 21);
    model.set_trace(true);
    let _ = model.forward(&[1usize, 2, 3, 4]);
    let trace = model.last_trace();
    assert!(!trace.is_empty());
    let names: Vec<&str> = trace.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"embed"));
    assert!(names.contains(&"block0.out"));
    assert!(names.contains(&"block1.out"));
    assert!(names.contains(&"logits"));
    for (name, t) in trace {
        let s = stats(&t.data);
        assert!(s.finite(), "layer {name} produced non-finite activations");
    }

    // Turning tracing off clears the buffer.
    model.set_trace(false);
    let _ = model.forward(&[1usize, 2]);
    assert!(model.last_trace().is_empty());
}

#[test]
fn attribution_through_the_real_model_is_finite() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 31);
    let ids = vec![1usize, 2, 3, 4, 5];
    let targets = vec![2usize, 3, 4, 5, 6];

    let mut loss_fn = |tokens: &[usize]| -> f32 {
        let logits = model.forward(tokens);
        let (loss, _) = cross_entropy(&logits, &targets[..tokens.len()]);
        loss
    };
    let scores = occlusion_attribution(&ids, cfg.vocab - 1, &mut loss_fn);
    assert_eq!(scores.len(), ids.len());
    assert!(scores.iter().all(|s| s.is_finite()));
}

#[test]
fn loss_history_encodes_as_json_lines() {
    let text = loss_history_jsonl(&[2.5, 1.25]);
    assert_eq!(text.lines().count(), 2);
    assert!(text.lines().next().unwrap().contains("\"loss\":2.500000"));
}

#[test]
fn parameter_count_is_stable_and_positive() {
    let mut model = MiniModel::new(Config::toy(), 41);
    let n = model.num_params();
    assert!(n > 0);
    assert_eq!(n, model.num_params());
}
