// split from src/bin/aaie.rs; see the parent file for the cli doc.
use super::*;
/// Apply `--device aut| cpu|gpu` before any tensor work happens.
#[cfg(feature = "hip")]
pub(super) fn apply_device(spec: &str) {
    match spec.trim().to_ascii_lowercase().as_str() {
        "gpu" | "hip" => aaie::backend::hip::set_device(Some(true)),
        "cpu" => aaie::backend::hip::set_device(Some(false)),
        "auto" | "default" => aaie::backend::hip::set_device(None),
        other => panic!("unknown --device '{other}': use auto, cpu or gpu"),
    }
}

#[cfg(not(feature = "hip"))]
pub(super) fn apply_device(spec: &str) {
    match spec.trim().to_ascii_lowercase().as_str() {
        "gpu" | "hip" => panic!(
            "this binary was built without the hip feature; \
             rebuild with `cargo build --release --features hip` and HIP_PATH set"
        ),
        "cpu" | "auto" | "default" => {}
        other => panic!("unknown --device '{other}': use auto, cpu or gpu"),
    }
}

/// Human-readable name of the compute device that was requested.
pub(super) fn device_label(spec: &str) -> String {
    #[cfg(feature = "hip")]
    {
        if let Some(label) = aaie::backend::hip::device_label() {
            return format!("{label} (hip)");
        }
        if spec.trim().eq_ignore_ascii_case("gpu") {
            return "gpu requested, but no HIP device is reachable".to_string();
        }
    }
    #[cfg(not(feature = "hip"))]
    {
        let _ = spec;
    }
    "cpu (reference kernels)".to_string()
}

/// Parse `--mixer` into a [`aaie::model::MixerKind`].
pub(super) fn parse_mixer(s: &str) -> aaie::model::MixerKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "conv" | "convolution" => aaie::model::MixerKind::Conv,
        "attn" | "memory" | "window" => aaie::model::MixerKind::Memory,
        other => panic!("unknown mixer '{other}': use 'conv' or 'attn'"),
    }
}

/// Parse `"1,2,4,8,16,32,64,128,256"` into the tap offsets of the mixer.
pub(super) fn parse_dilations(s: &str) -> [usize; aaie::mixer::TAPS - 1] {
    let values: Vec<usize> = s
        .split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|p| p.trim().parse::<usize>().expect("dilations must be integers"))
        .collect();
    assert_eq!(
        values.len(),
        aaie::mixer::TAPS - 1,
        "need {} dilations, got {}",
        aaie::mixer::TAPS - 1,
        values.len()
    );
    let mut out = [0usize; aaie::mixer::TAPS - 1];
    out.copy_from_slice(&values);
    out
}


#[cfg(feature = "hip")]
pub(super) fn reset_hip_stats() {
    aaie::backend::hip::reset_stats();
}

#[cfg(not(feature = "hip"))]
pub(super) fn reset_hip_stats() {}

#[cfg(feature = "hip")]
pub(super) fn print_hip_phases() {
    match aaie::backend::hip::stats() {
        Some(s) if s.calls > 0 => {
            let total_ms = s.total_ns() as f64 / 1e6;
            let per_call = total_ms / s.calls as f64;
            println!(
                "hip gemm phases     : {} calls, {total_ms:.1} ms total ({per_call:.4} ms/call)",
                s.calls
            );
            println!(
                "  alloc {:.2} ms · h2d submit {:.2} ms ({:.1} MB) · kernel submit {:.2} ms",
                s.alloc_ns as f64 / 1e6,
                s.h2d_ns as f64 / 1e6,
                s.h2d_bytes as f64 / 1e6,
                s.kernel_ns as f64 / 1e6
            );
            println!(
                "  sync (устройство) {:.2} ms · d2h submit {:.2} ms ({:.1} MB)",
                s.sync_ns as f64 / 1e6,
                s.d2h_ns as f64 / 1e6,
                s.d2h_bytes as f64 / 1e6
            );
            println!("  share               : {}", s.breakdown());
        }
        _ => println!("hip gemm phases     : no device active (CPU path)"),
    }
}

#[cfg(not(feature = "hip"))]
pub(super) fn print_hip_phases() {
    println!("hip gemm phases     : built without the hip feature");
}

pub(super) fn bench_gemm(tokens: usize, rows: usize, cols: usize, iters: usize) {
    use aaie::quant::quantize_tokens;
    use aaie::tensor::Tensor;
    use aaie::ternary::TernaryWeights;

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let trits: Vec<i8> = (0..rows * cols)
        .map(|_| match next() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let w = TernaryWeights::from_trits(rows, cols, &trits, 1.0);
    let mut x = Tensor::zeros(vec![tokens, cols]);
    for v in x.data.iter_mut() {
        *v = ((next() % 2001) as f32 - 1000.0) / 97.0;
    }
    let xq = quantize_tokens(&x);

    println!(
        "gemm shape          : {tokens} tokens x {rows} rows x {cols} cols (int8 × 2-bit trits)"
    );
    println!(
        "trit multiply-adds  : {} per call ({:.2} M)",
        tokens * rows * cols,
        (tokens * rows * cols) as f64 / 1e6
    );

    // Warm up so the persistent buffers are already allocated when the clock starts.
    for _ in 0..3 {
        let _ = backend::dispatch::ternary_gemm_int8(&w, &xq);
    }

    reset_hip_stats();
    let t0 = Instant::now();
    for _ in 0..iters.max(1) {
        let _ = backend::dispatch::ternary_gemm_int8(&w, &xq);
    }
    let elapsed = t0.elapsed().as_secs_f64();

    // Printed after the warm-up so the label reflects kernels that actually ran.
    println!(
        "kernel (last call)  : {}",
        backend::dispatch::describe_ternary_gemm()
    );
    println!("iters               : {} (+3 warm-up)", iters.max(1));
    println!("wall clock          : {:.3} ms ({:.4} ms/iter)", elapsed * 1e3, elapsed * 1e3 / iters.max(1) as f64);

    #[cfg(feature = "hip")]
    if let Some(s) = aaie::backend::hip::stats() {
        if s.calls == 0 {
            println!("hip phases          : no device calls (CPU fallback)");
            return;
        }
        let calls = s.calls as f64;
        let secs = |ns: u64| ns as f64 / 1e9;
        println!("  alloc             : {:8.4} ms/iter ({:.0}%)", s.alloc_ns as f64 / 1e6 / calls, s.share(s.alloc_ns) * 100.0);
        println!(
            "  h2d submit        : {:8.4} ms/iter ({:.0}%)  {:.1} MB total",
            s.h2d_ns as f64 / 1e6 / calls,
            s.share(s.h2d_ns) * 100.0,
            s.h2d_bytes as f64 / 1e6
        );
        println!(
            "  kernel submit     : {:8.4} ms/iter ({:.0}%)",
            s.kernel_ns as f64 / 1e6 / calls,
            s.share(s.kernel_ns) * 100.0
        );
        println!(
            "  sync (устройство) : {:8.4} ms/iter ({:.0}%)  {:.2} G trit-op/s",
            s.sync_ns as f64 / 1e6 / calls,
            s.share(s.sync_ns) * 100.0,
            (tokens * rows * cols) as f64 * calls / secs(s.sync_ns).max(1e-12) / 1e9
        );
        println!(
            "  d2h submit        : {:8.4} ms/iter ({:.0}%)  {:.1} MB total",
            s.d2h_ns as f64 / 1e6 / calls,
            s.share(s.d2h_ns) * 100.0,
            s.d2h_bytes as f64 / 1e6
        );
        println!("  share             : {}", s.breakdown());
    }
    #[cfg(not(feature = "hip"))]
    println!("hip phases          : built without the hip feature (CPU reference kernel only)");
}


pub(super) fn budget(d_model: usize, n_layers: usize, d_ff: usize, vocab: usize, batch: usize, seq_len: usize, tied: bool, opt: &str, pool_levels: usize, moe_experts: usize, mtp_heads: usize, peri_ln: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mb = |b: u64| b as f64 / 1_048_576.0;
    let v = vocab as u64; let d = d_model as u64; let f = d_ff as u64; let l = n_layers as u64;
    // Per layer: up [d_ff,d] + down [d,d_ff] ternary + norms (2*d + gains) + mixer taps (2*d*TAPS + d).
    // MoE (`moe_experts > 0`, incl. shared) replaces the dense MLP with that many expert
    // MLPs plus one dense router [n_routed, d]; Peri-LN adds two RMSNorms (2*d) per layer.
    let dense_ternary = 2 * f * d;
    let per_layer_ternary = if moe_experts > 0 { moe_experts as u64 * dense_ternary } else { dense_ternary };
    let router_params = if moe_experts > 0 { (moe_experts as u64 - 1) * d } else { 0 };
    let per_layer_norm = 3 * d + if peri_ln { 2 * d } else { 0 };
    let mixer_cols = (aaie::mixer::TAPS + pool_levels * aaie::mixer::POOL_SLOTS) as u64;
    let per_layer_mixer = (2 * mixer_cols + 1) * d;
    let body = l * (per_layer_ternary + router_params + per_layer_norm + per_layer_mixer);
    let embed = v * d;
    let head = if tied { 0 } else { v * d };
    let mtp_params = mtp_heads as u64 * v * d;
    let total_params = body + embed + head + mtp_params + d; // + final norm
    let ternary_params = l * per_layer_ternary + (if tied { 0 } else { v * d }) + mtp_params;
    let dense_params = total_params - ternary_params;
    // VRAM: 2-bit codes for ternary weights only (4 trits/byte), f32 latents in RAM on host.
    let codes_bytes = ternary_params.div_ceil(4) + l * 2 * 4 * 2; // + per-row scales (f32 each row)
    let grads_bytes = total_params * 4; // f32 grads, host side in the resident path
    let opt_bytes = match opt.to_ascii_lowercase().as_str() {
        "opt8" => total_params * 2, // two 8-bit moments
        "muon" => {
            // Muon params: MLP up/down latents (2*f*d per layer) + window-memory
            // projections. Budget assumes the default conv mixer, so only MLP latents:
            // one f32 momentum buffer each, AdamW m+v (f32) for everything else.
            let muon_params = l * per_layer_ternary;
            muon_params * 4 + (total_params - muon_params) * 8
        }
        _ => total_params * 8, // AdamW f32 m+v
    };
    let tokens = (batch * seq_len) as u64;
    // Activations with and without recompute, rough f32 row counts per layer.
    let act_full = tokens * l * (d * 6 + f * 3) * 4;
    let act_recompute = tokens * (d * 6 + f * 3) * 4 + tokens * d * l * 4;
    let logits_bytes = tokens * v * 4;
    // FLOPs per token: 2 MACs per ternary weight in up/down/head + conv taps.
    // MoE runs the shared expert plus `topk` routed per token (topk not modelled here:
    // budget prints the dense-equivalent and the worst case separately via params).
    let flops_per_token = 2 * (per_layer_ternary + v * d + d * mixer_cols);
    println!("budget             : d_model {d_model} · {n_layers} layers · d_ff {d_ff} · vocab {vocab} · batch {batch} × seq {seq_len}");
    if moe_experts > 0 || mtp_heads > 0 || peri_ln {
        println!("features           : moe_experts {moe_experts} · mtp_heads {mtp_heads} · peri_ln {peri_ln}");
    }
    println!("parameters         : {} total (ternary {}, dense {})", total_params, ternary_params, dense_params);
    println!("embed+head share   : {:.1}% of params ({} params{})", 100.0 * (embed + head) as f64 / total_params.max(1) as f64, embed + head, if tied { ", tied" } else { "" });
    println!("2-bit codes        : {:.1} MiB VRAM", mb(codes_bytes));
    println!("latents f32 (host) : {:.1} MiB", mb(total_params * 4));
    println!("grads f32 (host)   : {:.1} MiB", mb(grads_bytes));
    println!("optimizer ({opt})   : {:.1} MiB", mb(opt_bytes));
    println!("activations full   : {:.1} MiB VRAM (batch×seq {tokens} rows)", mb(act_full));
    println!("activations recompute: {:.1} MiB VRAM", mb(act_recompute));
    println!("logits f32         : {:.1} MiB VRAM (chunk CE removes this peak)", mb(logits_bytes));
    println!("flops/token        : {} ({:.2} GFLOP per 4096 tokens fwd only)", flops_per_token, flops_per_token as f64 * 4096.0 / 1e9);
    println!("note               : training also keeps device codes + active-block buffers; fused resident path uploads only the active block.");
    Ok(())
}

pub(super) fn inspect(path: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let ckpt = Checkpoint::read(&path)?;
    println!("checkpoint : {}", path.display());
    println!("tag        : {}", ckpt.tag);
    println!("tensors    : {}", ckpt.tensors.len());
    for line in ckpt.describe() {
        println!("{line}");
    }
    Ok(())
}

