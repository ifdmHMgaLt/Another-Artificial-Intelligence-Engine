// split from src/bin/aaie.rs; see the parent file for the cli doc.
use super::*;
pub(super) fn info() {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 1);
    println!("AAIE — Another Artificial Intelligence Engine");
    println!("backend            : {}", backend::active_backend());
    println!("gpu ready          : {}", backend::gpu_available());
    println!("ternary gemm path  : {}", backend::dispatch::describe_ternary_gemm());
    println!("cpu int8 dot       : {}", aaie::quant::simd_backend());
    println!("backward path      : {}", backend::dispatch::describe_backward());
    println!(        "architecture       : causal dilated conv + Hadamard channel mix (default); \
         optional window memory via --mixer attn; no SSM");
    println!(
        "toy config         : vocab={} d_model={} layers={} dilations={:?} d_ff={}",
        cfg.vocab, cfg.d_model, cfg.n_layers, cfg.dilations, cfg.d_ff
    );
    println!("toy parameters     : {}", model.num_params());
    println!(
        "window / layer     : {} floats ({} tokens of history, independent of sequence length)",
        cfg.mixer().window_len() * cfg.d_model,
        cfg.mixer().window_len()
    );
}

pub(super) fn demo(
    steps: usize,
    lr: f32,
    seq_len: usize,
    checkpoint: Option<PathBuf>,
    report: Option<PathBuf>,
    trace: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = Config::toy();
    let mut model = MiniModel::new(cfg.clone(), 7);
    model.set_trace(true);

    let tc = TrainConfig {
        steps,
        lr,
        seq_len,
        batch: 4,
    };
    let history = train_toy(&mut model, &tc, 1234);

    let first = history.first().copied().unwrap_or(f32::NAN);
    let last = history.last().copied().unwrap_or(f32::NAN);
    let tail = &history[history.len().saturating_sub(10)..];
    let tail_mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;

    println!("build backend      : {}", backend::active_backend());
    println!("ternary gemm path  : {}", backend::dispatch::describe_ternary_gemm());
    println!("steps              : {steps}");
    println!("loss first          : {first:.4}");
    println!("loss last           : {last:.4}");
    println!("loss mean(last 10)  : {tail_mean:.4}");

    for (name, frac) in model.ternary_sparsity() {
        println!("ternary zero frac  : {name:<16} {frac:.3}");
    }

    // One probe forward pass so the trace has fresh per-layer statistics.
    let probe = vec![1usize, 2, 3, 4, 5, 6, 7, 8];

    if let Some(path) = trace {
        let file = File::create(&path)?;
        let mut rec = Recorder::new(BufWriter::new(file));
        for (step, loss) in history.iter().enumerate() {
            rec.set_step(step);
            rec.record_slice("train", "loss", std::slice::from_ref(loss))?;
        }
        rec.set_step(history.len());
        model.forward(&probe);
        for (name, tensor) in model.last_trace() {
            rec.record("forward", name, tensor)?;
        }
        for (i, b) in model.blocks.iter().enumerate() {
            rec.record_ternary(&format!("block{i}"), "mlp.up", &b.mlp.up.wq)?;
            rec.record_ternary(&format!("block{i}"), "mlp.down", &b.mlp.down.wq)?;
        }
        rec.record_ternary("model", "head", &model.head.wq)?;
        rec.flush()?;
        println!("trace written       : {} lines -> {}", rec.lines_written(), path.display());
    }

    if let Some(path) = report {
        let mut rows = Vec::new();
        for (i, b) in model.blocks.iter().enumerate() {
            rows.push(observe::ternary_histogram_row(
                &format!("block{i}.mlp.up"),
                &b.mlp.up.wq,
            ));
            rows.push(observe::ternary_histogram_row(
                &format!("block{i}.mlp.down"),
                &b.mlp.down.wq,
            ));
        }
        rows.push(observe::ternary_histogram_row("head", &model.head.wq));
        std::fs::write(&path, observe::ternary_html_report(&rows))?;
        println!("report written      : {}", path.display());
    }

    if let Some(path) = checkpoint {
        let ckpt = Checkpoint::capture(&mut model, &format!("toy-steps{steps}-lr{lr}"));
        ckpt.write(&path)?;
        println!(
            "checkpoint written  : {} tensors -> {}",
            ckpt.tensors.len(),
            path.display()
        );
    }

    Ok(())
}

fn load_gen_cfg(saved: Option<aaie::model::Config>, bpe: &Bpe, d_model: usize, n_layers: usize, d_ff: usize, subln: bool, mixer: &str, attn_window: usize) -> aaie::model::Config {
    if let Some(mut c) = saved {
        // CFG vocab counts the BOS/EOS rows too when the flag is on; without CFG6
        // the flag reads false and this is the historical BPE width.
        c.vocab = aaie::tokenizer::model_vocab(bpe.vocab_size(), c.bos_eos);
        c
    } else {
        let mut c = Config::text(aaie::tokenizer::model_vocab(bpe.vocab_size(), false));
        c.d_model = d_model;
        c.n_layers = n_layers;
        c.d_ff = d_ff;
        c.subln = subln;
        c.kind = parse_mixer(mixer);
        c.attn_window = attn_window;
        c
    }
}

/// Greedy or temperature sampling from a checkpoint, one token at a time.
#[allow(clippy::too_many_arguments)]
pub(super) fn generate_text(
    checkpoint: &Path,
    vocab_file: &Path,
    prompt: &str,
    new: usize,
    d_model: usize,
    n_layers: usize,
    d_ff: usize,
    subln: bool,
    mixer: &str,
    attn_window: usize,
    temperature: f32,
    rep_penalty: f32,
    seed: u64,
    device: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    apply_device(device);
    let bpe = Bpe::load(vocab_file)?;
    let ckpt = Checkpoint::read(checkpoint)?;
    let cfg = load_gen_cfg(ckpt.cfg.clone(), &bpe, d_model, n_layers, d_ff, subln, mixer, attn_window);
    cfg.assert_valid();

    let mut model = MiniModel::new(cfg.clone(), 7);
    ckpt.restore(&mut model)
        .map_err(|e| format!("{}: {e}", checkpoint.display()))?;

    println!("checkpoint         : {} ({})", checkpoint.display(), ckpt.tag);
    println!(
        "model              : d_model {} · {} layers · d_ff {} · vocab {}",
        cfg.d_model, cfg.n_layers, cfg.d_ff, cfg.vocab
    );
    println!("parameters         : {}", model.num_params());
    println!(
        "sampling           : {}",
        if temperature <= 0.0 {
            "greedy".to_string()
        } else {
            format!("temperature {temperature}")
        }
    );

    // Single-token decode is GPU work: force every ternary GEMM onto the device regardless of
    // the per-call size gate (a 1-token GEMM is far below it, but there are 17 per token).
    // Exact i32 kernels, so this cannot change the numbers. No-op without the hip feature.
    #[cfg(feature = "hip")]
    std::env::set_var("AAIE_GPU_FORCE", "1");
    // Production training (train-text --a8) and therefore run3 use the W1.58A8 path,
    // but the a8 flag is not stored in the checkpoint. Turn inference into that same
    // path, otherwise chat silently stays on the slow f32 CPU path.
    model.set_a8_forward(true);
    let mut ids: Vec<usize> = bpe.encode(prompt).into_iter().map(|v| v as usize).collect();
    if cfg.bos_eos {
        ids.insert(0, aaie::tokenizer::bos_id(bpe.vocab_size()) as usize);
    }
    if ids.is_empty() {
        ids = bpe.encode(" ").into_iter().map(|v| v as usize).collect();
        if cfg.bos_eos {
            ids.insert(0, aaie::tokenizer::bos_id(bpe.vocab_size()) as usize);
        }
    }
    let prompt_len = ids.len();
    let gen_start = prompt_len;
    model.reset_state();
    let mut logits = model.forward_continue(&ids);
    let mut rng = Rng::new(seed);

    for _ in 0..new {
        let row = logits.rows() - 1;
        let recent = &ids[gen_start.min(ids.len())..];
        let recent = if recent.len() > 128 { &recent[recent.len() - 128..] } else { recent };
        let tok = pick_token(&logits, row, temperature, &mut rng, rep_penalty, recent);
        ids.push(tok);
        #[cfg(feature = "hip")]
        {
            if std::env::var("AAIE_DECODE_DEBUG").is_ok() {
                match model.debug_cmp_step(tok) {
                    Some(d) => { eprintln!("cmp tok={tok} diff={d:.6}"); logits = model.forward_step(tok); }
                    None => { eprintln!("cmp tok={tok} gpu=None"); logits = model.forward_step(tok); }
                }
                continue;
            }
            if let Some(lg) = model.forward_step_fused(tok) {
                logits = lg;
                continue;
            }
        }
        logits = model.forward_step(tok);
    }

    let as_u32 = |s: &[usize]| -> Vec<u32> { s.iter().map(|&v| v as u32).collect() };
    println!("prompt             : {prompt}");
    println!("prompt tokens      : {prompt_len}");
    println!("output             : {}", bpe.decode_str(&as_u32(&ids)));
    println!("new text           : {}", bpe.decode_str(&as_u32(&ids[prompt_len..])));
    Ok(())
}

/// Current private memory of this process, in MiB. Windows only; `None` elsewhere.
#[cfg(windows)]
pub(super) fn process_ram_mib() -> Option<f64> {
    #[repr(C)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_non_paged: usize,
        quota_non_paged: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut Counters,
            cb: u32,
        ) -> i32;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        page_faults: 0,
        peak_working_set: 0,
        working_set: 0,
        quota_peak_paged: 0,
        quota_paged: 0,
        quota_peak_non_paged: 0,
        quota_non_paged: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    if ok != 0 {
        Some(c.working_set as f64 / 1048576.0)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub(super) fn process_ram_mib() -> Option<f64> {
    // VmRSS from /proc/self/status: the same private-RAM figure the Windows branch
    // reports, without a libc dependency. Read once per chat turn, so the parse cost
    // is noise next to generation itself.
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let mut parts = rest.split_whitespace();
            let kb: f64 = parts.next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(super) fn process_ram_mib() -> Option<f64> {
    None
}

/// One-line resource summary after a chat turn: wall time, tokens/s, process RAM, GPU phases.
pub(super) fn print_turn_stats(elapsed_s: f32, tokens: usize) {
    let tps = if elapsed_s > 0.0 { tokens as f32 / elapsed_s } else { 0.0 };
    let ram = match process_ram_mib() {
        Some(v) => format!("{v:.0} MiB"),
        None => "?".to_string(),
    };
    print!("[{elapsed_s:.2}s · {tps:.1} tok/s · RAM {ram}");
    #[cfg(feature = "hip")]
    {
        if let Some(st) = aaie::backend::hip::stats() {
            if st.calls > 0 {
                print!(
                    " · gpu {} calls {:.1} ms ({})",
                    st.calls,
                    st.total_ns() as f64 / 1e6,
                    st.breakdown()
                );
            }
        }
    }
    println!("]");
}

/// One conversation turn: the model continues the transcript, token by token.
///
/// Transcript format (must match training): `user: <text>\nassistant: <text>\n\n` per turn.
/// The old bare `«text\n»` prompt taught the model nothing about roles, so replies ran
/// into the next document. The role markers are the cheap fix used together with the
/// tap-gate default; they cost two ordinary BPE tokens.
pub(super) struct ChatSession {
    transcript: String,
    bos_eos: bool,
    bpe_vocab: usize,
    temperature: f32,
    rep_penalty: f32,
    new: usize,
    context: usize,
    rng: Rng,
}

impl ChatSession {
    pub(super) fn respond(
        &mut self,
        model: &mut MiniModel,
        bpe: &Bpe,
        user: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut text = std::mem::take(&mut self.transcript);
        text.push_str("user: ");
        text.push_str(user);
        text.push_str("\nassistant: ");

        let mut ids: Vec<usize> = bpe.encode(&text).into_iter().map(|v| v as usize).collect();
        if self.bos_eos {
            ids.insert(0, aaie::tokenizer::bos_id(self.bpe_vocab) as usize);
        }
        if ids.is_empty() {
            ids.push(b' ' as usize);
        }
        // The model only sees the last `context` tokens: the convolution mixer has a short reach.
        if self.context > 0 && ids.len() > self.context {
            ids.drain(..ids.len() - self.context);
        }

        reset_hip_stats();
        let t0 = std::time::Instant::now();
        let mut generated = 0usize;
        model.reset_state();
        let mut logits = model.forward_continue(&ids);
        let mut generated_ids: Vec<usize> = Vec::new();
        let mut bytes: Vec<u8> = Vec::new();
        let mut printed = 0usize;
        let mut stop = false;

        for _ in 0..self.new {
            let row = logits.rows() - 1;
            let recent = if generated_ids.len() > 128 { &generated_ids[generated_ids.len() - 128..] } else { &generated_ids[..] };
            let tok = pick_token(&logits, row, self.temperature, &mut self.rng, self.rep_penalty, recent);
            generated_ids.push(tok);
            generated += 1;
            let tb = bpe.token_bytes(tok as u32);
            bytes.extend_from_slice(tb);
            if self.bos_eos && tok as u32 == aaie::tokenizer::eos_id(self.bpe_vocab) {
                stop = true;
            }
            // Stop at the document end the packer writes ("\n\n"); a single newline
            // inside a reply is ordinary text, not a turn boundary. With BOS/EOS
            // the marker token itself is the boundary.
            if bytes.windows(2).any(|w| w == b"\n\n") {
                stop = true;
            }
            // Print only the complete UTF-8 prefix: a token can split a character.
            match std::str::from_utf8(&bytes[printed..]) {
                Ok(s) => {
                    print!("{s}");
                    printed = bytes.len();
                }
                Err(e) => {
                    let ok = e.valid_up_to();
                    if ok > 0 {
                        print!("{}", String::from_utf8_lossy(&bytes[printed..printed + ok]));
                        printed += ok;
                    }
                }
            }
            let _ = std::io::stdout().flush();
            if stop {
                break;
            }
            #[cfg(feature = "hip")]
            {
                if let Some(lg) = model.forward_step_fused(tok) {
                    logits = lg;
                    continue;
                }
            }
            logits = model.forward_step(tok);
        }
        println!();
        print_turn_stats(t0.elapsed().as_secs_f32(), generated);

        // Reply ends at the first document separator; the separator itself is
        // written back so the next turn starts after a real boundary.
        let mut reply = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(p) = reply.find("\n\n") {
            reply.truncate(p);
        }
        let reply = reply.trim_end().to_string();
        text.push_str(&reply);
        text.push_str("\n\n");
        // Keep the transcript short so encoding it stays cheap.
        if text.len() > 20_000 {
            let mut cut = text.len() - 10_000;
            while cut < text.len() && !text.is_char_boundary(cut) {
                cut += 1;
            }
            text = text[cut..].to_string();
        }
        self.transcript = text;
        Ok(())
    }
}

/// Interactive console chat with a checkpoint.
#[allow(clippy::too_many_arguments)]
pub(super) fn chat(
    checkpoint: &Path,
    vocab_file: &Path,
    prompt: Option<&str>,
    new: usize,
    context: usize,
    temperature: f32,
    rep_penalty: f32,
    seed: u64,
    d_model: usize,
    n_layers: usize,
    d_ff: usize,
    subln: bool,
    mixer: &str,
    attn_window: usize,
    device: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    apply_device(device);
    let bpe = Bpe::load(vocab_file)?;
    let ckpt = Checkpoint::read(checkpoint)?;
    let cfg = load_gen_cfg(ckpt.cfg.clone(), &bpe, d_model, n_layers, d_ff, subln, mixer, attn_window);
    cfg.assert_valid();

    let mut model = MiniModel::new(cfg.clone(), 7);
    ckpt.restore(&mut model)
        .map_err(|e| format!("{}: {e}", checkpoint.display()))?;

    // Same as generate: run3 was trained with --a8, but the flag is not in the checkpoint.
    model.set_a8_forward(true);
    // Single-token decode is GPU work: force every ternary GEMM onto the device regardless of
    // the per-call size gate (a 1-token GEMM is far below it, but there are 17 per token).
    // Exact i32 kernels, so this cannot change the numbers. No-op without the hip feature.
    #[cfg(feature = "hip")]
    std::env::set_var("AAIE_GPU_FORCE", "1");
    let mut session = ChatSession {
        transcript: String::new(),
        bos_eos: cfg.bos_eos,
        bpe_vocab: bpe.vocab_size(),
        temperature,
        rep_penalty,
        new,
        context,
        rng: Rng::new(seed),
    };

    if let Some(text) = prompt {
        session.respond(&mut model, &bpe, text)?;
        return Ok(());
    }

    println!("AAIE chat");
    println!("checkpoint  : {} ({})", checkpoint.display(), ckpt.tag);
    println!(
        "model       : d_model {} · {} layers · d_ff {} · vocab {}",
        cfg.d_model, cfg.n_layers, cfg.d_ff, cfg.vocab
    );
    println!(
        "sampling    : {} · {} tokens · context {} tokens",
        if temperature <= 0.0 {
            "greedy".to_string()
        } else {
            format!("temperature {temperature}")
        },
        new,
        context
    );
    println!("commands    : /reset  /temp <x>  /new <n>  /stat  /help  /exit");
    println!("type your text and press Enter. Ctrl+C or /exit to stop.");
    println!();

    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        print!("you > ");
        let _ = std::io::stdout().flush();
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            println!();
            break;
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        match text {
            "/exit" | "/quit" | "/q" => break,
            "/reset" => {
                session.transcript.clear();
                println!("(history cleared)");
                continue;
            }
            "/stat" => {
                print_turn_stats(0.0, 0);
                continue;
            }
            "/help" | "/?" => {
                println!("/reset       forget the conversation");
                println!("/temp <x>    sampling temperature (0 = greedy)");
                println!("/new <n>     how many tokens the model may answer with");
                println!("/stat        show process RAM and GPU phase totals");
                println!("/exit        leave chat");
                continue;
            }
            _ => {}
        }
        if let Some(rest) = text.strip_prefix("/temp ") {
            match rest.trim().parse::<f32>() {
                Ok(v) if v >= 0.0 => {
                    session.temperature = v;
                    println!("(temperature {v})");
                }
                _ => println!("(temperature must be a number >= 0)"),
            }
            continue;
        }
        if let Some(rest) = text.strip_prefix("/new ") {
            match rest.trim().parse::<usize>() {
                Ok(v) if v > 0 => {
                    session.new = v;
                    println!("(reply length {v} tokens)");
                }
                _ => println!("(length must be a number > 0)"),
            }
            continue;
        }
        if text.starts_with('/') {
            println!("(unknown command, type /help)");
            continue;
        }

        print!("aaie> ");
        let _ = std::io::stdout().flush();
        session.respond(&mut model, &bpe, text)?;
    }
    Ok(())
}

