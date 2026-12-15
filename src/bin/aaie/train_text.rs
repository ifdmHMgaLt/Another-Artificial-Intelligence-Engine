// split from src/bin/aaie.rs; see the parent file for the cli doc.
use super::*;
pub(super) fn train_text(
    corpus: PathBuf,
    vocab: usize,
    steps: usize,
    batch: usize,
    seq_len: usize,
    lr: f32,
    vocab_file: Option<PathBuf>,
    val_fraction: f32,
    val_corpus: Option<PathBuf>,
    eval_every: usize,
    val_batches: usize,
    a8: bool,
    dilations: &str,
    tap_gate: bool,
    subln: bool,
    act: &str,
    tap_schedule: &str,
    stable_frac: f32,
    mixer: &str,
    attn_window: usize,
    d_model: usize,
    n_layers: usize,
    d_ff: usize,
    save_best: Option<PathBuf>,
    device: &str,
    resume: Option<&Path>,
    restart_schedule: bool,
    warmup: usize,
    weight_decay: f32,
    wd_off_frac: f32,
    clip_norm: f32,
    format: &str,
    column: Option<String>,
    val_column: Option<String>,
    min_doc_bytes: usize,
    data_store: &str,
    data_ram_mb: Option<usize>,
    data_dir: Option<&Path>,
    opt_kind_str: &str,
    tied_embed_head: bool,
    chunk_ce: usize,
    mup: bool,
    pool_levels: usize,
    pool_stride: usize,
    peri_ln: bool,
    loops: usize,
    random_loops: bool,
    loop_seed: u64,
    moe_experts: usize,
    moe_topk: usize,
    mtp_heads: usize,
    mtp_weight: f32,
    z_loss: f32,
    embed_head_lr_mult: f32,
    hyperball_radius: f32,
    ema_decay: f32,
    val_files: Option<&str>,
    tokens_in: Option<&str>,
    bos_eos: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    apply_device(device);
    let fmt = CorpusFormat::parse(format)?;
    let opts = CorpusOpts {
        column,
        val_column,
        min_doc_bytes,
        ..Default::default()
    };
    // Streaming pipeline (the 50 GB path): documents are walked one at a time,
    // BPE is trained on a stratified sample, tokens are written into a store
    // that lives in RAM while it fits the budget and on NVMe past it. Nothing
    // holds the whole corpus or the whole token stream in RAM.
    let mode = DataStoreMode::parse(data_store)?;
    let budget = aaie::token_store::ram_budget_bytes(data_ram_mb);
    let dir: PathBuf = match data_dir {
        Some(d) => d.to_path_buf(),
        None => {
            let base = std::env::var_os("AAIE_DATA_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir());
            base.join("aaie-tokens")
        }
    };
    let val_every_n = if val_corpus.is_some() || opts.val_column.is_some() || val_fraction <= 0.0 {
        0
    } else {
        (1.0 / val_fraction).round().max(1.0) as usize
    };
    let given_bpe = match &vocab_file {
        Some(path) => Some(Bpe::load(path)?),
        None => None,
    };
    let (bpe, dataset, mut val_dataset, corpus_label, train_bytes, val_bytes) =
        if let Some(pair) = tokens_in {
            // Reuse: encoding 10 GB costs minutes and the stream is identical for the
            // same BPE, so a second run must not re-encode. Files are the u32 LE stores
            // written by a previous run; vocab still comes from --vocab-file.
            let mut it = pair.splitn(2, ',');
            let train_path = PathBuf::from(it.next().unwrap_or("").trim());
            let val_path = it.next().map(|s| PathBuf::from(s.trim()));
            let bpe = match &vocab_file {
                Some(p) => Bpe::load(p)?,
                None => return Err("--tokens-in needs --vocab-file".into()),
            };
            let open_store = |p: &PathBuf| -> Result<(aaie::token_store::TokenStore, u64, usize), Box<dyn std::error::Error>> {
                if aaie::dataset_format::has_magic(p) {
                    let (store, docs, info) = aaie::dataset_format::open(p, Some(aaie::tokenizer::model_vocab(bpe.vocab_size(), bos_eos) as u64))?;
                    let b = (info.token_count * 4) as usize;
                    Ok((store, b as u64, b))
                } else {
                    let s = aaie::token_store::TokenStore::open_file(p.clone())?;
                    let b = s.bytes();
                    Ok((s, b as u64, b))
                }
            };
            let train_docs = if aaie::dataset_format::has_magic(&train_path) {
                Some(aaie::dataset_format::inspect(&train_path)?.1)
            } else { None };
            let val_docs = match val_path.as_ref().filter(|p| !p.as_os_str().is_empty()) {
                Some(vp) if aaie::dataset_format::has_magic(vp) => Some(aaie::dataset_format::inspect(vp)?.1),
                _ => None,
            };
            let (train_store, tb, _t3) = open_store(&train_path)?;
            let val_store = match val_path.as_ref().filter(|p| !p.as_os_str().is_empty()) {
                Some(p) => Some(open_store(p)?.0),
                None => None,
            };
            let tb = train_store.bytes();
            let vb = val_store.as_ref().map(|s| s.bytes()).unwrap_or(0);
            println!("tokens-in          : {} ({tb} bytes)", train_path.display());
            (
                bpe,
                train_docs.map_or_else(|| aaie::data::Dataset::from_store(train_store.clone()), |d| aaie::data::Dataset::with_docs(train_store.clone(), d)),
                val_store.map(|s| match val_docs { Some(d) => aaie::data::Dataset::with_docs(s, d), None => aaie::data::Dataset::from_store(s) }),
                format!("{} tokens-in", corpus.display()),
                tb,
                vb,
            )
        } else {
            encode_corpus_streaming(
                &corpus,
                fmt,
                &opts,
                val_every_n,
                given_bpe.as_ref(),
                vocab,
                mode,
                budget,
                &dir,
                val_corpus.is_none(),
                bos_eos,
            )?
        };
    // Separate validation corpus: every one of its documents goes to val.
    if let Some(vp) = &val_corpus {
        let (vd, _vb) = encode_val_only(vp, fmt, &opts, mode, budget, &dir, &bpe, bos_eos)?;
        val_dataset = Some(vd);
    }
    // The embedding/head width must equal the actual BPE size, otherwise the
    // checkpoint cannot be loaded by `generate` with that vocabulary. The
    // requested --vocab is only a target for BPE training.
    let full_vocab = aaie::tokenizer::model_vocab(bpe.vocab_size(), bos_eos);
    let train_tokens = dataset.len();
    let val_tokens = val_dataset.as_ref().map(|d: &aaie::data::Dataset| d.len()).unwrap_or(0);

    println!("corpus             : {corpus_label} ({train_bytes} train / {val_bytes} val bytes)");
    println!(
        "split              : {train_tokens} train tokens / {val_tokens} val tokens ({})",
        match &val_corpus {
            Some(p) => format!("separate file {}", p.display()),
            None => format!("{:.0}% held out", val_fraction.clamp(0.0, 0.9) * 100.0),
        }
    );
    println!("vocab              : {} tokens", bpe.vocab_size());
    println!(
        "dataset            : {train_tokens} train tokens, store: {} ({} bytes)",
        dataset.tokens.describe(),
        dataset.tokens.bytes()
    );
    if let Some(vd) = &val_dataset {
        println!("val store          : {} ({} bytes)", vd.tokens.describe(), vd.tokens.bytes());
    }

    let mut cfg = Config::text(full_vocab);
    cfg.dilations = parse_dilations(dilations);
    cfg.tap_gate = tap_gate;
    cfg.bos_eos = bos_eos;
    cfg.subln = subln;
    cfg.act = aaie::nn::act::ActKind::parse(act).map_err(|e| e)?;
    if tap_schedule.eq_ignore_ascii_case("pyramid") {
        cfg.dilations_by_layer = Some(Config::pyramid_dilations(cfg.dilations, n_layers));
    } else if !tap_schedule.eq_ignore_ascii_case("uniform") {
        return Err(format!("unknown tap schedule '{tap_schedule}' (want uniform|pyramid)").into());
    }
    cfg.kind = parse_mixer(mixer);
    cfg.attn_window = attn_window;
    cfg.d_model = d_model;
    cfg.n_layers = n_layers;
    cfg.d_ff = d_ff;
    cfg.tied_embed_head = tied_embed_head;
    cfg.mup = mup;
    cfg.pool_levels = pool_levels;
    cfg.pool_stride = pool_stride;
    cfg.peri_ln = peri_ln;
    cfg.loops = loops;
    cfg.moe_experts = moe_experts;
    cfg.moe_topk = moe_topk;
    cfg.mtp_heads = mtp_heads;
    if mtp_weight > 0.0 && mtp_heads == 0 {
        return Err("--mtp-weight needs --mtp-heads > 0".into());
    }
    cfg.assert_valid();
    let train_stable_frac = stable_frac.clamp(0.0, 1.0);
    let mut model = MiniModel::new(cfg.clone(), 7);
    if a8 {
        model.set_a8_forward(true);
    }
    let mut resume_opt: Option<aaie::train::ResumeState> = None;
    if let Some(path) = resume {
        let ckpt = Checkpoint::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        ckpt.restore(&mut model)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some((t, m, v)) = &ckpt.opt {
            // After a shape migration (e.g. TAPS 7 -> 10) the restored weights fit the new
            // model, but the saved AdamW moments still have the old lengths. Drop them so
            // the optimizer restarts clean instead of indexing out of the new layout.
            let mut want = Vec::new();
            let mut zi = 0usize;
            model.for_each_param(&mut zi, &mut |_, w, _| want.push(w.data.len()));
            let fits = m.len() == want.len()
                && v.len() == want.len()
                && m.iter().zip(&want).all(|(x, &n)| x.data.len() == n)
                && v.iter().zip(&want).all(|(x, &n)| x.data.len() == n);
            if fits {
                // Muon momentum (OPT2) only resumes when every buffer still fits its
                // parameter; a shape migration drops it (like the AdamW moments above).
                let mut muon_buf = std::collections::HashMap::new();
                let mut muon_fits = true;
                if let Some(buffers) = &ckpt.muon_opt {
                    for (idx, tensor) in buffers {
                        match want.get(*idx) {
                            Some(&n) if n == tensor.data.len() => {
                                muon_buf.insert(*idx, tensor.data.clone());
                            }
                            _ => { muon_fits = false; break; }
                        }
                    }
                }
                if !muon_fits { muon_buf.clear(); }
                let ema_fit = ckpt
                    .ema
                    .as_ref()
                    .map_or(false, |e| e.len() == want.len() && e.iter().zip(&want).all(|(x, &n)| x.data.len() == n));
                resume_opt = Some(aaie::train::ResumeState {
                    t: *t as usize,
                    m: m.iter().map(|x| x.data.clone()).collect(),
                    v: v.iter().map(|x| x.data.clone()).collect(),
                    muon_buf,
                    ema: if ema_fit {
                        ckpt.ema.as_ref().unwrap().iter().map(|x| x.data.clone()).collect()
                    } else {
                        Vec::new()
                    },
                    sched_step: if restart_schedule { 0 } else { ckpt.sched_pos.map_or(0, |(s, _)| s as usize) },
                    sched_total: if restart_schedule { 0 } else { ckpt.sched_pos.map_or(0, |(_, total)| total as usize) },
                });
                println!(
                    "resume             : {} (tag {}, optimizer state t={t}{}{})",
                    path.display(),
                    ckpt.tag,
                    if muon_fits && ckpt.muon_opt.as_ref().map_or(false, |b| !b.is_empty()) {
                        ", muon momentum restored"
                    } else if ckpt.muon_opt.is_some() {
                        "; muon momentum dropped (shape mismatch)"
                    } else {
                        ""
                    },
                    match &ckpt.sched_pos {
                        Some((s, total)) => {
                            if restart_schedule {
                                format!(", schedule restarted at step 0 (saved {s}/{total} ignored)")
                            } else {
                                format!(", schedule step {s}/{total}")
                            }
                        }
                        None => String::new(),
                    },
                );
            } else {
                println!(
                    "resume             : {} (tag {}); optimizer state dropped (shape migration)",
                    path.display(),
                    ckpt.tag
                );
            }
        } else {
            println!("resume             : {} (tag {})", path.display(), ckpt.tag);
        }
    }
    println!(
        "model              : d_model {} · {} layers · d_ff {}",
        cfg.d_model, cfg.n_layers, cfg.d_ff
    );
    // Guard against the classic footgun: toy defaults on a real corpus produce a model that
    // "trains" (loss falls) but cannot generate coherent text, and the user blames the data.
    // The defaults are now sane (8192 vocab / 2000 steps / warmup 200 / d128 L4), so this only
    // fires when sizes were explicitly shrunk AND the corpus is big enough to matter.
    let reach = cfg.dilations.iter().copied().max().unwrap_or(0);
    if reach >= seq_len {
        eprintln!(
            "warning: conv reach ({reach}) >= seq_len ({seq_len}): far taps never fire in training and stay at init.
Raise --seq-len above {reach} or shrink --dilations."
        );
    }
    if (steps < 500 || seq_len < 128 || vocab < 2048) && train_bytes > 64 << 20 {
        eprintln!(
            "warning: large corpus ({train_bytes} bytes) with smoke-test sizes (steps={steps}, seq_len={seq_len}, vocab={vocab}).
Expect incoherent output: raise --steps/--seq-len/--vocab (and --warmup) for a usable model."
        );
    }
    println!("parameters         : {}", model.num_params());
    println!(
        "token mixer        : {}",
        match cfg.kind {
            aaie::model::MixerKind::Conv => {
                format!(
                    "causal conv, taps {:?}, {}",
                    cfg.mixer().offsets(),
                    if tap_gate {
                        "input-dependent 2σ((u_j·x_t)/d)"
                    } else {
                        "fixed weights per channel"
                    }
                )
            }
            aaie::model::MixerKind::Memory => format!(
                "window memory, {} keys/token (q·k softmax over past rows)",
                attn_window
            ),
        }
    );
    println!("cpu int8 dot       : {}", aaie::quant::simd_backend());
    println!("compute device     : {}", device_label(device));
    println!(
        "forward path       : {}",
        if a8 {
            "W1.58A8 (int8 activations, exact i32 accumulation)"
        } else {
            "f32 activations (W1.58 only on weights)"
        }
    );

    let loader_cfg = LoaderConfig {
        batch_size: batch,
        seq_len,
        seed: 1,
        prefetch: 4,
        batches_per_epoch: 8,
    };
    let mut loader = DataLoader::new(dataset, loader_cfg);

    let mut val_loader = if val_tokens > seq_len + 1 {
        let val_set = val_dataset.take().unwrap();
        println!("val dataset        : {} held-out tokens", val_set.len());
        Some(DataLoader::new(
            val_set,
            LoaderConfig {
                batch_size: batch,
                seq_len,
                seed: 0x5EED,
                prefetch: 2,
                batches_per_epoch: 8,
            },
        ))
    } else {
        println!("val dataset        : none (corpus too small for a held-out split)");
        None
    };

    reset_hip_stats();
    aaie::profile::reset();
    let t0 = Instant::now();
    let opt_kind = aaie::train::OptKind::parse(opt_kind_str).map_err(|e| e)?;
    let sched = aaie::train::Schedule {
        warmup_steps: warmup,
        weight_decay,
        wd_off_frac,
        clip_norm,
        min_frac: 0.1,
        stable_frac: train_stable_frac,
        opt_kind,
        chunk_ce,
        z_loss,
        embed_head_lr_mult,
        hyperball_radius,
        mtp_weight,
        ema_decay,
        loop_seed,
        random_loops,
    };
    // Save the exact BPE used for this run next to the checkpoint, so
    // `generate --vocab-file <ckpt>.vocab` always matches the embedding width.
    // (Previously the vocabulary was trained in-memory and lost; generate then
    // needed a separately trained, non-identical BPE.)
    if let Some(p) = &save_best {
        let mut vp = p.as_os_str().to_owned();
        vp.push(".vocab");
        let vpath = std::path::PathBuf::from(vp);
        if let Err(e) = bpe.save(&vpath) {
            eprintln!("warning: could not save vocab {}: {e}", vpath.display());
        } else {
            println!("vocab saved          : {}", vpath.display());
        }
    }
    let save_every_path = save_best.as_ref().map(|p| {
        let mut s = p.as_os_str().to_owned();
        s.push(".step");
        std::path::PathBuf::from(s)
    });
    let save_every = save_every_path.as_deref();
    let report = aaie::train::train_on_loaders_sched(
        &mut model,
        &mut loader,
        val_loader.as_mut(),
        steps,
        lr,
        eval_every,
        val_batches,
        save_best.as_deref(),
        &sched,
        save_every,
        resume_opt,
    );
    let elapsed = t0.elapsed().as_secs_f32();
    drop(val_loader);
    let best = report.best;
    let history = report.history;

    if history.is_empty() {
        println!("nothing trained (loader produced no batches)");
        return Ok(());
    }
    let first = history[0];
    let last = *history.last().unwrap();
    let tail = &history[history.len().saturating_sub(10)..];
    let tail_mean = tail.iter().sum::<f32>() / tail.len() as f32;
    let tokens_seen = history.len() * batch * seq_len;

    println!("steps              : {}", history.len());
    println!("loss first          : {first:.4}");
    println!("loss last           : {last:.4}");
    println!("loss mean(last 10)  : {tail_mean:.4}");
    println!(
        "measured            : {tokens_seen} tokens in {elapsed:.2} s ({:.1} tokens/s, ternary gemm {})",
        tokens_seen as f32 / elapsed.max(1e-6),
        backend::dispatch::describe_ternary_gemm()
    );

    if !report.val.is_empty() {
        for (step, loss) in &report.val {
            println!(
                "val loss            : {loss:.4} (ppl {:>9.2}) @ step {step}{}",
                loss.exp(),
                if *step == 0 { " (before any update)" } else { "" }
            );
        }
        let init = report.val.first().map(|&(_, v)| v).unwrap_or(f32::NAN);
        let final_val = report.val.last().map(|&(_, v)| v).unwrap_or(f32::NAN);
        println!("val loss first      : {init:.4}");
        println!("val loss last       : {final_val:.4} (ppl {:.2})", final_val.exp());
    }
    if let Some((step, loss)) = best {
        println!(
            "best checkpoint     : val {loss:.4} @ step {step} -> {}",
            save_best
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        );
    } else if save_best.is_some() {
        println!("best checkpoint     : не записан (ни одна валидация не улучшилась)");
    }
    // Multi-domain validation: each extra file gets its own loss line.
    if let Some(list) = val_files {
        for path in list.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
            let p = PathBuf::from(path);
            match encode_val_only(&p, fmt, &opts, mode, budget, &dir, &bpe, bos_eos) {
                Ok((vd, _)) => {
                    let vl = DataLoader::new(vd, LoaderConfig {
                        batch_size: batch, seq_len, seed: 0x5EED, prefetch: 2, batches_per_epoch: 8,
                    });
                    let fixed = vl.val_batches(val_batches.max(1));
                    if let Some(loss) = aaie::train::evaluate_fixed(&mut model, &fixed) {
                        println!("val[{path}]      : {loss:.4} (ppl {:.2})", loss.exp());
                    } else {
                        println!("val[{path}]      : none");
                    }
                }
                Err(e) => eprintln!("val[{path}]      : encode failed: {e}"),
            }
        }
    }
    println!("backward kernels   : {}", backend::dispatch::describe_backward());
    print_profile();
    print_hip_phases();
    Ok(())
}

/// Per-part timers, only when `AAIE_TIMERS` is set.
pub(super) fn print_profile() {
    if !aaie::profile::enabled() {
        return;
    }
    let rows = aaie::profile::report();
    let total: f64 = rows.iter().map(|(_, ms)| *ms).sum();
    println!("timers             : AAIE_TIMERS=1, {total:.1} ms measured");
    for (name, ms) in rows {
        if ms > 0.0 {
            println!(
                "  {name:<20} {ms:>9.1} ms  {:>5.1}%",
                ms / total.max(1e-9) * 100.0
            );
        }
    }
}

