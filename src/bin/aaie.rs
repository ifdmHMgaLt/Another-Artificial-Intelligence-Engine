//! AAIE command-line tool.
//!
//! * `aaie info`     — build/backend/hardware report.
//! * `aaie demo`     — train the toy model end to end, print loss + ternary sparsity, optionally
//!                     write a checkpoint, an observability trace (JSON lines) and an HTML ternary
//!                     weight report.
//! * `aaie inspect`  — dump a checkpoint's tensors.

use std::fs::File;
use std::io::{BufRead, Write};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};

use aaie::backend;
use aaie::checkpoint::Checkpoint;
use aaie::data::{DataLoader, LoaderConfig};
use aaie::model::{Config, MiniModel};
use aaie::nn::Module;
use aaie::observe::{self, Recorder};
use aaie::rng::Rng;
use aaie::tensor::Tensor;
use aaie::corpus::{load_train_text, CorpusFormat, CorpusOpts};
use aaie::token_store::DataStoreMode;
use aaie::tokenizer::Bpe;
use aaie::train::{train_toy, TrainConfig};


// Split into submodules (each file stays under the 1500-line limit for GitHub).
#[path = "aaie/bpe_pack.rs"]
mod bpe_pack;
#[path = "aaie/dpo_cmd.rs"]
mod dpo_cmd;
#[path = "aaie/info_demo.rs"]
mod info_demo;
#[path = "aaie/misc.rs"]
mod misc;
#[path = "aaie/train_text.rs"]
mod train_text;
use bpe_pack::*;
use dpo_cmd::*;
use info_demo::*;
use misc::*;
use train_text::*;

#[derive(Parser)]
#[command(
    name = "aaie",
    version,
    about = "AAIE — Another Artificial Intelligence Engine (conv mixer + BitNet b1.58, RDNA3 target)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print build, backend and model information.
    Info,
    /// Train the toy model end to end and report what happened.
    Demo {
        #[arg(long, default_value_t = 200)]
        steps: usize,
        #[arg(long, default_value_t = 1e-2)]
        lr: f64,
        #[arg(long, default_value_t = 24)]
        seq_len: usize,
        /// Write the trained parameters to this checkpoint file.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Write an HTML ternary weight report here.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Write observability JSON lines (loss + per-layer activation stats + ternary histograms).
        #[arg(long)]
        trace: Option<PathBuf>,
    },
    /// Generate text from a trained checkpoint.
    Generate {
        /// Checkpoint written by `train-text --save-best`.
        #[arg(long)]
        checkpoint: PathBuf,
        /// BPE vocabulary the model was trained with.
        #[arg(long)]
        vocab_file: PathBuf,
        /// Prompt text.
        #[arg(long, default_value = "Once upon a time")]
        prompt: String,
        /// How many tokens to generate after the prompt.
        #[arg(long, default_value_t = 64)]
        new: usize,
        /// Model width (must match the checkpoint).
        #[arg(long, default_value_t = 128)]
        d_model: usize,
        /// Number of layers (must match the checkpoint).
        #[arg(long, default_value_t = 4)]
        n_layers: usize,
        /// MLP width (must match the checkpoint).
        #[arg(long, default_value_t = 256)]
        d_ff: usize,
        /// Extra RMSNorm inside each MLP before the down projection (SubLN); must match the checkpoint.
        #[arg(long)]
        subln: bool,
        /// Token mixer, must match the checkpoint: `conv` or `attn`.
        #[arg(long, default_value = "conv")]
        mixer: String,
        /// Keys per token for `--mixer attn`.
        #[arg(long, default_value_t = 16)]
        attn_window: usize,
        /// Sampling temperature; 0 = greedy.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Repetition penalty: >1 makes tokens already used in the last 128
        /// less likely (1.0 = off; e.g. 1.2 is a small penalty).
        #[arg(long, default_value_t = 1.0)]
        rep_penalty: f32,
        /// Sampling seed.
        #[arg(long, default_value_t = 1234)]
        seed: u64,
        /// Where to run the model: `auto` (GPU only when `AAIE_USE_HIP=1`), `cpu`, `gpu`.
        #[arg(long, default_value = "auto")]
        device: String,
    },
    /// Talk to the trained model in the console (interactive loop).
    Chat {
        /// Checkpoint written by `train-text --save-best`.
        #[arg(long, default_value = "tinystories.ckpt")]
        checkpoint: PathBuf,
        /// BPE vocabulary the model was trained with.
        #[arg(long, default_value = "tinystories.vocab")]
        vocab_file: PathBuf,
        /// Send one message and exit instead of starting the loop.
        #[arg(long)]
        prompt: Option<String>,
        /// How many tokens the model may answer with.
        #[arg(long, default_value_t = 80)]
        new: usize,
        /// How many past tokens (history + your message) are shown to the model.
        #[arg(long, default_value_t = 192)]
        context: usize,
        /// Sampling temperature; 0 = greedy (the model repeats itself).
        #[arg(long, default_value_t = 0.4)]
        temperature: f32,
        /// Repetition penalty: >1 makes tokens already used in the last 128
        /// less likely (1.0 = off; chat.bat sets 1.2).
        #[arg(long, default_value_t = 1.0)]
        rep_penalty: f32,
        /// Sampling seed.
        #[arg(long, default_value_t = 1234)]
        seed: u64,
        /// Model width (must match the checkpoint).
        #[arg(long, default_value_t = 128)]
        d_model: usize,
        /// Number of layers (must match the checkpoint).
        #[arg(long, default_value_t = 4)]
        n_layers: usize,
        /// MLP width (must match the checkpoint).
        #[arg(long, default_value_t = 256)]
        d_ff: usize,
        /// Extra RMSNorm inside each MLP before the down projection (SubLN); must match the checkpoint.
        #[arg(long)]
        subln: bool,
        /// Token mixer, must match the checkpoint: `conv` or `attn`.
        #[arg(long, default_value = "conv")]
        mixer: String,
        /// Keys per token for `--mixer attn`.
        #[arg(long, default_value_t = 16)]
        attn_window: usize,
        /// Where to run the model: `auto` (GPU only when `AAIE_USE_HIP=1`), `cpu`, `gpu`.
        #[arg(long, default_value = "auto")]
        device: String,
    },
    /// Train a byte-level BPE vocabulary on a corpus (txt, gzip, JSONL or Parquet —
    /// a file or a directory of shards; no conversion step needed).
    Bpe {
        /// Corpus file or directory. Format is auto-detected from the extension.
        corpus: PathBuf,
        /// Corpus format: auto, text, jsonl or parquet.
        #[arg(long, default_value = "auto")]
        format: String,
        /// Parquet column to read as text (default: `text`, then the first string column).
        #[arg(long)]
        column: Option<String>,
        /// Skip documents shorter than this many bytes.
        #[arg(long, default_value_t = 0)]
        min_doc_bytes: usize,
        /// Target vocabulary size (256 byte tokens + merges).
        #[arg(long, default_value_t = 512)]
        vocab: usize,
        /// Write the vocabulary here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Encode (and decode back) this string as a sanity check.
        #[arg(long)]
        encode: Option<String>,
    },
    /// Tokenize a corpus (txt, gzip, JSONL or Parquet — downloaded files work as-is,
    /// no parquet→txt conversion) and train the model through the prefetching DataLoader.
    TrainText {
        /// Corpus file or directory of shards (parquet / txt.gz / jsonl). Auto-detected.
        corpus: PathBuf,
        /// Corpus format: auto, text, jsonl or parquet.
        #[arg(long, default_value = "auto")]
        format: String,
        /// Parquet column to read as text (default: `text`, then the first string column).
        #[arg(long)]
        column: Option<String>,
        /// Parquet split column: rows whose value ends with `/val` go to validation.
        #[arg(long)]
        val_column: Option<String>,
        /// Skip documents shorter than this many bytes (default 0 = keep everything).
        #[arg(long, default_value_t = 0)]
        min_doc_bytes: usize,
        #[arg(long, default_value_t = 8192)]
        vocab: usize,
        #[arg(long, default_value_t = 2000)]
        steps: usize,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,
        #[arg(long, default_value_t = 1e-2)]
        lr: f64,
        /// Load a previously trained vocabulary instead of training a new one.
        #[arg(long)]
        vocab_file: Option<PathBuf>,
        /// Fraction of the corpus held out as the validation stream (0 = no validation).
        #[arg(long, default_value_t = 0.1)]
        val_fraction: f32,
        /// Separate held-out text file (overrides `--val-fraction`).
        #[arg(long)]
        val_corpus: Option<PathBuf>,
        /// Measure validation loss every N steps (the last step is always measured).
        #[arg(long, default_value_t = 200)]
        eval_every: usize,
        /// Validation batches per measurement.
        #[arg(long, default_value_t = 4)]
        val_batches: usize,
        /// Use f32 activations instead of the default W1.58A8 (int8) path.
        /// Slower (~2×) on CPU; kept for reproducing the older f32 baselines.
        #[arg(long = "f32", default_value_t = false)]
        f32_acts: bool,
        /// Accepted for compatibility: W1.58A8 is the default now.
        #[arg(long, hide = true, default_value_t = false)]
        a8: bool,
        /// Comma-separated tap offsets of the convolution mixer (strictly increasing).
        #[arg(long, default_value = "1,2,4,8,16,32,64,128,256,512,1024,1536")]
        dilations: String,
        /// Scale every convolution tap by an input-dependent scalar `2·σ((u_j·x_t)/d)`.
        /// Opt-in only: runs on the GPU resident path (HIP gated kernels) at the same
        /// speed class as plain conv, but the plain CPU path is ~40x slower.
        /// Disable explicitly with --no-tap-gate.
        #[arg(long, default_value_t = false)]
        tap_gate: bool,
        /// Disable the input-dependent tap gate (plain fixed convolution).
        #[arg(long = "no-tap-gate")]
        no_tap_gate: bool,
        /// Write BOS/EOS marker tokens around every document (ids `bpe_vocab`,
        /// `bpe_vocab+1`; model vocabulary grows by 2). Off = historical `\n\n` glue.
        #[arg(long, default_value_t = false)]
        bos_eos: bool,
        /// Token mixer: `conv` (dilated convolution) or `attn` (content-addressed window memory).
        #[arg(long, default_value = "conv")]
        mixer: String,
        /// Keys per token for `--mixer attn` (includes the token itself).
        #[arg(long, default_value_t = 64)]
        attn_window: usize,
        /// Model width (must be a power of two for the convolution mixer).
        #[arg(long, default_value_t = 512)]
        d_model: usize,
        /// Number of residual blocks.
        #[arg(long, default_value_t = 8)]
        n_layers: usize,
        /// Hidden width of the ternary MLP.
        #[arg(long, default_value_t = 2048)]
        d_ff: usize,
        /// Write a checkpoint whenever validation loss improves on the best seen so far.
        #[arg(long)]
        save_best: Option<PathBuf>,
        /// Load weights from this checkpoint before training (resume).
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Ignore the saved SCH1 schedule position on --resume: start a fresh
        /// schedule (warmup, then cosine over --steps of this run). Without it a
        /// resumed run continues the old plan and sits on its lr floor.
        #[arg(long, default_value_t = false)]
        restart_schedule: bool,
        /// Warmup steps before the peak lr (0 = none).
        #[arg(long, default_value_t = 100)]
        warmup: usize,
        /// Decoupled weight decay in AdamW.
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,
        /// Extra RMSNorm inside each MLP before the down projection (SubLN).
        #[arg(long)]
        subln: bool,
        /// MLP activation: `silu` (default) or `relu2` (BitNet b1.58 2B4T recipe).
        #[arg(long, default_value = "silu")]
        act: String,
        /// Tap layout by depth: `uniform` (every layer = --dilations) or `pyramid`
        /// (early layers short reach, late layers full reach).
        #[arg(long, default_value = "uniform")]
        tap_schedule: String,
        /// WSD stable fraction: share of the post-warmup run at constant peak lr before
        /// decay (1.0 = historical cosine-to-end; e.g. 0.8 = decay only in the last 20%).
        #[arg(long, default_value_t = 0.8)]
        stable_frac: f32,
        /// Turn weight decay off (to 0) after this fraction of the run (0 = never; e.g. 0.5).
        #[arg(long, default_value_t = 0.0)]
        wd_off_frac: f32,
        /// Global-norm gradient clipping (0 = off).
        #[arg(long, default_value_t = 1.0)]
        clip_norm: f32,
        /// Where to train: `auto` (GPU only when `AAIE_USE_HIP=1`), `cpu`, `gpu`.
        #[arg(long, default_value = "auto")]
        device: String,
        /// Where the token stream lives: `auto` (RAM while it fits the budget, else an
        /// NVMe file — a 50 GB corpus cannot sit in RAM), `ram`, or `file`.
        #[arg(long, default_value = "auto")]
        data_store: String,
        /// RAM budget for the token stream in MiB (overrides AAIE_DATA_RAM_MB; default 2048).
        #[arg(long)]
        data_ram_mb: Option<usize>,
        /// Directory for on-disk token files (default: cache dir / temp).
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Optimizer: `adamw` (default; GPU resident path) or `muon` (hybrid Muon+AdamW).
        #[arg(long, default_value = "adamw")]
        opt: String,
        /// Tie the output head to the embedding table (saves vocab*d_model params).
        #[arg(long, default_value_t = false)]
        tied_embed_head: bool,
        /// Chunked cross-entropy: tokens per chunk for head+loss (0 = full logits).
        #[arg(long, default_value_t = 0)]
        chunk_ce: usize,
        /// Maximal-update parameterization: depth-scaled residual branches (1/sqrt(2L)).
        #[arg(long, default_value_t = false)]
        mup: bool,
        /// Pooled far-memory levels for the conv mixer (0 = off; e.g. 3 with default
        /// dilations reaches ~768 + 16·512 ≈ 9k tokens of averaged context per layer).
        #[arg(long, default_value_t = 0)]
        pool_levels: usize,
        /// Pooled level-0 block width in tokens; each level multiplies by the stride.
        #[arg(long, default_value_t = 8)]
        pool_stride: usize,
        /// Peri-LN: normalize each sub-block output (mixer and MLP) before the residual add.
        #[arg(long, default_value_t = false)]
        peri_ln: bool,
        /// Recurrent depth: run the same block stack this many times per forward (1 = normal).
        #[arg(long, default_value_t = 1)]
        loops: usize,
        /// Train recurrent depth with a random pass count per row (1..=loops).
        #[arg(long, default_value_t = false)]
        random_loops: bool,
        /// Seed for the per-row loop-count draw.
        #[arg(long, default_value_t = 7)]
        loop_seed: u64,
        /// MoE MLP experts including the shared expert (0 = dense; e.g. 4 = shared + 3 routed).
        #[arg(long, default_value_t = 0)]
        moe_experts: usize,
        /// Routed experts active per token in MoE mode.
        #[arg(long, default_value_t = 2)]
        moe_topk: usize,
        /// Extra MTP heads predicting tokens +2/+3 during training (0..=2).
        #[arg(long, default_value_t = 0)]
        mtp_heads: usize,
        /// Weight of the MTP auxiliary loss (0 = off).
        #[arg(long, default_value_t = 0.0)]
        mtp_weight: f32,
        /// z-loss coefficient on logsumexp(logits)^2 (0 = off; CPU/host head path).
        #[arg(long, default_value_t = 0.0)]
        z_loss: f32,
        /// LR multiplier for the embedding and head parameters (1.0 = uniform).
        #[arg(long, default_value_t = 1.0)]
        embed_head_lr_mult: f32,
        /// Hyperball: project each 2-D latent to this Frobenius norm after the step (0 = off).
        #[arg(long, default_value_t = 0.0)]
        hyperball_radius: f32,
        /// EMA decay for shadow weights used at eval/checkpoint (0 = off; e.g. 0.999).
        #[arg(long, default_value_t = 0.0)]
        ema_decay: f32,
        /// Extra validation files (comma-separated; multi-domain val, printed per file).
        #[arg(long)]
        val_files: Option<String>,
        /// Reuse ready token files (train,val) instead of encoding the corpus again.
        #[arg(long)]
        tokens_in: Option<String>,
    },
    /// Prepare a corpus into an `.aaie-ds` dataset (tokens + document index + CRC).
    /// Training then skips tokenization entirely. Needs `--vocab-file`.
    PackDataset {
        /// Corpus file or directory (txt, gzip, JSONL or Parquet).
        corpus: PathBuf,
        #[arg(long, default_value = "auto")]
        format: String,
        #[arg(long)]
        column: Option<String>,
        #[arg(long, default_value_t = 0)]
        min_doc_bytes: usize,
        /// Existing BPE vocabulary to tokenize with.
        #[arg(long)]
        vocab_file: PathBuf,
        /// Output `.aaie-ds` file.
        #[arg(long)]
        out: PathBuf,
        /// Hold out every Nth document into this second dataset (0 = all train).
        #[arg(long, default_value_t = 10)]
        val_every_n: usize,
        /// Write the validation dataset here too.
        #[arg(long)]
        val_out: Option<PathBuf>,
        /// Same BOS/EOS markers as `train-text --bos-eos` (header vocab = bpe+2).
        #[arg(long, default_value_t = false)]
        bos_eos: bool,
    },
    /// Check an `.aaie-ds` dataset: structure, doc index, then CRC over the payload.
    VerifyDataset { path: PathBuf },
    /// Time the W1.58A8 GEMM on the device and break the number down by phase.
    BenchGemm {
        #[arg(long, default_value_t = 512)]
        tokens: usize,
        #[arg(long, default_value_t = 512)]
        rows: usize,
        #[arg(long, default_value_t = 1024)]
        cols: usize,
        #[arg(long, default_value_t = 20)]
        iters: usize,
    },
    /// Dump the tensors stored in a checkpoint.
    Inspect { path: PathBuf },
    /// DPO preference tuning: nudge a checkpoint toward chosen completions
    /// and away from rejected ones (pairs file: prompt/chosen/rejected triples).
    DpoTrain {
        /// Pairs file: 3 non-empty lines per pair (prompt, chosen, rejected).
        pairs: PathBuf,
        /// Starting checkpoint (also the frozen reference model).
        #[arg(long)]
        checkpoint: PathBuf,
        /// BPE vocabulary written next to the checkpoint.
        #[arg(long)]
        vocab_file: PathBuf,
        /// Where to write the tuned checkpoint (+ .vocab copy rules of train-text do not apply).
        #[arg(long)]
        out: PathBuf,
        /// DPO beta: scale of the implicit-reward margin.
        #[arg(long, default_value_t = 0.1)]
        beta: f32,
        /// Optimizer learning rate (DPO uses small lr; 5e-7..5e-6 typical).
        #[arg(long, default_value_t = 5e-7)]
        lr: f32,
        /// Optimizer steps over the pairs (cycling, reshuffled each step).
        #[arg(long, default_value_t = 200)]
        steps: usize,
        /// Pairs per optimizer step.
        #[arg(long, default_value_t = 4)]
        batch: usize,
        /// Weight of the plain next-token loss on chosen completions (0 = pure DPO).
        #[arg(long, default_value_t = 1.0)]
        sft_weight: f32,
    },
    /// Estimate VRAM and FLOPs for a model shape before training (no training run).
    Budget {
        #[arg(long, default_value_t = 512)]
        d_model: usize,
        #[arg(long, default_value_t = 8)]
        n_layers: usize,
        #[arg(long, default_value_t = 2048)]
        d_ff: usize,
        #[arg(long, default_value_t = 8192)]
        vocab: usize,
        #[arg(long, default_value_t = 8)]
        batch: usize,
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,
        /// Tied embedding/head (share one table) — halves the vocabulary cost.
        #[arg(long, default_value_t = false)]
        tied: bool,
        /// Optimizer state kind: `adamw` (f32 m+v), `opt8` (8-bit moments), or `muon`
        /// (hybrid: f32 momentum per Muon matrix + AdamW m+v elsewhere).
        #[arg(long, default_value = "adamw")]
        opt: String,
        /// Pooled far-memory levels (0 = off) — affects mixer parameter count.
        #[arg(long, default_value_t = 0)]
        pool_levels: usize,
        /// MoE experts including the shared one (0 = dense MLP) — multiplies the MLP
        /// parameter count and adds a dense router per layer.
        #[arg(long, default_value_t = 0)]
        moe_experts: usize,
        /// Extra MTP heads (0..=2), each one more ternary vocabulary head.
        #[arg(long, default_value_t = 0)]
        mtp_heads: usize,
        /// Peri-LN output norms (two extra RMSNorms per layer).
        #[arg(long, default_value_t = false)]
        peri_ln: bool,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Info => info(),
        Command::Demo {
            steps,
            lr,
            seq_len,
            checkpoint,
            report,
            trace,
        } => demo(steps, lr as f32, seq_len, checkpoint, report, trace)?,
        Command::Generate {
            checkpoint,
            vocab_file,
            prompt,
            new,
            d_model,
            n_layers,
            d_ff,
            subln,
            mixer,
            attn_window,
            temperature,
            rep_penalty,
            seed,
            device,
        } => generate_text(
            &checkpoint,
            &vocab_file,
            &prompt,
            new,
            d_model,
            n_layers,
            d_ff,
            subln,
            &mixer,
            attn_window,
            temperature,
            rep_penalty,
            seed,
            &device,
        )?,
        Command::Chat {
            checkpoint,
            vocab_file,
            prompt,
            new,
            context,
            temperature,
            rep_penalty,
            seed,
            d_model,
            n_layers,
            d_ff,
            subln,
            mixer,
            attn_window,
            device,
        } => chat(
            &checkpoint,
            &vocab_file,
            prompt.as_deref(),
            new,
            context,
            temperature,
            rep_penalty,
            seed,
            d_model,
            n_layers,
            d_ff,
            subln,
            &mixer,
            attn_window,
            &device,
        )?,
        Command::Bpe {
            corpus,
            format,
            column,
            min_doc_bytes,
            vocab,
            out,
            encode,
        } => bpe_command(corpus, vocab, out, encode, &format, column, min_doc_bytes)?,
        Command::TrainText {
            corpus,
            format,
            column,
            val_column,
            min_doc_bytes,
            vocab,
            steps,
            batch,
            seq_len,
            lr,
            vocab_file,
            val_fraction,
            val_corpus,
            eval_every,
            val_batches,
            f32_acts,
            a8: _legacy_a8,
            dilations,
            tap_gate,
            no_tap_gate,
            bos_eos,
            subln,
            act,
            tap_schedule,
            stable_frac,
            mixer,
            attn_window,
            d_model,
            n_layers,
            d_ff,
            save_best,
            resume,
            restart_schedule,
            warmup,
            weight_decay,
            wd_off_frac,
            clip_norm,
            device,
            data_store,
            data_ram_mb,
            data_dir,
            opt,
            tied_embed_head,
            chunk_ce,
            mup,
            pool_levels,
            pool_stride,
            peri_ln,
            loops,
            random_loops,
            loop_seed,
            moe_experts,
            moe_topk,
            mtp_heads,
            mtp_weight,
            z_loss,
            embed_head_lr_mult,
            hyperball_radius,
            ema_decay,
            val_files,
            tokens_in,
        } => train_text(
            corpus,
            vocab,
            steps,
            batch,
            seq_len,
            lr as f32,
            vocab_file,
            val_fraction,
            val_corpus,
            eval_every,
            val_batches,
            !f32_acts,
            &            dilations,
            tap_gate && !no_tap_gate,
            subln,
            &act,
            &tap_schedule,
            stable_frac,
            &mixer,
            attn_window,
            d_model,
            n_layers,
            d_ff,
            save_best,
            &device,
            resume.as_deref(),
            restart_schedule,
            warmup,
            weight_decay,
            wd_off_frac,
            clip_norm,
            &format,
            column,
            val_column,
            min_doc_bytes,
            &data_store,
            data_ram_mb,
            data_dir.as_deref(),
            &opt,
            tied_embed_head,
            chunk_ce,
            mup,
            pool_levels,
            pool_stride,
            peri_ln,
            loops,
            random_loops,
            loop_seed,
            moe_experts,
            moe_topk,
            mtp_heads,
            mtp_weight,
            z_loss,
            embed_head_lr_mult,
            hyperball_radius,
            ema_decay,
            val_files.as_deref(),
            tokens_in.as_deref(),
            bos_eos,
        )?,
        Command::PackDataset { corpus, format, column, min_doc_bytes, vocab_file, out, val_every_n, val_out, bos_eos } =>
            pack_dataset(&corpus, &format, column, min_doc_bytes, &vocab_file, &out, val_every_n, &val_out, bos_eos)?,
        Command::VerifyDataset { path } => verify_dataset(&path)?,
        Command::BenchGemm {
            tokens,
            rows,
            cols,
            iters,
        } => bench_gemm(tokens, rows, cols, iters),
        Command::Inspect { path } => inspect(path)?,
        Command::DpoTrain { pairs, checkpoint, vocab_file, out, beta, lr, steps, batch, sft_weight } =>
            dpo_train(&pairs, &checkpoint, &vocab_file, &out, beta, lr, steps, batch, sft_weight)?,
        Command::Budget { d_model, n_layers, d_ff, vocab, batch, seq_len, tied, opt, pool_levels, moe_experts, mtp_heads, peri_ln } => {
            budget(d_model, n_layers, d_ff, vocab, batch, seq_len, tied, &opt, pool_levels, moe_experts, mtp_heads, peri_ln)?
        }
    }
    Ok(())
}

