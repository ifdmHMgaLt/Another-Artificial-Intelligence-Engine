# Another Artificial Intelligence Engine (AAIE)

**Language model engine written from scratch in Rust — no PyTorch, no TensorFlow, no CUDA, no black-box math libraries.**

AAIE trains and runs a small language model where the core math, kernels, quantization, training, and inference are all hand-written. The main GPU path targets AMD cards through HIP/ROCm: gaming RDNA3/RDNA4 and server CDNA. A CPU reference backend is always available.

> **License note:** this project uses the custom **AAIE License** (see `LICENSE`). You may download, modify, and use the code — including in closed projects and forks, open or closed — but you may not sell the code itself, or a modified version of it, for money.

[Русская версия — `README.md`](README.md)

---

## What AAIE is

AAIE is **not** a classic Transformer. By default it uses **no Attention**.

The model is a dense stack of residual blocks. Each block has:

1. **Causal dilated convolution mixer** instead of attention — 13 taps with fixed per-channel weights.
2. **Ternary MLP** (BitNet b1.58): linear weights are only −1, 0, +1. Activations in the fast path are int8, with exact int32 accumulation.

Current reference model (the one trained on the Russian chat corpus):

| Part | Value |
|---|---|
| Total parameters | ~25M (`25285120`) |
| Layers | 8 |
| Model width (`d_model`) | 512 |
| MLP width (`d_ff`) | 2048 |
| Vocabulary | 8192 (byte-level BPE) |
| Sequence length | 2048 |
| Body / embedding / head | ~67% / ~17% / ~17% |
| Taps | `[0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536]` |

Weights are stored as f32 *latents* during training and re-quantized after every optimizer step (BitNet scheme: quantize in forward, update latents with the straight-through gradient, repeat).

## Tech stack

- **Language:** Rust (edition 2021). Hand-written kernels and training loop.
- **GPU:** HIP/ROCm only. Kernels are compiled by `hipcc` from `kernels/*.hip`.
- **CPU:** reference backend with hand-written kernels (exact i32 int8 dot products).
- **External crates:** only trivial utilities — `clap` (CLI), `rayon`, `log`/`env_logger`, `flate2` (gzip corpus loading), `half`, `bytemuck`. No math frameworks.
- **No:** CUDA, PyTorch, TensorFlow, ready-made “black box” kernels.

## Supported GPUs

Multi-target build by default. `build.rs` compiles kernels for every architecture in `DEFAULT_ARCHES`; at runtime the correct code object is selected by the device `gcnArchName`.

| Family | Architectures | Cards |
|---|---|---|
| RDNA3 (gaming) | `gfx1100`, `gfx1101`, `gfx1102` | RX 7900 XTX/XT, 7800 XT, 7600 (dev card) |
| RDNA4 (gaming) | `gfx1200`, `gfx1201` | RX 9060 XT, 9070 / 9070 XT |
| CDNA3 (server) | `gfx942` | Instinct MI300X / MI325X |
| CDNA4 (server) | `gfx950` | Instinct MI350X / MI355X |
| CDNA2 (server, legacy) | `gfx90a` | Instinct MI250X / MI210 |
| CDNA1 (server, legacy) | `gfx908` | Instinct MI100 |

Build for one card (faster):

```bash
# Windows (HIP SDK)
HIP_PATH='D:\tpas\AMD\ROCm' AAIE_GPU_ARCH=gfx1102 CARGO_TARGET_DIR=target-cpu cargo build --release --features hip --bin aaie
# Linux (ROCm in /opt/rocm)
HIP_PATH=/opt/rocm AAIE_GPU_ARCH=gfx1102 CARGO_TARGET_DIR=target-cpu cargo build --release --features hip --bin aaie
```

Rules baked into the code:

- Scalar kernels must work on any architecture: RDNA and CDNA, wave32 and wave64. Wave width comes from device properties (`warpSize`), never hard-coded.
- WMMA (RDNA wave32 matrix intrinsics) is RDNA3-only. On other architectures the WMMA handles are `null` and the plain scalar path runs — honestly, not silently wrong.
- Unknown/wrong architecture → CPU fallback, never a crash or a silently wrong result.
- Verified on real hardware: RX 7600 (`gfx1102`). Other architectures: compilation checked, hardware run **not verified**.

## What is implemented

### Model & math (hand-written)
- Causal dilated conv mixer (13 taps), Hadamard channel mix, per-channel gain.
- Optional pooled far-memory mixer levels (default off; GPU falls back to CPU when on).
- Optional input-dependent tap gate (default off; CPU fallback on GPU path).
- Ternary MLP with SiLU (default) or ReLU² activation, optional SubLN, Peri-LN.
- Optional MoE MLP (shared expert + routed experts, loss-free load balancing) — off by default.
- Optional recurrent depth (same weights, multiple passes), MTP heads (training-only), Muon/hybrid optimizer options, Z-loss and HyperBall knobs — all behind flags, off by default.
- Window-memory mixer exists in code but is **not** used by default and not on the roadmap; Attention/Transformers/Mamba+SSM are explicitly rejected by the project.

### Training
- Resident GPU training path: embed gather → block forward → head → block backward → embed scatter, then scale/clip/AdamW+pack on one stream (non-fused per-sequence path is the production default; fused batch is slower on the dev card, so `AAIE_NO_FUSED_BATCH=1` is recommended).
- Split-K dw GEMM by default (measured +37% speed on the dev card). f32 dw gradients are kept because int8 dw would change gradient math.
- AdamW with cosine/WSD schedule, warmup, weight-decay-off tail; checkpoint stores schedule position (SCH1) so `--resume` continues the schedule without restarting warmup.
- Optional EMA shadow (throttled to every 16 steps).
- Prefetching data loader with non-overlapping aligned windows, document-aware serving, held-out validation stream.
- Byte-level BPE tokenizer trained on the corpus (txt / gzip / JSONL / Parquet, single file or directory of shards — no conversion step).

### Dataset format `.aaie-ds` v1
Custom packed format: 44-byte header (`AAIEDS01`) + token stream (u32 LE) + document index at the end (start/end/quality per document) + 40-byte footer with CRC32 over tokens+index. No compression (decompression would burn loader CPU). `pack-dataset` and `verify-dataset` commands included.

### Inference
- `generate` (greedy or temperature sampling) and interactive `chat` console loop with `/reset`, `/temp`, `/new`, `/stat`, `/help`, `/exit`.
- Fused single-token decode on GPU when supported; honest CPU fallback otherwise.
- Launchers: `chat.bat` (Windows) and `chat.sh` (Linux), defaults point at the best current checkpoint, overridable via `AAIE_CKPT` / `AAIE_VOCAB`.

### CLI commands
```
info             build, backend and model information
demo             train the toy model end to end
generate         generate text from a checkpoint
chat             interactive console chat
bpe              train a byte-level BPE vocabulary
train-text       tokenize a corpus and train (txt/gzip/JSONL/Parquet as-is)
pack-dataset     corpus -> .aaie-ds (tokens + doc index + CRC)
verify-dataset   check structure, doc index and CRC of a .aaie-ds file
bench-gemm       time the W1.58A8 GEMM on the device, by phase
inspect          dump tensors stored in a checkpoint
budget           estimate VRAM and FLOPs for a model shape before training
```

### Project layout
```
src/
  backend/       CPU reference + HIP dispatch (hip/ split per subsystem)
  model/         config, blocks (mixer+MLP), MiniModel
  train/         resident GPU step, schedulers, optimizers, training loops
  bin/aaie/      CLI subcommands
  corpus/        txt/gzip/JSONL/Parquet corpus walking
  mixer.rs       causal dilated conv mixer, pooled far-memory
  ternary.rs     BitNet b1.58 quantization
  dataset_format.rs  .aaie-ds v1 read/write/verify
  tokenizer.rs   byte-level BPE
  data.rs        prefetching loader, document-aware batches
  checkpoint.rs  AAIECKP1 checkpoints (CFG/OPT/EMA/SCH sections)
kernels/         hand-written HIP kernels (block, head, opt, muon, rmsnorm, step, ternary/wmma GEMM)
test/            one test file per subsystem (see below)
context/         project memory between sessions (STATE/CHANGELOG/TESTS/TODO)
scripts/         corpus download/build helpers, Linux setup
```

File-size rule: no source file may exceed 1500 lines of code (GitHub-friendly split).

### Tests
One file per subsystem in `test/`: `tensor_ops`, `ternary_linear`, `quant_activations`, `mixer`, `pool_mixer`, `features8`, `window_attn`, `tokenizer`, `data_loader`, `inference`, `speculative`, `convergence`, `interpretability`, `checkpoint_migration`, `schedule`, `subln`, `corpus`, `token_store`, `dataset_format`, `block_grad`, `act_relu2`, `phase2`, and GPU-only `hip_kernels`.

```bash
HIP_PATH='D:\tpas\AMD\ROCm' CARGO_TARGET_DIR=target-test cargo test --release --features hip -- --test-threads=1
```

Known gaps (honest list): 3 red `hip_kernels` opt tests pre-date the current training path; a build without the `hip` feature currently fails; Linux HIP build and `hip_kernels` on Linux are **not verified** (no Linux GPU machine); RDNA4/CDNA hardware runs are **not verified**.

## Quick start

```bash
# 1. Build (GPU)
HIP_PATH='D:\tpas\AMD\ROCm' AAIE_GPU_ARCH=gfx1102 CARGO_TARGET_DIR=target-cpu cargo build --release --features hip --bin aaie

# 2. Train a BPE vocabulary
./target-cpu/release/aaie.exe bpe corpus.txt --vocab 8192 --out chat_ru.vocab

# 3. Pack the corpus into .aaie-ds (optional but recommended)
./target-cpu/release/aaie.exe pack-dataset corpus.txt --vocab-file chat_ru.vocab --out chat_ru.aaie-ds
./target-cpu/release/aaie.exe verify-dataset chat_ru.aaie-ds

# 4. Train
AAIE_NO_OPT8=1 AAIE_NO_FUSED_BATCH=1 ./target-cpu/release/aaie.exe train-text corpus.txt \
  --vocab 8192 --vocab-file chat_ru.vocab \
  --tokens-in 'chat_ru.aaie-ds,chat_ru_val.aaie-ds' \
  --steps 7937 --batch 8 --seq-len 2048 \
  --d-model 512 --n-layers 8 --d-ff 2048 \
  --lr 0.001 --warmup 200 --wd-off-frac 0.5 \
  --device gpu --eval-every 250 --val-batches 4 --data-store file \
  --save-best best.ckpt

# 5. Chat with the model
chat.bat        # Windows
./chat.sh       # Linux
```

## Measured results (dev card: RX 7600 / gfx1102)

- Training throughput: ~16,600 tokens/s (seq 2048, batch 8, resident path).
- 130M-token pretrain (lr 0.001 cosine, no opt8): best val **2.9501**, no late collapse. The older lr 0.003 run collapsed after step ~1750 (best 3.5488, final 4.5868) — that diagnosis is confirmed by the clean run.
- Model quality honestly: at ~150M tokens seen the model produces Russian-shaped phrases but **not coherent text** (greedy loops, temperature samples without meaning). The working estimate is ~500M tokens for coherent short answers at this size. This is a work in progress, not a finished chatbot.

## Design principles (see `agents.md`)

- GPU speed and trainability first; CPU is reference/fallback, not the target.
- Simplicity over cleverness. No dead-feature sprawl in the default path.
- Every speedup or quality claim needs a measurement on the same config; “not verified” is written when not verified.
- Comments explain *why*, not *what*. One source of truth per rule (thresholds, architectures, defaults).
- Interpretability by design: per-layer ternary distribution and activation stats are first-class tools, not afterthoughts.

## License

Custom **AAIE License** — see [`LICENSE`](LICENSE). In short: free to download, modify, and use — including in closed-source projects and closed forks. **You may not sell the code itself or a modified version of it for money.**

## Status

**Development frozen (15 December 2026). This is the final version of AAIE.**

Why frozen: continuing the project on the assistant model Muse Ember 1.1 became too hard and too slow. The main quality blockers were found late: `tap_gate` (content-based token selection) had no GPU path for a long time, document start/end markers were missing from training, and role-based dialogue training never existed. By 15 December 2026 this still did not yield coherent text: the best model, be90 (val 2.9474, ~46M tokens), wrote whole Russian sentences but did not answer the question. The dataset and all model files were then deleted from disk; they were never in git.

The code is left as-is for anyone who wants to continue it. To revive the project: rebuild a corpus, pack it with `--bos-eos`, add role training (`user:`/`assistant:`), and train from scratch.
