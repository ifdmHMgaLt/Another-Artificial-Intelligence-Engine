# Agents.md — AAIE

[Русская версия — `agents.ru.md`](agents.ru.md)

## Stack

- Core engine language: Rust (+ HIP kernels). Core, training, inference,
  quantization, and model math are Rust/HIP only.
- Python is allowed only for auxiliary scripts in `scripts/`:
  data download and preparation, corpus format conversion.
  Python is NOT part of the engine: do not write training, inference,
  kernels, or model math in Python.
- GPU: HIP/ROCm only. CUDA and any NVIDIA stack are forbidden.
  Supported cards:
  - gaming RDNA3 — `gfx1100` / `gfx1101` / `gfx1102` (RX 7900 / 7800 / 7600);
  - gaming RDNA4 — `gfx1200` / `gfx1201` (RX 9060 / 9070);
  - server CDNA — `gfx942` (MI300/MI325), `gfx950` (MI350/MI355),
    `gfx90a` (MI250/MI210), `gfx908` (MI100).
  The target table lives in `build.rs` (`DEFAULT_ARCHES`). A new arch is one
  line there; never hard-code arch in code.
- CPU: Ryzen 5 5500 on the dev machine. CPU is a fallback and for tests.
  The main target is GPU.
- Forbidden: CUDA, PyTorch, TensorFlow, and ready-made "black boxes"
  for the engine core (math, training, inference — hand-written code only).
- Write kernels, layers, quantization, training, and inference by hand.
- Ready-made crates are allowed only for simple tasks, e.g. CLI, logs, `rayon`.
- Do not add a new external dependency for the main math without a reason.

## GPU architectures: portability rules

- Default goal is a multi-target build: `build.rs` compiles kernels for all
  arches in `DEFAULT_ARCHES`; runtime picks the code object by the device
  `gcnArchName`.
  One card: `AAIE_GPU_ARCH=gfx1102` (or a comma list).
- Scalar kernels must work on any arch: RDNA and CDNA, wave32 and wave64.
  Wave width comes from device properties (`warpSize`), not a constant 32.
- WMMA (RDNA wave32, `__builtin_amdgcn_wmma..._w32`) is RDNA3-only: no such
  intrinsic on CDNA, and on RDNA4 with HIP SDK 7.2 it does not select yet
  (checked 2026-12-10). The gates in three places must match: `build.rs`
  (`RDNA3_ONLY_KERNELS`), the `AAIE_HAS_RDNA_WMMA` macro in the kernels,
  `arch_is_rdna` in `src/backend/hip.rs`. On other arches WMMA handles are
  null — the plain scalar path runs, and that is honest (see
  `context/TESTS.md`).
- Wrong/unknown device arch means CPU fallback, not a crash. A silently
  wrong run is worse than an honest fallback.
- Check every new arch by building at least one kernel; write
  "works on hardware" only after a test on that hardware.

## Current architecture

- This is not a classic Transformer. Attention is not needed by default.
- The model uses causal dilated convolution instead of attention.
- Linear weights are ternary: −1, 0, +1. This is BitNet b1.58.
- Activations in the fast path are quantized to int8. Accumulation is exact, in int32.

## Code: scalability and comments

Goal: code you can read and extend without the author next to you. Balance:
a comment where you cannot understand "why this way and not another" otherwise.

- Comment **why**: an invariant, a trade-off, a measured fact, a trap.
  Example of a good comment: "−ffp-contract=off: FMA breaks bit-exact CPU equality".
- Do not comment **what**: `x += 1 // increment x` is junk, delete it.
- Do not retell code with block comments. One meaningful block per
  function/kernel is better than a comment on every line.
- Names speak: if a name needs a "this variable is..." comment, rename it.
- A why-comment must stay true after refactoring. If you change behavior,
  fix the comment in the same commit/edit.
- Keep long architecture explanations where the decision lives
  (module header, `build.rs`), not spread over call sites.
- Delete dead code and commented-out blocks. History lives in git and `context/`.
- New subsystems follow the existing pattern: module in `src/`, kernel in
  `kernels/`, dispatch via `src/backend/dispatch.rs`, test file in `test/`.
- One source of truth per rule: thresholds, arches, config defaults are not
  duplicated across files. Duplication means drift at the next edit.

## Interpretability

- The model must be understandable as far as possible.
- It must be visible what each layer and each important neuron (channel) does.
- It must be possible to find the reason for an output: which input tokens,
  layers, and channels influenced the answer most.
- For ternary weights show the −1 / 0 / +1 distribution per layer.
- For activations show per-layer and per-channel statistics: min, max, mean, norm.
- Do not hide the model's internal state. Give tools to check output by hand.
- If a method does not work or gives noise — say so honestly. Do not pass a guess off as fact.
- Do not promise "full understanding" of the model. Write only what measurements show.
- Interpretability must not badly hurt training speed. No heavy logging every step.

## Top priority

- Priority 1: training efficiency.
- Priority 2: training speed on GPU.
- Priority 3: GPU kernel and memory optimization.
- Priority 4: model quality by val loss on a long run.
- CPU speed is not a goal. Do not sacrifice GPU speed for CPU.
- A simple fast solution beats a complex slow one.
- Do no extra work. Do not add features nobody asked for.
- No large refactoring without a reason.

## Measurements

- Never claim a speedup without a measurement.
- Measure before and after on the same config.
- A short 200-step run is fine for speed. It is not enough for a quality verdict.
- Check quality on a long run. Val scatter on short runs is about ±0.1.
- If you did not check — write so: "not verified".

## Tests

- Tests live in `test/`.
- One file per subsystem.
- GPU tests require the `hip` feature.
- Do not weaken bit-exact tests and do not hide errors.
- Tests that change environment variables run with `--test-threads=1`.

HIP build (all supported arches):

```bash
# Windows (HIP SDK):
HIP_PATH='D:\tpas\AMD\ROCm' CARGO_TARGET_DIR=target-multi cargo build --release --features hip --bin aaie
# Linux (Debian/Ubuntu/Arch, ROCm in /opt/rocm):
HIP_PATH=/opt/rocm CARGO_TARGET_DIR=target-multi cargo build --release --features hip --bin aaie
```

HIP build for one card (faster; local development):

```bash
HIP_PATH='D:\tpas\AMD\ROCm' AAIE_GPU_ARCH=gfx1102 CARGO_TARGET_DIR=target-cpu cargo build --release --features hip --bin aaie
```

HIP tests:

```bash
HIP_PATH='D:\tpas\AMD\ROCm' CARGO_TARGET_DIR=target-test cargo test --release --features hip
```

## Linux (Debian / Ubuntu / Arch)

- Code is portable: `build.rs` finds hipcc via `HIP_PATH` → `ROCM_PATH` → PATH,
  finds the lib in `$HIP_PATH/lib`, falls back to `/opt/rocm/lib`; MSVC
  workaround flags in `build.rs` apply only on Windows. `token_store` reads
  via `read_at` (unix) / `seek_read` (windows) — both branches exist.
- Dependency install: `scripts/setup_linux.sh` prints the needed commands
  (Debian/Ubuntu via apt, Arch via pacman); `--install` runs them,
  `--hip` adds ROCm lines. The script does not install driver/ROCm itself —
  that is root + reboot.
- Chat: `chat.sh` (twin of `chat.bat`).
- Verified: `cargo check --target x86_64-unknown-linux-gnu` (CPU) builds.
  HIP build and `hip_kernels` on Linux are NOT verified (no Linux GPU
  machine/CI) — do not claim "works on Linux with GPU" until `hip_kernels`
  runs there.

## The `context/` folder

`context/` is the project memory between sessions. Maintain it without fail.

- First read `context/STATE.md`. Then look at `context/TODO.md`.
- After a significant step update `context/STATE.md`, `context/CHANGELOG.md`,
  `context/TESTS.md`, and `context/TODO.md`.
- Update `context/` by the end of the session, not "later".
- Write the truth: what is done, what is broken, what is not verified.
- If code and `context/` disagree — fix `context/`.

## Publishing to GitHub

- The repository is public: nothing local in commits (see `.gitignore`).
- `data/`, checkpoints, `*.vocab`, build folders, and `.freebuff/` — never commit.
- Paths like `D:\tpas\AMD\ROCm` only in command examples, never as a code
  default: the code already finds hipcc via `HIP_PATH` or PATH.
- Before the first push: walk `git status` and make sure the index holds no
  artifacts from `.gitignore`.

## Boundaries

- Do not commit or push without the user's request.
- Do not change databases, send email or messages without the user's request.
- Keep servers on `127.0.0.1` if you run one.
- Put temporary files in the system temp folder, not in the project.
