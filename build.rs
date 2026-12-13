//! Build script: compiles the hand-written HIP kernels into HSACO code objects when the
//! `hip` feature is enabled.
//!
//! Without the feature (the default CPU-only build) this script does nothing, so the crate
//! builds on machines with no ROCm installation.
//!
//! ## Supported GPU architectures
//!
//! The kernel sources are portable HIP C++ (no CUDA, no vendor math libraries). What differs
//! per architecture family is only:
//!
//! * the `--offload-arch` code object target (`gfxNNNN`), and
//! * the WMMA matrix-core kernels, which use the RDNA3 wave32 builtin
//!   `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`. CDNA (Instinct) has no wave32 WMMA, and
//!   with HIP SDK 7.2 the builtin also fails to select on RDNA4 (verified 2026-12-10), so
//!   the WMMA kernels are compiled only for RDNA3 targets and the scalar kernels run
//!   everywhere else (see `src/backend/hip.rs`: a missing WMMA handle means the scalar path).
//!
//! | Family | gfx targets | Representative cards |
//! |---|---|---|
//! | RDNA3 (gaming) | `gfx1100` `gfx1101` `gfx1102` | RX 7900 XTX/XT, 7800 XT, 7600 (dev card) |
//! | RDNA4 (gaming) | `gfx1200` `gfx1201` | RX 9060 XT, 9070 / 9070 XT |
//! | CDNA3 (server) | `gfx942` | Instinct MI300X / MI325X |
//! | CDNA4 (server) | `gfx950` | Instinct MI350X / MI355X |
//! | CDNA2 (server, legacy) | `gfx90a` | Instinct MI250X / MI210 |
//! | CDNA1 (server, legacy) | `gfx908` | Instinct MI100 |
//!
//! Selection (`AAIE_GPU_ARCH`):
//!
//! * unset or `auto` — all targets above (`AAIE_GPU_ARCHES`, comma-separated, is the same thing).
//! * `gfx1102` — only that target. A comma list (`gfx1102,gfx1201`) also works.
//! * `none` — no code objects (kernels stay CPU-only at runtime; useful to check that the
//!   Rust side still builds).
//!
//! An explicit arch list overrides HIP SDK support checks: passing an arch the installed
//! `hipcc` does not know fails the build loudly, which is the right behaviour.
//!
//! ## Windows / HIP SDK 7.2 specifics (verified on RX 7600 + SDK 7.2.3 + MSVC 14.52)
//!
//! 1. `hipcc` 7.2 ships clang 21, whose HIP headers include the host `<cmath>`. MSVC 14.52
//!    refuses to be used by clang < 22 (`STL1000`) and declares `isgreater`/`isless` as
//!    `constexpr`, which clang turns into host+device and cannot overload with its own
//!    `__device__` versions. Both are suppressed with
//!    `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xclang -fno-cuda-host-device-constexpr`.
//!    Set `AAIE_NO_HIP_WORKAROUNDS=1` to drop them (e.g. on an MSVC that needs no workaround).
//! 2. `hipcc --genco` wraps the code object in a `__CLANG_OFFLOAD_BUNDLE__` container;
//!    `hipModuleLoad` wants the raw ELF, so the bundle is unwrapped with
//!    `clang-offload-bundler` when its magic is detected.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Kernels compiled for every target. Keep this list in sync with the `AAIE_KERNEL_*` env
/// vars read in `src/backend/hip.rs`.
const KERNELS: &[&str] = &[
    "ternary_gemm.hip",
    "rmsnorm.hip",
    "ternary_bwd.hip",
    "head.hip",
    "block.hip",
    "opt.hip",
    "step.hip",
    "muon.hip",
];

/// RDNA3-only kernels (wave32 WMMA builtins). Compiled only for RDNA3 targets: on CDNA
/// the builtin does not exist, and on RDNA4 HIP SDK 7.2 cannot select it either (verified
/// 2026-12-10) — the host falls back to the scalar kernels by design. Keep this list, the
/// `AAIE_WMMA_GATE` blocks in the kernel sources, and `arch_is_rdna` in hip.rs in agreement.
const RDNA3_ONLY_KERNELS: &[&str] = &["wmma_gemm.hip"];

/// Default target set when `AAIE_GPU_ARCH` is unset/`auto`: current gaming RDNA3 + RDNA4 and
/// the server Instinct generations still in ROCm support. This is the one place to add a new
/// `gfxNNNN` — everything else (runtime gating, docs) derives from the device string.
const DEFAULT_ARCHES: &[&str] = &[
    // RDNA3 gaming (gfx1100 = Navi 31, gfx1101 = Navi 32, gfx1102 = Navi 33 — the dev card).
    "gfx1100", "gfx1101", "gfx1102",
    // RDNA4 gaming (gfx1200 = Navi 44, gfx1201 = Navi 48).
    "gfx1200", "gfx1201",
    // CDNA3 / CDNA4 server (MI300/MI325, MI350/MI355) — the current Instinct fleet.
    "gfx942", "gfx950",
    // CDNA2 / CDNA1 server legacy (MI250/MI210, MI100) — still in the ROCm matrix.
    "gfx90a", "gfx908",
];

/// Is this a gaming RDNA target (wave32 WMMA available)?
fn is_rdna3(arch: &str) -> bool {
    arch.starts_with("gfx11")
}

const BUNDLE_MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=AAIE_GPU_ARCH");
    println!("cargo:rerun-if-env-changed=AAIE_GPU_ARCHES");
    println!("cargo:rerun-if-env-changed=AAIE_NO_HIP_WORKAROUNDS");

    let hip_enabled = std::env::var_os("CARGO_FEATURE_HIP").is_some();
    if !hip_enabled {
        return;
    }

    let arches = selected_arches();
    if arches.is_empty() {
        // `AAIE_GPU_ARCH=none`: build the Rust side only. Runtime finds no code objects and
        // every HIP entry point falls back to the CPU reference kernels.
        println!("cargo:warning=AAIE_GPU_ARCH=none: compiling without HIP code objects");
        return;
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
    let hipcc = hipcc_path();
    let workaround = host_workaround_flags();
    let multi = arches.len() > 1;

    // One comma-joined env var per kernel when several targets are built: the runtime picks
    // the entry matching the device's `gcnArchName` (see `hsaco_for` in hip.rs). A single
    // target keeps the plain path, so old builds and logs stay readable.
    for kernel in KERNELS.iter().chain(RDNA3_ONLY_KERNELS) {
        let rdna3_only = RDNA3_ONLY_KERNELS.contains(kernel);
        let targets: Vec<&str> = arches
            .iter()
            .map(String::as_str)
            .filter(|a| !rdna3_only || is_rdna3(a))
            .collect();
        if targets.is_empty() {
            println!(
                "cargo:warning={kernel} skipped: no RDNA3 target selected (scalar kernels run)",
            );
            continue;
        }
        let paths: Vec<PathBuf> = targets
            .iter()
            .map(|arch| compile_kernel(&hipcc, &workaround, kernel, arch, &out_dir))
            .collect();
        let value = if multi {
            targets
                .iter()
                .zip(&paths)
                .map(|(a, p)| format!("{a}={}", p.display()))
                .collect::<Vec<_>>()
                .join(",")
        } else {
            paths[0].display().to_string()
        };
        println!("cargo:rustc-env=AAIE_KERNEL_{}={value}", kernel_key(kernel));
    }

    // Link the HIP runtime (same library name on every platform).
    let hip_lib = hip_lib_dir();
    println!("cargo:rustc-link-search=native={}", hip_lib.display());
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}

/// Resolve `AAIE_GPU_ARCH` / `AAIE_GPU_ARCHES` into the target list.
fn selected_arches() -> Vec<String> {
    let raw = std::env::var("AAIE_GPU_ARCHES")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var("AAIE_GPU_ARCH").ok());
    let Some(raw) = raw else {
        return DEFAULT_ARCHES.iter().map(|s| s.to_string()).collect();
    };
    let raw = raw.trim().to_lowercase();
    if raw.is_empty() || raw == "auto" || raw == "all" {
        return DEFAULT_ARCHES.iter().map(|s| s.to_string()).collect();
    }
    if raw == "none" {
        return Vec::new();
    }
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Compile one kernel for one arch; returns the final `.hsaco` path.
fn compile_kernel(
    hipcc: &Path,
    workaround: &[String],
    kernel: &str,
    arch: &str,
    out_dir: &Path,
) -> PathBuf {
    let src = Path::new("kernels").join(kernel);
    let stem = kernel.trim_end_matches(".hip");
    let bundle = out_dir.join(format!("{stem}.{arch}.bundle"));
    let hsaco = out_dir.join(format!("{stem}.{arch}.hsaco"));

    let mut cmd = Command::new(hipcc);
    cmd.arg("--genco")
        .arg(format!("--offload-arch={arch}"))
        // `-ffast-math` is deliberately absent: it rewrites `acc / scale` into a reciprocal
        // multiply, which makes the GPU result differ from the CPU reference in the last
        // bit. The tests in `test/hip_kernels.rs` require bit-exact agreement.
        .arg("-O3")
        // No FMA contraction: `a*b + c` must round twice, exactly like the CPU reference.
        // With contraction the GPU is *more* accurate and therefore not bit-equal, which
        // would break the bit-exact GPU/CPU tests (found in session 14 on `gemm_tn`).
        .arg("-ffp-contract=off")
        .arg("-I")
        .arg("kernels");
    for flag in workaround {
        cmd.arg(flag);
    }
    cmd.arg("-o").arg(&bundle).arg(&src);

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {hipcc:?}: {e}"));
    if !status.success() {
        panic!("hipcc failed for {} (arch {arch})", src.display());
    }

    if is_bundle(&bundle) {
        let bundler = tool_path("clang-offload-bundler");
        let status = Command::new(&bundler)
            .arg("-type=o")
            .arg("-unbundle")
            .arg(format!("-input={}", bundle.display()))
            .arg(format!("-output={}", hsaco.display()))
            .arg(format!("-targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn {bundler:?}: {e}"));
        if !status.success() {
            panic!("clang-offload-bundler failed for {}", bundle.display());
        }
    } else {
        std::fs::rename(&bundle, &hsaco).unwrap_or_else(|e| {
            panic!(
                "cannot move {} to {}: {e}",
                bundle.display(),
                hsaco.display()
            )
        });
    }
    hsaco
}

/// Flags that make HIP SDK 7.2 work with a newer MSVC STL. Harmless elsewhere.
fn host_workaround_flags() -> Vec<String> {
    if std::env::var_os("AAIE_NO_HIP_WORKAROUNDS").is_some() || !cfg!(target_os = "windows") {
        return Vec::new();
    }
    vec![
        // MSVC 14.52 STL asserts "expected Clang 22 or newer".
        "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH".to_string(),
        // Keeps MSVC's constexpr isgreater/isless host-only, so clang's __device__ overloads
        // do not collide with them.
        "-Xclang".to_string(),
        "-fno-cuda-host-device-constexpr".to_string(),
    ]
}

fn is_bundle(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 24];
    match std::fs::File::open(path) {
        Ok(mut f) => {
            let mut read = 0;
            while read < head.len() {
                match f.read(&mut head[read..]) {
                    Ok(0) => break,
                    Ok(n) => read += n,
                    Err(_) => return false,
                }
            }
            head[..read].starts_with(BUNDLE_MAGIC)
        }
        Err(_) => false,
    }
}

fn kernel_key(name: &str) -> String {
    name.trim_end_matches(".hip")
        .replace('.', "_")
        .to_uppercase()
}

fn tool_path(name: &str) -> PathBuf {
    let exe = exe(name);
    // HIP_PATH wins, then ROCM_PATH (the name some distro packages export), then PATH
    // — on Debian/Ubuntu/Arch hipcc lands in /opt/rocm/bin or /usr/bin either way.
    for var in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(root) = std::env::var(var) {
            let candidate = PathBuf::from(&root).join("bin").join(&exe);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from(exe)
}

fn hipcc_path() -> PathBuf {
    tool_path("hipcc")
}

fn hip_lib_dir() -> PathBuf {
    for var in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(root) = std::env::var(var) {
            return PathBuf::from(root).join("lib");
        }
    }
    // Standard ROCm layout on Debian/Ubuntu (amdgpu-install) and Arch (rocm-hip-runtime):
    // the default differs only where the package puts libamdhip64.so, and the linker
    // falls back to its own search path if this directory has no library.
    if cfg!(target_os = "windows") {
        PathBuf::from("C:/Program Files/AMD/ROCm/lib")
    } else {
        PathBuf::from("/opt/rocm/lib")
    }
}

fn exe(name: &str) -> String {
    if cfg!(target_os = "windows") {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}
