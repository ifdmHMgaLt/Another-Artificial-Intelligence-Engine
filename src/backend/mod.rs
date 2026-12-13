//! Kernel dispatch between the CPU reference backend and the HIP/ROCm backend.
//!
//! The engine never calls a BLAS library. Each numerical kernel has exactly two homes:
//!
//! * [`cpu`] — hand-written scalar/blocked reference kernels (default, always available,
//!   this is what the test suite verifies),
//! * [`hip`] — hand-written HIP kernels, multi-arch: gaming RDNA3/RDNA4
//!   (`gfx1100`–`gfx1201`) and server CDNA (`gfx908`–`gfx950`) (`--features hip`,
//!   requires a ROCm toolchain; the device arch is detected at runtime — see
//!   `build.rs` for the target table and `context/TESTS.md` for what ran where).

pub mod cpu;
pub mod dispatch;
#[cfg(feature = "hip")]
pub mod hip;

/// Human-readable name of the compute backend compiled into this build.
///
/// With `--features hip` the label is the default target set, not this machine's card:
/// the runtime picks the matching code object per device (see `hip::device_label`).
pub fn active_backend() -> &'static str {
    if cfg!(feature = "hip") {
        "hip (RDNA3/RDNA4 + CDNA, see build.rs)"
    } else {
        "cpu-reference"
    }
}

/// Is this build expected to execute kernels on a GPU?
pub fn gpu_available() -> bool {
    #[cfg(feature = "hip")]
    {
        hip::device_ready()
    }
    #[cfg(not(feature = "hip"))]
    {
        false
    }
}
