// split from hip.rs
use super::*;
use super::block::{BlockBuf, load_block_kernels};
use super::head::{HeadBuf};
use super::launch::{launch};
use super::opt::{OptState, load_muon_kernels, load_opt_kernels};
use super::runtime::{Arena, BlockKernels, DecodeCache};
use super::stage::{Stage};
use super::step::{StepBuf, load_step_kernels, load_wmma_gemm};
pub(crate) struct Runtime {
    // Never read after init: the module must stay loaded for the function handle to remain
    // valid, so the handle is kept alive here on purpose.
    #[allow(dead_code)]
    pub(crate) module: HipModule,
    pub(crate) ternary_gemm: HipFunction,
    /// `ternary_bwd.hip`: backward pass of a ternary layer and the f32 `dyᵀ·x` weight gradient.
    #[allow(dead_code)]
    pub(crate) bwd_module: HipModule,
    pub(crate) bwd_input: HipFunction,
    pub(crate) gemm_tn: HipFunction,
    /// `head.hip`: the fused vocabulary projection (logits + CE + gradients).
    #[allow(dead_code)]
    pub(crate) head_module: HipModule,
    pub(crate) h_quantize: HipFunction,
    pub(crate) h_norm_quantize: HipFunction,
    pub(crate) h_logits: HipFunction,
    pub(crate) h_logits_wmma: HipFunction,
    pub(crate) h_ce: HipFunction,
    pub(crate) h_bwd_dx: HipFunction,
    pub(crate) h_bwd_dw: HipFunction,
    pub(crate) h_bwd_dx_wmma: HipFunction,
    pub(crate) h_bwd_dw_sk: HipFunction,
    pub(crate) device_name: String,
    /// Device wavefront width (32 on RDNA, 64 on CDNA). Scalar wave kernels take it as a    /// runtime argument; CDNA without it would silently reduce half a wave.
    pub(crate) warp_size: c_int,
    /// Non-blocking stream that carries every transfer and launch of a GEMM. Created once and kept
    /// for the process lifetime; `null` means stream creation failed and the synchronous path runs.
    pub(crate) stream: HipStream,
    /// `AAIE_HIP_SYNC=1` forces the old blocking sequence. It exists for two reasons: an A/B of the
    /// two transports in the same binary (a speedup claim needs a measurement), and an escape hatch
    /// if a driver misbehaves with pinned async copies.
    pub(crate) force_sync: bool,
    pub(crate) arena: Mutex<Arena>,
    pub(crate) decode_cache: Mutex<DecodeCache>,
    pub(crate) decode_cache_blk: Mutex<DecodeCache>,
    /// Staging buffers of the backward kernels. One mutex: the two kernels share the buffers
    /// and are serialized anyway by the single stream.
    pub(crate) bwd_stage: Mutex<Stage>,
    /// Buffers of the fused head (logits/dlogits stay on the device).
    pub(crate) head: Mutex<HeadBuf>,
    /// Fused residual-block kernels (`block.hip`); null handles mean "CPU only".
    pub(crate) blk: BlockKernels,
    /// `opt.hip`: device AdamW + ternary re-pack. Null handles mean "CPU optimizer".
    #[allow(dead_code)]
    pub(crate) opt_module: HipModule,
    pub(crate) opt_adamw: HipFunction,
    pub(crate) opt_adamw8: HipFunction,
    pub(crate) opt_rowsum: HipFunction,
    pub(crate) opt_scale: HipFunction,
    pub(crate) opt_pack: HipFunction,
    pub(crate) opt_pack_codes: HipFunction,
    /// `muon.hip`: device Muon (momentum + quintic NS + update) and Hyperball.
    #[allow(dead_code)]
    pub(crate) muon_module: HipModule,
    pub(crate) muon_momentum: HipFunction,
    pub(crate) muon_frob: HipFunction,
    pub(crate) muon_gram: HipFunction,
    pub(crate) muon_poly: HipFunction,
    pub(crate) muon_apply: HipFunction,
    pub(crate) muon_transpose: HipFunction,
    pub(crate) muon_update: HipFunction,
    pub(crate) opt_hyperball: HipFunction,
    /// Resident device-side optimizer state (flat params/moments in traversal order).
    pub(crate) opt_state: Mutex<OptState>,
    /// Per-slot device buffers of the fused blocks (activations stay resident fwd -> bwd).
    pub(crate) blocks: Mutex<BlockBuf>,
    /// `wmma_gemm.hip`: the WMMA ternary GEMM. Null handle means the scalar GEMM runs.
    #[allow(dead_code)]
    pub(crate) wmma_module: HipModule,
    pub(crate) wmma_gemm: HipFunction,
    /// `step.hip`: device-resident training-step residue kernels. Null handles mean "CPU only".
    #[allow(dead_code)]
    pub(crate) step_module: HipModule,
    pub(crate) st_rms_fwd: HipFunction,
    pub(crate) st_rms_bwd_dx: HipFunction,
    pub(crate) st_rms_fwd_lds: HipFunction,
    pub(crate) st_rms_bwd_dx_lds: HipFunction,
    pub(crate) st_rms_bwd_dw: HipFunction,
    pub(crate) st_embed_gather: HipFunction,
    pub(crate) st_embed_scatter: HipFunction,
    pub(crate) st_axpy: HipFunction,
    pub(crate) st_partial_sq: HipFunction,
    pub(crate) st_scale: HipFunction,
    pub(crate) st_seq_bump: HipFunction,
    pub(crate) st_scale_ptr: HipFunction,
    pub(crate) st_clip_factor: HipFunction,
    /// Resident step scratch (final-norm workspace, partial sums, clip factor).
    pub(crate) step_buf: Mutex<StepBuf>,
}

// The HIP runtime handles are process-global and thread-safe for the calls used here.
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

pub(crate) static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();

/// Parse the `AAIE_KERNEL_*` value built by `build.rs`: either one path (single-target
/// build) or `gfxXXXX=path,gfxYYYY=path,...` (multi-target). Returns the path for `arch`.
/// A bare path is returned for any arch — that is the pre-multi-target build shape.
pub(crate) fn hsaco_for(list: Option<&'static str>, arch: &str) -> Option<&'static str> {
    let list = list?;
    if !list.contains('=') {
        return Some(list);
    }
    // NB: paths may contain '=' (none today) — split on the first one only.
    for entry in list.split(',') {
        if let Some((a, p)) = entry.split_once('=') {
            if a.trim().eq_ignore_ascii_case(arch) {
                return Some(p.trim());
            }
        }
    }
    None
}

pub(crate) fn hsaco_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_TERNARY_GEMM"), arch)
}

pub(crate) fn hsaco_bwd_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_TERNARY_BWD"), arch)
}

pub(crate) fn hsaco_head_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_HEAD"), arch)
}

pub(crate) fn hsaco_block_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_BLOCK"), arch)
}

pub(crate) fn hsaco_opt_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_OPT"), arch)
}

pub(crate) fn hsaco_step_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_STEP"), arch)
}

pub(crate) fn hsaco_muon_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_MUON"), arch)
}

pub(crate) fn hsaco_wmma_gemm_path(arch: &str) -> Option<&'static str> {
    hsaco_for(option_env!("AAIE_KERNEL_WMMA_GEMM"), arch)
}

/// Read `gcnArchName`/`warpSize`/`name` for device `dev`. The buffer is oversized so a
/// slightly newer SDK struct still fits; only the offsets above are read.
pub(crate) unsafe fn device_info(dev: c_int) -> Option<(String, c_int)> {
    let mut buf = vec![0u8; PROP_BYTES];
    if unsafe { hipGetDeviceProperties(buf.as_mut_ptr() as *mut c_void, dev) } != HIP_SUCCESS {
        return None;
    }
    let read_cstr = |off: usize, len: usize| -> String {
        let slice = &buf[off..off + len];
        let end = slice.iter().position(|&b| b == 0).unwrap_or(len);
        String::from_utf8_lossy(&slice[..end]).trim().to_string()
    };
    let arch = read_cstr(PROP_GCN_OFF, 256);
    let name = read_cstr(PROP_NAME_OFF, 256);
    // Validate before trusting: a struct-layout drift must read as "unknown device", not as a
    // random arch string. Both checks are cheap and the failure mode is the CPU fallback.
    if !arch.starts_with("gfx") || name.is_empty() {
        return None;
    }
    let warp = i32::from_ne_bytes(buf[PROP_WARP_OFF..PROP_WARP_OFF + 4].try_into().ok()?);
    if warp != 32 && warp != 64 {
        return None;
    }
    Some((format!("{name} ({arch})"), warp))
}

/// Is this a gaming RDNA target (wave32 WMMA builtins exist)? CDNA server parts are not:
/// their WMMA handles stay null and the scalar kernels run.
pub(crate) fn arch_is_rdna(arch: &str) -> bool {
    // RDNA3 only today: with HIP SDK 7.2 the wave32 WMMA builtin fails to select on
    // RDNA4 (gfx1200/gfx1201, verified 2026-12-10), so RDNA4 runs the scalar kernels
    // until the SDK exposes a working RDNA4 form. Host gate and kernel gate must agree.
    arch.starts_with("gfx11")
}

/// `AAIE_USE_HIP=1`/`0` in the environment, overridden by [`set_device`] (the `--device` flag).
pub(crate) static DEVICE_MODE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Force the device on (`Some(true)`), off (`Some(false)`), or back to the environment setting
/// (`None`). Called by the CLI before any GEMM runs, so the runtime initialises with the right
/// answer.
pub fn set_device(mode: Option<bool>) {
    DEVICE_MODE.store(
        match mode {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub(crate) fn device_requested() -> bool {
    match DEVICE_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        0 => false,
        _ => std::env::var("AAIE_USE_HIP").ok().as_deref() == Some("1"),
    }
}

pub(crate) fn runtime() -> Option<&'static Runtime> {
    RUNTIME
        .get_or_init(|| {
            if !device_requested() {
                return None;
            }
            // SAFETY: only HIP runtime entry points are called; all pointers are checked for the
            // HIP_SUCCESS status before use.
            unsafe {
                let r = init();
                if r.is_err() && std::env::var_os("AAIE_DEBUG_HIP").is_some() {
                    eprintln!("[aaie-hip] init failed: {:?}", r.as_ref().err());
                }
                r.ok()
            }
        })
        .as_ref()
}

pub(crate) unsafe fn init() -> Result<Runtime, String> {
    let mut count: c_int = 0;
    if unsafe { hipGetDeviceCount(&mut count) } != HIP_SUCCESS || count == 0 {
        return Err("no HIP devices".into());
    }
    if unsafe { hipSetDevice(0) } != HIP_SUCCESS {
        return Err("hipSetDevice failed".into());
    }
    // Detect first: a multi-target build carries one code object per arch, and loading the
    // wrong one fails at module load with an opaque driver error. An unknown arch (no entry
    // built) also resolves to None here and falls back to the CPU reference — the honest
    // behaviour for a card this build never compiled for.
    let (device_name, warp_size) = unsafe { device_info(0) }.ok_or("device properties unavailable")?;
    let arch = device_name
        .rsplit('(')
        .next()
        .and_then(|t| t.trim_end_matches(')').split_whitespace().next())
        .unwrap_or("")
        .to_string();
    if !(warp_size == 32 || warp_size == 64) {
        return Err(format!("unsupported warp size {warp_size}"));
    }
    let path = hsaco_path(&arch).ok_or("kernel objects were not built (no hipcc at build time)")?;
    let cpath = CString::new(path).map_err(|_| "bad kernel path")?;
    let mut module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut module, cpath.as_ptr()) } != HIP_SUCCESS {
        return Err(format!("hipModuleLoad failed for {path}"));
    }
    let name = CString::new("aaie_ternary_gemm_int8").unwrap();
    let mut func: HipFunction = std::ptr::null_mut();
    if unsafe { hipModuleGetFunction(&mut func, module, name.as_ptr()) } != HIP_SUCCESS {
        return Err("aaie_ternary_gemm_int8 not found in module".into());
    }

    let bwd_path = hsaco_bwd_path(&arch).ok_or("backward kernel objects were not built")?;
    let bwd_cpath = CString::new(bwd_path).map_err(|_| "bad backward kernel path")?;
    let mut bwd_module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut bwd_module, bwd_cpath.as_ptr()) } != HIP_SUCCESS {
        return Err(format!("hipModuleLoad failed for {bwd_path}"));
    }
    let bwd_input = unsafe { resolve(bwd_module, "aaie_ternary_bwd_input")? };
    let gemm_tn = unsafe { resolve(bwd_module, "aaie_gemm_tn")? };

    // The fused head is optional: an older `.hsaco` without it must not break the rest.
    let head_path = hsaco_head_path(&arch).ok_or("head kernel objects were not built")?;
    let head_cpath = CString::new(head_path).map_err(|_| "bad head kernel path")?;
    let mut head_module: HipModule = std::ptr::null_mut();
    if unsafe { hipModuleLoad(&mut head_module, head_cpath.as_ptr()) } != HIP_SUCCESS {
        return Err(format!("hipModuleLoad failed for {head_path}"));
    }
    let h_quantize = unsafe { resolve(head_module, "aaie_head_quantize")? };
    let h_norm_quantize = unsafe { resolve(head_module, "aaie_head_norm_quantize").unwrap_or_else(|_| std::ptr::null_mut()) };
    let h_logits = unsafe { resolve(head_module, "aaie_head_logits")? };
    let h_logits_wmma = if arch_is_rdna(&arch) {
        unsafe { resolve(head_module, "aaie_head_logits_wmma").unwrap_or_else(|_| std::ptr::null_mut()) }
    } else {
        std::ptr::null_mut()
    };
    let h_ce = unsafe { resolve(head_module, "aaie_head_ce")? };
    let h_bwd_dx = unsafe { resolve(head_module, "aaie_head_bwd_dx")? };
    let h_bwd_dw = unsafe { resolve(head_module, "aaie_head_bwd_dw")? };
    let h_bwd_dx_wmma = if arch_is_rdna(&arch) {
        unsafe { resolve(head_module, "aaie_head_bwd_dx_wmma").unwrap_or_else(|_| std::ptr::null_mut()) }
    } else {
        std::ptr::null_mut()
    };
    let h_bwd_dw_sk = unsafe { resolve(head_module, "aaie_head_bwd_dw_sk").unwrap_or_else(|_| std::ptr::null_mut()) };
    // The fused block module is optional like the head: a missing/older code object disables the
    // block path (CPU fallback) instead of failing the whole runtime.
    let blk = unsafe { load_block_kernels(&arch) };
    let optk = unsafe { load_opt_kernels(&arch) };
    let muk = unsafe { load_muon_kernels(&arch) };
    let stepk = unsafe { load_step_kernels(&arch) };
    let (wmma_module, wmma_gemm) = if arch_is_rdna(&arch) {
        unsafe { load_wmma_gemm(&arch) }
    } else {
        // CDNA has no wave32 WMMA builtin: handles stay null, scalar kernels run.
        (std::ptr::null_mut(), std::ptr::null_mut())
    };
    let mut stream: HipStream = std::ptr::null_mut();
    if unsafe { hipStreamCreate(&mut stream) } != HIP_SUCCESS {
        // Not fatal: the synchronous path below still works.
        stream = std::ptr::null_mut();
    }
    Ok(Runtime {
        module,
        ternary_gemm: func,
        bwd_module,
        bwd_input,
        gemm_tn,
        head_module,
        h_norm_quantize,
        h_quantize,
        h_logits,
        h_logits_wmma,
        h_ce,
        h_bwd_dx,
        h_bwd_dw,
        h_bwd_dx_wmma,
        h_bwd_dw_sk,
        device_name,
        warp_size,
        stream,
        force_sync: std::env::var("AAIE_HIP_SYNC").ok().as_deref() == Some("1"),
        arena: Mutex::new(Arena::empty()),
        decode_cache: Mutex::new(DecodeCache::empty()),
        decode_cache_blk: Mutex::new(DecodeCache::empty()),
        bwd_stage: Mutex::new(Stage::empty()),
        head: Mutex::new(HeadBuf::empty()),
        blk,
        opt_module: optk.module,
        opt_adamw: optk.adamw,
        opt_adamw8: optk.adamw8,
        opt_rowsum: optk.rowsum,
        opt_scale: optk.scale,
        opt_pack: optk.pack,
        opt_pack_codes: optk.pack_codes,
        muon_module: muk.module,
        muon_momentum: muk.momentum,
        muon_frob: muk.frob,
        muon_gram: muk.gram,
        muon_poly: muk.poly,
        muon_apply: muk.apply,
        muon_transpose: muk.transpose,
        muon_update: muk.update,
        opt_hyperball: muk.hyperball,
        opt_state: Mutex::new(OptState::empty()),
        blocks: Mutex::new(BlockBuf::empty()),
        wmma_module,
        wmma_gemm,
        step_module: stepk.module,
        st_rms_fwd: stepk.rms_fwd,
        st_rms_bwd_dx: stepk.rms_bwd_dx,
        st_rms_fwd_lds: stepk.rms_fwd_lds,
        st_rms_bwd_dx_lds: stepk.rms_bwd_dx_lds,
        st_rms_bwd_dw: stepk.rms_bwd_dw,
        st_embed_gather: stepk.embed_gather,
        st_embed_scatter: stepk.embed_scatter,
        st_axpy: stepk.axpy,
        st_partial_sq: stepk.partial_sq,
        st_scale: stepk.scale,
        st_seq_bump: stepk.seq_bump,
        st_scale_ptr: stepk.scale_ptr,
        st_clip_factor: stepk.clip_factor,
        step_buf: Mutex::new(StepBuf::empty()),
    })
}

/// Resolve one kernel symbol out of a loaded module.
pub(crate) unsafe fn resolve(module: HipModule, name: &str) -> Result<HipFunction, String> {
    let cname = CString::new(name).map_err(|_| "bad kernel name")?;
    let mut func: HipFunction = std::ptr::null_mut();
    if unsafe { hipModuleGetFunction(&mut func, module, cname.as_ptr()) } != HIP_SUCCESS {
        return Err(format!("{name} not found in module"));
    }
    Ok(func)
}

/// Whether a usable HIP device is present *and* `AAIE_USE_HIP=1`.
pub fn device_ready() -> bool {
    runtime().is_some()
}

/// Device description, if a device is in use.
pub fn device_label() -> Option<&'static str> {
    runtime().map(|r| r.device_name.as_str())
}
