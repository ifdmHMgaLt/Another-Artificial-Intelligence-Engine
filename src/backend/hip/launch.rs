// split from hip.rs
use super::*;
use super::init::{Runtime};
use super::runtime::{S_KERNEL_NS, add};
use super::step::{wmma_allowed};
pub(crate) fn wmma_block_launch(
    rt: &Runtime,
    scalar: HipFunction,
    wmma: HipFunction,
    tokens: usize,
    rows: usize,
    cols: usize,
) -> (HipFunction, (u32, u32, u32), (u32, u32, u32)) {
    let _ = rt;
    if !wmma.is_null() && tokens % 16 == 0 && rows % 32 == 0 && cols % 16 == 0 && wmma_allowed() {
        // 2x2 multitile: 4 waves per block cover 16 tokens x 32 rows, B tiles shared.
        (
            wmma,
            ((rows / 32) as u32, (tokens / 16) as u32, 1),
            (128, 1, 1),
        )
    } else if !wmma.is_null() && tokens % 8 == 0 && rows % 16 == 0 && cols % 16 == 0 && wmma_allowed() {
        (
            wmma,
            ((rows / 16) as u32, (tokens / 8) as u32, 1),
            (32, 1, 1),
        )
    } else {
        (scalar, ((tokens * rows).div_ceil(256) as u32, 1, 1), (256, 1, 1))
    }
}

/// Launch one kernel on the shared stream.
pub(crate) static LAUNCH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) unsafe fn launch(
    rt: &Runtime,
    func: HipFunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &mut [*mut c_void],
) -> bool {
    let launch_seq = LAUNCH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    // Bench probe (AAIE_LAUNCH_TRACE=1): wall time of this single launch call. Launch submit
    // is normally microseconds; a ~1 s launch means the stream queue is back-pressuring.
    let __lt = if std::env::var_os("AAIE_LAUNCH_TRACE").is_some() { Some(std::time::Instant::now()) } else { None };
    // SAFETY: the caller passes device pointers of buffers that the head arena keeps alive; the
    // status is checked by every caller.
    unsafe {
        let t = Instant::now();
        let status = hipModuleLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            0,
            rt.stream,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        add(S_KERNEL_NS, t.elapsed().as_nanos() as u64);
        if let Some(__t0) = __lt { let __ms = __t0.elapsed().as_secs_f64() * 1e3; if __ms > 1.0 || status != HIP_SUCCESS { eprintln!("slowlaunch seq={launch_seq} wall={__ms:.1}ms grid={grid:?} block={block:?} fn={func:p} status={status}"); } }
        if status != HIP_SUCCESS && std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {
            let (mut fr, mut tot) = (0usize, 0usize);
            let mst = unsafe { hipMemGetInfo(&mut fr, &mut tot) };
            let b = &rt.blk;
            let who = if func == b.rms_fwd { "blk.rms_fwd" }
                else if func == b.rms_fwd_lds { "blk.rms_fwd_lds" }
                else if func == b.mixer_zv { "blk.mixer_zv" }
                else if func == b.fwht_gain { "blk.fwht_gain" }
                else if func == b.fwht_gain_lds { "blk.fwht_gain_lds" }
                else if func == b.add2 { "blk.add2" }
                else if func == b.quantize { "blk.quantize" }
                else if func == rt.st_embed_gather { "st.embed_gather" }
                else if func == rt.st_scale { "st.scale" }
                else if func == rt.st_axpy { "st.axpy" }
                else if func == rt.st_rms_fwd { "st.rms_fwd" }
                else if func == rt.st_rms_fwd_lds { "st.rms_fwd_lds" }
                else { "?" };
            eprintln!("launch fail seq={launch_seq} fn={func:p} who={who} hip={status} grid={grid:?} block={block:?} meminfo_st={mst} free_mb={} total_mb={}", fr / (1 << 20), tot / (1 << 20));
        }
        status == HIP_SUCCESS
    }
}
