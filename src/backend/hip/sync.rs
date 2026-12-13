// split from hip.rs
use super::*;
use super::head::{HEAD_DX_OFF, HEAD_TLOSS_OFF, HeadResident, head_run_res, try_head_step};
use super::init::{runtime};
use super::launch::{launch};
use super::runtime::{S_EVENT_NS, S_SYNC_NS, add, get};
pub fn event_timer_new() -> Option<HipEvent> {
    unsafe {
        let mut ev: HipEvent = std::ptr::null_mut();
        if hipEventCreate(&mut ev) == HIP_SUCCESS && !ev.is_null() { Some(ev) } else { None }
    }
}
pub fn event_timer_drop(ev: HipEvent) {
    if !ev.is_null() { unsafe { let _ = hipEventDestroy(ev); } }
}
pub fn event_record(ev: HipEvent) -> bool {
    let Some(rt) = runtime() else { return false };
    !ev.is_null() && unsafe { hipEventRecord(ev, rt.stream) == HIP_SUCCESS }
}
pub fn event_elapsed_ms(a: HipEvent, b: HipEvent) -> Option<f32> {
    if a.is_null() || b.is_null() { return None; }
    unsafe {
        if hipEventSynchronize(b) != HIP_SUCCESS { return None; }
        let mut ms = 0.0f32;
        if hipEventElapsedTime(&mut ms, a, b) == HIP_SUCCESS {
            add(S_EVENT_NS, (ms * 1_000_000.0) as u64);
            Some(ms)
        } else { None }
    }
}
/// Convenience: time `f` on the stream (enqueue f, bracket with events, sync end event).
/// Returns (value, elapsed_ms). Used by the training loop when AAIE_EVENT_TIMING=1.
pub fn timed_on_stream<R>(f: impl FnOnce() -> R) -> (R, Option<f32>) {
    // AAIE_NO_TIMED_SYNC=1 (bench probe): run f with no event bracket and no end-event
    // sync at all. timed_on_stream otherwise always hipEventSynchronizes the end event,
    // which waited ~1036 ms/step even when the step's own stream_sync was skipped.
    if std::env::var_os("AAIE_NO_TIMED_SYNC").is_some() {
        return (f(), None);
    }
    let a = event_timer_new();
    if let Some(ea) = a { event_record(ea); }
    let v = f();
    let b = event_timer_new();
    let mut ms = None;
    if let (Some(ea), Some(eb)) = (a, b) { event_record(eb); ms = event_elapsed_ms(ea, eb); }
    if let Some(ea) = a { event_timer_drop(ea); }
    if let Some(eb) = b { event_timer_drop(eb); }
    (v, ms)
}


/// Per-launch stage timing for decode (env `AAIE_STAGE_TIMING=1`): records events around
/// the launches of one block step / head and prints the split. Off by default.
pub(crate) fn stage_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AAIE_STAGE_TIMING").is_some())
}

pub(crate) struct StageTimer {
    pub(crate) evs: Vec<HipEvent>,
    pub(crate) marks: Vec<&'static str>,
}

impl StageTimer {
    pub(crate) fn new() -> Option<Self> {
        if !stage_timing_on() {
            return None;
        }
        let mut evs = Vec::new();
        for _ in 0..16 {
            evs.push(event_timer_new()?);
        }
        let mut t = Self { evs, marks: Vec::new() };
        t.mark0("start");
        Some(t)
    }
    pub(crate) fn mark0(&mut self, name: &'static str) {
        if let Some(&ev) = self.evs.get(self.marks.len()) {
            event_record(ev);
        }
        self.marks.push(name);
    }
    pub(crate) fn report(self, tag: &str) {
        if !stage_timing_on() {
            return;
        }
        let mut line = format!("{tag}:");
        for i in 1..self.marks.len() {
            if let (Some(a), Some(b)) = (self.evs.get(i - 1), self.evs.get(i)) {
                if let Some(ms) = event_elapsed_ms(*a, *b) {
                    line.push_str(&format!(" {}={:.3}ms", self.marks[i], ms));
                }
            }
        }
        eprintln!("{line}");
        for ev in self.evs {
            event_timer_drop(ev);
        }
    }
}

/// Steps-since-last-sync counter for the AAIE_SYNC_EVERY probe (bench-only): the blocking
/// sync is deferred and only every Nth step really waits, so the GPU pipeline stays fed.
pub(crate) static SYNC_PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Poll whether the shared stream has finished (HIP_SUCCESS) without waiting.
/// Only true once every queued kernel and transfer is done; used for the sync-wait probe.
pub fn stream_query() -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.stream.is_null() { return false; }
    (unsafe { hipStreamQuery(rt.stream) }) == HIP_SUCCESS
}

/// Readiness wait via device counter + pinned D2H poll (see AAIE_SYNC_D2H in stream_sync).
/// Returns false on any setup failure so the caller falls back to hipStreamSynchronize.
pub(crate) struct D2hCell(Option<(HipDevicePtr, *mut u32, std::sync::atomic::AtomicU32)>);
// SAFETY: the cell is process-lifetime and only touched through this probe on the
// training thread; the pinned pointer stays valid until process exit.
unsafe impl Send for D2hCell {}
unsafe impl Sync for D2hCell {}

/// The shared D2H readiness counter: device u32 + pinned host mirror + host-side seen value.
/// Allocated once, leaked for the process lifetime. `None` on allocation failure.
pub(crate) fn d2h_counter_cell() -> Option<&'static (HipDevicePtr, *mut u32, std::sync::atomic::AtomicU32)> {
    static CELL: std::sync::OnceLock<D2hCell> = std::sync::OnceLock::new();
    let cell = CELL.get_or_init(|| unsafe {
        let mut dev: HipDevicePtr = std::ptr::null_mut();
        if hipMalloc(&mut dev, 4) != HIP_SUCCESS || dev.is_null() { return D2hCell(None); }
        let mut host: *mut c_void = std::ptr::null_mut();
        if hipHostMalloc(&mut host, 4, 0) != HIP_SUCCESS || host.is_null() { let _ = hipFree(dev); return D2hCell(None); }
        let hp = host as *mut u32;
        *hp = 0;
        if hipMemcpy(dev, &0u32 as *const u32 as *const c_void, 4, HIP_MEMCPY_HOST_TO_DEVICE) != HIP_SUCCESS {
            let _ = hipFree(dev); let _ = hipFreeHost(host); return D2hCell(None);
        }
        D2hCell(Some((dev, hp, std::sync::atomic::AtomicU32::new(0))))
    });
    cell.0.as_ref()
}

pub(crate) fn stream_sync_d2h_probe() -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.stream.is_null() || rt.st_seq_bump.is_null() { return false; }
    let Some(&(dev, hp, ref seen)) = d2h_counter_cell() else { return false };
    // Resync host-side seen from the pinned mirror: after a previous probe timed out and
    // the caller fell back to hipStreamSynchronize, the stream has drained past the bumped
    // value, but `seen` was never advanced. Without this, want would re-target a value the
    // pinned mirror already holds and the probe would report ready immediately while the
    // stream still had work queued (bench73b: steps then blocked ~1.17 s at next launch).
    let pinned0 = unsafe { std::ptr::read_volatile(hp) };
    if seen.load(Ordering::Relaxed) < pinned0 { seen.store(pinned0, Ordering::Relaxed); }
    let want = seen.load(Ordering::Relaxed) + 1;
    unsafe {
        let mut p = dev;
        let mut args: [*mut c_void; 1] = [&mut p as *mut _ as *mut c_void];
        if !launch(rt, rt.st_seq_bump, (1, 1, 1), (1, 1, 1), &mut args) { return false; }
        if hipMemcpyAsync(hp as *mut c_void, dev, 4, HIP_MEMCPY_DEVICE_TO_HOST, rt.stream) != HIP_SUCCESS { return false; }
    }
    let spin0 = std::time::Instant::now();
    let dbg = std::env::var_os("AAIE_RESIDENT_DEBUG").is_some();
    if dbg { eprintln!("d2hsync: want={want} pinned_now={}", unsafe { std::ptr::read_volatile(hp) }); }
    loop {
        let v = unsafe { std::ptr::read_volatile(hp) };
        if v >= want { seen.store(want, Ordering::Relaxed); if dbg { eprintln!("d2hsync ok v={v} waited_ms={:.1}", spin0.elapsed().as_secs_f64() * 1e3); } return true; }
        if spin0.elapsed().as_secs_f64() > 5.0 { seen.store(v, Ordering::Relaxed); if dbg { eprintln!("d2hsync TIMEOUT want={want} pinned_now={v}"); } return false; }
        std::hint::spin_loop();
    }
}

pub fn stream_sync() -> bool {
    // AAIE_SYNC_D2H=1: wait for stream readiness via a device sequence counter instead of
    // hipStreamSynchronize. Bench (session 52): the blocking sync waits ~1030 ms/step while
    // the step's device timeline (hipEvent) is ~73 ms — the readiness notification, not the
    // work, is the cost. A 1-thread bump kernel + 4-byte async D2H into pinned memory,
    // enqueued on the same stream, is ordered after all prior work; polling the pinned host
    // value until it reaches the bumped sequence proves the stream passed this point.
    // Falls back to the blocking sync on any setup failure (never spins forever).
    if std::env::var_os("AAIE_SYNC_D2H").is_some() {
        let t0 = Instant::now();
        let ok_d2h = stream_sync_d2h_probe();
        add(S_SYNC_NS, t0.elapsed().as_nanos() as u64);
        if ok_d2h { return true; }
        // fall through to the historical blocking sync below
    }
    // AAIE_SYNC_EVERY=N (bench-only): skip the blocking wait for N-1 of N calls. Ordering on
    // the single stream still guarantees correctness; host reads must only happen after a
    // real (non-skipped) sync.
    if let Some(n) = std::env::var("AAIE_SYNC_EVERY").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&n| n > 1) {
        let c = SYNC_PENDING.fetch_add(1, Ordering::Relaxed) + 1;
        if c % n != 0 { return true; }
    }
    let Some(rt) = runtime() else { return false };
    if rt.stream.is_null() {
        return unsafe { hipDeviceSynchronize() } == HIP_SUCCESS;
    }
    let t = Instant::now();
    // AAIE_SYNC_EVENT=1: wait on an end event instead of hipStreamSynchronize. Bench-only
    // A/B for the ~1 s host wait seen after opt launches in nonfused steps (event wall
    // ~73 ms vs stream-sync wall ~1035 ms); default keeps the historical stream sync.
    // AAIE_SYNC_EVENTPOLL=1: spin on hipEventQuery of an end event instead of a blocking
    // sync. Bench-only A/B: blocking syncs wait ~1033 ms while the step's device timeline
    // (hipEvent) is ~73 ms; hipStreamQuery never reports ready within 5 s on this driver.
    if std::env::var_os("AAIE_SYNC_EVENTPOLL").is_some() {
        if let Some(ev) = event_timer_new() {
            if event_record(ev) {
                let spin0 = std::time::Instant::now();
                let mut code = -1;
                let ready = loop {
                    code = unsafe { hipEventQuery(ev) };
                    if code == HIP_SUCCESS { break true; }
                    if spin0.elapsed().as_secs_f64() > 5.0 { break false; }
                    std::thread::yield_now();
                };
                if std::env::var_os("AAIE_RESIDENT_DEBUG").is_some() {
                    eprintln!("eventpoll ready={ready} code={code} waited_ms={:.1}", spin0.elapsed().as_secs_f64() * 1e3);
                }
                let ok_ev = ready || unsafe { hipEventSynchronize(ev) } == HIP_SUCCESS;
                event_timer_drop(ev);
                add(S_SYNC_NS, t.elapsed().as_nanos() as u64);
                return ok_ev;
            }
            event_timer_drop(ev);
        }
        return false;
    }
    // AAIE_SYNC_POLL=1: spin on hipStreamQuery instead of a blocking sync. Bench-only A/B:
    // the blocking hipStreamSynchronize waits ~1033 ms while the whole step's device work
    // (hipEvent) is ~73 ms and the opt tail is ~1.8 ms.
    if std::env::var_os("AAIE_SYNC_POLL").is_some() {
        let spin0 = std::time::Instant::now();
        let ok_poll = loop {
            if (unsafe { hipStreamQuery(rt.stream) }) == HIP_SUCCESS { break true; }
            if spin0.elapsed().as_secs_f64() > 5.0 { break false; }
            std::hint::spin_loop();
        };
        add(S_SYNC_NS, t.elapsed().as_nanos() as u64);
        return ok_poll;
    }
    let ok = if std::env::var_os("AAIE_SYNC_EVENT").is_some() {
        match event_timer_new() {
            Some(ev) => {
                let rec = event_record(ev);
                let synced = rec && unsafe { hipEventSynchronize(ev) } == HIP_SUCCESS;
                event_timer_drop(ev);
                synced
            }
            None => false,
        }
    } else {
        (unsafe { hipStreamSynchronize(rt.stream) } == HIP_SUCCESS)
    };
    add(S_SYNC_NS, t.elapsed().as_nanos() as u64);
    ok
}

/// Scale the whole flat grad buffer by `f` on the stream (the 1/batch factor).
pub fn opt_scale_grads(f: f32) -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.st_scale.is_null() {
        return false;
    }
    let Ok(st) = rt.opt_state.lock() else { return false };
    if !st.seeded || st.n == 0 {
        return false;
    }
    unsafe {
        let mut p_g = st.dev_g;
        let mut fv = f;
        let mut n_l = st.n as i64;
        let mut args: [*mut c_void; 3] = [
            &mut p_g as *mut _ as *mut c_void,
            &mut fv as *mut _ as *mut c_void,
            &mut n_l as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_scale, ((st.n.div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args)
    }
}

/// Prepare the step buffer for a whole batch step (`nseq` sequences of `tokens` each) and
/// zero the per-sequence tloss accumulator segment. Returns false on failure.
pub fn step_prepare_batch(tokens: usize, dim: usize, nseq: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.st_scale.is_null() {
        return false;
    }
    let Ok(mut sb) = rt.step_buf.lock() else { return false };
    unsafe {
        if !sb.prepare(tokens, dim, nseq) || sb.dev.is_null() {
            return false;
        }
        let mut p_t = (sb.dev as *mut u8).add(sb.off_tloss) as HipDevicePtr;
        let mut z = 0.0f32;
        // Zeroing tloss by kernel launch only enqueues the work; the buffer may contain
        // stale values until the stream reaches it. Prepare must not free/grow ids_host
        // here: nothing about the ids layout changes in this call.
        let mut n_l = (tokens * nseq) as i64;
        let mut args: [*mut c_void; 3] = [
            &mut p_t as *mut _ as *mut c_void,
            &mut z as *mut _ as *mut c_void,
            &mut n_l as *mut _ as *mut c_void,
        ];
        launch(rt, rt.st_scale, (((tokens * nseq).div_ceil(256)) as u32, 1, 1), (256, 1, 1), &mut args)
    }
}

/// After a sequence's head launch, copy its per-token losses from the head buffer into the
/// step buffer's segment `seq`. Stream-ordered (device-to-device async copy), no sync.
pub fn step_copy_tloss(seq: usize, tokens: usize) -> bool {
    let Some(rt) = runtime() else { return false };
    let src = head_tloss_dev_ptr();
    if src.is_null() {
        return false;
    }
    let Ok(sb) = rt.step_buf.lock() else { return false };
    if sb.dev.is_null() {
        return false;
    }
    unsafe {
        let dst = (sb.dev as *mut u8).add(sb.off_tloss + seq * tokens * 4) as *mut c_void;
        // kind 3 = device-to-device
        hipMemcpyAsync(dst, src, tokens * 4, 3, rt.stream) == HIP_SUCCESS
    }
}

/// Async tloss download for the D2H-sync path: enqueue the copy into pinned memory and
/// wait for stream readiness via the sequence counter (no blocking hipMemcpy, no
/// hipStreamSynchronize). Returns false on any failure; caller falls back to the blocking
/// download. The copy is enqueued after all tloss writes, so readiness implies the data.
pub fn step_download_tloss_d2h(out: &mut [f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    if rt.stream.is_null() || rt.st_seq_bump.is_null() { return false; }
    // Pinned staging, grown only, process lifetime.
    struct PinCell(Option<(*mut f32, usize)>);
    unsafe impl Send for PinCell {}
    unsafe impl Sync for PinCell {}
    static PIN: std::sync::OnceLock<std::sync::Mutex<PinCell>> = std::sync::OnceLock::new();
    let mutex = PIN.get_or_init(|| std::sync::Mutex::new(PinCell(None)));
    let Ok(mut cell) = mutex.lock() else { return false };
    let need = out.len().max(1);
    let (host, cap) = match cell.0 {
        Some((p, c)) if c >= need => (p, c),
        Some((p, c)) => {
            unsafe { let _ = hipFreeHost(p as *mut c_void); }
            let mut np: *mut c_void = std::ptr::null_mut();
            if unsafe { hipHostMalloc(&mut np, need * 4, 0) } != HIP_SUCCESS || np.is_null() { cell.0 = None; return false; }
            cell.0 = Some((np as *mut f32, need));
            (np as *mut f32, need)
        }
        None => {
            let mut np: *mut c_void = std::ptr::null_mut();
            unsafe {
                if hipHostMalloc(&mut np, need * 4, 0) != HIP_SUCCESS || np.is_null() { return false; }
            }
            cell.0 = Some((np as *mut f32, need));
            (np as *mut f32, need)
        }
    };
    let _ = cap;
    let (dev_s, want) = {
        let Ok(sb) = rt.step_buf.lock() else { return false };
        if sb.dev.is_null() || (out.len() * 4 > sb.need.saturating_sub(sb.off_tloss) && !out.is_empty()) { return false; }
        let src = unsafe { (sb.dev as *mut u8).add(sb.off_tloss) as *const c_void };
        // bump counter cell (same one stream_sync_d2h_probe uses via its own static — here we
        // need the SAME device counter; obtain it through the probe helper's cell accessor)
        match d2h_counter_cell() {
            Some((dev, _hp, _seen)) => (src, dev),
            None => return false,
        }
    };
    let _ = want;
    // Enqueue bump + D2H tloss + D2H counter, then poll the pinned counter.
    let (counter_dev, _hp) = match d2h_counter_cell() { Some((d, hp, _)) => (*d, *hp), None => return false };
    // Derive the wait target from the pinned mirror itself (authoritative device value),
    // not from host-side `seen`: after a timed-out probe + fallback sync, `seen` can lag.
    let before0 = match d2h_counter_cell() { Some((_, hp2, _)) => unsafe { std::ptr::read_volatile(*hp2) }, None => return false };
    unsafe {
        let mut p = counter_dev;
        let mut args: [*mut c_void; 1] = [&mut p as *mut _ as *mut c_void];
        if !launch(rt, rt.st_seq_bump, (1, 1, 1), (1, 1, 1), &mut args) { return false; }
        if hipMemcpyAsync(host as *mut c_void, dev_s, out.len() * 4, HIP_MEMCPY_DEVICE_TO_HOST, rt.stream) != HIP_SUCCESS { return false; }
        if hipMemcpyAsync(_hp as *mut c_void, counter_dev as *const c_void, 4, HIP_MEMCPY_DEVICE_TO_HOST, rt.stream) != HIP_SUCCESS { return false; }
    }
    // Poll pinned counter until it passes the pre-bump value + 1.
    if let Some((_, hp_ref, seen)) = d2h_counter_cell() { let hp = *hp_ref;
        let before = before0;
        let spin0 = std::time::Instant::now();
        loop {
            let v = unsafe { std::ptr::read_volatile(hp) };
            if v > before { seen.store(v, Ordering::Relaxed); break; }
            if spin0.elapsed().as_secs_f64() > 5.0 { seen.store(v, Ordering::Relaxed); return false; }
            std::hint::spin_loop();
        }
    }
    if !out.is_empty() {
        unsafe { std::ptr::copy_nonoverlapping(host, out.as_mut_ptr(), out.len()); }
    }
    true
}

/// Download the accumulated per-token losses (nseq * tokens floats) after the step sync.
pub fn step_download_tloss(out: &mut [f32]) -> bool {
    let Some(rt) = runtime() else { return false };
    let Ok(sb) = rt.step_buf.lock() else { return false };
    if sb.dev.is_null() || out.len() * 4 > sb.need.saturating_sub(sb.off_tloss) && out.len() > 0 {
        // length guard only against a stale (smaller) buffer
        if out.is_empty() {
            return true;
        }
        return false;
    }
    unsafe {
        hipMemcpy(
            out.as_mut_ptr() as *mut c_void,
            (sb.dev as *mut u8).add(sb.off_tloss) as *const c_void,
            out.len() * 4,
            HIP_MEMCPY_DEVICE_TO_HOST,
        ) == HIP_SUCCESS
    }
}

/// Device pointer of the fused head's `tloss` segment (valid for the head's current layout).
pub fn head_tloss_dev_ptr() -> HipDevicePtr {
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    // SAFETY: the head buffer pointer is stable once grown; the training loop calls this
    // between enqueues on one thread, and the lock is only ever held during a head call.
    let Ok(buf) = rt.head.try_lock() else { return std::ptr::null_mut() };
    if buf.dev.is_null() {
        return std::ptr::null_mut();
    }
    let off = HEAD_TLOSS_OFF.with(|c| c.get());
    unsafe { (buf.dev as *mut u8).add(off) as HipDevicePtr }
}

/// Device pointer of the fused head's `dx` segment for the LAST resident head call, and the
/// download-region host base used by the deferred path. The dx lives in the head device
/// buffer at `dev_off_dx` of the last layout.
/// SAFETY: the caller must have just run a resident head with this shape on this thread.
pub fn head_dx_ptr(tokens: usize, dim: usize, _vocab: usize) -> HipDevicePtr {
    let _ = (tokens, dim);
    let Some(rt) = runtime() else { return std::ptr::null_mut() };
    let Ok(buf) = rt.head.try_lock() else { return std::ptr::null_mut() };
    if buf.dev.is_null() {
        return std::ptr::null_mut();
    }
    let off = HEAD_DX_OFF.with(|c| c.get());
    unsafe { (buf.dev as *mut u8).add(off) as HipDevicePtr }
}

/// Resident head step: like [`try_head_step`] but reads `x`/`codes` from device pointers and
/// optionally accumulates `dW` into a device buffer, without synchronizing when deferred.
/// Returns `Some(())` on a successful enqueue.
pub fn try_head_step_res(
    w: &TernaryWeights,
    x: &Tensor,
    targets: &[u32],
    res: &HeadResident,
) -> Option<()> {
    head_run_res(w, x, targets, true, Some(res)).map(|_| ())
}
