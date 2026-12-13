//! Scoped wall-clock timers for the training step.
//!
//! There is no external profiler on this machine (RGP is not installed, `rocprof` is Linux only),
//! so the only honest way to say "this part is hot" is to time the parts. Timers are off by
//! default and cost nothing when off: every call site is `let _p = profile::scope(Part::X);`.
//!
//! Turn them on with `AAIE_TIMERS=1`. `aaie train-text` then prints one line per part with total
//! milliseconds and the share of the measured time.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Parts of one training step that are worth separating.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    MixerFwd = 0,
    MixerBwd,
    MlpFwd,
    MlpBwd,
    NormFwd,
    NormBwd,
    HeadFwd,
    HeadBwd,
    Loss,
    Opt,
    Requant,
}

/// Every part, in report order.
pub const PARTS: [Part; 11] = [
    Part::MixerFwd,
    Part::MixerBwd,
    Part::MlpFwd,
    Part::MlpBwd,
    Part::NormFwd,
    Part::NormBwd,
    Part::HeadFwd,
    Part::HeadBwd,
    Part::Loss,
    Part::Opt,
    Part::Requant,
];

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Part::MixerFwd => "mixer forward",
            Part::MixerBwd => "mixer backward",
            Part::MlpFwd => "mlp forward",
            Part::MlpBwd => "mlp backward",
            Part::NormFwd => "rmsnorm forward",
            Part::NormBwd => "rmsnorm backward",
            Part::HeadFwd => "head forward",
            Part::HeadBwd => "head backward",
            Part::Loss => "cross-entropy",
            Part::Opt => "optimizer",
            Part::Requant => "ternary requant",
        }
    }
}

fn slots() -> &'static [AtomicU64; 11] {
    static S: OnceLock<[AtomicU64; 11]> = OnceLock::new();
    S.get_or_init(|| {
        [
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ]
    })
}

/// Are timers on (`AAIE_TIMERS` set)?
pub fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var_os("AAIE_TIMERS").is_some())
}

/// RAII timer. Does nothing when timers are off.
pub struct Scope {
    part: Part,
    start: Instant,
}

/// Start a timer for `part`, if timers are enabled.
pub fn scope(part: Part) -> Option<Scope> {
    if enabled() {
        Some(Scope {
            part,
            start: Instant::now(),
        })
    } else {
        None
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos() as u64;
        slots()[self.part as usize].fetch_add(ns, Ordering::Relaxed);
    }
}

/// Zero every counter.
pub fn reset() {
    for s in slots() {
        s.store(0, Ordering::Relaxed);
    }
}

/// Total milliseconds per part, in report order.
pub fn report() -> Vec<(&'static str, f64)> {
    PARTS
        .iter()
        .map(|&p| (p.name(), slots()[p as usize].load(Ordering::Relaxed) as f64 / 1e6))
        .collect()
}
