use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

const MAX_DISTINCT: usize = 65_536;

#[derive(Default)]
struct Demand {
    requests: u64,
    repeats: u64,
    handles: HashSet<u64>,
    truncated: bool,
}

impl Demand {
    fn observe(&mut self, handle: u64, repeated: bool, cap: usize) {
        self.requests = self.requests.saturating_add(1);
        self.repeats = self.repeats.saturating_add(u64::from(repeated));
        if self.handles.len() < cap {
            self.handles.insert(handle);
        } else if !self.handles.contains(&handle) {
            self.truncated = true;
        }
    }

    fn drain(&mut self) -> (u64, u64, usize, bool) {
        let snapshot = (self.requests, self.repeats, self.handles.len(), self.truncated);
        self.requests = 0;
        self.repeats = 0;
        self.handles.clear();
        self.truncated = false;
        snapshot
    }
}

fn enabled_for(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DESC_STATS").ok().as_deref()))
}

fn stats() -> &'static Mutex<Demand> {
    static STATS: OnceLock<Mutex<Demand>> = OnceLock::new();
    STATS.get_or_init(|| Mutex::new(Demand::default()))
}

pub(crate) fn observe(handle: u64, repeated: bool) {
    if enabled() {
        stats().lock().unwrap_or_else(|e| e.into_inner()).observe(handle, repeated, MAX_DISTINCT);
    }
}

pub(crate) fn report(frames: f64) {
    if !enabled() {
        return;
    }
    let (requests, repeated_without_refill, distinct_bases, truncated) =
        stats().lock().unwrap_or_else(|e| e.into_inner()).drain();
    tracing::info!(
        frames,
        requests,
        repeated_without_refill,
        distinct_bases,
        truncated,
        "title descriptor table demand (LARP_DESC_STATS)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demand_is_bounded_and_intervals_do_not_mix() {
        let mut d = Demand::default();
        d.observe(10, false, 2);
        d.observe(10, true, 2);
        d.observe(20, false, 2);
        d.observe(20, true, 2);
        assert_eq!(d.handles.len(), 2);
        assert!(!d.truncated);
        d.observe(30, false, 2);
        assert_eq!(d.drain(), (5, 2, 2, true));
        assert_eq!(d.drain(), (0, 0, 0, false));
        d.observe(30, false, 2);
        assert_eq!(d.drain(), (1, 0, 1, false));
    }

    #[test]
    fn demand_is_explicit_opt_in() {
        for value in [None, Some(""), Some("0"), Some("on"), Some("garbage")] {
            assert!(!enabled_for(value));
        }
        assert!(enabled_for(Some("1")));
    }
}
