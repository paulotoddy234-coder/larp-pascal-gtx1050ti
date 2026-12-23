use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

struct Capture {
    file: BufWriter<std::fs::File>,
    phase_path: std::path::PathBuf,
    start: Instant,
    sampled: Option<Instant>,
    failed: bool,
    phases: Option<BufWriter<std::fs::File>>,
    phases_failed: bool,
    cpu_path: std::path::PathBuf,
    cpu: Option<BufWriter<std::fs::File>>,
    cpu_failed: bool,
}

static CAPTURE: OnceLock<Option<Mutex<Capture>>> = OnceLock::new();
static NATIVE_PRESENT: AtomicU64 = AtomicU64::new(0);
static GENERATED_PRESENT: AtomicU64 = AtomicU64::new(0);
static FAILED_PRESENT: AtomicU64 = AtomicU64::new(0);

fn present_counts() -> [u64; 3] {
    [&NATIVE_PRESENT, &GENERATED_PRESENT, &FAILED_PRESENT].map(|v| v.load(Relaxed))
}

fn present_delta(before: [u64; 3], after: [u64; 3]) -> [u64; 3] {
    std::array::from_fn(|i| after[i].saturating_sub(before[i]))
}

pub(crate) fn report_presents() {
    static PREVIOUS: Mutex<Option<(Instant, [u64; 3])>> = Mutex::new(None);
    let now = Instant::now();
    let counts = present_counts();
    let mut previous = PREVIOUS.lock().unwrap_or_else(|e| e.into_inner());
    let Some((last, before)) = *previous else {
        *previous = Some((now, counts));
        return;
    };
    let elapsed = now.duration_since(last).as_secs_f64();
    if elapsed < 4.0 { return; }
    *previous = Some((now, counts));
    let [native, generated, nonzero] = present_delta(before, counts);
    if generated == 0 && nonzero == 0 && crate::dlssfg::generated_each() == 0 { return; }
    tracing::info!(
        elapsed_s = format_args!("{elapsed:.3}"),
        native_present_ok = native,
        generated_present_ok = generated,
        present_nonzero = nonzero,
        native_present_fps = format_args!("{:.1}", native as f64 / elapsed),
        generated_present_fps = format_args!("{:.1}", generated as f64 / elapsed),
        application_present_fps = format_args!("{:.1}", (native + generated) as f64 / elapsed),
        "application swap-chain presents (not compositor/display FPS)"
    );
}

#[test]
fn present_delta_keeps_native_and_generated_separate() {
    assert_eq!(present_delta([100, 50, 2], [240, 183, 3]), [140, 133, 1]);
    assert_eq!(present_delta([100, 50, 2], [0, 0, 0]), [0, 0, 0]);
}

pub(crate) fn present_result(generated: bool, result: i32) {
    let counter = if result != 0 { &FAILED_PRESENT } else if generated { &GENERATED_PRESENT } else { &NATIVE_PRESENT };
    counter.fetch_add(1, Relaxed);
}

#[cfg(test)]
#[test]
fn successful_present_counts_exclude_nonzero_status() {
    let before = [NATIVE_PRESENT.load(Relaxed), GENERATED_PRESENT.load(Relaxed), FAILED_PRESENT.load(Relaxed)];
    present_result(false, 0);
    present_result(true, 0);
    present_result(true, -1);
    present_result(false, 1);
    assert_eq!([NATIVE_PRESENT.load(Relaxed), GENERATED_PRESENT.load(Relaxed), FAILED_PRESENT.load(Relaxed)], [before[0]+1,before[1]+1,before[2]+2]);
}

static FAST: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static MESH_SCOPED: AtomicU64 = AtomicU64::new(0);
static MESH_PRUNED: AtomicU64 = AtomicU64::new(0);
static MESH_INDEXED: AtomicU64 = AtomicU64::new(0);
static MESH_FUSED: AtomicU64 = AtomicU64::new(0);
const CPU_NAMES: [&str; 12] = [
    "submission", "plan_card_order", "late_blocked", "copyback_record",
    "mesh_batch_record", "heap_upload_send", "descriptor_sweep",
    "sendprep_plan", "list_recycle", "mip_maintenance", "heap_pick_pass", "tile_order_submit",
];
const CPU_SHARDS: usize = 32;
#[repr(align(64))]
struct CpuCounters {
    ns: [AtomicU64; CPU_NAMES.len()],
    calls: [AtomicU64; CPU_NAMES.len()],
}

impl CpuCounters {
    const fn new() -> Self {
        Self {
            ns: [const { AtomicU64::new(0) }; CPU_NAMES.len()],
            calls: [const { AtomicU64::new(0) }; CPU_NAMES.len()],
        }
    }

    fn add(&self, phase: usize, ns: u64) {
        self.ns[phase].fetch_add(ns, Relaxed);
        self.calls[phase].fetch_add(1, Relaxed);
    }
}

static CPU_COUNTERS: [CpuCounters; CPU_SHARDS] = [const { CpuCounters::new() }; CPU_SHARDS];
static NEXT_CPU_SHARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
thread_local! {
    static CPU_SHARD: usize = NEXT_CPU_SHARD.fetch_add(1, Relaxed) % CPU_SHARDS;
}

fn cpu_totals(counters: &[CpuCounters], phase: usize) -> (u64, u64) {
    counters.iter().fold((0u64, 0u64), |(ns, calls), shard| (
        ns.saturating_add(shard.ns[phase].load(Relaxed)),
        calls.saturating_add(shard.calls[phase].load(Relaxed)),
    ))
}

#[test]
fn cpu_shard_totals_preserve_cumulative_counts() {
    let counters = [CpuCounters::new(), CpuCounters::new()];
    counters[0].add(4, 100);
    counters[0].add(4, 200);
    counters[1].add(4, 40);
    counters[1].add(1, 70);
    assert_eq!(cpu_totals(&counters, 4), (340, 3));
    assert_eq!(cpu_totals(&counters, 1), (70, 1));
    assert_eq!(cpu_totals(&counters, 2), (0, 0));
}

fn capture_requested() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LARP_BENCH_CSV").is_some())
}

pub(crate) fn cpu_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LARP_BENCH_CPU").is_some_and(|v| v == "1") && capture_requested())
}

#[derive(Clone, Copy)]
pub(crate) enum CpuPhase {
    Submission, Plan, Blocked, Copyback, Mesh, Upload, DescriptorSweep,
    SendPrep, ListRecycle, MipMaintenance, HeapPick, TileOrder,
}

#[test]
fn cpu_phase_names_cover_every_counter_in_order() {
    assert_eq!(CPU_NAMES.len(), CpuPhase::TileOrder as usize + 1);
    assert_eq!(CPU_NAMES[CpuPhase::Submission as usize], "submission");
    assert_eq!(CPU_NAMES[CpuPhase::TileOrder as usize], "tile_order_submit");
}

pub(crate) struct CpuZone {
    phase: usize,
    started: Option<Instant>,
}

pub(crate) fn cpu_zone(phase: CpuPhase) -> CpuZone {
    CpuZone { phase: phase as usize, started: cpu_enabled().then(Instant::now) }
}

impl Drop for CpuZone {
    fn drop(&mut self) {
        if let Some(start) = self.started {
            let ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let shard = CPU_SHARD.try_with(|&shard| shard).unwrap_or(0);
            CPU_COUNTERS[shard].add(self.phase, ns);
        }
    }
}

fn cpu_sample(c: &mut Capture, elapsed: u128) {
    if !cpu_enabled() || c.cpu_failed { return; }
    let result = (|| -> std::io::Result<()> {
        if c.cpu.is_none() {
            let mut file = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&c.cpu_path)?);
            writeln!(file, "elapsed_us,phase,total_ns,total_calls")?;
            c.cpu = Some(file);
        }
        let file = c.cpu.as_mut().unwrap();
        for (i, name) in CPU_NAMES.iter().enumerate() {
            let (ns, calls) = cpu_totals(&CPU_COUNTERS, i);
            writeln!(file, "{elapsed},{name},{ns},{calls}")?;
        }
        file.flush()
    })();
    if let Err(error) = result {
        c.cpu_failed = true;
        tracing::warn!(%error, "benchmark CPU phase capture failed");
    }
}


pub(crate) fn fast_draw() {
    if capture_requested() { FAST.fetch_add(1, Relaxed); }
}

pub(crate) fn dropped_draw() {
    if capture_requested() { DROPPED.fetch_add(1, Relaxed); }
}

pub(crate) fn mesh_scoped_barrier() {
    if capture_requested() { MESH_SCOPED.fetch_add(1, Relaxed); }
}

pub(crate) fn mesh_pruned_draw() { if capture_requested() { MESH_PRUNED.fetch_add(1, Relaxed); } }
pub(crate) fn mesh_indexed_draw() { if capture_requested() { MESH_INDEXED.fetch_add(1, Relaxed); } }
pub(crate) fn mesh_fused_draw() { if capture_requested() { MESH_FUSED.fetch_add(1, Relaxed); } }

fn capture() -> Option<&'static Mutex<Capture>> {
    CAPTURE.get_or_init(|| {
        let path = std::env::var_os("LARP_BENCH_CSV")?;
        let mut file = BufWriter::new(match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => file,
            Err(error) => {
                tracing::warn!(?path, %error, "benchmark capture not opened");
                return None;
            }
        });
        if writeln!(file, "elapsed_us,window,frame_us,local_used_bytes,local_budget_bytes,shared_used_bytes,fast_draws_total,dropped_draws_total,mesh_scoped_barriers_total,mesh_pruned_draws_total,mesh_indexed_draws_total,mesh_fused_draws_total,native_present_ok_total,generated_present_ok_total,present_nonzero_total,submission_prepare_us,submission_pre_prepare_us,submission_wait_us,present_call_us,framegen_call_us,thin_wait_us,reflex_wait_us,pacer_wait_us,heapfeed_us,pso_wait_us").and_then(|_| file.flush()).is_err() {
            tracing::warn!(?path, "benchmark CSV header could not be written");
            return None;
        }
        Some(Mutex::new(Capture { file, phase_path: std::path::PathBuf::from(&path).with_extension("phases.csv"), start: Instant::now(), sampled: None, failed: false, phases: None, phases_failed: false, cpu_path: std::path::PathBuf::from(path).with_extension("cpu.csv"), cpu: None, cpu_failed: false }))
    }).as_ref()
}

// Keep the benchmark CSV schema stable; additional host hitch categories
// are sampled by the runtime but are not appended to the existing columns.
pub(crate) fn record(
    window: usize,
    now: Instant,
    interval: Duration,
    hitch: [u64; crate::host::HITCH_RESIDENCY + 1],
) {
    let Some(capture) = capture() else { return };
    let mut c = capture.lock().unwrap_or_else(|e| e.into_inner());
    if c.failed { return; }
    let sample = c.sampled.is_none_or(|last| now.saturating_duration_since(last) >= Duration::from_secs(1));
    let elapsed = now.saturating_duration_since(c.start).as_micros();
    let interval = interval.as_micros();
    let memory = if sample {
        c.sampled = Some(now);
        crate::host::host_if_initialized().and_then(|h| h.video_memory_groups())
    } else { None };
    if sample { cpu_sample(&mut c, elapsed); }
    let fast = FAST.load(Relaxed);
    let dropped = DROPPED.load(Relaxed);
    let scoped = MESH_SCOPED.load(Relaxed);
    let pruned = MESH_PRUNED.load(Relaxed);
    let indexed = MESH_INDEXED.load(Relaxed);
    let fused = MESH_FUSED.load(Relaxed);
    let native = NATIVE_PRESENT.load(Relaxed);
    let generated = GENERATED_PRESENT.load(Relaxed);
    let nonzero = FAILED_PRESENT.load(Relaxed);
    let profiling = cpu_enabled();
    let written = (|| -> std::io::Result<()> {
        match memory {
            Some([local, shared]) => write!(c.file, "{elapsed},{window},{interval},{},{},{},{fast},{dropped},{scoped},{pruned},{indexed},{fused},{native},{generated},{nonzero}", local[1], local[0], shared[1])?,
            None => write!(c.file, "{elapsed},{window},{interval},,,,{fast},{dropped},{scoped},{pruned},{indexed},{fused},{native},{generated},{nonzero}")?,
        }
        if profiling {
            use crate::host::*;
            for index in [HITCH_PREP, HITCH_PRE_PREP, HITCH_GPU_WAIT, HITCH_PRESENT, HITCH_DLSSFG,
                HITCH_THIN_WAIT, HITCH_REFLEX, HITCH_FRAME_WAIT, HITCH_HEAPFEED, HITCH_PSO_WAIT] {
                write!(c.file, ",{}", hitch[index])?;
            }
        } else {
            write!(c.file, ",,,,,,,,,,")?;
        }
        writeln!(c.file)
    })();
    if written.and_then(|_| if sample { c.file.flush() } else { Ok(()) }).is_err() {
        c.failed = true;
        tracing::warn!("benchmark capture failed; results are incomplete");
    }
}

pub(crate) fn phases(frames: f64, data: &[(f64, f64, f64, String)]) {
    let Some(capture) = capture() else { return };
    let mut c = capture.lock().unwrap_or_else(|e| e.into_inner());
    if c.failed || c.phases_failed || data.is_empty() { return; }
    let elapsed = c.start.elapsed().as_micros();
    let result = (|| -> std::io::Result<()> {
        if c.phases.is_none() {
            let mut file = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&c.phase_path)?);
            writeln!(file, "elapsed_us,frames,phase,ms_per_frame,stretches_per_frame,longest_ms")?;
            c.phases = Some(file);
        }
        let file = c.phases.as_mut().unwrap();
        for (ms, count, longest, name) in data {
            let name = name.replace('"', "\"\"");
            writeln!(file, "{elapsed},{frames:.0},\"{name}\",{ms:.6},{count:.6},{longest:.6}")?;
        }
        file.flush()
    })();
    if let Err(error) = result {
        c.phases_failed = true;
        tracing::warn!(%error, "benchmark GPU phase capture failed");
    }
}
