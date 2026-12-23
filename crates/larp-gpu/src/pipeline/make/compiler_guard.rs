//! AMD pipeline compiler recovery, adapted from LarpCity's GPL-3.0-or-later
//! `pipeline/make.rs` at 5abf5e339654a07935ed4b27d3a696c1d3f61f0c (#208).
//!
//! A faulting worker stays parked inside the driver. The watcher replaces the
//! worker, with a cap because a parked worker keeps its stack and any driver
//! allocations or locks, and settles the pipeline:
//!
//! - a fault while the pipeline is created from its cached blob drops that
//!   blob (`blobs::forget_faulted`) and queues the pipeline again, so the replacement
//!   worker makes it from its shaders, with no strike: the blob alone may be
//!   what the compiler cannot take;
//! - a fault while it is made from its shaders strikes it: it is unavailable
//!   for the run, and a second strike under the same fingerprint skips it at
//!   later launches. The fingerprint is the build, the driver (version, file
//!   time and size) and the translation key (`shader_cache::translation_key`:
//!   translator sources and switches), so a changed switch or driver tries
//!   the pipeline again.

use std::cell::Cell;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;
use windows_sys::Win32::Foundation::{CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, INFINITE, SetEvent, Sleep, TerminateProcess,
    WaitForSingleObject,
};

use super::{BUSY, MAX_WORKERS, NOT_QUEUED, Pending, QUEUE, REQUESTED, WORKERS, finished, making_now, replace_faulting_worker};
use crate::pipeline::blobs;

const WARM_BAD_FILE: &str = "warm-bad.txt";
const MAX_REPLACEMENTS: usize = 4;
const STUCK_FOR: Duration = Duration::from_secs(120);

struct Guard {
    base: usize,
    end: usize,
    event: usize,
    fingerprint: String,
    bad_keys: Mutex<HashSet<String>>,
}

static GUARD: OnceLock<Option<Guard>> = OnceLock::new();
static ACTIVE_JOBS: Mutex<[Option<JobInfo>; MAX_WORKERS]> =
    Mutex::new([const { None }; MAX_WORKERS]);
// One pending fault per worker index, published after its address and offset.
static FAULTS: AtomicU64 = AtomicU64::new(0);
static FAULT_ADDR: [AtomicU64; MAX_WORKERS] = [const { AtomicU64::new(0) }; MAX_WORKERS];
static FAULT_OFFSET: [AtomicU64; MAX_WORKERS] = [const { AtomicU64::new(0) }; MAX_WORKERS];

thread_local! {
    static WORKER: Cell<Option<usize>> = const { Cell::new(None) };
    static IN_DRIVER: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn start() {
    GUARD.get_or_init(install);
}

fn guard() -> Option<&'static Guard> {
    GUARD.get().and_then(Option::as_ref)
}

pub(in crate::pipeline) fn active() -> bool {
    guard().is_some()
}

pub(super) fn skip(key: &str) -> bool {
    guard().is_some_and(|guard| {
        guard
            .bad_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
    })
}

fn install() -> Option<Guard> {
    if std::env::var("LARP_COMPILER_GUARD").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let host = crate::host::host()?;
    // SAFETY: query the adapter for the already-created D3D12 device.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| {
                factory.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid())
            })
            .ok()?
    };
    if unsafe { adapter.GetDesc1().ok()? }.VendorId != 0x1002 {
        return None;
    }
    let mut image: MODULEINFO = unsafe { std::mem::zeroed() };
    let mut filename = vec![0u16; 32768];
    // SAFETY: the live device keeps the driver loaded and the output buffers are valid.
    let filename_len = unsafe {
        let module = GetModuleHandleW(windows::core::w!("amdxc64.dll").as_ptr());
        if module.is_null()
            || K32GetModuleInformation(
                GetCurrentProcess(),
                module,
                &mut image,
                size_of::<MODULEINFO>() as u32,
            ) == 0
        {
            tracing::warn!("AMD pipeline compiler guard unavailable: amdxc64.dll not loaded");
            return None;
        }
        GetModuleFileNameW(module, filename.as_mut_ptr(), filename.len() as u32) as usize
    };
    let version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0);
    let fingerprint = fingerprint(version, &filename[..filename_len]);
    let bad_keys = blobs::dir().map_or_else(HashSet::new, |dir| {
        parse_bad_keys(&read_list(&dir.join(WARM_BAD_FILE)), &fingerprint)
    });
    let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
    if event.is_null() {
        tracing::warn!("AMD pipeline compiler guard unavailable: could not create event");
        return None;
    }
    // Install ahead of the generic crash logger; worker TLS is armed only once
    // installation has completed. The event and handler live until process exit.
    let handler = unsafe { AddVectoredExceptionHandler(1, Some(compiler_crashed)) };
    if handler.is_null() {
        unsafe { CloseHandle(event) };
        tracing::warn!("AMD pipeline compiler guard unavailable: could not install handler");
        return None;
    }
    let event_id = event as usize;
    if let Err(error) = std::thread::Builder::new()
        .name("larp-amd-compiler-watch".into())
        .spawn(move || watch(event_id))
    {
        unsafe {
            RemoveVectoredExceptionHandler(handler);
            CloseHandle(event);
        }
        tracing::warn!(%error, "AMD pipeline compiler guard unavailable: could not start watcher");
        return None;
    }
    let base = image.lpBaseOfDll as usize;
    tracing::info!(
        quarantined = bad_keys.len(),
        "AMD pipeline compiler guard active"
    );
    Some(Guard {
        base,
        end: base + image.SizeOfImage as usize,
        event: event_id,
        fingerprint,
        bad_keys: Mutex::new(bad_keys),
    })
}

struct JobInfo {
    pipeline: Arc<Pending>,
    thread: u32,
}

pub(super) struct Job(Option<usize>);

impl Job {
    pub(super) fn begin(worker: usize, pipeline: &Arc<Pending>) -> Self {
        if !active() {
            return Self(None);
        }
        ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner())[worker] = Some(JobInfo {
            pipeline: Arc::clone(pipeline),
            thread: crate::host::thread_id(),
        });
        WORKER.set(Some(worker));
        Self(Some(worker))
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if let Some(worker) = self.0 {
            WORKER.set(None);
            ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner())[worker] = None;
        }
    }
}

/// Limit recovery to native D3D12 pipeline creation on our workers. Nothing
/// that holds a Rust queue or cache lock should be inside this scope.
pub(in crate::pipeline) fn driver_call<T>(create: impl FnOnce() -> T) -> T {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            IN_DRIVER.set(false);
        }
    }
    if WORKER.get().is_none() {
        return create();
    }
    IN_DRIVER.set(true);
    let _disarm = Disarm;
    create()
}

/// The cached blob each worker is creating its pipeline from, while it is in
/// the driver ([`driver_load`]); read by the watcher after a fault, never by
/// the handler.
static LOADING: Mutex<[Option<String>; MAX_WORKERS]> = Mutex::new([const { None }; MAX_WORKERS]);

/// [`driver_call`] for a pipeline created from its cached blob `name`: a
/// fault inside drops the blob and retries the pipeline without it.
pub(in crate::pipeline) fn driver_load<T>(name: &str, create: impl FnOnce() -> T) -> T {
    let Some(worker) = WORKER.get() else {
        return create();
    };
    LOADING.lock().unwrap_or_else(|e| e.into_inner())[worker] = Some(name.to_owned());
    let made = driver_call(create);
    LOADING.lock().unwrap_or_else(|e| e.into_inner())[worker] = None;
    made
}

fn covered_fault(access: usize, address: usize, _offset: usize) -> bool {
    // LarpCity covers near-null reads and writes. RDNA 2 drivers also write
    // to 0x2000000c from the compiler: +0xd5aab0 on 32.0.21045.29003 (RX
    // 6700 XT), +0xd5a790 and +0xd5aab0 on 32.0.21045.1000 (RX 6950 XT,
    // skuza-oss/vodka#735). The address is the signature, not the offset.
    matches!(access, 0 | 1) && (address < 0x10000 || (access, address) == (1, 0x2000_000c))
}

unsafe extern "system" fn compiler_crashed(info: *mut EXCEPTION_POINTERS) -> i32 {
    if !IN_DRIVER.try_with(Cell::get).unwrap_or(false) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let Some(worker) = WORKER.try_with(Cell::get).ok().flatten() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let Some(guard) = guard() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    // SAFETY: Windows passes a live exception record. Restrict recovery to
    // faults from amdxc64 itself, never faults in the game or another DLL.
    let record = unsafe { &*(*info).ExceptionRecord };
    let ip = record.ExceptionAddress as usize;
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || !(guard.base..guard.end).contains(&ip)
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let [access, address, ..] = record.ExceptionInformation;
    let offset = ip - guard.base;
    if !covered_fault(access, address, offset) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // No unwinding, allocation, logging, or locking from the handler.
    let _ = IN_DRIVER.try_with(|armed| armed.set(false));
    FAULT_ADDR[worker].store(address as u64, Ordering::Relaxed);
    FAULT_OFFSET[worker].store(offset as u64, Ordering::Relaxed);
    FAULTS.fetch_or(1 << worker, Ordering::Release);
    unsafe { SetEvent(guard.event as HANDLE) };
    loop {
        unsafe { Sleep(INFINITE) };
    }
}

fn watch(event: usize) {
    let created = || blobs::MADE.load(Ordering::Relaxed) + blobs::LOADED.load(Ordering::Relaxed);
    let mut progress = None;
    let mut caught = 0;
    loop {
        let wait = if progress.is_some() { 5000 } else { INFINITE };
        unsafe { WaitForSingleObject(event as HANDLE, wait) };
        let faults = FAULTS.swap(0, Ordering::AcqRel);
        for worker in 0..MAX_WORKERS {
            if faults & (1 << worker) == 0 {
                continue;
            }
            caught += 1;
            recover(worker, caught <= MAX_REPLACEMENTS);
            progress = Some((Instant::now(), created()));
        }
        if let Some((at, then)) = progress {
            let now = created();
            if now != then {
                progress = None;
            } else if making_now() == 0 {
                progress = Some((Instant::now(), now));
            } else if at.elapsed() >= STUCK_FOR {
                stop("AMD compiler stopped making progress after a recovered fault");
            }
        }
    }
}

fn recover(worker: usize, replace: bool) {
    let job = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner())[worker].take();
    let Some(JobInfo { pipeline, thread }) = job else {
        stop("AMD compiler guard could not identify the faulting pipeline");
    };
    let offset = FAULT_OFFSET[worker].load(Ordering::Relaxed);
    let address = FAULT_ADDR[worker].load(Ordering::Relaxed);
    let loading = LOADING.lock().unwrap_or_else(|e| e.into_inner())[worker].take();
    blobs::remove_calls(thread);
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(worker);
    BUSY.fetch_sub(1, Ordering::Relaxed);
    WORKERS.fetch_sub(1, Ordering::Relaxed);
    if let Some(blob) = loading {
        // The cached blob may be what the compiler cannot take: drop it and
        // make the pipeline again from its shaders, with no strike.
        tracing::warn!(key = pipeline.key, shaders = ?pipeline.shaders, blob, offset = format_args!("{offset:#x}"),
            address = format_args!("{address:#x}"), "AMD compiler fault caught on a cached blob: retrying without it");
        blobs::forget_faulted(&blob);
        pipeline.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        super::start(&pipeline, REQUESTED);
    } else {
        tracing::warn!(key = pipeline.key, shaders = ?pipeline.shaders, offset = format_args!("{offset:#x}"),
            address = format_args!("{address:#x}"), "AMD compiler fault caught: skipping pipeline for this run");
        record(&pipeline);
        pipeline.unavailable();
    }
    finished();
    if !replace {
        stop("AMD compiler fault limit reached; restart to retry pipelines with a first strike");
    }
    if !replace_faulting_worker(worker) {
        stop("AMD compiler guard could not replace the faulting worker");
    }
    tracing::info!(worker, "AMD compiler worker replaced");
}

fn stop(message: &str) -> ! {
    tracing::error!("{message}; see warm-bad.txt in the experimental pipeline cache");
    // ExitProcess and D3D12 queries can deadlock on a lock held by the parked worker.
    unsafe { TerminateProcess(GetCurrentProcess(), 1) };
    std::process::abort();
}

fn read_list(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn fingerprint(driver: i64, filename: &[u16]) -> String {
    use std::os::windows::ffi::OsStringExt;
    let mut hash = blake3::Hasher::new();
    hash.update(option_env!("VODKA_BUILD_ID").unwrap_or("dev").as_bytes());
    hash.update(&driver.to_le_bytes());
    let path = std::ffi::OsString::from_wide(filename);
    if let Ok(metadata) = std::fs::metadata(path) {
        use std::os::windows::fs::MetadataExt;
        hash.update(&metadata.last_write_time().to_le_bytes());
        hash.update(&metadata.file_size().to_le_bytes());
    }
    // Everything the pipelines' shaders are translated with: a switch that
    // changes the DXIL (`LARP_NO_LIVE_QUADS`, `LARP_SHADER_OPT`, ...) or a new
    // translator retries the pipelines struck before.
    hash.update(&crate::shader_cache::compiler_translation_key());
    hash.finalize().to_hex()[..16].to_owned()
}

fn parse_bad_keys(text: &str, fingerprint: &str) -> HashSet<String> {
    let tag = format!("fp={fingerprint}");
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let key = fields.next()?;
            (key.len() == 32
                && key.bytes().all(|byte| byte.is_ascii_hexdigit())
                && fields.next() == Some(&tag))
            .then(|| key.to_owned())
        })
        .collect()
}

fn has_strike(text: &str, key: &str, tag: &str) -> bool {
    text.lines().any(|line| {
        let mut fields = line.split_whitespace();
        fields.next() == Some("#")
            && fields.next() == Some("strike")
            && fields.next() == Some(key)
            && fields.next() == Some(tag)
    })
}

fn record(pipeline: &Pending) {
    let Some(guard) = guard() else { return };
    if !guard
        .bad_keys
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(pipeline.key.clone())
    {
        return;
    }
    let Some(dir) = blobs::dir() else { return };
    let path = dir.join(WARM_BAD_FILE);
    let tag = format!("fp={}", guard.fingerprint);
    let key = &pipeline.key;
    let repeated = has_strike(&read_list(&path), key, &tag);
    let prefix = if repeated { "" } else { "# strike " };
    let line = format!("{prefix}{key} {tag} {:?}\n", pipeline.shaders);
    let saved = std::fs::create_dir_all(dir)
        .and_then(|()| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
        })
        .and_then(|mut file| {
            file.write_all(line.as_bytes())?;
            file.sync_data()
        });
    if let Err(error) = saved {
        tracing::warn!(%error, path = %path.display(), "could not record AMD compiler fault");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_6700_xt_write_without_catching_unrelated_faults() {
        assert!(covered_fault(1, 0x2000000c, 0xd5aab0));
        assert!(covered_fault(1, 0x2000000c, 0xd5a790));
        assert!(covered_fault(0, 8, 0x1234));
        assert!(!covered_fault(0, 0x2000000c, 0xd5aab0));
        assert!(!covered_fault(8, 8, 0x1234));
    }

    #[test]
    fn retries_first_strikes_and_ignores_old_driver_fingerprints() {
        let key = "0123456789abcdef0123456789abcdef";
        let fp = "0123456789abcdef";
        let strike = format!("# strike {key} fp={fp} shader");
        assert!(has_strike(&strike, key, &format!("fp={fp}")));
        assert!(!has_strike(&strike, key, "fp=0000000000000000"));
        assert!(parse_bad_keys(&strike, fp).is_empty());
        let repeated = format!("{strike}\n{key} fp={fp} shader");
        assert!(parse_bad_keys(&repeated, fp).contains(key));
        assert!(parse_bad_keys(&repeated, "0000000000000000").is_empty());
    }
}
