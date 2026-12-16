//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

const QUEUE_CAP: usize = 2048;
const BATCH_SIZE: usize = 64;

fn parse_async_log(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|raw| {
        let v = raw.to_string_lossy();
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

fn async_log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_async_log(std::env::var_os("LARP_ASYNC_LOG").as_deref()))
}

enum LogMsg {
    Line(Vec<u8>),
    #[cfg(test)]
    Flush(SyncSender<()>),
}

struct ShutdownGuard(Option<JoinHandle<()>>);

impl Drop for ShutdownGuard {
    fn drop(&mut self) {
        if let Some(worker) = self.0.take() {
            let _ = worker.join();
        }
    }
}

struct AsyncMakeWriter {
    // Field drop order matters: close `tx` before joining the worker thread.
    tx: SyncSender<LogMsg>,
    dropped_pending: Arc<AtomicU64>,
    dropped_total: Arc<AtomicU64>,
    _worker: ShutdownGuard,
}

impl AsyncMakeWriter {
    fn start(out: impl Write + Send + 'static) -> io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel(QUEUE_CAP);
        let dropped_pending = Arc::new(AtomicU64::new(0));
        let dropped_total = Arc::new(AtomicU64::new(0));
        let pending = dropped_pending.clone();
        let worker = thread::Builder::new()
            .name("larp-log".into())
            .spawn(move || drain(rx, &pending, out))?;
        Ok(Self {
            tx,
            dropped_pending,
            dropped_total,
            _worker: ShutdownGuard(Some(worker)),
        })
    }

    fn submit(&self, buf: Vec<u8>) {
        if buf.is_empty() {
            return;
        }
        if self.tx.try_send(LogMsg::Line(buf)).is_err() {
            self.dropped_pending.fetch_add(1, Ordering::Relaxed);
            self.dropped_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    fn dropped_count(&self) -> u64 {
        self.dropped_total.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn flush(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let (ack, done) = mpsc::sync_channel(1);
        let mut msg = LogMsg::Flush(ack);
        loop {
            match self.tx.try_send(msg) {
                Ok(()) => {
                    return done
                        .recv_timeout(deadline.saturating_duration_since(std::time::Instant::now()))
                        .is_ok();
                }
                Err(mpsc::TrySendError::Full(retry)) if std::time::Instant::now() < deadline => {
                    msg = retry;
                    thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(_) => return false,
            }
        }
    }
}

impl<'a> MakeWriter<'a> for AsyncMakeWriter {
    type Writer = LineWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        LineWriter {
            output: self,
            buf: Vec::with_capacity(256),
        }
    }
}

struct LineWriter<'a> {
    output: &'a AsyncMakeWriter,
    buf: Vec<u8>,
}

impl Write for LineWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.buf.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for LineWriter<'_> {
    fn drop(&mut self) {
        self.output.submit(std::mem::take(&mut self.buf));
    }
}

fn drain(rx: Receiver<LogMsg>, dropped: &AtomicU64, out: impl Write) {
    let mut out = BufWriter::new(out);
    loop {
        let first = rx.recv().ok();
        let closed = first.is_none();
        #[cfg(test)]
        let mut ack = None;
        for msg in first.into_iter().chain(rx.try_iter()).take(BATCH_SIZE) {
            match msg {
                LogMsg::Line(buf) => {
                    let _ = out.write_all(&buf);
                }
                #[cfg(test)]
                LogMsg::Flush(done) => {
                    ack = Some(done);
                    break;
                }
            }
        }
        let count = dropped.swap(0, Ordering::Relaxed);
        if count != 0 {
            let _ = writeln!(
                out,
                "[logging: dropped {count} events while output was slow]"
            );
        }
        let _ = out.flush();
        #[cfg(test)]
        if let Some(done) = ack {
            let _ = done.send(());
        }
        if closed {
            return;
        }
    }
}

fn build_subscriber<W>(filter: EnvFilter, writer: W) -> impl tracing::Subscriber + Send + Sync
where
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(writer),
        )
}

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT));
    if async_log_on() {
        match AsyncMakeWriter::start(io::stderr()) {
            Ok(writer) => {
                if build_subscriber(filter, writer).try_init().is_ok() {
                    tracing::info!(
                        slots = QUEUE_CAP,
                        "logging: LARP_ASYNC_LOG=1, non-blocking stderr writer enabled"
                    );
                }
                return;
            }
            Err(error) => {
                if build_subscriber(filter, io::stderr).try_init().is_ok() {
                    tracing::warn!(
                        %error,
                        "logging: LARP_ASYNC_LOG=1 worker failed to start, using synchronous stderr"
                    );
                }
                return;
            }
        }
    }
    let _ = build_subscriber(filter, io::stderr).try_init();
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::io::{self, Write};
    use std::sync::{Arc, Barrier, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use tracing_subscriber::fmt::MakeWriter;

    use super::{AsyncMakeWriter, QUEUE_CAP, parse_async_log};

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct StalledSink {
        gate: Option<Arc<Barrier>>,
        out: SharedBuf,
    }

    impl Write for StalledSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(gate) = self.gate.take() {
                gate.wait();
                gate.wait();
            }
            self.out.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.out.flush()
        }
    }

    #[test]
    fn opt_in_parsing_defaults_off_and_accepts_truthy_words() {
        assert!(!parse_async_log(None));
        for off in ["", "0", "off", "OFF", "false", "No", " 0 ", " off\r\n", "unknown"] {
            assert!(!parse_async_log(Some(OsStr::new(off))), "{off:?} should be off");
        }
        for on in ["1", "on", "ON", "true", "YES", " 1 ", "\ttrue\r\n"] {
            assert!(parse_async_log(Some(OsStr::new(on))), "{on:?} should be on");
        }
    }

    #[test]
    fn async_writer_drains_all_written_lines_in_order() {
        let out = SharedBuf::default();
        let writer = AsyncMakeWriter::start(out.clone()).unwrap();
        writer.make_writer().write_all(b"first\n").unwrap();
        writer.make_writer().write_all(b"second\n").unwrap();
        assert!(writer.flush(Duration::from_secs(2)));
        assert_eq!(writer.dropped_count(), 0);
        drop(writer);
        let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        assert_eq!(text, "first\nsecond\n");
    }

    #[test]
    fn bounded_queue_drops_without_blocking_and_tracks_drop_counter() {
        assert_eq!(QUEUE_CAP, 2048);
        let gate = Arc::new(Barrier::new(2));
        let out = SharedBuf::default();
        let writer = AsyncMakeWriter::start(StalledSink {
            gate: Some(gate.clone()),
            out: out.clone(),
        })
        .unwrap();

        // Trigger the drainer thread to enter StalledSink and block on the barrier.
        writer.make_writer().write_all(b"stall\n").unwrap();
        gate.wait();

        let (done_tx, done_rx) = mpsc::channel();
        let writer = Arc::new(writer);
        let producer_writer = writer.clone();
        let producer = thread::spawn(move || {
            let start = Instant::now();
            for _ in 0..QUEUE_CAP + 50 {
                producer_writer.make_writer().write_all(b"info\n").unwrap();
            }
            let _ = done_tx.send(start.elapsed());
        });

        let elapsed = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(elapsed < Duration::from_millis(250), "producer blocked for {elapsed:?}");
        assert_eq!(writer.dropped_count(), 50);

        // Unblock the drainer and wait for all queued lines to flush.
        gate.wait();
        producer.join().unwrap();
        assert!(writer.flush(Duration::from_secs(2)));
        assert_eq!(writer.dropped_count(), 50);
        drop(writer);

        let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        assert_eq!(text.matches("info\n").count(), QUEUE_CAP);
        assert_eq!(
            text.matches("[logging: dropped 50 events while output was slow]\n")
                .count(),
            1
        );
    }
}
