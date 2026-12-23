// Process runner for shader preload (`LARP_PRELOAD=1`) and gameplay sessions.

use crate::profiles::{build_launch_env, LaunchOptions, ProfileId};
use crate::system::GAME_EXE_NAME;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

/// Whether we are running shader preload or a normal gameplay session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    Preload,
    Play,
}

/// Parameters required to spawn `larp.exe`.
#[derive(Debug, Clone)]
pub struct RunRequest {
    pub mode: RunMode,
    pub install_dir: PathBuf,
    pub game_dir: PathBuf,
    pub profile: ProfileId,
    pub options: LaunchOptions,
}

/// Events streamed back from the running `larp.exe` process to the UI thread.
#[derive(Debug, Clone)]
pub enum RunEvent {
    Started { pid: u32 },
    Log(String),
    Progress(f32),
    Finished {
        mode: RunMode,
        exit_code: Option<i32>,
        error: Option<String>,
    },
}

/// Handle allowing the UI to stop an active child process (preload or play).
#[derive(Clone)]
pub struct RunningProcess {
    pub mode: RunMode,
    cancel_flag: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
}

impl RunningProcess {
    /// Terminate the running child process if still alive.
    pub fn terminate(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.child.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
            }
        }
    }
}

/// Launch `larp.exe` in a background thread, streaming stdout/stderr to the UI and disk logs.
pub fn spawn_larp(
    req: RunRequest,
    tx: Sender<RunEvent>,
    ctx: eframe::egui::Context,
) -> Result<RunningProcess, String> {
    let larp_exe = req.install_dir.join("bin").join("larp.exe");
    if !larp_exe.is_file() {
        return Err(format!("larp.exe not found at {}", larp_exe.display()));
    }

    let game_exe = req.game_dir.join(GAME_EXE_NAME);
    if !game_exe.is_file() {
        return Err(format!("{} not found at {}", GAME_EXE_NAME, game_exe.display()));
    }

    let logs_dir = req.install_dir.join("logs");
    fs::create_dir_all(&logs_dir)
        .map_err(|e| format!("Failed to create logs folder: {e}"))?;

    let log_file_path = match req.mode {
        RunMode::Preload => logs_dir.join("preload.log"),
        RunMode::Play => logs_dir.join("play.log"),
    };
    let log_file = File::create(&log_file_path)
        .map_err(|e| format!("Failed to create {}: {e}", log_file_path.display()))?;
    let shared_log = Arc::new(Mutex::new(BufWriter::new(log_file)));

    let bin_dir = req.install_dir.join("bin");
    let env_map = build_launch_env(
        req.profile,
        &req.options,
        &req.game_dir,
        &req.install_dir,
        req.mode == RunMode::Preload,
    );

    let mut cmd = Command::new(&larp_exe);
    match req.mode {
        RunMode::Preload => {
            cmd.arg("prepare-shaders")
                .arg(&req.game_dir)
                .arg("--console")
                .arg("series-s")
                .arg("--prepare-mode")
                .arg("fast");
        }
        RunMode::Play => {
            cmd.arg("run")
                .arg(&game_exe)
                .arg("--execute")
                .arg("--console")
                .arg("series-s");
            if req.options.vram_economy {
                let budget_mb = match req.profile {
                    ProfileId::Pascal4Gb | ProfileId::AmdPolarisExperimental => 1500,
                    _ => 2400,
                };
                cmd.arg("--stream-budget").arg(budget_mb.to_string());
            }
        }
    }
    cmd.current_dir(&bin_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Clear inherited VICTORY_* and LARP_* variables just like the reference PowerShell script.
    for (k, _) in std::env::vars() {
        if k.starts_with("LARP_") || k.starts_with("VICTORY_") {
            cmd.env_remove(&k);
        }
    }
    for (k, v) in &env_map {
        cmd.env(k, v);
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    // Write launch header into the log file.
    if let Ok(mut w) = shared_log.lock() {
        let _ = writeln!(w, "=== larp-launcher ({:?}) ===", req.mode);
        let _ = writeln!(w, "exe: {}", larp_exe.display());
        let _ = writeln!(w, "game: {}", game_exe.display());
        let _ = writeln!(w, "profile: {}", req.profile.id_str());
        for (k, v) in &env_map {
            let _ = writeln!(w, "env {k}={v}");
        }
        let _ = writeln!(w, "====================================");
        let _ = w.flush();
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start larp.exe: {e}"))?;
    let pid = child.id();

    if req.options.low_ram_mode {
        lower_process_priority(&child);
    }

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let child_arc = Arc::new(Mutex::new(Some(child)));
    let handle = RunningProcess {
        mode: req.mode,
        cancel_flag: Arc::clone(&cancel_flag),
        child: Arc::clone(&child_arc),
    };

    let _ = tx.send(RunEvent::Started { pid });
    ctx.request_repaint();

    // Stream stdout on a helper thread.
    let stdout_thread = stdout.map(|out| {
        let tx_out = tx.clone();
        let ctx_out = ctx.clone();
        let log_out = Arc::clone(&shared_log);
        let is_preload = req.mode == RunMode::Preload;
        std::thread::spawn(move || {
            let reader = BufReader::new(out);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut w) = log_out.lock() {
                    let _ = writeln!(w, "{line}");
                    let _ = w.flush();
                }
                if is_preload {
                    if let Some(p) = parse_preload_progress(&line) {
                        let _ = tx_out.send(RunEvent::Progress(p));
                    }
                }
                let _ = tx_out.send(RunEvent::Log(line));
                ctx_out.request_repaint();
            }
        })
    });

    // Stream stderr on a helper thread.
    let stderr_thread = stderr.map(|err| {
        let tx_err = tx.clone();
        let ctx_err = ctx.clone();
        let log_err = Arc::clone(&shared_log);
        let is_preload = req.mode == RunMode::Preload;
        std::thread::spawn(move || {
            let reader = BufReader::new(err);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut w) = log_err.lock() {
                    let _ = writeln!(w, "[stderr] {line}");
                    let _ = w.flush();
                }
                if is_preload {
                    if let Some(p) = parse_preload_progress(&line) {
                        let _ = tx_err.send(RunEvent::Progress(p));
                    }
                }
                let _ = tx_err.send(RunEvent::Log(format!("[stderr] {line}")));
                ctx_err.request_repaint();
            }
        })
    });

    // Monitor child completion on a dedicated watcher thread.
    let mode = req.mode;
    std::thread::spawn(move || {
        let exit_code = loop {
            let status_opt = {
                let mut guard = child_arc.lock().unwrap();
                match guard.as_mut() {
                    Some(c) => match c.try_wait() {
                        Ok(Some(st)) => {
                            *guard = None;
                            Some(Ok(st.code()))
                        }
                        Ok(None) => None,
                        Err(e) => {
                            *guard = None;
                            Some(Err(e.to_string()))
                        }
                    },
                    None => Some(Ok(None)),
                }
            };

            if let Some(res) = status_opt {
                break res;
            }
            std::thread::sleep(std::time::Duration::from_millis(150));
        };

        if let Some(t) = stdout_thread {
            let _ = t.join();
        }
        if let Some(t) = stderr_thread {
            let _ = t.join();
        }

        let cancelled = cancel_flag.load(Ordering::SeqCst);
        let (code, error) = match exit_code {
            Ok(c) => (
                c,
                if cancelled {
                    Some("Process stopped by user.".to_string())
                } else {
                    None
                },
            ),
            Err(e) => (None, Some(e)),
        };

        let _ = tx.send(RunEvent::Finished {
            mode,
            exit_code: code,
            error,
        });
        ctx.request_repaint();
    });

    Ok(handle)
}

/// Lower child process priority to `BELOW_NORMAL_PRIORITY_CLASS` so Windows stays responsive on 8 GB RAM PCs.
#[cfg(windows)]
fn lower_process_priority(child: &Child) {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetPriorityClass(h_process: *mut c_void, dw_priority_class: u32) -> i32;
    }

    let raw = child.as_raw_handle();
    // SAFETY: `raw` is a valid Windows process handle owned by `child` for the duration of this call.
    let _ = unsafe { SetPriorityClass(raw, BELOW_NORMAL_PRIORITY_CLASS) };
}

#[cfg(not(windows))]
fn lower_process_priority(_child: &Child) {}

/// Heuristically extract a 0.0..=1.0 progress fraction from shader preload log lines.
///
/// Recognizes patterns like `125/500`, `[125 / 500]`, `42%`, or `42.5%`.
pub fn parse_preload_progress(line: &str) -> Option<f32> {
    // Look for explicit percentages like `42%` or `42.5%`.
    if let Some(pct_idx) = line.find('%') {
        let prefix = &line[..pct_idx];
        let num_str: String = prefix
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if let Ok(val) = num_str.parse::<f32>() {
            if (0.0..=100.0).contains(&val) {
                return Some((val / 100.0).clamp(0.0, 1.0));
            }
        }
    }

    // Look for `current/total` counters (e.g., `shader 120/400` or `[120 / 400]`).
    for (idx, ch) in line.char_indices() {
        if ch != '/' {
            continue;
        }
        let left_trim = line[..idx].trim_end();
        let right_trim = line[idx + 1..].trim_start();

        let left_digits: String = left_trim
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let right_digits: String = right_trim
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();

        if let (Ok(cur), Ok(tot)) = (left_digits.parse::<u32>(), right_digits.parse::<u32>()) {
            if tot >= 10 && cur <= tot {
                return Some((cur as f32 / tot as f32).clamp(0.0, 1.0));
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_preload_progress_from_log_lines() {
        assert_eq!(parse_preload_progress("Preloading shaders: 50%"), Some(0.5));
        assert_eq!(
            parse_preload_progress("Compiled [250 / 1000] pipelines"),
            Some(0.25)
        );
        assert_eq!(
            parse_preload_progress("shader 400/400 done"),
            Some(1.0)
        );
        assert_eq!(parse_preload_progress("random info line without numbers"), None);
    }
}
