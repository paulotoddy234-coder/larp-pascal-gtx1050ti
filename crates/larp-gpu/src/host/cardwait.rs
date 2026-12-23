use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, WAIT_EVENT, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::System::Threading::WaitForSingleObject;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Report,
    Watchdog,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("LARP_CARD_WAIT").as_deref().map(str::trim) {
            Ok("0" | "off") => Mode::Off,
            Ok("report") => Mode::Report,
            _ => Mode::Watchdog,
        },
    )
}

fn bound() -> Option<Duration> {
    static SECONDS: OnceLock<u64> = OnceLock::new();
    let seconds = *SECONDS.get_or_init(|| {
        std::env::var("LARP_CARD_WAIT_BOUND_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    });
    (seconds != 0).then(|| Duration::from_secs(seconds))
}

fn wait_signaled(result: WAIT_EVENT) -> Result<bool, u32> {
    match result {
        WAIT_OBJECT_0 => Ok(true),
        WAIT_TIMEOUT => Ok(false),
        other => Err(other.0),
    }
}

fn check_device(what: &str, retirement: Option<super::RetirementWait>) {
    if let Some(host) = super::host_if_initialized()
        && let Err(error) = unsafe { host.device.GetDeviceRemovedReason() }
    {
        super::fail_with_retirement(
            format_args!("host GPU device removed while waiting for {what}: {error}"),
            retirement.map(super::RetirementWait::unknown_completion),
        );
    }
}

pub(super) fn wait_unbounded(event: HANDLE, what: &str) {
    wait_in_mode(event, what, Mode::Off, None, || {});
}

pub(super) fn wait(
    event: HANDLE,
    what: &str,
    retirement: Option<super::RetirementWait>,
    on_slow: impl FnOnce(),
) {
    wait_in_mode(event, what, mode(), retirement, on_slow);
}

fn wait_in_mode(
    event: HANDLE,
    what: &str,
    mode: Mode,
    retirement: Option<super::RetirementWait>,
    on_slow: impl FnOnce(),
) {
    let start = Instant::now();
    let bound = if mode == Mode::Watchdog { bound() } else { None };
    let mut on_slow = Some(on_slow);
    loop {
        let result = unsafe { WaitForSingleObject(event, 1000) };
        let signaled = wait_signaled(result).unwrap_or_else(|code| {
            super::fail_with_retirement(
                format_args!("card wait for {what} failed ({code:#x})"),
                retirement,
            );
        });
        check_device(what, retirement);
        let elapsed = start.elapsed();
        if signaled {
            if mode != Mode::Off && elapsed >= Duration::from_secs(1) {
                tracing::warn!(what, ms = elapsed.as_millis() as u64, "card wait ended");
            }
            return;
        }
        if bound.is_some_and(|bound| elapsed >= bound) {
            let context = format!(
                "card wait for {what} exceeded LARP_CARD_WAIT_BOUND_S after {} s, submissions started {}, finished {}",
                elapsed.as_secs(), super::started(), super::finished(),
            );
            crate::stall::say(&context);
            super::fail_with_retirement(format_args!("{context}"), retirement);
        }
        if mode != Mode::Off && elapsed >= Duration::from_secs(5)
            && let Some(on_slow) = on_slow.take()
        {
            if let Some(wait) = retirement {
                wait.report();
            }
            on_slow();
        }
    }
}

#[test]
fn compat_wait_only_object_signals_completion() {
    use windows::Win32::Foundation::WAIT_FAILED;
    assert_eq!(wait_signaled(WAIT_OBJECT_0), Ok(true));
    assert_eq!(wait_signaled(WAIT_TIMEOUT), Ok(false));
    assert_eq!(wait_signaled(WAIT_FAILED), Err(WAIT_FAILED.0));
    assert_eq!(wait_signaled(WAIT_EVENT(0x80)), Err(0x80));
}
