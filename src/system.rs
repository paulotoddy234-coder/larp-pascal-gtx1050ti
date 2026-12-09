// Windows hardware detection (DXGI GPU/monitor, CPU name/cores/threads, RAM, SSD/HDD, free space)
// and OS path helpers.

use crate::profiles::{DiskKind, GpuVendor, HardwareSummary};
use std::path::{Path, PathBuf};

/// Expected game executable name inside the user's own Xbox Series dump directory.
pub const GAME_EXE_NAME: &str = "game_scarlett_master.exe";

/// Detect GPU, CPU, RAM, primary monitor resolution, disk kinds, and cache drive free space.
pub fn detect_hardware(game_dir: Option<&Path>, install_dir: &Path) -> HardwareSummary {
    let (gpu_name, gpu_vendor, vendor_id, vram_mb) = detect_primary_gpu();
    let (cpu_name, cpu_cores, cpu_threads) = detect_cpu_info();
    let total_ram_mb = detect_total_ram_mb();
    let game_disk = game_dir.map(detect_disk_kind).unwrap_or(DiskKind::Unknown);
    let cache_disk = detect_disk_kind(install_dir);
    let cache_free_mb = detect_free_space_mb(install_dir);
    let monitor_resolution = detect_primary_monitor_resolution();

    HardwareSummary {
        gpu_name,
        gpu_vendor,
        vendor_id,
        vram_mb,
        total_ram_mb,
        game_disk,
        cpu_name,
        cpu_cores,
        cpu_threads,
        cache_disk,
        cache_free_mb,
        monitor_resolution,
    }
}

/// Validate that the user-selected folder contains `game_scarlett_master.exe`.
///
/// Never copies, modifies, or downloads any game files.
pub fn validate_game_dir(dir: &Path) -> Result<PathBuf, String> {
    if dir.is_file() {
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            if name.eq_ignore_ascii_case(GAME_EXE_NAME) {
                if let Some(parent) = dir.parent() {
                    return Ok(parent.to_path_buf());
                }
            }
        }
    }

    let exe_path = dir.join(GAME_EXE_NAME);
    if exe_path.is_file() {
        Ok(dir.to_path_buf())
    } else {
        Err(format!(
            "Could not find {} in {}",
            GAME_EXE_NAME,
            dir.display()
        ))
    }
}

/// Default installation folder: `%LOCALAPPDATA%\LarpPascal`.
pub fn default_install_dir() -> PathBuf {
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        if !local_app_data.trim().is_empty() {
            return PathBuf::from(local_app_data).join("LarpPascal");
        }
    }
    PathBuf::from("LarpPascal")
}

/// Resolve the user's Desktop folder, handling localized or OneDrive-redirected paths.
pub fn desktop_dir() -> PathBuf {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        if let Ok(out) = std::process::Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Environment]::GetFolderPath('Desktop')",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    let p = PathBuf::from(s);
                    if p.is_dir() {
                        return p;
                    }
                }
            }
        }
    }

    if let Ok(profile) = std::env::var("USERPROFILE") {
        let direct = PathBuf::from(&profile).join("Desktop");
        if direct.is_dir() {
            return direct;
        }
        let onedrive = PathBuf::from(&profile).join("OneDrive").join("Desktop");
        if onedrive.is_dir() {
            return onedrive;
        }
        return direct;
    }

    PathBuf::from(".")
}

/// Detect CPU marketing name, physical core count, and logical thread count.
pub fn detect_cpu_info() -> (String, u32, u32) {
    let name = detect_cpu_name();
    let threads = detect_logical_threads();
    let cores = detect_physical_cores().unwrap_or(threads).max(1);
    let threads = threads.max(cores);
    (name, cores, threads)
}

/// Read the CPU brand string from Windows Registry (`ProcessorNameString`), with env fallback.
#[cfg(windows)]
fn detect_cpu_name() -> String {
    use std::ffi::c_void;

    // `advapi32` is bound directly so we don't need to pull in the Win32_System_Registry feature.
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            hkey: isize,
            lp_sub_key: *const u16,
            lp_value: *const u16,
            dw_flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut c_void,
            pcb_data: *mut u32,
        ) -> i32;
    }

    // Matches `HKEY_LOCAL_MACHINE` sign-extended to pointer width per `winreg.h`.
    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
    const ERROR_SUCCESS: i32 = 0;

    let sub_key: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let value_name: Vec<u16> = "ProcessorNameString"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let mut buf = [0u16; 256];
    let mut byte_len = (buf.len() * std::mem::size_of::<u16>()) as u32;

    // SAFETY: `sub_key` and `value_name` are NUL-terminated UTF-16 strings; `buf` is a valid writable
    // stack buffer whose exact byte capacity is passed in `byte_len`.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            sub_key.as_ptr(),
            value_name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut byte_len,
        )
    };

    if status == ERROR_SUCCESS {
        let u16_len = ((byte_len as usize) / 2).min(buf.len());
        let nul_pos = buf[..u16_len]
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(u16_len);
        let raw = String::from_utf16_lossy(&buf[..nul_pos]);
        let collapsed = normalize_whitespace(&raw);
        if !collapsed.is_empty() {
            return collapsed;
        }
    }

    std::env::var("PROCESSOR_IDENTIFIER")
        .ok()
        .map(|s| normalize_whitespace(&s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string())
}

#[cfg(not(windows))]
fn detect_cpu_name() -> String {
    "Unknown CPU".to_string()
}

/// Detect logical processor (thread) count via `available_parallelism` and `GetSystemInfo` fallback.
fn detect_logical_threads() -> u32 {
    if let Ok(n) = std::thread::available_parallelism() {
        return n.get() as u32;
    }

    #[cfg(windows)]
    {
        use windows::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        let mut info = SYSTEM_INFO::default();
        // SAFETY: `GetSystemInfo` writes into a valid stack-allocated `SYSTEM_INFO` struct.
        unsafe { GetSystemInfo(&mut info) };
        if info.dwNumberOfProcessors > 0 {
            return info.dwNumberOfProcessors;
        }
    }

    4
}

/// Count physical CPU cores via `GetLogicalProcessorInformation`.
#[cfg(windows)]
fn detect_physical_cores() -> Option<u32> {
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformation, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    };

    let mut byte_len: u32 = 0;
    // SAFETY: Passing `None` with `byte_len = 0` queries the required buffer size without writing memory.
    let _ = unsafe { GetLogicalProcessorInformation(None, &mut byte_len) };

    let elem_size = std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    if byte_len == 0 || elem_size == 0 {
        return None;
    }

    let count = (byte_len as usize).div_ceil(elem_size);
    let mut entries = vec![SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default(); count];
    let mut out_len = (entries.len() * elem_size) as u32;

    // SAFETY: `entries` has capacity for `out_len` bytes and is valid for writes by Windows.
    if unsafe { GetLogicalProcessorInformation(Some(entries.as_mut_ptr()), &mut out_len) }.is_err()
    {
        return None;
    }

    let valid_count = ((out_len as usize) / elem_size).min(entries.len());
    let cores = entries[..valid_count]
        .iter()
        .filter(|e| e.Relationship == RelationProcessorCore)
        .count() as u32;

    if cores > 0 {
        Some(cores)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn detect_physical_cores() -> Option<u32> {
    None
}

/// Detect the best hardware GPU using DXGI (`IDXGIFactory1::EnumAdapters1`).
#[cfg(windows)]
pub fn detect_primary_gpu() -> (String, GpuVendor, u32, u64) {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };

    // SAFETY: CreateDXGIFactory1 is a standard Win32 DXGI COM factory creation call with no pointers passed in.
    let factory: IDXGIFactory1 = match unsafe { CreateDXGIFactory1() } {
        Ok(f) => f,
        Err(_) => return ("Unknown GPU".to_string(), GpuVendor::Unknown, 0, 4096),
    };

    let mut best: Option<(String, GpuVendor, u32, u64, bool)> = None;
    let mut index = 0u32;

    loop {
        // SAFETY: EnumAdapters1 safely returns DXGI_ERROR_NOT_FOUND when index exceeds available adapters.
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(a) => a,
            Err(_) => break,
        };
        index += 1;

        // SAFETY: GetDesc1 populates a valid DXGI_ADAPTER_DESC1 struct owned by this call.
        let desc = match unsafe { adapter.GetDesc1() } {
            Ok(d) => d,
            Err(_) => continue,
        };

        let is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0;
        if is_software {
            continue;
        }

        let nul_pos = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..nul_pos])
            .trim()
            .to_string();
        let vendor = GpuVendor::detect(desc.VendorId, &name);
        let vram_mb = (desc.DedicatedVideoMemory as u64) / (1024 * 1024);
        let is_discrete = matches!(vendor, GpuVendor::Nvidia | GpuVendor::Amd);

        let replace = match &best {
            None => true,
            Some((_, _, _, best_vram, best_discrete)) => {
                (is_discrete && !*best_discrete && vram_mb >= 512)
                    || (is_discrete == *best_discrete && vram_mb > *best_vram)
            }
        };

        if replace {
            best = Some((name, vendor, desc.VendorId, vram_mb, is_discrete));
        }
    }

    match best {
        Some((name, vendor, vendor_id, vram_mb, _)) => (name, vendor, vendor_id, vram_mb),
        None => ("Unknown GPU".to_string(), GpuVendor::Unknown, 0, 4096),
    }
}

#[cfg(not(windows))]
pub fn detect_primary_gpu() -> (String, GpuVendor, u32, u64) {
    ("Unknown GPU".to_string(), GpuVendor::Unknown, 0, 4096)
}

/// Detect the primary monitor's physical pixel resolution via `EnumDisplaySettingsW`,
/// falling back to `GetSystemMetrics` if needed.
///
/// Using `EnumDisplaySettingsW(NULL, ENUM_CURRENT_SETTINGS, ...)` queries the active hardware mode
/// directly so Windows DPI scaling (e.g. 125% / 150%) does not skew the reported resolution.
#[cfg(windows)]
pub fn detect_primary_monitor_resolution() -> Option<(u32, u32)> {
    // Exact `wingdi.h` layout of `DEVMODEW` (220 bytes) so we avoid adding Win32_Graphics_Gdi.
    #[repr(C)]
    struct DevModeW {
        dm_device_name: [u16; 32],
        dm_spec_version: u16,
        dm_driver_version: u16,
        dm_size: u16,
        dm_driver_extra: u16,
        dm_fields: u32,
        dm_position_and_display: [u32; 4],
        dm_color: i16,
        dm_duplex: i16,
        dm_y_resolution: i16,
        dm_tt_option: i16,
        dm_collate: i16,
        dm_form_name: [u16; 32],
        dm_log_pixels: u16,
        dm_bits_per_pel: u32,
        dm_pels_width: u32,
        dm_pels_height: u32,
        dm_display_flags: u32,
        dm_display_frequency: u32,
        dm_icm_method: u32,
        dm_icm_intent: u32,
        dm_media_type: u32,
        dm_dither_type: u32,
        dm_reserved1: u32,
        dm_reserved2: u32,
        dm_panning_width: u32,
        dm_panning_height: u32,
    }

    // Compile-time ABI checks against Windows `DEVMODEW` definition.
    const _: () = assert!(std::mem::size_of::<DevModeW>() == 220);
    const _: () = assert!(std::mem::offset_of!(DevModeW, dm_pels_width) == 172);
    const _: () = assert!(std::mem::offset_of!(DevModeW, dm_pels_height) == 176);

    const ENUM_CURRENT_SETTINGS: u32 = u32::MAX;
    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumDisplaySettingsW(
            lpsz_device_name: *const u16,
            i_mode_num: u32,
            lp_dev_mode: *mut DevModeW,
        ) -> i32;
        fn GetSystemMetrics(n_index: i32) -> i32;
    }

    // SAFETY: `DevModeW` is a plain-old-data Win32 struct where all-zero initialization is valid
    // before setting `dm_size` to `size_of::<DevModeW>()`.
    let mut dm: DevModeW = unsafe { std::mem::zeroed() };
    dm.dm_size = std::mem::size_of::<DevModeW>() as u16;

    // SAFETY: Passing NULL queries the current display device; `dm` has `dm_size` set to 220 bytes.
    let ok = unsafe { EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut dm) };
    if ok != 0 && dm.dm_pels_width > 0 && dm.dm_pels_height > 0 {
        return Some((dm.dm_pels_width, dm.dm_pels_height));
    }

    // SAFETY: `GetSystemMetrics` takes integer metric IDs and has no pointer arguments.
    let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    if w > 0 && h > 0 {
        Some((w as u32, h as u32))
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn detect_primary_monitor_resolution() -> Option<(u32, u32)> {
    None
}

/// Detect total installed physical RAM in MiB via `GlobalMemoryStatusEx`.
#[cfg(windows)]
pub fn detect_total_ram_mb() -> u64 {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };

    // SAFETY: `status` is properly initialized with `dwLength` set to the exact struct size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok.is_ok() {
        status.ullTotalPhys / (1024 * 1024)
    } else {
        8192
    }
}

#[cfg(not(windows))]
pub fn detect_total_ram_mb() -> u64 {
    8192
}

/// Detect free space in MiB on the volume hosting `path` using `GetDiskFreeSpaceExW`.
///
/// Walks up ancestors if `path` does not yet exist (e.g., before first installation),
/// falling back to the drive root `X:\`.
#[cfg(windows)]
pub fn detect_free_space_mb(path: &Path) -> Option<u64> {
    use windows::core::PCWSTR;
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let query_path = resolve_existing_volume_path(path)?;
    let wide: Vec<u16> = query_path
        .as_os_str()
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let mut free_bytes_available: u64 = 0;
    // SAFETY: `wide` is a valid NUL-terminated UTF-16 path and `free_bytes_available` is a valid stack pointer.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            PCWSTR(wide.as_ptr()),
            Some(&mut free_bytes_available),
            None,
            None,
        )
    };

    if ok.is_ok() {
        Some(free_bytes_available / (1024 * 1024))
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn detect_free_space_mb(_path: &Path) -> Option<u64> {
    None
}

/// Resolve `path` to its deepest existing directory or drive root so `GetDiskFreeSpaceExW` works pre-install.
fn resolve_existing_volume_path(path: &Path) -> Option<PathBuf> {
    for ancestor in path.ancestors() {
        if !ancestor.as_os_str().is_empty() && ancestor.exists() {
            return Some(ancestor.to_path_buf());
        }
    }
    extract_drive_letter(path).map(|letter| PathBuf::from(format!("{letter}:\\")))
}

/// Detect whether the volume hosting `path` is an SSD or HDD by querying seek penalty.
///
/// Returns `DiskKind::Unknown` if the drive cannot be queried (e.g., network share or restricted controller),
/// allowing the UI to ask the user directly.
#[cfg(windows)]
pub fn detect_disk_kind(path: &Path) -> DiskKind {
    use std::ffi::c_void;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };

    #[repr(C)]
    struct StoragePropertyQuery {
        property_id: u32,
        query_type: u32,
        additional_parameters: [u8; 1],
    }

    #[repr(C)]
    struct DeviceSeekPenaltyDescriptor {
        version: u32,
        size: u32,
        incurs_seek_penalty: u8,
    }

    // Kernel32 CreateFileW / DeviceIoControl are bound directly because `Win32_Security` and
    // `Win32_System_IO` are not enabled in Cargo.toml.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: HANDLE,
        ) -> HANDLE;

        fn DeviceIoControl(
            h_device: HANDLE,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
    }

    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
    const STORAGE_DEVICE_SEEK_PENALTY_PROPERTY: u32 = 7;
    const PROPERTY_STANDARD_QUERY: u32 = 0;

    let Some(drive_letter) = extract_drive_letter(path) else {
        return DiskKind::Unknown;
    };

    let volume_path: Vec<u16> = format!("\\\\.\\{}:", drive_letter)
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: `volume_path` is a NUL-terminated UTF-16 string; opening with access=0 requires no admin rights
    // and only permits device metadata queries. Null security attributes and null template handle are valid.
    let handle = unsafe {
        CreateFileW(
            volume_path.as_ptr(),
            0,
            FILE_SHARE_READ.0 | FILE_SHARE_WRITE.0,
            std::ptr::null(),
            OPEN_EXISTING.0,
            FILE_ATTRIBUTE_NORMAL.0,
            HANDLE(std::ptr::null_mut()),
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.0.is_null() {
        return DiskKind::Unknown;
    }

    let query = StoragePropertyQuery {
        property_id: STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
        query_type: PROPERTY_STANDARD_QUERY,
        additional_parameters: [0],
    };
    let mut out = DeviceSeekPenaltyDescriptor {
        version: 0,
        size: 0,
        incurs_seek_penalty: 0,
    };
    let mut bytes_returned: u32 = 0;

    // SAFETY: `handle` is a valid open volume handle; input and output buffers are stack-allocated
    // with exact sizes passed to DeviceIoControl, and `lp_overlapped` is null for synchronous I/O.
    let res = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&query as *const StoragePropertyQuery).cast::<c_void>(),
            std::mem::size_of::<StoragePropertyQuery>() as u32,
            (&mut out as *mut DeviceSeekPenaltyDescriptor).cast::<c_void>(),
            std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32,
            &mut bytes_returned,
            std::ptr::null_mut(),
        )
    };

    // SAFETY: `handle` was opened by `CreateFileW` above and is closed exactly once here.
    let _ = unsafe { CloseHandle(handle) };

    if res != 0 && bytes_returned >= std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32 {
        if out.incurs_seek_penalty == 0 {
            DiskKind::Ssd
        } else {
            DiskKind::Hdd
        }
    } else {
        DiskKind::Unknown
    }
}

#[cfg(not(windows))]
pub fn detect_disk_kind(_path: &Path) -> DiskKind {
    DiskKind::Unknown
}

/// Extract a Windows drive letter (`'C'`, `'D'`, etc.) from a path if present.
pub fn extract_drive_letter(path: &Path) -> Option<char> {
    let s = path.to_string_lossy();
    let trimmed = s.strip_prefix(r"\\?\").unwrap_or(&s);
    let mut chars = trimmed.chars();
    let first = chars.next()?;
    let second = chars.next()?;
    if first.is_ascii_alphabetic() && second == ':' {
        Some(first.to_ascii_uppercase())
    } else {
        None
    }
}

/// Collapse runs of spaces/tabs so padded CPU brand strings display cleanly.
fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_drive_letters_properly() {
        assert_eq!(extract_drive_letter(Path::new(r"D:\GTA6\GTA6")), Some('D'));
        assert_eq!(
            extract_drive_letter(Path::new(r"\\?\c:\Users\test")),
            Some('C')
        );
        assert_eq!(extract_drive_letter(Path::new(r"\\server\share")), None);
    }

    #[test]
    fn validates_missing_game_exe() {
        let res = validate_game_dir(Path::new(r"C:\definitely-nonexistent-larp-dir-12345"));
        assert!(res.is_err());
    }

    #[test]
    fn detects_cpu_and_free_space_sanity() {
        let (name, cores, threads) = detect_cpu_info();
        assert!(!name.is_empty());
        assert!(cores >= 1);
        assert!(threads >= cores);

        let free = detect_free_space_mb(&std::env::temp_dir());
        assert!(free.is_some());
    }

    #[test]
    fn normalizes_padded_cpu_names() {
        assert_eq!(
            normalize_whitespace("Intel(R)   Core(TM) i5-7400   CPU @ 3.00GHz  "),
            "Intel(R) Core(TM) i5-7400 CPU @ 3.00GHz"
        );
    }
}
