// Log collection and diagnostic ZIP export onto the user's Desktop.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Collect `play.log`, `preload.log`, `crashes.log`, `settings.ini`, system summary,
/// and launcher output into a ZIP archive saved in `dest_dir` (usually the Desktop).
pub fn export_logs_zip(
    install_dir: &Path,
    launcher_log: &[String],
    system_summary: &str,
    dest_dir: &Path,
) -> Result<PathBuf, String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed to prepare destination folder: {e}"))?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let zip_path = dest_dir.join(format!("larp-pascal-logs-{stamp}.zip"));

    let file = File::create(&zip_path)
        .map_err(|e| format!("Failed to create {}: {e}", zip_path.display()))?;
    let mut zip = ZipWriter::new(file);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    // Always include launcher stdout/events and detected hardware summary.
    add_text_entry(&mut zip, options, "launcher.log", &launcher_log.join("\n"))?;
    add_text_entry(&mut zip, options, "system-info.txt", system_summary)?;

    // Candidate log and config files inside the installation directory.
    let candidates: &[(&str, PathBuf)] = &[
        ("play.log", install_dir.join("logs").join("play.log")),
        ("play-bin.log", install_dir.join("bin").join("play.log")),
        ("preload.log", install_dir.join("logs").join("preload.log")),
        ("crashes.log", install_dir.join("logs").join("crashes.log")),
        ("crashes-data.log", install_dir.join("data").join("crashes.log")),
        ("crashes-bin.log", install_dir.join("bin").join("crashes.log")),
        (
            "settings.ini",
            install_dir
                .join("data")
                .join(crate::profiles::DEFAULT_TITLE_ID)
                .join("settings.ini"),
        ),
    ];

    let mut included_files = Vec::new();
    for (zip_name, src_path) in candidates {
        if src_path.is_file() {
            if let Ok(bytes) = fs::read(src_path) {
                zip.start_file(*zip_name, options)
                    .map_err(|e| format!("Failed to add {zip_name} to zip: {e}"))?;
                zip.write_all(&bytes)
                    .map_err(|e| format!("Failed to write {zip_name} to zip: {e}"))?;
                included_files.push(*zip_name);
            }
        }
    }

    let manifest = if included_files.is_empty() {
        "Included: launcher.log, system-info.txt (no play.log or crashes.log found yet)\n"
            .to_string()
    } else {
        format!(
            "Included: launcher.log, system-info.txt, {}\n",
            included_files.join(", ")
        )
    };
    add_text_entry(&mut zip, options, "manifest.txt", &manifest)?;

    zip.finish()
        .map_err(|e| format!("Failed to finalize logs zip: {e}"))?;

    Ok(zip_path)
}

fn add_text_entry(
    zip: &mut ZipWriter<File>,
    options: SimpleFileOptions,
    name: &str,
    content: &str,
) -> Result<(), String> {
    zip.start_file(name, options)
        .map_err(|e| format!("Failed to start {name} in zip: {e}"))?;
    zip.write_all(content.as_bytes())
        .map_err(|e| format!("Failed to write {name} in zip: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn exports_logs_into_valid_zip_archive() {
        let base = std::env::temp_dir().join(format!(
            "larp-launcher-log-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let logs_dir = base.join("logs");
        let out_dir = base.join("desktop");
        fs::create_dir_all(&logs_dir).unwrap();
        fs::write(logs_dir.join("play.log"), "frame 1 ok\n").unwrap();
        fs::write(logs_dir.join("crashes.log"), "no crash\n").unwrap();

        let zip_path = export_logs_zip(
            &base,
            &["[info] launcher started".to_string()],
            "GPU: GTX 1050 Ti",
            &out_dir,
        )
        .expect("zip export should succeed");

        assert!(zip_path.is_file());
        let file = File::open(&zip_path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();

        let mut play_content = String::new();
        archive
            .by_name("play.log")
            .unwrap()
            .read_to_string(&mut play_content)
            .unwrap();
        assert_eq!(play_content, "frame 1 ok\n");

        let mut crash_content = String::new();
        archive
            .by_name("crashes.log")
            .unwrap()
            .read_to_string(&mut crash_content)
            .unwrap();
        assert_eq!(crash_content, "no crash\n");

        let mut launcher_content = String::new();
        archive
            .by_name("launcher.log")
            .unwrap()
            .read_to_string(&mut launcher_content)
            .unwrap();
        assert!(launcher_content.contains("launcher started"));

        let _ = fs::remove_dir_all(&base);
    }
}
