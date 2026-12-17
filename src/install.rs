// Background installer: GitHub releases, SHA-256 verification, Agility SDK, FSR 3.1, settings.ini, and shortcuts.

use crate::profiles::{generate_settings_ini_from_preset, ProfileId, TailoredPreset, DEFAULT_TITLE_ID};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::time::Duration;

/// Official GitHub Releases API endpoint for larp-pascal-gtx1050ti.
pub const LARP_RELEASE_API: &str =
    "https://api.github.com/repos/paulotoddy234-coder/larp-pascal-gtx1050ti/releases/latest";

/// Direct NuGet package URL for Microsoft.Direct3D.D3D12 (Agility SDK 1.620.2).
pub const AGILITY_SDK_NUPKG_URL: &str = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.620.2/microsoft.direct3d.d3d12.1.620.2.nupkg";

/// Official AMD FidelityFX SDK Releases API endpoint (for signed FSR 3.1 DX12 DLLs).
pub const FSR_RELEASE_API: &str =
    "https://api.github.com/repos/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/latest";

/// Fallback list endpoint if the latest FidelityFX release does not attach prebuilt DLLs directly.
pub const FSR_RELEASES_LIST_API: &str =
    "https://api.github.com/repos/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases?per_page=10";

/// Direct, non-rate-limited download base for this project's latest release assets.
const LARP_LATEST_DOWNLOAD: &str =
    "https://github.com/paulotoddy234-coder/larp-pascal-gtx1050ti/releases/latest/download/";

/// Known FidelityFX release with prebuilt DX12 DLLs, used when the API is unavailable.
const FSR_FALLBACK_TAG: &str = "v2.3.0";
const FSR_FALLBACK_ZIP: &str = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/download/v2.3.0/FidelityFX-Samples-v2.3.0-prebuilt.zip";

/// The latest release described without the API: the asset names this launcher needs,
/// each with its direct download link (checked against SHA256SUMS.txt as usual).
fn direct_larp_release() -> GitHubRelease {
    let asset = |name: &str| GitHubAsset {
        name: name.to_string(),
        browser_download_url: format!("{LARP_LATEST_DOWNLOAD}{name}"),
    };
    GitHubRelease {
        tag_name: "latest".to_string(),
        assets: vec![asset("SHA256SUMS.txt"), asset("larp.exe"), asset("shader-replace.zip")],
    }
}

const USER_AGENT: &str = "larp-launcher/0.2.2 (+https://github.com/paulotoddy234-coder/larp-pascal-gtx1050ti)";

/// Installation parameters passed to the background worker thread.
#[derive(Debug, Clone)]
pub struct InstallRequest {
    pub install_dir: PathBuf,
    pub profile: ProfileId,
    pub preset: TailoredPreset,
    pub create_desktop_shortcut: bool,
    pub is_en: bool,
}

/// Progress events emitted by the installer thread to the UI.
#[derive(Debug, Clone)]
pub enum InstallEvent {
    Step(String),
    Progress(f32),
    Log(String),
    Warning(String),
    Finished {
        ok: bool,
        fsr_available: bool,
        summary: String,
    },
}

/// Quick snapshot of what is already installed on disk.
#[derive(Debug, Clone, Default)]
pub struct InstallStatus {
    pub has_larp_exe: bool,
    pub has_agility_sdk: bool,
    pub has_shader_replace: bool,
    pub has_fsr: bool,
    pub has_settings_ini: bool,
}

impl InstallStatus {
    /// True if all mandatory components to run the game are present.
    pub fn is_ready(&self) -> bool {
        self.has_larp_exe && self.has_agility_sdk && self.has_shader_replace
    }
}

/// Inspect `install_dir` to determine which components are already installed.
pub fn check_installation_status(install_dir: &Path) -> InstallStatus {
    let larp_exe = install_dir.join("bin").join("larp.exe");
    let agility = install_dir.join("bin").join("D3D12").join("D3D12Core.dll");
    let shader_dir = install_dir.join("shader-replace");
    let fsr_dir = install_dir.join("bin").join("fsr");
    let settings = install_dir
        .join("data")
        .join(DEFAULT_TITLE_ID)
        .join("settings.ini");

    let has_fsr = fs::read_dir(&fsr_dir)
        .ok()
        .map(|entries| {
            entries.flatten().any(|e| {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                name.starts_with("amd_fidelityfx_") && name.ends_with("_dx12.dll")
            })
        })
        .unwrap_or(false);

    let has_shader_replace = shader_dir.join("no-rt").is_dir()
        || fs::read_dir(&shader_dir)
            .ok()
            .map(|mut d| d.next().is_some())
            .unwrap_or(false);

    InstallStatus {
        has_larp_exe: larp_exe.is_file(),
        has_agility_sdk: agility.is_file(),
        has_shader_replace,
        has_fsr,
        has_settings_ini: settings.is_file(),
    }
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

/// Spawn the installer on a dedicated worker thread so the egui UI never blocks.
pub fn start_install_thread(
    req: InstallRequest,
    tx: Sender<InstallEvent>,
    ctx: eframe::egui::Context,
) {
    std::thread::spawn(move || {
        let send = |ev: InstallEvent| {
            let _ = tx.send(ev);
            ctx.request_repaint();
        };

        match run_install(&req, &send) {
            Ok((fsr_available, msg)) => {
                send(InstallEvent::Progress(1.0));
                send(InstallEvent::Finished {
                    ok: true,
                    fsr_available,
                    summary: msg,
                });
            }
            Err(err) => {
                send(InstallEvent::Log(format!("[ERROR] {err}")));
                send(InstallEvent::Finished {
                    ok: false,
                    fsr_available: false,
                    summary: err,
                });
            }
        }
    });
}

fn run_install(
    req: &InstallRequest,
    send: &dyn Fn(InstallEvent),
) -> Result<(bool, String), String> {
    let en = req.is_en;
    let bin_dir = req.install_dir.join("bin");
    let d3d12_dir = bin_dir.join("D3D12");
    let fsr_dir = bin_dir.join("fsr");
    let shader_dir = req.install_dir.join("shader-replace");
    let data_title_dir = req.install_dir.join("data").join(DEFAULT_TITLE_ID);
    let cache_dir = req.install_dir.join("cache");
    let logs_dir = req.install_dir.join("logs");
    let assets_local_dir = req.install_dir.join("assets").join("local");
    let tmp_dir = req.install_dir.join(".tmp-download");

    send(InstallEvent::Step(if en {
        "Creating installation folders...".to_string()
    } else {
        "Criando pastas de instalação...".to_string()
    }));
    send(InstallEvent::Progress(0.03));

    for dir in [
        &bin_dir,
        &d3d12_dir,
        &fsr_dir,
        &shader_dir,
        &data_title_dir,
        &cache_dir,
        &logs_dir,
        &assets_local_dir,
        &tmp_dir,
    ] {
        fs::create_dir_all(dir)
            .map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
    }
    send(InstallEvent::Log(format!(
        "Install root: {}",
        req.install_dir.display()
    )));

    let agent = build_http_agent();

    // 1. Fetch latest larp-pascal-gtx1050ti GitHub Release metadata.
    send(InstallEvent::Step(if en {
        "Fetching latest release from GitHub...".to_string()
    } else {
        "Consultando o release mais recente no GitHub...".to_string()
    }));
    send(InstallEvent::Progress(0.08));

    // The REST API allows only 60 anonymous calls an hour per IP address (shared by
    // everyone behind the same router or CGNAT), so a 403 there is common. The
    // `releases/latest/download/<name>` links are not rate-limited: fall back to them.
    let release: GitHubRelease = match fetch_json(&agent, LARP_RELEASE_API) {
        Ok(r) => r,
        Err(e) => {
            send(InstallEvent::Log(format!(
                "GitHub API unavailable ({e}); using the direct release download links."
            )));
            direct_larp_release()
        }
    };
    send(InstallEvent::Log(format!(
        "Release found: {} ({} assets)",
        release.tag_name,
        release.assets.len()
    )));

    // Download and parse SHA256SUMS.txt first (mandatory).
    let sums_asset = find_asset_exact(&release.assets, "SHA256SUMS.txt").ok_or_else(|| {
        if en {
            "Release is missing SHA256SUMS.txt — aborting for security.".to_string()
        } else {
            "SHA256SUMS.txt não encontrado no release — instalação interrompida por segurança."
                .to_string()
        }
    })?;

    let sums_text = fetch_text(&agent, &sums_asset.browser_download_url)
        .map_err(|e| format!("Failed to download SHA256SUMS.txt: {e}"))?;
    let sha_map = parse_sha256sums(&sums_text);
    if sha_map.is_empty() {
        return Err(if en {
            "SHA256SUMS.txt is empty or could not be parsed.".to_string()
        } else {
            "SHA256SUMS.txt está vazio ou inválido.".to_string()
        });
    }
    send(InstallEvent::Log(format!(
        "Loaded {} SHA-256 checksum(s) from SHA256SUMS.txt",
        sha_map.len()
    )));

    // Choose the appropriate binary asset (AMD experimental tries larp-amd.exe first, then larp.exe).
    let exe_asset = if req.profile.is_amd() {
        if let Some(amd) = find_asset_exact(&release.assets, "larp-amd.exe") {
            send(InstallEvent::Log(
                "Using experimental AMD build (larp-amd.exe + cgz12345 no-mesh patch).".to_string(),
            ));
            amd
        } else {
            send(InstallEvent::Warning(if en {
                "larp-amd.exe not found in release; falling back to larp.exe.".to_string()
            } else {
                "larp-amd.exe não encontrado no release; usando larp.exe como alternativa."
                    .to_string()
            }));
            find_asset_exact(&release.assets, "larp.exe").ok_or_else(|| {
                "Release is missing larp.exe (and larp-amd.exe).".to_string()
            })?
        }
    } else {
        find_asset_exact(&release.assets, "larp.exe")
            .ok_or_else(|| "Release is missing larp.exe.".to_string())?
    };

    let shader_asset = find_asset_exact(&release.assets, "shader-replace.zip")
        .ok_or_else(|| "Release is missing shader-replace.zip.".to_string())?;

    // 2. Download and verify larp.exe.
    send(InstallEvent::Step(if en {
        format!("Downloading {}...", exe_asset.name)
    } else {
        format!("Baixando {}...", exe_asset.name)
    }));
    let tmp_exe = tmp_dir.join(&exe_asset.name);
    download_file_with_progress(&agent, &exe_asset.browser_download_url, &tmp_exe, |frac| {
        send(InstallEvent::Progress(0.12 + frac * 0.23));
    })?;

    send(InstallEvent::Step(if en {
        format!("Verifying SHA-256 for {}...", exe_asset.name)
    } else {
        format!("Conferindo SHA-256 de {}...", exe_asset.name)
    }));
    let expected_exe_hash = lookup_sha256(&sha_map, &exe_asset.name).ok_or_else(|| {
        let _ = fs::remove_file(&tmp_exe);
        format!(
            "SHA256SUMS.txt does not contain an entry for {}",
            exe_asset.name
        )
    })?;
    if let Err(e) = verify_sha256(&tmp_exe, expected_exe_hash) {
        let _ = fs::remove_file(&tmp_exe);
        return Err(if en {
            format!("SHA-256 mismatch for {} — aborting: {e}", exe_asset.name)
        } else {
            format!(
                "SHA-256 não confere para {} — instalação cancelada: {e}",
                exe_asset.name
            )
        });
    }
    let final_exe = bin_dir.join("larp.exe");
    replace_file(&tmp_exe, &final_exe)?;
    send(InstallEvent::Log(format!(
        "Verified {} (SHA-256 OK) -> {}",
        exe_asset.name,
        final_exe.display()
    )));

    // 3. Download, verify, and extract shader-replace.zip.
    send(InstallEvent::Step(if en {
        "Downloading shader-replace.zip...".to_string()
    } else {
        "Baixando shader-replace.zip...".to_string()
    }));
    let tmp_shaders = tmp_dir.join("shader-replace.zip");
    download_file_with_progress(
        &agent,
        &shader_asset.browser_download_url,
        &tmp_shaders,
        |frac| {
            send(InstallEvent::Progress(0.35 + frac * 0.15));
        },
    )?;

    send(InstallEvent::Step(if en {
        "Verifying SHA-256 for shader-replace.zip...".to_string()
    } else {
        "Conferindo SHA-256 de shader-replace.zip...".to_string()
    }));
    let expected_shader_hash = lookup_sha256(&sha_map, &shader_asset.name).ok_or_else(|| {
        let _ = fs::remove_file(&tmp_shaders);
        format!(
            "SHA256SUMS.txt does not contain an entry for {}",
            shader_asset.name
        )
    })?;
    if let Err(e) = verify_sha256(&tmp_shaders, expected_shader_hash) {
        let _ = fs::remove_file(&tmp_shaders);
        return Err(if en {
            format!("SHA-256 mismatch for shader-replace.zip — aborting: {e}")
        } else {
            format!("SHA-256 não confere para shader-replace.zip — instalação cancelada: {e}")
        });
    }
    send(InstallEvent::Log(
        "Verified shader-replace.zip (SHA-256 OK). Extracting...".to_string(),
    ));
    let shader_count = extract_shader_replace_zip(&tmp_shaders, &shader_dir)?;
    let _ = fs::remove_file(&tmp_shaders);
    send(InstallEvent::Log(format!(
        "Extracted {shader_count} file(s) into {}",
        shader_dir.display()
    )));

    // 4. Download and extract DirectX 12 Agility SDK 1.620.2 from NuGet.
    send(InstallEvent::Step(if en {
        "Downloading DirectX 12 Agility SDK 1.620.2...".to_string()
    } else {
        "Baixando Agility SDK 1.620.2 (Microsoft.Direct3D.D3D12)...".to_string()
    }));
    let tmp_agility = tmp_dir.join("agility-sdk-1.620.2.nupkg");
    download_file_with_progress(&agent, AGILITY_SDK_NUPKG_URL, &tmp_agility, |frac| {
        send(InstallEvent::Progress(0.50 + frac * 0.20));
    })?;
    let agility_files = extract_agility_sdk(&tmp_agility, &d3d12_dir)?;
    let _ = fs::remove_file(&tmp_agility);
    send(InstallEvent::Log(format!(
        "Extracted Agility SDK DLLs ({}) to {}",
        agility_files.join(", "),
        d3d12_dir.display()
    )));

    // 5. Download and extract official AMD FSR 3.1 DLLs (non-fatal if it fails).
    send(InstallEvent::Step(if en {
        "Downloading official AMD FSR 3.1 DLLs (FidelityFX SDK)...".to_string()
    } else {
        "Baixando FSR 3.1 oficial da AMD (FidelityFX SDK)...".to_string()
    }));
    let fsr_available = match download_and_extract_fsr(&agent, &tmp_dir, &fsr_dir, send) {
        Ok(extracted) if !extracted.is_empty() => {
            send(InstallEvent::Log(format!(
                "Extracted FSR 3.1 DLLs ({}) to {}",
                extracted.join(", "),
                fsr_dir.display()
            )));
            true
        }
        Ok(_) => {
            send(InstallEvent::Warning(if en {
                "No amd_fidelityfx_*_dx12.dll files were found in the AMD FidelityFX release. Continuing without frame generation.".to_string()
            } else {
                "Nenhuma DLL amd_fidelityfx_*_dx12.dll encontrada no release da AMD. Seguindo sem geração de quadros.".to_string()
            }));
            false
        }
        Err(err) => {
            send(InstallEvent::Warning(if en {
                format!("AMD FSR 3.1 download failed ({err}). Continuing without frame generation.")
            } else {
                format!("Falha ao baixar o FSR 3.1 da AMD ({err}). Seguindo sem geração de quadros.")
            }));
            false
        }
    };

    // 6. Write data\<titleid>\settings.ini for the chosen profile.
    send(InstallEvent::Step(if en {
        "Generating settings.ini...".to_string()
    } else {
        "Criando settings.ini com o perfil escolhido...".to_string()
    }));
    send(InstallEvent::Progress(0.92));

    let ini_content = generate_settings_ini_from_preset(req.profile, &req.preset, fsr_available);
    let ini_path = data_title_dir.join("settings.ini");
    fs::write(&ini_path, ini_content)
        .map_err(|e| format!("Failed to write {}: {e}", ini_path.display()))?;
    send(InstallEvent::Log(format!(
        "Wrote {}",
        ini_path.display()
    )));

    // 7. Optional Desktop shortcut pointing to this launcher.
    if req.create_desktop_shortcut {
        send(InstallEvent::Step(if en {
            "Creating Desktop shortcut...".to_string()
        } else {
            "Criando atalho na Área de Trabalho...".to_string()
        }));
        match create_desktop_shortcut(&req.install_dir) {
            Ok(lnk) => send(InstallEvent::Log(format!(
                "Desktop shortcut created: {}",
                lnk.display()
            ))),
            Err(e) => send(InstallEvent::Warning(if en {
                format!("Could not create Desktop shortcut: {e}")
            } else {
                format!("Não foi possível criar o atalho na Área de Trabalho: {e}")
            })),
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);

    let summary = if en {
        if fsr_available {
            format!(
                "Installation complete (release {}, FSR 3.1 ready).",
                release.tag_name
            )
        } else {
            format!(
                "Installation complete (release {}, without FSR 3.1 frame generation).",
                release.tag_name
            )
        }
    } else if fsr_available {
        format!(
            "Instalação concluída (release {}, FSR 3.1 pronto).",
            release.tag_name
        )
    } else {
        format!(
            "Instalação concluída (release {}, sem geração de quadros FSR 3.1).",
            release.tag_name
        )
    };

    Ok((fsr_available, summary))
}

fn build_http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build();
    ureq::Agent::new_with_config(config)
}

fn fetch_json<T: for<'de> Deserialize<'de>>(agent: &ureq::Agent, url: &str) -> Result<T, String> {
    let mut resp = agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("HTTP GET {url} failed: {e}"))?;
    resp.body_mut()
        .read_json::<T>()
        .map_err(|e| format!("JSON parse from {url} failed: {e}"))
}

fn fetch_text(agent: &ureq::Agent, url: &str) -> Result<String, String> {
    let mut resp = agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .call()
        .map_err(|e| format!("HTTP GET {url} failed: {e}"))?;
    resp.body_mut()
        .read_to_string()
        .map_err(|e| format!("Reading text from {url} failed: {e}"))
}

fn download_file_with_progress(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    on_progress: impl Fn(f32),
) -> Result<u64, String> {
    let mut resp = agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .call()
        .map_err(|e| format!("HTTP download {url} failed: {e}"))?;

    let total_len = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let file = File::create(dest)
        .map_err(|e| format!("Failed to create {}: {e}", dest.display()))?;
    let mut writer = BufWriter::new(file);
    let mut reader = resp.body_mut().as_reader();

    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Read error while downloading {url}: {e}"))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("Write error to {}: {e}", dest.display()))?;
        downloaded += n as u64;
        if let Some(total) = total_len {
            if total > 0 {
                on_progress((downloaded as f32 / total as f32).clamp(0.0, 1.0));
            }
        }
    }

    writer
        .flush()
        .map_err(|e| format!("Flush error on {}: {e}", dest.display()))?;
    on_progress(1.0);
    Ok(downloaded)
}

fn find_asset_exact<'a>(assets: &'a [GitHubAsset], name: &str) -> Option<&'a GitHubAsset> {
    assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case(name))
}

fn replace_file(src: &Path, dst: &Path) -> Result<(), String> {
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    fs::rename(src, dst)
        .or_else(|_| fs::copy(src, dst).map(|_| ()).and_then(|_| fs::remove_file(src)))
        .map_err(|e| format!("Failed to move {} to {}: {e}", src.display(), dst.display()))
}

/// Parse a standard `SHA256SUMS.txt` file into a map of lowercase filename -> lowercase 64-hex hash.
pub fn parse_sha256sums(content: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let Some(hash_raw) = parts.next() else {
            continue;
        };
        let Some(rest) = parts.next() else {
            continue;
        };
        let hash = hash_raw.trim().to_ascii_lowercase();
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let file_part = rest.trim().trim_start_matches('*').trim_start_matches("./");
        let file_name = Path::new(file_part)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(file_part)
            .to_ascii_lowercase();
        if !file_name.is_empty() {
            map.insert(file_name, hash);
        }
    }
    map
}

/// Look up an asset filename (case-insensitive) in a parsed `SHA256SUMS` table.
pub fn lookup_sha256<'a>(map: &'a HashMap<String, String>, filename: &str) -> Option<&'a str> {
    map.get(&filename.to_ascii_lowercase()).map(String::as_str)
}

/// Compute lowercase hex SHA-256 digest of a file on disk using streaming reads.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|e| format!("Failed to open {} for hashing: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Read error hashing {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    let digest = hasher.finalize();
    Ok(bytes_to_hex(&digest))
}

/// Verify that `path` matches `expected_hex` (case-insensitive).
pub fn verify_sha256(path: &Path, expected_hex: &str) -> Result<(), String> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    let actual = sha256_file(path)?;
    if actual == expected {
        Ok(())
    } else {
        Err(format!("expected {expected}, got {actual}"))
    }
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Extract `shader-replace.zip` safely into `dest_dir`, stripping a redundant top-level `shader-replace/` folder if present.
pub fn extract_shader_replace_zip(zip_path: &Path, dest_dir: &Path) -> Result<usize, String> {
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open {}: {e}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("Invalid zip {}: {e}", zip_path.display()))?;

    let mut extracted = 0usize;
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read zip entry {i}: {e}"))?;
        let Some(rel_path) = entry.enclosed_name() else {
            continue;
        };

        // Strip a leading `shader-replace/` component if the archive wraps files inside it.
        let clean_rel = rel_path
            .strip_prefix("shader-replace")
            .unwrap_or(&rel_path)
            .to_path_buf();
        if clean_rel.as_os_str().is_empty() {
            continue;
        }

        let target = dest_dir.join(&clean_rel);
        if entry.is_dir() {
            fs::create_dir_all(&target)
                .map_err(|e| format!("Failed to create dir {}: {e}", target.display()))?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create dir {}: {e}", parent.display()))?;
            }
            let mut out = File::create(&target)
                .map_err(|e| format!("Failed to create {}: {e}", target.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Failed to extract {}: {e}", target.display()))?;
            extracted += 1;
        }
    }
    Ok(extracted)
}

/// Extract `D3D12Core.dll` and `d3d12SDKLayers.dll` (x64) from the Agility SDK `.nupkg` zip.
pub fn extract_agility_sdk(nupkg_path: &Path, d3d12_dir: &Path) -> Result<Vec<String>, String> {
    let file = File::open(nupkg_path)
        .map_err(|e| format!("Failed to open Agility SDK nupkg: {e}"))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("Invalid Agility SDK nupkg archive: {e}"))?;

    fs::create_dir_all(d3d12_dir)
        .map_err(|e| format!("Failed to create {}: {e}", d3d12_dir.display()))?;

    let mut extracted = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read nupkg entry {i}: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let normalized = entry.name().replace('\\', "/").to_ascii_lowercase();
        let target_name = if normalized.ends_with("x64/d3d12core.dll") {
            Some("D3D12Core.dll")
        } else if normalized.ends_with("x64/d3d12sdklayers.dll") {
            Some("d3d12SDKLayers.dll")
        } else {
            None
        };

        if let Some(name) = target_name {
            let dst = d3d12_dir.join(name);
            let mut out = File::create(&dst)
                .map_err(|e| format!("Failed to write {}: {e}", dst.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Failed to extract {name}: {e}"))?;
            extracted.push(name.to_string());
        }
    }

    if !extracted.iter().any(|n| n.eq_ignore_ascii_case("D3D12Core.dll")) {
        return Err("D3D12Core.dll (x64) was not found inside the Agility SDK package.".to_string());
    }
    Ok(extracted)
}

fn download_and_extract_fsr(
    agent: &ureq::Agent,
    tmp_dir: &Path,
    fsr_dir: &Path,
    send: &dyn Fn(InstallEvent),
) -> Result<Vec<String>, String> {
    // First inspect the latest release; if it lacks a suitable zip asset, scan recent releases.
    let mut candidates: Vec<GitHubRelease> = Vec::new();
    if let Ok(latest) = fetch_json::<GitHubRelease>(agent, FSR_RELEASE_API) {
        candidates.push(latest);
    }
    if candidates
        .first()
        .and_then(|r| pick_fsr_zip_asset(&r.assets))
        .is_none()
    {
        if let Ok(list) = fetch_json::<Vec<GitHubRelease>>(agent, FSR_RELEASES_LIST_API) {
            candidates.extend(list);
        }
    }
    // API rate-limited or down: use a known release with prebuilt DLLs.
    candidates.push(GitHubRelease {
        tag_name: FSR_FALLBACK_TAG.to_string(),
        assets: vec![GitHubAsset {
            name: "FidelityFX-Samples-v2.3.0-prebuilt.zip".to_string(),
            browser_download_url: FSR_FALLBACK_ZIP.to_string(),
        }],
    });

    let (tag, asset) = candidates
        .iter()
        .find_map(|rel| pick_fsr_zip_asset(&rel.assets).map(|a| (rel.tag_name.as_str(), a)))
        .ok_or_else(|| "No zip asset found in AMD FidelityFX-SDK GitHub releases".to_string())?;

    send(InstallEvent::Log(format!(
        "Found AMD FidelityFX SDK {tag}: {}",
        asset.name
    )));

    let tmp_zip = tmp_dir.join("fidelityfx-sdk.zip");
    download_file_with_progress(agent, &asset.browser_download_url, &tmp_zip, |frac| {
        send(InstallEvent::Progress(0.70 + frac * 0.20));
    })?;

    let extracted = extract_fsr_dlls(&tmp_zip, fsr_dir)?;
    let _ = fs::remove_file(&tmp_zip);
    Ok(extracted)
}

fn pick_fsr_zip_asset(assets: &[GitHubAsset]) -> Option<&GitHubAsset> {
    // Prefer prebuilt signed DLL zip if attached, otherwise the main SDK zip.
    assets
        .iter()
        .find(|a| {
            let n = a.name.to_ascii_lowercase();
            n.ends_with(".zip") && (n.contains("prebuilt") || n.contains("dll") || n.contains("sdk"))
        })
        .or_else(|| {
            assets
                .iter()
                .find(|a| a.name.to_ascii_lowercase().ends_with(".zip"))
        })
}

/// Extract ONLY `amd_fidelityfx_*_dx12.dll` (x64) files into `fsr_dir`.
pub fn extract_fsr_dlls(zip_path: &Path, fsr_dir: &Path) -> Result<Vec<String>, String> {
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open FidelityFX zip: {e}"))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("Invalid FidelityFX zip: {e}"))?;

    fs::create_dir_all(fsr_dir)
        .map_err(|e| format!("Failed to create {}: {e}", fsr_dir.display()))?;

    let mut extracted = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read FidelityFX zip entry {i}: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let norm = entry.name().replace('\\', "/");
        let lower_path = norm.to_ascii_lowercase();
        let file_name = norm.rsplit('/').next().unwrap_or(&norm);
        let lower_name = file_name.to_ascii_lowercase();

        if !lower_name.starts_with("amd_fidelityfx_") || !lower_name.ends_with("_dx12.dll") {
            continue;
        }
        // Skip non-x64 or debug-only builds when release x64 DLLs exist.
        if lower_path.contains("/arm64/")
            || lower_path.contains("/x86/")
            || lower_path.contains("/win32/")
            || lower_path.contains("/debug/")
        {
            continue;
        }

        let dst = fsr_dir.join(file_name);
        let mut out = File::create(&dst)
            .map_err(|e| format!("Failed to write {}: {e}", dst.display()))?;
        io::copy(&mut entry, &mut out)
            .map_err(|e| format!("Failed to extract {file_name}: {e}"))?;
        if !extracted.iter().any(|n: &String| n.eq_ignore_ascii_case(file_name)) {
            extracted.push(file_name.to_string());
        }
    }

    Ok(extracted)
}

/// Copy a user-chosen background image into `<install_dir>\assets\local\fundo.<ext>`.
pub fn copy_background_image(src: &Path, install_dir: &Path) -> Result<PathBuf, String> {
    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg"))
        .ok_or_else(|| "Unsupported image extension (use PNG or JPG).".to_string())?;

    let local_dir = install_dir.join("assets").join("local");
    fs::create_dir_all(&local_dir)
        .map_err(|e| format!("Failed to create {}: {e}", local_dir.display()))?;

    // Clean up any older `fundo.*` files so only the newly selected background remains.
    if let Ok(entries) = fs::read_dir(&local_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.starts_with("fundo.") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    let dst = local_dir.join(format!("fundo.{ext}"));
    fs::copy(src, &dst)
        .map_err(|e| format!("Failed to copy background image to {}: {e}", dst.display()))?;
    Ok(dst)
}

/// Remove any saved local background image under `<install_dir>\assets\local\fundo.*`.
pub fn clear_background_image(install_dir: &Path) {
    let local_dir = install_dir.join("assets").join("local");
    if let Ok(entries) = fs::read_dir(&local_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.starts_with("fundo.") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

/// Find an existing `assets\local\fundo.*` image inside `install_dir`.
pub fn find_saved_background_image(install_dir: &Path) -> Option<PathBuf> {
    let local_dir = install_dir.join("assets").join("local");
    for ext in ["png", "jpg", "jpeg"] {
        let candidate = local_dir.join(format!("fundo.{ext}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Create a `.lnk` Desktop shortcut pointing to the running launcher executable.
pub fn create_desktop_shortcut(install_dir: &Path) -> Result<PathBuf, String> {
    let desktop = crate::system::desktop_dir();
    let lnk_path = desktop.join("LARP Pascal Launcher.lnk");
    let exe_path = std::env::current_exe()
        .map_err(|e| format!("Failed to locate launcher executable: {e}"))?;
    let workdir = exe_path.parent().unwrap_or(install_dir);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let script = r#"
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut($env:LARP_LNK_DST)
$s.TargetPath = $env:LARP_LNK_TARGET
$s.WorkingDirectory = $env:LARP_LNK_WORKDIR
$s.Description = 'LARP Pascal Launcher'
$s.Save()
"#;
        let output = std::process::Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .env("LARP_LNK_DST", &lnk_path)
            .env("LARP_LNK_TARGET", &exe_path)
            .env("LARP_LNK_WORKDIR", workdir)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|e| format!("Failed to invoke PowerShell for shortcut: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("PowerShell shortcut creation failed: {}", stderr.trim()));
        }
        Ok(lnk_path)
    }

    #[cfg(not(windows))]
    {
        let _ = (workdir, exe_path);
        Err("Desktop shortcuts are only supported on Windows.".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sha256sums_formats_and_verifies_file() {
        let sample = "\
# Release checksums
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  empty.bin
2CF24DBA5FB0A30E26E83B2AC5B9E29E1B161E5C1FA7425E73043362938B9824 *./hello.txt
invalid-line-ignored
";
        let map = parse_sha256sums(sample);
        assert_eq!(map.len(), 2);
        assert_eq!(
            lookup_sha256(&map, "EMPTY.BIN"),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert_eq!(
            lookup_sha256(&map, "hello.txt"),
            Some("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
        );

        let tmp = std::env::temp_dir().join(format!("larp-sha-test-{}.txt", std::process::id()));
        fs::write(&tmp, b"hello").unwrap();
        assert!(verify_sha256(
            &tmp,
            "2CF24DBA5FB0A30E26E83B2AC5B9E29E1B161E5C1FA7425E73043362938B9824"
        )
        .is_ok());
        assert!(verify_sha256(
            &tmp,
            "0000000000000000000000000000000000000000000000000000000000000000"
        )
        .is_err());
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn extracts_agility_and_fsr_dlls_selectively() {
        use zip::write::SimpleFileOptions;
        use zip::ZipWriter;

        let base = std::env::temp_dir().join(format!("larp-zip-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // Build a mock Agility SDK .nupkg.
        let nupkg = base.join("agility.nupkg");
        {
            let f = File::create(&nupkg).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("build/native/bin/x64/D3D12Core.dll", opts)
                .unwrap();
            zw.write_all(b"core").unwrap();
            zw.start_file("build/native/bin/x64/d3d12SDKLayers.dll", opts)
                .unwrap();
            zw.write_all(b"layers").unwrap();
            zw.start_file("build/native/bin/arm64/D3D12Core.dll", opts)
                .unwrap();
            zw.write_all(b"arm").unwrap();
            zw.finish().unwrap();
        }
        let d3d12_out = base.join("D3D12");
        let extracted = extract_agility_sdk(&nupkg, &d3d12_out).unwrap();
        assert_eq!(extracted.len(), 2);
        assert_eq!(fs::read(d3d12_out.join("D3D12Core.dll")).unwrap(), b"core");
        assert_eq!(
            fs::read(d3d12_out.join("d3d12SDKLayers.dll")).unwrap(),
            b"layers"
        );

        // Build a mock FidelityFX SDK zip.
        let fsr_zip = base.join("fsr.zip");
        {
            let f = File::create(&fsr_zip).unwrap();
            let mut zw = ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("PrebuiltSignedDLL/amd_fidelityfx_loader_dx12.dll", opts)
                .unwrap();
            zw.write_all(b"loader").unwrap();
            zw.start_file("PrebuiltSignedDLL/amd_fidelityfx_upscaler_dx12.dll", opts)
                .unwrap();
            zw.write_all(b"upscaler").unwrap();
            zw.start_file("PrebuiltSignedDLL/unrelated.dll", opts)
                .unwrap();
            zw.write_all(b"skip").unwrap();
            zw.finish().unwrap();
        }
        let fsr_out = base.join("fsr");
        let fsr_files = extract_fsr_dlls(&fsr_zip, &fsr_out).unwrap();
        assert_eq!(fsr_files.len(), 2);
        assert!(fsr_out.join("amd_fidelityfx_loader_dx12.dll").is_file());
        assert!(!fsr_out.join("unrelated.dll").is_file());

        let _ = fs::remove_dir_all(&base);
    }
}
