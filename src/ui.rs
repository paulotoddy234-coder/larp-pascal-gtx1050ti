// Vice City neon-sunset egui interface with PT-BR (default) / EN switching and custom wallpaper support.

use crate::install::{
    check_installation_status, clear_background_image, copy_background_image,
    find_saved_background_image, start_install_thread, InstallEvent, InstallRequest, InstallStatus,
};
use crate::logs::export_logs_zip;
use crate::profiles::{
    build_launch_env, build_tailored_preset, generate_settings_ini_from_preset, recommend_profile,
    DiskKind, FpsEstimate, FrameGenMode, HardwareSummary, LaunchOptions, PresetRecommendation,
    ProfileId, TailoredPreset, TextureDetail, UpscalerMode, WarningSeverity, DEFAULT_TITLE_ID,
};
use crate::run::{spawn_larp, RunEvent, RunMode, RunRequest, RunningProcess};
use crate::system::{
    default_install_dir, desktop_dir, detect_disk_kind, detect_free_space_mb, detect_hardware,
    validate_game_dir, GAME_EXE_NAME,
};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontFamily, FontId, Frame, Layout, Margin, Mesh, Pos2,
    Rect, RichText, ScrollArea, Shape, Stroke, TextStyle, TextureHandle, TextureOptions, Vec2,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

const STORAGE_KEY: &str = "larp_pascal_launcher_state_v1";

// Vice City neon sunset palette.
const NEON_PINK: Color32 = Color32::from_rgb(255, 46, 147);
const NEON_PURPLE: Color32 = Color32::from_rgb(168, 85, 247);
const NEON_ORANGE: Color32 = Color32::from_rgb(255, 122, 56);
const NEON_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
const SUCCESS_GREEN: Color32 = Color32::from_rgb(52, 211, 153);
const WARN_AMBER: Color32 = Color32::from_rgb(251, 191, 36);
const ERR_RED: Color32 = Color32::from_rgb(248, 113, 113);
const CARD_BG: Color32 = Color32::from_rgba_premultiplied(16, 10, 30, 224);
const CARD_ALT_BG: Color32 = Color32::from_rgba_premultiplied(24, 15, 44, 232);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(245, 240, 255);
const TEXT_MUTED: Color32 = Color32::from_rgb(186, 174, 214);

/// Supported UI languages (Brazilian Portuguese by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Language {
    PtBr,
    En,
}

impl Language {
    fn is_en(self) -> bool {
        matches!(self, Self::En)
    }

    fn tr<'a>(self, pt: &'a str, en: &'a str) -> &'a str {
        match self {
            Self::PtBr => pt,
            Self::En => en,
        }
    }
}

/// Active navigation screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Screen {
    Welcome,
    GameFolder,
    Install,
    Preload,
    Play,
    Troubleshoot,
    Settings,
}

/// Persisted user configuration saved via `eframe::Storage`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedConfig {
    language: Language,
    install_dir: PathBuf,
    game_dir: Option<PathBuf>,
    selected_profile: Option<ProfileId>,
    disk_override: Option<DiskKind>,
    #[serde(default)]
    cache_disk_override: Option<DiskKind>,
    #[serde(default)]
    prefer_low_latency: bool,
    #[serde(default)]
    chosen_preset: Option<TailoredPreset>,
    #[serde(default)]
    preset_is_custom: bool,
    options: LaunchOptions,
    create_desktop_shortcut: bool,
    background_image: Option<PathBuf>,
}

impl Default for PersistedConfig {
    fn default() -> Self {
        Self {
            language: Language::PtBr,
            install_dir: default_install_dir(),
            game_dir: None,
            selected_profile: None,
            disk_override: None,
            cache_disk_override: None,
            prefer_low_latency: false,
            chosen_preset: None,
            preset_is_custom: false,
            options: LaunchOptions::default(),
            create_desktop_shortcut: true,
            background_image: None,
        }
    }
}

/// Main `eframe::App` state for the LARP Pascal launcher.
pub struct LarpLauncherApp {
    config: PersistedConfig,
    screen: Screen,
    hardware: HardwareSummary,
    recommended_profile: ProfileId,
    recommendation: PresetRecommendation,
    customizing_preset: bool,
    draft_preset: TailoredPreset,
    preset_feedback: Option<(bool, String)>,
    install_status: InstallStatus,
    game_dir_input: String,
    game_dir_valid: bool,
    game_dir_error: Option<String>,
    install_dir_input: String,

    // Background installation state.
    installing: bool,
    install_progress: f32,
    install_step: String,
    install_warnings: Vec<String>,
    install_summary: Option<(bool, String)>,
    install_rx: Option<Receiver<InstallEvent>>,

    // Running child process state (Preload or Play).
    active_proc: Option<RunningProcess>,
    run_rx: Option<Receiver<RunEvent>>,
    preload_progress: Option<f32>,
    run_started_at: Option<Instant>,
    run_status_msg: Option<String>,
    run_log: Vec<String>,

    // General launcher log (also exported in the troubleshooting ZIP).
    launcher_log: Vec<String>,
    last_zip_result: Option<Result<PathBuf, String>>,

    // Custom background image texture and status.
    bg_texture: Option<TextureHandle>,
    bg_error: Option<String>,
    bg_loaded_once: bool,
}

impl LarpLauncherApp {
    /// Construct the launcher, restore saved configuration, and run initial hardware detection.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_theme(&cc.egui_ctx);

        let mut config: PersistedConfig = cc
            .storage
            .and_then(|s| eframe::get_value(s, STORAGE_KEY))
            .unwrap_or_default();

        if config.install_dir.as_os_str().is_empty() {
            config.install_dir = default_install_dir();
        }

        let hardware = detect_hardware(config.game_dir.as_deref(), &config.install_dir);
        let recommended_profile =
            recommend_profile(&hardware.gpu_name, hardware.vendor_id, hardware.vram_mb);

        let effective_profile = config.selected_profile.unwrap_or(recommended_profile);
        let recommendation = build_tailored_preset(
            &hardware,
            Some(effective_profile),
            config.disk_override,
            config.cache_disk_override,
            config.prefer_low_latency,
        );

        if config.selected_profile.is_none() {
            config.selected_profile = Some(recommended_profile);
            config.chosen_preset = Some(recommendation.preset.clone());
            config.preset_is_custom = false;
            config.options = recommendation.preset.to_launch_options();
        } else if config.chosen_preset.is_none() {
            // Migrate saved Task 15 configs seamlessly to include a persisted tailored preset.
            config.chosen_preset = Some(recommendation.preset.clone());
        }

        let draft_preset = config
            .chosen_preset
            .clone()
            .unwrap_or_else(|| recommendation.preset.clone());

        // Recover any previously saved local wallpaper under `<install_dir>\assets\local\fundo.*`.
        if config.background_image.is_none() {
            config.background_image = find_saved_background_image(&config.install_dir);
        }

        let game_dir_input = config
            .game_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (game_dir_valid, game_dir_error) = match &config.game_dir {
            Some(p) => match validate_game_dir(p) {
                Ok(_) => (true, None),
                Err(e) => (false, Some(e)),
            },
            None => (false, None),
        };

        let install_dir_input = config.install_dir.to_string_lossy().into_owned();
        let install_status = check_installation_status(&config.install_dir);

        let mut launcher_log = Vec::new();
        launcher_log.push(format!(
            "[init] GPU: {} ({}) | VRAM: {} MB | CPU: {} ({}c/{}t) | RAM: {} MB | Profile: {}",
            hardware.gpu_name,
            hardware.gpu_vendor.label(),
            hardware.vram_mb,
            hardware.cpu_name,
            hardware.cpu_cores,
            hardware.cpu_threads,
            hardware.total_ram_mb,
            effective_profile.id_str()
        ));

        Self {
            config,
            screen: Screen::Welcome,
            hardware,
            recommended_profile,
            recommendation,
            customizing_preset: false,
            draft_preset,
            preset_feedback: None,
            install_status,
            game_dir_input,
            game_dir_valid,
            game_dir_error,
            install_dir_input,
            installing: false,
            install_progress: 0.0,
            install_step: String::new(),
            install_warnings: Vec::new(),
            install_summary: None,
            install_rx: None,
            active_proc: None,
            run_rx: None,
            preload_progress: None,
            run_started_at: None,
            run_status_msg: None,
            run_log: Vec::new(),
            launcher_log,
            last_zip_result: None,
            bg_texture: None,
            bg_error: None,
            bg_loaded_once: false,
        }
    }

    fn active_profile(&self) -> ProfileId {
        self.config
            .selected_profile
            .unwrap_or(self.recommended_profile)
    }

    fn effective_disk(&self) -> DiskKind {
        self.config.disk_override.unwrap_or(self.hardware.game_disk)
    }

    fn effective_cache_disk(&self) -> DiskKind {
        self.config
            .cache_disk_override
            .unwrap_or(self.hardware.cache_disk)
    }

    fn active_preset(&self) -> TailoredPreset {
        self.config
            .chosen_preset
            .clone()
            .unwrap_or_else(|| self.recommendation.preset.clone())
    }

    fn recompute_recommendation(&mut self) {
        self.recommendation = build_tailored_preset(
            &self.hardware,
            Some(self.active_profile()),
            self.config.disk_override,
            self.config.cache_disk_override,
            self.config.prefer_low_latency,
        );
        if !self.config.preset_is_custom {
            self.draft_preset = self.recommendation.preset.clone();
        }
    }

    fn apply_preset(&mut self, mut preset: TailoredPreset, is_custom: bool) {
        // Respect entry-level GPU guard so sky light is never forced on unsupported GPUs.
        preset.sky_light_offered = self.recommendation.preset.sky_light_offered;
        if !preset.sky_light_offered {
            preset.sky_light = false;
        }
        self.config.selected_profile = Some(self.recommendation.profile);
        self.config.chosen_preset = Some(preset.clone());
        self.config.preset_is_custom = is_custom;
        self.config.options = preset.to_launch_options();
        self.draft_preset = preset;

        let lang = self.config.language;
        match self.rewrite_settings_ini() {
            Ok(path) => {
                self.push_log(format!(
                    "[preset] Applied {} preset (settings.ini -> {})",
                    if is_custom { "custom" } else { "recommended" },
                    path.display()
                ));
                self.preset_feedback = Some((
                    true,
                    lang.tr(
                        "Preset salvo! settings.ini e opções da tela Jogar foram preenchidos.",
                        "Preset saved! settings.ini and Play screen options have been updated.",
                    )
                    .to_string(),
                ));
            }
            Err(err) => {
                self.push_log(format!("[preset:warn] Could not write settings.ini yet: {err}"));
                self.preset_feedback = Some((
                    true,
                    format!(
                        "{} ({err})",
                        lang.tr(
                            "Preset salvo nas opções do launcher (o settings.ini será criado na instalação).",
                            "Preset saved in launcher config (settings.ini will be written during install).",
                        )
                    ),
                ));
            }
        }
    }

    /// Keep the persisted tailored preset in sync when checkboxes are toggled on the Play screen.
    fn sync_preset_from_play_options(&mut self) {
        let mut preset = self.active_preset();
        preset.sky_light = self.config.options.sky_light && preset.sky_light_offered;
        preset.vram_economy = self.config.options.vram_economy;
        preset.low_ram_mode = self.config.options.low_ram_mode;
        preset.perf_overlay = self.config.options.perf_overlay;
        preset.ssd_read_cache_gb = if self.config.options.ssd_read_cache {
            self.config.options.ssd_read_cache_gb.clamp(1, 8)
        } else {
            0
        };
        if let Some(skip) = self.config.options.skip_far_shadows {
            preset.skip_far_shadows = skip;
        }
        self.config.chosen_preset = Some(preset.clone());
        self.draft_preset = preset;
    }

    fn push_log(&mut self, line: impl Into<String>) {
        let s = line.into();
        self.launcher_log.push(s);
        if self.launcher_log.len() > 2000 {
            let drain = self.launcher_log.len() - 1500;
            self.launcher_log.drain(0..drain);
        }
    }

    fn refresh_hardware(&mut self) {
        self.hardware = detect_hardware(self.config.game_dir.as_deref(), &self.config.install_dir);
        self.recommended_profile = recommend_profile(
            &self.hardware.gpu_name,
            self.hardware.vendor_id,
            self.hardware.vram_mb,
        );
        self.recompute_recommendation();
        self.push_log(format!(
            "[detect] GPU={} ({}) VRAM={}MB CPU={} ({}c/{}t) RAM={}MB GameDisk={:?} CacheDisk={:?} FreeMB={:?} Res={:?} -> {}",
            self.hardware.gpu_name,
            self.hardware.gpu_vendor.label(),
            self.hardware.vram_mb,
            self.hardware.cpu_name,
            self.hardware.cpu_cores,
            self.hardware.cpu_threads,
            self.hardware.total_ram_mb,
            self.hardware.game_disk,
            self.hardware.cache_disk,
            self.hardware.cache_free_mb,
            self.hardware.monitor_resolution,
            self.recommended_profile.id_str()
        ));
    }

    fn apply_game_dir(&mut self, dir: PathBuf) {
        match validate_game_dir(&dir) {
            Ok(valid_dir) => {
                let detected_disk = detect_disk_kind(&valid_dir);
                self.hardware.game_disk = detected_disk;
                if detected_disk != DiskKind::Unknown {
                    self.config.disk_override = None;
                }
                self.recompute_recommendation();
                if detected_disk != DiskKind::Unknown {
                    let rec_gb = self.recommendation.preset.ssd_read_cache_gb;
                    self.config.options.ssd_read_cache = rec_gb > 0;
                    if rec_gb > 0 {
                        self.config.options.ssd_read_cache_gb = rec_gb;
                    }
                    self.sync_preset_from_play_options();
                }
                self.game_dir_input = valid_dir.to_string_lossy().into_owned();
                self.config.game_dir = Some(valid_dir.clone());
                self.game_dir_valid = true;
                self.game_dir_error = None;
                self.push_log(format!(
                    "[game] Valid game folder: {} (disk: {:?})",
                    valid_dir.display(),
                    detected_disk
                ));
            }
            Err(err) => {
                self.game_dir_input = dir.to_string_lossy().into_owned();
                self.game_dir_valid = false;
                self.game_dir_error = Some(err);
            }
        }
    }

    fn load_background_texture(&mut self, ctx: &egui::Context, path: &Path) {
        match image::open(path) {
            Ok(dyn_img) => {
                let rgba = dyn_img.to_rgba8();
                let size = [rgba.width() as usize, rgba.height() as usize];
                let color_img = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
                let tex = ctx.load_texture("user_wallpaper", color_img, TextureOptions::LINEAR);
                self.bg_texture = Some(tex);
                self.bg_error = None;
            }
            Err(err) => {
                self.bg_texture = None;
                self.bg_error = Some(format!("Failed to load background image: {err}"));
            }
        }
    }

    fn poll_background_tasks(&mut self) {
        // Drain installer messages.
        let mut install_done = false;
        let mut collected_install = Vec::new();
        if let Some(rx) = &self.install_rx {
            while let Ok(ev) = rx.try_recv() {
                collected_install.push(ev);
            }
        }
        for ev in collected_install {
            match ev {
                InstallEvent::Step(s) => self.install_step = s,
                InstallEvent::Progress(p) => self.install_progress = p.clamp(0.0, 1.0),
                InstallEvent::Log(line) => self.push_log(format!("[install] {line}")),
                InstallEvent::Warning(w) => {
                    self.push_log(format!("[install:warn] {w}"));
                    self.install_warnings.push(w);
                }
                InstallEvent::Finished {
                    ok,
                    fsr_available,
                    summary,
                } => {
                    self.installing = false;
                    self.install_summary = Some((ok, summary.clone()));
                    self.push_log(format!(
                        "[install:done] ok={ok} fsr={fsr_available} — {summary}"
                    ));
                    self.install_status = check_installation_status(&self.config.install_dir);
                    install_done = true;
                }
            }
        }
        if install_done {
            self.install_rx = None;
        }

        // Drain running process messages (preload / play).
        let mut proc_done = false;
        let mut collected_run = Vec::new();
        if let Some(rx) = &self.run_rx {
            while let Ok(ev) = rx.try_recv() {
                collected_run.push(ev);
            }
        }
        for ev in collected_run {
            match ev {
                RunEvent::Started { pid } => {
                    self.push_log(format!("[run] Process started (PID {pid})"));
                }
                RunEvent::Log(line) => {
                    self.run_log.push(line.clone());
                    if self.run_log.len() > 1200 {
                        let drain = self.run_log.len() - 900;
                        self.run_log.drain(0..drain);
                    }
                    self.push_log(format!("[larp] {line}"));
                }
                RunEvent::Progress(p) => {
                    self.preload_progress = Some(p.clamp(0.0, 1.0));
                }
                RunEvent::Finished {
                    mode,
                    exit_code,
                    error,
                } => {
                    let lang = self.config.language;
                    let msg = if let Some(err) = error {
                        format!(
                            "{}: {err}",
                            lang.tr("Processo interrompido", "Process stopped")
                        )
                    } else {
                        let code_str = exit_code
                            .map(|c| c.to_string())
                            .unwrap_or_else(|| "?".to_string());
                        match mode {
                            RunMode::Preload => {
                                self.preload_progress = Some(1.0);
                                format!(
                                    "{} (código {code_str})",
                                    lang.tr("Pré-carga finalizada", "Shader preload finished")
                                )
                            }
                            RunMode::Play => format!(
                                "{} (código {code_str})",
                                lang.tr("Jogo encerrado", "Game exited")
                            ),
                        }
                    };
                    self.push_log(format!("[run:done] {msg}"));
                    self.run_status_msg = Some(msg);
                    self.active_proc = None;
                    proc_done = true;
                }
            }
        }
        if proc_done {
            self.run_rx = None;
        }
    }

    fn start_install(&mut self, ctx: &egui::Context) {
        if self.installing {
            return;
        }
        self.config.install_dir = PathBuf::from(self.install_dir_input.trim());
        if self.config.install_dir.as_os_str().is_empty() {
            self.config.install_dir = default_install_dir();
            self.install_dir_input = self.config.install_dir.to_string_lossy().into_owned();
        }

        self.installing = true;
        self.install_progress = 0.0;
        self.install_warnings.clear();
        self.install_summary = None;
        self.install_step = self
            .config
            .language
            .tr("Preparando instalação...", "Preparing installation...")
            .to_string();

        let (tx, rx) = mpsc::channel();
        self.install_rx = Some(rx);
        let req = InstallRequest {
            install_dir: self.config.install_dir.clone(),
            profile: self.active_profile(),
            preset: self.active_preset(),
            create_desktop_shortcut: self.config.create_desktop_shortcut,
            is_en: self.config.language.is_en(),
        };
        start_install_thread(req, tx, ctx.clone());
    }

    fn start_run(&mut self, mode: RunMode, ctx: &egui::Context) {
        if self.active_proc.is_some() {
            return;
        }
        let Some(game_dir) = self.config.game_dir.clone() else {
            self.run_status_msg = Some(
                self.config
                    .language
                    .tr(
                        "Escolha primeiro a pasta do jogo na etapa 2.",
                        "Please select the game folder in step 2 first.",
                    )
                    .to_string(),
            );
            return;
        };

        self.run_log.clear();
        self.preload_progress = None;
        self.run_status_msg = None;
        self.run_started_at = Some(Instant::now());

        let (tx, rx) = mpsc::channel();
        let req = RunRequest {
            mode,
            install_dir: self.config.install_dir.clone(),
            game_dir,
            profile: self.active_profile(),
            options: self.config.options.clone(),
        };

        match spawn_larp(req, tx, ctx.clone()) {
            Ok(handle) => {
                self.active_proc = Some(handle);
                self.run_rx = Some(rx);
            }
            Err(err) => {
                self.push_log(format!("[run:err] {err}"));
                self.run_status_msg = Some(err);
            }
        }
    }

    fn rewrite_settings_ini(&mut self) -> Result<PathBuf, String> {
        let dir = self.config.install_dir.join("data").join(DEFAULT_TITLE_ID);
        fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
        let path = dir.join("settings.ini");
        // If not installed yet, write the target frame_generation value; once installed, follow actual FSR DLL presence.
        let fsr_enabled = self.install_status.has_fsr || !self.install_status.has_larp_exe;
        let content = generate_settings_ini_from_preset(
            self.active_profile(),
            &self.active_preset(),
            fsr_enabled,
        );
        fs::write(&path, content)
            .map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
        self.install_status = check_installation_status(&self.config.install_dir);
        self.push_log(format!("[settings] Rewrote {}", path.display()));
        Ok(path)
    }

    fn build_system_summary_text(&self) -> String {
        let res_str = self
            .hardware
            .monitor_resolution
            .map(|(w, h)| format!("{w}x{h}"))
            .unwrap_or_else(|| "Unknown".to_string());
        let free_str = self
            .hardware
            .cache_free_mb
            .map(|mb| format!("{:.1} GB ({mb} MiB)", mb as f64 / 1024.0))
            .unwrap_or_else(|| "Unknown".to_string());
        format!(
            "LARP Pascal Launcher System Summary\n\
             GPU: {} ({}, vendor 0x{:04X})\n\
             Dedicated VRAM: {} MiB ({:.1} GB)\n\
             CPU: {} ({} cores / {} threads)\n\
             Total RAM: {} MiB ({:.1} GB)\n\
             Primary Monitor: {}\n\
             Game Disk: {:?}\n\
             Cache Disk: {:?} (Free: {})\n\
             Recommended Profile: {}\n\
             Selected Profile: {}\n\
             Weak GPU Tier: {}\n\
             Install Dir: {}\n\
             Game Dir Valid: {}\n\
             Preset: {:?}\n\
             Options: {:?}\n",
            self.hardware.gpu_name,
            self.hardware.gpu_vendor.label(),
            self.hardware.vendor_id,
            self.hardware.vram_mb,
            self.hardware.vram_mb as f64 / 1024.0,
            self.hardware.cpu_name,
            self.hardware.cpu_cores,
            self.hardware.cpu_threads,
            self.hardware.total_ram_mb,
            self.hardware.total_ram_mb as f64 / 1024.0,
            res_str,
            self.effective_disk(),
            self.effective_cache_disk(),
            free_str,
            self.recommended_profile.id_str(),
            self.active_profile().id_str(),
            self.recommendation.is_weak_gpu,
            self.config.install_dir.display(),
            self.game_dir_valid,
            self.active_preset(),
            self.config.options
        )
    }

    fn paint_background(&self, ctx: &egui::Context) {
        let rect = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::background());

        if let Some(tex) = &self.bg_texture {
            // Aspect-fill (cover) UV rect so the wallpaper fills the window cleanly without distortion.
            let tex_size = tex.size_vec2();
            let img_aspect = (tex_size.x / tex_size.y.max(1.0)).max(0.01);
            let rect_aspect = (rect.width() / rect.height().max(1.0)).max(0.01);
            let uv = if img_aspect > rect_aspect {
                let span = (rect_aspect / img_aspect).clamp(0.0, 1.0);
                let margin = (1.0 - span) * 0.5;
                Rect::from_min_max(Pos2::new(margin, 0.0), Pos2::new(1.0 - margin, 1.0))
            } else {
                let span = (img_aspect / rect_aspect).clamp(0.0, 1.0);
                let margin = (1.0 - span) * 0.5;
                Rect::from_min_max(Pos2::new(0.0, margin), Pos2::new(1.0, 1.0 - margin))
            };
            painter.image(tex.id(), rect, uv, Color32::WHITE);

            // Dark translucent veil over the custom wallpaper so foreground text stays readable.
            let mut veil = Mesh::default();
            let top_veil = Color32::from_rgba_unmultiplied(10, 6, 20, 185);
            let bot_veil = Color32::from_rgba_unmultiplied(20, 9, 32, 210);
            veil.colored_vertex(rect.left_top(), top_veil);
            veil.colored_vertex(rect.right_top(), top_veil);
            veil.colored_vertex(rect.right_bottom(), bot_veil);
            veil.colored_vertex(rect.left_bottom(), bot_veil);
            veil.add_triangle(0, 1, 2);
            veil.add_triangle(0, 2, 3);
            painter.add(Shape::mesh(veil));
        } else {
            // Vice City neon sunset vertical gradient drawn natively with egui.
            let stops: &[(f32, Color32)] = &[
                (0.00, Color32::from_rgb(12, 7, 26)),
                (0.35, Color32::from_rgb(31, 13, 62)),
                (0.68, Color32::from_rgb(82, 20, 84)),
                (0.88, Color32::from_rgb(138, 36, 86)),
                (1.00, Color32::from_rgb(168, 72, 46)),
            ];
            let mut mesh = Mesh::default();
            for i in 0..stops.len() {
                let (t, col) = stops[i];
                let y = rect.top() + rect.height() * t;
                mesh.colored_vertex(Pos2::new(rect.left(), y), col);
                mesh.colored_vertex(Pos2::new(rect.right(), y), col);
                if i > 0 {
                    let prev = ((i - 1) * 2) as u32;
                    let curr = (i * 2) as u32;
                    mesh.add_triangle(prev, prev + 1, curr + 1);
                    mesh.add_triangle(prev, curr + 1, curr);
                }
            }
            painter.add(Shape::mesh(mesh));

            // Subtle dark overlay near the bottom horizon for crisp card contrast.
            let mut vignette = Mesh::default();
            vignette.colored_vertex(rect.left_top(), Color32::from_rgba_unmultiplied(8, 5, 16, 40));
            vignette.colored_vertex(rect.right_top(), Color32::from_rgba_unmultiplied(8, 5, 16, 40));
            vignette.colored_vertex(
                rect.right_bottom(),
                Color32::from_rgba_unmultiplied(10, 6, 18, 125),
            );
            vignette.colored_vertex(
                rect.left_bottom(),
                Color32::from_rgba_unmultiplied(10, 6, 18, 125),
            );
            vignette.add_triangle(0, 1, 2);
            vignette.add_triangle(0, 2, 3);
            painter.add(Shape::mesh(vignette));
        }
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        let lang = self.config.language;
        egui::TopBottomPanel::top("top_header")
            .frame(
                Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(14, 9, 28, 225))
                    .inner_margin(Margin::symmetric(18, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Neon brand emblem.
                    let (emblem_rect, _) =
                        ui.allocate_exact_size(Vec2::new(14.0, 28.0), egui::Sense::hover());
                    paint_neon_bar(ui.painter(), emblem_rect);
                    ui.add_space(6.0);

                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("LARP PASCAL LAUNCHER")
                                .size(21.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(lang.tr(
                                "Instalador e launcher para GPUs sem mesh shaders (Pascal / GTX 16 / AMD experimental)",
                                "Installer & launcher for no-mesh-shader GPUs (Pascal / GTX 16 / experimental AMD)",
                            ))
                            .size(12.5)
                            .color(TEXT_MUTED),
                        );
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // PT / EN toggle pills.
                        let en_selected = self.config.language == Language::En;
                        if pill_toggle(ui, "EN", en_selected).clicked() {
                            self.config.language = Language::En;
                        }
                        if pill_toggle(ui, "PT-BR", !en_selected).clicked() {
                            self.config.language = Language::PtBr;
                        }

                        ui.add_space(12.0);
                        let profile_badge = self.active_profile().id_str();
                        badge(ui, profile_badge, NEON_PURPLE);
                    });
                });
            });

        // Thin Vice City neon gradient divider below the header.
        egui::TopBottomPanel::top("neon_divider")
            .exact_height(3.0)
            .frame(Frame::new())
            .show(ctx, |ui| {
                let r = ui.max_rect();
                paint_horizontal_gradient(ui.painter(), r, NEON_PINK, NEON_PURPLE, NEON_ORANGE);
            });
    }

    fn draw_sidebar(&mut self, ctx: &egui::Context) {
        let lang = self.config.language;
        egui::SidePanel::left("nav_sidebar")
            .resizable(false)
            .exact_width(225.0)
            .frame(
                Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(14, 9, 28, 215))
                    .inner_margin(Margin::symmetric(12, 16))
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(168, 85, 247, 55),
                    )),
            )
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(lang.tr("PASSOS", "STEPS"))
                        .size(11.5)
                        .strong()
                        .color(NEON_ORANGE),
                );
                ui.add_space(8.0);

                let nav_items: &[(Screen, &str, &str, bool)] = &[
                    (
                        Screen::Welcome,
                        "1",
                        lang.tr("Boas-vindas e PC", "Welcome & PC"),
                        true,
                    ),
                    (
                        Screen::GameFolder,
                        "2",
                        lang.tr("Pasta do jogo", "Game folder"),
                        self.game_dir_valid,
                    ),
                    (
                        Screen::Install,
                        "3",
                        lang.tr("Instalação", "Install"),
                        self.install_status.is_ready(),
                    ),
                    (
                        Screen::Preload,
                        "4",
                        lang.tr("Pré-carga shaders", "Shader preload"),
                        false,
                    ),
                    (
                        Screen::Play,
                        "5",
                        lang.tr("Jogar", "Play"),
                        self.install_status.is_ready() && self.game_dir_valid,
                    ),
                    (
                        Screen::Troubleshoot,
                        "6",
                        lang.tr("Problemas e logs", "Troubleshoot"),
                        false,
                    ),
                ];

                for &(target, num, label, done) in nav_items {
                    if nav_button(ui, num, label, self.screen == target, done).clicked() {
                        self.screen = target;
                    }
                    ui.add_space(5.0);
                }

                ui.add_space(14.0);
                ui.separator();
                ui.add_space(10.0);

                if nav_button(
                    ui,
                    "*",
                    lang.tr("Configurações", "Settings"),
                    self.screen == Screen::Settings,
                    false,
                )
                .clicked()
                {
                    self.screen = Screen::Settings;
                }

                ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                    ui.label(
                        RichText::new("GPL-3.0-or-later • v0.1.0")
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                    if self.active_proc.is_some() {
                        ui.add_space(4.0);
                        badge(
                            ui,
                            lang.tr("LARP em execução", "LARP running"),
                            SUCCESS_GREEN,
                        );
                    } else if self.installing {
                        ui.add_space(4.0);
                        badge(
                            ui,
                            lang.tr("Instalando...", "Installing..."),
                            NEON_ORANGE,
                        );
                    }
                });
            });
    }

    fn draw_welcome(&mut self, ui: &mut egui::Ui) {
        let lang = self.config.language;
        let is_en = lang.is_en();

        screen_header(
            ui,
            lang.tr("Boas-vindas & Análise do seu PC", "Welcome & PC Hardware Check"),
            lang.tr(
                "Detectamos sua placa de vídeo, memória RAM e disco para sugerir o melhor perfil para a sua cópia do jogo.",
                "We detect your GPU, system RAM, and drive type to recommend the best profile for your own copy of the game.",
            ),
        );

        // Hardware summary card.
        glass_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(lang.tr("Hardware detectado (DXGI)", "Detected Hardware (DXGI)"))
                        .size(17.0)
                        .strong()
                        .color(NEON_PINK),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if secondary_button(ui, lang.tr("Reanalisar PC", "Re-scan PC")).clicked() {
                        self.refresh_hardware();
                    }
                });
            });
            ui.add_space(10.0);

            egui::Grid::new("hw_grid")
                .num_columns(2)
                .spacing([24.0, 8.0])
                .show(ui, |ui| {
                    ui.label(RichText::new(lang.tr("Placa de vídeo:", "GPU:")).color(TEXT_MUTED));
                    ui.label(
                        RichText::new(format!(
                            "{} ({})",
                            self.hardware.gpu_name,
                            self.hardware.gpu_vendor.label()
                        ))
                        .strong()
                        .color(TEXT_PRIMARY),
                    );
                    ui.end_row();

                    ui.label(
                        RichText::new(lang.tr("VRAM dedicada:", "Dedicated VRAM:"))
                            .color(TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{:.1} GB ({} MB)",
                            self.hardware.vram_mb as f64 / 1024.0,
                            self.hardware.vram_mb
                        ))
                        .strong()
                        .color(TEXT_PRIMARY),
                    );
                    ui.end_row();

                    ui.label(
                        RichText::new(lang.tr("Processador (CPU):", "Processor (CPU):"))
                            .color(TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} ({} {} / {} threads)",
                            self.hardware.cpu_name,
                            self.hardware.cpu_cores,
                            lang.tr("núcleos", "cores"),
                            self.hardware.cpu_threads
                        ))
                        .strong()
                        .color(TEXT_PRIMARY),
                    );
                    ui.end_row();

                    ui.label(RichText::new(lang.tr("Memória RAM:", "Total RAM:")).color(TEXT_MUTED));
                    ui.label(
                        RichText::new(format!(
                            "{:.1} GB ({} MB)",
                            self.hardware.total_ram_mb as f64 / 1024.0,
                            self.hardware.total_ram_mb
                        ))
                        .strong()
                        .color(TEXT_PRIMARY),
                    );
                    ui.end_row();

                    ui.label(
                        RichText::new(lang.tr("Monitor principal:", "Primary monitor:"))
                            .color(TEXT_MUTED),
                    );
                    let res_label = match self.hardware.monitor_resolution {
                        Some((w, h)) => format!("{w} × {h}"),
                        None => lang.tr("Não detectado", "Not detected").to_string(),
                    };
                    ui.label(RichText::new(res_label).strong().color(TEXT_PRIMARY));
                    ui.end_row();

                    ui.label(
                        RichText::new(lang.tr("Disco da pasta do jogo:", "Game folder drive:"))
                            .color(TEXT_MUTED),
                    );
                    let disk_label = match self.effective_disk() {
                        DiskKind::Ssd => "SSD",
                        DiskKind::Hdd => lang.tr("HD (disco mecânico)", "HDD (mechanical drive)"),
                        DiskKind::Unknown => lang.tr(
                            "Não detectado — escolha abaixo",
                            "Not detected — select below",
                        ),
                    };
                    ui.label(RichText::new(disk_label).strong().color(TEXT_PRIMARY));
                    ui.end_row();

                    ui.label(
                        RichText::new(lang.tr(
                            "Disco de cache / instalação:",
                            "Cache / install drive:",
                        ))
                        .color(TEXT_MUTED),
                    );
                    let cache_kind_str = match self.effective_cache_disk() {
                        DiskKind::Ssd => "SSD",
                        DiskKind::Hdd => lang.tr("HD (mecânico)", "HDD"),
                        DiskKind::Unknown => lang.tr("Não detectado", "Not detected"),
                    };
                    let (cache_text, cache_color) = match self.hardware.cache_free_mb {
                        Some(mb) => {
                            let gb = mb as f64 / 1024.0;
                            let low = mb < crate::profiles::preset_rules::CACHE_FREE_WARN_GB * 1024;
                            (
                                format!(
                                    "{cache_kind_str} — {:.1} GB {}",
                                    gb,
                                    lang.tr("livres", "free")
                                ),
                                if low { ERR_RED } else { TEXT_PRIMARY },
                            )
                        }
                        None => (cache_kind_str.to_string(), TEXT_PRIMARY),
                    };
                    ui.label(RichText::new(cache_text).strong().color(cache_color));
                    ui.end_row();
                });

            // Ask the user for SSD vs HDD when disk type is unknown (or allow overriding).
            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.tr(
                        "Onde está a pasta do jogo?",
                        "What drive is your game folder on?",
                    ))
                    .color(TEXT_MUTED),
                );
                let eff = self.effective_disk();
                if pill_toggle(ui, "SSD", eff == DiskKind::Ssd).clicked() {
                    self.config.disk_override = Some(DiskKind::Ssd);
                    self.recompute_recommendation();
                }
                if pill_toggle(ui, lang.tr("HD (mecânico)", "HDD"), eff == DiskKind::Hdd).clicked()
                {
                    self.config.disk_override = Some(DiskKind::Hdd);
                    self.recompute_recommendation();
                }
            });

            if self.hardware.cache_disk == DiskKind::Unknown || self.config.cache_disk_override.is_some()
            {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(lang.tr(
                            "Tipo do disco de cache/instalação:",
                            "Cache/install drive type:",
                        ))
                        .color(TEXT_MUTED),
                    );
                    let cache_eff = self.effective_cache_disk();
                    if pill_toggle(ui, "SSD", cache_eff == DiskKind::Ssd).clicked() {
                        self.config.cache_disk_override = Some(DiskKind::Ssd);
                        self.recompute_recommendation();
                    }
                    if pill_toggle(ui, lang.tr("HD (mecânico)", "HDD"), cache_eff == DiskKind::Hdd)
                        .clicked()
                    {
                        self.config.cache_disk_override = Some(DiskKind::Hdd);
                        self.recompute_recommendation();
                    }
                });
            }
        });

        ui.add_space(12.0);

        // Recommended profile card.
        let active = self.active_profile();
        glass_card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.tr("Perfil recomendado", "Recommended Profile"))
                        .size(17.0)
                        .strong()
                        .color(NEON_ORANGE),
                );
                ui.add_space(8.0);
                badge(ui, self.recommended_profile.id_str(), NEON_PINK);
                if self.recommendation.is_amd_experimental || active.is_experimental() {
                    ui.add_space(6.0);
                    badge(
                        ui,
                        lang.tr("EXPERIMENTAL, NÃO TESTADO", "EXPERIMENTAL, UNTESTED"),
                        WARN_AMBER,
                    );
                }
            });
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(lang.tr("Perfil ativo:", "Active profile:")).color(TEXT_MUTED),
                );
                let mut chosen = active;
                egui::ComboBox::from_id_salt("profile_selector")
                    .selected_text(chosen.display_name(is_en))
                    .width(380.0)
                    .show_ui(ui, |ui| {
                        for &prof in ProfileId::all() {
                            ui.selectable_value(&mut chosen, prof, prof.display_name(is_en));
                        }
                    });
                if chosen != active {
                    self.config.selected_profile = Some(chosen);
                    self.recompute_recommendation();
                    self.push_log(format!("[profile] Switched to {}", chosen.id_str()));
                }
            });

            ui.add_space(10.0);
            ui.label(
                RichText::new(lang.tr("O que esperar:", "What to expect:"))
                    .strong()
                    .color(NEON_CYAN),
            );
            ui.label(RichText::new(active.expectation(is_en)).color(TEXT_PRIMARY));

            if let Some(warning) = active.warning_text(is_en) {
                ui.add_space(10.0);
                alert_banner(
                    ui,
                    warning,
                    if active.is_modern_warning() {
                        NEON_ORANGE
                    } else {
                        WARN_AMBER
                    },
                );
            }
        });

        ui.add_space(12.0);

        // Tailored preset recommendation card.
        self.draw_recommended_preset_card(ui);

        ui.add_space(16.0);
        ui.horizontal(|ui| {
            if primary_cta_button(
                ui,
                lang.tr("Continuar: Pasta do jogo  ->", "Continue: Game Folder  ->"),
            )
            .clicked()
            {
                self.screen = Screen::GameFolder;
            }
        });
    }

    fn draw_recommended_preset_card(&mut self, ui: &mut egui::Ui) {
        let lang = self.config.language;
        let is_en = lang.is_en();

        let rec = self.recommendation.clone();
        let mut action_use_recommended = false;
        let mut action_use_custom = false;
        let mut action_reset_draft = false;
        let mut low_latency_changed = false;

        glass_card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.tr("Seu preset recomendado", "Your Recommended Preset"))
                        .size(18.0)
                        .strong()
                        .color(NEON_PINK),
                );
                if rec.is_amd_experimental {
                    ui.add_space(6.0);
                    badge(
                        ui,
                        lang.tr("experimental, não testado", "experimental, untested"),
                        WARN_AMBER,
                    );
                }
                if self.config.preset_is_custom {
                    ui.add_space(6.0);
                    badge(ui, lang.tr("Personalizado", "Customized"), NEON_CYAN);
                }
            });
            ui.add_space(6.0);

            // Low-latency preference toggle (caps 4x frame gen down to 2x).
            if ui
                .checkbox(
                    &mut self.config.prefer_low_latency,
                    lang.tr(
                        "Prefiro menos atraso (limitar geração de quadros a 2x)",
                        "Prefer lower input latency (cap frame generation at 2x)",
                    ),
                )
                .changed()
            {
                low_latency_changed = true;
            }

            ui.add_space(8.0);

            // FPS estimate highlight box (reflects draft when customizing).
            let displayed_fg = if self.customizing_preset {
                self.draft_preset.frame_gen
            } else {
                rec.preset.frame_gen
            };
            let fps_est = FpsEstimate::from_real(
                rec.fps_estimate.real_min,
                rec.fps_estimate.real_max,
                displayed_fg,
            );
            let fps_line = if displayed_fg == FrameGenMode::Off {
                if is_en {
                    format!(
                        "Estimated FPS: ~{}–{} real fps (frame generation off)",
                        fps_est.real_min, fps_est.real_max
                    )
                } else {
                    format!(
                        "Estimativa de FPS: ~{}–{} fps reais (sem geração de quadros)",
                        fps_est.real_min, fps_est.real_max
                    )
                }
            } else if is_en {
                format!(
                    "Estimated FPS: ~{}–{} real fps  ->  ~{}–{} shown fps (with {} frame gen)",
                    fps_est.real_min,
                    fps_est.real_max,
                    fps_est.shown_min,
                    fps_est.shown_max,
                    displayed_fg.ini_value()
                )
            } else {
                format!(
                    "Estimativa de FPS: ~{}–{} fps reais  ->  ~{}–{} fps exibidos (com geração {})",
                    fps_est.real_min,
                    fps_est.real_max,
                    fps_est.shown_min,
                    fps_est.shown_max,
                    displayed_fg.ini_value()
                )
            };
            alert_banner(ui, &fps_line, NEON_CYAN);
            ui.add_space(10.0);

            // Simple one-line-per-setting breakdown with reasons.
            for item in &rec.explanations {
                ui.horizontal_wrapped(|ui| {
                    let setting = if is_en { &item.setting_en } else { &item.setting_pt };
                    let value = if is_en { &item.value_en } else { &item.value_pt };
                    let reason = if is_en { &item.reason_en } else { &item.reason_pt };
                    ui.label(RichText::new(format!("• {setting}:")).strong().color(NEON_ORANGE));
                    ui.label(RichText::new(value).strong().color(TEXT_PRIMARY));
                    ui.label(RichText::new(format!("— {reason}")).color(TEXT_MUTED));
                });
            }

            // Hardware / storage warnings (CPU, HDD cache, free space < 10 GB in red, AMD).
            if !rec.warnings.is_empty() {
                ui.add_space(10.0);
                for warn in &rec.warnings {
                    let accent = match warn.severity {
                        WarningSeverity::Error => ERR_RED,
                        WarningSeverity::Warning => WARN_AMBER,
                    };
                    alert_banner(ui, warn.message(is_en), accent);
                    ui.add_space(6.0);
                }
            }

            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                if primary_cta_button(
                    ui,
                    lang.tr("Usar este preset", "Use this preset"),
                )
                .clicked()
                {
                    if self.customizing_preset {
                        action_use_custom = true;
                    } else {
                        action_use_recommended = true;
                    }
                }

                ui.add_space(8.0);
                let cust_label = if self.customizing_preset {
                    lang.tr("Fechar personalização", "Close customization")
                } else {
                    lang.tr("Personalizar", "Customize")
                };
                if secondary_button(ui, cust_label).clicked() {
                    self.customizing_preset = !self.customizing_preset;
                    if self.customizing_preset {
                        self.draft_preset = self.active_preset();
                        self.draft_preset.sky_light_offered = rec.preset.sky_light_offered;
                        if !self.draft_preset.sky_light_offered {
                            self.draft_preset.sky_light = false;
                        }
                    }
                }
            });

            // Inline customization editor when "Personalizar" is open.
            if self.customizing_preset {
                ui.add_space(12.0);
                Frame::new()
                    .fill(CARD_ALT_BG)
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(56, 189, 248, 100),
                    ))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            RichText::new(lang.tr(
                                "Personalizar ajustes do preset",
                                "Customize Preset Settings",
                            ))
                            .size(15.5)
                            .strong()
                            .color(NEON_CYAN),
                        );
                        ui.add_space(8.0);

                        egui::Grid::new("preset_custom_grid")
                            .num_columns(2)
                            .spacing([18.0, 8.0])
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(lang.tr("Upscaler (FSR):", "Upscaler (FSR):"))
                                        .color(TEXT_MUTED),
                                );
                                egui::ComboBox::from_id_salt("custom_upscaler")
                                    .selected_text(self.draft_preset.upscaler_mode.label(is_en))
                                    .width(260.0)
                                    .show_ui(ui, |ui| {
                                        for &mode in UpscalerMode::all() {
                                            ui.selectable_value(
                                                &mut self.draft_preset.upscaler_mode,
                                                mode,
                                                mode.label(is_en),
                                            );
                                        }
                                    });
                                ui.end_row();

                                ui.label(
                                    RichText::new(lang.tr(
                                        "Geração de quadros:",
                                        "Frame generation:",
                                    ))
                                    .color(TEXT_MUTED),
                                );
                                egui::ComboBox::from_id_salt("custom_frame_gen")
                                    .selected_text(self.draft_preset.frame_gen.label(is_en))
                                    .width(260.0)
                                    .show_ui(ui, |ui| {
                                        for &fg in FrameGenMode::all() {
                                            ui.selectable_value(
                                                &mut self.draft_preset.frame_gen,
                                                fg,
                                                fg.label(is_en),
                                            );
                                        }
                                    });
                                ui.end_row();

                                ui.label(
                                    RichText::new(lang.tr("Texturas:", "Textures:"))
                                        .color(TEXT_MUTED),
                                );
                                egui::ComboBox::from_id_salt("custom_texture_detail")
                                    .selected_text(self.draft_preset.texture_detail.label(is_en))
                                    .width(260.0)
                                    .show_ui(ui, |ui| {
                                        for &td in TextureDetail::all() {
                                            ui.selectable_value(
                                                &mut self.draft_preset.texture_detail,
                                                td,
                                                td.label(is_en),
                                            );
                                        }
                                    });
                                ui.end_row();

                                ui.label(
                                    RichText::new(lang.tr(
                                        "Upgrades de textura/quadro:",
                                        "Max texture upgrades/frame:",
                                    ))
                                    .color(TEXT_MUTED),
                                );
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.draft_preset.max_tex_upgrades_per_frame,
                                        10..=100,
                                    ),
                                );
                                ui.end_row();

                                ui.label(
                                    RichText::new(lang.tr(
                                        "Cache de leitura no SSD (GB):",
                                        "SSD read cache (GB):",
                                    ))
                                    .color(TEXT_MUTED),
                                );
                                ui.horizontal(|ui| {
                                    let mut cache_on = self.draft_preset.ssd_read_cache_gb > 0;
                                    if ui
                                        .checkbox(
                                            &mut cache_on,
                                            lang.tr("Ativar", "Enable"),
                                        )
                                        .changed()
                                    {
                                        self.draft_preset.ssd_read_cache_gb = if cache_on {
                                            rec.preset.ssd_read_cache_gb.max(1)
                                        } else {
                                            0
                                        };
                                    }
                                    if self.draft_preset.ssd_read_cache_gb > 0 {
                                        ui.add(
                                            egui::Slider::new(
                                                &mut self.draft_preset.ssd_read_cache_gb,
                                                1..=8,
                                            )
                                            .suffix(" GB"),
                                        );
                                    }
                                });
                                ui.end_row();
                            });

                        ui.add_space(6.0);
                        ui.checkbox(
                            &mut self.draft_preset.skip_far_shadows,
                            lang.tr(
                                "Pular sombras distantes (LARP_SKIP_SHADOW_MESH=far)",
                                "Skip distant shadows (LARP_SKIP_SHADOW_MESH=far)",
                            ),
                        );
                        ui.checkbox(
                            &mut self.draft_preset.vram_economy,
                            lang.tr(
                                "Economia de VRAM (LARP_MESH_EMU_*, LARP_CARD_HEAP_MB)",
                                "VRAM economy (LARP_MESH_EMU_*, LARP_CARD_HEAP_MB)",
                            ),
                        );
                        ui.checkbox(
                            &mut self.draft_preset.low_ram_mode,
                            lang.tr(
                                "Economia de RAM + LARP_TITLE_MEMORY=title",
                                "RAM economy + LARP_TITLE_MEMORY=title",
                            ),
                        );
                        if rec.preset.sky_light_offered {
                            ui.checkbox(
                                &mut self.draft_preset.sky_light,
                                lang.tr(
                                    "Luz do céu nas sombras (LARP_AMBIENT_SKY=1.0)",
                                    "Sky light in shadows (LARP_AMBIENT_SKY=1.0)",
                                ),
                            );
                        } else {
                            ui.label(
                                RichText::new(lang.tr(
                                    "Luz do céu nas sombras: não oferecida nesta GPU de entrada (usando LARP_AMBIENT=constant:0.6).",
                                    "Sky light in shadows: not offered on this entry-level GPU (using LARP_AMBIENT=constant:0.6).",
                                ))
                                .size(13.0)
                                .color(TEXT_MUTED),
                            );
                        }
                        ui.checkbox(
                            &mut self.draft_preset.perf_overlay,
                            lang.tr("Painel de FPS (F9)", "FPS overlay (F9)"),
                        );

                        ui.add_space(10.0);
                        ui.horizontal_wrapped(|ui| {
                            if primary_small_button(
                                ui,
                                lang.tr("Salvar personalização", "Save custom preset"),
                            )
                            .clicked()
                            {
                                action_use_custom = true;
                            }
                            if secondary_button(
                                ui,
                                lang.tr("Restaurar recomendado", "Reset to recommended"),
                            )
                            .clicked()
                            {
                                action_reset_draft = true;
                            }
                        });
                    });
            }

            if let Some((ok, msg)) = &self.preset_feedback {
                ui.add_space(10.0);
                alert_banner(ui, msg, if *ok { SUCCESS_GREEN } else { ERR_RED });
            }
        });

        if low_latency_changed {
            self.recompute_recommendation();
            if self.customizing_preset {
                self.draft_preset.prefer_low_latency = self.config.prefer_low_latency;
                if self.config.prefer_low_latency && self.draft_preset.frame_gen == FrameGenMode::X4
                {
                    self.draft_preset.frame_gen = FrameGenMode::X2;
                }
            }
        }
        if action_reset_draft {
            self.draft_preset = self.recommendation.preset.clone();
            self.apply_preset(self.recommendation.preset.clone(), false);
        } else if action_use_recommended {
            self.apply_preset(self.recommendation.preset.clone(), false);
        } else if action_use_custom {
            let mut custom = self.draft_preset.clone();
            custom.prefer_low_latency = self.config.prefer_low_latency;
            self.apply_preset(custom, true);
        }
    }

    fn draw_game_folder(&mut self, ui: &mut egui::Ui) {
        let lang = self.config.language;
        screen_header(
            ui,
            lang.tr("Pasta da sua cópia do jogo", "Your Game Dump Folder"),
            lang.tr(
                "Aponte para a pasta onde está o arquivo game_scarlett_master.exe do seu dump do Xbox Series. O launcher NUNCA copia nem baixa arquivos do jogo.",
                "Select the folder containing game_scarlett_master.exe from your own Xbox Series dump. This launcher NEVER copies or downloads game files.",
            ),
        );

        glass_card(ui, |ui| {
            ui.label(
                RichText::new(lang.tr(
                    "Caminho da pasta do jogo:",
                    "Game folder path:",
                ))
                .strong()
                .color(TEXT_PRIMARY),
            );
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                let edit = egui::TextEdit::singleline(&mut self.game_dir_input)
                    .hint_text(r"D:\GTA6\GTA6")
                    .desired_width(480.0);
                let resp = ui.add(edit);
                if resp.lost_focus() && !self.game_dir_input.trim().is_empty() {
                    let p = PathBuf::from(self.game_dir_input.trim());
                    self.apply_game_dir(p);
                }

                if primary_small_button(ui, lang.tr("Escolher pasta...", "Browse folder..."))
                    .clicked()
                {
                    if let Some(folder) = rfd::FileDialog::new()
                        .set_title(lang.tr(
                            "Selecione a pasta com game_scarlett_master.exe",
                            "Select folder with game_scarlett_master.exe",
                        ))
                        .pick_folder()
                    {
                        self.apply_game_dir(folder);
                    }
                }
            });

            ui.add_space(10.0);
            if self.game_dir_valid {
                alert_banner(
                    ui,
                    lang.tr(
                        "Encontrado! game_scarlett_master.exe confirmado (os arquivos do jogo serão apenas lidos).",
                        "Verified! game_scarlett_master.exe found (game files are only ever read).",
                    ),
                    SUCCESS_GREEN,
                );
            } else if let Some(err) = &self.game_dir_error {
                alert_banner(
                    ui,
                    &format!(
                        "{}: {err}",
                        lang.tr(
                            "Arquivo game_scarlett_master.exe não encontrado",
                            "game_scarlett_master.exe not found"
                        )
                    ),
                    ERR_RED,
                );
            } else {
                ui.label(
                    RichText::new(format!(
                        "{} {}",
                        lang.tr("Arquivo necessário:", "Required file:"),
                        GAME_EXE_NAME
                    ))
                    .color(TEXT_MUTED),
                );
            }

            // If disk type couldn't be determined automatically, prompt clearly here too.
            if self.game_dir_valid {
                ui.add_space(10.0);
                let detected = self.hardware.game_disk;
                let eff = self.effective_disk();
                ui.horizontal_wrapped(|ui| {
                    let prompt = if detected == DiskKind::Unknown {
                        lang.tr(
                            "Não deu para detectar se essa pasta está em SSD ou HD. Qual é o tipo do disco?",
                            "Could not auto-detect SSD vs HDD for this drive. Which one is it?",
                        )
                    } else {
                        lang.tr("Tipo de disco detectado:", "Detected drive type:")
                    };
                    ui.label(RichText::new(prompt).color(TEXT_MUTED));
                    if pill_toggle(ui, "SSD", eff == DiskKind::Ssd).clicked() {
                        self.config.disk_override = Some(DiskKind::Ssd);
                        self.recompute_recommendation();
                        self.config.options.ssd_read_cache = false;
                        self.sync_preset_from_play_options();
                    }
                    if pill_toggle(ui, lang.tr("HD", "HDD"), eff == DiskKind::Hdd).clicked() {
                        self.config.disk_override = Some(DiskKind::Hdd);
                        self.recompute_recommendation();
                        let rec_gb = self.recommendation.preset.ssd_read_cache_gb;
                        self.config.options.ssd_read_cache = rec_gb > 0;
                        if rec_gb > 0 {
                            self.config.options.ssd_read_cache_gb = rec_gb;
                        }
                        self.sync_preset_from_play_options();
                    }
                });
            }
        });

        ui.add_space(16.0);
        ui.horizontal(|ui| {
            if secondary_button(ui, lang.tr("<- Voltar", "<- Back")).clicked() {
                self.screen = Screen::Welcome;
            }
            ui.add_space(8.0);
            if primary_cta_button(
                ui,
                lang.tr("Continuar: Instalação  ->", "Continue: Install  ->"),
            )
            .clicked()
            {
                if !self.game_dir_input.trim().is_empty() && !self.game_dir_valid {
                    let p = PathBuf::from(self.game_dir_input.trim());
                    self.apply_game_dir(p);
                }
                self.screen = Screen::Install;
            }
        });
    }

    fn draw_install(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let lang = self.config.language;
        screen_header(
            ui,
            lang.tr("Instalação automática", "Automatic Installation"),
            lang.tr(
                "Baixa larp.exe e shader-replace.zip (com verificação SHA-256), Agility SDK 1.620.2, FSR 3.1 da AMD e cria o settings.ini do seu perfil.",
                "Downloads larp.exe and shader-replace.zip (with SHA-256 verification), Agility SDK 1.620.2, AMD FSR 3.1, and generates your profile's settings.ini.",
            ),
        );

        glass_card(ui, |ui| {
            ui.label(
                RichText::new(lang.tr(
                    "Pasta de instalação (padrão %LOCALAPPDATA%\\LarpPascal):",
                    "Installation folder (default %LOCALAPPDATA%\\LarpPascal):",
                ))
                .strong()
                .color(TEXT_PRIMARY),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.add_enabled(
                    !self.installing,
                    egui::TextEdit::singleline(&mut self.install_dir_input).desired_width(480.0),
                );
                if ui
                    .add_enabled(
                        !self.installing,
                        egui::Button::new(lang.tr("Escolher pasta...", "Browse...")),
                    )
                    .clicked()
                {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        self.install_dir_input = folder.to_string_lossy().into_owned();
                        self.config.install_dir = folder;
                        self.hardware.cache_disk = detect_disk_kind(&self.config.install_dir);
                        self.hardware.cache_free_mb = detect_free_space_mb(&self.config.install_dir);
                        self.config.cache_disk_override = None;
                        self.recompute_recommendation();
                        self.install_status = check_installation_status(&self.config.install_dir);
                    }
                }
            });

            ui.add_space(8.0);
            ui.add_enabled(
                !self.installing,
                egui::Checkbox::new(
                    &mut self.config.create_desktop_shortcut,
                    lang.tr(
                        "Criar atalho na Área de Trabalho (LARP Pascal Launcher)",
                        "Create Desktop shortcut (LARP Pascal Launcher)",
                    ),
                ),
            );

            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                status_chip(ui, "larp.exe", self.install_status.has_larp_exe);
                status_chip(
                    ui,
                    "shader-replace/no-rt",
                    self.install_status.has_shader_replace,
                );
                status_chip(ui, "Agility SDK 1.620.2", self.install_status.has_agility_sdk);
                status_chip(ui, "AMD FSR 3.1", self.install_status.has_fsr);
                status_chip(ui, "settings.ini", self.install_status.has_settings_ini);
            });

            ui.add_space(12.0);
            ui.horizontal(|ui| {
                let btn_label = if self.installing {
                    lang.tr("Instalando...", "Installing...")
                } else if self.install_status.is_ready() {
                    lang.tr("Reinstalar / Atualizar componentes", "Reinstall / Update components")
                } else {
                    lang.tr("Instalar tudo agora", "Install everything now")
                };

                if ui
                    .add_enabled_ui(!self.installing, |ui| primary_cta_button(ui, btn_label))
                    .inner
                    .clicked()
                {
                    self.start_install(ctx);
                }

                if self.install_status.is_ready() && !self.installing {
                    ui.add_space(10.0);
                    if secondary_button(
                        ui,
                        lang.tr("Ir para Pré-carga  ->", "Go to Shader Preload  ->"),
                    )
                    .clicked()
                    {
                        self.screen = Screen::Preload;
                    }
                }
            });
        });

        ui.add_space(10.0);

        // Progress bar, warnings, and scrollable installation log.
        glass_card(ui, |ui| {
            let step_text = if self.install_step.is_empty() {
                lang.tr(
                    "Pronto para instalar. Todos os downloads ocorrem em segundo plano.",
                    "Ready to install. All downloads and SHA-256 checks run in a background thread.",
                )
            } else {
                &self.install_step
            };
            ui.label(RichText::new(step_text).strong().color(TEXT_PRIMARY));
            ui.add_space(6.0);

            ui.add(
                egui::ProgressBar::new(self.install_progress)
                    .show_percentage()
                    .animate(self.installing)
                    .fill(NEON_PINK),
            );

            for warn in &self.install_warnings {
                ui.add_space(6.0);
                alert_banner(ui, warn, WARN_AMBER);
            }

            if let Some((ok, summary)) = &self.install_summary {
                ui.add_space(8.0);
                alert_banner(
                    ui,
                    summary,
                    if *ok { SUCCESS_GREEN } else { ERR_RED },
                );
            }

            ui.add_space(8.0);
            ui.label(
                RichText::new(lang.tr("Log da instalação:", "Installation log:"))
                    .size(13.0)
                    .color(TEXT_MUTED),
            );
            log_box(ui, "install_log_scroll", &self.launcher_log, 160.0);
        });
    }

    fn draw_preload(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let lang = self.config.language;
        let is_preloading = self
            .active_proc
            .as_ref()
            .is_some_and(|p| p.mode == RunMode::Preload);

        screen_header(
            ui,
            lang.tr("Pré-carga dos Shaders (prepare-shaders)", "Shader Preload (prepare-shaders)"),
            lang.tr(
                "Compila os shaders antecipadamente com o seu perfil para evitar travamentos pesados dentro do jogo.",
                "Pre-compiles shaders with your profile settings to dramatically reduce in-game stutters.",
            ),
        );

        alert_banner(
            ui,
            lang.tr(
                "AVISO DE TEMPO: Na primeira vez, a pré-carga dos shaders leva de 10 a 35 minutos dependendo do processador e do disco. Deixe terminar sem fechar o PC.",
                "TIME NOTICE: First-time shader preload takes 10 to 35 minutes depending on your CPU and drive. Please let it finish.",
            ),
            WARN_AMBER,
        );
        ui.add_space(10.0);

        glass_card(ui, |ui| {
            let can_start =
                self.install_status.is_ready() && self.game_dir_valid && self.active_proc.is_none();

            if !self.install_status.is_ready() || !self.game_dir_valid {
                alert_banner(
                    ui,
                    lang.tr(
                        "Conclua a Pasta do jogo (passo 2) e a Instalação (passo 3) antes de pré-carregar.",
                        "Complete Game Folder (step 2) and Install (step 3) before running preload.",
                    ),
                    ERR_RED,
                );
                ui.add_space(8.0);
            }

            ui.horizontal(|ui| {
                if ui
                    .add_enabled_ui(can_start, |ui| {
                        primary_cta_button(
                            ui,
                            lang.tr("Iniciar Pré-carga dos Shaders", "Start Shader Preload"),
                        )
                    })
                    .inner
                    .clicked()
                {
                    self.start_run(RunMode::Preload, ctx);
                }

                if is_preloading {
                    ui.add_space(10.0);
                    if danger_button(ui, lang.tr("Parar pré-carga", "Stop preload")).clicked() {
                        if let Some(p) = &self.active_proc {
                            p.terminate();
                        }
                    }
                }

                ui.add_space(10.0);
                if secondary_button(ui, lang.tr("Ir para Jogar  ->", "Go to Play  ->")).clicked() {
                    self.screen = Screen::Play;
                }
            });

            ui.add_space(10.0);

            if is_preloading || self.preload_progress.is_some() {
                let elapsed_str = self
                    .run_started_at
                    .map(|t| {
                        let secs = t.elapsed().as_secs();
                        format!("{:02}:{:02}", secs / 60, secs % 60)
                    })
                    .unwrap_or_else(|| "00:00".to_string());

                let frac = self.preload_progress.unwrap_or(0.0);
                let mut bar = egui::ProgressBar::new(frac)
                    .animate(is_preloading)
                    .fill(NEON_PURPLE);
                if self.preload_progress.is_some() {
                    bar = bar.show_percentage();
                } else {
                    bar = bar.text(format!(
                        "{} ({elapsed_str})",
                        lang.tr("Compilando shaders...", "Compiling shaders...")
                    ));
                }
                ui.add(bar);
                if is_preloading {
                    ctx.request_repaint_after(std::time::Duration::from_millis(250));
                }
            }

            if let Some(msg) = &self.run_status_msg {
                ui.add_space(6.0);
                ui.label(RichText::new(msg).strong().color(NEON_CYAN));
            }

            ui.add_space(8.0);
            ui.label(
                RichText::new(lang.tr("Saída da pré-carga:", "Preload output:"))
                    .size(13.0)
                    .color(TEXT_MUTED),
            );
            log_box(ui, "preload_log_scroll", &self.run_log, 200.0);
        });
    }

    fn draw_play(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let lang = self.config.language;
        let is_playing = self
            .active_proc
            .as_ref()
            .is_some_and(|p| p.mode == RunMode::Play);

        screen_header(
            ui,
            lang.tr("Jogar", "Play"),
            lang.tr(
                "Inicia o jogo com o perfil selecionado, os shaders sem RT e as otimizações para placas sem mesh shaders.",
                "Launches the game with your selected profile, no-RT shaders, and low-end memory optimizations.",
            ),
        );

        // Hero launch card.
        glass_card(ui, |ui| {
            let can_play =
                self.install_status.is_ready() && self.game_dir_valid && self.active_proc.is_none();

            if !self.game_dir_valid {
                alert_banner(
                    ui,
                    lang.tr(
                        "Falta escolher a pasta do jogo (passo 2).",
                        "Please select your game folder first (step 2).",
                    ),
                    ERR_RED,
                );
                ui.add_space(8.0);
            } else if !self.install_status.is_ready() {
                alert_banner(
                    ui,
                    lang.tr(
                        "Falta instalar o larp.exe, Agility SDK e shader-replace (passo 3).",
                        "Please complete installation first (step 3).",
                    ),
                    ERR_RED,
                );
                ui.add_space(8.0);
            }

            ui.horizontal(|ui| {
                if !is_playing {
                    let play_btn = egui::Button::new(
                        RichText::new(lang.tr("   JOGAR AGORA   ", "   PLAY NOW   "))
                            .size(22.0)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if can_play {
                        NEON_PINK
                    } else {
                        Color32::from_rgb(75, 45, 78)
                    })
                    .corner_radius(CornerRadius::same(12))
                    .min_size(Vec2::new(260.0, 56.0));

                    if ui.add_enabled(can_play, play_btn).clicked() {
                        self.start_run(RunMode::Play, ctx);
                    }
                } else if danger_button(ui, lang.tr("Encerrar jogo", "Stop game")).clicked() {
                    if let Some(p) = &self.active_proc {
                        p.terminate();
                    }
                }

                ui.add_space(16.0);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{}: {}",
                            lang.tr("Perfil", "Profile"),
                            self.active_profile().id_str()
                        ))
                        .strong()
                        .color(NEON_ORANGE),
                    );
                    ui.label(
                        RichText::new(lang.tr(
                            "Dica: se a tela ficar preta com o ícone girando no save, aperte Esc uma vez.",
                            "Tip: if loading a save shows a black screen with a spinner, press Esc once.",
                        ))
                        .color(TEXT_MUTED),
                    );
                });
            });

            if let Some(msg) = &self.run_status_msg {
                ui.add_space(8.0);
                ui.label(RichText::new(msg).strong().color(NEON_CYAN));
            }
        });

        ui.add_space(12.0);

        // Option checkboxes with one-line explanations.
        let prev_options = self.config.options.clone();
        let sky_light_offered = self.recommendation.preset.sky_light_offered;
        let cache_gb = self.config.options.ssd_read_cache_gb.clamp(1, 8);
        let cache_desc = if lang.is_en() {
            format!(
                "Caches up to {cache_gb} GB of game reads on SSD (LARP_READ_CACHE_GB={cache_gb}); great when the game is on an HDD."
            )
        } else {
            format!(
                "Guarda até {cache_gb} GB das leituras do jogo no SSD (LARP_READ_CACHE_GB={cache_gb}); ótimo quando o jogo está num HD."
            )
        };

        glass_card(ui, |ui| {
            ui.label(
                RichText::new(lang.tr("Opções de execução", "Launch Options"))
                    .size(16.5)
                    .strong()
                    .color(NEON_PURPLE),
            );
            ui.add_space(8.0);

            if sky_light_offered {
                option_row(
                    ui,
                    &mut self.config.options.sky_light,
                    lang.tr("Luz do céu nas sombras (-LuzCeu)", "Sky light in shadows (-LuzCeu)"),
                    lang.tr(
                        "Estima a cor da luz do céu nas sombras em vez de luz ambiente fixa (mais bonito, um pouco mais pesado).",
                        "Estimates sky-colored indirect light in shadows instead of flat ambient 0.6 (nicer look, slightly heavier).",
                    ),
                );
            } else {
                self.config.options.sky_light = false;
                ui.label(
                    RichText::new(lang.tr(
                        "Luz na sombra: usando luz ambiente constante 0.6 ('Luz do céu' não é oferecida nesta GPU de entrada).",
                        "Shadow ambient light: using flat constant 0.6 ('Sky light' is not offered on this entry-level GPU).",
                    ))
                    .size(13.0)
                    .color(TEXT_MUTED),
                );
                ui.add_space(6.0);
            }

            option_row(
                ui,
                &mut self.config.options.vram_economy,
                lang.tr("Economia de VRAM", "VRAM economy"),
                lang.tr(
                    "Reduz os buffers internos da camada (~600 MB a menos de VRAM; ligado com VRAM ≤ 6 GB).",
                    "Shrinks internal layer buffers (~600 MB less VRAM; enabled for GPUs with ≤ 6 GB VRAM).",
                ),
            );

            option_row(
                ui,
                &mut self.config.options.ssd_read_cache,
                lang.tr("Cache de leitura no SSD", "SSD read cache"),
                &cache_desc,
            );

            option_row(
                ui,
                &mut self.config.options.perf_overlay,
                lang.tr("Painel de FPS (F9)", "FPS overlay (F9)"),
                lang.tr(
                    "Exibe o contador de FPS e uso de memória na tela (aperte F9 no jogo para esconder/mostrar).",
                    "Shows the built-in FPS and memory stats overlay (press F9 in-game to toggle).",
                ),
            );

            option_row(
                ui,
                &mut self.config.options.low_ram_mode,
                lang.tr("Economia de RAM (≤ 12 GB)", "Low RAM mode (≤ 12 GB)"),
                lang.tr(
                    "Ativa limites de RAM, LARP_TITLE_MEMORY=title e prioridade Abaixo do Normal para o Windows não travar.",
                    "Enables host RAM limits, LARP_TITLE_MEMORY=title, and BelowNormal process priority so Windows stays responsive.",
                ),
            );
        });

        if self.config.options != prev_options {
            self.sync_preset_from_play_options();
        }

        if !self.run_log.is_empty() {
            ui.add_space(10.0);
            glass_card(ui, |ui| {
                ui.label(
                    RichText::new(lang.tr("Saída recente do jogo:", "Recent game output:"))
                        .size(13.0)
                        .color(TEXT_MUTED),
                );
                log_box(ui, "play_log_scroll", &self.run_log, 120.0);
            });
        }
    }

    fn draw_troubleshoot(&mut self, ui: &mut egui::Ui) {
        let lang = self.config.language;
        screen_header(
            ui,
            lang.tr("Problemas & Diagnóstico", "Troubleshooting & Logs"),
            lang.tr(
                "Soluções rápidas para os problemas mais comuns e botão para empacotar todos os logs num ZIP.",
                "Quick fixes for common issues and one-click ZIP export of all diagnostic logs.",
            ),
        );

        glass_card(ui, |ui| {
            ui.horizontal(|ui| {
                if primary_cta_button(
                    ui,
                    lang.tr(
                        "Juntar logs em ZIP na Área de Trabalho",
                        "Bundle Logs to ZIP on Desktop",
                    ),
                )
                .clicked()
                {
                    let summary = self.build_system_summary_text();
                    let desktop = desktop_dir();
                    let res = export_logs_zip(
                        &self.config.install_dir,
                        &self.launcher_log,
                        &summary,
                        &desktop,
                    );
                    if let Ok(path) = &res {
                        self.push_log(format!("[logs] Exported {}", path.display()));
                    }
                    self.last_zip_result = Some(res);
                }
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new(lang.tr(
                    "Inclui play.log, preload.log, crashes.log, settings.ini, saída do launcher e resumo do hardware (nenhum arquivo do jogo).",
                    "Includes play.log, preload.log, crashes.log, settings.ini, launcher log, and hardware summary (no game files).",
                ))
                .size(13.0)
                .color(TEXT_MUTED),
            );

            if let Some(res) = &self.last_zip_result {
                ui.add_space(8.0);
                match res {
                    Ok(path) => alert_banner(
                        ui,
                        &format!(
                            "{}: {}",
                            lang.tr("ZIP criado com sucesso em", "Logs ZIP created at"),
                            path.display()
                        ),
                        SUCCESS_GREEN,
                    ),
                    Err(e) => alert_banner(ui, e, ERR_RED),
                }
            }
        });

        ui.add_space(12.0);

        glass_card(ui, |ui| {
            ui.label(
                RichText::new(lang.tr("Soluções rápidas", "Quick Fixes"))
                    .size(17.0)
                    .strong()
                    .color(NEON_ORANGE),
            );
            ui.add_space(8.0);

            troubleshoot_item(
                ui,
                lang.tr("Tela preta com ícone girando (spinner)", "Black screen with spinning icon"),
                lang.tr(
                    "Ao carregar um save, a imagem pode ficar preta com o spinner no canto. Aperte Esc uma vez e o mundo aparece normalmente.",
                    "When loading a save, the screen may stay black with a spinner. Press Esc once and the world will appear.",
                ),
            );

            troubleshoot_item(
                ui,
                lang.tr("Autosave falhou", "Autosave failed"),
                lang.tr(
                    "O jogo às vezes desiste do salvamento automático (ainda sem correção). Salve pelo menu de pausa.",
                    "The game sometimes gives up on autosaving (no fix yet). Save from the pause menu.",
                ),
            );

            troubleshoot_item(
                ui,
                lang.tr("Windows Defender bloqueou larp.exe", "Windows Defender blocked larp.exe"),
                lang.tr(
                    "Executáveis sem assinatura comercial podem gerar falso positivo. Confira o SHA-256 no release oficial do GitHub (o launcher já confere automaticamente) antes de adicionar exceção.",
                    "Unsigned community builds can trigger false positives. Verify the SHA-256 against the official GitHub Release (checked automatically by this launcher) before adding an exclusion.",
                ),
            );

            troubleshoot_item(
                ui,
                lang.tr("Engasgos (hitches) de 0,5 a 2 segundos", "0.5–2 second hitches"),
                lang.tr(
                    "Comum quando o jogo está num HD mecânico. Ative 'Cache de leitura no SSD' na aba Jogar ou mova o dump para um SSD.",
                    "Common when reading the game from a mechanical HDD. Enable 'SSD read cache' on the Play tab or move the dump to an SSD.",
                ),
            );

            troubleshoot_item(
                ui,
                lang.tr("AMD Polaris / RDNA1 experimental", "Experimental AMD Polaris / RDNA1"),
                lang.tr(
                    "Esse modo combina o build AMD do LarpCity com o patch no-mesh do cgz12345 e ainda não foi testado em hardware AMD real. Envie o ZIP de logs se travar.",
                    "Combines the official LarpCity AMD build with cgz12345's no-mesh patch and has not been tested on real AMD hardware yet. Attach the logs ZIP when reporting issues.",
                ),
            );
        });
    }

    fn draw_settings(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let lang = self.config.language;
        screen_header(
            ui,
            lang.tr("Configurações & Visual", "Settings & Appearance"),
            lang.tr(
                "Escolha o idioma, personalize a imagem de fundo do launcher ou regrave o settings.ini do perfil atual.",
                "Switch language, pick a custom background image, or regenerate settings.ini for your active profile.",
            ),
        );

        // Background image card.
        glass_card(ui, |ui| {
            ui.label(
                RichText::new(lang.tr("Imagem de fundo", "Background Image"))
                    .size(17.0)
                    .strong()
                    .color(NEON_PINK),
            );
            ui.add_space(6.0);
            ui.label(
                RichText::new(lang.tr(
                    "A imagem escolhida é copiada para assets\\local\\fundo.* na pasta do launcher e desenhada atrás de tudo com um véu escuro para manter o texto legível. Nenhuma imagem do jogo é distribuída no repositório.",
                    "The chosen image is copied to assets\\local\\fundo.* inside your install folder and drawn behind the UI with a dark readability veil. No game artwork is bundled with this launcher.",
                ))
                .color(TEXT_MUTED),
            );
            ui.add_space(10.0);

            ui.horizontal(|ui| {
                if primary_small_button(
                    ui,
                    lang.tr("Escolher imagem de fundo...", "Choose background image..."),
                )
                .clicked()
                {
                    if let Some(src) = rfd::FileDialog::new()
                        .set_title(lang.tr("Escolher imagem PNG ou JPG", "Select PNG or JPG image"))
                        .add_filter("Images", &["png", "jpg", "jpeg"])
                        .pick_file()
                    {
                        match copy_background_image(&src, &self.config.install_dir) {
                            Ok(saved) => {
                                self.load_background_texture(ctx, &saved);
                                self.config.background_image = Some(saved.clone());
                                self.push_log(format!(
                                    "[ui] Custom background saved to {}",
                                    saved.display()
                                ));
                            }
                            Err(e) => {
                                self.bg_error = Some(e);
                            }
                        }
                    }
                }

                if secondary_button(
                    ui,
                    lang.tr("Usar gradiente neon padrão", "Use default neon gradient"),
                )
                .clicked()
                {
                    clear_background_image(&self.config.install_dir);
                    self.config.background_image = None;
                    self.bg_texture = None;
                    self.bg_error = None;
                }
            });

            if let Some(path) = &self.config.background_image {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "{}: {}",
                        lang.tr("Imagem atual", "Current image"),
                        path.display()
                    ))
                    .size(13.0)
                    .color(NEON_CYAN),
                );
            }
            if let Some(err) = &self.bg_error {
                ui.add_space(6.0);
                alert_banner(ui, err, ERR_RED);
            }
        });

        ui.add_space(12.0);

        // settings.ini & env preview card.
        glass_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(lang.tr(
                        "Configuração gerada (settings.ini e variáveis)",
                        "Generated Configuration (settings.ini & env)",
                    ))
                    .size(16.5)
                    .strong()
                    .color(NEON_ORANGE),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if secondary_button(
                        ui,
                        lang.tr("Regravar settings.ini", "Rewrite settings.ini"),
                    )
                    .clicked()
                    {
                        match self.rewrite_settings_ini() {
                            Ok(p) => {
                                self.run_status_msg = Some(format!("settings.ini -> {}", p.display()))
                            }
                            Err(e) => self.run_status_msg = Some(e),
                        }
                    }
                });
            });
            ui.add_space(6.0);

            let ini_preview = generate_settings_ini_from_preset(
                self.active_profile(),
                &self.active_preset(),
                self.install_status.has_fsr || !self.install_status.has_larp_exe,
            );
            let game_preview = self
                .config
                .game_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from(r"<game_dir>"));
            let env_preview = build_launch_env(
                self.active_profile(),
                &self.config.options,
                &game_preview,
                &self.config.install_dir,
                false,
            );
            let mut combined = vec!["--- settings.ini ---".to_string()];
            combined.extend(ini_preview.lines().map(ToString::to_string));
            combined.push(String::new());
            combined.push("--- env ---".to_string());
            for (k, v) in env_preview {
                combined.push(format!("{k}={v}"));
            }
            log_box(ui, "config_preview_scroll", &combined, 190.0);
        });
    }
}

impl eframe::App for LarpLauncherApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, STORAGE_KEY, &self.config);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.bg_loaded_once {
            self.bg_loaded_once = true;
            if let Some(bg_path) = self.config.background_image.clone() {
                if bg_path.is_file() {
                    self.load_background_texture(ctx, &bg_path);
                }
            }
        }

        self.poll_background_tasks();
        self.paint_background(ctx);
        self.draw_top_bar(ctx);
        self.draw_sidebar(ctx);

        egui::CentralPanel::default()
            .frame(Frame::new().inner_margin(Margin::symmetric(24, 18)))
            .show(ctx, |ui| {
                ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
                    match self.screen {
                        Screen::Welcome => self.draw_welcome(ui),
                        Screen::GameFolder => self.draw_game_folder(ui),
                        Screen::Install => self.draw_install(ui, ctx),
                        Screen::Preload => self.draw_preload(ui, ctx),
                        Screen::Play => self.draw_play(ui, ctx),
                        Screen::Troubleshoot => self.draw_troubleshoot(ui),
                        Screen::Settings => self.draw_settings(ui, ctx),
                    }
                });
            });
    }
}

// --- Styling & reusable widgets ---

fn configure_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(23.0, FontFamily::Proportional),
    );
    style
        .text_styles
        .insert(TextStyle::Body, FontId::new(15.0, FontFamily::Proportional));
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(15.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(13.0, FontFamily::Monospace),
    );
    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.button_padding = Vec2::new(14.0, 8.0);

    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.extreme_bg_color = Color32::from_rgba_unmultiplied(10, 6, 20, 220);
    visuals.selection.bg_fill = NEON_PINK;
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.inactive.bg_fill = CARD_ALT_BG;
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);
    visuals.widgets.inactive.bg_stroke =
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(168, 85, 247, 100));
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(56, 24, 92);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(8);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.5_f32, NEON_PINK);
    visuals.widgets.active.bg_fill = NEON_PINK;
    visuals.widgets.active.corner_radius = CornerRadius::same(8);

    style.visuals = visuals;
    ctx.set_style(style);
}

fn screen_header(ui: &mut egui::Ui, title: &str, subtitle: &str) {
    ui.label(
        RichText::new(title)
            .size(25.0)
            .strong()
            .color(TEXT_PRIMARY),
    );
    ui.add_space(2.0);
    ui.label(RichText::new(subtitle).size(14.5).color(TEXT_MUTED));
    ui.add_space(14.0);
}

fn glass_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(CARD_BG)
        .stroke(Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(168, 85, 247, 95),
        ))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn alert_banner(ui: &mut egui::Ui, text: &str, accent: Color32) {
    let fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 36);
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.2_f32, accent))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(text).strong().color(TEXT_PRIMARY));
        });
}

fn badge(ui: &mut egui::Ui, label: &str, color: Color32) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 45);
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, color))
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(label).size(12.5).strong().color(TEXT_PRIMARY));
        });
}

fn status_chip(ui: &mut egui::Ui, name: &str, present: bool) {
    let color = if present { SUCCESS_GREEN } else { TEXT_MUTED };
    let text = if present {
        format!("[OK] {name}")
    } else {
        format!("[--] {name}")
    };
    badge(ui, &text, color);
}

fn pill_toggle(ui: &mut egui::Ui, label: &str, selected: bool) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .size(13.0)
            .strong()
            .color(if selected { Color32::WHITE } else { TEXT_MUTED }),
    )
    .fill(if selected {
        NEON_PURPLE
    } else {
        Color32::from_rgba_unmultiplied(30, 18, 56, 200)
    })
    .stroke(Stroke::new(
        1.0_f32,
        if selected { NEON_PINK } else { Color32::from_rgba_unmultiplied(168, 85, 247, 80) },
    ))
    .corner_radius(CornerRadius::same(16));
    ui.add(btn)
}

fn nav_button(
    ui: &mut egui::Ui,
    step_num: &str,
    label: &str,
    selected: bool,
    done: bool,
) -> egui::Response {
    let desired = Vec2::new(ui.available_width(), 40.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());

    let bg = if selected {
        Color32::from_rgba_unmultiplied(255, 46, 147, 55)
    } else if resp.hovered() {
        Color32::from_rgba_unmultiplied(168, 85, 247, 45)
    } else {
        Color32::from_rgba_unmultiplied(25, 16, 48, 120)
    };
    let border = if selected {
        Stroke::new(1.4_f32, NEON_PINK)
    } else {
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(168, 85, 247, 45))
    };

    ui.painter()
        .rect(rect, CornerRadius::same(10), bg, border, egui::StrokeKind::Inside);

    if selected {
        let accent_bar = Rect::from_min_size(
            Pos2::new(rect.left() + 2.0, rect.top() + 7.0),
            Vec2::new(4.0, rect.height() - 14.0),
        );
        ui.painter()
            .rect_filled(accent_bar, CornerRadius::same(2), NEON_ORANGE);
    }

    // Step circle badge.
    let circle_center = Pos2::new(rect.left() + 24.0, rect.center().y);
    let circle_color = if selected {
        NEON_PINK
    } else if done {
        SUCCESS_GREEN
    } else {
        Color32::from_rgb(65, 42, 102)
    };
    ui.painter().circle_filled(circle_center, 11.0, circle_color);
    ui.painter().text(
        circle_center,
        egui::Align2::CENTER_CENTER,
        step_num,
        FontId::new(12.0, FontFamily::Proportional),
        Color32::WHITE,
    );

    ui.painter().text(
        Pos2::new(rect.left() + 44.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        FontId::new(14.5, FontFamily::Proportional),
        if selected { Color32::WHITE } else { TEXT_PRIMARY },
    );

    resp
}

fn primary_cta_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(16.0).strong().color(Color32::WHITE))
        .fill(NEON_PINK)
        .corner_radius(CornerRadius::same(10))
        .min_size(Vec2::new(180.0, 42.0));
    ui.add(btn)
}

fn primary_small_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(14.5).strong().color(Color32::WHITE))
        .fill(NEON_PURPLE)
        .corner_radius(CornerRadius::same(8))
        .min_size(Vec2::new(140.0, 34.0));
    ui.add(btn)
}

fn secondary_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(14.5).color(TEXT_PRIMARY))
        .fill(CARD_ALT_BG)
        .stroke(Stroke::new(1.0_f32, NEON_PURPLE))
        .corner_radius(CornerRadius::same(8))
        .min_size(Vec2::new(110.0, 36.0));
    ui.add(btn)
}

fn danger_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(15.5).strong().color(Color32::WHITE))
        .fill(Color32::from_rgb(190, 45, 72))
        .corner_radius(CornerRadius::same(10))
        .min_size(Vec2::new(160.0, 42.0));
    ui.add(btn)
}

fn option_row(ui: &mut egui::Ui, value: &mut bool, title: &str, description: &str) {
    ui.horizontal_top(|ui| {
        ui.checkbox(value, "");
        ui.vertical(|ui| {
            ui.label(RichText::new(title).strong().color(TEXT_PRIMARY));
            ui.label(RichText::new(description).size(13.0).color(TEXT_MUTED));
        });
    });
    ui.add_space(6.0);
}

fn troubleshoot_item(ui: &mut egui::Ui, title: &str, solution: &str) {
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(30, 18, 56, 170))
        .stroke(Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(255, 122, 56, 70),
        ))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).strong().color(NEON_PINK));
            ui.label(RichText::new(solution).size(13.5).color(TEXT_PRIMARY));
        });
    ui.add_space(8.0);
}

fn log_box(ui: &mut egui::Ui, id: &str, lines: &[String], height: f32) {
    Frame::new()
        .fill(Color32::from_rgba_unmultiplied(8, 5, 18, 225))
        .stroke(Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(168, 85, 247, 70),
        ))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ScrollArea::vertical()
                .id_salt(id)
                .max_height(height)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if lines.is_empty() {
                        ui.label(RichText::new("—").monospace().color(TEXT_MUTED));
                    } else {
                        for line in lines {
                            ui.label(RichText::new(line).monospace().size(12.5).color(TEXT_PRIMARY));
                        }
                    }
                });
        });
}

fn paint_neon_bar(painter: &egui::Painter, rect: Rect) {
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.left_top(), NEON_PINK);
    mesh.colored_vertex(rect.right_top(), NEON_PINK);
    mesh.colored_vertex(rect.right_bottom(), NEON_ORANGE);
    mesh.colored_vertex(rect.left_bottom(), NEON_ORANGE);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(Shape::mesh(mesh));
}

fn paint_horizontal_gradient(
    painter: &egui::Painter,
    rect: Rect,
    left: Color32,
    mid: Color32,
    right: Color32,
) {
    let cx = rect.center().x;
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(Pos2::new(cx, rect.top()), mid);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.colored_vertex(Pos2::new(cx, rect.bottom()), mid);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.add_triangle(0, 1, 4);
    mesh.add_triangle(0, 4, 3);
    mesh.add_triangle(1, 2, 5);
    mesh.add_triangle(1, 5, 4);
    painter.add(Shape::mesh(mesh));
}
