// Hardware profiles, tailored per-PC preset rules, settings.ini generation, and launch env builder.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Default Xbox Series title ID used for the settings directory.
pub const DEFAULT_TITLE_ID: &str = "7952987A";

/// Centralized, easy-to-tune thresholds and GPU lookup tables for tailored preset recommendations.
pub mod preset_rules {
    use super::ProfileId;

    /// VRAM upper bound (MiB) treated as 2 GB tier (allows small OS/driver reporting variance).
    pub const VRAM_2GB_MAX_MB: u64 = 2560;
    /// VRAM upper bound (MiB) treated as 4 GB tier (covers 3 GB and 4 GB cards).
    pub const VRAM_4GB_MAX_MB: u64 = 4608;
    /// VRAM upper bound (MiB) treated as 6 GB tier (separates 6 GB from 8 GB cards).
    pub const VRAM_6GB_MAX_MB: u64 = 6656;
    /// VRAM lower bound (MiB) treated as 8 GB+ tier.
    pub const VRAM_8GB_MIN_MB: u64 = 7680;

    /// System RAM upper bound (MiB) that enables RAM economy + `LARP_TITLE_MEMORY=title`.
    pub const RAM_LOW_MAX_MB: u64 = 12288;

    /// Real FPS threshold below which 4x frame generation is recommended.
    pub const FG_4X_BELOW_FPS: u32 = 15;
    /// Real FPS upper bound (inclusive) for recommending 2x frame generation.
    pub const FG_2X_MAX_FPS: u32 = 25;

    /// Minimum free space (GiB) on the cache/install drive before showing a red warning.
    pub const CACHE_FREE_WARN_GB: u64 = 10;
    /// Free space headroom (GiB) kept untouched when sizing `LARP_READ_CACHE_GB`.
    pub const CACHE_RESERVE_GB: u64 = 6;
    /// Minimum useful SSD read cache size (GiB) when the game is on an HDD.
    pub const CACHE_READ_MIN_GB: u32 = 1;
    /// Maximum SSD read cache size (GiB) recommended automatically.
    pub const CACHE_READ_MAX_GB: u32 = 8;
    /// Fallback read cache size (GiB) when free space could not be queried.
    pub const CACHE_READ_FALLBACK_GB: u32 = 3;

    /// Physical core count at or below which we warn that the game likely will not run well.
    pub const CPU_SEVERE_MAX_CORES: u32 = 2;
    /// Physical core count at or below which we warn that the CPU bottlenecks performance.
    pub const CPU_WARN_MAX_CORES: u32 = 4;

    /// Default `max_tex_upgrades_per_frame` for <= 6 GB GPUs (prevents streaming stutters).
    pub const MAX_TEX_UPGRADES_TIGHT: u32 = 40;
    /// Default `max_tex_upgrades_per_frame` for >= 8 GB GPUs.
    pub const MAX_TEX_UPGRADES_HIGH: u32 = 60;

    /// Entry-level GPU model tokens that always get Ultra Performance FSR and no sky-light offer.
    /// Matched on numeric token boundaries so `"550"` does not match `"5500"`.
    pub const WEAK_GPU_TOKENS: &[&str] = &[
        "1030", "1050", "1630", "1650", "460", "550", "560",
    ];

    /// Expected real (pre-frame-generation) FPS range entry for a GPU model pattern.
    #[derive(Debug, Clone, Copy)]
    pub struct GpuFpsEntry {
        pub token: &'static str,
        pub min_vram_mb: u64,
        pub real_min: u32,
        pub real_max: u32,
    }

    /// Ordered from most specific/strongest to weakest so exact model variants match first.
    pub const GPU_FPS_TABLE: &[GpuFpsEntry] = &[
        // High-end modern GPUs with hardware mesh shaders.
        GpuFpsEntry { token: "4090", min_vram_mb: 0, real_min: 40, real_max: 60 },
        GpuFpsEntry { token: "4080", min_vram_mb: 0, real_min: 38, real_max: 58 },
        GpuFpsEntry { token: "4070", min_vram_mb: 0, real_min: 34, real_max: 52 },
        GpuFpsEntry { token: "3090", min_vram_mb: 0, real_min: 35, real_max: 55 },
        GpuFpsEntry { token: "3080", min_vram_mb: 0, real_min: 34, real_max: 52 },
        GpuFpsEntry { token: "3070", min_vram_mb: 0, real_min: 32, real_max: 48 },
        GpuFpsEntry { token: "7900", min_vram_mb: 0, real_min: 35, real_max: 55 },
        GpuFpsEntry { token: "7800", min_vram_mb: 0, real_min: 32, real_max: 48 },
        GpuFpsEntry { token: "6900", min_vram_mb: 0, real_min: 32, real_max: 48 },
        GpuFpsEntry { token: "6800", min_vram_mb: 0, real_min: 30, real_max: 46 },
        // Mid-range modern GPUs with hardware mesh shaders.
        GpuFpsEntry { token: "4060", min_vram_mb: 0, real_min: 28, real_max: 42 },
        GpuFpsEntry { token: "3060", min_vram_mb: 0, real_min: 28, real_max: 42 },
        GpuFpsEntry { token: "2080", min_vram_mb: 0, real_min: 28, real_max: 42 },
        GpuFpsEntry { token: "2070", min_vram_mb: 0, real_min: 26, real_max: 38 },
        GpuFpsEntry { token: "9070", min_vram_mb: 0, real_min: 32, real_max: 48 },
        GpuFpsEntry { token: "9060", min_vram_mb: 0, real_min: 28, real_max: 42 },
        GpuFpsEntry { token: "7700", min_vram_mb: 0, real_min: 28, real_max: 42 },
        GpuFpsEntry { token: "7600", min_vram_mb: 0, real_min: 26, real_max: 38 },
        GpuFpsEntry { token: "6750", min_vram_mb: 0, real_min: 28, real_max: 42 },
        GpuFpsEntry { token: "6700", min_vram_mb: 0, real_min: 28, real_max: 40 },
        GpuFpsEntry { token: "6650", min_vram_mb: 0, real_min: 26, real_max: 38 },
        GpuFpsEntry { token: "6600", min_vram_mb: 0, real_min: 26, real_max: 36 },
        GpuFpsEntry { token: "2060", min_vram_mb: 0, real_min: 20, real_max: 28 },
        GpuFpsEntry { token: "3050", min_vram_mb: 0, real_min: 18, real_max: 25 },
        GpuFpsEntry { token: "6500", min_vram_mb: 0, real_min: 16, real_max: 22 },
        GpuFpsEntry { token: "6400", min_vram_mb: 0, real_min: 12, real_max: 17 },
        // Upper Pascal / Turing GTX / RDNA1 (no mesh shaders).
        GpuFpsEntry { token: "1080 ti", min_vram_mb: 0, real_min: 19, real_max: 25 },
        GpuFpsEntry { token: "titan xp", min_vram_mb: 0, real_min: 19, real_max: 25 },
        GpuFpsEntry { token: "1080", min_vram_mb: 0, real_min: 17, real_max: 24 },
        GpuFpsEntry { token: "1070 ti", min_vram_mb: 0, real_min: 16, real_max: 23 },
        GpuFpsEntry { token: "1070", min_vram_mb: 0, real_min: 15, real_max: 22 },
        GpuFpsEntry { token: "1660 ti", min_vram_mb: 0, real_min: 17, real_max: 23 },
        GpuFpsEntry { token: "1660 super", min_vram_mb: 0, real_min: 17, real_max: 23 },
        GpuFpsEntry { token: "1660", min_vram_mb: 0, real_min: 16, real_max: 22 },
        GpuFpsEntry { token: "5700 xt", min_vram_mb: 0, real_min: 18, real_max: 24 },
        GpuFpsEntry { token: "5700", min_vram_mb: 0, real_min: 17, real_max: 23 },
        GpuFpsEntry { token: "5600", min_vram_mb: 0, real_min: 16, real_max: 22 },
        GpuFpsEntry { token: "5500", min_vram_mb: 0, real_min: 13, real_max: 18 },
        // Mid Pascal / Polaris.
        GpuFpsEntry { token: "1060", min_vram_mb: 5120, real_min: 15, real_max: 20 },
        GpuFpsEntry { token: "1060", min_vram_mb: 0, real_min: 10, real_max: 14 },
        GpuFpsEntry { token: "590", min_vram_mb: 0, real_min: 15, real_max: 20 },
        GpuFpsEntry { token: "580", min_vram_mb: 0, real_min: 14, real_max: 19 },
        GpuFpsEntry { token: "480", min_vram_mb: 0, real_min: 13, real_max: 18 },
        GpuFpsEntry { token: "570", min_vram_mb: 0, real_min: 11, real_max: 15 },
        GpuFpsEntry { token: "470", min_vram_mb: 0, real_min: 10, real_max: 14 },
        // Entry-level / weak GPUs.
        GpuFpsEntry { token: "1650", min_vram_mb: 0, real_min: 10, real_max: 14 },
        GpuFpsEntry { token: "1050 ti", min_vram_mb: 0, real_min: 8, real_max: 10 },
        GpuFpsEntry { token: "1050", min_vram_mb: 0, real_min: 7, real_max: 10 },
        GpuFpsEntry { token: "560", min_vram_mb: 0, real_min: 6, real_max: 10 },
        GpuFpsEntry { token: "550", min_vram_mb: 0, real_min: 5, real_max: 9 },
        GpuFpsEntry { token: "460", min_vram_mb: 0, real_min: 6, real_max: 9 },
        GpuFpsEntry { token: "1630", min_vram_mb: 0, real_min: 6, real_max: 9 },
        GpuFpsEntry { token: "1030", min_vram_mb: 0, real_min: 4, real_max: 7 },
    ];

    /// Fallback real-FPS range when the GPU model string is not in `GPU_FPS_TABLE`.
    pub fn fallback_real_fps(profile: ProfileId, vram_mb: u64) -> (u32, u32) {
        match profile {
            ProfileId::RtxOrRx6000 => (28, 42),
            ProfileId::Gtx16 => {
                if vram_mb <= VRAM_4GB_MAX_MB {
                    (10, 14)
                } else {
                    (16, 22)
                }
            }
            ProfileId::Pascal6GbPlus => (15, 21),
            ProfileId::AmdRdna1Experimental => (15, 21),
            ProfileId::AmdPolarisExperimental => {
                if vram_mb <= VRAM_4GB_MAX_MB {
                    (7, 11)
                } else {
                    (13, 18)
                }
            }
            ProfileId::Pascal4Gb => (8, 10),
        }
    }
}

/// GPU vendor identified from DXGI VendorId or adapter name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Unknown,
}

impl GpuVendor {
    /// Identify the vendor from PCI VendorId and fallback adapter name heuristics.
    pub fn detect(vendor_id: u32, name: &str) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 => Self::Amd,
            0x8086 => Self::Intel,
            _ => {
                let lower = name.to_ascii_lowercase();
                if lower.contains("nvidia")
                    || lower.contains("geforce")
                    || lower.contains("gtx")
                    || lower.contains("rtx")
                    || lower.contains("quadro")
                {
                    Self::Nvidia
                } else if lower.contains("amd")
                    || lower.contains("radeon")
                    || lower.contains(" rx ")
                    || lower.starts_with("rx ")
                {
                    Self::Amd
                } else if lower.contains("intel") {
                    Self::Intel
                } else {
                    Self::Unknown
                }
            }
        }
    }

    /// Human-readable vendor name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Unknown => "Outro / Unknown",
        }
    }
}

/// Storage media type for a Windows volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiskKind {
    Ssd,
    Hdd,
    Unknown,
}

fn default_disk_unknown() -> DiskKind {
    DiskKind::Unknown
}

/// Summary of detected host hardware (GPU, CPU, RAM, disks, free space, primary monitor).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSummary {
    pub gpu_name: String,
    pub gpu_vendor: GpuVendor,
    pub vendor_id: u32,
    pub vram_mb: u64,
    pub total_ram_mb: u64,
    pub game_disk: DiskKind,
    #[serde(default)]
    pub cpu_name: String,
    #[serde(default)]
    pub cpu_cores: u32,
    #[serde(default)]
    pub cpu_threads: u32,
    #[serde(default = "default_disk_unknown")]
    pub cache_disk: DiskKind,
    #[serde(default)]
    pub cache_free_mb: Option<u64>,
    #[serde(default)]
    pub monitor_resolution: Option<(u32, u32)>,
}

impl Default for HardwareSummary {
    fn default() -> Self {
        Self {
            gpu_name: "Unknown GPU".to_string(),
            gpu_vendor: GpuVendor::Unknown,
            vendor_id: 0,
            vram_mb: 4096,
            total_ram_mb: 8192,
            game_disk: DiskKind::Unknown,
            cpu_name: "Unknown CPU".to_string(),
            cpu_cores: 4,
            cpu_threads: 4,
            cache_disk: DiskKind::Unknown,
            cache_free_mb: None,
            monitor_resolution: None,
        }
    }
}

/// Hardware performance profile supported by the launcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProfileId {
    Pascal4Gb,
    Pascal6GbPlus,
    Gtx16,
    AmdPolarisExperimental,
    AmdRdna1Experimental,
    RtxOrRx6000,
}

impl ProfileId {
    /// Canonical string identifier matching the task specification.
    pub fn id_str(self) -> &'static str {
        match self {
            Self::Pascal4Gb => "pascal-4gb",
            Self::Pascal6GbPlus => "pascal-6gb+",
            Self::Gtx16 => "gtx16",
            Self::AmdPolarisExperimental => "amd-polaris-experimental",
            Self::AmdRdna1Experimental => "amd-rdna1-experimental",
            Self::RtxOrRx6000 => "rtx-ou-rx6000",
        }
    }

    /// All available profiles in display order.
    pub fn all() -> &'static [ProfileId] {
        &[
            Self::Pascal4Gb,
            Self::Pascal6GbPlus,
            Self::Gtx16,
            Self::AmdPolarisExperimental,
            Self::AmdRdna1Experimental,
            Self::RtxOrRx6000,
        ]
    }

    /// True if this profile targets AMD GPUs.
    pub fn is_amd(self) -> bool {
        matches!(
            self,
            Self::AmdPolarisExperimental | Self::AmdRdna1Experimental
        )
    }

    /// True if this profile is marked experimental (untested).
    pub fn is_experimental(self) -> bool {
        self.is_amd()
    }

    /// True if the GPU supports mesh shaders and official LarpCity is preferable.
    pub fn is_modern_warning(self) -> bool {
        matches!(self, Self::RtxOrRx6000)
    }

    /// Localized human-friendly display name.
    pub fn display_name(self, is_en: bool) -> &'static str {
        if is_en {
            match self {
                Self::Pascal4Gb => "pascal-4gb (GTX 1050 / 1050 Ti / 4 GB)",
                Self::Pascal6GbPlus => "pascal-6gb+ (GTX 1060 6GB / 1070 / 1080)",
                Self::Gtx16 => "gtx16 (GTX 1650 / 1660 Turing)",
                Self::AmdPolarisExperimental => "amd-polaris-experimental (RX 460–590)",
                Self::AmdRdna1Experimental => "amd-rdna1-experimental (RX 5500–5700)",
                Self::RtxOrRx6000 => "rtx-ou-rx6000 (RTX / RX 6000+ — Warning)",
            }
        } else {
            match self {
                Self::Pascal4Gb => "pascal-4gb (GTX 1050 / 1050 Ti / 4 GB)",
                Self::Pascal6GbPlus => "pascal-6gb+ (GTX 1060 6GB / 1070 / 1080)",
                Self::Gtx16 => "gtx16 (GTX 1650 / 1660 Turing)",
                Self::AmdPolarisExperimental => "amd-polaris-experimental (RX 460–590)",
                Self::AmdRdna1Experimental => "amd-rdna1-experimental (RX 5500–5700)",
                Self::RtxOrRx6000 => "rtx-ou-rx6000 (RTX / RX 6000+ — Aviso)",
            }
        }
    }

    /// Plain-language performance expectation shown on the welcome screen.
    pub fn expectation(self, is_en: bool) -> &'static str {
        if is_en {
            match self {
                Self::Pascal4Gb => {
                    "Expect ~8–10 real fps, ~30 fps shown with frame generation (MVFG 4x + FSR Ultra Performance). Tested on GTX 1050 Ti 4 GB."
                }
                Self::Pascal6GbPlus => {
                    "Expect ~12–20+ real fps, ~35–60 fps shown with frame generation. Extra VRAM helps texture streaming (GTX 1060 6GB / 1070 / 1080)."
                }
                Self::Gtx16 => {
                    "Expect ~12–22 real fps, ~40–60 fps shown with frame generation. Turing architecture without RT/mesh shaders (GTX 1650/1660)."
                }
                Self::AmdPolarisExperimental => {
                    "Experimental (untested): uses the official LarpCity AMD build + cgz12345 no-mesh patch. Expect roughly ~8–15 real fps."
                }
                Self::AmdRdna1Experimental => {
                    "Experimental (untested): uses the official LarpCity AMD build + cgz12345 no-mesh patch. Expect roughly ~12–22 real fps."
                }
                Self::RtxOrRx6000 => {
                    "Your GPU supports modern features (mesh shaders / DXR). Official LarpCity will run faster and look better, though you can still continue here."
                }
            }
        } else {
            match self {
                Self::Pascal4Gb => {
                    "Espere ~8–10 fps reais, ~30 com geração de quadros (MVFG 4x + FSR Ultra Performance). Testado na GTX 1050 Ti 4 GB."
                }
                Self::Pascal6GbPlus => {
                    "Espere ~12–20+ fps reais, ~35–60 com geração de quadros. Mais VRAM sobrando ajuda nas texturas (GTX 1060 6GB / 1070 / 1080)."
                }
                Self::Gtx16 => {
                    "Espere ~12–22 fps reais, ~40–60 com geração de quadros. Placa Turing sem ray tracing/mesh shaders (GTX 1650/1660)."
                }
                Self::AmdPolarisExperimental => {
                    "Experimental (não testado): usa o build AMD oficial do LarpCity + patch no-mesh do cgz12345. Espere cerca de ~8–15 fps reais."
                }
                Self::AmdRdna1Experimental => {
                    "Experimental (não testado): usa o build AMD oficial do LarpCity + patch no-mesh do cgz12345. Espere cerca de ~12–22 fps reais."
                }
                Self::RtxOrRx6000 => {
                    "Sua placa tem recursos modernos (mesh shaders / RT). É melhor usar o LarpCity oficial, mas você pode seguir mesmo assim se quiser."
                }
            }
        }
    }

    /// Optional prominent warning banner for experimental or modern GPUs.
    pub fn warning_text(self, is_en: bool) -> Option<&'static str> {
        if is_en {
            match self {
                Self::AmdPolarisExperimental | Self::AmdRdna1Experimental => Some(
                    "EXPERIMENTAL: AMD support combines the official LarpCity AMD build with cgz12345's no-mesh patch and has NOT been tested on real AMD hardware yet.",
                ),
                Self::RtxOrRx6000 => Some(
                    "NOTICE: You have an RTX or RX 6000+ GPU. We recommend using official LarpCity instead of this low-end Pascal/no-mesh launcher, but you may proceed if you want.",
                ),
                _ => None,
            }
        } else {
            match self {
                Self::AmdPolarisExperimental | Self::AmdRdna1Experimental => Some(
                    "EXPERIMENTAL: o modo AMD usa o build AMD oficial do LarpCity + o patch no-mesh do cgz12345 e ainda NÃO foi testado em placa AMD real.",
                ),
                Self::RtxOrRx6000 => Some(
                    "AVISO: você tem uma placa RTX ou RX 6000+. É melhor usar o LarpCity oficial em vez deste launcher para placas sem mesh shaders, mas você pode continuar mesmo assim.",
                ),
                _ => None,
            }
        }
    }
}

/// FSR upscaler quality mode written to `settings.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpscalerMode {
    UltraPerformance,
    Performance,
    Balanced,
    Quality,
}

impl UpscalerMode {
    pub fn ini_value(self) -> &'static str {
        match self {
            Self::UltraPerformance => "ultra performance",
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
        }
    }

    pub fn label(self, is_en: bool) -> &'static str {
        if is_en {
            match self {
                Self::UltraPerformance => "Ultra Performance",
                Self::Performance => "Performance",
                Self::Balanced => "Balanced",
                Self::Quality => "Quality",
            }
        } else {
            match self {
                Self::UltraPerformance => "Ultra Performance (máximo FPS)",
                Self::Performance => "Performance",
                Self::Balanced => "Balanced (equilibrado)",
                Self::Quality => "Quality (qualidade)",
            }
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::UltraPerformance,
            Self::Performance,
            Self::Balanced,
            Self::Quality,
        ]
    }
}

/// Frame generation multiplier written to `settings.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameGenMode {
    Off,
    X2,
    X4,
}

impl FrameGenMode {
    pub fn ini_value(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::X2 => "2x",
            Self::X4 => "4x",
        }
    }

    pub fn multiplier(self) -> u32 {
        match self {
            Self::Off => 1,
            Self::X2 => 2,
            Self::X4 => 4,
        }
    }

    pub fn label(self, is_en: bool) -> &'static str {
        if is_en {
            match self {
                Self::Off => "Off",
                Self::X2 => "2x (lower latency)",
                Self::X4 => "4x (smoothest)",
            }
        } else {
            match self {
                Self::Off => "Desligada",
                Self::X2 => "2x (menos atraso)",
                Self::X4 => "4x (mais fluido)",
            }
        }
    }

    pub fn all() -> &'static [Self] {
        &[Self::Off, Self::X2, Self::X4]
    }
}

/// Texture detail setting written to `settings.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextureDetail {
    TwoLevelsDown,
    OneLevelDown,
    Default,
}

impl TextureDetail {
    pub fn ini_value(self) -> &'static str {
        match self {
            Self::TwoLevelsDown => "2 levels down",
            Self::OneLevelDown => "1 level down",
            Self::Default => "default",
        }
    }

    pub fn label(self, is_en: bool) -> &'static str {
        if is_en {
            match self {
                Self::TwoLevelsDown => "2 levels down (2 GB VRAM)",
                Self::OneLevelDown => "1 level down (4–6 GB VRAM)",
                Self::Default => "Default (8 GB+ VRAM)",
            }
        } else {
            match self {
                Self::TwoLevelsDown => "2 níveis abaixo (2 GB VRAM)",
                Self::OneLevelDown => "1 nível abaixo (4–6 GB VRAM)",
                Self::Default => "Padrão (8 GB+ VRAM)",
            }
        }
    }

    pub fn all() -> &'static [Self] {
        &[Self::TwoLevelsDown, Self::OneLevelDown, Self::Default]
    }
}

/// Concrete, persisted preset combining `settings.ini` values and launch environment flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailoredPreset {
    pub upscaler_mode: UpscalerMode,
    pub frame_gen: FrameGenMode,
    pub prefer_low_latency: bool,
    pub texture_detail: TextureDetail,
    pub max_tex_upgrades_per_frame: u32,
    pub skip_far_shadows: bool,
    pub vram_economy: bool,
    pub low_ram_mode: bool,
    /// `0` disables `LARP_READ_CACHE_GB`; `1..=8` enables SSD read cache with that size in GB.
    pub ssd_read_cache_gb: u32,
    pub sky_light: bool,
    /// True only when the GPU is above the entry-level tier (not Pascal x50 / GTX 1650 / RX 550–560).
    pub sky_light_offered: bool,
    pub perf_overlay: bool,
}

impl TailoredPreset {
    /// Convert this tailored preset into the `LaunchOptions` used by the Play screen and runner.
    pub fn to_launch_options(&self) -> LaunchOptions {
        LaunchOptions {
            sky_light: self.sky_light && self.sky_light_offered,
            vram_economy: self.vram_economy,
            ssd_read_cache: self.ssd_read_cache_gb > 0,
            ssd_read_cache_gb: if self.ssd_read_cache_gb > 0 {
                self.ssd_read_cache_gb.clamp(
                    preset_rules::CACHE_READ_MIN_GB,
                    preset_rules::CACHE_READ_MAX_GB,
                )
            } else {
                preset_rules::CACHE_READ_FALLBACK_GB
            },
            perf_overlay: self.perf_overlay,
            low_ram_mode: self.low_ram_mode,
            skip_far_shadows: Some(self.skip_far_shadows),
        }
    }
}

/// Severity level for hardware/storage warnings shown alongside a recommended preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarningSeverity {
    Warning,
    Error,
}

/// Localized hardware/storage warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresetWarning {
    pub severity: WarningSeverity,
    pub message_pt: String,
    pub message_en: String,
}

impl PresetWarning {
    pub fn message(&self, is_en: bool) -> &str {
        if is_en {
            &self.message_en
        } else {
            &self.message_pt
        }
    }
}

/// One simple line explaining a single preset choice and why it was selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresetExplanation {
    pub setting_pt: String,
    pub setting_en: String,
    pub value_pt: String,
    pub value_en: String,
    pub reason_pt: String,
    pub reason_en: String,
}

/// Expected real and displayed FPS ranges for the detected hardware + preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FpsEstimate {
    pub real_min: u32,
    pub real_max: u32,
    pub shown_min: u32,
    pub shown_max: u32,
}

impl FpsEstimate {
    /// Compute displayed FPS from a real FPS range and chosen frame generation mode.
    pub fn from_real(real_min: u32, real_max: u32, fg: FrameGenMode) -> Self {
        let mult = fg.multiplier();
        Self {
            real_min,
            real_max,
            shown_min: real_min.saturating_mul(mult),
            shown_max: real_max.saturating_mul(mult),
        }
    }
}

/// Complete tailored recommendation computed from detected hardware.
#[derive(Debug, Clone)]
pub struct PresetRecommendation {
    pub profile: ProfileId,
    pub preset: TailoredPreset,
    pub fps_estimate: FpsEstimate,
    pub explanations: Vec<PresetExplanation>,
    pub warnings: Vec<PresetWarning>,
    pub is_amd_experimental: bool,
    pub is_weak_gpu: bool,
}

fn default_read_cache_gb() -> u32 {
    preset_rules::CACHE_READ_FALLBACK_GB
}

/// User-configurable gameplay options exposed on the Play screen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchOptions {
    /// Sky-light ambient estimate in shadows (`-LuzCeu`) instead of flat `constant:0.6`.
    pub sky_light: bool,
    /// Enable VRAM-saving buffer limits (for <= 6 GB GPUs and tight budgets).
    pub vram_economy: bool,
    /// Enable SSD read cache (`LARP_READ_CACHE_GB`) when the game is on an HDD.
    pub ssd_read_cache: bool,
    /// Size in GiB for `LARP_READ_CACHE_GB` when `ssd_read_cache` is enabled (`1..=8`).
    #[serde(default = "default_read_cache_gb")]
    pub ssd_read_cache_gb: u32,
    /// Enable the built-in FPS / performance overlay (`LARP_PERF_OVERLAY=1`, toggleable with F9).
    pub perf_overlay: bool,
    /// Enable low-RAM (<= 12 GB) host memory limits, `LARP_TITLE_MEMORY=title`, and BelowNormal priority.
    pub low_ram_mode: bool,
    /// Optional explicit override for `LARP_SKIP_SHADOW_MESH=far` (defaults to `!RtxOrRx6000`).
    #[serde(default)]
    pub skip_far_shadows: Option<bool>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            sky_light: true,
            vram_economy: true,
            ssd_read_cache: false,
            ssd_read_cache_gb: preset_rules::CACHE_READ_FALLBACK_GB,
            perf_overlay: true,
            low_ram_mode: true,
            skip_far_shadows: None,
        }
    }
}

/// Recommend a profile based on GPU name, PCI vendor ID, and dedicated VRAM in MiB.
pub fn recommend_profile(gpu_name: &str, vendor_id: u32, vram_mb: u64) -> ProfileId {
    let vendor = GpuVendor::detect(vendor_id, gpu_name);
    let lower = gpu_name.to_ascii_lowercase();

    match vendor {
        GpuVendor::Nvidia => {
            if lower.contains("rtx") {
                return ProfileId::RtxOrRx6000;
            }
            if contains_any(&lower, &["1630", "1650", "1660", "gtx 16"]) {
                return ProfileId::Gtx16;
            }
            if contains_any(
                &lower,
                &[
                    "1030", "1050", "1060", "1070", "1080", "titan x", "titan xp", "gtx 10",
                    "pascal",
                ],
            ) {
                if vram_mb <= preset_rules::VRAM_4GB_MAX_MB {
                    return ProfileId::Pascal4Gb;
                } else {
                    return ProfileId::Pascal6GbPlus;
                }
            }
            // Fallback for older or workstation NVIDIA GPUs without mesh shaders.
            if vram_mb <= preset_rules::VRAM_4GB_MAX_MB {
                ProfileId::Pascal4Gb
            } else {
                ProfileId::Pascal6GbPlus
            }
        }
        GpuVendor::Amd => {
            // RX 6000 / 7000 / 8000 / 9000 series have hardware mesh shaders / DXR.
            if contains_any(
                &lower,
                &[
                    "rx 6", "rx 7", "rx 8", "rx 9", "6400", "6500", "6600", "6650", "6700", "6750",
                    "6800", "6900", "6950", "7600", "7700", "7800", "7900", "9060", "9070",
                ],
            ) {
                return ProfileId::RtxOrRx6000;
            }
            // RDNA1: RX 5300 / 5500 / 5600 / 5700 series.
            if contains_any(&lower, &["5300", "5500", "5600", "5700", "rdna1", "rdna 1"]) {
                return ProfileId::AmdRdna1Experimental;
            }
            // Polaris: RX 460 / 470 / 480 / 550 / 560 / 570 / 580 / 590.
            if contains_any(
                &lower,
                &[
                    "rx 460", "rx 470", "rx 480", "rx 550", "rx 560", "rx 570", "rx 580", "rx 590",
                    "460", "470", "480", "550", "560", "570", "580", "590", "polaris",
                ],
            ) {
                return ProfileId::AmdPolarisExperimental;
            }
            // Conservative fallback for unrecognized AMD GPUs.
            if vram_mb >= 10240 {
                ProfileId::RtxOrRx6000
            } else {
                ProfileId::AmdPolarisExperimental
            }
        }
        GpuVendor::Intel => {
            if lower.contains("arc") {
                ProfileId::RtxOrRx6000
            } else {
                ProfileId::Pascal4Gb
            }
        }
        GpuVendor::Unknown => {
            if vram_mb <= preset_rules::VRAM_4GB_MAX_MB {
                ProfileId::Pascal4Gb
            } else {
                ProfileId::Pascal6GbPlus
            }
        }
    }
}

/// True when the GPU belongs to the weakest entry-level tier (Pascal x50, GTX 1650, RX 550/560, etc.).
pub fn is_weak_gpu(gpu_name: &str, vendor_id: u32, vram_mb: u64) -> bool {
    let lower = gpu_name.to_ascii_lowercase();
    let vendor = GpuVendor::detect(vendor_id, gpu_name);

    // Non-Arc integrated Intel graphics are always treated as entry-level.
    if vendor == GpuVendor::Intel && !lower.contains("arc") {
        return true;
    }

    if preset_rules::WEAK_GPU_TOKENS
        .iter()
        .any(|token| contains_model_token(&lower, token))
    {
        return true;
    }

    vram_mb <= preset_rules::VRAM_2GB_MAX_MB
}

/// Estimate real (pre-frame-generation) FPS range for the detected GPU and profile.
pub fn estimate_real_fps(gpu_name: &str, vram_mb: u64, profile: ProfileId) -> (u32, u32) {
    let lower = gpu_name.to_ascii_lowercase();
    for entry in preset_rules::GPU_FPS_TABLE {
        if vram_mb >= entry.min_vram_mb && contains_model_token(&lower, entry.token) {
            return (entry.real_min, entry.real_max);
        }
    }
    preset_rules::fallback_real_fps(profile, vram_mb)
}

/// Build a tailored preset, human-readable explanations, FPS estimate, and warnings from detected hardware.
pub fn build_tailored_preset(
    hw: &HardwareSummary,
    profile_override: Option<ProfileId>,
    game_disk_override: Option<DiskKind>,
    cache_disk_override: Option<DiskKind>,
    prefer_low_latency: bool,
) -> PresetRecommendation {
    use preset_rules as R;

    let profile =
        profile_override.unwrap_or_else(|| recommend_profile(&hw.gpu_name, hw.vendor_id, hw.vram_mb));
    let game_disk = game_disk_override.unwrap_or(hw.game_disk);
    let cache_disk = cache_disk_override.unwrap_or(hw.cache_disk);
    let weak_gpu = is_weak_gpu(&hw.gpu_name, hw.vendor_id, hw.vram_mb);
    let is_amd_experimental = hw.gpu_vendor == GpuVendor::Amd || profile.is_amd();
    let has_mesh_shaders = matches!(profile, ProfileId::RtxOrRx6000);

    let vram_gb = hw.vram_mb as f64 / 1024.0;
    let ram_gb = hw.total_ram_mb as f64 / 1024.0;

    let mut explanations = Vec::new();
    let mut warnings = Vec::new();

    // 1. Upscaler (FSR).
    let (upscaler_mode, upscaler_reason_pt, upscaler_reason_en) =
        if hw.vram_mb <= R::VRAM_4GB_MAX_MB || weak_gpu {
            let reason_pt = if weak_gpu && hw.vram_mb > R::VRAM_4GB_MAX_MB {
                format!("sua placa ({}) é de entrada", hw.gpu_name)
            } else {
                format!("sua placa tem {:.1} GB de VRAM (≤ 4 GB)", vram_gb)
            };
            let reason_en = if weak_gpu && hw.vram_mb > R::VRAM_4GB_MAX_MB {
                format!("your GPU ({}) is entry-level", hw.gpu_name)
            } else {
                format!("your GPU has {:.1} GB VRAM (≤ 4 GB)", vram_gb)
            };
            (UpscalerMode::UltraPerformance, reason_pt, reason_en)
        } else if hw.vram_mb <= R::VRAM_6GB_MAX_MB {
            (
                UpscalerMode::Performance,
                format!("sua placa tem {:.1} GB de VRAM (faixa de 6 GB)", vram_gb),
                format!("your GPU has {:.1} GB VRAM (6 GB tier)", vram_gb),
            )
        } else {
            (
                UpscalerMode::Balanced,
                format!("sua placa tem {:.1} GB de VRAM (≥ 8 GB)", vram_gb),
                format!("your GPU has {:.1} GB VRAM (≥ 8 GB)", vram_gb),
            )
        };
    explanations.push(PresetExplanation {
        setting_pt: "Upscaler (FSR)".to_string(),
        setting_en: "Upscaler (FSR)".to_string(),
        value_pt: upscaler_mode.label(false).to_string(),
        value_en: upscaler_mode.label(true).to_string(),
        reason_pt: upscaler_reason_pt,
        reason_en: upscaler_reason_en,
    });

    // 2. Frame generation based on expected real FPS and latency preference.
    let (real_min, real_max) = estimate_real_fps(&hw.gpu_name, hw.vram_mb, profile);
    let real_mid = (real_min + real_max) / 2;

    let (frame_gen, fg_reason_pt, fg_reason_en) = if real_mid < R::FG_4X_BELOW_FPS {
        if prefer_low_latency {
            (
                FrameGenMode::X2,
                format!(
                    "~{real_min}–{real_max} fps reais, limitado a 2x por 'prefiro menos atraso'"
                ),
                format!(
                    "~{real_min}–{real_max} real fps, capped to 2x by 'prefer lower latency'"
                ),
            )
        } else {
            (
                FrameGenMode::X4,
                format!("esperado menos de {} fps reais (~{real_min}–{real_max})", R::FG_4X_BELOW_FPS),
                format!("expected under {} real fps (~{real_min}–{real_max})", R::FG_4X_BELOW_FPS),
            )
        }
    } else if real_mid <= R::FG_2X_MAX_FPS {
        (
            FrameGenMode::X2,
            format!("esperado entre 15 e 25 fps reais (~{real_min}–{real_max})"),
            format!("expected between 15 and 25 real fps (~{real_min}–{real_max})"),
        )
    } else {
        (
            FrameGenMode::Off,
            format!("esperado acima de 25 fps reais (~{real_min}–{real_max})"),
            format!("expected above 25 real fps (~{real_min}–{real_max})"),
        )
    };
    let fps_estimate = FpsEstimate::from_real(real_min, real_max, frame_gen);
    explanations.push(PresetExplanation {
        setting_pt: "Geração de quadros".to_string(),
        setting_en: "Frame generation".to_string(),
        value_pt: frame_gen.label(false).to_string(),
        value_en: frame_gen.label(true).to_string(),
        reason_pt: fg_reason_pt,
        reason_en: fg_reason_en,
    });

    // 3. Textures & streaming upgrade budget.
    let (texture_detail, max_tex_upgrades_per_frame, tex_reason_pt, tex_reason_en) =
        if hw.vram_mb <= R::VRAM_2GB_MAX_MB {
            (
                TextureDetail::TwoLevelsDown,
                R::MAX_TEX_UPGRADES_TIGHT,
                format!("sua placa tem {:.1} GB de VRAM (≤ 2 GB)", vram_gb),
                format!("your GPU has {:.1} GB VRAM (≤ 2 GB)", vram_gb),
            )
        } else if hw.vram_mb >= R::VRAM_8GB_MIN_MB {
            (
                TextureDetail::Default,
                R::MAX_TEX_UPGRADES_HIGH,
                format!("sua placa tem {:.1} GB de VRAM (≥ 8 GB)", vram_gb),
                format!("your GPU has {:.1} GB VRAM (≥ 8 GB)", vram_gb),
            )
        } else {
            (
                TextureDetail::OneLevelDown,
                R::MAX_TEX_UPGRADES_TIGHT,
                format!("sua placa tem {:.1} GB de VRAM", vram_gb),
                format!("your GPU has {:.1} GB VRAM", vram_gb),
            )
        };
    explanations.push(PresetExplanation {
        setting_pt: "Texturas".to_string(),
        setting_en: "Textures".to_string(),
        value_pt: format!(
            "{} (máx. {}/quadro)",
            texture_detail.label(false),
            max_tex_upgrades_per_frame
        ),
        value_en: format!(
            "{} (max {}/frame)",
            texture_detail.label(true),
            max_tex_upgrades_per_frame
        ),
        reason_pt: tex_reason_pt,
        reason_en: tex_reason_en,
    });

    // 4. Distant shadows (`LARP_SKIP_SHADOW_MESH=far` on every GPU without mesh shaders).
    let skip_far_shadows = !has_mesh_shaders;
    explanations.push(PresetExplanation {
        setting_pt: "Sombras distantes".to_string(),
        setting_en: "Distant shadows".to_string(),
        value_pt: if skip_far_shadows {
            "Reduzidas (LARP_SKIP_SHADOW_MESH=far)".to_string()
        } else {
            "Padrão (completas)".to_string()
        },
        value_en: if skip_far_shadows {
            "Skipped far cascades (LARP_SKIP_SHADOW_MESH=far)".to_string()
        } else {
            "Default (full)".to_string()
        },
        reason_pt: if skip_far_shadows {
            "GPU sem mesh shaders (+~20% de fps reais)".to_string()
        } else {
            "GPU com suporte a mesh shaders".to_string()
        },
        reason_en: if skip_far_shadows {
            "GPU lacks mesh shaders (+~20% real fps)".to_string()
        } else {
            "GPU supports hardware mesh shaders".to_string()
        },
    });

    // 5. VRAM economy (enabled for <= 6 GB VRAM).
    let vram_economy = hw.vram_mb <= R::VRAM_6GB_MAX_MB;
    explanations.push(PresetExplanation {
        setting_pt: "Economia de VRAM".to_string(),
        setting_en: "VRAM economy".to_string(),
        value_pt: if vram_economy {
            "Ligada".to_string()
        } else {
            "Desligada".to_string()
        },
        value_en: if vram_economy {
            "On".to_string()
        } else {
            "Off".to_string()
        },
        reason_pt: if vram_economy {
            format!("sua placa tem {:.1} GB de VRAM (≤ 6 GB)", vram_gb)
        } else {
            format!("sua placa tem {:.1} GB de VRAM (> 6 GB)", vram_gb)
        },
        reason_en: if vram_economy {
            format!("your GPU has {:.1} GB VRAM (≤ 6 GB)", vram_gb)
        } else {
            format!("your GPU has {:.1} GB VRAM (> 6 GB)", vram_gb)
        },
    });

    // 6. RAM economy + `LARP_TITLE_MEMORY=title` (enabled for <= 12 GB RAM).
    let low_ram_mode = hw.total_ram_mb <= R::RAM_LOW_MAX_MB;
    explanations.push(PresetExplanation {
        setting_pt: "Economia de RAM".to_string(),
        setting_en: "RAM economy".to_string(),
        value_pt: if low_ram_mode {
            "Ligada (+ LARP_TITLE_MEMORY=title)".to_string()
        } else {
            "Desligada".to_string()
        },
        value_en: if low_ram_mode {
            "On (+ LARP_TITLE_MEMORY=title)".to_string()
        } else {
            "Off".to_string()
        },
        reason_pt: if low_ram_mode {
            format!("seu PC tem {:.1} GB de RAM (≤ 12 GB)", ram_gb)
        } else {
            format!("seu PC tem {:.1} GB de RAM (> 12 GB)", ram_gb)
        },
        reason_en: if low_ram_mode {
            format!("your PC has {:.1} GB RAM (≤ 12 GB)", ram_gb)
        } else {
            format!("your PC has {:.1} GB RAM (> 12 GB)", ram_gb)
        },
    });

    // 7. SSD read cache (`LARP_READ_CACHE_GB`) when the game is on an HDD.
    let (ssd_read_cache_gb, cache_reason_pt, cache_reason_en) = match game_disk {
        DiskKind::Hdd => {
            if cache_disk == DiskKind::Hdd {
                warnings.push(PresetWarning {
                    severity: WarningSeverity::Warning,
                    message_pt: "A pasta do jogo e a pasta de cache estão em HD mecânico. Instale o launcher/cache num SSD para reduzir travamentos.".to_string(),
                    message_en: "Both the game folder and cache folder are on mechanical HDDs. Place the launcher/cache on an SSD to reduce hitches.".to_string(),
                });
                (
                    0,
                    "a pasta de cache também está num HD — sem ganho em ativar cache".to_string(),
                    "the cache folder is also on an HDD — enabling read cache would not help".to_string(),
                )
            } else if let Some(free_mb) = hw.cache_free_mb {
                let free_gb_floor = free_mb / 1024;
                let available = free_gb_floor.saturating_sub(R::CACHE_RESERVE_GB);
                if available >= R::CACHE_READ_MIN_GB as u64 {
                    let gb = (available as u32).min(R::CACHE_READ_MAX_GB);
                    (
                        gb,
                        format!(
                            "jogo num HD; {:.1} GB livres no SSD de cache (deixando {} GB de folga)",
                            free_mb as f64 / 1024.0,
                            R::CACHE_RESERVE_GB
                        ),
                        format!(
                            "game is on HDD; {:.1} GB free on cache SSD (keeping {} GB headroom)",
                            free_mb as f64 / 1024.0,
                            R::CACHE_RESERVE_GB
                        ),
                    )
                } else {
                    warnings.push(PresetWarning {
                        severity: WarningSeverity::Warning,
                        message_pt: format!(
                            "Jogo no HD, mas o disco de cache tem apenas {:.1} GB livres — cache de leitura no SSD foi deixado desligado (precisa sobrar pelo menos {} GB livres).",
                            free_mb as f64 / 1024.0,
                            R::CACHE_RESERVE_GB + R::CACHE_READ_MIN_GB as u64
                        ),
                        message_en: format!(
                            "Game is on HDD, but the cache drive only has {:.1} GB free — SSD read cache was left off (needs at least {} GB free).",
                            free_mb as f64 / 1024.0,
                            R::CACHE_RESERVE_GB + R::CACHE_READ_MIN_GB as u64
                        ),
                    });
                    (
                        0,
                        format!(
                            "jogo num HD, mas faltou espaço livre no SSD ({:.1} GB livres; precisa deixar {} GB de folga)",
                            free_mb as f64 / 1024.0,
                            R::CACHE_RESERVE_GB
                        ),
                        format!(
                            "game is on HDD, but not enough free space on cache SSD ({:.1} GB free; must leave {} GB headroom)",
                            free_mb as f64 / 1024.0,
                            R::CACHE_RESERVE_GB
                        ),
                    )
                }
            } else {
                (
                    R::CACHE_READ_FALLBACK_GB,
                    "jogo num HD (espaço livre do SSD não detectado; usando 3 GB padrão)".to_string(),
                    "game is on HDD (cache free space unknown; using safe 3 GB default)".to_string(),
                )
            }
        }
        DiskKind::Ssd => (
            0,
            "o jogo já está num SSD".to_string(),
            "the game is already on an SSD".to_string(),
        ),
        DiskKind::Unknown => (
            0,
            "tipo de disco do jogo ainda não informado (ative se estiver num HD)".to_string(),
            "game drive type not selected yet (enable if the game is on an HDD)".to_string(),
        ),
    };
    explanations.push(PresetExplanation {
        setting_pt: "Cache de leitura no SSD".to_string(),
        setting_en: "SSD read cache".to_string(),
        value_pt: if ssd_read_cache_gb > 0 {
            format!("{} GB (LARP_READ_CACHE_GB={})", ssd_read_cache_gb, ssd_read_cache_gb)
        } else {
            "Desligado".to_string()
        },
        value_en: if ssd_read_cache_gb > 0 {
            format!("{} GB (LARP_READ_CACHE_GB={})", ssd_read_cache_gb, ssd_read_cache_gb)
        } else {
            "Off".to_string()
        },
        reason_pt: cache_reason_pt,
        reason_en: cache_reason_en,
    });

    // 8. Ambient light in shadows: sky light by default on every GPU. Tested on a GTX 1050 Ti
    // (ceu3, 2026-12-10): same FPS as `constant:0.6`, and the ground in shade is no longer black.
    let sky_light_offered = true;
    let _ = weak_gpu;
    explanations.push(PresetExplanation {
        setting_pt: "Luz na sombra".to_string(),
        setting_en: "Shadow ambient light".to_string(),
        value_pt: "Luz do céu (padrão)".to_string(),
        value_en: "Sky light (default)".to_string(),
        reason_pt: if sky_light_offered {
            "o chão na sombra aparece com cor e textura; na GTX 1050 Ti custou o mesmo fps que a luz fixa".to_string()
        } else {
            String::new()
        },
        reason_en: if sky_light_offered {
            "the ground in shade keeps its colour and texture; on a GTX 1050 Ti it cost the same FPS as the flat light".to_string()
        } else {
            String::new()
        },
    });

    // 9. CPU warnings (2 cores severe, <= 4 cores bottleneck warning).
    if hw.cpu_cores > 0 && hw.cpu_cores <= R::CPU_SEVERE_MAX_CORES {
        warnings.push(PresetWarning {
            severity: WarningSeverity::Error,
            message_pt: format!(
                "CPU com apenas {} núcleo(s) ({} threads): provavelmente não vai rodar bem — este jogo pesa muito no processador.",
                hw.cpu_cores, hw.cpu_threads
            ),
            message_en: format!(
                "CPU has only {} core(s) ({} threads): the game will likely not run well — this title is heavily CPU-bound.",
                hw.cpu_cores, hw.cpu_threads
            ),
        });
    } else if hw.cpu_cores > 0 && hw.cpu_cores <= R::CPU_WARN_MAX_CORES {
        warnings.push(PresetWarning {
            severity: WarningSeverity::Warning,
            message_pt: format!(
                "CPU com {} núcleos ({} threads): o processador limita o desempenho, mas a geração de quadros ajuda a disfarçar.",
                hw.cpu_cores, hw.cpu_threads
            ),
            message_en: format!(
                "CPU has {} cores ({} threads): the CPU will limit performance, though frame generation helps mask it.",
                hw.cpu_cores, hw.cpu_threads
            ),
        });
    }

    // 10. Free space < 10 GB on cache/install drive -> red warning.
    if let Some(free_mb) = hw.cache_free_mb {
        if free_mb < R::CACHE_FREE_WARN_GB * 1024 {
            warnings.push(PresetWarning {
                severity: WarningSeverity::Error,
                message_pt: format!(
                    "ESPAÇO LIVRE BAIXO no disco de cache: {:.1} GB livres (mínimo recomendado: {} GB). Shaders e pipelines ocupam vários GB.",
                    free_mb as f64 / 1024.0,
                    R::CACHE_FREE_WARN_GB
                ),
                message_en: format!(
                    "LOW FREE SPACE on cache drive: {:.1} GB free (recommended minimum: {} GB). Shaders and pipelines take several GB.",
                    free_mb as f64 / 1024.0,
                    R::CACHE_FREE_WARN_GB
                ),
            });
        }
    }

    // 11. AMD experimental notice (always attached for AMD hardware).
    if is_amd_experimental {
        warnings.push(PresetWarning {
            severity: WarningSeverity::Warning,
            message_pt: "AMD: modo experimental, não testado em placa AMD real.".to_string(),
            message_en: "AMD: experimental, untested on real AMD hardware.".to_string(),
        });
    }

    let preset = TailoredPreset {
        upscaler_mode,
        frame_gen,
        prefer_low_latency,
        texture_detail,
        max_tex_upgrades_per_frame,
        skip_far_shadows,
        vram_economy,
        low_ram_mode,
        ssd_read_cache_gb,
        sky_light: true,
        sky_light_offered,
        perf_overlay: true,
    };

    PresetRecommendation {
        profile,
        preset,
        fps_estimate,
        explanations,
        warnings,
        is_amd_experimental,
        is_weak_gpu: weak_gpu,
    }
}

/// Build recommended launch toggles for a detected profile and host specs.
#[cfg(test)]
pub fn default_options_for(
    profile: ProfileId,
    vram_mb: u64,
    total_ram_mb: u64,
    game_disk: DiskKind,
) -> LaunchOptions {
    let low_vram = vram_mb <= preset_rules::VRAM_6GB_MAX_MB
        || matches!(
            profile,
            ProfileId::Pascal4Gb | ProfileId::AmdPolarisExperimental
        );
    let low_ram = total_ram_mb <= preset_rules::RAM_LOW_MAX_MB;
    let needs_read_cache = matches!(game_disk, DiskKind::Hdd);

    LaunchOptions {
        sky_light: true,
        vram_economy: low_vram,
        ssd_read_cache: needs_read_cache,
        ssd_read_cache_gb: preset_rules::CACHE_READ_FALLBACK_GB,
        perf_overlay: true,
        low_ram_mode: low_ram,
        skip_far_shadows: Some(!matches!(profile, ProfileId::RtxOrRx6000)),
    }
}

/// Generate `data\<titleid>\settings.ini` from a tailored preset and FSR DLL availability.
pub fn generate_settings_ini_from_preset(
    profile: ProfileId,
    preset: &TailoredPreset,
    fsr_available: bool,
) -> String {
    let mut lines = Vec::with_capacity(14);
    lines.push(format!(
        "# Generated by larp-launcher for profile: {}",
        profile.id_str()
    ));
    lines.push("console = series-s".to_string());
    lines.push("upscaler = fsr".to_string());
    lines.push(format!("upscaler_mode = {}", preset.upscaler_mode.ini_value()));
    lines.push("upscaler_sharpening = 0".to_string());

    if fsr_available && preset.frame_gen != FrameGenMode::Off {
        lines.push(format!("frame_generation = {}", preset.frame_gen.ini_value()));
        lines.push("frame_generator = mvfg".to_string());
    } else {
        lines.push("frame_generation = off".to_string());
    }

    lines.push(format!("texture_detail = {}", preset.texture_detail.ini_value()));
    lines.push(format!(
        "max_tex_upgrades_per_frame = {}",
        preset.max_tex_upgrades_per_frame.clamp(10, 200)
    ));
    lines.push("texture_streaming_quality = high".to_string());
    lines.push("ped_max_texture_quality = high".to_string());
    if !matches!(profile, ProfileId::RtxOrRx6000) {
        lines.push("tree_quality = medium".to_string());
        lines.push("tree_tessellation_enabled = off".to_string());
    }
    lines.push("exposure = default".to_string());

    lines.join("\n") + "\n"
}

/// Generate `data\<titleid>\settings.ini` tailored to the selected profile and FSR availability.
#[cfg(test)]
pub fn generate_settings_ini(profile: ProfileId, vram_mb: u64, fsr_available: bool) -> String {
    let synthetic_hw = HardwareSummary {
        gpu_name: profile.id_str().to_string(),
        vram_mb,
        ..Default::default()
    };
    let rec = build_tailored_preset(&synthetic_hw, Some(profile), None, None, false);
    generate_settings_ini_from_preset(profile, &rec.preset, fsr_available)
}

/// Assemble the exact environment variable map for launching `larp.exe`.
///
/// Mirrors `reference-JOGAR-LARP-1050Ti.ps1` and `reference-README-PASCAL.md`.
pub fn build_launch_env(
    profile: ProfileId,
    options: &LaunchOptions,
    game_dir: &Path,
    install_dir: &Path,
    preload: bool,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();

    let cache_dir = install_dir.join("cache");
    let data_dir = install_dir.join("data");
    let shader_replace_dir = install_dir.join("shader-replace");

    env.insert(
        "LARP_GAME_DIR".to_string(),
        game_dir.to_string_lossy().into_owned(),
    );
    env.insert(
        "LARP_CACHE_DIR".to_string(),
        cache_dir.to_string_lossy().into_owned(),
    );
    env.insert(
        "LARP_DATA_DIR".to_string(),
        data_dir.to_string_lossy().into_owned(),
    );
    env.insert(
        "LARP_SHADER_REPLACE".to_string(),
        shader_replace_dir.to_string_lossy().into_owned(),
    );

    // Keep DirectStorage texture cache capped to 8 GB on the SSD.
    env.insert("LARP_DSTORAGE_CACHE_GB".to_string(), "8".to_string());

    // Ambient lighting without RT: either cheap sky-light estimate or constant floor.
    if options.sky_light {
        env.insert("LARP_AMBIENT_SKY".to_string(), "1.0".to_string());
        env.insert("LARP_AMBIENT_SCALE".to_string(), "2".to_string());
        env.insert("LARP_AMBIENT_AO_SAMPLES".to_string(), "4".to_string());
        env.insert("LARP_AMBIENT_EVERY".to_string(), "4".to_string());
        // The specular stand-in left white dots on skin and cloth at Ultra Performance (pont1, 2026-12-10).
        env.insert("LARP_AMBIENT_SPECULAR".to_string(), "0".to_string());
    } else {
        env.insert("LARP_AMBIENT".to_string(), "constant:0.6".to_string());
    }

    // Skip far shadow cascades on GPUs without mesh shaders (+~20% real fps).
    let skip_far = options
        .skip_far_shadows
        .unwrap_or(!matches!(profile, ProfileId::RtxOrRx6000));
    if skip_far {
        env.insert("LARP_SKIP_SHADOW_MESH".to_string(), "far".to_string());
    }

    // No-mesh GPU optimizations: mesh-as-VS + deferred PS-store batching.
    if !matches!(profile, ProfileId::RtxOrRx6000) {
        env.insert("LARP_MESH_VS".to_string(), "1".to_string());
        env.insert("LARP_MESH_EMU_DEFER_PS_STORES".to_string(), "1".to_string());
    }

    // Opt-in CPU & zero-hitch stability pack (tested safe across CPU/GPU setups).
    env.insert("LARP_CLZERO_PATCH".to_string(), "1".to_string());
    env.insert("LARP_PAGER_BACKOFF".to_string(), "1".to_string());
    env.insert("LARP_MT_DETILE".to_string(), "1".to_string());
    env.insert("LARP_HEAPFEED_SHARDS".to_string(), "1".to_string());
    env.insert("LARP_TEX_ARENA_SERIAL".to_string(), "1".to_string());
    env.insert("LARP_RESIDENCY_PRIORITY".to_string(), "0".to_string());
    env.insert("LARP_TEXTURE_AT_CACHE".to_string(), "1".to_string());
    env.insert("LARP_COPY_MEMO".to_string(), "1".to_string());
    env.insert("LARP_QUERY_POOL".to_string(), "1".to_string());
    env.insert("LARP_ASYNC_LOG".to_string(), "1".to_string());
    env.insert("LARP_DSTORAGE_URGENT".to_string(), "1".to_string());
    // Vodka v0.7.7 lean VRAM & CPU pack (auto-v16-vodka077-lean winner: -35% GPU wait, -65% pager hitches, -0.7 GB Commit).
    env.insert("LARP_GEOMETRY_TILE_HEAPS".to_string(), "1".to_string());
    env.insert("LARP_SPARSE_PRESSURE_UNMAP".to_string(), "1".to_string());
    env.insert("LARP_BIND_SPARE_TRIM".to_string(), "1".to_string());
    env.insert("LARP_PAGER_YIELD_TIER".to_string(), "1".to_string());
    env.insert("LARP_LAZY_SPARE_LIST".to_string(), "1".to_string());
    // v0.2.3 zero-preload CPU/GPU/Audio pack (auto-v18-v023-pack winner: +8.8% med / +12.5% p25 in 3500-5500 draws, -23% prep, -50% >=1s hitches).
    env.insert("LARP_SCOPED_CARD_BARRIERS".to_string(), "1".to_string());
    env.insert("LARP_DISABLE_ECOQOS".to_string(), "1".to_string());
    env.insert("LARP_MIPS_DEFER_SENT".to_string(), "1".to_string());
    env.insert("LARP_XMA_SIMD".to_string(), "1".to_string());
    env.insert("LARP_DSP_SIMD".to_string(), "1".to_string());
    env.insert("LARP_FSR_NATIVE_FULL".to_string(), "1".to_string());

    // Read cache v2 on SSD for games stored on slow mechanical HDDs.
    if options.ssd_read_cache {
        let gb = options.ssd_read_cache_gb.clamp(
            preset_rules::CACHE_READ_MIN_GB,
            preset_rules::CACHE_READ_MAX_GB,
        );
        env.insert("LARP_READ_CACHE_GB".to_string(), gb.to_string());
        env.insert("LARP_READ_CACHE_V2".to_string(), "1".to_string());
    }

    // Low-VRAM knobs (~600 MB VRAM savings on <= 6 GB cards) + 936p (no FSR4 crash) on 4 GB cards.
    if options.vram_economy {
        env.insert("LARP_MESH_EMU_COMPACT".to_string(), "0".to_string());
        env.insert("LARP_MESH_EMU_SLOTS".to_string(), "32".to_string());
        env.insert("LARP_MESH_EMU_MB".to_string(), "4".to_string());
        env.insert("LARP_CARD_HEAP_MB".to_string(), "16".to_string());
        env.insert("LARP_TEXHEAP_BLOCK_MB".to_string(), "16".to_string());
        env.insert("LARP_OWNED_SLAB_SLACK_MB".to_string(), "16".to_string());
        env.insert("LARP_SHADOW_CARD_MAX_MB".to_string(), "128".to_string());
        env.insert("LARP_KEPT_MIPS_MB".to_string(), "0".to_string());
        if matches!(profile, ProfileId::Pascal4Gb) {
            env.insert("LARP_RESOLUTION".to_string(), "1664x936".to_string());
        }
    }

    // Low-RAM knobs (for <= 12 GB PCs), including `LARP_TITLE_MEMORY=title`
    // (note: limits reported title memory on low-RAM PCs, does not fix game autosave failures).
    if options.low_ram_mode {
        env.insert("LARP_TITLE_MEMORY".to_string(), "title".to_string());
        env.insert("LARP_XMEM_LAZY_PHYSICAL".to_string(), "1".to_string());
        env.insert("LARP_PC_HEAP_MB".to_string(), "16".to_string());
        env.insert("LARP_SCRATCH_SPARE_MB".to_string(), "16".to_string());
        env.insert("LARP_SNAPSHOT_POOL_MB".to_string(), "8".to_string());
        env.insert("LARP_PIECES_UPLOAD_MB".to_string(), "8".to_string());
        env.insert("LARP_DSTORAGE_QUEUE_MB".to_string(), "32".to_string());
    }

    env.insert("LARP_LOG".to_string(), "info".to_string());

    if options.perf_overlay {
        env.insert("LARP_PERF_OVERLAY".to_string(), "1".to_string());
    }

    if preload {
        env.insert("LARP_PRELOAD".to_string(), "1".to_string());
    }

    env
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

/// Match a GPU model token on ASCII alphanumeric boundaries so `"550"` never matches `"5500"`.
fn contains_model_token(haystack_lower: &str, token: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let tlen = token.len();
    if tlen == 0 || tlen > bytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(token) {
        let idx = start + rel;
        let end = idx + tlen;
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn selects_pascal_4gb_for_gtx_1050_ti() {
        assert_eq!(
            recommend_profile("NVIDIA GeForce GTX 1050 Ti", 0x10DE, 4096),
            ProfileId::Pascal4Gb
        );
        assert_eq!(
            recommend_profile("NVIDIA GeForce GTX 1060 3GB", 0x10DE, 3072),
            ProfileId::Pascal4Gb
        );
    }

    #[test]
    fn selects_pascal_6gb_plus_for_1060_6gb_and_1080() {
        assert_eq!(
            recommend_profile("NVIDIA GeForce GTX 1060 6GB", 0x10DE, 6144),
            ProfileId::Pascal6GbPlus
        );
        assert_eq!(
            recommend_profile("NVIDIA GeForce GTX 1080", 0x10DE, 8192),
            ProfileId::Pascal6GbPlus
        );
    }

    #[test]
    fn selects_gtx16_for_turing_gtx() {
        assert_eq!(
            recommend_profile("NVIDIA GeForce GTX 1650", 0x10DE, 4096),
            ProfileId::Gtx16
        );
        assert_eq!(
            recommend_profile("NVIDIA GeForce GTX 1660 SUPER", 0x10DE, 6144),
            ProfileId::Gtx16
        );
    }

    #[test]
    fn selects_amd_experimental_and_modern_warnings() {
        assert_eq!(
            recommend_profile("Radeon RX 580 Series", 0x1002, 8192),
            ProfileId::AmdPolarisExperimental
        );
        assert_eq!(
            recommend_profile("AMD Radeon RX 5700 XT", 0x1002, 8192),
            ProfileId::AmdRdna1Experimental
        );
        assert_eq!(
            recommend_profile("NVIDIA GeForce RTX 3060", 0x10DE, 12288),
            ProfileId::RtxOrRx6000
        );
        assert_eq!(
            recommend_profile("AMD Radeon RX 6600 XT", 0x1002, 8192),
            ProfileId::RtxOrRx6000
        );
    }

    #[test]
    fn default_options_respect_hdd_and_ram() {
        let hdd_opts = default_options_for(ProfileId::Pascal4Gb, 4096, 8192, DiskKind::Hdd);
        assert!(hdd_opts.vram_economy);
        assert!(hdd_opts.low_ram_mode);
        assert!(hdd_opts.ssd_read_cache);

        let ssd_opts = default_options_for(ProfileId::Pascal6GbPlus, 8192, 16384, DiskKind::Ssd);
        assert!(!ssd_opts.vram_economy);
        assert!(!ssd_opts.low_ram_mode);
        assert!(!ssd_opts.ssd_read_cache);
    }

    #[test]
    fn generates_expected_settings_ini_with_and_without_fsr() {
        let ini_fsr = generate_settings_ini(ProfileId::Pascal4Gb, 4096, true);
        assert!(ini_fsr.contains("console = series-s"));
        assert!(ini_fsr.contains("upscaler = fsr"));
        assert!(ini_fsr.contains("upscaler_mode = ultra performance"));
        assert!(ini_fsr.contains("frame_generation = 4x"));
        assert!(ini_fsr.contains("frame_generator = mvfg"));
        assert!(ini_fsr.contains("texture_detail = 1 level down"));
        assert!(ini_fsr.contains("max_tex_upgrades_per_frame = 40"));

        let ini_no_fsr = generate_settings_ini(ProfileId::Pascal4Gb, 4096, false);
        assert!(ini_no_fsr.contains("frame_generation = off"));
        assert!(!ini_no_fsr.contains("frame_generator = mvfg"));
    }

    #[test]
    fn builds_launch_env_matching_reference_script() {
        let opts = LaunchOptions {
            sky_light: false,
            vram_economy: true,
            ssd_read_cache: true,
            ssd_read_cache_gb: 3,
            perf_overlay: true,
            low_ram_mode: true,
            skip_far_shadows: Some(true),
        };
        let game = PathBuf::from(r"D:\GTA6\GTA6");
        let install = PathBuf::from(r"C:\Users\Test\AppData\Local\LarpPascal");

        let env = build_launch_env(ProfileId::Pascal4Gb, &opts, &game, &install, false);
        assert_eq!(env.get("LARP_GAME_DIR").map(String::as_str), Some(r"D:\GTA6\GTA6"));
        assert_eq!(env.get("LARP_AMBIENT").map(String::as_str), Some("constant:0.6"));
        assert!(!env.contains_key("LARP_AMBIENT_SKY"));
        assert_eq!(env.get("LARP_SKIP_SHADOW_MESH").map(String::as_str), Some("far"));
        assert_eq!(env.get("LARP_TITLE_MEMORY").map(String::as_str), Some("title"));
        assert_eq!(env.get("LARP_READ_CACHE_GB").map(String::as_str), Some("3"));
        assert_eq!(env.get("LARP_READ_CACHE_V2").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_MESH_VS").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_MESH_EMU_DEFER_PS_STORES").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_RESOLUTION").map(String::as_str), Some("1664x936"));
        assert_eq!(env.get("LARP_CLZERO_PATCH").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_PAGER_BACKOFF").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_MT_DETILE").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_HEAPFEED_SHARDS").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_TEX_ARENA_SERIAL").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_RESIDENCY_PRIORITY").map(String::as_str), Some("0"));
        assert_eq!(env.get("LARP_TEXTURE_AT_CACHE").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_COPY_MEMO").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_QUERY_POOL").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_ASYNC_LOG").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_DSTORAGE_URGENT").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_GEOMETRY_TILE_HEAPS").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_SPARSE_PRESSURE_UNMAP").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_BIND_SPARE_TRIM").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_PAGER_YIELD_TIER").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_LAZY_SPARE_LIST").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_SCOPED_CARD_BARRIERS").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_DISABLE_ECOQOS").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_MIPS_DEFER_SENT").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_XMA_SIMD").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_DSP_SIMD").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_FSR_NATIVE_FULL").map(String::as_str), Some("1"));
        assert!(!env.contains_key("LARP_COPY_SLAB_REUSE"));
        assert!(!env.contains_key("LARP_COALESCE_MIXED_BARRIERS"));
        assert!(!env.contains_key("LARP_PACK_COPIES"));
        assert_eq!(env.get("LARP_MESH_EMU_COMPACT").map(String::as_str), Some("0"));
        assert_eq!(env.get("LARP_XMEM_LAZY_PHYSICAL").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_PERF_OVERLAY").map(String::as_str), Some("1"));
        assert!(!env.contains_key("LARP_PRELOAD"));

        // Verify sky light mode, no low-RAM flags, and preload flag.
        let sky_opts = LaunchOptions {
            sky_light: true,
            vram_economy: false,
            ssd_read_cache: false,
            ssd_read_cache_gb: 3,
            perf_overlay: false,
            low_ram_mode: false,
            skip_far_shadows: Some(true),
        };
        let sky_env = build_launch_env(ProfileId::Pascal6GbPlus, &sky_opts, &game, &install, true);
        assert!(!sky_env.contains_key("LARP_AMBIENT"));
        assert_eq!(sky_env.get("LARP_AMBIENT_SKY").map(String::as_str), Some("1.0"));
        assert_eq!(sky_env.get("LARP_AMBIENT_SCALE").map(String::as_str), Some("2"));
        assert_eq!(sky_env.get("LARP_AMBIENT_AO_SAMPLES").map(String::as_str), Some("4"));
        assert_eq!(sky_env.get("LARP_AMBIENT_EVERY").map(String::as_str), Some("4"));
        assert!(!sky_env.contains_key("LARP_MESH_EMU_COMPACT"));
        assert!(!sky_env.contains_key("LARP_TITLE_MEMORY"));
        assert!(!sky_env.contains_key("LARP_XMEM_LAZY_PHYSICAL"));
        assert!(!sky_env.contains_key("LARP_READ_CACHE_GB"));
        assert!(!sky_env.contains_key("LARP_READ_CACHE_V2"));
        assert!(!sky_env.contains_key("LARP_RESOLUTION"));
        assert_eq!(sky_env.get("LARP_MESH_VS").map(String::as_str), Some("1"));
        assert!(!sky_env.contains_key("LARP_PERF_OVERLAY"));
        assert_eq!(sky_env.get("LARP_PRELOAD").map(String::as_str), Some("1"));
    }

    #[test]
    fn tailored_preset_gtx_1050_ti_4gb_8gb_ram_hdd() {
        let hw = HardwareSummary {
            gpu_name: "NVIDIA GeForce GTX 1050 Ti".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vendor_id: 0x10DE,
            vram_mb: 4096,
            total_ram_mb: 8192,
            game_disk: DiskKind::Hdd,
            cpu_name: "Intel(R) Core(TM) i5-7400 CPU @ 3.00GHz".to_string(),
            cpu_cores: 4,
            cpu_threads: 4,
            cache_disk: DiskKind::Ssd,
            cache_free_mb: Some(50 * 1024),
            monitor_resolution: Some((1920, 1080)),
        };

        let rec = build_tailored_preset(&hw, None, None, None, false);
        assert_eq!(rec.profile, ProfileId::Pascal4Gb);
        assert!(rec.is_weak_gpu);
        assert!(!rec.is_amd_experimental);
        assert_eq!(rec.preset.upscaler_mode, UpscalerMode::UltraPerformance);
        assert_eq!(rec.preset.frame_gen, FrameGenMode::X4);
        assert_eq!(rec.preset.texture_detail, TextureDetail::OneLevelDown);
        assert_eq!(rec.preset.max_tex_upgrades_per_frame, 40);
        assert!(rec.preset.skip_far_shadows);
        assert!(rec.preset.vram_economy);
        assert!(rec.preset.low_ram_mode);
        assert_eq!(rec.preset.ssd_read_cache_gb, 8);
        assert!(rec.preset.sky_light); // sky light is the default since ceu3 (2026-12-10)
        assert!(rec.preset.sky_light_offered);
        // 4-core CPU produces a bottleneck warning.
        assert!(rec.warnings.iter().any(|w| w.severity == WarningSeverity::Warning));

        let env = build_launch_env(
            rec.profile,
            &rec.preset.to_launch_options(),
            Path::new(r"D:\GTA6"),
            Path::new(r"C:\LarpPascal"),
            false,
        );
        assert_eq!(env.get("LARP_READ_CACHE_GB").map(String::as_str), Some("8"));
        assert_eq!(env.get("LARP_READ_CACHE_V2").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_MESH_VS").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_MESH_EMU_DEFER_PS_STORES").map(String::as_str), Some("1"));
        assert_eq!(env.get("LARP_RESOLUTION").map(String::as_str), Some("1664x936"));
        assert_eq!(env.get("LARP_SKIP_SHADOW_MESH").map(String::as_str), Some("far"));
        assert_eq!(env.get("LARP_TITLE_MEMORY").map(String::as_str), Some("title"));
        assert_eq!(env.get("LARP_AMBIENT"), None);
        assert_eq!(env.get("LARP_AMBIENT_SKY").map(String::as_str), Some("1.0"));

        // Preferring lower latency caps 4x down to 2x.
        let low_lat = build_tailored_preset(&hw, None, None, None, true);
        assert_eq!(low_lat.preset.frame_gen, FrameGenMode::X2);
    }

    #[test]
    fn tailored_preset_gtx_1660_6gb_16gb_ram_ssd() {
        let hw = HardwareSummary {
            gpu_name: "NVIDIA GeForce GTX 1660".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vendor_id: 0x10DE,
            vram_mb: 6144,
            total_ram_mb: 16384,
            game_disk: DiskKind::Ssd,
            cpu_name: "AMD Ryzen 5 3600 6-Core Processor".to_string(),
            cpu_cores: 6,
            cpu_threads: 12,
            cache_disk: DiskKind::Ssd,
            cache_free_mb: Some(80 * 1024),
            monitor_resolution: Some((1920, 1080)),
        };

        let rec = build_tailored_preset(&hw, None, None, None, false);
        assert_eq!(rec.profile, ProfileId::Gtx16);
        assert!(!rec.is_weak_gpu);
        assert!(!rec.is_amd_experimental);
        assert_eq!(rec.preset.upscaler_mode, UpscalerMode::Performance);
        assert_eq!(rec.preset.frame_gen, FrameGenMode::X2);
        assert_eq!(rec.preset.texture_detail, TextureDetail::OneLevelDown);
        assert!(rec.preset.skip_far_shadows);
        assert!(rec.preset.vram_economy);
        assert!(!rec.preset.low_ram_mode);
        assert_eq!(rec.preset.ssd_read_cache_gb, 0);
        assert!(rec.preset.sky_light);
        assert!(rec.preset.sky_light_offered);
        assert!(rec.warnings.is_empty());

        let env = build_launch_env(
            rec.profile,
            &rec.preset.to_launch_options(),
            Path::new(r"C:\GTA6"),
            Path::new(r"C:\LarpPascal"),
            false,
        );
        assert_eq!(env.get("LARP_SKIP_SHADOW_MESH").map(String::as_str), Some("far"));
        assert_eq!(env.get("LARP_MESH_EMU_COMPACT").map(String::as_str), Some("0"));
        assert!(!env.contains_key("LARP_XMEM_LAZY_PHYSICAL"));
        assert!(!env.contains_key("LARP_TITLE_MEMORY"));
        assert!(!env.contains_key("LARP_READ_CACHE_GB"));
    }

    #[test]
    fn tailored_preset_rx_560_2gb_8gb_ram_hdd() {
        let hw = HardwareSummary {
            gpu_name: "Radeon RX 560 Series".to_string(),
            gpu_vendor: GpuVendor::Amd,
            vendor_id: 0x1002,
            vram_mb: 2048,
            total_ram_mb: 8192,
            game_disk: DiskKind::Hdd,
            cpu_name: "Intel(R) Core(TM) i3-6100 CPU @ 3.70GHz".to_string(),
            cpu_cores: 2,
            cpu_threads: 4,
            cache_disk: DiskKind::Ssd,
            cache_free_mb: Some(10 * 1024),
            monitor_resolution: Some((1366, 768)),
        };

        let rec = build_tailored_preset(&hw, None, None, None, false);
        assert_eq!(rec.profile, ProfileId::AmdPolarisExperimental);
        assert!(rec.is_weak_gpu);
        assert!(rec.is_amd_experimental);
        assert_eq!(rec.preset.upscaler_mode, UpscalerMode::UltraPerformance);
        assert_eq!(rec.preset.frame_gen, FrameGenMode::X4);
        assert_eq!(rec.preset.texture_detail, TextureDetail::TwoLevelsDown);
        assert!(rec.preset.skip_far_shadows);
        assert!(rec.preset.vram_economy);
        assert!(rec.preset.low_ram_mode);
        // 10 GB free - 6 GB reserve = 4 GB cache.
        assert_eq!(rec.preset.ssd_read_cache_gb, 4);
        assert!(rec.preset.sky_light_offered);
        // 2-core CPU produces a severe error warning, plus AMD experimental warning.
        assert!(rec.warnings.iter().any(|w| w.severity == WarningSeverity::Error));

        let ini = generate_settings_ini_from_preset(rec.profile, &rec.preset, true);
        assert!(ini.contains("upscaler_mode = ultra performance"));
        assert!(ini.contains("frame_generation = 4x"));
        assert!(ini.contains("texture_detail = 2 levels down"));
        assert!(ini.contains("tree_quality = medium"));
        assert!(ini.contains("tree_tessellation_enabled = off"));
    }

    #[test]
    fn tailored_preset_rtx_3060_12gb_16gb_ram_ssd() {
        let hw = HardwareSummary {
            gpu_name: "NVIDIA GeForce RTX 3060".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vendor_id: 0x10DE,
            vram_mb: 12288,
            total_ram_mb: 16384,
            game_disk: DiskKind::Ssd,
            cpu_name: "AMD Ryzen 7 5800X 8-Core Processor".to_string(),
            cpu_cores: 8,
            cpu_threads: 16,
            cache_disk: DiskKind::Ssd,
            cache_free_mb: Some(120 * 1024),
            monitor_resolution: Some((2560, 1440)),
        };

        let rec = build_tailored_preset(&hw, None, None, None, false);
        assert_eq!(rec.profile, ProfileId::RtxOrRx6000);
        assert!(!rec.is_weak_gpu);
        assert!(!rec.is_amd_experimental);
        assert_eq!(rec.preset.upscaler_mode, UpscalerMode::Balanced);
        assert_eq!(rec.preset.frame_gen, FrameGenMode::Off);
        assert_eq!(rec.preset.texture_detail, TextureDetail::Default);
        assert!(!rec.preset.skip_far_shadows);
        assert!(!rec.preset.vram_economy);
        assert!(!rec.preset.low_ram_mode);
        assert_eq!(rec.preset.ssd_read_cache_gb, 0);
        assert!(rec.preset.sky_light_offered);
        assert!(rec.warnings.is_empty());

        let ini = generate_settings_ini_from_preset(rec.profile, &rec.preset, true);
        assert!(ini.contains("upscaler_mode = balanced"));
        assert!(ini.contains("frame_generation = off"));
        assert!(ini.contains("texture_detail = default"));
        assert!(!ini.contains("tree_quality = medium"));

        let env = build_launch_env(
            rec.profile,
            &rec.preset.to_launch_options(),
            Path::new(r"C:\GTA6"),
            Path::new(r"C:\LarpPascal"),
            false,
        );
        assert!(!env.contains_key("LARP_SKIP_SHADOW_MESH"));
        assert!(!env.contains_key("LARP_MESH_VS"));
        assert!(!env.contains_key("LARP_MESH_EMU_DEFER_PS_STORES"));
        assert!(!env.contains_key("LARP_RESOLUTION"));
        assert!(!env.contains_key("LARP_MESH_EMU_COMPACT"));
        assert!(!env.contains_key("LARP_XMEM_LAZY_PHYSICAL"));
        assert!(!env.contains_key("LARP_TITLE_MEMORY"));
    }

    #[test]
    fn tailored_preset_disables_ssd_cache_and_warns_when_disk_space_is_low() {
        let hw = HardwareSummary {
            gpu_name: "NVIDIA GeForce GTX 1050 Ti".to_string(),
            gpu_vendor: GpuVendor::Nvidia,
            vendor_id: 0x10DE,
            vram_mb: 4096,
            total_ram_mb: 8192,
            game_disk: DiskKind::Hdd,
            cpu_name: "Intel(R) Core(TM) i5-10400F".to_string(),
            cpu_cores: 6,
            cpu_threads: 12,
            cache_disk: DiskKind::Ssd,
            cache_free_mb: Some(6 * 1024 + 512), // 6.5 GB free (< 7 GB and < 10 GB)
            monitor_resolution: Some((1920, 1080)),
        };

        let rec = build_tailored_preset(&hw, None, None, None, false);
        assert_eq!(rec.preset.ssd_read_cache_gb, 0);
        assert!(rec
            .warnings
            .iter()
            .any(|w| w.severity == WarningSeverity::Error && w.message_pt.contains("ESPAÇO LIVRE")));
    }

    #[test]
    fn model_token_matching_avoids_substring_false_positives() {
        // RX 5500 XT must NOT match weak GPU token "550".
        assert!(!is_weak_gpu("AMD Radeon RX 5500 XT", 0x1002, 8192));
        assert!(!is_weak_gpu("AMD Radeon RX 5600 XT", 0x1002, 6144));
        assert!(is_weak_gpu("Radeon RX 550", 0x1002, 4096));
        assert!(is_weak_gpu("Radeon RX 560 Series", 0x1002, 4096));
        assert!(is_weak_gpu("NVIDIA GeForce GTX 1650", 0x10DE, 4096));
        assert!(!is_weak_gpu("NVIDIA GeForce GTX 1660", 0x10DE, 6144));
    }
}
