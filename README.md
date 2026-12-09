# LARP Pascal Launcher

Installer and launcher (Rust + egui) for [larp-pascal-gtx1050ti](https://github.com/paulotoddy234-coder/larp-pascal-gtx1050ti): GPUs without mesh shaders (GTX 10 / GTX 16; AMD Polaris / RDNA1 experimental).

- Detects GPU, VRAM, RAM, CPU, disk type and free space, and builds a preset for the PC (each setting with the reason).
- Downloads `larp.exe` and `shader-replace.zip` from this repo's latest Release and checks them against `SHA256SUMS.txt`; gets the DirectX 12 Agility SDK 1.620.2 from NuGet and FSR 3.1 from AMD's FidelityFX SDK release.
- Shader pre-load, Play button, and a "Problems" page that zips the logs.
- Never copies or downloads game files: you need your own copy of the game.
- No game art is included. A background image can be chosen locally in Settings.

Build: `cargo build --release` (Windows, Rust 1.98). License: GPL-3.0-or-later.
