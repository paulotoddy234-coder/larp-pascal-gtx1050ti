// Entry point for larp-launcher (GPL-3.0-or-later).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod install;
mod logs;
mod profiles;
mod run;
mod system;
mod ui;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LARP Pascal Launcher")
            .with_inner_size([1040.0, 720.0])
            .with_min_inner_size([860.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "LARP Pascal Launcher",
        native_options,
        Box::new(|cc| Ok(Box::new(ui::LarpLauncherApp::new(cc)))),
    )
}
