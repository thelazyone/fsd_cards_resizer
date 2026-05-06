mod app;
mod image_ops;
mod units;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 880.0])
            .with_title("FSD Card Resizer"),
        ..Default::default()
    };
    eframe::run_native(
        "FSD Card Resizer",
        options,
        Box::new(|cc| Ok(Box::new(app::CardResizerApp::new(cc)))),
    )
}
