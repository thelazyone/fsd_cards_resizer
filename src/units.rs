//! Print units at fixed 300 DPI (pixels per inch).

pub const DPI: f64 = 300.0;

/// Convert millimeters to pixel count at 300 DPI (rounds to nearest integer, minimum 1).
pub fn mm_to_px(mm: f64) -> u32 {
    let px = (mm / 25.4) * DPI;
    px.round().max(1.0) as u32
}

/// Pixels back to millimeters (for display).
#[allow(dead_code)]
pub fn px_to_mm(px: u32) -> f64 {
    (px as f64) * 25.4 / DPI
}
