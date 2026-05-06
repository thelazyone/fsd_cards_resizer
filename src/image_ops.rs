use image::{imageops::FilterType, DynamicImage, RgbaImage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMode {
    /// Uniform scale to fit inside target, then pad with edge bleed to exact size.
    BleedPad,
    /// Uniform scale to cover target, then center crop to exact size.
    CenterCrop,
}

/// Pad `img` to `out_w`×`out_h` by extending edge rows/columns, centered.
///
/// Uses row-level copies (memcpy) instead of per-pixel iteration for better throughput.
pub fn pad_with_edge_bleed(img: &RgbaImage, out_w: u32, out_h: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    debug_assert!(out_w >= w && out_h >= h);
    let off_x = (out_w - w) / 2;
    let off_y = (out_h - h) / 2;
    let mut out = RgbaImage::new(out_w, out_h);

    // 4 bytes per RGBA pixel
    let stride_out = out_w as usize * 4;
    let stride_in = w as usize * 4;
    let raw_out = out.as_mut();
    let raw_in = img.as_raw();

    for y in 0..out_h {
        // Which source row to read from (clamped to [0, h-1])
        let src_y = (y as i64 - off_y as i64).clamp(0, h as i64 - 1) as usize;
        let src_row = &raw_in[src_y * stride_in..(src_y + 1) * stride_in];
        let dst_row = &mut raw_out[y as usize * stride_out..(y as usize + 1) * stride_out];

        // Left bleed: fill [0, off_x) with the leftmost pixel of src_row
        let left_px = &src_row[..4];
        for dx in 0..off_x as usize {
            dst_row[dx * 4..dx * 4 + 4].copy_from_slice(left_px);
        }

        // Centre: bulk copy the actual source row
        let dst_start = off_x as usize * 4;
        dst_row[dst_start..dst_start + stride_in].copy_from_slice(src_row);

        // Right bleed: fill [off_x + w, out_w) with the rightmost pixel of src_row
        let right_px_start = (w as usize - 1) * 4;
        let right_px = src_row[right_px_start..right_px_start + 4].to_owned();
        let bleed_start = (off_x as usize + w as usize) * 4;
        for dx in 0..(out_w as usize - off_x as usize - w as usize) {
            dst_row[bleed_start + dx * 4..bleed_start + dx * 4 + 4]
                .copy_from_slice(&right_px);
        }
    }
    out
}

fn rgba_image(img: &DynamicImage) -> RgbaImage {
    img.to_rgba8()
}

/// Resize to exact `target_w`×`target_h` using `mode`.
///
/// `filter` is used for internal scaling ([`FilterType::Triangle`] is much faster than Lanczos for previews).
pub fn resize_to_exact(
    src: &DynamicImage,
    target_w: u32,
    target_h: u32,
    mode: ResizeMode,
    filter: FilterType,
) -> RgbaImage {
    let src = rgba_image(src);
    let (sw, sh) = src.dimensions();
    if sw == 0 || sh == 0 {
        return RgbaImage::new(target_w.max(1), target_h.max(1));
    }

    let tw = target_w.max(1);
    let th = target_h.max(1);

    match mode {
        ResizeMode::BleedPad => {
            let scale = (tw as f64 / sw as f64).min(th as f64 / sh as f64);
            let nw = ((sw as f64) * scale).round().max(1.0) as u32;
            let nh = ((sh as f64) * scale).round().max(1.0) as u32;
            let scaled = if nw == sw && nh == sh {
                src
            } else {
                image::imageops::resize(&src, nw, nh, filter)
            };
            pad_with_edge_bleed(&scaled, tw, th)
        }
        ResizeMode::CenterCrop => {
            let scale = (tw as f64 / sw as f64).max(th as f64 / sh as f64);
            let nw = ((sw as f64) * scale).round().max(1.0) as u32;
            let nh = ((sh as f64) * scale).round().max(1.0) as u32;
            let scaled = if nw == sw && nh == sh {
                src
            } else {
                image::imageops::resize(&src, nw, nh, filter)
            };
            let (cw, ch) = scaled.dimensions();
            let x0 = cw.saturating_sub(tw) / 2;
            let y0 = ch.saturating_sub(th) / 2;
            image::imageops::crop_imm(&scaled, x0, y0, tw.min(cw), th.min(ch)).to_image()
        }
    }
}

/// Convenience: crop to aspect ratio `tw:th` (max inscribed crop), then scale to `target_w`×`target_h` with bleed pad.
pub fn crop_ratio_then_bleed_pad(
    src: &DynamicImage,
    ratio_w: f64,
    ratio_h: f64,
    target_w: u32,
    target_h: u32,
    filter: FilterType,
) -> RgbaImage {
    let src_rgba = rgba_image(src);
    let (sw, sh) = src_rgba.dimensions();
    if sw == 0 || sh == 0 || ratio_w <= 0.0 || ratio_h <= 0.0 {
        return resize_to_exact(src, target_w, target_h, ResizeMode::BleedPad, filter);
    }
    let src_ar = sw as f64 / sh as f64;
    let target_ar = ratio_w / ratio_h;
    let (cw, ch, x0, y0) = if src_ar > target_ar {
        let ch = sh;
        let cw = (ch as f64 * target_ar).round() as u32;
        let x0 = (sw - cw) / 2;
        (cw, ch, x0, 0u32)
    } else {
        let cw = sw;
        let ch = (cw as f64 / target_ar).round() as u32;
        let y0 = (sh - ch) / 2;
        (cw, ch, 0u32, y0)
    };
    let cropped = image::imageops::crop_imm(&src_rgba, x0, y0, cw.min(sw), ch.min(sh)).to_image();
    let cropped_dyn = DynamicImage::ImageRgba8(cropped);
    resize_to_exact(
        &cropped_dyn,
        target_w,
        target_h,
        ResizeMode::BleedPad,
        filter,
    )
}

/// Crop to aspect ratio then center-crop output size (cover).
pub fn crop_ratio_then_center_crop(
    src: &DynamicImage,
    ratio_w: f64,
    ratio_h: f64,
    target_w: u32,
    target_h: u32,
    filter: FilterType,
) -> RgbaImage {
    let src_rgba = rgba_image(src);
    let (sw, sh) = src_rgba.dimensions();
    if sw == 0 || sh == 0 || ratio_w <= 0.0 || ratio_h <= 0.0 {
        return resize_to_exact(
            src,
            target_w,
            target_h,
            ResizeMode::CenterCrop,
            filter,
        );
    }
    let src_ar = sw as f64 / sh as f64;
    let target_ar = ratio_w / ratio_h;
    let (cw, ch, x0, y0) = if src_ar > target_ar {
        let ch = sh;
        let cw = (ch as f64 * target_ar).round() as u32;
        let x0 = (sw - cw) / 2;
        (cw, ch, x0, 0u32)
    } else {
        let cw = sw;
        let ch = (cw as f64 / target_ar).round() as u32;
        let y0 = (sh - ch) / 2;
        (cw, ch, 0u32, y0)
    };
    let cropped = image::imageops::crop_imm(&src_rgba, x0, y0, cw.min(sw), ch.min(sh)).to_image();
    let cropped_dyn = DynamicImage::ImageRgba8(cropped);
    resize_to_exact(
        &cropped_dyn,
        target_w,
        target_h,
        ResizeMode::CenterCrop,
        filter,
    )
}

pub fn load_jpeg_path(path: &std::path::Path) -> image::ImageResult<DynamicImage> {
    image::open(path)
}
