use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::fs::File;
use std::io::BufWriter;

use egui::{Align2, ColorImage, TextureHandle, TextureOptions, Vec2};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::DynamicImage;
use image::ImageEncoder;

use crate::image_ops::{
    crop_ratio_then_bleed_pad, crop_ratio_then_center_crop, load_jpeg_path, pad_with_edge_bleed,
    resize_to_exact, ResizeMode,
};
use crate::units::{mm_to_px, px_to_mm, DPI};

fn list_jpegs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .map(|x| {
                    let l = x.to_ascii_lowercase();
                    l == "jpg" || l == "jpeg"
                })
                .unwrap_or(false)
        })
        .collect();
    v.sort();
    v
}

fn save_jpeg(path: &Path, img: &image::RgbaImage, quality: u8) -> Result<(), String> {
    let (w, h) = img.dimensions();
    let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut wtr = BufWriter::new(file);
    let enc = JpegEncoder::new_with_quality(&mut wtr, quality);
    enc.write_image(rgb.as_raw(), w, h, image::ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn texture_from_rgba(ctx: &egui::Context, label: &str, img: &image::RgbaImage) -> TextureHandle {
    let (w, h) = img.dimensions();
    let rgba = img.as_raw().clone();
    let color = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
    ctx.load_texture(label, color, TextureOptions::LINEAR)
}

fn load_arrow_texture(ctx: &egui::Context) -> Option<TextureHandle> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.push(PathBuf::from("assets/arrow.png"));
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/arrow.png"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("assets").join("arrow.png"));
        }
    }
    for p in candidates {
        if let Ok(img) = image::open(&p) {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            let color = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
            return Some(ctx.load_texture("arrow_ui", color, TextureOptions::LINEAR));
        }
    }
    None
}

/// Decoded + downscaled source image, cached between preview requests for the same file.
/// Wrapped in Arc so it can be shared cheaply with the worker thread.
struct CachedSourceImage {
    source_w: u32,
    source_h: u32,
    /// Scale factor applied to bring the source under PREVIEW_MAX_SOURCE_EDGE.
    preview_scale: f64,
    image: image::RgbaImage,
}

#[derive(Clone)]
struct PreviewSnapshot {
    path: PathBuf,
    tw: u32,
    th: u32,
    use_aspect: bool,
    ratio_w_in: String,
    ratio_h_in: String,
    mode: ResizeMode,
    /// Extra bleed pixels to add on every side (full-resolution value; worker scales it down).
    extra_bleed_px: u32,
    /// Pre-decoded downscaled source for this path, if available.
    cached_source: Option<Arc<CachedSourceImage>>,
}

struct PreviewOk {
    /// The (possibly freshly decoded) downscaled source image.
    source: Arc<CachedSourceImage>,
    /// True when the worker had to decode from disk; false on a cache hit.
    source_is_new: bool,
    path: PathBuf,
    after: image::RgbaImage,
    out_w_px: u32,
    out_h_px: u32,
    label: String,
}

struct PreviewEnvelope {
    rid: u64,
    result: Result<PreviewOk, String>,
}

fn parse_f64(s: &str, label: &str) -> Result<f64, String> {
    s.trim()
        .parse::<f64>()
        .map_err(|_| format!("Invalid {label}"))
}

fn parse_u32(s: &str, label: &str) -> Result<u32, String> {
    s.trim()
        .parse::<u32>()
        .map_err(|_| format!("Invalid {label}"))
}

fn process_dynamic_opts(
    src: &image::DynamicImage,
    tw: u32,
    th: u32,
    use_aspect: bool,
    ratio_w_in: &str,
    ratio_h_in: &str,
    mode: ResizeMode,
    filter: FilterType,
) -> Result<image::RgbaImage, String> {
    if use_aspect {
        let rw = parse_f64(ratio_w_in, "ratio width")?;
        let rh = parse_f64(ratio_h_in, "ratio height")?;
        if rw <= 0.0 || rh <= 0.0 {
            return Err("Aspect ratio parts must be positive.".into());
        }
        Ok(match mode {
            ResizeMode::BleedPad => {
                crop_ratio_then_bleed_pad(src, rw, rh, tw, th, filter)
            }
            ResizeMode::CenterCrop => {
                crop_ratio_then_center_crop(src, rw, rh, tw, th, filter)
            }
        })
    } else {
        Ok(resize_to_exact(src, tw, th, mode, filter))
    }
}

/// Preview uses a downscaled working image so interaction stays fast; export is still full resolution.
const PREVIEW_MAX_SOURCE_EDGE: u32 = 1400;

fn preview_worker_job(snap: PreviewSnapshot) -> Result<PreviewOk, String> {
    let filter_preview = FilterType::Triangle;

    // Fast path: reuse cached decoded+downscaled image and skip disk I/O entirely.
    // Slow path: decode JPEG from disk and build the cache entry.
    let (source, tw_work, th_work, source_is_new) =
        if let Some(cached) = snap.cached_source {
            let twp = (f64::from(snap.tw) * cached.preview_scale).round().max(1.0) as u32;
            let thp = (f64::from(snap.th) * cached.preview_scale).round().max(1.0) as u32;
            (cached, twp, thp, false)
        } else {
            let img = load_jpeg_path(&snap.path).map_err(|e| e.to_string())?;
            let sw = img.width();
            let sh = img.height();
            let max_edge = sw.max(sh);
            let preview_scale = if max_edge > PREVIEW_MAX_SOURCE_EDGE {
                PREVIEW_MAX_SOURCE_EDGE as f64 / f64::from(max_edge)
            } else {
                1.0
            };
            let twp = (f64::from(snap.tw) * preview_scale).round().max(1.0) as u32;
            let thp = (f64::from(snap.th) * preview_scale).round().max(1.0) as u32;
            let small = if preview_scale < 1.0 - f64::EPSILON {
                let rgba = img.to_rgba8();
                let nw = (sw as f64 * preview_scale).round().max(1.0) as u32;
                let nh = (sh as f64 * preview_scale).round().max(1.0) as u32;
                image::imageops::resize(&rgba, nw, nh, filter_preview)
            } else {
                img.to_rgba8()
            };
            let arc = Arc::new(CachedSourceImage {
                source_w: sw,
                source_h: sh,
                preview_scale,
                image: small,
            });
            (arc, twp, thp, true)
        };

    // Scale extra bleed down to match the working (downscaled) image.
    let bleed_work = (snap.extra_bleed_px as f64 * source.preview_scale).round() as u32;
    let (content_w, content_h) = if bleed_work > 0 {
        (
            tw_work.saturating_sub(2 * bleed_work).max(1),
            th_work.saturating_sub(2 * bleed_work).max(1),
        )
    } else {
        (tw_work, th_work)
    };

    let work_dyn = DynamicImage::ImageRgba8(source.image.clone());
    let content = process_dynamic_opts(
        &work_dyn,
        content_w,
        content_h,
        snap.use_aspect,
        &snap.ratio_w_in,
        &snap.ratio_h_in,
        snap.mode,
        filter_preview,
    )?;
    let after = if bleed_work > 0 {
        pad_with_edge_bleed(&content, tw_work, th_work)
    } else {
        content
    };

    let label = snap
        .path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(PreviewOk {
        source,
        source_is_new,
        path: snap.path,
        after,
        out_w_px: snap.tw,
        out_h_px: snap.th,
        label,
    })
}

/// Scale `inner` to fit inside `limit` while keeping aspect ratio.
fn fit_rect(inner: Vec2, limit: Vec2) -> Vec2 {
    if inner.x <= 0.0 || inner.y <= 0.0 || limit.x <= 0.0 || limit.y <= 0.0 {
        return Vec2::ZERO;
    }
    let s = (limit.x / inner.x).min(limit.y / inner.y);
    Vec2::new(inner.x * s, inner.y * s)
}

fn show_texture_preserve_aspect_centered(
    ui: &mut egui::Ui,
    tex: &TextureHandle,
    max_size: Vec2,
) {
    let [iw, ih] = tex.size();
    let inner = Vec2::new(iw as f32, ih as f32);
    let sz = fit_rect(inner, max_size);
    ui.horizontal(|ui| {
        ui.add_space(((max_size.x - sz.x).max(0.0)) * 0.5);
        if sz.x > 0.0 && sz.y > 0.0 {
            ui.image((tex.id(), sz));
        }
    });
}

fn placeholder_card(ui: &mut egui::Ui, max_size: Vec2) {
    let (rect, _response) = ui.allocate_exact_size(max_size, egui::Sense::hover());
    let r = 6.0;
    let stroke = ui.visuals().widgets.noninteractive.bg_stroke;
    ui.painter().rect_filled(rect, r, ui.visuals().extreme_bg_color);
    ui.painter().rect_stroke(rect, r, stroke);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        "—",
        egui::FontId::proportional(26.0),
        ui.visuals().weak_text_color(),
    );
}

pub struct CardResizerApp {
    folder: Option<PathBuf>,
    files: Vec<PathBuf>,
    preview_index: usize,

    target_w_mm_in: String,
    target_h_mm_in: String,
    use_aspect: bool,
    ratio_w_in: String,
    ratio_h_in: String,

    mode: ResizeMode,
    extra_bleed_mm_in: String,
    jpeg_quality_in: String,

    before_tex: Option<TextureHandle>,
    after_tex: Option<TextureHandle>,
    arrow_tex: Option<TextureHandle>,

    /// Monotonic: bump whenever preview inputs change.
    latest_preview_req: u64,
    last_spawned_preview_req: u64,
    last_applied_preview_req: u64,

    preview_tx: Sender<PreviewEnvelope>,
    preview_rx: Receiver<PreviewEnvelope>,

    cached_source_wh: Option<(u32, u32)>,
    /// Decoded + downscaled image for the last successfully previewed path.
    cached_preview_source: Option<(PathBuf, Arc<CachedSourceImage>)>,

    status: String,
}

impl CardResizerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let (preview_tx, preview_rx) = mpsc::channel();
        let arrow_tex = load_arrow_texture(&cc.egui_ctx);
        Self {
            folder: None,
            files: Vec::new(),
            preview_index: 0,
            // ~186.27 mm × 254 mm ≈ 2200×3000 px @ 300 DPI
            target_w_mm_in: "186.27".into(),
            target_h_mm_in: "254".into(),
            use_aspect: false,
            ratio_w_in: "63".into(),
            ratio_h_in: "88".into(),
            mode: ResizeMode::BleedPad,
            extra_bleed_mm_in: "0".into(),
            jpeg_quality_in: "92".into(),
            before_tex: None,
            after_tex: None,
            arrow_tex,
            latest_preview_req: 0,
            last_spawned_preview_req: 0,
            last_applied_preview_req: 0,
            preview_tx,
            preview_rx,
            cached_source_wh: None,
            cached_preview_source: None,
            status: format!("Output is computed at {DPI} DPI (mm → px). Choose a folder of JPGs."),
        }
    }

    fn request_preview_refresh(&mut self) {
        self.latest_preview_req = self.latest_preview_req.wrapping_add(1);
    }

    fn parsed_target_px(&self) -> Result<(u32, u32), String> {
        let w_mm = parse_f64(&self.target_w_mm_in, "width (mm)")?;
        let h_mm = parse_f64(&self.target_h_mm_in, "height (mm)")?;
        if w_mm <= 0.0 || h_mm <= 0.0 {
            return Err("Width and height in mm must be positive.".into());
        }
        Ok((mm_to_px(w_mm), mm_to_px(h_mm)))
    }

    /// Returns extra bleed in pixels (0 if field is empty or zero).
    fn parsed_extra_bleed_px(&self) -> u32 {
        parse_f64(&self.extra_bleed_mm_in, "")
            .ok()
            .filter(|&v| v > 0.0)
            .map(|v| mm_to_px(v))
            .unwrap_or(0)
    }

    fn preview_busy(&self) -> bool {
        self.last_applied_preview_req != self.latest_preview_req
            && self.last_spawned_preview_req == self.latest_preview_req
    }

    fn poll_preview_results(&mut self, ctx: &egui::Context) {
        let mut best: Option<PreviewEnvelope> = None;
        while let Ok(msg) = self.preview_rx.try_recv() {
            if best.as_ref().map(|b| b.rid).unwrap_or(0) <= msg.rid {
                best = Some(msg);
            }
        }

        let Some(env) = best else { return };

        if env.rid != self.latest_preview_req {
            return;
        }

        match env.result {
            Ok(data) => {
                // Only re-upload the before texture when the source file actually changed.
                if data.source_is_new || self.before_tex.is_none() {
                    self.cached_preview_source =
                        Some((data.path.clone(), data.source.clone()));
                    self.before_tex =
                        Some(texture_from_rgba(ctx, "before", &data.source.image));
                }
                self.after_tex = Some(texture_from_rgba(ctx, "after", &data.after));
                self.cached_source_wh =
                    Some((data.source.source_w, data.source.source_h));
                let mm_w = parse_f64(&self.target_w_mm_in, "").unwrap_or(0.0);
                let mm_h = parse_f64(&self.target_h_mm_in, "").unwrap_or(0.0);
                self.status = format!(
                    "Preview: {} — {:.2}×{:.2} mm ({}×{} px) → {}×{} px @ {DPI} DPI",
                    data.label,
                    mm_w,
                    mm_h,
                    data.source.source_w,
                    data.source.source_h,
                    data.out_w_px,
                    data.out_h_px,
                );
                self.last_applied_preview_req = env.rid;
            }
            Err(e) => {
                self.before_tex = None;
                self.after_tex = None;
                self.status = e;
                self.last_applied_preview_req = env.rid;
            }
        }
    }

    fn maybe_spawn_preview_worker(&mut self) {
        if self.folder.is_none() || self.files.is_empty() {
            if self.last_spawned_preview_req != self.latest_preview_req {
                self.before_tex = None;
                self.after_tex = None;
                self.cached_source_wh = None;
                self.last_spawned_preview_req = self.latest_preview_req;
                self.last_applied_preview_req = self.latest_preview_req;
            }
            return;
        }

        if self.last_spawned_preview_req == self.latest_preview_req {
            return;
        }

        let Ok((tw, th)) = self.parsed_target_px() else {
            self.before_tex = None;
            self.after_tex = None;
            self.last_spawned_preview_req = self.latest_preview_req;
            self.last_applied_preview_req = self.latest_preview_req;
            return;
        };

        let idx = self.preview_index.min(self.files.len().saturating_sub(1));
        let path = self.files[idx].clone();

        // Reuse already-decoded image when only settings changed, not the file.
        let cached_source = self
            .cached_preview_source
            .as_ref()
            .filter(|(p, _)| p == &path)
            .map(|(_, arc)| arc.clone());

        let snap = PreviewSnapshot {
            path,
            tw,
            th,
            use_aspect: self.use_aspect,
            ratio_w_in: self.ratio_w_in.clone(),
            ratio_h_in: self.ratio_h_in.clone(),
            mode: self.mode,
            extra_bleed_px: self.parsed_extra_bleed_px(),
            cached_source,
        };

        let rid = self.latest_preview_req;
        self.last_spawned_preview_req = rid;

        let tx = self.preview_tx.clone();
        std::thread::spawn(move || {
            let result = preview_worker_job(snap);
            let _ = tx.send(PreviewEnvelope { rid, result });
        });
    }

    fn process_dynamic_for_export(
        &self,
        src: &image::DynamicImage,
        tw: u32,
        th: u32,
        extra_bleed_px: u32,
    ) -> Result<image::RgbaImage, String> {
        if extra_bleed_px > 0 {
            let cw = tw.saturating_sub(2 * extra_bleed_px).max(1);
            let ch = th.saturating_sub(2 * extra_bleed_px).max(1);
            let content = process_dynamic_opts(
                src,
                cw,
                ch,
                self.use_aspect,
                &self.ratio_w_in,
                &self.ratio_h_in,
                self.mode,
                FilterType::Lanczos3,
            )?;
            Ok(pad_with_edge_bleed(&content, tw, th))
        } else {
            process_dynamic_opts(
                src,
                tw,
                th,
                self.use_aspect,
                &self.ratio_w_in,
                &self.ratio_h_in,
                self.mode,
                FilterType::Lanczos3,
            )
        }
    }

    fn export_all(&mut self) -> Result<(), String> {
        let folder = self.folder.clone().ok_or("No folder open.")?;
        if self.files.is_empty() {
            return Err("No JPEG files in folder.".into());
        }
        let (tw, th) = self.parsed_target_px()?;
        let extra_bleed_px = self.parsed_extra_bleed_px();
        let quality = parse_u32(&self.jpeg_quality_in, "JPEG quality")?;
        if !(1..=100).contains(&quality) {
            return Err("JPEG quality must be 1–100.".into());
        }
        let q = quality as u8;

        let out = rfd::FileDialog::new()
            .set_title("Select output folder")
            .set_directory(&folder)
            .pick_folder()
            .ok_or("Export cancelled.")?;
        let mut ok = 0usize;
        for p in &self.files {
            let img = load_jpeg_path(p).map_err(|e| e.to_string())?;
            let processed = self.process_dynamic_for_export(&img, tw, th, extra_bleed_px)?;
            let name = p
                .file_name()
                .ok_or("Bad file name")?
                .to_string_lossy()
                .into_owned();
            let dest = out.join(name);
            save_jpeg(&dest, &processed, q)?;
            ok += 1;
        }
        let mm_w = parse_f64(&self.target_w_mm_in, "width (mm)")?;
        let mm_h = parse_f64(&self.target_h_mm_in, "height (mm)")?;
        self.status = format!(
            "Exported {ok} JPEG(s) to {} — {:.2}×{:.2} mm ({}×{} px @ {DPI} DPI).",
            out.display(),
            mm_w,
            mm_h,
            tw,
            th
        );
        Ok(())
    }
}

impl eframe::App for CardResizerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_preview_results(ctx);
        self.maybe_spawn_preview_worker();

        if self.preview_busy() {
            ctx.request_repaint();
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Open folder…").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.folder = Some(dir.clone());
                        self.files = list_jpegs(&dir);
                        self.preview_index = 0;
                        self.cached_source_wh = None;
                        self.status = format!(
                            "Found {} JPEG file(s) in {}.",
                            self.files.len(),
                            dir.display()
                        );
                        self.request_preview_refresh();
                    }
                }
                if let Some(ref f) = self.folder {
                    ui.label(f.display().to_string());
                }
                ui.separator();
                ui.label(format!("JPEGs: {}", self.files.len()));
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.columns(2, |cols| {
                cols[0].group(|ui| {
                    ui.heading("Source");
                    if !self.files.is_empty() {
                        let max = self.files.len() - 1;
                        ui.horizontal(|ui| {
                            ui.label("Preview image #");
                            let mut idx = self.preview_index;
                            if ui
                                .add(egui::DragValue::new(&mut idx).range(0..=max))
                                .changed()
                            {
                                self.preview_index = idx;
                                self.cached_source_wh = None;
                                self.request_preview_refresh();
                            }
                        });
                    }
                    if let Some((w, h)) = self.cached_source_wh {
                        let dw = px_to_mm(w);
                        let dh = px_to_mm(h);
                        ui.label(format!(
                            "Current: {:.2}×{:.2} mm ({w}×{h} px @ {DPI} DPI)",
                            dw, dh
                        ));
                    } else if self.preview_busy() {
                        ui.label("Current: …");
                    } else {
                        ui.label("Current: —");
                    }
                });

                cols[1].group(|ui| {
                    ui.heading("Output");
                    ui.label(format!(
                        "Fixed {DPI} DPI — card size in millimeters (total, including bleeds)."
                    ));
                    ui.horizontal(|ui| {
                        ui.label("Width (mm)");
                        if ui.text_edit_singleline(&mut self.target_w_mm_in).changed() {
                            self.request_preview_refresh();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Height (mm)");
                        if ui.text_edit_singleline(&mut self.target_h_mm_in).changed() {
                            self.request_preview_refresh();
                        }
                    });
                    match self.parsed_target_px() {
                        Ok((pw, ph)) => {
                            ui.label(format!("→ {pw}×{ph} px (rounded @ {DPI} DPI)"));
                        }
                        Err(e) => {
                            ui.colored_label(egui::Color32::RED, e);
                        }
                    }

                    ui.checkbox(&mut self.use_aspect, "Crop to aspect ratio first");
                    if self.use_aspect {
                        ui.horizontal(|ui| {
                            ui.label("Ratio W");
                            if ui.text_edit_singleline(&mut self.ratio_w_in).changed() {
                                self.request_preview_refresh();
                            }
                            ui.label("H");
                            if ui.text_edit_singleline(&mut self.ratio_h_in).changed() {
                                self.request_preview_refresh();
                            }
                        });
                        ui.small(
                            "Crops source to this width:height (center), then applies resize mode.",
                        );
                    }

                    ui.separator();
                    ui.label("Resize mode");
                    ui.horizontal(|ui| {
                        if ui
                            .radio_value(&mut self.mode, ResizeMode::BleedPad, "Bleed pad (fit)")
                            .clicked()
                        {
                            self.request_preview_refresh();
                        }
                        if ui
                            .radio_value(
                                &mut self.mode,
                                ResizeMode::CenterCrop,
                                "Center crop (cover)",
                            )
                            .clicked()
                        {
                            self.request_preview_refresh();
                        }
                    });
                    ui.small(
                        "Bleed: uniform scale to fit, then extend edge pixels. Crop: scale to cover, then trim center.",
                    );

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Extra bleed (mm each side)");
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut self.extra_bleed_mm_in)
                                    .desired_width(48.0),
                            )
                            .changed()
                        {
                            self.request_preview_refresh();
                        }
                    });
                    ui.small(
                        "Image is scaled down so this margin of edge-extended pixels surrounds it on all four sides. Output size is unchanged.",
                    );

                    if self.parsed_extra_bleed_px() > 0 {
                        if let Ok((tw, th)) = self.parsed_target_px() {
                            let b = self.parsed_extra_bleed_px();
                            let cw = tw.saturating_sub(2 * b);
                            let ch = th.saturating_sub(2 * b);
                            let bm = parse_f64(&self.extra_bleed_mm_in, "").unwrap_or(0.0);
                            ui.small(format!(
                                "Content area: {}×{} px ({:.2}×{:.2} mm) · bleed: {:.2} mm = {} px per side",
                                cw, ch,
                                cw as f64 * 25.4 / DPI,
                                ch as f64 * 25.4 / DPI,
                                bm, b,
                            ));
                        }
                    }

                    ui.horizontal(|ui| {
                        ui.label("JPEG quality (export)");
                        if ui.text_edit_singleline(&mut self.jpeg_quality_in).changed() {}
                    });

                    ui.separator();
                    if ui.button("Export all to folder…").clicked() {
                        match self.export_all() {
                            Ok(()) => {}
                            Err(e) => self.status = e,
                        }
                    }
                });
            });

            ui.separator();
            ui.label(&self.status);

            ui.separator();
            ui.heading("Preview");
            ui.weak("Fast on-screen preview (downscaled); export stays full size with Lanczos scaling.");
            let full_w = ui.available_width();
            let preview_max_h = (ctx.screen_rect().height() * 0.58).clamp(420.0, 920.0);
            let arrow_w = 56.0f32;
            let spacing = 24.0f32;
            let both_images = self.before_tex.is_some() && self.after_tex.is_some();
            let arrow_reserve = if both_images {
                arrow_w + spacing
            } else {
                0.0
            };
            let cell_max_w = ((full_w - arrow_reserve - spacing) * 0.5).max(120.0);
            let max_card = Vec2::new(cell_max_w, preview_max_h);

            ui.vertical(|ui| {
                ui.with_layout(egui::Layout::top_down(egui::Align::Center), |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = spacing;

                        // Before
                        ui.vertical(|ui| {
                            ui.label("Before");
                            ui.add_space(4.0);
                            if let Some(ref t) = self.before_tex {
                                show_texture_preserve_aspect_centered(ui, t, max_card);
                            } else {
                                placeholder_card(ui, max_card);
                            }
                        });

                        // Arrow only when both previews are ready
                        if both_images {
                            ui.vertical(|ui| {
                                ui.add_space(preview_max_h * 0.38);
                                if let Some(ref arrow) = self.arrow_tex {
                                    let [aw, ah] = arrow.size();
                                    let inner = Vec2::new(aw as f32, ah as f32);
                                    let sz = fit_rect(inner, Vec2::new(arrow_w, preview_max_h * 0.22));
                                    if sz.x > 0.0 && sz.y > 0.0 {
                                        ui.image((arrow.id(), sz));
                                    }
                                }
                            });
                        }

                        // After
                        ui.vertical(|ui| {
                            ui.label("After");
                            ui.add_space(4.0);
                            if let Some(ref t) = self.after_tex {
                                show_texture_preserve_aspect_centered(ui, t, max_card);
                            } else {
                                placeholder_card(ui, max_card);
                            }
                        });
                    });
                });
            });
        });
    }
}
