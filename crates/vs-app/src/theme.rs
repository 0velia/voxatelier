//! Look and feel, modelled on VoiceStudio's dark studio theme, plus small
//! custom widgets (avatars, cards, primary button, waveform player).

use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Pos2, Rect, RichText, Sense,
    Shadow, Stroke, TextStyle, Vec2,
};

// VoiceStudio dark palette
pub const CANVAS: Color32 = Color32::from_rgb(0x17, 0x18, 0x1d);
pub const SIDEBAR: Color32 = Color32::from_rgb(0x11, 0x12, 0x17);
pub const RAIL: Color32 = Color32::from_rgb(0x0d, 0x0e, 0x12);
pub const CARD: Color32 = Color32::from_rgb(0x22, 0x24, 0x2b);
pub const RAISED: Color32 = Color32::from_rgb(0x2a, 0x2d, 0x36);
pub const INPUT: Color32 = Color32::from_rgb(0x12, 0x13, 0x17);
pub const BORDER: Color32 = Color32::from_rgb(0x2e, 0x30, 0x38);
pub const TEXT: Color32 = Color32::from_rgb(0xf2, 0xf2, 0xf4);
pub const MUTED: Color32 = Color32::from_rgb(0x9b, 0x9e, 0xab);
pub const FAINT: Color32 = Color32::from_rgb(0x6b, 0x6e, 0x7a);
pub const ACCENT: Color32 = Color32::from_rgb(0x3d, 0x6e, 0xf5);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(0x55, 0x82, 0xff);
pub const ACCENT_SOFT: Color32 = Color32::from_rgb(0x1f, 0x2a, 0x4d);
pub const BRAND_A: Color32 = Color32::from_rgb(0x5b, 0x8c, 0xff);
pub const BRAND_B: Color32 = Color32::from_rgb(0x3d, 0xdc, 0x97);
pub const OK: Color32 = Color32::from_rgb(0x4c, 0xc3, 0x8a);
pub const WARN: Color32 = Color32::from_rgb(0xf0, 0x9a, 0x4a);
pub const ERR: Color32 = Color32::from_rgb(0xef, 0x5f, 0x6b);

pub const SEMIBOLD: &str = "inter-semibold";

pub fn install(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "inter".into(),
        Arc::new(FontData::from_static(include_bytes!("../assets/Inter-Regular.ttf"))),
    );
    fonts.font_data.insert(
        SEMIBOLD.into(),
        Arc::new(FontData::from_static(include_bytes!("../assets/Inter-SemiBold.ttf"))),
    );
    // Inter first, egui's defaults (symbols, emoji) as fallbacks
    fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "inter".into());
    let mut semi = vec![SEMIBOLD.to_string()];
    semi.extend(fonts.families[&FontFamily::Proportional].iter().skip(1).cloned());
    fonts.families.insert(FontFamily::Name(SEMIBOLD.into()), semi);
    ctx.set_fonts(fonts);

    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Small, FontId::proportional(12.0)),
            (TextStyle::Body, FontId::proportional(14.5)),
            (TextStyle::Button, FontId::proportional(14.5)),
            (TextStyle::Heading, FontId::new(19.0, FontFamily::Name(SEMIBOLD.into()))),
            (TextStyle::Monospace, FontId::monospace(13.0)),
        ]
        .into();
        let s = &mut style.spacing;
        s.item_spacing = Vec2::new(10.0, 8.0);
        s.button_padding = Vec2::new(12.0, 6.0);
        s.interact_size = Vec2::new(40.0, 30.0);
        s.combo_width = 200.0;
        s.slider_width = 180.0;
        s.menu_margin = Margin::same(8);

        let v = &mut style.visuals;
        v.dark_mode = true;
        v.panel_fill = CANVAS;
        v.window_fill = CARD;
        v.window_stroke = Stroke::new(1.0, BORDER);
        v.window_corner_radius = CornerRadius::same(12);
        v.menu_corner_radius = CornerRadius::same(10);
        v.window_shadow = Shadow { offset: [0, 8], blur: 24, spread: 0, color: Color32::from_black_alpha(120) };
        v.popup_shadow = v.window_shadow;
        v.extreme_bg_color = INPUT;
        v.faint_bg_color = CARD;
        v.text_edit_bg_color = Some(INPUT);
        v.override_text_color = None;
        v.hyperlink_color = ACCENT_HOVER;
        v.selection.bg_fill = Color32::from_rgb(0x2c, 0x4a, 0xa8);
        v.selection.stroke = Stroke::new(1.0, TEXT);
        v.slider_trailing_fill = true;
        v.indent_has_left_vline = false;

        let r = CornerRadius::same(8);
        let w = &mut v.widgets;
        w.noninteractive.bg_fill = CARD;
        w.noninteractive.weak_bg_fill = CARD;
        w.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
        w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
        w.noninteractive.corner_radius = r;
        w.inactive.bg_fill = RAISED;
        w.inactive.weak_bg_fill = RAISED;
        w.inactive.bg_stroke = Stroke::NONE;
        w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
        w.inactive.corner_radius = r;
        w.hovered.bg_fill = Color32::from_rgb(0x34, 0x37, 0x42);
        w.hovered.weak_bg_fill = Color32::from_rgb(0x34, 0x37, 0x42);
        w.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(0x44, 0x48, 0x55));
        w.hovered.fg_stroke = Stroke::new(1.0, TEXT);
        w.hovered.corner_radius = r;
        w.active.bg_fill = Color32::from_rgb(0x3a, 0x3e, 0x4b);
        w.active.weak_bg_fill = Color32::from_rgb(0x3a, 0x3e, 0x4b);
        w.active.bg_stroke = Stroke::new(1.0, ACCENT);
        w.active.fg_stroke = Stroke::new(1.0, TEXT);
        w.active.corner_radius = r;
        w.open.bg_fill = RAISED;
        w.open.weak_bg_fill = RAISED;
        w.open.bg_stroke = Stroke::new(1.0, ACCENT);
        w.open.fg_stroke = Stroke::new(1.0, TEXT);
        w.open.corner_radius = r;
    });
}

pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(SEMIBOLD.into()))
}

/// Section title in a panel.
pub fn title(text: &str) -> RichText {
    RichText::new(text).font(semibold(15.0)).color(TEXT)
}

pub fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(MUTED)
}

pub fn faint(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(FAINT).size(12.5)
}

/// Rounded card container.
pub fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(16))
}

/// A voice's picture in a circle, or its initials when it has none.
pub fn avatar(ui: &mut egui::Ui, name: &str, size: f32, selected: bool, picture: Option<&egui::TextureHandle>) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    let ring = Stroke::new(if selected { 1.5 } else { 1.0 }, if selected { ACCENT } else { BORDER });
    if let Some(tex) = picture {
        egui::Image::from_texture(tex)
            .corner_radius(CornerRadius::same((size / 2.0).min(127.0) as u8))
            .paint_at(ui, rect);
        ui.painter().circle_stroke(rect.center(), size / 2.0 - 0.5, ring);
        return resp;
    }
    let p = ui.painter();
    p.circle_filled(rect.center(), size / 2.0, if selected { ACCENT_SOFT } else { RAISED });
    p.circle_stroke(rect.center(), size / 2.0 - 0.5, ring);
    let initials: String = name
        .split_whitespace()
        .filter_map(|w| w.chars().next())
        .take(2)
        .collect::<String>()
        .to_uppercase();
    let initials = if initials.is_empty() { "?".to_string() } else { initials };
    p.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        initials,
        semibold(size * 0.36),
        if selected { ACCENT_HOVER } else { MUTED },
    );
    resp
}

/// The app's mark: a V made of sound bars, as in tools/make_icon.py.
pub fn logo(ui: &mut egui::Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let p = ui.painter();
    let halves = [0.13, 0.20, 0.27, 0.34, 0.27, 0.20, 0.13];
    let bar = size * 0.1;
    for (i, h) in halves.iter().enumerate() {
        let t = i as f32 / (halves.len() - 1) as f32;
        let across = t * 2.0 - 1.0;
        let x = rect.center().x + across * (size - bar) / 2.0;
        let y = rect.center().y + size * (0.36 * (1.0 - across.abs()) - 0.285);
        let r = egui::Rect::from_center_size(Pos2::new(x, y), Vec2::new(bar, size * h * 2.0));
        p.rect_filled(r, bar / 2.0, lerp_color(BRAND_A, BRAND_B, t));
    }
}

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

/// Big blue call-to-action button.
pub fn primary_button(ui: &mut egui::Ui, label: &str, hint: Option<&str>, enabled: bool) -> egui::Response {
    let font = semibold(15.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let hint_galley = hint.map(|h| ui.painter().layout_no_wrap(h.to_string(), FontId::proportional(12.0), Color32::WHITE));
    let hint_w = hint_galley.as_ref().map_or(0.0, |g| g.size().x + 20.0);
    let size = Vec2::new(galley.size().x + 64.0 + hint_w, 44.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let fill = if !enabled {
        Color32::from_rgb(0x2a, 0x36, 0x5e)
    } else if resp.hovered() {
        ACCENT_HOVER
    } else {
        ACCENT
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(10), fill);
    // play triangle
    let c = Pos2::new(rect.left() + 26.0, rect.center().y);
    let tri = vec![c + Vec2::new(-5.0, -7.0), c + Vec2::new(-5.0, 7.0), c + Vec2::new(7.0, 0.0)];
    let txt_col = if enabled { Color32::WHITE } else { Color32::from_white_alpha(120) };
    p.add(egui::Shape::convex_polygon(tri, txt_col, Stroke::NONE));
    p.text(Pos2::new(rect.left() + 42.0, rect.center().y), egui::Align2::LEFT_CENTER, label, font, txt_col);
    if let Some(g) = hint_galley {
        let hr = Rect::from_min_size(
            Pos2::new(rect.right() - g.size().x - 22.0, rect.center().y - 11.0),
            Vec2::new(g.size().x + 12.0, 22.0),
        );
        p.rect_filled(hr, CornerRadius::same(5), Color32::from_white_alpha(28));
        p.galley(Pos2::new(hr.left() + 6.0, hr.center().y - g.size().y / 2.0), g, txt_col);
    }
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// Red record button: a dot to start, a square to stop.
pub fn record_button(ui: &mut egui::Ui, label: &str, stop: bool, enabled: bool) -> egui::Response {
    let font = semibold(15.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), Color32::WHITE);
    let size = Vec2::new(galley.size().x + 64.0, 44.0);
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let fill = if !enabled {
        Color32::from_rgb(0x5a, 0x2e, 0x33)
    } else if resp.hovered() {
        Color32::from_rgb(0xf0, 0x5a, 0x5a)
    } else {
        Color32::from_rgb(0xdc, 0x41, 0x46)
    };
    let txt_col = if enabled { Color32::WHITE } else { Color32::from_white_alpha(120) };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(10), fill);
    let c = Pos2::new(rect.left() + 26.0, rect.center().y);
    if stop {
        p.rect_filled(Rect::from_center_size(c, Vec2::splat(12.0)), CornerRadius::same(2), txt_col);
    } else {
        p.circle_filled(c, 6.5, txt_col);
    }
    p.text(Pos2::new(rect.left() + 42.0, rect.center().y), egui::Align2::LEFT_CENTER, label, font, txt_col);
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    }
}

/// Precomputed peaks of an audio clip for drawing.
#[derive(Clone)]
pub struct Waveform {
    peaks: Vec<f32>,
    pub seconds: f32,
}

impl Waveform {
    pub fn new(samples: &[f32], rate: u32) -> Self {
        const BARS: usize = 120;
        let n = samples.len().max(1);
        let per = n.div_ceil(BARS).max(1);
        let mut peaks: Vec<f32> =
            samples.chunks(per).map(|c| c.iter().fold(0f32, |m, v| m.max(v.abs()))).collect();
        let max = peaks.iter().cloned().fold(1e-6f32, f32::max);
        peaks.iter_mut().for_each(|p| *p = (*p / max).sqrt());
        Self { peaks, seconds: samples.len() as f32 / rate.max(1) as f32 }
    }
}

fn fmt_time(s: f32) -> String {
    let s = s.max(0.0) as u32;
    format!("{}:{:02}", s / 60, s % 60)
}

/// Play button + waveform + time, like VoiceStudio's sample player.
/// `position` is the playback position in seconds when this clip is playing.
/// Returns true when the play/stop button was clicked.
pub fn waveform_player(ui: &mut egui::Ui, wave: &Waveform, position: Option<f32>) -> bool {
    waveform_player_sel(ui, wave, position, None)
}

/// Like [`waveform_player`], dimming everything outside `selection` (seconds).
pub fn waveform_player_sel(ui: &mut egui::Ui, wave: &Waveform, position: Option<f32>, selection: Option<(f32, f32)>) -> bool {
    let mut clicked = false;
    egui::Frame::new()
        .fill(INPUT)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                // round play/stop button
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(34.0), Sense::click());
                let p = ui.painter();
                let fill = if resp.hovered() { ACCENT_HOVER } else { ACCENT };
                p.circle_filled(rect.center(), 17.0, fill);
                let c = rect.center();
                if position.is_some() {
                    p.rect_filled(Rect::from_center_size(c, Vec2::splat(10.0)), CornerRadius::same(2), Color32::WHITE);
                } else {
                    let tri = vec![c + Vec2::new(-4.0, -6.5), c + Vec2::new(-4.0, 6.5), c + Vec2::new(7.0, 0.0)];
                    p.add(egui::Shape::convex_polygon(tri, Color32::WHITE, Stroke::NONE));
                }
                if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    clicked = true;
                }
                // bars
                let time_w = 96.0;
                let w = (ui.available_width() - time_w).max(60.0);
                let (wr, _) = ui.allocate_exact_size(Vec2::new(w, 36.0), Sense::hover());
                let p = ui.painter();
                let n = wave.peaks.len().max(1);
                let step = wr.width() / n as f32;
                let frac = position.map(|t| (t / wave.seconds.max(1e-3)).clamp(0.0, 1.0));
                for (i, pk) in wave.peaks.iter().enumerate() {
                    let x = wr.left() + (i as f32 + 0.5) * step;
                    let h = (pk * wr.height() * 0.9).max(1.5);
                    let played = frac.is_some_and(|f| (i as f32 / n as f32) < f);
                    let t_bar = (i as f32 + 0.5) / n as f32 * wave.seconds;
                    let outside = selection.is_some_and(|(a, b)| t_bar < a || t_bar > b);
                    let col = if outside {
                        Color32::from_rgb(0x3a, 0x3c, 0x45)
                    } else if played {
                        ACCENT_HOVER
                    } else {
                        Color32::from_rgb(0x8a, 0x8d, 0x99)
                    };
                    p.line_segment(
                        [Pos2::new(x, wr.center().y - h / 2.0), Pos2::new(x, wr.center().y + h / 2.0)],
                        Stroke::new((step * 0.55).max(1.0), col),
                    );
                }
                if let Some(f) = frac {
                    let x = wr.left() + f * wr.width();
                    p.line_segment([Pos2::new(x, wr.top()), Pos2::new(x, wr.bottom())], Stroke::new(1.5, ACCENT_HOVER));
                }
                let t = format!("{} / {}", fmt_time(position.unwrap_or(0.0)), fmt_time(wave.seconds));
                ui.label(RichText::new(t).monospace().color(MUTED));
            });
        });
    clicked
}

/// A selectable row in a sidebar list.
pub fn list_row(ui: &mut egui::Ui, selected: bool, add: impl FnOnce(&mut egui::Ui)) -> egui::Response {
    let fill = if selected { Color32::from_rgb(0x1b, 0x22, 0x38) } else { Color32::TRANSPARENT };
    let stroke = if selected { Stroke::new(1.0, Color32::from_rgb(0x33, 0x4c, 0x99)) } else { Stroke::NONE };
    let inner = egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(add);
        });
    let resp = ui.interact(inner.response.rect, inner.response.id.with("row"), Sense::click());
    if resp.hovered() && !selected {
        ui.painter().rect_stroke(
            inner.response.rect,
            CornerRadius::same(10),
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Icon button on the navigation rail.
pub fn rail_button(ui: &mut egui::Ui, icon: &str, selected: bool, tip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(44.0, 44.0), Sense::click());
    let p = ui.painter();
    if selected {
        p.rect_filled(rect, CornerRadius::same(10), Color32::from_rgb(0x1f, 0x22, 0x2c));
    } else if resp.hovered() {
        p.rect_filled(rect, CornerRadius::same(10), Color32::from_rgb(0x18, 0x1a, 0x22));
    }
    let col = if selected { BRAND_A } else if resp.hovered() { TEXT } else { FAINT };
    p.text(rect.center(), egui::Align2::CENTER_CENTER, icon, FontId::proportional(20.0), col);
    resp.on_hover_text(tip).on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A wide rounded bar slider like VoiceStudio's: label on the left, value on
/// the right, the filled part shows the setting. Drag or click to set,
/// double-click to reset to `default`.
pub fn pill_slider(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    step: f32,
    show: impl Fn(f32) -> String,
) -> egui::Response {
    let w = ui.available_width();
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(w, 38.0), Sense::click_and_drag());
    let (lo, hi) = (*range.start(), *range.end());
    let before = *value;
    if resp.double_clicked() {
        *value = default;
    } else if let Some(p) = resp.interact_pointer_pos().filter(|_| resp.dragged() || resp.clicked()) {
        let f = ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        let mut v = lo + f * (hi - lo);
        if step > 0.0 {
            v = (v / step).round() * step;
        }
        *value = v.clamp(lo, hi);
    }
    if resp.hovered() {
        // arrow keys / scroll for fine steps
        let scroll = ui.input(|i| i.smooth_scroll_delta.y + i.smooth_scroll_delta.x);
        if scroll.abs() > 0.5 && step > 0.0 {
            *value = (*value + step * scroll.signum()).clamp(lo, hi);
        }
    }
    if *value != before {
        resp.mark_changed();
    }
    let p = ui.painter();
    let r = CornerRadius::same(10);
    p.rect_filled(rect, r, if resp.hovered() || resp.dragged() { Color32::from_rgb(0x2e, 0x31, 0x3b) } else { RAISED });
    let frac = ((*value - lo) / (hi - lo)).clamp(0.0, 1.0);
    if frac > 0.0 {
        let mut fill = rect;
        fill.set_width((rect.width() * frac).max(10.0));
        p.rect_filled(fill, r, Color32::from_rgb(0x3b, 0x40, 0x4e));
    }
    // a faint tick at the default
    let df = ((default - lo) / (hi - lo)).clamp(0.0, 1.0);
    if df > 0.02 && df < 0.98 {
        let x = rect.left() + rect.width() * df;
        p.line_segment([Pos2::new(x, rect.top() + 9.0), Pos2::new(x, rect.bottom() - 9.0)], Stroke::new(1.0, Color32::from_white_alpha(40)));
    }
    p.text(Pos2::new(rect.left() + 14.0, rect.center().y), egui::Align2::LEFT_CENTER, label, semibold(14.0), TEXT);
    p.text(Pos2::new(rect.right() - 14.0, rect.center().y), egui::Align2::RIGHT_CENTER, show(*value), semibold(13.5), TEXT);
    resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal).on_hover_text("Drag to change · double-click to reset")
}

/// Small grey section heading, like "DELIVERY".
pub fn section(ui: &mut egui::Ui, text: &str) {
    ui.add_space(14.0);
    ui.label(RichText::new(text).size(12.0).color(MUTED).strong());
    ui.add_space(4.0);
}
