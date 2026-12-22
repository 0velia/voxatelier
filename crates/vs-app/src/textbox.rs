//! Clipboard helpers for text boxes: a small Copy / Paste / Clear bar and a
//! right-click menu, using the system clipboard directly so Paste works even
//! when the box isn't focused.

use eframe::egui::{self, RichText};
use egui::text::{CCursor, CCursorRange};
use egui::text_edit::TextEditState;

use crate::theme;

pub fn clipboard_get() -> Option<String> {
    arboard::Clipboard::new().ok()?.get_text().ok()
}

pub fn clipboard_set(ctx: &egui::Context, text: &str) {
    let ok = arboard::Clipboard::new().ok().map(|mut c| c.set_text(text.to_string()).is_ok()).unwrap_or(false);
    if !ok {
        ctx.copy_text(text.to_string());
    }
}

fn byte_index(s: &str, chars: usize) -> usize {
    s.char_indices().nth(chars).map(|(i, _)| i).unwrap_or(s.len())
}

/// The selected text of text box `id`, if any is selected.
pub fn selection(ctx: &egui::Context, id: egui::Id, text: &str) -> Option<String> {
    let r = TextEditState::load(ctx, id)?.cursor.char_range()?;
    let range = r.as_sorted_char_range();
    if range.start.0 == range.end.0 {
        return None;
    }
    Some(text[byte_index(text, range.start.0)..byte_index(text, range.end.0)].to_string())
}

/// Insert `insert` at the cursor of text box `id` (replacing a selection),
/// or at the end when the box has no cursor yet. Puts the cursor after it.
pub fn insert_at_cursor(ctx: &egui::Context, id: egui::Id, text: &mut String, insert: &str) {
    let mut state = TextEditState::load(ctx, id).unwrap_or_default();
    let (start, end) = match state.cursor.char_range() {
        Some(r) => {
            let range = r.as_sorted_char_range();
            (range.start.0, range.end.0)
        }
        None => {
            let n = text.chars().count();
            (n, n)
        }
    };
    let (bs, be) = (byte_index(text, start), byte_index(text, end));
    // keep words apart when inserting a tag next to text
    let mut ins = insert.to_string();
    let is_tag = insert.starts_with('[') && insert.ends_with(']');
    if is_tag {
        if bs > 0 && !text[..bs].ends_with(char::is_whitespace) {
            ins.insert(0, ' ');
        }
        if be < text.len() && !text[be..].starts_with(char::is_whitespace) {
            ins.push(' ');
        }
    }
    text.replace_range(bs..be, &ins);
    let pos = start + ins.chars().count();
    state.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(pos))));
    state.store(ctx, id);
    ctx.memory_mut(|m| m.request_focus(id));
}

/// Copy / Paste / Clear under a text box. `editable` false shows Copy only.
pub fn bar(ui: &mut egui::Ui, id: egui::Id, text: &mut String, editable: bool) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let small = |s: &str| egui::Button::new(RichText::new(s).size(12.5).color(theme::MUTED)).frame(false);
        let copy_label = if selection(ui.ctx(), id, text).is_some() { "⧉ Copy selection" } else { "⧉ Copy" };
        if ui.add_enabled(!text.is_empty(), small(copy_label)).on_hover_text("Copy to the clipboard").clicked() {
            let s = selection(ui.ctx(), id, text).unwrap_or_else(|| text.clone());
            clipboard_set(ui.ctx(), &s);
        }
        if editable {
            if ui.add(small("📋 Paste")).on_hover_text("Paste at the cursor").clicked() {
                if let Some(s) = clipboard_get() {
                    insert_at_cursor(ui.ctx(), id, text, &s);
                }
            }
            if ui.add_enabled(!text.is_empty(), small("✕ Clear")).clicked() {
                text.clear();
            }
        }
    });
}

/// Right-click menu for a text box.
pub fn context_menu(resp: &egui::Response, id: egui::Id, text: &mut String, editable: bool) {
    resp.context_menu(|ui| {
        let sel = selection(ui.ctx(), id, text);
        if editable && sel.is_some() && ui.button("✂ Cut").clicked() {
            if let Some(s) = &sel {
                clipboard_set(ui.ctx(), s);
                insert_at_cursor(ui.ctx(), id, text, "");
            }
            ui.close();
        }
        if ui.button(if sel.is_some() { "⧉ Copy" } else { "⧉ Copy all" }).clicked() {
            clipboard_set(ui.ctx(), &sel.clone().unwrap_or_else(|| text.clone()));
            ui.close();
        }
        if editable && ui.button("📋 Paste").clicked() {
            if let Some(s) = clipboard_get() {
                insert_at_cursor(ui.ctx(), id, text, &s);
            }
            ui.close();
        }
        if ui.button("Select all").clicked() {
            let mut state = TextEditState::load(ui.ctx(), id).unwrap_or_default();
            state.cursor.set_char_range(Some(CCursorRange::select_all_str(text)));
            state.store(ui.ctx(), id);
            ui.ctx().memory_mut(|m| m.request_focus(id));
            ui.close();
        }
        if editable && ui.button("✕ Clear").clicked() {
            text.clear();
            ui.close();
        }
    });
}

