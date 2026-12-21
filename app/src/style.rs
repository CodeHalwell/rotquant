use eframe::egui::{self, *};

pub const BASE: Color32 = Color32::from_gray(24);
pub const PANEL: Color32 = Color32::from_gray(31);
pub const BORDER: Color32 = Color32::from_gray(54);
pub const MUTED: Color32 = Color32::from_gray(168);
pub const WHITE: Color32 = Color32::from_rgb(246, 246, 242);
pub const ERROR: Color32 = Color32::from_rgb(255, 144, 123);

pub fn configure(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    let mut faces = fonts.families[&FontFamily::Proportional].clone();
    if let Ok(bytes) = std::fs::read("/System/Library/Fonts/HelveticaNeue.ttc") {
        let mut medium = FontData::from_owned(bytes.clone());
        medium.index = 10;
        fonts.font_data.insert("medium".into(), medium.into());
        fonts
            .font_data
            .insert("body".into(), FontData::from_owned(bytes).into());
        fonts
            .families
            .get_mut(&FontFamily::Proportional)
            .unwrap()
            .insert(0, "body".into());
        faces.insert(0, "medium".into());
    }
    fonts
        .families
        .insert(FontFamily::Name("bold".into()), faces);
    ctx.set_fonts(fonts);
    ctx.set_visuals(Visuals::dark());
    ctx.style_mut(|s| {
        s.spacing.item_spacing = vec2(9., 8.);
        s.spacing.button_padding = vec2(12., 7.);
        s.spacing.interact_size.y = 28.;
        s.text_styles
            .insert(TextStyle::Body, FontId::proportional(15.));
        s.text_styles
            .insert(TextStyle::Button, FontId::proportional(14.));
        s.visuals.panel_fill = BASE;
        s.visuals.extreme_bg_color = BASE;
        s.visuals.window_fill = PANEL;
        s.visuals.window_corner_radius = CornerRadius::same(15);
        for w in [
            &mut s.visuals.widgets.inactive,
            &mut s.visuals.widgets.hovered,
            &mut s.visuals.widgets.active,
        ] {
            w.corner_radius = CornerRadius::same(8);
            w.bg_stroke = Stroke::new(1_f32, Color32::from_gray(64));
        }
        s.visuals.widgets.inactive.bg_fill = Color32::from_gray(38);
        s.visuals.widgets.inactive.weak_bg_fill = Color32::from_gray(42);
        s.visuals.widgets.hovered.weak_bg_fill = BORDER;
        s.visuals.widgets.noninteractive.fg_stroke.color = WHITE;
        s.visuals.widgets.inactive.fg_stroke.color = WHITE;
        s.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1_f32, BORDER);
        s.visuals.selection.bg_fill = Color32::from_rgb(95, 81, 25);
        s.visuals.selection.stroke = Stroke::new(1_f32, WHITE);
    });
}
pub fn bold(t: impl Into<String>, size: f32, c: Color32) -> RichText {
    RichText::new(t)
        .font(FontId::new(size, FontFamily::Name("bold".into())))
        .color(c)
}
pub fn small(t: impl Into<String>) -> RichText {
    RichText::new(t).size(14.).color(MUTED)
}
pub fn mono(t: impl Into<String>, c: Color32) -> RichText {
    RichText::new(t).size(12.).monospace().color(c)
}
pub fn card(ui: &mut Ui, f: impl FnOnce(&mut Ui)) {
    egui::Frame::new()
        .fill(PANEL)
        .corner_radius(13)
        .stroke(Stroke::new(1_f32, BORDER))
        .inner_margin(19)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            f(ui);
        });
}
/// Leave space for the action column while keeping model names on one left edge.
pub fn row_title(ui: &mut Ui, title: &str, size: f32, reserve: f32) -> Response {
    ui.allocate_ui_with_layout(
        vec2((ui.available_width() - reserve).max(70.), 28.),
        Layout::left_to_right(Align::Center),
        |ui| ui.add(Label::new(bold(title, size, WHITE)).truncate()),
    )
    .inner
}

pub fn action(label: &str, c: Color32) -> Button<'static> {
    Button::new(bold(label, 15., BASE))
        .fill(c)
        .min_size(vec2(116., 38.))
        .corner_radius(8)
}
pub fn field(ui: &mut Ui, label: &str, value: &mut String, hint: &str, folder: bool) {
    ui.horizontal(|ui| {
        ui.add_sized([124., 32.], Label::new(small(label)).halign(Align::Min));
        let w = (ui.available_width() - 97.).max(112.);
        ui.add(
            TextEdit::singleline(value)
                .hint_text(hint)
                .desired_width(w - 20.)
                .margin(Margin::symmetric(10, 8)),
        );
        if ui
            .add_sized([82., 34.], Button::new("Browse").corner_radius(7))
            .clicked()
        {
            let pick = rfd::FileDialog::new().set_title(label);
            let p = if folder {
                pick.pick_folder()
            } else {
                pick.pick_file()
            };
            if let Some(path) = p {
                *value = path.to_string_lossy().into_owned()
            }
        }
    });
}

// All navigation glyphs share a 16 point grid.
pub fn nav(ui: &mut Ui, n: usize, label: &str, active: bool, c: Color32) -> bool {
    let (r, response) = ui.allocate_exact_size(vec2(ui.available_width(), 32.), Sense::click());
    let bg = if active {
        Color32::from_gray(46)
    } else if response.hovered() {
        Color32::from_gray(39)
    } else {
        Color32::TRANSPARENT
    };
    let fg = if active { c } else { Color32::from_gray(218) };
    let p = ui.painter();
    p.rect_filled(r, 8., bg);
    let o = r.left_center() + vec2(10., -8.);
    let line = |x, y, a, b| {
        p.line_segment([o + vec2(x, y), o + vec2(a, b)], Stroke::new(1.55_f32, fg));
    };
    match n {
        0 => {
            for (x, y) in [(4., 2.), (12., 8.), (7., 14.)] {
                line(0., y, 16., y);
                p.circle_filled(o + vec2(x, y), 2.5, fg);
            }
        }
        1 => {
            for (x, y) in [(2., 10.), (8., 3.), (14., 7.)] {
                line(x, y, x, 16.);
            }
        }
        2 => {
            p.rect_stroke(
                Rect::from_min_size(o, vec2(16., 13.)),
                3.,
                Stroke::new(1.5_f32, fg),
                StrokeKind::Inside,
            );
            line(3., 13., 3., 16.);
            line(3., 16., 7., 13.);
        }
        3 => {
            line(0., 3., 5., 8.);
            line(5., 8., 0., 13.);
            line(8., 14., 16., 14.);
        }
        5 => {
            for x in [2., 7., 12.] {
                line(x, 0., x, 3.);
                line(x, 13., x, 16.);
                line(0., x, 3., x);
                line(13., x, 16., x);
            }
            p.rect_stroke(
                Rect::from_min_size(o + vec2(2., 2.), Vec2::splat(12.)),
                2.,
                Stroke::new(1.6_f32, fg),
                StrokeKind::Inside,
            );
            p.rect_filled(
                Rect::from_min_size(o + vec2(6., 6.), Vec2::splat(4.)),
                1.,
                fg,
            );
        }
        6 => {
            p.circle_stroke(o + vec2(8., 8.), 7., Stroke::new(1.5_f32, fg));
            line(8., 3., 8., 8.);
            line(8., 8., 12., 10.);
        }
        7 => {
            line(3., 13., 8., 3.);
            line(8., 3., 13., 13.);
            line(3., 13., 13., 13.);
            for (x, y) in [(3., 13.), (13., 13.), (8., 3.)] {
                p.circle_filled(o + vec2(x, y), 2.7, fg);
            }
        }
        10 => {
            for top in [1., 6., 11.] {
                line(1., top, 8., top + 3.5);
                line(8., top + 3.5, 15., top);
            }
            line(1., 1., 8., -1.);
            line(8., -1., 15., 1.);
        }
        8 => {
            for x in [0., 9.] {
                p.rect_stroke(
                    Rect::from_min_size(o + vec2(x, 1.), vec2(6.5, 14.)),
                    1.5,
                    Stroke::new(1.4_f32, fg),
                    StrokeKind::Inside,
                );
            }
        }
        9 => {
            p.circle_stroke(o + vec2(8., 8.), 7., Stroke::new(1.45_f32, fg));
            line(4., 8., 7., 11.);
            line(7., 11., 12., 5.);
        }
        _ => {
            for (x, y) in [(0., 0.), (9., 0.), (0., 9.), (9., 9.)] {
                p.rect_filled(Rect::from_min_size(o + vec2(x, y), Vec2::splat(6.)), 1., fg);
            }
        }
    }
    p.text(
        r.left_center() + vec2(36., 0.),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(14.5),
        WHITE,
    );
    response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}
