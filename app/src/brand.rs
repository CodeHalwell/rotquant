use crate::style::*;
use eframe::egui::*;

pub const BITSHIFT: usize = 4;
const DESIGNS: [(&str, &[u8], Color32); 10] = [
    (
        "01  Fold",
        include_bytes!("../assets/rotquant.png"),
        Color32::from_rgb(213, 250, 110),
    ),
    (
        "02  Orbit",
        include_bytes!("../assets/02-orbit.png"),
        Color32::from_rgb(148, 173, 255),
    ),
    (
        "03  Squeeze",
        include_bytes!("../assets/03-squeeze.png"),
        Color32::from_rgb(255, 121, 74),
    ),
    (
        "04  Prism",
        include_bytes!("../assets/04-prism.png"),
        Color32::from_rgb(204, 165, 255),
    ),
    (
        "05  Bitshift",
        include_bytes!("../assets/05-bitshift.png"),
        Color32::from_rgb(255, 204, 0),
    ),
    (
        "06  Rotor",
        include_bytes!("../assets/06-rotor.png"),
        Color32::from_rgb(182, 237, 148),
    ),
    (
        "07  Flux",
        include_bytes!("../assets/07-flux.png"),
        Color32::from_rgb(112, 223, 255),
    ),
    (
        "08  Pair",
        include_bytes!("../assets/08-pair.png"),
        Color32::from_rgb(255, 192, 191),
    ),
    (
        "09  Stack",
        include_bytes!("../assets/09-stack.png"),
        Color32::from_rgb(253, 160, 135),
    ),
    (
        "10  Phase",
        include_bytes!("../assets/10-phase.png"),
        Color32::from_rgb(246, 251, 255),
    ),
];

#[cfg(not(target_os = "macos"))]
pub fn icon() -> IconData {
    let image = image::load_from_memory(DESIGNS[BITSHIFT].1)
        .unwrap()
        .thumbnail(256, 256)
        .into_rgba8();
    IconData {
        width: image.width(),
        height: image.height(),
        rgba: image.into_raw(),
    }
}
pub struct Brand {
    pub current: usize,
    textures: [Option<TextureHandle>; 10],
}
impl Default for Brand {
    fn default() -> Self {
        Self {
            current: BITSHIFT,
            textures: Default::default(),
        }
    }
}
impl Brand {
    pub fn accent(&self) -> Color32 {
        DESIGNS[self.current].2
    }
    pub fn mark(&mut self, ui: &mut Ui, i: usize, size: f32) -> Response {
        let handle = self.textures[i].get_or_insert_with(|| {
            let (name, bytes, _) = DESIGNS[i];
            let png = image::load_from_memory(bytes)
                .unwrap()
                .thumbnail(320, 320)
                .into_rgba8();
            ui.ctx().load_texture(
                name,
                ColorImage::from_rgba_unmultiplied(
                    [png.width() as _, png.height() as _],
                    png.as_raw(),
                ),
                TextureOptions::LINEAR,
            )
        });
        ui.add(
            Image::new((handle.id(), Vec2::splat(size)))
                .corner_radius((size * 0.22) as u8)
                .sense(Sense::click()),
        )
        .on_hover_cursor(CursorIcon::PointingHand)
    }
    pub fn show(&mut self, ui: &mut Ui) {
        ui.label(small("Select an icon to preview its colours across the workspace. The packaged Mac icon stays Bitshift."));
        ui.add_space(12.);
        let size = ((ui.available_width() - 80.) / 5.).clamp(78., 146.);
        for row in 0..2 {
            ui.columns(5, |cols| {
                for (k, col) in cols.iter_mut().enumerate() {
                    let i = row * 5 + k;
                    col.vertical_centered(|ui| {
                        let r = self.mark(ui, i, size);
                        if r.clicked() {
                            self.current = i
                        }
                        let c = if self.current == i {
                            self.accent()
                        } else {
                            WHITE
                        };
                        if self.current == i {
                            ui.painter().rect_stroke(
                                r.rect.expand(4.),
                                (size * 0.22) as u8,
                                Stroke::new(2_f32, c),
                                StrokeKind::Outside,
                            );
                        }
                        if ui
                            .add(Button::new(bold(DESIGNS[i].0, 14., c)).frame(false))
                            .clicked()
                        {
                            self.current = i
                        }
                    });
                }
            });
            ui.add_space(14.);
        }
        if ui.button("Restore Bitshift").clicked() {
            self.current = BITSHIFT
        }
    }
}
#[test]
fn square_marks_decode() {
    for (name, bytes, _) in DESIGNS {
        let png = image::load_from_memory(bytes).unwrap();
        assert_eq!(png.width(), png.height(), "{name}");
        assert!(png.width() >= 512);
    }
}
