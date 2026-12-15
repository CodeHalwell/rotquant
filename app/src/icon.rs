use eframe::egui::IconData;
use image::RgbaImage;

// An unset viewport icon makes eframe replace the running Dock icon with its
// own. Reuse the bundle's rendered artwork, including custom package icons.
pub fn dock() -> IconData {
    let image = std::env::current_exe()
        .ok()
        .filter(|exe| exe.ends_with("Contents/MacOS/rotquant-studio"))
        .and_then(|exe| image::open(exe.parent()?.join("../Resources/RotQuant.png")).ok())
        .map(|image| image.into_rgba8())
        .unwrap_or_else(bitshift);
    IconData {
        width: image.width(),
        height: image.height(),
        rgba: image.into_raw(),
    }
}

// Cargo runs outside the bundle. Match mac-icon.swift at 512 px.
fn bitshift() -> RgbaImage {
    const SIZE: u32 = 512;
    const INSET: u32 = 50;
    const SIDE: u32 = SIZE - 2 * INSET;
    let tile = image::load_from_memory(include_bytes!("../assets/05-bitshift.png"))
        .expect("embedded Bitshift PNG")
        .thumbnail_exact(SIDE, SIDE)
        .into_rgba8();
    let mut icon = RgbaImage::new(SIZE, SIZE);
    let half = SIDE as f32 * 0.5;
    let radius = SIDE as f32 * 0.225;
    let corner = |x: u32| ((x as f32 + 0.5 - half).abs() - (half - radius)).max(0.0);
    for (x, y, &mut_pixel) in tile.enumerate_pixels() {
        let mut pixel = mut_pixel;
        let coverage = (radius + 0.5 - corner(x).hypot(corner(y))).clamp(0.0, 1.0);
        pixel[3] = (pixel[3] as f32 * coverage).round() as u8;
        icon.put_pixel(x + INSET, y + INSET, pixel);
    }
    icon
}

#[cfg(test)]
mod tests {
    #[test]
    fn running_icon_has_transparent_inset_and_rounded_yellow_tile() {
        let icon = super::dock();
        assert_eq!((icon.width, icon.height), (512, 512));
        let image = image::RgbaImage::from_raw(512, 512, icon.rgba).unwrap();
        for (x, y) in [(50, 50), (49, 256), (256, 49), (462, 256), (256, 462)] {
            assert_eq!(image.get_pixel(x, y)[3], 0);
        }
        for (x, y) in [(50, 256), (256, 50), (461, 256), (256, 461)] {
            let [r, g, b, alpha] = image.get_pixel(x, y).0;
            assert!(r > 230 && g > 180 && b < 30 && alpha == 255);
        }
        assert!(image.get_pixel(200, 256)[0] < 20);
    }
}
