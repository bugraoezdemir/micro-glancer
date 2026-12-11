//! The scale bar (Workplan V16, decision V-13 = a): a bar of a round length with its
//! label ("50 µm"), drawn on the image in the main view's bottom-right corner.
//!
//! The bar is picked from the camera's world units per target pixel and the current
//! layer's x unit: a length of 1, 2 or 5 times a power of ten, in nm, µm, mm or m so the
//! number stays between 1 and 1000, as long as about [`TARGET_PX`] pixels at most. An
//! image without a unit gets the number alone (world units: its pixels). The label is
//! drawn with a small built-in 5 x 7 pixel font, so the core needs no font library;
//! [`raster`] gives the stamp (RGBA8) that the GPU lays over the frame.

/// The longest the bar is drawn, in target pixels at glyph scale 2.
pub const TARGET_PX: f64 = 120.0;

/// Metres per unit, for the units NGFF and micro-reader give.
fn metres(unit: &str) -> Option<f64> {
    Some(match unit {
        "picometer" | "pm" => 1e-12,
        "angstrom" | "Å" => 1e-10,
        "nanometer" | "nm" => 1e-9,
        "micrometer" | "micron" | "um" | "µm" | "μm" => 1e-6,
        "millimeter" | "mm" => 1e-3,
        "centimeter" | "cm" => 1e-2,
        "meter" | "m" => 1.0,
        _ => return None,
    })
}

/// The units a label is written in, smallest first.
const SHOWN: [(&str, f64); 4] = [("nm", 1e-9), ("µm", 1e-6), ("mm", 1e-3), ("m", 1.0)];

/// The largest 1, 2 or 5 times a power of ten that is at most `x` (> 0).
fn round_down(x: f64) -> f64 {
    let p = 10f64.powf(x.log10().floor());
    [5.0, 2.0, 1.0]
        .into_iter()
        .map(|m| m * p)
        .find(|&v| v <= x * (1.0 + 1e-9))
        .unwrap_or(p)
}

/// The bar for `per_px` world units per target pixel in `unit` (None: no unit), at most
/// `max_px` pixels long: (its length in pixels, its label).
pub fn pick(per_px: f64, unit: Option<&str>, max_px: f64) -> Option<(f64, String)> {
    if !(per_px.is_finite() && per_px > 0.0) {
        return None;
    }
    let most = per_px * max_px; // world units the longest bar spans
    let Some(m) = unit.and_then(metres) else {
        let len = round_down(most);
        let text = number(len);
        return Some((len / per_px, text));
    };
    let most_m = most * m;
    let (name, f) = SHOWN
        .iter()
        .rev()
        .find(|(_, f)| most_m / f >= 1.0)
        .copied()
        .unwrap_or(SHOWN[0]);
    let len = round_down(most_m / f);
    Some((len * f / m / per_px, format!("{} {name}", number(len))))
}

fn number(v: f64) -> String {
    if v >= 1.0 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').to_string()
    }
}

/// A glyph's 7 rows of 5 pixels (bit 4 the left one).
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        'm' => [0, 0, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0, 0, 0x16, 0x19, 0x11, 0x11, 0x11],
        'µ' => [0, 0x11, 0x11, 0x11, 0x13, 0x1D, 0x10],
        _ => [0; 7],
    }
}

/// The stamp for a bar `bar_px` pixels long with `text` above it, glyphs `s` times their
/// size: (RGBA8 rows, width, height). White on a translucent dark box.
pub fn raster(text: &str, bar_px: u32, s: u32) -> (Vec<u8>, u32, u32) {
    let s = s.max(1);
    let pad = 4 * s;
    let n = text.chars().count() as u32;
    let text_w = (6 * n).saturating_sub(1) * s;
    let (text_h, gap, bar_h) = (7 * s, 3 * s, 2 * s);
    let w = bar_px.max(text_w) + 2 * pad;
    let h = text_h + gap + bar_h + 2 * pad;
    let mut out = vec![0u8; (w * h * 4) as usize];
    for px in out.as_chunks_mut::<4>().0 {
        *px = [0, 0, 0, 150];
    }
    let mut put = |x: u32, y: u32| {
        if x < w && y < h {
            let i = ((y * w + x) * 4) as usize;
            out[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    };
    // the label, centred over the bar
    let x0 = (w - text_w) / 2;
    for (k, c) in text.chars().enumerate() {
        let rows = glyph(c);
        for (r, bits) in rows.iter().enumerate() {
            for col in 0..5u32 {
                if bits & (0x10 >> col) != 0 {
                    for dy in 0..s {
                        for dx in 0..s {
                            put(x0 + (k as u32 * 6 + col) * s + dx, pad + r as u32 * s + dy);
                        }
                    }
                }
            }
        }
    }
    // the bar, centred
    let bx = (w - bar_px) / 2;
    for y in pad + text_h + gap..pad + text_h + gap + bar_h {
        for x in bx..bx + bar_px {
            put(x, y);
        }
    }
    (out, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_lengths_in_a_fitting_unit() {
        // 0.3 µm per pixel: 120 px span 36 µm -> a 20 µm bar of 66.7 px
        let (px, text) = pick(0.3, Some("micrometer"), 120.0).unwrap();
        assert_eq!(text, "20 µm");
        assert!((px - 20.0 / 0.3).abs() < 1e-9);
        // 40 µm per pixel: 4.8 mm span -> 2 mm
        assert_eq!(pick(40.0, Some("micrometer"), 120.0).unwrap().1, "2 mm");
        // 0.002 µm per pixel: 240 nm span -> 200 nm
        assert_eq!(pick(0.002, Some("micrometer"), 120.0).unwrap().1, "200 nm");
        // DICOM's millimetres
        assert_eq!(pick(0.0005, Some("millimeter"), 120.0).unwrap().1, "50 µm");
        // no unit: the number of world units alone
        assert_eq!(pick(1.0, None, 120.0).unwrap().1, "100");
        assert!(pick(0.0, None, 120.0).is_none());
    }

    #[test]
    fn the_stamp_holds_the_bar_and_the_label() {
        let (rgba, w, h) = raster("50 µm", 100, 2);
        assert_eq!(w, 100 + 16);
        assert_eq!(h, 14 + 6 + 4 + 16);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        // the bar's first row is white across its length
        let y = 8 + 14 + 6;
        let row = &rgba[(y * w * 4) as usize..((y + 1) * w * 4) as usize];
        let white = row
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| **p == [255, 255, 255, 255])
            .count();
        assert_eq!(white, 100);
    }
}
