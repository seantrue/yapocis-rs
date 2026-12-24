//! `yapocis.lib.stamps`: coverage masks from an atlas, each turned, scaled and placed at a
//! sub-pixel centre, sampled bilinearly and painted in its own colour
//! ([`Graphics4::stamps`](super::graphics::Graphics4::stamps), the `stamps` kernel).
//!
//! A stamp is `[x, y, dx, dy, size, cell]`: its centre in pixels (x = column, y = row), the
//! direction the cell's columns run in the picture (any length but 0), the pixels the cell's
//! side spans, and which cell of the atlas. The atlas is `(cells, side, side)` coverage, 0..1,
//! row-major; texel (r, c) sits at cell coordinates (c, r), the cell's centre at
//! ((side - 1) / 2, (side - 1) / 2), and a texel fades to 0 over one texel beyond the edge.
//!
//! Each stamp's map from kernel pixel to texel is computed in f64 with `sqrt`, `*` and `/`
//! only and rounded to f32, as the Python module computes it: the same bits.

/// Floats a stamp in the kernel: p0, p1, a00, a01, a10, a11, cell.
pub const KERNEL_WIDTH: usize = 7;

/// Each stamp's kernel row (p0, p1, a00, a01, a10, a11, cell), flattened. The kernel's texel
/// column is `a00 d0 + a01 d1 + (side - 1) / 2`, its row `a10 d0 + a11 d1 +` the same, with
/// `d` the kernel pixel minus (p0, p1). `xy`: the kernel's axes are (column, row) (CUDA); else
/// (row, column). A stamp with no direction, size 0 or a non-finite value gets a non-finite
/// map, which the kernel draws nowhere. As `yapocis.lib.stamps.stamp_transforms`.
pub fn stamp_transforms(stamps: &[[f64; 6]], side: usize, xy: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(stamps.len() * KERNEL_WIDTH);
    for &[x, y, dx, dy, size, cell] in stamps {
        let norm = (dx * dx + dy * dy).sqrt();
        let c = dx / norm;
        let s = dy / norm;
        let k = side as f64 / size;
        let ck = c * k;
        let sk = s * k;
        let row = if xy {
            [x, y, ck, sk, -sk, ck, cell]
        } else {
            [y, x, sk, ck, ck, -sk, cell]
        };
        out.extend(row.iter().map(|&v| v as f32));
    }
    out
}

/// Each stamp's box in the kernel's axes, `[lo0, hi0, lo1, hi1]`: every pixel whose texel
/// lies within the cell and its one-texel ramp, widened by 2 pixels and a relative margin for
/// f32 rounding; a NaN box (every tile) for a stamp with a non-finite value. `side`: the
/// cell's columns; `rows`: its rows (the same for a square cell). The box is a square about
/// the cell's longer side. As `yapocis.lib.stamps.stamp_boxes`.
pub fn stamp_boxes(stamps: &[[f64; 6]], side: usize, xy: bool, rows: usize) -> Vec<[f64; 4]> {
    let longer = side.max(rows) as f64;
    let side = side as f64;
    stamps
        .iter()
        .map(|st| {
            if !st.iter().all(|v| v.is_finite()) {
                return [f64::NAN; 4];
            }
            let [x, y, _, _, size, _] = *st;
            let (p0, p1) = if xy { (x, y) } else { (y, x) };
            let reach = size.abs() * (longer + 1.0) / (2.0 * side) * std::f64::consts::SQRT_2;
            let reach = reach + 2.0 + 1e-5 * (p0.abs() + p1.abs() + size.abs());
            [p0 - reach, p0 + reach, p1 - reach, p1 + reach]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_turn_and_scale() {
        // direction (0, 2): the cell's columns run down the picture; 10 px for 5 texels
        let t = stamp_transforms(&[[3.0, 4.0, 0.0, 2.0, 10.0, 1.0]], 5, true);
        assert_eq!(t, vec![3.0, 4.0, 0.0, 0.5, -0.5, 0.0, 1.0]);
        let t = stamp_transforms(&[[3.0, 4.0, 0.0, 2.0, 10.0, 1.0]], 5, false);
        assert_eq!(t, vec![4.0, 3.0, 0.5, 0.0, 0.0, -0.5, 1.0]);
        let bad = stamp_transforms(&[[3.0, 4.0, 0.0, 0.0, 10.0, 0.0]], 5, false);
        assert!(bad[2].is_nan());
        let b = stamp_boxes(&[[3.0, 4.0, 1.0, 0.0, f64::NAN, 0.0]], 5, false, 5);
        assert!(b[0][0].is_nan());
        // a cell of 2 rows x 8 columns: the map is its columns', the box its longer side's
        let st = [[30.0, 40.0, 1.0, 0.0, 16.0, 0.0]];
        assert_eq!(
            stamp_transforms(&st, 8, true),
            vec![30.0, 40.0, 0.5, 0.0, -0.0, 0.5, 0.0]
        );
        let wide = stamp_boxes(&st, 8, true, 2);
        assert_eq!(wide, stamp_boxes(&st, 8, true, 8));
        let tall = stamp_boxes(&st, 2, true, 8);
        assert!(tall[0][1] - tall[0][0] > 3.9 * (wide[0][1] - wide[0][0]) - 16.0);
    }
}
