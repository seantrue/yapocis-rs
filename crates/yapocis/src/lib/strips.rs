//! `yapocis.lib.strips`: atlas cells bent along paths, each stroke a textured strip of quads,
//! sampled bilinearly and painted in its own colour
//! ([`Graphics4::strips`](super::graphics::Graphics4::strips), the `strips` kernel).
//!
//! A strip is a run of consecutive rows `[stroke, x, y, dx, dy, size, cell, u]` with the same
//! `stroke`: the point of the centre line where texel column `u` lies, the direction the
//! cell's columns run there (its rows run along the normal (-dy, dx)), the pixels the cell's
//! side spans there, the cell (the first row's), and the texel column, increasing along the
//! strip. Between two rows the strip is a quad from the cell's first inked row to its last
//! (a texel beyond each), split along its diagonal into two triangles, each with an affine map
//! from pixel to texel computed in f64 with `*`, `+`, `-`, `/` and `sqrt` only and rounded to
//! f32, as the Python module computes it: the same bits.

/// Floats a stroke in the kernel: first quad, quads, cell.
pub const STROKE_WIDTH: usize = 3;
/// Floats a quad in the kernel ([`quad_records`]).
pub const QUAD_WIDTH: usize = 24;
/// The largest quad count a f32 index holds exactly.
pub const MAX_QUADS: usize = 1 << 24;

/// `(start, stop)` of each stroke's rows: runs of the same `stroke` value, in order.
pub fn stroke_runs(points: &[[f64; 8]]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..=points.len() {
        if i == points.len() || points[i][0] != points[i - 1][0] {
            if i > start {
                out.push((start, i));
            }
            start = i;
        }
    }
    out
}

/// Each cell's `[lo, hi]`: its first and last rows holding any ink, a texel further each way,
/// within -1 ..= rows; NaN for a blank cell. `atlas` is `(cells, rows, cols)`, row-major
/// (square cells or not).
pub fn ink_rows(atlas: &[f32], cells: usize, rows: usize, cols: usize) -> Vec<[f64; 2]> {
    (0..cells)
        .map(|c| {
            let inked = |r: usize| {
                atlas[(c * rows + r) * cols..(c * rows + r + 1) * cols]
                    .iter()
                    .any(|&v| v > 0.0)
            };
            let first = (0..rows).find(|&r| inked(r));
            let last = (0..rows).rev().find(|&r| inked(r));
            match (first, last) {
                (Some(f), Some(l)) => [
                    (-1.0f64).max(f as f64 - 1.0),
                    (rows as f64).min(l as f64 + 1.0),
                ],
                _ => [f64::NAN; 2],
            }
        })
        .collect()
}

/// The picture point of texel (the row's u, v).
fn corner(row: &[f64; 8], v: f64, h: f64, side: f64) -> (f64, f64) {
    let [_, x, y, dx, dy, size, _, _] = *row;
    let norm = (dx * dx + dy * dy).sqrt();
    let k = size / side;
    let off = (v - h) * k;
    (x + off * (-dy / norm), y + off * (dx / norm))
}

/// The map from picture (x, y) to texel (u, v) taking pa, pb, pc to ta, tb, tc: the matrix
/// `[mu0, mu1, mv0, mv1]` and the texel at `anchor`.
fn affine(
    pa: (f64, f64),
    pb: (f64, f64),
    pc: (f64, f64),
    ta: (f64, f64),
    tb: (f64, f64),
    tc: (f64, f64),
    anchor: (f64, f64),
) -> ([f64; 4], [f64; 2]) {
    let (e1x, e1y) = (pb.0 - pa.0, pb.1 - pa.1);
    let (e2x, e2y) = (pc.0 - pa.0, pc.1 - pa.1);
    let det = e1x * e2y - e2x * e1y;
    let (i00, i01, i10, i11) = (e2y / det, -e2x / det, -e1y / det, e1x / det);
    let (f1u, f1v) = (tb.0 - ta.0, tb.1 - ta.1);
    let (f2u, f2v) = (tc.0 - ta.0, tc.1 - ta.1);
    let (mu0, mu1) = (f1u * i00 + f2u * i10, f1u * i01 + f2u * i11);
    let (mv0, mv1) = (f1v * i00 + f2v * i10, f1v * i01 + f2v * i11);
    let (ax, ay) = (anchor.0 - pa.0, anchor.1 - pa.1);
    let cu = ta.0 + (mu0 * ax + mu1 * ay);
    let cv = ta.1 + (mv0 * ax + mv1 * ay);
    ([mu0, mu1, mv0, mv1], [cu, cv])
}

/// The kernel's arrays, as `yapocis.lib.strips.quad_records`: `strokes` (first quad, quads,
/// cell a stroke, f32), `quads` ([`QUAD_WIDTH`] f32 a quad) and each stroke's box in the
/// kernel's axes, `[lo0, hi0, lo1, hi1]` (a box off the image for a stroke with no quads).
/// `rows`: [`ink_rows`] of the atlas. `side`: the cell's columns; `cell_rows`: its rows (the
/// same for a square cell). `xy`: the kernel's axes are (column, row) (CUDA).
// NaN compares false: the negated tests skip what isn't a number, as the kernels do
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn quad_records(
    points: &[[f64; 8]],
    rows: &[[f64; 2]],
    side: usize,
    xy: bool,
    cell_rows: usize,
) -> (Vec<f32>, Vec<f32>, Vec<[f64; 4]>) {
    let cells = rows.len() as f64;
    let side_f = side as f64;
    let h = (cell_rows as f64 - 1.0) / 2.0;
    let mut strokes = Vec::new();
    let mut quads: Vec<f32> = Vec::new();
    let mut boxes = Vec::new();
    for (start, stop) in stroke_runs(points) {
        let first = quads.len() / QUAD_WIDTH;
        let cell = points[start][6];
        let ok = points[start..stop]
            .iter()
            .all(|r| r.iter().all(|v| v.is_finite()))
            && cell >= 0.0
            && cell < cells
            && rows[cell as usize].iter().all(|v| v.is_finite())
            && stop - start >= 2;
        let mut bbox: Option<[f64; 4]> = None;
        if ok {
            let [vlo, vhi] = rows[cell as usize];
            for i in start..stop - 1 {
                let (ra, rb) = (&points[i], &points[i + 1]);
                let (ua, ub) = (ra[7], rb[7]);
                if !(ub > ua) {
                    continue;
                }
                let pa = corner(ra, vlo, h, side_f);
                let pb = corner(rb, vlo, h, side_f);
                let pc = corner(ra, vhi, h, side_f);
                let pd = corner(rb, vhi, h, side_f);
                let (ta, tb, tc, td) = ((ua, vlo), (ub, vlo), (ua, vhi), (ub, vhi));
                let (m1, c1) = affine(pa, pb, pc, ta, tb, tc, pa);
                let (m2, c2) = affine(pb, pd, pc, tb, td, tc, pa);
                if !(m1.iter().chain(&m2).all(|v| v.is_finite())) {
                    continue;
                }
                let xs = [pa.0, pb.0, pc.0, pd.0];
                let ys = [pa.1, pb.1, pc.1, pd.1];
                let amax =
                    |v: &[f64; 4]| v.iter().map(|a| a.abs()).fold(f64::NEG_INFINITY, f64::max);
                let margin = 2.0 + 1e-5 * (amax(&xs) + amax(&ys));
                let fmin = |v: &[f64; 4]| v.iter().copied().fold(f64::INFINITY, f64::min);
                let fmax = |v: &[f64; 4]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let bx = (fmin(&xs) - margin, fmax(&xs) + margin);
                let by = (fmin(&ys) - margin, fmax(&ys) + margin);
                let (p, a1, a2, b) = if xy {
                    ((pa.0, pa.1), m1, m2, [bx.0, bx.1, by.0, by.1])
                } else {
                    (
                        (pa.1, pa.0),
                        [m1[1], m1[0], m1[3], m1[2]],
                        [m2[1], m2[0], m2[3], m2[2]],
                        [by.0, by.1, bx.0, bx.1],
                    )
                };
                let rec: [f64; QUAD_WIDTH] = [
                    p.0,
                    p.1,
                    a1[0],
                    a1[1],
                    a1[2],
                    a1[3],
                    c1[0],
                    c1[1],
                    a2[0],
                    a2[1],
                    a2[2],
                    a2[3],
                    c2[0],
                    c2[1],
                    ua,
                    ub,
                    1.0 / (ub - ua),
                    vlo,
                    vhi,
                    1.0 / (vhi - vlo),
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                ];
                quads.extend(rec.iter().map(|&v| v as f32));
                bbox = Some(match bbox {
                    None => b,
                    Some(o) => [
                        o[0].min(b[0]),
                        o[1].max(b[1]),
                        o[2].min(b[2]),
                        o[3].max(b[3]),
                    ],
                });
            }
        }
        let count = quads.len() / QUAD_WIDTH - first;
        let cell_out = if cell.is_finite() { cell } else { -1.0 };
        strokes.extend([first as f32, count as f32, cell_out as f32]);
        boxes.push(bbox.unwrap_or([-10.0, -9.0, -10.0, -9.0]));
    }
    (strokes, quads, boxes)
}

/// Each stamp `[x, y, dx, dy, size, cell]` as a straight strip of `samples` rows (at least
/// 2), u from -1 to side, stroke k for stamp k. As `yapocis.lib.strips.strips_from_stamps`.
pub fn strips_from_stamps(stamps: &[[f64; 6]], side: usize, samples: usize) -> Vec<[f64; 8]> {
    let samples = samples.max(2);
    let side_f = side as f64;
    // numpy's linspace: start + i * step, the last exactly stop
    let step = (side_f + 1.0) / (samples - 1) as f64;
    let us: Vec<f64> = (0..samples)
        .map(|i| {
            if i == samples - 1 {
                side_f
            } else {
                -1.0 + i as f64 * step
            }
        })
        .collect();
    let h = (side_f - 1.0) / 2.0;
    let mut out = Vec::with_capacity(stamps.len() * samples);
    for (k, &[x, y, dx, dy, size, cell]) in stamps.iter().enumerate() {
        let norm = (dx * dx + dy * dy).sqrt();
        let st = size / side_f;
        for &u in &us {
            out.push([
                k as f64,
                x + (u - h) * st * (dx / norm),
                y + (u - h) * st * (dy / norm),
                dx,
                dy,
                size,
                cell,
                u,
            ]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_rows_and_a_straight_quad() {
        let pts = [[0.0; 8], [0.0; 8], [1.0; 8], [2.0; 8], [2.0; 8], [2.0; 8]];
        assert_eq!(stroke_runs(&pts), vec![(0, 2), (2, 3), (3, 6)]);
        let mut atlas = vec![0.0f32; 2 * 4 * 4];
        atlas[4 + 1] = 1.0; // cell 0, row 1
        atlas[16 + 8] = 1.0; // cell 1, row 2
        assert_eq!(ink_rows(&atlas, 2, 4, 4), vec![[0.0, 2.0], [1.0, 3.0]]);
        // the same values as cells of 2 rows x 8 columns: texels 5 and 24 are rows 0 and 1
        assert_eq!(ink_rows(&atlas, 2, 2, 8), vec![[-1.0, 1.0], [0.0, 2.0]]);
        // one stamp, 4 px for 4 texels, along +x: u = column offset + h
        let pts = strips_from_stamps(&[[10.0, 20.0, 1.0, 0.0, 4.0, 0.0]], 4, 2);
        let (strokes, quads, boxes) = quad_records(&pts, &[[-1.0, 4.0]], 4, true, 4);
        assert_eq!(strokes, vec![0.0, 1.0, 0.0]);
        assert_eq!(quads.len(), QUAD_WIDTH);
        // the first map: u = d0 + c0, v = d1 + c1 at the corner (u -1, v -1)
        assert_eq!(&quads[2..8], &[1.0, 0.0, 0.0, 1.0, -1.0, -1.0]);
        assert!(boxes[0][0] < 8.0 && boxes[0][1] > 12.0);
        // a cell of 2 rows x 4 columns: the same map along u, v's corner half a row nearer
        let (_, wide, _) = quad_records(&pts, &[[-1.0, 2.0]], 4, true, 2);
        assert_eq!(&wide[2..8], &[1.0, 0.0, 0.0, 1.0, -1.0, -1.0]);
        assert_eq!(wide[1], quads[1] + 1.0); // p1: the corner's y, a row lower
    }
}
