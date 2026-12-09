//! `yapocis.lib.kernel_tiling`: screen tiles for the shape kernels (lines, rects, circles,
//! triangles, mesh triangles, ellipses), so each pixel tests only the shapes that can reach
//! it, and shapes drawn in chunks.
//!
//! The shape kernels run one work item per pixel, and each loops over every shape. A
//! `_tiled` kernel takes, with the same shape arrays, an index of the shapes that can reach
//! each square tile of pixels, in drawing order (`tiles = [size, count, start_0, …,
//! start_{count²}]`, `items`), and a pixel loops over its tile's list. Every pixel meets the
//! shapes that change it in the same order, so the pixels are the plain kernel's, bit for
//! bit: the boxes here are wider than the pixels a kernel changes, and a shape that could
//! change pixels beyond any box (see [`shape_boxes`]) goes in every tile. Tiles form a
//! square grid covering the image's longer side, which serves either pixel order. The index
//! is built as the Python module builds it.
//!
//! One exception, as in Python: an antialiased circle or ellipse blends every pixel of the
//! image, by a weight of exactly 0 outside its edge, which leaves a finite pixel as it was
//! but turns -0.0 into +0.0 and an infinite pixel into NaN. The tiled kernels skip that blend
//! beyond the shape's box, so pixels holding -0.0 or ±inf before the draw can differ there.

/// Pixels on a tile's side.
pub const TILE_SIZE: usize = 16;
/// The tiled kernels are used from this many shapes.
pub const MIN_SHAPES: usize = 64;
/// Shapes drawn per dispatch; the image stays on the device between chunks.
pub const CHUNK_SHAPES: usize = 16384;
/// the most entries an index may hold for shapes costly to test at a pixel (`stamps`: an
/// affine map and a bilinear atlas sample; `strips`: that for every quad of a stroke), where
/// tiles pay however many tiles each shape reaches (64 MB of i32;
/// yapocis.lib.kernel_tiling.MAX_COSTLY_ITEMS)
pub const MAX_COSTLY_ITEMS: usize = 1 << 24;

/// How shapes are drawn: tiles from `min_shapes`, `chunk` shapes a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub tile_size: usize,
    pub min_shapes: usize,
    pub chunk: usize,
}

impl Default for Tiling {
    fn default() -> Tiling {
        Tiling {
            tile_size: TILE_SIZE,
            min_shapes: MIN_SHAPES,
            chunk: CHUNK_SHAPES,
        }
    }
}

impl Tiling {
    /// Every call through the plain kernel in one dispatch, as before tiles.
    pub fn plain() -> Tiling {
        Tiling {
            min_shapes: usize::MAX,
            ..Tiling::default()
        }
    }
}

/// Each shape's box in the kernel's coordinates: `[lo0, hi0, lo1, hi1]`. `flat` holds
/// `per` values a shape in kernel order; `colors` its colours, `color_width` a shape. The box
/// holds every pixel the kernel can change, widened by one more pixel (and a relative margin
/// for circles and ellipses) for float32 rounding in the kernel:
///
/// - triangles, mesh triangles: the kernels' skip box, the corners' box widened by 1;
/// - lines: by half the width + 0.5, the antialiased edge and 1;
/// - rects: the rectangle (the kernel changes only pixels inside it);
/// - circles: the centre ± |radius| + the antialiased edge;
/// - ellipses: the centre ± |axis| + twice the antialiased edge.
///
/// A NaN box puts the shape in every tile: any non-finite value, and, since an antialiased
/// circle or ellipse blends every pixel (by a weight of exactly 0 outside its edge), such a
/// shape with a non-finite colour, or an antialiased ellipse whose axes are not both
/// positive. As `yapocis.lib.kernel_tiling.shape_boxes` builds them.
pub fn shape_boxes(
    flat: &[f32],
    per: usize,
    shape: &str,
    widths: Option<&[f32]>,
    aa_widths: Option<&[f32]>,
    colors: Option<(&[f32], usize)>,
) -> Vec<[f64; 4]> {
    let n = flat.len() / per.max(1);
    // numpy's maximum propagates NaN
    let aa_on = |k: usize| {
        let a = aa_widths.map_or(0.0, |a| a[k] as f64);
        if a.is_nan() {
            f64::NAN
        } else {
            a.max(0.0)
        }
    };
    let aa_of = |k: usize| aa_widths.map_or(0.0, |a| a[k] as f64);
    (0..n)
        .map(|k| {
            let c = &flat[per * k..per * (k + 1)];
            match shape {
                "circles" | "ellipses" => {
                    let v = |i: usize| c[i] as f64;
                    let (r0, r1, mut edge) = if shape == "circles" {
                        (v(2).abs(), v(2).abs(), aa_on(k))
                    } else {
                        let bad = aa_of(k) > 0.0 && !(v(2) > 0.0 && v(3) > 0.0);
                        let e = if bad { f64::NAN } else { 2.0 * aa_on(k) };
                        (v(2).abs(), v(3).abs(), e)
                    };
                    if let Some((col, w)) = colors {
                        let finite = col[w * k..w * (k + 1)].iter().all(|x| x.is_finite());
                        if aa_of(k) > 0.0 && !finite {
                            edge = f64::NAN;
                        }
                    }
                    let margin = 2.0 + 1e-5 * (v(0).abs() + v(1).abs() + r0 + r1);
                    let (e0, e1) = (r0 + edge + margin, r1 + edge + margin);
                    [v(0) - e0, v(0) + e0, v(1) - e1, v(1) + e1]
                }
                _ => {
                    let reach = match shape {
                        "lines" => {
                            let w = widths.map_or(1.0, |w| w[k] as f64);
                            w * 0.5 + 0.5 + aa_on(k) + 1.0
                        }
                        "rects" => 0.0,
                        _ => 1.0,
                    } + 1.0;
                    // numpy's min/max propagate NaN; f64::min would drop it
                    let span = |start: usize| {
                        let mut lo = c[start] as f64;
                        let mut hi = lo;
                        for v in c.iter().skip(start).step_by(2) {
                            let v = *v as f64;
                            if v.is_nan() || lo.is_nan() {
                                lo = f64::NAN;
                                hi = f64::NAN;
                            } else {
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                        (lo, hi)
                    };
                    let (lo0, hi0) = span(0);
                    let (lo1, hi1) = span(1);
                    [lo0 - reach, hi0 + reach, lo1 - reach, hi1 + reach]
                }
            }
        })
        .collect()
}

/// `(tiles, items)` for shapes with `boxes` on an image whose longer side is `extent`
/// pixels, or `None` when the index would hold more than `max_items` entries (default 8
/// per shape plus 2 per tile: big shapes gain nothing from tiles).
pub fn tile_index(
    boxes: &[[f64; 4]],
    extent: usize,
    tile_size: usize,
    max_items: Option<usize>,
) -> Option<(Vec<i32>, Vec<i32>)> {
    let n = boxes.len();
    let count = extent.div_ceil(tile_size).max(1);
    let ntiles = count * count;
    let limit = max_items.unwrap_or(8 * n + 2 * ntiles);
    let ts = tile_size as f64;
    let last = (count - 1) as f64;
    // (lo0, hi0, lo1, hi1) in tiles, or None for a shape off the image
    let spans: Vec<Option<[usize; 4]>> = boxes
        .iter()
        .map(|b| {
            if !b.iter().all(|v| v.is_finite()) {
                return Some([0, count - 1, 0, count - 1]);
            }
            let f = |v: f64| (v / ts).floor();
            let (h0, h1) = (f(b[1]), f(b[3]));
            if h0 < 0.0 || h1 < 0.0 || b[0] >= extent as f64 || b[2] >= extent as f64 {
                return None;
            }
            let c = |v: f64| v.clamp(0.0, last) as usize;
            Some([c(f(b[0])), c(h0), c(f(b[2])), c(h1)])
        })
        .collect();
    let total: usize = spans
        .iter()
        .flatten()
        .map(|s| (s[1] - s[0] + 1) * (s[3] - s[2] + 1))
        .sum();
    if total > limit {
        return None;
    }
    // counting sort by tile: shapes in order, so each tile's list keeps drawing order
    let mut starts = vec![0usize; ntiles + 1];
    for s in spans.iter().flatten() {
        for t0 in s[0]..=s[1] {
            for t1 in s[2]..=s[3] {
                starts[t0 * count + t1 + 1] += 1;
            }
        }
    }
    for t in 0..ntiles {
        starts[t + 1] += starts[t];
    }
    let mut next = starts.clone();
    let mut items = vec![0i32; total];
    for (k, s) in spans.iter().enumerate() {
        if let Some(s) = s {
            for t0 in s[0]..=s[1] {
                for t1 in s[2]..=s[3] {
                    let t = t0 * count + t1;
                    items[next[t]] = k as i32;
                    next[t] += 1;
                }
            }
        }
    }
    let mut tiles = Vec::with_capacity(ntiles + 3);
    tiles.push(tile_size as i32);
    tiles.push(count as i32);
    tiles.extend(starts.iter().map(|&s| s as i32));
    Some((tiles, items))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reaching_shape_is_listed_in_order() {
        let boxes = vec![
            [3.0, 20.0, 5.0, 40.0],
            [-50.0, -10.0, 0.0, 10.0], // off the image
            [f64::NAN, 1.0, 1.0, 2.0], // everywhere
            [30.0, 31.0, 30.0, 31.0],
        ];
        let (tiles, items) = tile_index(&boxes, 50, 16, None).unwrap();
        let (size, count) = (tiles[0] as usize, tiles[1] as usize);
        assert_eq!((size, count), (16, 4));
        for x in 0..50usize {
            for y in 0..50usize {
                let t = (x / size) * count + y / size;
                let list = &items[tiles[2 + t] as usize..tiles[3 + t] as usize];
                assert!(list.windows(2).all(|w| w[0] < w[1]));
                assert!(list.contains(&2));
                assert!(!list.contains(&1));
                let inside = |b: &[f64; 4]| {
                    b[0] <= x as f64 && x as f64 <= b[1] && b[2] <= y as f64 && y as f64 <= b[3]
                };
                for k in [0usize, 3] {
                    if inside(&boxes[k]) {
                        assert!(list.contains(&(k as i32)));
                    }
                }
            }
        }
    }

    #[test]
    fn big_shapes_skip_the_index() {
        let boxes = vec![[0.0, 1000.0, 0.0, 1000.0]; 100];
        assert!(tile_index(&boxes, 1000, 16, None).is_none());
    }

    #[test]
    fn nan_coordinates_make_a_nan_box() {
        let b = shape_boxes(
            &[1.0, 2.0, f32::NAN, 3.0, 4.0, 5.0],
            6,
            "triangles",
            None,
            None,
            None,
        );
        assert!(b[0][0].is_nan() && b[0][1].is_nan());
        assert!(b[0][2].is_finite());
    }
}
