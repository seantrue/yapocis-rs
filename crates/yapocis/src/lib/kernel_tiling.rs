//! `yapocis.lib.kernel_tiling`: screen tiles for the shape kernels, so each pixel tests
//! only the shapes that can reach it, and shapes drawn in chunks.
//!
//! The shape kernels run one work item per pixel, and each loops over every shape, skipping
//! those whose bounding box it is outside. A `_tiled` kernel takes, with the same shape
//! arrays, an index of the shapes that can reach each square tile of pixels, in drawing
//! order (`tiles = [size, count, start_0, …, start_{count²}]`, `items`), and a pixel loops
//! over its tile's list. Every pixel meets the shapes that draw it in the same order, so
//! the pixels are the plain kernel's, bit for bit; the boxes here are wider than the
//! kernels' own, and a shape with a non-finite box (which no box test skips) goes in every
//! tile. Tiles form a square grid covering the image's longer side, which serves either
//! pixel order. The index is built as the Python module builds it.

/// Pixels on a tile's side.
pub const TILE_SIZE: usize = 16;
/// The tiled kernels are used from this many shapes.
pub const MIN_SHAPES: usize = 64;
/// Shapes drawn per dispatch; the image stays on the device between chunks.
pub const CHUNK_SHAPES: usize = 16384;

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
/// `per` values a shape in kernel order. The kernels' skip box (triangles: corners' box
/// widened by 1; lines: by half the width + 0.5, the antialiased edge and 1), widened by
/// one more pixel for float32 rounding in the kernel.
pub fn shape_boxes(
    flat: &[f32],
    per: usize,
    shape: &str,
    widths: Option<&[f32]>,
    aa_widths: Option<&[f32]>,
) -> Vec<[f64; 4]> {
    let n = flat.len() / per.max(1);
    (0..n)
        .map(|k| {
            let c = &flat[per * k..per * (k + 1)];
            let reach = match shape {
                "lines" => {
                    let w = widths.map_or(1.0, |w| w[k] as f64);
                    let aa = aa_widths.map_or(0.0, |a| a[k] as f64);
                    w * 0.5 + 0.5 + aa.max(0.0) + 1.0
                }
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
        );
        assert!(b[0][0].is_nan() && b[0][1].is_nan());
        assert!(b[0][2].is_finite());
    }
}
