//! Tiled and chunked drawing (`lib::kernel_tiling`) gives the plain kernels' pixels, bit
//! for bit, on every backend: every shape kernel (lines, rects, circles, triangles, mesh
//! triangles, ellipses), small and big, overlapping and translucent, hard and antialiased, off
//! the image, (RGBA) with non-finite coordinates, degenerate ellipses, and antialiased circles
//! and ellipses with a NaN colour, which reach every pixel. The images are finite, as
//! kernel_tiling's one exception requires.

mod common;

use common::devices;
use ndarray::{ArrayD, IxDyn};
use yapocis::lib::graphics::{Graphics1, Graphics4, Style};
use yapocis::lib::kernel_tiling::Tiling;
use yapocis::lib::kerneldraw::{Item, KernelDraw4};

const H: usize = 157;
const W: usize = 203;

/// A small deterministic generator (xorshift), so the cases need no rand crate.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

const KINDS: [&str; 6] = [
    "lines",
    "rects",
    "circles",
    "triangles",
    "mesh_triangles",
    "ellipses",
];

fn shapes(kind: &str, n: usize, seed: u64, nonfinite: bool) -> Vec<Vec<f32>> {
    let mut r = Rng(seed);
    let mut out: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            let (cx, cy) = (
                r.range(-20.0, W as f32 + 20.0),
                r.range(-20.0, H as f32 + 20.0),
            );
            let size = if r.next() < 0.05 { 120.0 } else { 6.0 };
            match kind {
                "circles" => vec![cx, cy, size * r.range(0.5, 1.0)],
                "ellipses" => vec![cx, cy, size * r.range(0.5, 1.0), size * r.range(0.5, 1.0)],
                _ => {
                    let k = if kind.contains("triangles") { 3 } else { 2 };
                    (0..k)
                        .flat_map(|_| [cx + r.range(-size, size), cy + r.range(-size, size)])
                        .collect()
                }
            }
        })
        .collect();
    if kind == "ellipses" {
        // degenerate axes: zero, negative, mixed
        out[11][2] = 0.0;
        out[12][2] = -out[12][2];
        out[12][3] = -out[12][3];
        out[13][3] = -out[13][3];
    }
    if nonfinite {
        out[3][0] = f32::NAN;
        out[7][1] = f32::INFINITY;
    }
    out
}

fn draw4(
    g: &mut Graphics4,
    kind: &str,
    coords: &[Vec<f32>],
    aa: f32,
    tiling: Tiling,
    nan: bool,
) -> ArrayD<f32> {
    g.engine.set_tiling(tiling);
    let mut r = Rng(11);
    let mut colors: Vec<[f32; 4]> = (0..coords.len())
        .map(|_| [r.next(), r.next(), r.next(), r.range(0.3, 1.0)])
        .collect();
    if nan {
        colors.last_mut().unwrap()[0] = f32::NAN;
    }
    let mut style: Style<[f32; 4]> = Style {
        colors: Some(colors),
        aa_width: Some(aa),
        ..Style::default()
    };
    if kind == "lines" {
        style.widths = Some((0..coords.len()).map(|_| r.range(0.5, 4.0)).collect());
    }
    let mut image = ArrayD::<f32>::from_elem(IxDyn(&[H, W, 4]), 0.5);
    let mut view = image.view_mut();
    match kind {
        "lines" => g.lines(&mut view, coords, &style),
        "rects" => g.rects(&mut view, coords, &style),
        "circles" => g.circles(&mut view, coords, &style),
        "triangles" => g.triangles(&mut view, coords, &style),
        "ellipses" => g.ellipses(&mut view, coords, &style),
        _ => g.mesh_triangles(&mut view, coords, &style),
    }
    .unwrap();
    image
}

fn draw1(
    g: &mut Graphics1,
    kind: &str,
    coords: &[Vec<f32>],
    aa: f32,
    tiling: Tiling,
) -> ArrayD<f32> {
    g.engine.set_tiling(tiling);
    let mut r = Rng(13);
    let colors: Vec<f32> = (0..coords.len()).map(|_| r.next()).collect();
    let alphas: Vec<f32> = (0..coords.len()).map(|_| r.range(0.3, 1.0)).collect();
    let mut style: Style<f32> = Style {
        colors: Some(colors),
        alphas: Some(alphas),
        aa_width: Some(aa),
        ..Style::default()
    };
    if kind == "lines" {
        style.widths = Some((0..coords.len()).map(|_| r.range(0.5, 4.0)).collect());
    }
    let mut image = ArrayD::<f32>::from_elem(IxDyn(&[H, W]), 0.5);
    let mut view = image.view_mut();
    match kind {
        "lines" => g.lines(&mut view, coords, &style),
        "rects" => g.rects(&mut view, coords, &style),
        "circles" => g.circles(&mut view, coords, &style),
        "triangles" => g.triangles(&mut view, coords, &style),
        "ellipses" => g.ellipses(&mut view, coords, &style),
        _ => g.mesh_triangles(&mut view, coords, &style),
    }
    .unwrap();
    image
}

fn same(a: &ArrayD<f32>, b: &ArrayD<f32>) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn tiled(chunk: usize) -> Tiling {
    Tiling {
        min_shapes: 1,
        chunk,
        ..Tiling::default()
    }
}

#[test]
fn tiled_chunks_equal_plain() {
    for device in devices() {
        let mut g1 = Graphics1::load(&device).unwrap();
        let mut g4 = Graphics4::load(&device).unwrap();
        for kind in KINDS {
            for aa in [0.0, 1.0] {
                let coords = shapes(kind, 900, 7, true);
                let want = draw4(&mut g4, kind, &coords, aa, Tiling::plain(), false);
                assert!(
                    want.iter().filter(|v| v.is_finite()).count() * 2 > want.len(),
                    "{kind}: the drawing is mostly NaN"
                );
                for chunk in [usize::MAX, 128] {
                    let got = draw4(&mut g4, kind, &coords, aa, tiled(chunk), false);
                    assert!(
                        same(&want, &got),
                        "{:?} graphics4 {kind} aa {aa} chunk {chunk}",
                        device.backend()
                    );
                }
                let coords = shapes(kind, 900, 7, false);
                let want = draw1(&mut g1, kind, &coords, aa, Tiling::plain());
                for chunk in [usize::MAX, 128] {
                    let got = draw1(&mut g1, kind, &coords, aa, tiled(chunk));
                    assert!(
                        same(&want, &got),
                        "{:?} graphics {kind} aa {aa} chunk {chunk}",
                        device.backend()
                    );
                }
            }
        }
    }
}

#[test]
fn far_reaching_shapes_go_everywhere() {
    for device in devices() {
        let mut g4 = Graphics4::load(&device).unwrap();
        for kind in ["circles", "ellipses"] {
            let coords = shapes(kind, 300, 9, false);
            let want = draw4(&mut g4, kind, &coords, 1.0, Tiling::plain(), true);
            let got = draw4(&mut g4, kind, &coords, 1.0, tiled(128), true);
            assert!(same(&want, &got), "{:?} {kind}", device.backend());
        }
    }
}

#[test]
fn display_list_tiled_equals_plain() {
    for device in devices() {
        let coords = shapes("mesh_triangles", 1200, 5, true);
        let draw = |tiling: Tiling| {
            let canvas = ArrayD::<f32>::from_elem(IxDyn(&[H, W, 4]), 0.25);
            let mut kd = KernelDraw4::new(&device, &canvas.view(), Some(500)).unwrap();
            kd.set_tiling(tiling);
            let mut r = Rng(17);
            for c in &coords {
                let t: [f32; 6] = c.as_slice().try_into().unwrap();
                let item = Item {
                    color: Some([r.next(), r.next(), r.next(), r.range(0.3, 1.0)]),
                    ..Item::default()
                };
                kd.mesh_triangle(t, item);
            }
            kd.render().unwrap();
            kd.read().unwrap()
        };
        assert!(
            same(&draw(Tiling::plain()), &draw(tiled(usize::MAX))),
            "{:?}",
            device.backend()
        );
    }
}

/// Stamps (`lib::stamps`): random atlas cells, any direction, small and big, off the image,
/// degenerate (no direction, size 0, NaN centre, no such cell, negative size): tiled and
/// chunked equal the plain kernel, bit for bit, on every backend; and most pixels are drawn.
#[test]
fn stamps_tiled_equal_plain() {
    const SIDE: usize = 12;
    let mut r = Rng(23);
    let atlas: Vec<f32> = (0..3 * SIDE * SIDE).map(|_| r.next()).collect();
    let mut stamps: Vec<[f64; 6]> = (0..900)
        .map(|_| {
            let size = if r.next() < 0.05 {
                90.0
            } else {
                r.range(3.0, 14.0) as f64
            };
            [
                r.range(-15.0, W as f32 + 15.0) as f64,
                r.range(-15.0, H as f32 + 15.0) as f64,
                r.range(-1.0, 1.0) as f64,
                r.range(-1.0, 1.0) as f64,
                size,
                (r.next() * 2.999).floor() as f64,
            ]
        })
        .collect();
    stamps[3][2] = 0.0;
    stamps[3][3] = 0.0;
    stamps[5][4] = 0.0;
    stamps[7][0] = f64::NAN;
    stamps[9][5] = 7.0;
    stamps[11][4] = -stamps[11][4];
    let colors: Vec<[f32; 4]> = (0..stamps.len())
        .map(|_| [r.next(), r.next(), r.next(), r.range(0.3, 1.0)])
        .collect();
    for device in devices() {
        let mut g4 = Graphics4::load(&device).unwrap();
        let mut draw = |tiling: Tiling| {
            g4.engine.set_tiling(tiling);
            let style: Style<[f32; 4]> = Style {
                colors: Some(colors.clone()),
                ..Style::default()
            };
            let mut image = ArrayD::<f32>::from_elem(IxDyn(&[H, W, 4]), 0.5);
            g4.stamps(
                &mut image.view_mut(),
                &stamps,
                &atlas,
                [3, SIDE, SIDE],
                &style,
            )
            .unwrap();
            image
        };
        let want = draw(Tiling::plain());
        assert!(want.iter().all(|v| v.is_finite()));
        let drawn = want
            .exact_chunks(IxDyn(&[1, 1, 4]))
            .into_iter()
            .filter(|p| p.iter().any(|&v| v != 0.5))
            .count();
        assert!(
            drawn * 2 > H * W,
            "{:?}: {drawn} pixels drawn",
            device.backend()
        );
        for chunk in [usize::MAX, 128] {
            assert!(
                same(&want, &draw(tiled(chunk))),
                "{:?} stamps chunk {chunk}",
                device.backend()
            );
        }
    }
}

/// Strokes curving along arcs (some tight enough to fold), as strip rows.
fn bent_strips(r: &mut Rng, n: usize, side: usize) -> Vec<[f64; 8]> {
    let mut rows = Vec::new();
    for k in 0..n {
        let (x, y) = (r.range(0.0, W as f32) as f64, r.range(0.0, H as f32) as f64);
        let size = r.range(5.0, 30.0) as f64;
        let turn = r.range(-3.0, 3.0) as f64;
        let a0 = r.range(0.0, std::f32::consts::TAU) as f64;
        let samples = 2 + (r.next() * 8.0) as usize;
        let step = size * (side as f64 + 1.0) / side as f64 / (samples - 1) as f64;
        let (mut px, mut py) = (x, y);
        for j in 0..samples {
            let u = -1.0 + j as f64 * (side as f64 + 1.0) / (samples - 1) as f64;
            let ang = a0 + turn * ((u + 1.0) / (side as f64 + 1.0) - 0.5);
            rows.push([
                k as f64,
                px,
                py,
                ang.cos(),
                ang.sin(),
                size,
                (k % 3) as f64,
                u,
            ]);
            px += ang.cos() * step;
            py += ang.sin() * step;
        }
    }
    rows
}

/// Strips (`lib::strips`): bent strokes, folds and all, tiled and chunked equal the plain
/// kernel bit for bit on every backend; and straight strips draw what their stamps draw.
#[test]
fn strips_tiled_equal_plain_and_straight_ones_are_stamps() {
    const SIDE: usize = 12;
    let mut r = Rng(29);
    let mut atlas: Vec<f32> = (0..3 * SIDE * SIDE).map(|_| r.next()).collect();
    for c in 0..3 {
        for col in 0..SIDE {
            atlas[(c * SIDE) * SIDE + col] = 0.0; // row 0 blank: the strip spans the rest
        }
    }
    let points = bent_strips(&mut r, 400, SIDE);
    let strokes = yapocis::lib::strips::stroke_runs(&points).len();
    assert_eq!(strokes, 400);
    let colors: Vec<[f32; 4]> = (0..strokes)
        .map(|_| [r.next(), r.next(), r.next(), r.range(0.3, 1.0)])
        .collect();
    let stamps: Vec<[f64; 6]> = (0..300)
        .map(|_| {
            [
                r.range(-15.0, W as f32 + 15.0) as f64,
                r.range(-15.0, H as f32 + 15.0) as f64,
                r.range(-1.0, 1.0) as f64,
                r.range(-1.0, 1.0) as f64,
                r.range(3.0, 30.0) as f64,
                (r.next() * 2.999).floor() as f64,
            ]
        })
        .collect();
    for device in devices() {
        let mut g4 = Graphics4::load(&device).unwrap();
        let mut draw = |tiling: Tiling, pts: &[[f64; 8]], st: Option<&[[f64; 6]]>| {
            g4.engine.set_tiling(tiling);
            let n = st.map_or_else(|| yapocis::lib::strips::stroke_runs(pts).len(), |s| s.len());
            let style: Style<[f32; 4]> = Style {
                colors: Some(colors[..n].to_vec()),
                ..Style::default()
            };
            let mut image = ArrayD::<f32>::from_elem(IxDyn(&[H, W, 4]), 0.5);
            match st {
                Some(st) => g4.stamps(&mut image.view_mut(), st, &atlas, [3, SIDE, SIDE], &style),
                None => g4.strips(&mut image.view_mut(), pts, &atlas, [3, SIDE, SIDE], &style),
            }
            .unwrap();
            image
        };
        let want = draw(Tiling::plain(), &points, None);
        assert!(want.iter().all(|v| v.is_finite()));
        let drawn = want
            .exact_chunks(IxDyn(&[1, 1, 4]))
            .into_iter()
            .filter(|p| p.iter().any(|&v| v != 0.5))
            .count();
        assert!(
            drawn * 3 > H * W,
            "{:?}: {drawn} pixels drawn",
            device.backend()
        );
        for chunk in [usize::MAX, 64] {
            assert!(
                same(&want, &draw(tiled(chunk), &points, None)),
                "{:?} strips chunk {chunk}",
                device.backend()
            );
        }
        let stamped = draw(tiled(usize::MAX), &[], Some(&stamps));
        for samples in [2, 5] {
            let pts = yapocis::lib::strips::strips_from_stamps(&stamps, SIDE, samples);
            let stripped = draw(tiled(usize::MAX), &pts, None);
            let worst = stamped
                .iter()
                .zip(stripped.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 5e-5,
                "{:?} {samples} rows: {worst}",
                device.backend()
            );
        }
    }
}

/// `lib::strips` packs what `yapocis.lib.strips` packs, bit for bit (both axis orders), from
/// rows recorded by Yapocis3 (`claude-debug/strips/make_quads_fixture.py`).
#[test]
fn strips_quads_match_python() {
    use yapocis::lib::strips::{ink_rows, quad_records, strips_from_stamps};
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/strips_quads.json"),
    )
    .unwrap();
    let j: serde_json::Value = serde_json::from_str(&text).unwrap();
    let u64s = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| f64::from_bits(x.as_u64().unwrap()))
            .collect()
    };
    let u32s = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    let side = j["side"].as_u64().unwrap() as usize;
    let atlas: Vec<f32> = u32s(&j["atlas"]).into_iter().map(f32::from_bits).collect();
    let rows8 = |flat: Vec<f64>| -> Vec<[f64; 8]> {
        flat.chunks(8).map(|c| c.try_into().unwrap()).collect()
    };
    let points = rows8(u64s(&j["points"]));
    let rows = ink_rows(&atlas, atlas.len() / (side * side), side, side);
    for (case, xy) in [("rc", false), ("xy", true)] {
        let (strokes, quads, boxes) = quad_records(&points, &rows, side, xy, side);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&strokes), u32s(&j[case]["strokes"]), "{case} strokes");
        assert_eq!(bits(&quads), u32s(&j[case]["quads"]), "{case} quads");
        let flat: Vec<u64> = boxes.iter().flatten().map(|v| v.to_bits()).collect();
        let want: Vec<u64> = u64s(&j[case]["boxes"])
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(flat, want, "{case} boxes");
    }
    let stamps: Vec<[f64; 6]> = u64s(&j["stamps"])
        .chunks(6)
        .map(|c| c.try_into().unwrap())
        .collect();
    let got: Vec<u64> = strips_from_stamps(&stamps, side, 5)
        .iter()
        .flatten()
        .map(|v| v.to_bits())
        .collect();
    let want: Vec<u64> = u64s(&j["from_stamps"])
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(got, want, "strips_from_stamps");
}

/// Atlases of rectangular cells, `(cells, rows, cols)` (Yapocis3 feat/atlas-cell-aspect): the
/// host arrays are `yapocis.lib.stamps`' and `yapocis.lib.strips`' bit for bit, both axis
/// orders; on every backend the stamps match a float64 reference of the documented
/// arithmetic, tiled and chunked drawing equals the plain kernel, and straight strips draw
/// what their stamps draw. From `claude-debug/atlas_cell_aspect/make_rect_fixture.py`.
#[test]
fn rectangular_cells() {
    use yapocis::lib::stamps::{stamp_boxes, stamp_transforms};
    use yapocis::lib::strips::{ink_rows, quad_records, strips_from_stamps, stroke_runs};
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/rect_cells.json"),
    )
    .unwrap();
    let j: serde_json::Value = serde_json::from_str(&text).unwrap();
    let u64s = |v: &serde_json::Value| -> Vec<u64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect()
    };
    let f64s =
        |v: &serde_json::Value| -> Vec<f64> { u64s(v).into_iter().map(f64::from_bits).collect() };
    let u32s =
        |v: &serde_json::Value| -> Vec<u32> { u64s(v).into_iter().map(|x| x as u32).collect() };
    let f32s =
        |v: &serde_json::Value| -> Vec<f32> { u32s(v).into_iter().map(f32::from_bits).collect() };
    let dim = |k: &str| j[k].as_u64().unwrap() as usize;
    let (h, w, rows, cols) = (dim("height"), dim("width"), dim("rows"), dim("cols"));
    assert_ne!(rows, cols);
    let atlas = f32s(&j["atlas"]);
    let cells = atlas.len() / (rows * cols);
    let shape = [cells, rows, cols];
    let stamps: Vec<[f64; 6]> = f64s(&j["stamps"])
        .chunks(6)
        .map(|c| c.try_into().unwrap())
        .collect();
    let points: Vec<[f64; 8]> = f64s(&j["points"])
        .chunks(8)
        .map(|c| c.try_into().unwrap())
        .collect();
    let colors: Vec<[f32; 4]> = f32s(&j["colors"])
        .chunks(4)
        .map(|c| c.try_into().unwrap())
        .collect();
    let reference = f32s(&j["reference"]);

    // the host arrays, bit for bit
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let box_bits = |b: &[[f64; 4]]| {
        b.iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<u64>>()
    };
    let ink = ink_rows(&atlas, cells, rows, cols);
    for (case, xy) in [("rc", false), ("xy", true)] {
        let want = &j[case];
        // a NaN is a NaN: 0/0 (the stamp with no direction) has its sign bit set on x86 and
        // clear on ARM, where the fixture was recorded
        let nans = |v: Vec<u32>| -> Vec<u32> {
            v.into_iter()
                .map(|x| {
                    if f32::from_bits(x).is_nan() {
                        f32::NAN.to_bits()
                    } else {
                        x
                    }
                })
                .collect()
        };
        assert_eq!(
            nans(bits(&stamp_transforms(&stamps, cols, xy))),
            nans(u32s(&want["transforms"])),
            "{case} transforms"
        );
        assert_eq!(
            box_bits(&stamp_boxes(&stamps, cols, xy, rows)),
            u64s(&want["stamp_boxes"]),
            "{case} stamp boxes"
        );
        let (strokes, quads, boxes) = quad_records(&points, &ink, cols, xy, rows);
        assert!(!quads.is_empty());
        assert_eq!(bits(&strokes), u32s(&want["strokes"]), "{case} strokes");
        assert_eq!(bits(&quads), u32s(&want["quads"]), "{case} quads");
        assert_eq!(box_bits(&boxes), u64s(&want["boxes"]), "{case} boxes");
    }
    // (NaNs alike here too: the stamp with no direction)
    let nans64 = |v: Vec<u64>| -> Vec<u64> {
        v.into_iter()
            .map(|x| {
                if f64::from_bits(x).is_nan() {
                    f64::NAN.to_bits()
                } else {
                    x
                }
            })
            .collect()
    };
    let from_stamps: Vec<u64> = strips_from_stamps(&stamps, cols, 5)
        .iter()
        .flatten()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(
        nans64(from_stamps),
        nans64(u64s(&j["from_stamps"])),
        "strips_from_stamps"
    );

    // the kernels, on every backend
    let worst = |a: &ArrayD<f32>, b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    for device in devices() {
        let mut g4 = Graphics4::load(&device).unwrap();
        let mut draw = |tiling: Tiling, pts: Option<&[[f64; 8]]>| {
            g4.engine.set_tiling(tiling);
            let n = pts.map_or(stamps.len(), |p| stroke_runs(p).len());
            let style: Style<[f32; 4]> = Style {
                colors: Some(colors[..n].to_vec()),
                ..Style::default()
            };
            let mut image = ArrayD::<f32>::from_elem(IxDyn(&[h, w, 4]), 0.5);
            match pts {
                None => g4.stamps(&mut image.view_mut(), &stamps, &atlas, shape, &style),
                Some(p) => g4.strips(&mut image.view_mut(), p, &atlas, shape, &style),
            }
            .unwrap();
            image
        };
        let backend = device.backend();
        let stamped = draw(Tiling::plain(), None);
        assert!(
            stamped.iter().any(|&v| v != 0.5),
            "{backend:?}: nothing drawn"
        );
        let off = worst(&stamped, &reference);
        assert!(
            off < 2e-4,
            "{backend:?} stamps against the reference: {off}"
        );
        let bent = draw(Tiling::plain(), Some(&points));
        assert!(
            bent.iter().any(|&v| v != 0.5),
            "{backend:?}: no strip drawn"
        );
        for chunk in [usize::MAX, 8] {
            assert!(
                same(&stamped, &draw(tiled(chunk), None)),
                "{backend:?} stamps chunk {chunk}"
            );
            assert!(
                same(&bent, &draw(tiled(chunk), Some(&points))),
                "{backend:?} strips chunk {chunk}"
            );
        }
        // straight strips of the stamps (the fixture's stamps are one color each: strokes
        // take the first rows' colors, as the stamps do)
        for samples in [2, 5] {
            let straight = strips_from_stamps(&stamps, cols, samples);
            let stripped = draw(tiled(usize::MAX), Some(&straight));
            let off = worst(&stripped, stamped.as_slice().unwrap());
            assert!(off < 5e-5, "{backend:?} {samples} rows: {off}");
        }
    }
    // an atlas that is not cells x rows x cols values is refused
    let device = devices().into_iter().next();
    if let Some(device) = device {
        let g4 = Graphics4::load(&device).unwrap();
        let mut image = ArrayD::<f32>::from_elem(IxDyn(&[h, w, 4]), 0.5);
        let style: Style<[f32; 4]> = Style::default();
        let bad = g4.stamps(
            &mut image.view_mut(),
            &stamps,
            &atlas,
            [cells, rows, cols + 1],
            &style,
        );
        assert!(bad.is_err());
    }
}
