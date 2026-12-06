//! Tiled and chunked drawing (`lib::kernel_tiling`) gives the plain kernels' pixels, bit
//! for bit, on every backend: lines, triangles and mesh triangles, small and big, overlapping
//! and translucent, hard and antialiased, off the image and (RGBA) with non-finite corners.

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

fn shapes(kind: &str, n: usize, seed: u64, nonfinite: bool) -> Vec<Vec<f32>> {
    let mut r = Rng(seed);
    let k = if kind == "lines" { 2 } else { 3 };
    let mut out: Vec<Vec<f32>> = (0..n)
        .map(|_| {
            let (cx, cy) = (
                r.range(-20.0, W as f32 + 20.0),
                r.range(-20.0, H as f32 + 20.0),
            );
            let size = if r.next() < 0.05 { 120.0 } else { 6.0 };
            (0..k)
                .flat_map(|_| [cx + r.range(-size, size), cy + r.range(-size, size)])
                .collect()
        })
        .collect();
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
) -> ArrayD<f32> {
    g.engine.set_tiling(tiling);
    let mut r = Rng(11);
    let colors: Vec<[f32; 4]> = (0..coords.len())
        .map(|_| [r.next(), r.next(), r.next(), r.range(0.3, 1.0)])
        .collect();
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
        "triangles" => g.triangles(&mut view, coords, &style),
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
        "triangles" => g.triangles(&mut view, coords, &style),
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
        for kind in ["lines", "triangles", "mesh_triangles"] {
            for aa in [0.0, 1.0] {
                let coords = shapes(kind, 900, 7, true);
                let want = draw4(&mut g4, kind, &coords, aa, Tiling::plain());
                for chunk in [usize::MAX, 128] {
                    let got = draw4(&mut g4, kind, &coords, aa, tiled(chunk));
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
