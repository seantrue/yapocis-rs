//! `graphics4.cl`: the [`super::graphics`] primitives on an RGBA image
//! (`float4` per pixel), with RGBA colours composited Porter-Duff "over".
//!
//! Coverage is shared with `graphics.cl` (see `graphics::Cover`); the difference is
//! the blend. One work item per pixel, primitives in order.

use super::graphics::{
    circle, coords_per, ellipse, for_each_shape, line, mesh_triangle, position, rect,
    sprite_source, triangle, Cover, Tiles,
};
use crate::cpu::{par, Args};

pub const KERNELS: super::Table = &[
    ("lines", lines),
    ("rects", rects),
    ("circles", circles),
    ("triangles", triangles),
    ("mesh_triangles", mesh_triangles),
    ("ellipses", ellipses),
    ("composite", composite),
    ("lines_tiled", lines_tiled),
    ("triangles_tiled", triangles_tiled),
    ("mesh_triangles_tiled", mesh_triangles_tiled),
    ("rects_tiled", rects_tiled),
    ("circles_tiled", circles_tiled),
    ("ellipses_tiled", ellipses_tiled),
    ("stamps", stamps),
    ("stamps_tiled", stamps_tiled),
    ("strips", strips),
    ("strips_tiled", strips_tiled),
];

/// Porter-Duff "over": `rgba`'s colour at alpha `alpha` over `pixel`.
fn over(pixel: &mut [f32], rgba: &[f32], alpha: f32) {
    for c in 0..3 {
        pixel[c] = rgba[c] * alpha + pixel[c] * (1.0 - alpha);
    }
    pixel[3] = alpha + pixel[3] * (1.0 - alpha);
}

/// Draw `n` primitives over the image: `cover(k, x, y)` says how primitive
/// `k` covers pixel `(x, y)`, and `colors` holds an RGBA per primitive.
fn draw(
    image: &mut [f32],
    height: usize,
    n: usize,
    colors: &[f32],
    index: Option<Tiles<'_>>,
    cover: impl Fn(usize, f32, f32) -> Cover + Sync,
) {
    par::map_chunks(image, 4, |i, pixel| {
        let (x, y) = position(i, height);
        for_each_shape(index, n, x, y, |k| {
            let rgba = &colors[4 * k..4 * k + 4];
            match cover(k, x, y) {
                Cover::Skip => {}
                Cover::Hard => over(pixel, rgba, rgba[3]),
                Cover::Soft(t) => over(pixel, rgba, t * rgba[3]),
            }
        });
    });
}

/// `lines(int width, int height, float4* a, int nelements, float2* coords,
/// float* rdist, float* aa_widths, float4* colors)`.
fn lines(a: &Args) {
    lines_indexed(a, false)
}

/// `lines_tiled(…, int* tiles, int* items)`: [`lines`] over a tile index.
fn lines_tiled(a: &Args) {
    lines_indexed(a, true)
}

fn lines_indexed(a: &Args, tiled: bool) {
    let height = a.int(1) as usize;
    let n = a.int(3) as usize;
    let coords = a.input::<f32>(4);
    let rdist = a.input::<f32>(5);
    let aa = a.input::<f32>(6);
    let colors = a.input::<f32>(7);
    let (tiles, items) = if tiled {
        (a.input::<i32>(8).to_vec(), a.input::<i32>(9).to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    let index = tiled.then(|| Tiles::of(&tiles, &items));
    let mut image = a.output::<f32>(2);
    draw(
        &mut image[..4 * a.global_size()],
        height,
        n,
        &colors,
        index,
        |k, x, y| line(&coords[4 * k..], rdist[k], aa[k], x, y),
    );
}

/// The kernels that take `(width, height, a, n, coords, aa_widths, colors)`.
/// With `tiled`, the tile index follows at positions 7 and 8.
fn shapes(
    a: &Args,
    symbol: &str,
    tiled: bool,
    cover: impl Fn(&[f32], f32, f32, f32) -> Cover + Sync,
) {
    let height = a.int(1) as usize;
    let n = a.int(3) as usize;
    let coords = a.input::<f32>(4);
    let aa = a.input::<f32>(5);
    let colors = a.input::<f32>(6);
    let (tiles, items) = if tiled {
        (a.input::<i32>(7).to_vec(), a.input::<i32>(8).to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    let index = tiled.then(|| Tiles::of(&tiles, &items));
    let mut image = a.output::<f32>(2);
    let per = coords_per(symbol);
    draw(
        &mut image[..4 * a.global_size()],
        height,
        n,
        &colors,
        index,
        |k, x, y| cover(&coords[per * k..], aa[k], x, y),
    );
}

/// `rects(int width, int height, float4* a, int nelements, float4* coords, float* aa_widths, float4* colors)`.
fn rects(a: &Args) {
    shapes(a, "rects", false, rect)
}

/// `rects_tiled(…, int* tiles, int* items)`: [`rects`] over a tile index.
fn rects_tiled(a: &Args) {
    shapes(a, "rects", true, rect)
}

/// `circles(int width, int height, float4* a, int nelements, float* coords, float* aa_widths, float4* colors)`.
fn circles(a: &Args) {
    shapes(a, "circles", false, circle)
}

/// `circles_tiled(…, int* tiles, int* items)`: [`circles`] over a tile index.
fn circles_tiled(a: &Args) {
    shapes(a, "circles", true, circle)
}

/// `triangles(int width, int height, float4* a, int nelements, float2* coords, float* aa_widths, float4* colors)`.
fn triangles(a: &Args) {
    shapes(a, "triangles", false, triangle)
}

/// `triangles_tiled(…, int* tiles, int* items)`: [`triangles`] over a tile index.
fn triangles_tiled(a: &Args) {
    shapes(a, "triangles", true, triangle)
}

/// `mesh_triangles(int width, int height, float4* a, int nelements, float2* coords, float* aa_widths, float4* colors)`.
fn mesh_triangles(a: &Args) {
    shapes(a, "mesh_triangles", false, mesh_triangle)
}

/// `mesh_triangles_tiled(…, int* tiles, int* items)`: [`mesh_triangles`] over a tile index.
fn mesh_triangles_tiled(a: &Args) {
    shapes(a, "mesh_triangles", true, mesh_triangle)
}

/// `ellipses(int width, int height, float4* a, int nelements, float4* coords, float* aa_widths, float4* colors)`.
fn ellipses(a: &Args) {
    shapes(a, "ellipses", false, ellipse)
}

/// `ellipses_tiled(…, int* tiles, int* items)`: [`ellipses`] over a tile index.
fn ellipses_tiled(a: &Args) {
    shapes(a, "ellipses", true, ellipse)
}

/// `composite(int width, int height, float4* a, int nelements, int4* coords,
/// float4* pixels, int* ipixels, int npixels)`: composite RGBA sprites.
fn composite(a: &Args) {
    let height = a.int(1) as usize;
    let n = a.int(3) as usize;
    let coords = a.input::<i32>(4);
    let pixels = a.input::<[f32; 4]>(5);
    let ipixels = a.input::<i32>(6);
    let npixels = a.int(7);
    let mut image = a.output::<f32>(2);
    par::map_chunks(&mut image[..4 * a.global_size()], 4, |i, pixel| {
        let (x, y) = ((i / height) as i32, (i % height) as i32);
        for j in 0..n {
            if let Some(s) = sprite_source(&coords[4 * j..], ipixels[j], npixels, x, y) {
                let rgba = pixels[s];
                over(pixel, &rgba, rgba[3]);
            }
        }
    });
}

/// `stamps(int width, int height, float4* a, int nelements, float* coords, float* atlas,
/// int cells, int rows, int cols, float4* colors)`: atlas cells (rows x cols texels, square or
/// not) turned, scaled and placed by each
/// stamp's affine map (p0, p1, a00, a01, a10, a11, cell), sampled bilinearly, painted "over"
/// at coverage x opacity (yapocis.lib.stamps).
fn stamps(a: &Args) {
    stamps_indexed(a, false)
}

/// `stamps_tiled(…, int* tiles, int* items)`: [`stamps`] over a tile index.
fn stamps_tiled(a: &Args) {
    stamps_indexed(a, true)
}

fn stamps_indexed(a: &Args, tiled: bool) {
    let height = a.int(1) as usize;
    let n = a.int(3) as usize;
    let coords = a.input::<f32>(4);
    let atlas = a.input::<f32>(5);
    let cells = a.int(6);
    let rows = a.int(7);
    let cols = a.int(8);
    let colors = a.input::<f32>(9);
    let (tiles, items) = if tiled {
        (a.input::<i32>(10).to_vec(), a.input::<i32>(11).to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    let index = tiled.then(|| Tiles::of(&tiles, &items));
    let mut image = a.output::<f32>(2);
    draw(
        &mut image[..4 * a.global_size()],
        height,
        n,
        &colors,
        index,
        |k, x, y| stamp(&coords[7 * k..7 * k + 7], &atlas, [cells, rows, cols], x, y),
    );
}

/// One stamp's coverage of kernel pixel (x, y): the kernels' arithmetic, in their order.
fn stamp(c: &[f32], atlas: &[f32], shape: [i32; 3], x: f32, y: f32) -> Cover {
    let [cells, rows, cols] = shape;
    let rows_f = rows as f32;
    let cols_f = cols as f32;
    let half_u = (cols_f - 1.0) * 0.5;
    let half_v = (rows_f - 1.0) * 0.5;
    let (p0, p1, a00, a01, a10, a11, cell) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
    let d0 = x - p0;
    let d1 = y - p1;
    let u = a00 * d0 + a01 * d1 + half_u;
    let v = a10 * d0 + a11 * d1 + half_v;
    if !(u > -1.0 && u < cols_f && v > -1.0 && v < rows_f) {
        return Cover::Skip;
    }
    if !(cell >= 0.0 && cell < cells as f32) {
        return Cover::Skip;
    }
    let base = cell as i32 * rows * cols;
    let u0 = u.floor();
    let v0 = v.floor();
    let fu = u - u0;
    let fv = v - v0;
    let iu = u0 as i32;
    let iv = v0 as i32;
    let tex = |r: i32, col: i32, ok: bool| {
        if ok {
            atlas[(base + r * cols + col) as usize]
        } else {
            0.0
        }
    };
    let t00 = tex(iv, iu, iv >= 0 && iu >= 0);
    let t01 = tex(iv, iu + 1, iv >= 0 && iu + 1 < cols);
    let t10 = tex(iv + 1, iu, iv + 1 < rows && iu >= 0);
    let t11 = tex(iv + 1, iu + 1, iv + 1 < rows && iu + 1 < cols);
    let top = t00 * (1.0 - fu) + t01 * fu;
    let bottom = t10 * (1.0 - fu) + t11 * fu;
    Cover::Soft(top * (1.0 - fv) + bottom * fv)
}

/// `strips(int width, int height, float4* a, int nelements, float* coords, float* quads,
/// float* atlas, int cells, int rows, int cols, float4* colors)`: atlas cells bent along strokes, each
/// stroke (first quad, quads, cell) a run of quads of 24 floats (yapocis.lib.strips); a
/// stroke's coverage is the largest of its quads' bilinear samples, painted "over" at
/// coverage x opacity.
fn strips(a: &Args) {
    strips_indexed(a, false)
}

/// `strips_tiled(…, int* tiles, int* items)`: [`strips`] over a tile index.
fn strips_tiled(a: &Args) {
    strips_indexed(a, true)
}

fn strips_indexed(a: &Args, tiled: bool) {
    let height = a.int(1) as usize;
    let n = a.int(3) as usize;
    let coords = a.input::<f32>(4);
    let quads = a.input::<f32>(5);
    let atlas = a.input::<f32>(6);
    let cells = a.int(7);
    let rows = a.int(8);
    let cols = a.int(9);
    let colors = a.input::<f32>(10);
    let (tiles, items) = if tiled {
        (a.input::<i32>(11).to_vec(), a.input::<i32>(12).to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    let index = tiled.then(|| Tiles::of(&tiles, &items));
    let mut image = a.output::<f32>(2);
    draw(
        &mut image[..4 * a.global_size()],
        height,
        n,
        &colors,
        index,
        |k, x, y| {
            strip(
                &coords[3 * k..3 * k + 3],
                &quads,
                &atlas,
                [cells, rows, cols],
                x,
                y,
            )
        },
    );
}

/// One stroke's coverage of kernel pixel (x, y): the kernels' arithmetic, in their order.
// NaN compares false: the negated tests skip what isn't a number, as the kernels do
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn strip(c: &[f32], quads: &[f32], atlas: &[f32], shape: [i32; 3], x: f32, y: f32) -> Cover {
    let [cells, rows, cols] = shape;
    let (first, count, cell) = (c[0], c[1], c[2]);
    if !(cell >= 0.0 && cell < cells as f32) {
        return Cover::Skip;
    }
    let rows_f = rows as f32;
    let cols_f = cols as f32;
    let base = cell as i32 * rows * cols;
    let q_end = first as i32 + count as i32;
    let mut coverage = 0.0f32;
    for q in first as i32..q_end {
        let r = &quads[24 * q as usize..24 * q as usize + 24];
        if x < r[20] || x > r[21] || y < r[22] || y > r[23] {
            continue;
        }
        let d0 = x - r[0];
        let d1 = y - r[1];
        let mut u = r[2] * d0 + r[3] * d1 + r[6];
        let mut v = r[4] * d0 + r[5] * d1 + r[7];
        let (u_lo, u_hi, v_lo, v_hi) = (r[14], r[15], r[17], r[18]);
        let s = (u - u_lo) * r[16] + (v - v_lo) * r[19];
        if !(s <= 1.0) {
            u = r[8] * d0 + r[9] * d1 + r[12];
            v = r[10] * d0 + r[11] * d1 + r[13];
        }
        if !(u >= u_lo - 0.001 && u <= u_hi + 0.001 && v >= v_lo && v <= v_hi) {
            continue;
        }
        if !(u > -1.0 && u < cols_f && v > -1.0 && v < rows_f) {
            continue;
        }
        let u0 = u.floor();
        let v0 = v.floor();
        let fu = u - u0;
        let fv = v - v0;
        let iu = u0 as i32;
        let iv = v0 as i32;
        let tex = |row: i32, col: i32, ok: bool| {
            if ok {
                atlas[(base + row * cols + col) as usize]
            } else {
                0.0
            }
        };
        let t00 = tex(iv, iu, iv >= 0 && iu >= 0);
        let t01 = tex(iv, iu + 1, iv >= 0 && iu + 1 < cols);
        let t10 = tex(iv + 1, iu, iv + 1 < rows && iu >= 0);
        let t11 = tex(iv + 1, iu + 1, iv + 1 < rows && iu + 1 < cols);
        let top = t00 * (1.0 - fu) + t01 * fu;
        let bottom = t10 * (1.0 - fu) + t11 * fu;
        let sample = top * (1.0 - fv) + bottom * fv;
        if sample > coverage {
            coverage = sample;
        }
    }
    if !(coverage > 0.0) {
        return Cover::Skip;
    }
    Cover::Soft(coverage)
}
