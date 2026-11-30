//! `colorspace.cl`: HLS, CIE L*a*b*, CIE L*u*v* and YCrCb to and from
//! sRGB-encoded RGB, on planar or interleaved images, and the sRGB transfer
//! curve.
//!
//! The OpenCL text is scalar and single precision throughout (every literal
//! has an `f`), so the ports are plain `f32` arithmetic in the same order.
//! The literals are the OpenCL text's, digit for digit. `pow` and `cbrt` are
//! the host's `powf` and `cbrt`, so Lab, Luv and the sRGB curve can differ
//! from another machine's in the last bits.
#![allow(clippy::excessive_precision)]

use super::hsi::{interleaved, planar};
use crate::cpu::{par, Args};

pub const KERNELS: super::Table = &[
    ("rgb2hls", |a| planar(a, rgb_to_hls)),
    ("hls2rgb", |a| planar(a, hls_to_rgb)),
    ("rgb2lab", |a| planar(a, rgb_to_lab)),
    ("lab2rgb", |a| planar(a, lab_to_rgb)),
    ("rgb2luv", |a| planar(a, rgb_to_luv)),
    ("luv2rgb", |a| planar(a, luv_to_rgb)),
    ("rgb2ycrcb", |a| planar(a, rgb_to_ycrcb)),
    ("ycrcb2rgb", |a| planar(a, ycrcb_to_rgb)),
    ("rgb2hls3", |a| {
        interleaved(a, |p| rgb_to_hls([p[0], p[1], p[2]]))
    }),
    ("hls2rgb3", |a| {
        interleaved(a, |p| hls_to_rgb([p[0], p[1], p[2]]))
    }),
    ("rgb2lab3", |a| {
        interleaved(a, |p| rgb_to_lab([p[0], p[1], p[2]]))
    }),
    ("lab2rgb3", |a| {
        interleaved(a, |p| lab_to_rgb([p[0], p[1], p[2]]))
    }),
    ("rgb2luv3", |a| {
        interleaved(a, |p| rgb_to_luv([p[0], p[1], p[2]]))
    }),
    ("luv2rgb3", |a| {
        interleaved(a, |p| luv_to_rgb([p[0], p[1], p[2]]))
    }),
    ("rgb2ycrcb3", |a| {
        interleaved(a, |p| rgb_to_ycrcb([p[0], p[1], p[2]]))
    }),
    ("ycrcb2rgb3", |a| {
        interleaved(a, |p| ycrcb_to_rgb([p[0], p[1], p[2]]))
    }),
    ("srgb_decode", |a| curve(a, srgb_decode)),
    ("srgb_encode", |a| curve(a, srgb_encode)),
];

/// `srgb_decode(float* input, float* output)` and `srgb_encode`: one value
/// per work item.
fn curve(a: &Args, f: fn(f32) -> f32) {
    let input = a.input::<f32>(0);
    let mut output = a.output::<f32>(1);
    let n = a.global_size();
    par::map(&mut output[..n], |i| f(input[i]));
}

/// `cs_srgb_decode`. `fmax(v, 0)` is `v.max(0.0)`: both give 0 for a NaN.
fn srgb_decode(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// `cs_srgb_encode`.
fn srgb_encode(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(0.416666667) - 0.055
    }
}

/// `cs_rgb2hls`: hue in turns, lightness, saturation.
fn rgb_to_hls([r, g, b]: [f32; 3]) -> [f32; 3] {
    let mx = r.max(g.max(b));
    let mn = r.min(g.min(b));
    let sum = mx + mn;
    let d = mx - mn;
    let mut h = 0.0;
    let mut s = 0.0;
    if d > 0.0 {
        s = d / if sum <= 1.0 { sum } else { 2.0 - sum };
        h = if mx == r {
            (g - b) / d
        } else if mx == g {
            2.0 + (b - r) / d
        } else {
            4.0 + (r - g) / d
        };
        h /= 6.0;
        if h < 0.0 {
            h += 1.0;
        }
        if h >= 1.0 {
            h -= 1.0;
        }
    }
    [h, 0.5 * sum, s]
}

/// `cs_hue_ramp`. `fmin(fmax(x, 0), 1)` gives 0 for a NaN, where `clamp` would
/// pass the NaN on.
#[allow(clippy::manual_clamp)]
fn hue_ramp(h: f32) -> f32 {
    let t = h - h.floor();
    ((t * 6.0 - 3.0).abs() - 1.0).max(0.0).min(1.0)
}

/// `cs_hls2rgb`.
fn hls_to_rgb([h, l, s]: [f32; 3]) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    [
        l + c * (hue_ramp(h) - 0.5),
        l + c * (hue_ramp(h + 0.666666667) - 0.5),
        l + c * (hue_ramp(h + 0.333333333) - 0.5),
    ]
}

const XN: f32 = 0.95047;
const YN: f32 = 1.0000001;
const ZN: f32 = 1.08883;
const INV_XN: f32 = 1.05211106;
const INV_YN: f32 = 0.9999999;
const INV_ZN: f32 = 0.918417016;

/// `cs_rgb2xyz`: sRGB-encoded RGB to CIE XYZ (D65).
fn rgb_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(srgb_decode);
    [
        0.4124564 * r + 0.3575761 * g + 0.1804375 * b,
        0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
        0.0193339 * r + 0.1191920 * g + 0.9503041 * b,
    ]
}

/// `cs_xyz2rgb`.
fn xyz_to_rgb([x, y, z]: [f32; 3]) -> [f32; 3] {
    [
        srgb_encode(3.24045484 * x - 1.53713885 * y - 0.498531547 * z),
        srgb_encode(-0.96926639 * x + 1.87601093 * y + 0.0415560823 * z),
        srgb_encode(0.0556434196 * x - 0.204025854 * y + 1.05722516 * z),
    ]
}

const LAB_EPS: f32 = 0.00885645168;
const LAB_KAPPA: f32 = 903.296296;
const LAB_DELTA: f32 = 0.206896552;
const UN: f32 = 0.197839809;
const VN: f32 = 0.468336313;

/// `cs_lab_f`.
fn lab_f(t: f32) -> f32 {
    if t > LAB_EPS {
        t.cbrt()
    } else {
        (LAB_KAPPA * t + 16.0) / 116.0
    }
}

/// `cs_lab_l`.
fn lab_l(t: f32, f: f32) -> f32 {
    if t > LAB_EPS {
        116.0 * f - 16.0
    } else {
        LAB_KAPPA * t
    }
}

/// `cs_lab_finv`.
fn lab_finv(f: f32, linear: f32) -> f32 {
    if f > LAB_DELTA {
        f * f * f
    } else {
        linear / LAB_KAPPA
    }
}

/// `cs_rgb2lab`.
fn rgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = rgb_to_xyz(rgb);
    let yr = y * INV_YN;
    let fx = lab_f(x * INV_XN);
    let fy = lab_f(yr);
    let fz = lab_f(z * INV_ZN);
    [lab_l(yr, fy), 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// `cs_lab2rgb`.
fn lab_to_rgb([l, a, b]: [f32; 3]) -> [f32; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    xyz_to_rgb([
        lab_finv(fx, l + 0.232 * a) * XN,
        lab_finv(fy, l) * YN,
        lab_finv(fz, l - 0.58 * b) * ZN,
    ])
}

/// `cs_rgb2luv`.
fn rgb_to_luv(rgb: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = rgb_to_xyz(rgb);
    let yr = y * INV_YN;
    let l = lab_l(yr, lab_f(yr));
    let d = x + 15.0 * y + 3.0 * z;
    let mut u = 0.0;
    let mut v = 0.0;
    if d > 0.0 {
        u = 13.0 * l * (4.0 * x / d - UN);
        v = 13.0 * l * (9.0 * y / d - VN);
    }
    [l, u, v]
}

/// `cs_luv2rgb`.
fn luv_to_rgb([l, u, v]: [f32; 3]) -> [f32; 3] {
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    if l > 0.0 {
        let up = u / (13.0 * l) + UN;
        let vp = v / (13.0 * l) + VN;
        y = lab_finv((l + 16.0) / 116.0, l) * YN;
        if vp != 0.0 {
            x = y * 9.0 * up / (4.0 * vp);
            z = y * (12.0 - 3.0 * up - 20.0 * vp) / (4.0 * vp);
        }
    }
    xyz_to_rgb([x, y, z])
}

/// `cs_rgb2ycrcb`: Y, Cr, Cb.
fn rgb_to_ycrcb([r, g, b]: [f32; 3]) -> [f32; 3] {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    [y, (r - y) * 0.713266762 + 0.5, (b - y) * 0.564334086 + 0.5]
}

/// `cs_ycrcb2rgb`.
fn ycrcb_to_rgb([y, cr, cb]: [f32; 3]) -> [f32; 3] {
    let cr = cr - 0.5;
    let cb = cb - 0.5;
    [
        y + 1.402 * cr,
        y - 0.714136286 * cr - 0.344136286 * cb,
        y + 1.772 * cb,
    ]
}
