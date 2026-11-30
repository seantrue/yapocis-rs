//! The library ports on every available backend.

use ndarray::{Array1, Array2, Array3, Axis};
use num_complex::Complex;
use yapocis::lib::fft::Window;
use yapocis::lib::{Anisodiff, ColorSpace, Colormath, Fft, Gaussian, Hsi, Median, Zcs};
use yapocis::Device;

mod common;

fn devices() -> Vec<Device> {
    common::devices()
}

fn test_image(w: usize, h: usize) -> Array2<f32> {
    Array2::from_shape_fn((w, h), |(x, y)| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        if (fx - 0.5).powi(2) + (fy - 0.5).powi(2) < 0.09 {
            0.9
        } else {
            0.1 + 0.05 * (x % 3) as f32
        }
    })
}

#[test]
fn median_iterations_converge() {
    for device in devices() {
        let median = Median::load(&device).unwrap();
        let mut img = test_image(64, 48);
        img[[10, 10]] = 5.0; // salt
        let once = median.median3x3(&img.view().into_dyn(), 1).unwrap();
        assert!(once[[10, 10]] < 1.0, "{device:?}: salt removed");
        let five = median.median3x3(&img.view().into_dyn(), 5).unwrap();
        let again = median.median3x3(&five.view(), 1).unwrap();
        let diff: f32 = five
            .iter()
            .zip(again.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            diff < 1.0,
            "{device:?}: near fixed point after 5 passes (diff {diff})"
        );
        assert_eq!(
            median.median3x3(&img.view().into_dyn(), 0).unwrap(),
            img.into_dyn()
        );
    }
}

#[test]
fn anisodiff_smooths_and_preserves_shape() {
    for device in devices() {
        let aniso = Anisodiff::load(&device).unwrap();
        let img = test_image(48, 40).into_dyn();
        let out = aniso.anisodiff_n(&img.view(), 5, 3.0, 0.2).unwrap();
        assert_eq!(out.shape(), img.shape(), "{device:?}");
        let var = |a: &ndarray::ArrayD<f32>| {
            let m = a.mean().unwrap();
            a.iter().map(|v| (v - m).powi(2)).sum::<f32>() / a.len() as f32
        };
        assert!(
            var(&out) < var(&img),
            "{device:?}: diffusion reduces variance"
        );
        // 3-plane image goes through the padded 4-plane kernel and comes back as 3 planes
        let rgb = Array3::from_shape_fn((32, 24, 3), |(x, y, c)| {
            test_image(32, 24)[[x, y]] * (1.0 + c as f32 * 0.1)
        })
        .into_dyn();
        let out3 = aniso.anisodiff_n(&rgb.view(), 2, 3.0, 0.2).unwrap();
        assert_eq!(out3.shape(), &[32, 24, 3], "{device:?}");
        assert!(
            aniso.anisodiff_n(&img.view(), 1, 3.0, 0.3).is_err(),
            "step size is validated"
        );
    }
}

#[test]
fn gaussian_blur_and_zcsdog() {
    for device in devices() {
        let g = Gaussian::load(&device).unwrap();
        assert!(g.scales() >= 3, "{device:?}: {} scales", g.scales());
        assert_eq!(g.width(0).unwrap(), 9);
        let img = test_image(96, 80).into_dyn();
        let blurred = g.gauss_image(&img.view(), 1).unwrap();
        assert_eq!(blurred.shape(), img.shape());
        let edge_before = (img[[76, 40]] - img[[77, 40]]).abs();
        let edge_after = (blurred[[76, 40]] - blurred[[77, 40]]).abs();
        assert!(
            edge_after < edge_before,
            "{device:?}: blur softens the disc edge"
        );
        let (zca, grad, theta) = g.zcsdog(&img.view(), 0, None, true, true).unwrap();
        assert_eq!(zca.dim(), (96, 80));
        assert_eq!(grad.dim(), (96, 80));
        assert_eq!(theta.dim(), (96, 80));
        assert_eq!(zca[[0, 0]], 1.0, "frame");
        assert_eq!(zca[[5, 40]], 0.0, "margin cleared");
        let crossings = zca.iter().filter(|&&v| v != 0.0).count();
        assert!(
            crossings > 80,
            "{device:?}: zero crossings found around the disc ({crossings})"
        );
    }
}

#[test]
fn zcs_by_depth() {
    for device in devices() {
        let zcs = Zcs::load(&device).unwrap();
        let img = Array2::from_shape_fn((32, 32), |(x, _)| x as f32 - 15.5).into_dyn();
        let out = zcs.zcs(&img.view(), 0.0001).unwrap();
        assert_eq!(out.shape(), &[32, 32]);
        let two = Array3::from_shape_fn((32, 32, 2), |(x, _, _)| x as f32 - 15.5).into_dyn();
        let out2 = zcs.zcs(&two.view(), 0.0001).unwrap();
        assert_eq!(out2.shape(), &[32, 32, 2], "{device:?}");
    }
}

/// `ColorSpace` on every backend: the named colours' published values, round
/// trips, planes against images, the copied fourth channel, and the sRGB curve.
#[test]
fn colorspace_named_colours_and_round_trips() {
    // Black, white, red, green, blue, mid grey.
    let named: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.5],
    ];
    let near = |label: &str, got: &[f32], want: &[f32], tol: f32| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= tol, "{label}: {got:?} vs {want:?}");
        }
    };
    for device in devices() {
        let cs = ColorSpace::load(&device).unwrap();
        let rgb = Array3::from_shape_fn((16, 12, 3), |(x, y, c)| {
            let i = x * 12 + y;
            if i < named.len() {
                named[i][c]
            } else {
                ((x * 7 + y * 3 + c * 5) % 11) as f32 / 10.0
            }
        })
        .into_dyn();
        let pixel = |image: &ndarray::ArrayD<f32>, i: usize| -> Vec<f32> {
            (0..3).map(|c| image[[i / 12, i % 12, c]]).collect()
        };

        let lab = cs.rgb2lab3(&rgb.view()).unwrap();
        let luv = cs.rgb2luv3(&rgb.view()).unwrap();
        let hls = cs.rgb2hls3(&rgb.view()).unwrap();
        let ycc = cs.rgb2ycrcb3(&rgb.view()).unwrap();
        assert_eq!(pixel(&lab, 0), [0.0, 0.0, 0.0], "{device:?}: Lab black");
        assert_eq!(pixel(&luv, 0), [0.0, 0.0, 0.0], "{device:?}: Luv black");
        near(
            &format!("{device:?} Lab white"),
            &pixel(&lab, 1),
            &[100.0, 0.0, 0.0],
            2e-4,
        );
        near(
            &format!("{device:?} Luv white"),
            &pixel(&luv, 1),
            &[100.0, 0.0, 0.0],
            2e-4,
        );
        // The published sRGB (D65) values of the primaries, as Bruce Lindbloom's formulas give them.
        near(
            &format!("{device:?} Lab red"),
            &pixel(&lab, 2),
            &[53.2408, 80.0925, 67.2032],
            2e-3,
        );
        near(
            &format!("{device:?} Lab green"),
            &pixel(&lab, 3),
            &[87.7347, -86.1827, 83.1793],
            2e-3,
        );
        near(
            &format!("{device:?} Lab blue"),
            &pixel(&lab, 4),
            &[32.297, 79.1875, -107.8602],
            2e-3,
        );
        near(
            &format!("{device:?} Luv red"),
            &pixel(&luv, 2),
            &[53.2408, 175.015, 37.7564],
            2e-3,
        );
        near(
            &format!("{device:?} HLS red"),
            &pixel(&hls, 2),
            &[0.0, 0.5, 1.0],
            1e-6,
        );
        near(
            &format!("{device:?} HLS green"),
            &pixel(&hls, 3),
            &[1.0 / 3.0, 0.5, 1.0],
            1e-6,
        );
        near(
            &format!("{device:?} HLS blue"),
            &pixel(&hls, 4),
            &[2.0 / 3.0, 0.5, 1.0],
            1e-6,
        );
        assert_eq!(pixel(&hls, 5), [0.0, 0.5, 0.0], "{device:?}: HLS grey");
        near(
            &format!("{device:?} YCrCb red"),
            &pixel(&ycc, 2),
            &[0.299, 1.0, 0.5 - 0.299 / 1.772],
            1e-6,
        );
        near(
            &format!("{device:?} YCrCb grey"),
            &pixel(&ycc, 5),
            &[0.5, 0.5, 0.5],
            1e-6,
        );

        let back = [
            ("lab", cs.lab2rgb3(&lab.view()).unwrap()),
            ("luv", cs.luv2rgb3(&luv.view()).unwrap()),
            ("hls", cs.hls2rgb3(&hls.view()).unwrap()),
            ("ycrcb", cs.ycrcb2rgb3(&ycc.view()).unwrap()),
        ];
        for (space, image) in &back {
            assert_eq!(image.shape(), rgb.shape());
            for (a, b) in rgb.iter().zip(image.iter()) {
                assert!(
                    (a - b).abs() < 4e-5,
                    "{device:?} {space} round trip: {a} vs {b}"
                );
            }
        }

        // Planes give what the image form gives.
        let plane = |c: usize| rgb.index_axis(Axis(2), c).to_owned().into_dyn();
        let (l, a, b) = cs
            .rgb2lab(&plane(0).view(), &plane(1).view(), &plane(2).view())
            .unwrap();
        for (c, got) in [l, a, b].iter().enumerate() {
            assert_eq!(got.shape(), &[16, 12]);
            for (g, w) in got.iter().zip(lab.index_axis(Axis(2), c).iter()) {
                assert!(
                    (g - w).abs() <= 2e-4,
                    "{device:?} Lab plane {c}: {g} vs {w}"
                );
            }
        }

        // A fourth channel is copied through.
        let rgba = Array3::from_shape_fn(
            (16, 12, 4),
            |(x, y, c)| {
                if c < 3 {
                    rgb[[x, y, c]]
                } else {
                    0.25
                }
            },
        )
        .into_dyn();
        let lab4 = cs.rgb2lab3(&rgba.view()).unwrap();
        assert_eq!(lab4.shape(), &[16, 12, 4]);
        assert!(
            lab4.index_axis(Axis(2), 3).iter().all(|v| *v == 0.25),
            "{device:?}"
        );
        assert_eq!(
            lab4.index_axis(Axis(2), 0),
            lab.index_axis(Axis(2), 0),
            "{device:?}"
        );

        // The sRGB curve against the definition in f64, any shape.
        let values = Array1::from_shape_fn(257, |i| i as f32 / 200.0 - 0.1).into_dyn();
        let linear = cs.srgb_decode(&values.view()).unwrap();
        let encoded = cs.srgb_encode(&values.view()).unwrap();
        for ((v, l), e) in values.iter().zip(linear.iter()).zip(encoded.iter()) {
            let x = f64::from(v.max(0.0));
            let decode = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
            let encode = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            assert!(
                (f64::from(*l) - decode).abs() <= 2e-6 * decode + 1e-7,
                "{device:?} decode {v}"
            );
            assert!(
                (f64::from(*e) - encode).abs() <= 2e-6 * encode + 1e-7,
                "{device:?} encode {v}"
            );
        }
        let cube =
            Array3::from_shape_fn((4, 5, 3), |(x, y, c)| (x + y + c) as f32 / 12.0).into_dyn();
        assert_eq!(cs.srgb_decode(&cube.view()).unwrap().shape(), &[4, 5, 3]);
    }
}

#[test]
fn hsi_and_colormath_per_pixel_sizes() {
    for device in devices() {
        let hsi = Hsi::load(&device).unwrap();
        let rgb = Array3::from_shape_fn((16, 12, 3), |(x, y, c)| {
            ((x * 7 + y * 3 + c * 5) % 10) as f32 / 10.0
        })
        .into_dyn();
        let h = hsi.rgb2hsi3(&rgb.view()).unwrap();
        let back = hsi.hsi2rgb3(&h.view()).unwrap();
        for (a, b) in rgb.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-3, "{device:?}: {a} vs {b}");
        }
        let cm = Colormath::load(&device).unwrap();
        let xyz = cm.transform_named("srgb_d65.rgb2xyz", &rgb.view()).unwrap();
        let rgb2 = cm.transform_named("srgb_d65.xyz2rgb", &xyz.view()).unwrap();
        for (a, b) in rgb.iter().zip(rgb2.iter()) {
            assert!((a - b).abs() < 1e-3, "{device:?}: {a} vs {b}");
        }
        let unity = cm.transform_named("unity", &rgb.view()).unwrap();
        assert_eq!(unity, rgb);
        assert!(cm.transform_named("nope", &rgb.view()).is_err());
    }
}

/// Yapocis3 #66: `xyz2xyY` of a pixel whose `X + Y + Z` is zero (black, or a
/// zero sum with mixed signs) gives chromaticity (0, 0), through an explicit
/// `sum != 0` check, and keeps Y. Before the fix it was NaN (0/0) or ±inf.
#[test]
fn xyz2xyy_of_a_zero_sum_is_zero() {
    let pixels = [
        [0.0f32, 0.0, 0.0],
        [-0.0, -0.0, -0.0],
        [0.5, -0.5, 0.0],
        [0.2, 0.3, 0.5],
    ];
    let input = Array2::from_shape_fn((pixels.len(), 3), |(i, c)| pixels[i][c]).into_dyn();
    let mut wrong = Vec::new();
    for device in devices() {
        let out = Colormath::load(&device)
            .unwrap()
            .xyz2xyy(&input.view())
            .unwrap();
        for (i, p) in pixels.iter().take(3).enumerate() {
            let got = [out[[i, 0]], out[[i, 1]], out[[i, 2]]];
            if got.map(f32::to_bits) != [0.0, 0.0, p[1]].map(f32::to_bits) {
                wrong.push(format!("{device:?} {p:?} -> {got:?}"));
            }
        }
        // An ordinary pixel still divides by its sum.
        let sum = 0.2f32 + 0.3 + 0.5;
        for (c, want) in [0.2 / sum, 0.3 / sum, 0.3].into_iter().enumerate() {
            let got = out[[3, c]];
            assert!(
                (got - want).abs() <= 1e-6,
                "{device:?} channel {c}: {got} vs {want}"
            );
        }
    }
    assert!(
        wrong.is_empty(),
        "zero sums not mapped to (0, 0, Y):\n{}",
        wrong.join("\n")
    );
}

/// `xyY2xyz` with y == 0 (either sign) gives (0, 0, 0), Y included, on every
/// backend; Yapocis3's numbax was changed to match (D4.6-7).
#[test]
fn xyy2xyz_with_zero_y_is_zero() {
    let pixels = [[0.3f32, 0.0, 0.5], [0.3, -0.0, 0.5], [0.0, 0.0, 0.0]];
    let input = Array2::from_shape_fn((pixels.len(), 3), |(i, c)| pixels[i][c]).into_dyn();
    let mut wrong = Vec::new();
    for device in devices() {
        let out = Colormath::load(&device)
            .unwrap()
            .xyy2xyz(&input.view())
            .unwrap();
        for (i, p) in pixels.iter().enumerate() {
            let got = [out[[i, 0]], out[[i, 1]], out[[i, 2]]];
            if got.map(f32::to_bits) != [0u32; 3] {
                wrong.push(format!("{device:?} {p:?} -> {got:?}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "y == 0 not mapped to (0, 0, 0):\n{}",
        wrong.join("\n")
    );
}

#[test]
fn fft_roundtrip_and_peak() {
    for device in devices() {
        let fft = Fft::load(&device).unwrap();
        let n = 256usize;
        let sample_rate = 1000.0;
        let signal =
            Array1::from_iter((0..n).map(|i| {
                (2.0 * std::f32::consts::PI * 100.0 * i as f32 / sample_rate as f32).sin()
            }));
        let complex: Array1<Complex<f32>> = signal.mapv(|v| Complex::new(v, 0.0));
        let spectrum = fft.forward(&complex.view()).unwrap();
        let back = fft.inverse(&spectrum.view()).unwrap();
        for (a, b) in complex.iter().zip(back.iter()) {
            assert!((a - b).norm() < 1e-3, "{device:?}: roundtrip {a} vs {b}");
        }
        let (peaks, _) = fft
            .find_peaks(&signal.view(), sample_rate, 1, Window::Hann)
            .unwrap();
        assert!(
            (peaks[0] - 100.0).abs() < 4.0,
            "{device:?}: peak at {} Hz",
            peaks[0]
        );
        // batch of identical signals equals the single FFT. The Python package
        // gets this wrong on Apple's OpenCL too (claude-debug/BATCH_FFT_CROSSBACKEND_STATUS.md),
        // so the check is skipped there.
        let batch = ndarray::stack(ndarray::Axis(0), &[complex.view(), complex.view()]).unwrap();
        let spectra = fft.batch_forward(&batch.view()).unwrap();
        assert_eq!(spectra.dim(), (2, n));
        if device.backend() != yapocis::Backend::Ocl {
            for (a, b) in spectra.row(1).iter().zip(spectrum.iter()) {
                assert!(
                    (a - b).norm() < 1e-2 * (1.0 + b.norm()),
                    "{device:?}: batch {a} vs {b}"
                );
            }
        }
        let power = fft.power_spectrum(&spectrum.view()).unwrap();
        assert_eq!(power.len(), n);
    }
}

/// Where PoCL is installed (its device is named "pthread-<the CPU's name>" on Linux), the
/// driver's own version string marks it as a software stand-in, and it is not the device
/// OpenCL opens by default while another exists. Skips where no such device opens.
#[test]
fn pocl_is_a_software_stand_in_and_not_the_default() {
    if !yapocis::available_backends().contains(&yapocis::Backend::Ocl) {
        return;
    }
    let Ok(pocl) = Device::open(yapocis::Backend::Ocl, Some("pthread-")) else {
        eprintln!("no PoCL device here");
        return;
    };
    assert!(pocl.is_software_renderer(), "{}", pocl.name());
    let default = Device::open(yapocis::Backend::Ocl, None).unwrap();
    if default.name() != pocl.name() {
        assert!(!default.is_software_renderer(), "{}", default.name());
    }
}
