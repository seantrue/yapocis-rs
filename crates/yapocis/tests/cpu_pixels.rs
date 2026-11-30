//! The CPU ports of the pixel kernels the parity fixtures do not cover
//! (`hsi.rgb2hsi`/`hsi2rgb`, `audio.fused_vad_features`, `colormath` on
//! more transforms, `colorspace`) against OpenCL and Metal on this machine. Skips when the
//! CPU backend or both GPU backends are absent.

use ndarray::{Array1, Array2, ArrayD};
use yapocis::interfaces::audio::Audio;
use yapocis::interfaces::colormath::Colormath;
use yapocis::interfaces::colorspace::Colorspace;
use yapocis::interfaces::hsi::Hsi;
use yapocis::{available_backends, Backend, Device};

mod common;

/// The CPU device and every GPU reference that opens here.
fn devices() -> Option<(Device, Vec<Device>)> {
    let backends = available_backends();
    if !backends.contains(&Backend::RustCpu) {
        eprintln!("skipping: the CPU backend is not compiled in");
        return None;
    }
    let cpu = Device::open(Backend::RustCpu, None).unwrap();
    let refs: Vec<Device> = backends
        .into_iter()
        .filter(|b| matches!(b, Backend::Ocl | Backend::Metal))
        .filter_map(|b| Device::open(b, None).ok())
        .collect();
    if refs.is_empty() {
        eprintln!("skipping: no OpenCL or Metal device to compare with");
        return None;
    }
    Some((cpu, refs))
}

fn close(label: &str, got: &ArrayD<f32>, want: &ArrayD<f32>, tol: f64) {
    assert_eq!(got.shape(), want.shape(), "{label}");
    common::allclose_f32(got.as_slice().unwrap(), want.as_slice().unwrap(), tol, tol)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
}

/// Deterministic values in `[0, 1)` (a 64-bit LCG, top 24 bits).
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

#[test]
fn planar_hsi_matches_gpu() {
    let Some((cpu, refs)) = devices() else { return };
    let n = 4096;
    let [r, g, b] = [1, 2, 3].map(|s| Array1::from_vec(values(n, s)).into_dyn());
    let c = Hsi::load(&cpu).unwrap();
    let (h, s, i) = c.rgb2hsi(&r.view(), &g.view(), &b.view()).unwrap();
    let back = c.hsi2rgb(&h.view(), &s.view(), &i.view()).unwrap();
    for device in refs {
        let k = Hsi::load(&device).unwrap();
        let (wh, ws, wi) = k.rgb2hsi(&r.view(), &g.view(), &b.view()).unwrap();
        for (name, got, want) in [("h", &h, &wh), ("s", &s, &ws), ("i", &i, &wi)] {
            close(&format!("{device:?} rgb2hsi {name}"), got, want, 1e-5);
        }
        let wback = k.hsi2rgb(&h.view(), &s.view(), &i.view()).unwrap();
        for (name, got, want) in [
            ("r", &back.0, &wback.0),
            ("g", &back.1, &wback.1),
            ("b", &back.2, &wback.2),
        ] {
            close(&format!("{device:?} hsi2rgb {name}"), got, want, 1e-5);
        }
    }
}

#[test]
fn colormath_transforms_match_gpu() {
    let Some((cpu, refs)) = devices() else { return };
    let pixels = Array2::from_shape_vec((1024, 3), values(3 * 1024, 7))
        .unwrap()
        .into_dyn();
    let c = Colormath::load(&cpu).unwrap();
    for device in refs {
        let k = Colormath::load(&device).unwrap();
        for id in [0, 13, 27, 45] {
            let opts = yapocis::rt::CallOptions {
                global: Some(vec![1024]),
                ..Default::default()
            };
            let got = yapocis::host::one_output::<f32>(
                c.transform_with(&opts, &pixels.view(), id).unwrap(),
            )
            .unwrap();
            let want = yapocis::host::one_output::<f32>(
                k.transform_with(&opts, &pixels.view(), id).unwrap(),
            )
            .unwrap();
            close(&format!("{device:?} transform {id}"), &got, &want, 1e-5);
        }
    }
}

/// Every colorspace conversion, on planes: the CPU port against each GPU.
/// Lab and Luv run to 100, and their cube roots and powers come from each
/// device's maths library, so their tolerance is wider.
#[test]
fn colorspace_matches_gpu() {
    let Some((cpu, refs)) = devices() else { return };
    let n = 4096;
    let mut rgb = [1, 2, 3].map(|s| values(n, s));
    // Black, white, the primaries, a grey, and colours below the curves' knees.
    let named = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.5],
        [0.01, 0.002, 0.03],
    ];
    for (i, colour) in named.iter().enumerate() {
        for c in 0..3 {
            rgb[c][i] = colour[c];
        }
    }
    let [r, g, b] = rgb.map(|v| Array1::from_vec(v).into_dyn());
    let c = Colorspace::load(&cpu).unwrap();
    type Planes = (ArrayD<f32>, ArrayD<f32>, ArrayD<f32>);
    type Convert = fn(&Colorspace, &ArrayD<f32>, &ArrayD<f32>, &ArrayD<f32>) -> Planes;
    let spaces: [(&str, Convert, Convert, f64, f64); 4] = [
        (
            "hls",
            |k, a, b, c| k.rgb2hls(&a.view(), &b.view(), &c.view()).unwrap(),
            |k, a, b, c| k.hls2rgb(&a.view(), &b.view(), &c.view()).unwrap(),
            1e-5,
            1e-5,
        ),
        (
            "lab",
            |k, a, b, c| k.rgb2lab(&a.view(), &b.view(), &c.view()).unwrap(),
            |k, a, b, c| k.lab2rgb(&a.view(), &b.view(), &c.view()).unwrap(),
            2e-4,
            2e-5,
        ),
        (
            "luv",
            |k, a, b, c| k.rgb2luv(&a.view(), &b.view(), &c.view()).unwrap(),
            |k, a, b, c| k.luv2rgb(&a.view(), &b.view(), &c.view()).unwrap(),
            4e-4,
            4e-5,
        ),
        (
            "ycrcb",
            |k, a, b, c| k.rgb2ycrcb(&a.view(), &b.view(), &c.view()).unwrap(),
            |k, a, b, c| k.ycrcb2rgb(&a.view(), &b.view(), &c.view()).unwrap(),
            1e-5,
            1e-5,
        ),
    ];
    for (space, forward, inverse, forward_tol, inverse_tol) in spaces {
        let there = forward(&c, &r, &g, &b);
        let back = inverse(&c, &there.0, &there.1, &there.2);
        for (name, got, want) in [("r", &back.0, &r), ("g", &back.1, &g), ("b", &back.2, &b)] {
            close(
                &format!("cpu {space} round trip {name}"),
                got,
                want,
                inverse_tol,
            );
        }
        for device in &refs {
            let k = Colorspace::load(device).unwrap();
            let want = forward(&k, &r, &g, &b);
            for (i, (got, want)) in [
                (&there.0, &want.0),
                (&there.1, &want.1),
                (&there.2, &want.2),
            ]
            .into_iter()
            .enumerate()
            {
                close(
                    &format!("{device:?} rgb2{space} {i}"),
                    got,
                    want,
                    forward_tol,
                );
            }
            let want = inverse(&k, &there.0, &there.1, &there.2);
            for (i, (got, want)) in [(&back.0, &want.0), (&back.1, &want.1), (&back.2, &want.2)]
                .into_iter()
                .enumerate()
            {
                close(
                    &format!("{device:?} {space}2rgb {i}"),
                    got,
                    want,
                    inverse_tol,
                );
            }
        }
    }
    // The sRGB curve, including values outside 0..1.
    let wide =
        Array1::from_vec(values(n, 5).into_iter().map(|v| v * 1.4 - 0.2).collect()).into_dyn();
    let linear = c.srgb_decode(&wide.view()).unwrap();
    let encoded = c.srgb_encode(&wide.view()).unwrap();
    assert!(linear
        .iter()
        .zip(wide.iter())
        .all(|(l, v)| *v >= 0.0 || *l == 0.0));
    for device in &refs {
        let k = Colorspace::load(device).unwrap();
        close(
            &format!("{device:?} srgb_decode"),
            &linear,
            &k.srgb_decode(&wide.view()).unwrap(),
            2e-6,
        );
        close(
            &format!("{device:?} srgb_encode"),
            &encoded,
            &k.srgb_encode(&wide.view()).unwrap(),
            2e-6,
        );
    }
}

#[test]
fn fused_vad_features_match_gpu() {
    let Some((cpu, refs)) = devices() else { return };
    let (height, width) = (64usize, 300usize);
    let spec = Array2::from_shape_vec((height, width), values(height * width, 11))
        .unwrap()
        .into_dyn();
    let run = |device: &Device, lower: i32, upper: i32| {
        let mut features = Array1::<f32>::zeros(width).into_dyn();
        Audio::load(device)
            .unwrap()
            .fused_vad_features(
                &spec.view(),
                lower,
                upper,
                width as i32,
                height as i32,
                &mut features.view_mut(),
            )
            .unwrap();
        features
    };
    for (lower, upper) in [(4, 40), (-3, 70), (10, 10)] {
        let got = run(&cpu, lower, upper);
        for device in &refs {
            close(
                &format!("{device:?} band {lower}..{upper}"),
                &got,
                &run(device, lower, upper),
                1e-4,
            );
        }
    }
}
