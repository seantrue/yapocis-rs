//! float2 and float4 parameters (Yapocis3 B24): a `(..., lanes)` float32 host array, one vector
//! per kernel element, on every backend compiled in and present. Sizes (`sizeof`), `out_like`
//! shapes and the default global size count vectors.
//!
//! `tests/data/vectest` is Yapocis3's own bundle of its B24 test interface
//! (`tests/backend/test_vector_types.py`), written by `yapocis-tools bundle --project-only`, so
//! this also checks that the two agree on the manifest's `lanes`:
//!
//! ```text
//! kernel lane_sum(in float4 v, out_like float v, sizeof v);   // x + 10y + 100z + 1000w
//! kernel scale2(in float2 v, out_like v, float s, sizeof v);  // v * s
//! ```

use std::path::PathBuf;
#[cfg(feature = "rustcpu")]
use yapocis_rt::cpu::{kernels, Args, Kernel};
use yapocis_rt::{
    available_backends, Backend, CallArg, CallOptions, DType, Device, HostView, Manifest,
};

const NAME: &str = "vectest_b24";

fn bundle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/vectest")
}

// The CPU ports, as the OpenCL kernels read them: the arrays are flat floats.
#[cfg(feature = "rustcpu")]
fn lane_sum(args: &Args) {
    let v = args.input::<f32>(0);
    let mut out = args.output::<f32>(1);
    let n = args.int(2) as usize;
    for i in 0..args.global_size().min(n) {
        out[i] = v[4 * i] + 10.0 * v[4 * i + 1] + 100.0 * v[4 * i + 2] + 1000.0 * v[4 * i + 3];
    }
}

#[cfg(feature = "rustcpu")]
fn scale2(args: &Args) {
    let v = args.input::<f32>(0);
    let mut out = args.output::<f32>(1);
    let s = args.float(2);
    let n = args.int(3) as usize;
    for i in 0..args.global_size().min(n) {
        out[2 * i] = v[2 * i] * s;
        out[2 * i + 1] = v[2 * i + 1] * s;
    }
}

#[cfg(feature = "rustcpu")]
fn ports(_name: &str, _source: &str) -> Result<Vec<(String, Kernel)>, String> {
    Ok(vec![
        ("lane_sum".to_string(), Box::new(lane_sum) as Kernel),
        ("scale2".to_string(), Box::new(scale2) as Kernel),
    ])
}

fn vectors(n: usize, lanes: usize) -> Vec<f32> {
    (0..n * lanes).map(|i| ((i * 7 + 3) % 9) as f32).collect()
}

fn run(backend: Backend) {
    let device = match Device::open(backend, None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping {backend:?}: {e}");
            return;
        }
    };
    #[cfg(feature = "rustcpu")]
    kernels::register(NAME, ports);
    let manifest = Manifest::from_path(bundle_dir().join("manifest.json")).unwrap();
    let entry = manifest.interface(NAME).unwrap();
    let program = device.load_from_bundle(bundle_dir(), entry).unwrap();
    println!("{backend:?}: {}", device.name());

    for n in [1usize, 37, 1000] {
        // float4 in, float out: out_like of another type drops the lane axis
        let v = vectors(n, 4);
        let shape = [n, 4];
        let mut args = [CallArg::In(HostView::of(&v, &shape))];
        let out = program
            .call("lane_sum", &mut args, &CallOptions::default())
            .unwrap();
        let (oshape, dtype, data) = out.into_host().expect("host output");
        assert_eq!(
            (oshape.as_slice(), dtype),
            (&[n][..], DType::Float32),
            "{backend:?} lane_sum n={n}"
        );
        let got: &[f32] = bytemuck::cast_slice(data.as_bytes());
        let want: Vec<f32> = v
            .chunks(4)
            .map(|c| c[0] + 10.0 * c[1] + 100.0 * c[2] + 1000.0 * c[3])
            .collect();
        assert_eq!(got, &want[..], "{backend:?} lane_sum n={n}");
    }

    // float2 in, float2 out: out_like of the same type keeps the lane axis
    let n = 53;
    let v = vectors(n, 2);
    let shape = [n, 2];
    let mut args = [CallArg::In(HostView::of(&v, &shape)), CallArg::Scalar(2.5)];
    let out = program
        .call("scale2", &mut args, &CallOptions::default())
        .unwrap();
    let (oshape, _, data) = out.into_host().expect("host output");
    assert_eq!(oshape, vec![n, 2], "{backend:?} scale2");
    let got: &[f32] = bytemuck::cast_slice(data.as_bytes());
    let want: Vec<f32> = v.iter().map(|x| x * 2.5).collect();
    assert_eq!(got, &want[..], "{backend:?} scale2");

    // a last axis that is not the lane count is refused
    let bad = vec![0f32; 8 * 3];
    let mut args = [CallArg::In(HostView::of(&bad, &[8, 3]))];
    let err = program
        .call("lane_sum", &mut args, &CallOptions::default())
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("float4 array has 4 as its last axis"),
        "{backend:?}: {err}"
    );
}

#[test]
fn vector_parameters_on_every_backend() {
    let backends = available_backends();
    assert!(!backends.is_empty());
    for backend in backends {
        run(backend);
    }
}
