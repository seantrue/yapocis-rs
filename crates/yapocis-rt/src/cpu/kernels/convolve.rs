//! The convolution families: `convolve.mako` (one kernel and its `_fast`
//! form per variant), `convolves.mako` (many named 1-D kernels) and
//! `convolvesep.mako` (separable Gaussians: a main kernel and `_h`/`_v`).
//!
//! Their weights are rendered into the OpenCL text as unrolled lines such as
//! `sum = sum + a[i+(-1)] * 0.3333333333;`, so the CPU backend reads them
//! back from the source it is given, bundled or generated at run time by
//! `yapocis::lib::convolve`. Yapocis3 writes the weights as `float` literals
//! (`0.25f`, since its single-precision literals change), so each step
//! `sum = sum + a[k] * w` is computed in `f32`. A source written before that
//! has `double` literals (`0.25`): its steps are computed in `f64` and rounded
//! to `float` when stored, as the C does. Each kernel follows its own text.

use crate::cpu::{par, Args};

/// A kernel's weights as its source writes them.
#[derive(Clone, Debug, PartialEq)]
struct Weights {
    /// The values; a `float` literal's is its `f32` value, exactly.
    values: Vec<f64>,
    /// `float` literals (`0.25f`) rather than `double` ones (`0.25`).
    single: bool,
}

/// The kernels in an OpenCL source, in order, with the weights of each: the
/// literals on its first run of lines that index `a[i+(`.
fn parse(source: &str) -> Result<Vec<(String, Weights)>, String> {
    let mut kernels = Vec::new();
    for chunk in source.split("__kernel").skip(1) {
        let Some(void) = chunk.find("void ") else {
            continue;
        };
        let rest = &chunk[void + 5..];
        let name = rest[..rest.find('(').ok_or("kernel without '('")?].trim();
        let mut weights = Vec::new();
        let mut single = None;
        for line in chunk.lines() {
            if !line.contains("a[i+(") {
                if weights.is_empty() {
                    continue;
                }
                break; // the end of the first run of weight lines
            }
            // `... a[i+(off)] * <weight>;` or `... a[i+(off)] * <weight> : 0.0f;`
            let after = &line[line
                .rfind("] * ")
                .ok_or_else(|| format!("{name}: {line}"))?
                + 4..];
            let literal = after.split([';', ' ']).next().unwrap_or("");
            let bad = |e: std::num::ParseFloatError| format!("{name}: weight {literal:?}: {e}");
            // A `float` literal is parsed as f32 directly: through f64 it could round twice.
            let (w, is_single) = match literal.strip_suffix(['f', 'F']) {
                Some(digits) => (digits.parse::<f32>().map_err(bad)? as f64, true),
                None => (literal.parse::<f64>().map_err(bad)?, false),
            };
            if *single.get_or_insert(is_single) != is_single {
                return Err(format!("{name}: mixes float and double weight literals"));
            }
            weights.push(w);
        }
        let single = single.unwrap_or(false);
        kernels.push((
            name.to_string(),
            Weights {
                values: weights,
                single,
            },
        ));
    }
    if kernels.is_empty() {
        return Err("no kernels in the OpenCL source".into());
    }
    Ok(kernels)
}

/// `sum + x * w` as OpenCL C computes it: in `float` with a `float` literal
/// `w`, in `double` (rounded to `float` when stored) with a `double` one.
fn step(sum: f32, x: f32, w: f64, single: bool) -> f32 {
    if single {
        sum + x * w as f32
    } else {
        (sum as f64 + x as f64 * w) as f32
    }
}

// ---------------------------------------------------------------------------
// convolve.mako and convolves.mako
// ---------------------------------------------------------------------------

/// The kernels of a `convolve` variant or of `convolves`.
pub fn one_dimensional(source: &str) -> Result<Vec<(String, super::Kernel)>, String> {
    let parsed = parse(source)?;
    let weights_of = |name: &str| {
        parsed
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, w)| w.clone())
            .ok_or_else(|| format!("{name}: no weights"))
    };
    let mut out: Vec<(String, super::Kernel)> = Vec::new();
    for (name, weights) in &parsed {
        if let Some(base) = name.strip_suffix("_fast") {
            // The _fast body repeats its base kernel's weights.
            let w = weights_of(base)?;
            out.push((name.clone(), Box::new(move |a: &Args| convolve_fast(a, &w))));
        } else {
            let w = weights.clone();
            out.push((name.clone(), Box::new(move |a: &Args| convolve(a, &w))));
        }
    }
    Ok(out)
}

/// `NAME(int width, float* a, float* ret)`: a centred 1-D convolution that
/// leaves zeros where the window would leave the array. Note the strict
/// `i > left`, which also zeroes `ret[left]`.
fn convolve(args: &Args, weights: &Weights) {
    let width = args.int(0) as i64;
    let a = args.input::<f32>(1);
    let mut ret = args.output::<f32>(2);
    let left = (weights.values.len() / 2) as i64;
    let right = width - left;
    par::map(&mut ret[..args.global_size()], |i| {
        let i = i as i64;
        let mut sum = 0f32;
        if i > left && i < right {
            for (k, &w) in weights.values.iter().enumerate() {
                sum = step(sum, a[(i + k as i64 - left) as usize], w, weights.single);
            }
        }
        sum
    });
}

/// `NAME_fast(int width, float* a, float* ret, int chunk)`: work item `g`
/// computes `ret[g*chunk .. g*chunk+chunk-1]`, each pixel exactly as `NAME`
/// does, and stops at `width`; a `chunk` below 1 counts as 1 (Yapocis3 #80).
/// Any global size of at least `ceil(width / chunk)` covers every pixel.
fn convolve_fast(args: &Args, weights: &Weights) {
    let width = args.int(0) as i64;
    let a = args.input::<f32>(1);
    let mut ret = args.output::<f32>(2);
    let n = (args.int(3) as i64).max(1);
    let left = (weights.values.len() / 2) as i64;
    let right = width - left;
    for g in 0..args.global_size() as i64 {
        for j in 0..n {
            let i = g * n + j;
            if i >= width {
                break;
            }
            let mut sum = 0f32;
            if i > left && i < right {
                for (k, &w) in weights.values.iter().enumerate() {
                    sum = step(sum, a[(i + k as i64 - left) as usize], w, weights.single);
                }
            }
            ret[i as usize] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// convolvesep.mako
// ---------------------------------------------------------------------------

/// The kernels of `convolvesep` (bundled or generated): `NAME`, `NAME_h`, `NAME_v`.
pub fn separable(source: &str) -> Result<Vec<(String, super::Kernel)>, String> {
    let mut out: Vec<(String, super::Kernel)> = Vec::new();
    for (name, weights) in parse(source)? {
        let kernel: super::Kernel = if name.ends_with("_h") {
            Box::new(move |a: &Args| separable_pass(a, &weights, Pass::Horizontal))
        } else if name.ends_with("_v") {
            Box::new(move |a: &Args| separable_pass(a, &weights, Pass::Vertical))
        } else {
            Box::new(move |a: &Args| separable_main(a, &weights))
        };
        out.push((name, kernel));
    }
    Ok(out)
}

/// `NAME(int vertical, int width, int height, float* a, float* ret)`.
///
/// The image is addressed `i = x * height + y`. With `vertical == 0` the
/// taps step by `height` (along x) and the test is on the flat index:
/// `margin * height < i < n - margin * height`; with `vertical != 0` they
/// step by 1 and the test is `margin < i < n - margin`.
fn separable_main(args: &Args, weights: &Weights) {
    let vertical = args.int(0) != 0;
    let width = args.int(1) as i64;
    let height = args.int(2) as i64;
    let a = args.input::<f32>(3);
    let mut ret = args.output::<f32>(4);
    let n = width * height;
    let margin = (weights.values.len() / 2) as i64;
    let (stride, low, high) = if vertical {
        (1, margin, n - margin)
    } else {
        (height, margin * height, n - margin * height)
    };
    par::map(&mut ret[..args.global_size()], |i| {
        let i = i as i64;
        let mut sum = 0f32;
        if low < i && i < high {
            for (k, &w) in weights.values.iter().enumerate() {
                let off = (k as i64 - margin) * stride;
                sum = step(sum, a[(i + off) as usize], w, weights.single);
            }
        }
        sum
    });
}

enum Pass {
    Horizontal,
    Vertical,
}

/// `NAME_h` / `NAME_v(int width, int height, float* a, float* ret)`: the taps
/// step by `height` (`_h`) or 1 (`_v`), and only pixels at least `margin`
/// from every edge are convolved; the rest are 0.
fn separable_pass(args: &Args, weights: &Weights, pass: Pass) {
    let width = args.int(0) as i64;
    let height = args.int(1) as i64;
    let a = args.input::<f32>(2);
    let mut ret = args.output::<f32>(3);
    let margin = (weights.values.len() / 2) as i64;
    let stride = match pass {
        Pass::Horizontal => height,
        Pass::Vertical => 1,
    };
    par::map(&mut ret[..args.global_size()], |i| {
        let i = i as i64;
        let (x, y) = (i / height, i % height);
        let inside = x >= margin && x < width - margin && y >= margin && y < height - margin;
        let mut sum = 0f32;
        if inside {
            for (k, &w) in weights.values.iter().enumerate() {
                let off = (k as i64 - margin) * stride;
                sum = step(sum, a[(i + off) as usize], w, weights.single);
            }
        }
        sum
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_weights_from_each_template() {
        let src = "#define FAST 1000\n__kernel\nvoid box3(int width,  __global float* a, __global float* ret )\n{\n    if (x) {\n       sum = sum + a[i+(-1)] * 0.25;\n       sum = sum + a[i+(0)] * 0.5;\n       sum = sum + a[i+(1)] * 0.25;\n    }\n}\n__kernel void box3_fast(int width)\n{\n           sum = sum + a[j] * 0.25;\n}\n__kernel\nvoid g_h(int width)\n{\n    sum += inside ? a[i+(-1*height)] * 0.5 : 0.0f;\n    sum += inside ? a[i+(1*height)] * 0.5 : 0.0f;\n}\n__kernel\nvoid g(int vertical)\n{\n\t\tsum = sum + a[i+(-1*height)] * 0.5;\n\t\tsum = sum + a[i+(1*height)] * 0.5;\n    }\n    if (vertical) {\n\t\tsum = sum + a[i+(-1)] * 0.5;\n\t\tsum = sum + a[i+(1)] * 0.5;\n}\n";
        let k = parse(src).unwrap();
        let double = |values: Vec<f64>| Weights {
            values,
            single: false,
        };
        assert_eq!(k[0], ("box3".to_string(), double(vec![0.25, 0.5, 0.25])));
        assert_eq!(k[1], ("box3_fast".to_string(), double(vec![])));
        assert_eq!(k[2], ("g_h".to_string(), double(vec![0.5, 0.5])));
        assert_eq!(k[3], ("g".to_string(), double(vec![0.5, 0.5])));
    }

    #[test]
    fn parses_float_weights_as_f32() {
        // 0.3333333333f is the f32 nearest to that decimal, not that f64 rounded again.
        let src = "__kernel\nvoid box3(int width)\n{\n       sum = sum + a[i+(-1)] * 0.3333333333f;\n       sum = sum + a[i+(0)] * 1e-05f;\n       sum = sum + a[i+(1)] * 0.25f;\n}\n";
        let k = parse(src).unwrap();
        let third: f32 = "0.3333333333".parse().unwrap();
        let want = [third, 1e-05f32, 0.25f32].map(f64::from).to_vec();
        assert_eq!(
            k[0],
            (
                "box3".to_string(),
                Weights {
                    values: want,
                    single: true
                }
            )
        );
        // The float step rounds each product and sum to f32, as OpenCL's float arithmetic does.
        let (x, w) = (1.1f32, third);
        assert_eq!(step(0.7, x, w as f64, true), 0.7f32 + x * w);
    }

    #[test]
    fn rejects_mixed_weight_literals() {
        let src = "__kernel\nvoid k(int width)\n{\n       sum = sum + a[i+(-1)] * 0.25f;\n       sum = sum + a[i+(1)] * 0.25;\n}\n";
        assert!(parse(src).unwrap_err().contains("mixes float and double"));
    }
}
