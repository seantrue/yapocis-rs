//! `yapocis.lib.colorspace`: HLS, CIE L*a*b*, CIE L*u*v* and YCrCb to and
//! from sRGB-encoded RGB, and the sRGB transfer curve.
//!
//! RGB is `f32`, 0 to 1. HLS hue is in turns (0 at red, 1/3 at green); Lab
//! and Luv are for the D65 white point with L from 0 to 100; YCrCb is BT.601
//! luma with full-range chroma centred on 0.5, in the order Y, Cr, Cb. The
//! inverse conversions do not clip.
//!
//! Each conversion has a method on planes (`rgb2lab`) and one on an image
//! whose last axis is the channels (`rgb2lab3`), which copies a fourth
//! channel through.

use crate::host;
use crate::interfaces::colorspace;
use crate::{CallOptions, Device, Result};
use ndarray::{ArrayD, ArrayViewD};

/// Three planes.
pub type Planes = (ArrayD<f32>, ArrayD<f32>, ArrayD<f32>);

pub struct ColorSpace {
    pub kernels: colorspace::Colorspace,
}

/// One work item per pixel: `global_size = image.size // image.shape[-1]`.
fn per_pixel(image: &ArrayViewD<'_, f32>) -> CallOptions {
    let depth = *image.shape().last().unwrap_or(&1);
    CallOptions {
        global: Some(vec![image.len() / depth.max(1)]),
        ..Default::default()
    }
}

/// One work item per value: `global_size = values.size`.
fn per_value(values: &ArrayViewD<'_, f32>) -> CallOptions {
    CallOptions {
        global: Some(vec![values.len()]),
        ..Default::default()
    }
}

macro_rules! conversions {
    ($($(#[$doc:meta])* $planes:ident, $image:ident, $image_with:ident;)*) => {
        $(
            $(#[$doc])*
            pub fn $planes(
                &self,
                c0: &ArrayViewD<'_, f32>,
                c1: &ArrayViewD<'_, f32>,
                c2: &ArrayViewD<'_, f32>,
            ) -> Result<Planes> {
                self.kernels.$planes(c0, c1, c2)
            }

            $(#[$doc])*
            pub fn $image(&self, image: &ArrayViewD<'_, f32>) -> Result<ArrayD<f32>> {
                host::one_output(self.kernels.$image_with(&per_pixel(image), image)?)
            }
        )*
    };
}

impl ColorSpace {
    pub fn load(device: &Device) -> Result<ColorSpace> {
        Ok(ColorSpace {
            kernels: colorspace::Colorspace::load(device)?,
        })
    }

    conversions! {
        /// RGB to hue (turns), lightness, saturation.
        rgb2hls, rgb2hls3, rgb2hls3_with;
        /// Hue (turns), lightness, saturation to RGB.
        hls2rgb, hls2rgb3, hls2rgb3_with;
        /// RGB to CIE L*a*b* (D65).
        rgb2lab, rgb2lab3, rgb2lab3_with;
        /// CIE L*a*b* (D65) to RGB, not clipped.
        lab2rgb, lab2rgb3, lab2rgb3_with;
        /// RGB to CIE L*u*v* (D65).
        rgb2luv, rgb2luv3, rgb2luv3_with;
        /// CIE L*u*v* (D65) to RGB, not clipped.
        luv2rgb, luv2rgb3, luv2rgb3_with;
        /// RGB to Y, Cr, Cb.
        rgb2ycrcb, rgb2ycrcb3, rgb2ycrcb3_with;
        /// Y, Cr, Cb to RGB.
        ycrcb2rgb, ycrcb2rgb3, ycrcb2rgb3_with;
    }

    /// sRGB-encoded values to linear light, value by value; negatives give 0.
    pub fn srgb_decode(&self, values: &ArrayViewD<'_, f32>) -> Result<ArrayD<f32>> {
        host::one_output(self.kernels.srgb_decode_with(&per_value(values), values)?)
    }

    /// Linear-light values to sRGB-encoded, value by value; negatives give 0.
    pub fn srgb_encode(&self, values: &ArrayViewD<'_, f32>) -> Result<ArrayD<f32>> {
        host::one_output(self.kernels.srgb_encode_with(&per_value(values), values)?)
    }
}
