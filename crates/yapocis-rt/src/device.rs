//! Device selection and the backend-agnostic [`Device`] handle.

use crate::buffer::{Buffer, Element};
use crate::buffer_cache::{BufferCache, BufferCacheStats};
use crate::error::{Error, Result};
use crate::program::Program;
use crate::raw::RawDevice;
use std::sync::Arc;
use yapocis_bundle::{Backend, InterfaceEntry};

/// A GPU device on one backend. Cheap to clone; all clones share the context
/// and in-order queue (one queue per device, as in the Python device managers).
#[derive(Clone)]
pub struct Device {
    pub(crate) raw: Arc<dyn RawDevice>,
    pub(crate) buffers: Arc<BufferCache>,
}

/// Backends compiled into this build and usable on this platform.
#[allow(clippy::vec_init_then_push)]
pub fn available_backends() -> Vec<Backend> {
    let mut v = Vec::new();
    #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
    v.push(Backend::Metal);
    #[cfg(feature = "cuda")]
    v.push(Backend::Cuda);
    #[cfg(feature = "ocl")]
    v.push(Backend::Ocl);
    #[cfg(feature = "rustcpu")]
    v.push(Backend::RustCpu);
    v
}

impl Device {
    /// Open the default device.
    ///
    /// `YAPOCIS_BACKEND` selects the backend (`ocl`, `metal`, `cuda` or their
    /// aliases) and `YAPOCIS_DEVICE` the device by name or index, as in Python.
    /// Without `YAPOCIS_BACKEND` the first backend in [`available_backends`]
    /// that opens a device is used (Metal on macOS, then CUDA, then OpenCL,
    /// then the CPU fallback). A software stand-in (WARP or PoCL, see
    /// [`RawDevice::is_software_renderer`]) is passed over while a later
    /// backend opens a device, unless `YAPOCIS_DEVICE` named it: a machine
    /// whose only OpenCL is PoCL gets the CPU backend when it is compiled in.
    #[allow(clippy::should_implement_trait)]
    pub fn default() -> Result<Device> {
        let selector = std::env::var("YAPOCIS_DEVICE")
            .ok()
            .filter(|s| !s.is_empty());
        if let Ok(name) = std::env::var("YAPOCIS_BACKEND") {
            if !name.is_empty() {
                let backend =
                    Backend::parse(&name).ok_or_else(|| Error::UnknownBackend(name.clone()))?;
                return Device::open(backend, selector.as_deref());
            }
        }
        let candidates = available_backends()
            .into_iter()
            .map(|backend| Device::open(backend, selector.as_deref()));
        first_hardware(candidates, |d| {
            let software = selector.is_none() && d.raw.is_software_renderer();
            if software {
                tracing::info!(
                    backend = d.backend().name(),
                    device = %d.name(),
                    "software renderer: trying the other backends first"
                );
            }
            software
        })
    }

    /// Open a device on `backend`. `selector` is an index or a device name
    /// (exact, else case-insensitive substring); `None` picks the backend's
    /// preferred device the way the Python device managers do.
    pub fn open(backend: Backend, selector: Option<&str>) -> Result<Device> {
        let raw: Arc<dyn RawDevice> = match backend {
            #[cfg(feature = "ocl")]
            Backend::Ocl => Arc::new(crate::ocl::OclDevice::open(selector)?),
            #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
            Backend::Metal => Arc::new(crate::metal::MetalDevice::open(selector)?),
            #[cfg(feature = "cuda")]
            Backend::Cuda => Arc::new(crate::cuda::CudaDevice::open(selector)?),
            #[cfg(feature = "rustcpu")]
            Backend::RustCpu => Arc::new(crate::cpu::CpuDevice::open(selector)?),
            #[allow(unreachable_patterns)]
            other => return Err(Error::BackendUnavailable(other)),
        };
        tracing::info!(backend = backend.name(), device = %raw.name(), "opened device");
        Ok(Device {
            raw,
            buffers: Arc::new(BufferCache::from_env()),
        })
    }

    pub fn backend(&self) -> Backend {
        self.raw.backend()
    }

    pub fn name(&self) -> String {
        self.raw.name()
    }

    /// Whether this device is a software stand-in for a GPU (WARP or PoCL),
    /// which [`Device::default`] passes over for a later backend.
    pub fn is_software_renderer(&self) -> bool {
        self.raw.is_software_renderer()
    }

    /// Compile one interface variant for this device. `source` is the rendered
    /// text for this backend (from the bundle's `sources[backend].path`; the
    /// OpenCL text for the CPU backend, see [`Backend::source_backend`]).
    pub fn load(&self, entry: &InterfaceEntry, source: &str) -> Result<Program> {
        Program::load(self.clone(), entry, source)
    }

    /// Load an interface variant from a bundle directory on disk.
    pub fn load_from_bundle(
        &self,
        bundle_dir: impl AsRef<std::path::Path>,
        entry: &InterfaceEntry,
    ) -> Result<Program> {
        let src = entry
            .sources
            .get(self.backend().source_backend().name())
            .ok_or_else(|| Error::BackendUnavailable(self.backend()))?;
        let text = std::fs::read_to_string(bundle_dir.as_ref().join(&src.path))?;
        self.load(entry, &text)
    }

    /// Upload a contiguous host slice with the given logical shape.
    pub fn upload<T: Element>(&self, data: &[T], shape: &[usize]) -> Result<Buffer<T>> {
        Buffer::upload(self.clone(), data, shape)
    }

    /// Allocate an uninitialised device buffer with the given shape.
    pub fn alloc<T: Element>(&self, shape: &[usize]) -> Result<Buffer<T>> {
        Buffer::alloc(self.clone(), shape)
    }

    /// Drop the device buffers cached for host-array arguments (Python's
    /// `purge`); see [`crate::buffer_cache`].
    pub fn purge_buffers(&self) {
        self.buffers.clear()
    }

    pub fn buffer_cache_stats(&self) -> BufferCacheStats {
        self.buffers.stats()
    }

    /// Block until every launch on this device has completed.
    pub fn wait_all(&self) -> Result<()> {
        self.raw.wait_all()
    }

    pub(crate) fn same_as(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.raw, &other.raw)
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Device({:?}, {})", self.backend(), self.name())
    }
}

/// Pick a device from `names` by `selector`: an index, an exact name, or a
/// case-insensitive substring. Shared by the backends.
pub(crate) fn select(
    backend: Backend,
    names: &[String],
    selector: Option<&str>,
    preferred: impl Fn(&[String]) -> Option<usize>,
) -> Result<usize> {
    if names.is_empty() {
        return Err(Error::NoDevices(backend));
    }
    let Some(sel) = selector else {
        return Ok(preferred(names).unwrap_or(names.len() - 1));
    };
    if let Ok(i) = sel.parse::<usize>() {
        if i < names.len() {
            return Ok(i);
        }
    }
    if let Some(i) = names.iter().position(|n| n == sel) {
        return Ok(i);
    }
    let lower = sel.to_ascii_lowercase();
    if let Some(i) = names
        .iter()
        .position(|n| n.to_ascii_lowercase().contains(&lower))
    {
        return Ok(i);
    }
    Err(Error::NoSuchDevice {
        backend,
        selector: sel.to_string(),
        available: names.to_vec(),
    })
}

/// First name containing any of `keys` (case-insensitive), in key order.
#[allow(dead_code)]
pub(crate) fn prefer(names: &[String], keys: &[&str]) -> Option<usize> {
    for key in keys {
        if let Some(i) = names
            .iter()
            .position(|n| n.to_ascii_lowercase().contains(key))
        {
            return Some(i);
        }
    }
    None
}

/// Device names that are software stand-ins for a GPU. Windows' WARP is what
/// the OpenCL, OpenGL and Vulkan Compatibility Pack (OpenCLOn12) exposes when
/// a machine has no GPU driver, as in a VM. A render the CPU backend did in
/// 36 s had not finished on it after 8 minutes.
const SOFTWARE_RENDERERS: &[&str] = &["Microsoft Basic Render Driver"];

/// Whether `name` is a software renderer posing as a GPU (case-insensitive).
#[allow(dead_code)]
pub(crate) fn is_software_renderer_name(name: &str) -> bool {
    SOFTWARE_RENDERERS
        .iter()
        .any(|s| name.trim().eq_ignore_ascii_case(s))
}

/// Whether an OpenCL device's version string is PoCL's ("OpenCL 3.0 PoCL
/// 7.2 ...", or "OpenCL 1.2 pocl HSTR: ..." from older releases). PoCL runs
/// OpenCL on the CPU. It counts as a software stand-in, like WARP: the CPU
/// backend does the same work natively, so [`Device::default`] takes PoCL only
/// when no other backend opens a device (the maintainer, 2026-11-30: "revert
/// to rustcpu if PoCL is the only OpenCL available"). Asking for OpenCL by
/// `YAPOCIS_BACKEND`, or for the device by `YAPOCIS_DEVICE`, still opens it.
#[allow(dead_code)]
pub(crate) fn is_pocl_version(version: &str) -> bool {
    version.to_ascii_lowercase().contains("pocl")
}

/// The first candidate that opened and isn't `is_software`; else the first
/// software one; else the last error. Candidates are taken lazily, so nothing
/// after the first hardware device is opened.
pub(crate) fn first_hardware<T>(
    candidates: impl IntoIterator<Item = Result<T>>,
    is_software: impl Fn(&T) -> bool,
) -> Result<T> {
    let mut software = None;
    let mut last = None;
    for candidate in candidates {
        match candidate {
            Ok(d) if is_software(&d) => {
                software.get_or_insert(d);
            }
            Ok(d) => return Ok(d),
            Err(e) => last = Some(e),
        }
    }
    software.ok_or_else(|| last.unwrap_or(Error::BackendUnavailable(Backend::Ocl)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn warp_is_a_software_renderer() {
        assert!(is_software_renderer_name("Microsoft Basic Render Driver"));
        assert!(is_software_renderer_name(" microsoft basic render driver "));
        assert!(!is_software_renderer_name("NVIDIA GeForce RTX 3080"));
        assert!(!is_software_renderer_name(
            "Qualcomm(R) Adreno(TM) X1-85 GPU"
        ));
        assert!(!is_software_renderer_name("cpu"));
    }

    #[test]
    fn pocl_is_known_by_its_version() {
        assert!(is_pocl_version(
            "OpenCL 3.0 PoCL 7.2  Linux, Release, RELOC, LLVM 22.1.8"
        ));
        assert!(is_pocl_version(
            "OpenCL 1.2 pocl HSTR: pthread-x86_64-pc-linux-gnu-broadwell"
        ));
        assert!(!is_pocl_version("OpenCL 3.0 CUDA"));
        assert!(!is_pocl_version("OpenCL 2.1 (Build 0)"));
        assert!(!is_pocl_version("OpenCL 1.2 "));
        assert!(!is_pocl_version(""));
    }

    fn soft(name: &&str) -> bool {
        is_software_renderer_name(name)
    }

    #[test]
    fn hardware_wins_over_an_earlier_software_device() {
        let got = first_hardware([Ok("Microsoft Basic Render Driver"), Ok("cpu")], soft);
        assert_eq!(got.unwrap(), "cpu");
    }

    #[test]
    fn a_software_device_is_used_when_nothing_else_opens() {
        let got = first_hardware(
            [
                Ok("Microsoft Basic Render Driver"),
                Err(Error::NoDevices(Backend::RustCpu)),
            ],
            soft,
        );
        assert_eq!(got.unwrap(), "Microsoft Basic Render Driver");
    }

    #[test]
    fn the_last_error_comes_back_when_nothing_opens() {
        let got: Result<&str> = first_hardware(
            [
                Err(Error::NoDevices(Backend::Cuda)),
                Err(Error::NoDevices(Backend::Ocl)),
            ],
            soft,
        );
        assert!(matches!(got, Err(Error::NoDevices(Backend::Ocl))));
    }

    #[test]
    fn nothing_after_the_first_hardware_device_is_opened() {
        let opened = Cell::new(0);
        let candidates = ["NVIDIA GeForce RTX 3080", "cpu"].into_iter().map(|n| {
            opened.set(opened.get() + 1);
            Ok(n)
        });
        assert_eq!(
            first_hardware(candidates, soft).unwrap(),
            "NVIDIA GeForce RTX 3080"
        );
        assert_eq!(opened.get(), 1);
    }
}
