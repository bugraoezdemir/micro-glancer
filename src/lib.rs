//! Python bindings of micro-glancer-core (module `micro_glancer._core`): a `Viewer` that
//! draws into a native window (a Qt widget's `winId()`) or off-screen. The Qt widget
//! itself is Python (`micro_glancer.qt`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use micro_glancer_core as core;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

create_exception!(micro_glancer._core, ViewerError, PyValueError);

fn err(e: core::ViewerError) -> PyErr {
    ViewerError::new_err(e.0)
}

#[cfg(target_os = "windows")]
const GWLP_HINSTANCE: i32 = -6;

#[cfg(target_os = "windows")]
#[link(name = "user32")]
extern "system" {
    fn GetWindowLongPtrW(hwnd: isize, index: i32) -> isize;
}

/// The raw handles of a native window on this platform: `window` is Qt's `winId()`
/// (an HWND, an NSView, an X11 window), `display` the X11 Display pointer (Linux only).
fn handles(window: usize, display: usize) -> PyResult<(RawDisplayHandle, RawWindowHandle)> {
    #[cfg(target_os = "windows")]
    {
        let _ = display;
        let hwnd = std::num::NonZeroIsize::new(window as isize)
            .ok_or_else(|| ViewerError::new_err("a window handle of 0"))?;
        let mut handle = raw_window_handle::Win32WindowHandle::new(hwnd);
        // Vulkan needs the module the window belongs to (DX12 does not)
        // SAFETY: a plain query of a live window's attribute
        handle.hinstance =
            std::num::NonZeroIsize::new(unsafe { GetWindowLongPtrW(hwnd.get(), GWLP_HINSTANCE) });
        Ok((
            RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new()),
            RawWindowHandle::Win32(handle),
        ))
    }
    #[cfg(target_os = "macos")]
    {
        let _ = display;
        let view = std::ptr::NonNull::new(window as *mut std::ffi::c_void)
            .ok_or_else(|| ViewerError::new_err("a view handle of 0"))?;
        Ok((
            RawDisplayHandle::AppKit(raw_window_handle::AppKitDisplayHandle::new()),
            RawWindowHandle::AppKit(raw_window_handle::AppKitWindowHandle::new(view)),
        ))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dpy = std::ptr::NonNull::new(display as *mut std::ffi::c_void).ok_or_else(|| {
            ViewerError::new_err(
                "a native window on Linux needs the X11 display; use the off-screen mode \
                 (Wayland, or when the display is not known)",
            )
        })?;
        Ok((
            RawDisplayHandle::Xlib(raw_window_handle::XlibDisplayHandle::new(Some(dpy), 0)),
            RawWindowHandle::Xlib(raw_window_handle::XlibWindowHandle::new(window as _)),
        ))
    }
}

/// A frame's statistics: (tiles visible, loaded for it, pending, level, missing: visible
/// tiles of the frame's level not read yet; 0 when sharp).
type Stats = (u32, u32, u32, u32, u32);

fn stats(s: core::FrameStats) -> Stats {
    (s.visible, s.loaded, s.pending, s.level, s.missing)
}

/// A file read through microgate: {"format", "attachments" (their names), "related" (the
/// datasets derived from it beside it, paths)}; None for OME-Zarr.
fn file_facts<'py>(py: Python<'py>, f: &Option<core::FileFacts>) -> PyResult<Bound<'py, PyAny>> {
    let Some(f) = f else {
        return Ok(py.None().into_bound(py));
    };
    let d = PyDict::new(py);
    d.set_item("format", &f.format)?;
    d.set_item("attachments", f.attachments.clone())?;
    let related: Vec<String> = f
        .related
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    d.set_item("related", related)?;
    Ok(d.into_any())
}

fn rows(t: &core::Affine2) -> Vec<Vec<f64>> {
    t.m.iter().map(|r| r.to_vec()).collect()
}

fn rows3(t: &core::Affine3) -> Vec<Vec<f64>> {
    t.m.iter().map(|r| r.to_vec()).collect()
}

fn mode_name(m: core::Mode) -> &'static str {
    match m {
        core::Mode::Flat => "flat",
        core::Mode::Volume => "volume",
        core::Mode::Off => "off",
    }
}

fn finite(v: &[f64]) -> PyResult<()> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(ViewerError::new_err(format!("not finite: {v:?}")))
    }
}

fn channel_list<'py>(
    py: Python<'py>,
    chans: &[core::ChannelDisplay],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for c in chans {
        let d = PyDict::new(py);
        d.set_item("label", &c.label)?;
        d.set_item("color", (c.color[0], c.color[1], c.color[2]))?;
        d.set_item("lut", c.lut.as_deref())?;
        d.set_item("lo", c.lo)?;
        d.set_item("hi", c.hi)?;
        d.set_item("gamma", c.gamma)?;
        d.set_item("visible", c.visible)?;
        d.set_item(
            "opacity",
            c.opacity
                .as_ref()
                .map(|pts| pts.iter().map(|p| (p[0], p[1])).collect::<Vec<_>>()),
        )?;
        d.set_item("iso", c.iso)?;
        out.append(d)?;
    }
    Ok(out)
}

/// A core viewer that belongs to the thread that made it, and may be dropped on any.
///
/// Python frees objects caught in reference cycles from whichever thread its cycle
/// collector runs on (a library's event-loop thread, for one), so a Qt window's viewer can
/// be dropped far from the window's thread. pyo3's `unsendable` would then refuse and leak
/// it with an error Python cannot raise. Here every use on another thread panics (Python
/// sees a PanicException), and a drop on another thread hands the viewer back: an
/// off-screen one is freed by its own thread the next time that thread uses any viewer; one
/// drawing into a native window is let go without freeing (its window may be gone by
/// then, and a surface must not outlive its window).
struct Owned {
    viewer: std::mem::ManuallyDrop<core::Viewer>,
    owner: std::thread::ThreadId,
    native: bool,
}

/// Viewers dropped on another thread than their own, waiting for it: (owner, viewer).
struct Grave {
    owner: std::thread::ThreadId,
    /// held only to be dropped by its owner
    _viewer: core::Viewer,
}
// SAFETY: a grave's viewer is only moved here, never used; it is dropped by its owner
unsafe impl Send for Grave {}

static GRAVES: Mutex<Vec<Grave>> = Mutex::new(Vec::new());
static BURIED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Owned {
    fn new(viewer: core::Viewer, native: bool) -> Self {
        bury_mine();
        Self {
            viewer: std::mem::ManuallyDrop::new(viewer),
            owner: std::thread::current().id(),
            native,
        }
    }

    fn check(&self) {
        if std::thread::current().id() != self.owner {
            panic!("a micro-glancer viewer is used on another thread than the one that made it");
        }
        bury_mine();
    }
}

/// Free the viewers this thread owns that were dropped on other threads.
fn bury_mine() {
    if BURIED.load(Ordering::Relaxed) == 0 {
        return;
    }
    let me = std::thread::current().id();
    let mine: Vec<Grave> = match GRAVES.lock() {
        Ok(mut graves) => {
            let (mine, rest): (Vec<Grave>, Vec<Grave>) =
                graves.drain(..).partition(|g| g.owner == me);
            *graves = rest;
            BURIED.store(graves.len(), Ordering::Relaxed);
            mine
        }
        Err(_) => return,
    };
    drop(mine);
}

impl std::ops::Deref for Owned {
    type Target = core::Viewer;
    fn deref(&self) -> &core::Viewer {
        self.check();
        &self.viewer
    }
}

impl std::ops::DerefMut for Owned {
    fn deref_mut(&mut self) -> &mut core::Viewer {
        self.check();
        &mut self.viewer
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: taken once, here; `viewer` is not used after
        let viewer = unsafe { std::mem::ManuallyDrop::take(&mut self.viewer) };
        if std::thread::current().id() == self.owner {
            drop(viewer);
            bury_mine();
        } else if self.native {
            std::mem::forget(viewer);
        } else if let Ok(mut graves) = GRAVES.lock() {
            graves.push(Grave {
                owner: self.owner,
                _viewer: viewer,
            });
            BURIED.store(graves.len(), Ordering::Relaxed);
        } else {
            std::mem::forget(viewer);
        }
    }
}

// SAFETY: the viewer is used only on its own thread (`check` panics otherwise) and dropped
// there, or handed back to it (see `Owned`)
unsafe impl Send for Owned {}
unsafe impl Sync for Owned {}

/// A viewer: one GPU target, its layers (images, each with channels, plane and
/// transform) and a camera. It belongs to the thread that made it.
#[pyclass(module = "micro_glancer._core")]
pub struct Viewer {
    inner: Owned,
}

#[pymethods]
impl Viewer {
    /// A viewer drawing into the native window `window` (Qt's `winId()`), `width` x
    /// `height` physical pixels. `software` uses the system's software adapter;
    /// `no_vsync` presents without waiting for the display (frame-time measurements);
    /// `atlas_mib` caps the tile atlas's GPU memory (0: 1024 MiB).
    #[staticmethod]
    #[pyo3(signature = (window, width, height, display = 0, software = false, no_vsync = false, atlas_mib = 0))]
    fn for_window(
        window: usize,
        width: u32,
        height: u32,
        display: usize,
        software: bool,
        no_vsync: bool,
        atlas_mib: u32,
    ) -> PyResult<Self> {
        let (d, w) = handles(window, display)?;
        let options = core::GpuOptions {
            software,
            no_vsync,
            atlas_mib,
        };
        // SAFETY: the Qt widget that owns the window owns this viewer and drops it first
        let inner =
            unsafe { core::Viewer::for_window(d, w, width, height, options) }.map_err(err)?;
        Ok(Self {
            inner: Owned::new(inner, true),
        })
    }

    /// A viewer drawing off-screen; frames come back from `render_into` / `render_rgba`.
    #[staticmethod]
    #[pyo3(signature = (width, height, software = false, atlas_mib = 0))]
    fn offscreen(width: u32, height: u32, software: bool, atlas_mib: u32) -> PyResult<Self> {
        let options = core::GpuOptions {
            software,
            no_vsync: false,
            atlas_mib,
        };
        Ok(Self {
            inner: Owned::new(
                core::Viewer::offscreen(width, height, options).map_err(err)?,
                false,
            ),
        })
    }

    /// Open what `job` (an :class:`OpenJob` that has run) read, as the only layer, and fit
    /// it: quick, as the reading is done (see :class:`OpenJob`). The same as
    /// :meth:`open` of its path.
    fn open_job(&mut self, job: &OpenJob) -> PyResult<()> {
        let opened = job.take()?;
        self.inner.open_opened(opened).map_err(err)
    }

    /// Add what `job` read as a new layer on top, as :meth:`add` of its path; returns its
    /// index.
    fn add_job(&mut self, job: &OpenJob) -> PyResult<usize> {
        let opened = job.take()?;
        self.inner.add_opened(opened).map_err(err)
    }

    /// Open the OME-Zarr image at `path` (a folder, or .zip / .ozx) as the only layer
    /// and fit it.
    fn open(&mut self, path: PathBuf) -> PyResult<()> {
        self.inner.open(&path).map_err(err)
    }

    /// Add the image at `path` as a new layer on top; it becomes the current layer.
    /// Returns its index.
    fn add(&mut self, path: PathBuf) -> PyResult<usize> {
        self.inner.add(&path).map_err(err)
    }

    /// A plate layer's layout (the current layer by default), or None for an image:
    /// {"name", "rows", "columns", "grid": (rows, columns) of the plate, "shown": (rows,
    /// columns) of the grid drawn, "packed" (rows and columns without a well holding
    /// images left out), "field" (None: every field at its position), "fields" (the most
    /// any well has), "wells": [{"name", "path", "row", "column", "cell": (row, column)
    /// drawn, "fields", "gridded" (its fields carry no positions and lie on a grid)}],
    /// "skipped" (fields left out, with why)}.
    #[pyo3(signature = (layer = None))]
    fn plate<'py>(
        &self,
        py: Python<'py>,
        layer: Option<usize>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let i = self.layer_index(layer)?;
        let Some(p) = self.inner.layer(i).map_err(err)?.plate() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("name", p.info.name.clone())?;
        d.set_item("rows", p.info.rows.clone())?;
        d.set_item("columns", p.info.columns.clone())?;
        d.set_item("grid", p.info.grid())?;
        let shown = p.cells.iter().fold((0, 0), |(r, c), cell| {
            (r.max(cell[0] + 1), c.max(cell[1] + 1))
        });
        d.set_item("shown", if p.packed { shown } else { p.info.grid() })?;
        d.set_item("packed", p.packed)?;
        d.set_item("field", field_out(p.field))?;
        d.set_item("fields", p.info.field_count())?;
        let wells = PyList::empty(py);
        for (wi, w) in p.info.wells.iter().enumerate() {
            let e = PyDict::new(py);
            e.set_item("name", &w.name)?;
            e.set_item("path", &w.path)?;
            e.set_item("row", w.row)?;
            e.set_item("column", w.column)?;
            let cell = p.cells.get(wi).copied().unwrap_or([w.row, w.column]);
            e.set_item("cell", (cell[0], cell[1]))?;
            e.set_item("fields", w.fields.clone())?;
            e.set_item("gridded", p.fields.get(wi).is_some_and(|f| f.gridded))?;
            wells.append(e)?;
        }
        d.set_item("wells", wells)?;
        d.set_item("skipped", p.skipped.clone())?;
        Ok(Some(d))
    }

    /// Show well `name` ("B3", or its path "B/3") of a plate layer (the current one by
    /// default) whole, centred.
    #[pyo3(signature = (name, layer = None))]
    fn show_well(&mut self, name: &str, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner.show_well(i, name).map_err(err)
    }

    /// Show field `field` of every well of a plate layer (the current one by default);
    /// None: every field at its position. Its channels, plane, visibility and opacity
    /// stay.
    #[pyo3(signature = (field, layer = None))]
    fn set_field(&mut self, field: Option<usize>, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner
            .set_field(i, field.unwrap_or(micro_glancer_core::ALL_FIELDS))
            .map_err(err)
    }

    /// Show a plate layer (the current one by default) with its wells packed: the rows
    /// and columns without a well holding images left out, so the wells sit side by
    /// side; False: the plate's own grid. The layer opens again (its channels, plane,
    /// visibility and opacity stay).
    #[pyo3(signature = (packed, layer = None))]
    fn set_packed(&mut self, packed: bool, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner.set_packed(i, packed).map_err(err)
    }

    /// How a layer's (the current one by default) zoomed-out levels are made online where
    /// its stored levels stop above the overview size: "stride" (every f-th pixel, read
    /// by stepped reads; fast), "mean" (each f x f block averaged; smoother, reads every
    /// pixel), "off" (none: zoomed out reads the coarsest stored level), or None (the
    /// default: stride where levels are needed). A label image is never averaged. The
    /// layer opens again (its channels, plane, visibility and opacity stay); ``image
    /// ["overview"]`` says what was made.
    #[pyo3(signature = (how, layer = None))]
    fn set_downsample(&mut self, how: Option<&str>, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        let how = how.map(core::Downsample::named).transpose().map_err(err)?;
        self.inner.set_downsample(i, how).map_err(err)
    }

    /// A well or collection layer's images (the current layer by default), each at its
    /// position, or None for any other layer: {"names", "paths", "rects" (level-0 pixels
    /// [y0, x0, y1, x1) of each), "gridded" (they carry no positions and lie on a grid),
    /// "skipped" (images left out, with why)}.
    #[pyo3(signature = (layer = None))]
    fn members<'py>(
        &self,
        py: Python<'py>,
        layer: Option<usize>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let i = self.layer_index(layer)?;
        let Some(m) = self.inner.layer(i).map_err(err)?.members() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("names", m.names.clone())?;
        d.set_item("paths", m.rels.clone())?;
        d.set_item(
            "rects",
            m.rects.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
        )?;
        d.set_item("gridded", m.gridded)?;
        d.set_item("skipped", m.skipped.clone())?;
        Ok(Some(d))
    }

    /// Show member `index` (see `members`) of a well or collection layer (the current one
    /// by default) whole, centred.
    #[pyo3(signature = (index, layer = None))]
    fn show_member(&mut self, index: usize, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner.show_member(i, index).map_err(err)
    }

    /// Read layer `index`'s image again (after its metadata changed): placement and
    /// saved transform from the file; channels, plane, visibility and opacity stay.
    fn reload(&mut self, index: usize) -> PyResult<()> {
        self.inner.reload(index).map_err(err)
    }

    /// The names of a layer's label images (its image's `labels/` group).
    #[pyo3(signature = (layer = None))]
    fn label_names(&self, layer: Option<usize>) -> PyResult<Vec<String>> {
        let i = self.layer_index(layer)?;
        self.inner.label_names(i).map_err(err)
    }

    /// Open label image `name` of a layer (the current one by default) as a layer right
    /// above it that follows its transform; it becomes the current layer. Returns its
    /// index.
    #[pyo3(signature = (name, layer = None))]
    fn add_label(&mut self, name: &str, layer: Option<usize>) -> PyResult<usize> {
        let i = self.layer_index(layer)?;
        self.inner.add_label(i, name).map_err(err)
    }

    /// How a label image layer is shown (the current one by default); arguments left
    /// out stay: `outline` (outlines instead of filled areas), `selected` (an id to
    /// highlight; -1 for none), `only_selected` (show only that id), `seed` (another
    /// seed gives every id another colour).
    #[pyo3(signature = (layer = None, *, outline = None, selected = None, only_selected = None, seed = None))]
    fn set_labels(
        &mut self,
        layer: Option<usize>,
        outline: Option<bool>,
        selected: Option<i128>,
        only_selected: Option<bool>,
        seed: Option<u32>,
    ) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        let l = self.inner.layer(i).map_err(err)?;
        let sel = match selected {
            None => l.selected,
            Some(v) if v < 0 => None,
            Some(v) if v <= u64::MAX as i128 => Some(v as u64),
            Some(v) => {
                return Err(ViewerError::new_err(format!(
                    "label id {v}: beyond 64 bits"
                )))
            }
        };
        let (o, only, s) = (
            outline.unwrap_or(l.outline),
            only_selected.unwrap_or(l.only_selected),
            seed.unwrap_or(l.seed),
        );
        self.inner.set_labels(i, o, sel, only, s).map_err(err)
    }

    /// Remove layer `index`.
    fn remove(&mut self, index: usize) -> PyResult<()> {
        self.inner.layer(index).map_err(err)?;
        self.inner.remove(index);
        Ok(())
    }

    /// The layers, bottom first: path, part and part_name (a file's group of images, None
    /// for OME-Zarr), file (see `image`), visible, opacity, transform (2 x 3), position, channels, level and
    /// error of each.
    #[getter]
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        let scale = self.inner.camera.scale;
        for l in self.inner.layers() {
            let d = PyDict::new(py);
            d.set_item("path", l.path().to_string_lossy().into_owned())?;
            // a file read through microgate: the group of its images (None: OME-Zarr)
            d.set_item("part", l.source().part)?;
            d.set_item("part_name", l.source().part_name.clone())?;
            d.set_item("file", file_facts(py, &l.source().file)?)?;
            d.set_item("version", &l.source().version)?;
            d.set_item("axes", &l.source().axes)?;
            d.set_item("visible", l.visible)?;
            d.set_item("opacity", l.opacity)?;
            d.set_item("transform", rows(&l.transform().to_2d()))?;
            d.set_item("transform_3d", rows3(&l.transform()))?;
            d.set_item("volume", l.is_volume())?;
            d.set_item("label", l.is_label())?;
            d.set_item("plate", l.plate().is_some())?;
            d.set_item(
                "field",
                if l.plate().is_some() {
                    field_out(l.field())
                } else {
                    Some(0)
                },
            )?;
            d.set_item("group", l.members().is_some())?;
            d.set_item("outline", l.outline)?;
            d.set_item("selected", l.selected)?;
            d.set_item("only_selected", l.only_selected)?;
            d.set_item("seed", l.seed)?;
            d.set_item(
                "follows",
                l.follows()
                    .and_then(|id| self.inner.layers().iter().position(|p| p.id() == id)),
            )?;
            d.set_item("mode", mode_name(l.mode(&self.inner.camera)))?;
            d.set_item("interpolation", if l.linear { "linear" } else { "nearest" })?;
            d.set_item("position", l.position())?;
            d.set_item("channels", channel_list(py, l.channels())?)?;
            d.set_item("level", l.level_for(scale))?;
            d.set_item("error", l.error())?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The current layer's index (input and the calls without `layer=` act on it).
    #[getter]
    fn current(&self) -> usize {
        self.inner.current()
    }

    #[setter]
    fn set_current(&mut self, index: usize) -> PyResult<()> {
        self.inner.set_current(index).map_err(err)
    }

    /// Show or hide a layer, or set its opacity (0..1); arguments left out stay.
    #[pyo3(signature = (index, *, visible = None, opacity = None))]
    fn set_layer(
        &mut self,
        index: usize,
        visible: Option<bool>,
        opacity: Option<f32>,
    ) -> PyResult<()> {
        let l = self.inner.layer(index).map_err(err)?;
        let (v, o) = (visible.unwrap_or(l.visible), opacity.unwrap_or(l.opacity));
        self.inner.set_layer(index, v, o).map_err(err)
    }

    /// The current layer's image: path, NGFF version, dtype, axes, channel axis, plane
    /// axes and levels (path, shape, world units per pixel); None without one.
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(s) = self.inner.source() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item(
            "path",
            self.inner.path().map(|p| p.to_string_lossy().into_owned()),
        )?;
        d.set_item("version", &s.version)?;
        d.set_item("dtype", &s.dtype)?;
        d.set_item("axes", &s.axes)?;
        d.set_item("channel_axis", s.channel_axis.map(|a| s.axes[a].clone()))?;
        let plane_axes: Vec<&String> = s.plane_axes.iter().map(|&a| &s.axes[a]).collect();
        d.set_item("plane_axes", plane_axes)?;
        d.set_item("units", &s.units)?;
        d.set_item("volume", s.z_axis.is_some())?;
        d.set_item("part_name", &s.part_name)?;
        d.set_item("label", s.label)?;
        let levels = PyList::empty(py);
        for lv in &s.levels {
            let l = PyDict::new(py);
            l.set_item("path", &lv.path)?;
            l.set_item("shape", &lv.shape)?;
            l.set_item("pixel", lv.pixel)?;
            l.set_item("scale", lv.scales())?;
            levels.append(l)?;
        }
        d.set_item("levels", levels)?;
        // the levels made online after the stored ones (see `set_downsample`)
        let o = &s.overview;
        let ov = PyDict::new(py);
        ov.set_item("how", o.how.name())?;
        ov.set_item("chosen", o.chosen.map(|c| c.name()))?;
        ov.set_item("needed", o.needed)?;
        ov.set_item("made", o.made)?;
        ov.set_item("stored", s.levels.len() - o.made)?;
        d.set_item("overview", ov)?;
        d.set_item("file", file_facts(py, &s.file)?)?;
        Ok(Some(d))
    }

    fn fit(&mut self) {
        self.inner.fit();
    }

    /// Move the view by `dx`, `dy` screen pixels; with linked views, the view under
    /// target pixel (`x`, `y`) (all follow: they share their centre).
    #[pyo3(signature = (dx, dy, x = None, y = None))]
    fn pan(&mut self, dx: f64, dy: f64, x: Option<f64>, y: Option<f64>) {
        match (x, y) {
            (Some(x), Some(y)) => self.inner.pan_at(x, y, dx, dy),
            _ => self.inner.pan(dx, dy),
        }
    }

    /// Linked views: the main view top left, its YZ companion top right, its XZ
    /// companion bottom left (all three centred on the same world point, a crosshair
    /// through it), the projection bottom right.
    #[getter]
    fn linked(&self) -> bool {
        self.inner.linked()
    }

    #[setter]
    fn set_linked(&mut self, linked: bool) {
        self.inner.set_linked(linked);
    }

    /// Whether a scale bar of a round length, with its label in the current layer's
    /// unit, is drawn in the main view's bottom-right corner.
    #[getter]
    fn scale_bar(&self) -> bool {
        self.inner.scale_bar()
    }

    #[setter]
    fn set_scale_bar(&mut self, on: bool) {
        self.inner.set_scale_bar(on);
    }

    /// Whether the main view shows the projection (maximum intensity along the view
    /// through each volume) instead of the plane.
    #[getter]
    fn mip(&self) -> bool {
        self.inner.mip()
    }

    #[setter]
    fn set_mip(&mut self, mip: bool) {
        self.inner.set_mip(mip);
    }

    /// What projections show: "mip" (the highest value along the ray), "volume" (front
    /// to back, brighter voxels more opaque) or "iso" (surfaces where each channel
    /// reaches the middle of its contrast window).
    #[getter]
    fn projection(&self) -> &'static str {
        self.inner.projection().name()
    }

    #[setter]
    fn set_projection(&mut self, name: &str) -> PyResult<()> {
        let p = core::Projection::parse(name).map_err(err)?;
        self.inner.set_projection(p);
        Ok(())
    }

    /// The volume projection's opacity per voxel at the top of the contrast window
    /// (more than 0, at most 1).
    #[getter]
    fn density(&self) -> f32 {
        self.inner.density()
    }

    #[setter]
    fn set_density(&mut self, density: f32) -> PyResult<()> {
        self.inner.set_density(density).map_err(err)
    }

    /// Whether projections jump over bricks that cannot add to the picture (on by
    /// default; off to compare).
    #[getter]
    fn skip_empty(&self) -> bool {
        self.inner.skip_empty()
    }

    #[setter]
    fn set_skip_empty(&mut self, skip: bool) {
        self.inner.set_skip_empty(skip);
    }

    /// A histogram of channel `channel` (of the current layer, or `layer`): {"counts":
    /// [...], "edges": [... bins + 1], "lo", "hi", "level"} with `bins` equal bins over
    /// `range` (lo, hi) (default: the values' lowest to highest). Of what is in view
    /// (`whole` false), or of the whole plane of a 2-D image or the whole volume (`whole`
    /// true), at a level of about a million (four million) pixels or voxels.
    #[pyo3(signature = (channel = 0, *, bins = 256, range = None, whole = false, layer = None))]
    fn histogram<'py>(
        &self,
        py: Python<'py>,
        channel: usize,
        bins: usize,
        range: Option<(f64, f64)>,
        whole: bool,
        layer: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let i = self.layer_index(layer)?;
        let h = self
            .inner
            .histogram(i, channel, bins, range, whole)
            .map_err(err)?;
        histogram_dict(py, h)
    }

    /// The same histogram as :meth:`histogram`, as a job to run later, on any thread:
    /// making it is quick (what to read: the view's box and level); its ``run()`` reads
    /// and counts without Python's lock, while the viewer keeps drawing. A whole plate in
    /// view reads every field of it, which takes a moment.
    #[pyo3(signature = (channel = 0, *, bins = 256, range = None, whole = false, layer = None))]
    fn histogram_job(
        &self,
        channel: usize,
        bins: usize,
        range: Option<(f64, f64)>,
        whole: bool,
        layer: Option<usize>,
    ) -> PyResult<HistogramJob> {
        if bins == 0 || bins > 1 << 16 {
            return Err(ViewerError::new_err(format!("{bins} bins: 1 to 65536")));
        }
        let i = self.layer_index(layer)?;
        let job = self.inner.histogram_job(i, channel, whole).map_err(err)?;
        Ok(HistogramJob {
            job: Arc::new(job),
            bins,
            range,
            result: Arc::new(Mutex::new(None)),
            started: AtomicBool::new(false),
        })
    }

    /// Whether volume and isosurface projections are lit from their gradients.
    #[getter]
    fn shading(&self) -> bool {
        self.inner.shading()
    }

    #[setter]
    fn set_shading(&mut self, shading: bool) {
        self.inner.set_shading(shading);
    }

    fn zoom(&mut self, factor: f64, x: f64, y: f64) {
        self.inner.zoom(factor, x, y);
    }

    /// Turn the view by `degrees` (the image turns clockwise) about screen point
    /// (`x`, `y`), by default the centre.
    #[pyo3(signature = (degrees, x = None, y = None))]
    fn rotate(&mut self, degrees: f64, x: Option<f64>, y: Option<f64>) -> PyResult<()> {
        finite(&[degrees])?;
        let (w, h) = self.inner.size();
        self.inner.rotate(
            degrees,
            x.unwrap_or(w as f64 / 2.0),
            y.unwrap_or(h as f64 / 2.0),
        );
        Ok(())
    }

    /// Degrees the image appears turned clockwise (0 <= rotation < 360).
    #[getter]
    fn rotation(&self) -> f64 {
        self.inner.camera.rotation()
    }

    /// Turn the view to `degrees` about the centre.
    fn set_rotation(&mut self, degrees: f64) -> PyResult<()> {
        finite(&[degrees])?;
        let (w, h) = self.inner.size();
        let by = degrees - self.inner.camera.rotation();
        self.inner.rotate(by, w as f64 / 2.0, h as f64 / 2.0);
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) -> PyResult<()> {
        self.inner.resize(width, height).map_err(err)
    }

    /// Set every channel's contrast limits (of the current layer, or `layer`).
    #[pyo3(signature = (lo, hi, layer = None))]
    fn set_contrast(&mut self, lo: f64, hi: f64, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        for c in 0..self.inner.layer(i).map_err(err)?.channels().len() {
            let mut d = self.inner.layer(i).map_err(err)?.channels()[c].clone();
            d.lo = lo;
            d.hi = hi;
            self.inner.set_channel(i, c, d).map_err(err)?;
        }
        Ok(())
    }

    /// Contrast from what is in view: the `lo` and `hi` quantiles of channel `channel`
    /// (every visible channel when None) over the view, at a level of about a million
    /// pixels.
    #[pyo3(signature = (channel = None, *, lo = 0.001, hi = 0.999, layer = None))]
    fn auto_contrast(
        &mut self,
        channel: Option<usize>,
        lo: f64,
        hi: f64,
        layer: Option<usize>,
    ) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner.auto_contrast(i, channel, lo, hi).map_err(err)
    }

    /// The current layer's channels: label, color (r, g, b in 0..1), lut (a colour
    /// map's name or None), lo, hi, gamma, visible.
    #[getter]
    fn channels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        match self.inner.layers().get(self.inner.current()) {
            Some(l) => channel_list(py, l.channels()),
            None => Ok(PyList::empty(py)),
        }
    }

    /// Change channel `index`'s display (of the current layer, or `layer`); arguments
    /// left out stay. `lut` names a colour map (`COLOUR_MAPS`); "" goes back to the
    /// colour. `opacity`: the volume projection's opacity curve over the contrast
    /// window, points (x, y) in 0..1 with x rising ([] goes back to a straight rise).
    /// `iso`: the isosurface level, a stored value (nan goes back to the middle of the
    /// contrast window).
    #[pyo3(signature = (index, *, color = None, lut = None, lo = None, hi = None, gamma = None, visible = None, label = None, opacity = None, iso = None, layer = None))]
    #[allow(clippy::too_many_arguments)]
    fn set_channel(
        &mut self,
        index: usize,
        color: Option<(f32, f32, f32)>,
        lut: Option<String>,
        lo: Option<f64>,
        hi: Option<f64>,
        gamma: Option<f64>,
        visible: Option<bool>,
        label: Option<String>,
        opacity: Option<Vec<(f64, f64)>>,
        iso: Option<f64>,
        layer: Option<usize>,
    ) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        let chans = self.inner.layer(i).map_err(err)?.channels();
        let mut d = chans.get(index).cloned().ok_or_else(|| {
            ViewerError::new_err(format!("channel {index}: the image has {}", chans.len()))
        })?;
        if let Some((r, g, b)) = color {
            d.color = [r, g, b];
        }
        if let Some(n) = lut {
            d.lut = (!n.is_empty()).then_some(n);
        }
        d.lo = lo.unwrap_or(d.lo);
        d.hi = hi.unwrap_or(d.hi);
        d.gamma = gamma.unwrap_or(d.gamma);
        d.visible = visible.unwrap_or(d.visible);
        if let Some(l) = label {
            d.label = l;
        }
        if let Some(pts) = opacity {
            d.opacity = (!pts.is_empty()).then(|| pts.iter().map(|&(x, y)| [x, y]).collect());
        }
        if let Some(v) = iso {
            d.iso = (!v.is_nan()).then_some(v);
        }
        self.inner.set_channel(i, index, d).map_err(err)
    }

    /// The current layer's plane: [(axis, level-0 index, number of indices)] for the
    /// axes before y and x other than the channel axis.
    #[getter]
    fn position(&self) -> Vec<(String, f64, u64)> {
        self.inner
            .layers()
            .get(self.inner.current())
            .map(|l| l.position())
            .unwrap_or_default()
    }

    /// Move the plane (of the current layer, or `layer`) to level-0 index `index` on
    /// `axis` ("z", "t", ...).
    #[pyo3(signature = (axis, index, layer = None))]
    fn set_position(&mut self, axis: &str, index: f64, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner.set_position(i, axis, index).map_err(err)
    }

    /// A layer's transform (world to world, on top of its levels' placement) as the
    /// 2-D affine over (x, y): [[a, b, tx], [c, d, ty]].
    #[pyo3(signature = (layer = None))]
    fn transform(&self, layer: Option<usize>) -> PyResult<Vec<Vec<f64>>> {
        let i = self.layer_index(layer)?;
        Ok(rows(&self.inner.layer(i).map_err(err)?.transform().to_2d()))
    }

    /// A layer's whole transform as the 3-D affine over (x, y, z): 3 rows of 4.
    #[pyo3(signature = (layer = None))]
    fn transform_3d(&self, layer: Option<usize>) -> PyResult<Vec<Vec<f64>>> {
        let i = self.layer_index(layer)?;
        Ok(rows3(&self.inner.layer(i).map_err(err)?.transform()))
    }

    /// Set a layer's transform: 2 rows of 3 over (x, y) ([[a, b, tx], [c, d, ty]]), or
    /// 3 rows of 4 over (x, y, z). A 2-D image moves and turns in its plane only.
    #[pyo3(signature = (matrix, layer = None))]
    fn set_transform(&mut self, matrix: Vec<Vec<f64>>, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        let t = core::parse_transform(&matrix).map_err(err)?;
        self.inner.set_transform(i, t).map_err(err)
    }

    /// Take a layer back to where its image places it (the identity transform).
    #[pyo3(signature = (layer = None))]
    fn reset_transform(&mut self, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        self.inner
            .set_transform(i, core::Affine3::IDENTITY)
            .map_err(err)
    }

    /// Move a layer by `dx`, `dy` screen pixels (of the view under target pixel (`x`,
    /// `y`) when given: linked views).
    #[pyo3(signature = (dx, dy, layer = None, x = None, y = None))]
    fn move_layer(
        &mut self,
        dx: f64,
        dy: f64,
        layer: Option<usize>,
        x: Option<f64>,
        y: Option<f64>,
    ) -> PyResult<()> {
        finite(&[dx, dy])?;
        let i = self.layer_index(layer)?;
        match (x, y) {
            (Some(x), Some(y)) => self.inner.move_layer_at(i, x, y, dx, dy).map_err(err),
            _ => self.inner.move_layer(i, dx, dy).map_err(err),
        }
    }

    /// Turn a layer by `degrees` about the view's normal (clockwise on screen; a 2-D
    /// image about z) through world point `about` ((x, y) or (x, y, z)), by default the
    /// image's centre.
    #[pyo3(signature = (degrees, about = None, layer = None))]
    fn rotate_layer(
        &mut self,
        degrees: f64,
        about: Option<Vec<f64>>,
        layer: Option<usize>,
    ) -> PyResult<()> {
        finite(&[degrees])?;
        let i = self.layer_index(layer)?;
        let about = match about.as_deref() {
            None => None,
            Some([x, y]) => {
                let c = self.inner.layer(i).map_err(err)?.centre();
                Some([*x, *y, c[2]])
            }
            Some([x, y, z]) => Some([*x, *y, *z]),
            Some(_) => return Err(ViewerError::new_err("about is (x, y) or (x, y, z)")),
        };
        self.inner.rotate_layer(i, degrees, about).map_err(err)
    }

    /// Tilt a volume layer: `yaw` degrees about the screen's down axis and `pitch`
    /// degrees about its right axis, through the image's centre.
    #[pyo3(signature = (yaw, pitch, layer = None))]
    fn turn_layer(&mut self, yaw: f64, pitch: f64, layer: Option<usize>) -> PyResult<()> {
        finite(&[yaw, pitch])?;
        let i = self.layer_index(layer)?;
        self.inner.turn_layer(i, yaw, pitch).map_err(err)
    }

    /// Volumes: "nearest" (the voxel whose centre is nearest) or "linear" (trilinear
    /// between voxel centres) for a layer cut at an angle.
    #[pyo3(signature = (mode, layer = None))]
    fn set_interpolation(&mut self, mode: &str, layer: Option<usize>) -> PyResult<()> {
        let i = self.layer_index(layer)?;
        let linear = match mode {
            "linear" => true,
            "nearest" => false,
            _ => {
                return Err(ViewerError::new_err(format!(
                    "interpolation {mode:?}: \"nearest\" or \"linear\""
                )))
            }
        };
        self.inner.set_linear(i, linear).map_err(err)
    }

    /// The view's orientation: the screen's right and down directions and the view's
    /// normal, as world unit vectors (3 rows of 3).
    #[getter]
    fn orientation(&self) -> Vec<Vec<f64>> {
        let c = &self.inner.camera;
        vec![c.right.to_vec(), c.down.to_vec(), c.normal().to_vec()]
    }

    /// Set the view's orientation from the screen's right and down directions in the
    /// world (made unit and perpendicular), or by name: "xy" (along z), "xz" (x right, z
    /// down), "yz" (z right, y down). The world point at the centre stays.
    #[pyo3(signature = (right, down = None))]
    fn set_orientation(
        &mut self,
        right: &Bound<'_, PyAny>,
        down: Option<(f64, f64, f64)>,
    ) -> PyResult<()> {
        if let Ok(name) = right.extract::<String>() {
            return self.inner.look_along(&name).map_err(err);
        }
        let r: (f64, f64, f64) = right.extract()?;
        let d =
            down.ok_or_else(|| ViewerError::new_err("set_orientation(right, down) needs both"))?;
        self.inner
            .set_orientation([r.0, r.1, r.2], [d.0, d.1, d.2])
            .map_err(err)
    }

    /// Turn the view's plane: `yaw` degrees about the screen's down axis, `pitch` degrees
    /// about its right axis, keeping the world point under screen (`x`, `y`) (the centre
    /// by default).
    #[pyo3(signature = (yaw, pitch, x = None, y = None))]
    fn turn(&mut self, yaw: f64, pitch: f64, x: Option<f64>, y: Option<f64>) -> PyResult<()> {
        finite(&[yaw, pitch])?;
        let (w, h) = self.inner.size();
        self.inner.turn(
            yaw,
            pitch,
            x.unwrap_or(w as f64 / 2.0),
            y.unwrap_or(h as f64 / 2.0),
        );
        Ok(())
    }

    /// Where the view's plane can cut the visible layers along its normal: (first, last,
    /// now, step) in world units along the normal, `step` one voxel of the current layer
    /// along it; None without a visible layer.
    #[getter]
    fn depth_range(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner.depth_range()
    }

    /// Move the view's plane along its normal to depth `depth` (see `depth_range`).
    fn set_depth(&mut self, depth: f64) -> PyResult<()> {
        self.inner.set_depth(depth).map_err(err)
    }

    /// The world directions (unit vectors) of the image axes x, y and z of the current
    /// layer (or `layer`), its transform applied: where the dataset's own axes point.
    #[pyo3(signature = (layer = None))]
    fn axes(&self, layer: Option<usize>) -> PyResult<Vec<Vec<f64>>> {
        let i = self.layer_index(layer)?;
        Ok(self
            .inner
            .axes(i)
            .map_err(err)?
            .iter()
            .map(|a| a.to_vec())
            .collect())
    }

    /// Move the view's plane by `steps` voxels of the current layer along the view's
    /// normal (along z: one plane per step).
    #[pyo3(signature = (steps = 1.0, x = None, y = None))]
    fn step_depth(&mut self, steps: f64, x: Option<f64>, y: Option<f64>) -> PyResult<()> {
        finite(&[steps])?;
        match (x, y) {
            (Some(x), Some(y)) => self.inner.step_depth_at(x, y, steps).map_err(err),
            _ => self.inner.step_depth(steps).map_err(err),
        }
    }

    /// The world point (x, y, z) at the view's centre.
    #[getter]
    fn center_3d(&self) -> (f64, f64, f64) {
        let c = self.inner.camera.center;
        (c[0], c[1], c[2])
    }

    /// Put world point (`x`, `y`, `z`) at the view's centre, `scale` world units per
    /// pixel.
    fn look_at_3d(&mut self, x: f64, y: f64, z: f64, scale: f64) -> PyResult<()> {
        if !(scale > 0.0 && scale.is_finite() && x.is_finite() && y.is_finite() && z.is_finite()) {
            return Err(ViewerError::new_err(format!(
                "a view centred at ({x}, {y}, {z}) with scale {scale}"
            )));
        }
        self.inner.look_at_3d([x, y, z], scale);
        Ok(())
    }

    /// The world point (x, y, z) at screen pixel (`x`, `y`).
    fn screen_to_world_3d(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let w = self.inner.screen_to_world_3d(x, y);
        (w[0], w[1], w[2])
    }

    /// Bricks a volume layer's brick atlas holds (0 before a plane at an angle needed
    /// them).
    #[pyo3(signature = (layer = None))]
    fn brick_slots(&self, layer: Option<usize>) -> PyResult<u32> {
        let i = self.layer_index(layer)?;
        self.inner.brick_slots(i).map_err(err)
    }

    /// A layer's transform as an NGFF affine over its image's axes: n rows of n + 1
    /// (the last column the translation, world units), the identity outside y and x.
    #[pyo3(signature = (layer = None))]
    fn transform_matrix(&self, layer: Option<usize>) -> PyResult<Vec<Vec<f64>>> {
        let i = self.layer_index(layer)?;
        Ok(self.inner.layer(i).map_err(err)?.transform_matrix())
    }

    /// (origin x, origin y, world units per screen pixel): the world point at the
    /// top-left corner.
    #[getter]
    fn camera(&self) -> (f64, f64, f64) {
        let o = self.inner.screen_to_world(0.0, 0.0);
        (o[0], o[1], self.inner.camera.scale)
    }

    /// Set the camera: the world point at the top-left corner, world units per pixel
    /// (the turn stays).
    fn set_camera(&mut self, x: f64, y: f64, scale: f64) -> PyResult<()> {
        if !(scale > 0.0 && scale.is_finite() && x.is_finite() && y.is_finite()) {
            return Err(ViewerError::new_err(format!(
                "a camera at ({x}, {y}) with scale {scale}"
            )));
        }
        let (w, h) = self.inner.size();
        let mut cam = self.inner.camera;
        cam.scale = scale;
        cam.center = [0.0, 0.0, 0.0];
        // the top-left corner's offset from the centre
        let o = cam.plane(w, h).origin;
        self.inner.look_at([x - o[0], y - o[1]], scale);
        Ok(())
    }

    /// The world point at the view's centre.
    #[getter]
    fn center(&self) -> (f64, f64) {
        let c = self.inner.center();
        (c[0], c[1])
    }

    /// Put world point (`x`, `y`) at the view's centre, `scale` world units per pixel.
    fn look_at(&mut self, x: f64, y: f64, scale: f64) -> PyResult<()> {
        if !(scale > 0.0 && scale.is_finite() && x.is_finite() && y.is_finite()) {
            return Err(ViewerError::new_err(format!(
                "a view centred at ({x}, {y}) with scale {scale}"
            )));
        }
        self.inner.look_at([x, y], scale);
        Ok(())
    }

    /// The world point at screen pixel (`x`, `y`).
    fn screen_to_world(&self, x: f64, y: f64) -> (f64, f64) {
        let w = self.inner.screen_to_world(x, y);
        (w[0], w[1])
    }

    /// The world box (x0, y0, x1, y1) of the visible layers, or None.
    #[getter]
    fn bounds(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner.bounds().map(|b| (b[0], b[1], b[2], b[3]))
    }

    /// The level the current zoom draws for the current layer (0 the finest).
    #[getter]
    fn level(&self) -> usize {
        self.inner.level()
    }

    #[getter]
    fn adapter(&self) -> String {
        self.inner.adapter().to_string()
    }

    #[getter]
    fn size(&self) -> (u32, u32) {
        self.inner.size()
    }

    /// Tiles the GPU atlases hold at once (all layers).
    #[getter]
    fn atlas_slots(&self) -> u32 {
        self.inner.atlas_slots()
    }

    /// Tiles requested and not read yet.
    #[getter]
    fn pending(&self) -> usize {
        self.inner.pending()
    }

    /// Whether read tiles wait for the next frame.
    fn has_results(&self) -> bool {
        self.inner.has_results()
    }

    /// Whether the host should draw again soon (tiles on their way or waiting, or
    /// reading deferred until the view stops moving): repaint while true.
    fn wants_frame(&self) -> bool {
        self.inner.wants_frame()
    }

    /// The first error of any layer (a tile read, or a note from opening), or None.
    #[getter]
    fn error(&self) -> Option<String> {
        self.inner.error().map(str::to_string)
    }

    /// Draw one frame into the window: (visible, loaded, pending, level, missing).
    fn render(&mut self) -> PyResult<Stats> {
        self.inner.render().map(stats).map_err(err)
    }

    /// Draw one frame off-screen into `buffer`, a writable contiguous buffer of width x
    /// height x 4 bytes (e.g. a bytearray the widget keeps): (visible, loaded, pending,
    /// level, missing).
    fn render_into(&mut self, buffer: &Bound<'_, PyAny>) -> PyResult<Stats> {
        let buf = pyo3::buffer::PyBuffer::<u8>::get(buffer)?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(ViewerError::new_err(
                "render_into needs a writable, contiguous buffer",
            ));
        }
        // SAFETY: the buffer stays exported (alive, not resizable) while `buf` is held,
        // it is writable, and the GIL keeps other Python code off it during the call
        let out =
            unsafe { std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut u8, buf.len_bytes()) };
        self.inner.render_into(out).map(stats).map_err(err)
    }

    /// Draw one frame off-screen: (RGBA8 bytes, width, height, stats).
    fn render_rgba<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyBytes>, u32, u32, Stats)> {
        let (rgba, s) = self.inner.render_rgba().map_err(err)?;
        let (w, h) = self.inner.size();
        Ok((PyBytes::new(py, &rgba), w, h, stats(s)))
    }

    /// Wait (up to `timeout` seconds) until the view is sharp: every tile of the
    /// frame's levels in view read, so the next frame is complete; with `read_ahead`,
    /// also the tiles read ahead (ring, next planes). Tests, screenshots, the harness.
    #[pyo3(signature = (timeout = 30.0, read_ahead = false))]
    fn settle(&mut self, timeout: f64, read_ahead: bool) -> PyResult<Stats> {
        self.inner
            .settle(Duration::from_secs_f64(timeout.max(0.0)), read_ahead)
            .map(stats)
            .map_err(err)
    }

    /// What lies under screen point (`x`, `y`): {"world": (x, y), "pixel" and "values"
    /// of the current layer, "layers": [{"layer", "pixel", "values"}] of all}; "pixel"
    /// is the level-0 pixel (x, y) or None, "values" [{"channel", "value", "level"}]
    /// with each channel's value from the finest cached tile.
    fn pick<'py>(&self, py: Python<'py>, x: f64, y: f64) -> PyResult<Bound<'py, PyDict>> {
        let p = self.inner.pick(x, y).map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("world", (p.world[0], p.world[1], p.world[2]))?;
        let layers = PyList::empty(py);
        let mut current = (None, PyList::empty(py));
        let mut current_voxel = None;
        let mut current_well = None;
        let mut current_member = None;
        for lp in p.layers {
            let values = PyList::empty(py);
            for v in &lp.values {
                let e = PyDict::new(py);
                e.set_item("channel", v.channel)?;
                e.set_item("value", v.value)?;
                e.set_item("level", v.level)?;
                e.set_item("id", v.id)?;
                values.append(e)?;
            }
            let pixel = lp.pixel.map(|q| (q[0], q[1]));
            let voxel = lp.voxel.map(|q| (q[0], q[1], q[2]));
            let well = lp.well.clone();
            let member = lp.member.clone();
            if lp.layer == self.inner.current() {
                current = (pixel, values.clone());
                current_voxel = voxel;
                current_well = well.clone();
                current_member = member.clone();
            }
            let l = PyDict::new(py);
            l.set_item("layer", lp.layer)?;
            l.set_item("well", well)?;
            l.set_item("member", member)?;
            l.set_item("pixel", pixel)?;
            l.set_item("voxel", voxel)?;
            l.set_item("values", values)?;
            layers.append(l)?;
        }
        d.set_item("pixel", current.0)?;
        d.set_item("voxel", current_voxel)?;
        d.set_item("well", current_well)?;
        d.set_item("member", current_member)?;
        d.set_item("values", current.1)?;
        d.set_item("layers", layers)?;
        Ok(d)
    }

    /// The view state as JSON (camera, layers).
    fn view_state(&self) -> String {
        self.inner.view_state().to_json()
    }

    /// Apply a view state (JSON); fields it leaves out stay.
    fn set_view_state(&mut self, state: &str) -> PyResult<()> {
        let s = core::ViewState::from_json(state).map_err(err)?;
        self.inner.set_view_state(&s).map_err(err)
    }

    /// Wait until the GPU has finished the frames submitted (for timing).
    fn finish(&self) -> PyResult<()> {
        self.inner.finish().map_err(err)
    }
}

impl Viewer {
    /// `layer`, or the current layer; an error when there is none.
    fn layer_index(&self, layer: Option<usize>) -> PyResult<usize> {
        let i = layer.unwrap_or_else(|| self.inner.current());
        self.inner.layer(i).map_err(err)?;
        Ok(i)
    }
}

/// The navigation tree of the store at `path` as JSON (`micro_glancer.tree` parses it).
/// The one dataset `paths` make up (see the core's `one_dataset`): its path, or an
/// error naming the datasets when they are several.
#[pyfunction]
fn one_dataset(paths: Vec<PathBuf>) -> PyResult<PathBuf> {
    core::one_dataset(&paths).map_err(err)
}

#[pyfunction]
fn tree_json(path: PathBuf) -> PyResult<String> {
    core::tree(&path).map(|v| v.to_string()).map_err(err)
}

/// A plate's field for Python: None for every field.
fn field_out(field: usize) -> Option<usize> {
    (field != micro_glancer_core::ALL_FIELDS).then_some(field)
}

/// Opening an image in two steps, so the window need not wait: ``run()`` reads its
/// metadata (a plate: every field's) and its channels' starting contrast, on any thread
/// and without Python's lock, counting in ``progress`` the images opened; then
/// :meth:`Viewer.open_job` (or :meth:`Viewer.add_job`) on the viewer's thread shows it.
#[pyclass(frozen, module = "micro_glancer._core")]
pub struct OpenJob {
    path: PathBuf,
    field: usize,
    choices: core::Choices,
    progress: Arc<core::Progress>,
    result: Arc<Mutex<Option<Result<core::Opened, String>>>>,
    started: AtomicBool,
}

impl OpenJob {
    /// What the job read, once.
    fn take(&self) -> PyResult<core::Opened> {
        let mut slot = self
            .result
            .lock()
            .map_err(|_| ViewerError::new_err("an open job's lock is poisoned"))?;
        match slot.take() {
            Some(Ok(opened)) => Ok(opened),
            Some(Err(e)) => Err(ViewerError::new_err(e)),
            None => Err(ViewerError::new_err(format!(
                "{}: the open job has not run (or was shown already)",
                self.path.display()
            ))),
        }
    }

    /// The reading (on whichever thread calls it).
    fn read(&self) -> Result<core::Opened, String> {
        core::Opened::open_with(&self.path, self.field, None, self.choices, &self.progress)
            .map_err(|e| e.to_string())
    }
}

#[pymethods]
impl OpenJob {
    /// The image at `path` (a folder, or .zip / .ozx); a plate shows field `field` of
    /// every well (None: every field at its position); `packed`: its rows and columns
    /// without a well that holds images left out; `downsample`: how its zoomed-out levels
    /// are made online (see ``Viewer.set_downsample``; None: the default).
    #[new]
    #[pyo3(signature = (path, field = None, packed = false, downsample = None))]
    fn new(
        path: PathBuf,
        field: Option<usize>,
        packed: bool,
        downsample: Option<&str>,
    ) -> PyResult<Self> {
        let downsample = downsample
            .map(core::Downsample::named)
            .transpose()
            .map_err(err)?;
        Ok(Self {
            path,
            field: field.unwrap_or(core::ALL_FIELDS),
            choices: core::Choices { packed, downsample },
            progress: Arc::new(core::Progress::default()),
            result: Arc::new(Mutex::new(None)),
            started: AtomicBool::new(false),
        })
    }

    /// Read here (without Python's lock): raises ViewerError when the image cannot be
    /// opened (the viewer's ``open_job`` then raises it too).
    fn run(&self, py: Python<'_>) -> PyResult<()> {
        self.started.store(true, Ordering::SeqCst);
        let read = py.detach(|| self.read());
        let failed = read.as_ref().err().cloned();
        *self
            .result
            .lock()
            .map_err(|_| ViewerError::new_err("an open job's lock is poisoned"))? = Some(read);
        match failed {
            Some(e) => Err(ViewerError::new_err(e)),
            None => Ok(()),
        }
    }

    /// Read on a thread of its own (no Python runs there) and return at once; ``done``
    /// tells when it has finished, ``progress`` how far it is.
    fn start(&self) -> PyResult<()> {
        if self.started.swap(true, Ordering::SeqCst) {
            return Err(ViewerError::new_err("the open job has started already"));
        }
        let (path, field) = (self.path.clone(), self.field);
        let (progress, result) = (self.progress.clone(), self.result.clone());
        std::thread::Builder::new()
            .name("micro-glancer-open".into())
            .spawn(move || {
                let read = core::Opened::open(&path, field, &progress).map_err(|e| e.to_string());
                if let Ok(mut slot) = result.lock() {
                    *slot = Some(read);
                }
            })
            .map_err(|e| ViewerError::new_err(format!("cannot start a thread: {e}")))?;
        Ok(())
    }

    /// Whether the reading has finished (successfully or not).
    #[getter]
    fn done(&self) -> bool {
        self.result.lock().map(|r| r.is_some()).unwrap_or(true)
    }

    /// The error of a finished reading, or None.
    #[getter]
    fn error(&self) -> Option<String> {
        match self.result.lock().ok()?.as_ref()? {
            Err(e) => Some(e.clone()),
            Ok(_) => None,
        }
    }

    /// (images opened, images to open): a plate's fields, a group's members, 1 for an
    /// image; (0, 0) before they are known.
    #[getter]
    fn progress(&self) -> (usize, usize) {
        self.progress.get()
    }

    /// The image's path.
    #[getter]
    fn path(&self) -> PathBuf {
        self.path.clone()
    }
}

/// Load the GPU driver and make a device once, without Python's lock (on any thread): the
/// first viewer of a process otherwise takes about a second longer than the next ones.
/// Returns the adapter's description.
///
/// With `background` true it runs on a thread of its own (no Python runs there) and
/// returns None at once.
#[pyfunction]
#[pyo3(signature = (software = false, background = false))]
fn warm_up(py: Python<'_>, software: bool, background: bool) -> PyResult<Option<String>> {
    if background {
        std::thread::Builder::new()
            .name("micro-glancer-warm-up".into())
            .spawn(move || {
                let _ = core::Viewer::warm_up(software);
            })
            .map_err(|e| ViewerError::new_err(format!("cannot start a thread: {e}")))?;
        return Ok(None);
    }
    py.detach(|| core::Viewer::warm_up(software).map_err(|e| e.to_string()))
        .map(Some)
        .map_err(ViewerError::new_err)
}

/// A histogram to read later (from :meth:`Viewer.histogram_job`): ``run()`` reads and
/// counts on any thread, without Python's lock; the result is the same dict as
/// :meth:`Viewer.histogram` gives.
#[pyclass(frozen, module = "micro_glancer._core")]
pub struct HistogramJob {
    job: Arc<core::HistogramJob>,
    bins: usize,
    range: Option<(f64, f64)>,
    result: Arc<Mutex<Option<Result<core::Histogram, String>>>>,
    started: AtomicBool,
}

#[pymethods]
impl HistogramJob {
    /// Read and count here (without Python's lock): {"counts", "edges", "lo", "hi",
    /// "level"}.
    fn run<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (job, bins, range) = (&self.job, self.bins, self.range);
        let h = py.detach(|| job.run(bins, range)).map_err(err)?;
        histogram_dict(py, h)
    }

    /// Read and count on a thread of its own (no Python runs there) and return at once;
    /// ``done`` tells when it has finished, ``result()`` gives the histogram.
    fn start(&self) -> PyResult<()> {
        if self.started.swap(true, Ordering::SeqCst) {
            return Err(ViewerError::new_err(
                "the histogram job has started already",
            ));
        }
        let (job, bins, range, result) =
            (self.job.clone(), self.bins, self.range, self.result.clone());
        std::thread::Builder::new()
            .name("micro-glancer-histogram".into())
            .spawn(move || {
                let h = job.run(bins, range).map_err(|e| e.to_string());
                if let Ok(mut slot) = result.lock() {
                    *slot = Some(h);
                }
            })
            .map_err(|e| ViewerError::new_err(format!("cannot start a thread: {e}")))?;
        Ok(())
    }

    /// Whether a started job has finished.
    #[getter]
    fn done(&self) -> bool {
        self.result.lock().map(|r| r.is_some()).unwrap_or(true)
    }

    /// A finished started job's histogram (the dict :meth:`run` gives); raises
    /// ViewerError when it failed or has not finished.
    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let slot = self
            .result
            .lock()
            .map_err(|_| ViewerError::new_err("a histogram job's lock is poisoned"))?;
        match slot.as_ref() {
            Some(Ok(h)) => histogram_dict(py, h.clone()),
            Some(Err(e)) => Err(ViewerError::new_err(e.clone())),
            None => Err(ViewerError::new_err("the histogram job has not finished")),
        }
    }

    /// The level the values come from.
    #[getter]
    fn level(&self) -> usize {
        self.job.level
    }
}

/// A histogram as Python sees it: {"counts", "edges" (bins + 1), "lo", "hi", "level"}.
fn histogram_dict(py: Python<'_>, h: core::Histogram) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let step = (h.hi - h.lo) / h.counts.len() as f64;
    let edges: Vec<f64> = (0..=h.counts.len())
        .map(|k| h.lo + k as f64 * step)
        .collect();
    d.set_item("counts", h.counts)?;
    d.set_item("edges", edges)?;
    d.set_item("lo", h.lo)?;
    d.set_item("hi", h.hi)?;
    d.set_item("level", h.level)?;
    Ok(d)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tree_json, m)?)?;
    m.add_function(wrap_pyfunction!(one_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(warm_up, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("ViewerError", m.py().get_type::<ViewerError>())?;
    // a Rust panic reaches Python as this (a BaseException): hosts catch it with errors
    m.add(
        "PanicException",
        m.py().get_type::<pyo3::panic::PanicException>(),
    )?;
    m.add("COLOUR_MAPS", core::COLOUR_MAPS.to_vec())?;
    m.add("ALIGNED", core::ALIGNED)?;
    m.add_class::<Viewer>()?;
    m.add_class::<HistogramJob>()?;
    m.add_class::<OpenJob>()?;
    Ok(())
}
