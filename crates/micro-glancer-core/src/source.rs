//! An OME-Zarr image as the viewer reads it: every level of its first multiscale, each
//! placed in world space by its matrix (from ozp-in-Rust, DR9), read in tiles through
//! dyna's arrays crate.
//!
//! The last two axes are the plane's y and x. Of the axes before them, the channel axis
//! (type "channel", or named "c") gives the channels; the others (z, t, ...) are the
//! plane's position, held in level-0 index units and mapped into each level through the
//! levels' scales and translations (a coarser level of a 3-D pyramid has fewer planes).
//!
//! World coordinates follow NGFF: a level's matrix maps a pixel's index to the world
//! position of the pixel's centre. A world point shows the pixel whose centre is nearest.
//!
//! A label image (one with "image-label" metadata, usually in an image's `labels/` group)
//! keeps its stored integers: texels of its own width (8, 16, 32 bits, or two 32-bit
//! halves for 64), never cast to float, so every id stays exact.
//!
//! A plate (NGFF "plate" metadata) opens as one image: its wells on a grid, one field
//! of each (see `plate.rs`).
//!
//! The axis right before y, when it is spatial (type "space", or named "z") and not the
//! channel axis, is the image's z: such an image is a volume, placed in 3-D by its
//! matrix's x, y and z rows and columns, and can be cut by planes at any angle.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use microgate::arrays::{read, Cast, DType, Mean, SourceRef};
use microgate::model;
use microgate::ozp::{Axis, Location, Omero, Scene};
use microgate::transforms::Matrix;
use serde_json::Value;

use crate::geom::Affine3;
use crate::mosaic::{
    arrange, compatible, layout, mosaic_array, Arrangement, Member, MosaicArray, Placed,
};
use crate::plate::{par_map, PlateInfo, PlateLayout};
use crate::ViewerError;

fn err(e: impl std::fmt::Display) -> ViewerError {
    ViewerError(e.to_string())
}

/// How tiles are kept on the GPU: the image's own type where a texture format holds it
/// exactly, float32 otherwise (32- and 64-bit integers and floats, float16, booleans as
/// uint8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Texel {
    U8,
    I8,
    U16,
    I16,
    F32,
    /// Label images: 32-bit ids (signed ids by their bits).
    L32,
    /// Label images: 64-bit ids, as two 32-bit halves (low, high).
    L64,
}

impl Texel {
    /// The texel type for `dtype`, and the type tiles are cast to first (None: as read).
    fn of(dtype: DType) -> Result<(Texel, Option<DType>), ViewerError> {
        Ok(match dtype {
            DType::UInt8 => (Texel::U8, None),
            DType::Int8 => (Texel::I8, None),
            DType::UInt16 => (Texel::U16, None),
            DType::Int16 => (Texel::I16, None),
            DType::Float32 => (Texel::F32, None),
            DType::Bool => (Texel::U8, Some(DType::UInt8)),
            DType::Complex64 | DType::Complex128 => {
                return Err(err(format!(
                    "a {} image: complex values have no display yet",
                    dtype.name()
                )))
            }
            _ => (Texel::F32, Some(DType::Float32)),
        })
    }

    /// The texel type for a label image of `dtype`: its own width, the bits kept (a
    /// signed id by its bits); booleans as 8 bits. Floats are refused.
    pub fn of_labels(dtype: DType) -> Result<Texel, ViewerError> {
        Ok(match dtype {
            DType::UInt8 | DType::Int8 | DType::Bool => Texel::U8,
            DType::UInt16 | DType::Int16 => Texel::U16,
            DType::UInt32 | DType::Int32 => Texel::L32,
            DType::UInt64 | DType::Int64 => Texel::L64,
            _ => {
                return Err(err(format!(
                    "a label image of {}: label ids are integers",
                    dtype.name()
                )))
            }
        })
    }

    pub fn dtype(self) -> DType {
        match self {
            Texel::U8 => DType::UInt8,
            Texel::I8 => DType::Int8,
            Texel::U16 => DType::UInt16,
            Texel::I16 => DType::Int16,
            Texel::F32 => DType::Float32,
            Texel::L32 => DType::UInt32,
            Texel::L64 => DType::UInt64,
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            Texel::U8 | Texel::I8 => 1,
            Texel::U16 | Texel::I16 => 2,
            Texel::F32 | Texel::L32 => 4,
            Texel::L64 => 8,
        }
    }

    /// Value `i` of `data` as an id: its bits as an unsigned integer (exact).
    pub fn id(self, data: &[u8], i: usize) -> u64 {
        let b = self.bytes();
        let mut v = [0u8; 8];
        v[..b].copy_from_slice(&data[i * b..i * b + b]);
        match self {
            Texel::F32 => self.value(data, i).max(0.0) as u64,
            _ => u64::from_le_bytes(if cfg!(target_endian = "little") {
                v
            } else {
                let mut w = [0u8; 8];
                for k in 0..b {
                    w[k] = v[b - 1 - k];
                }
                w
            }),
        }
    }

    /// Value `i` of `data` (native byte order).
    pub fn value(self, data: &[u8], i: usize) -> f64 {
        match self {
            Texel::U8 => data[i] as f64,
            Texel::I8 => data[i] as i8 as f64,
            Texel::U16 => u16::from_ne_bytes([data[2 * i], data[2 * i + 1]]) as f64,
            Texel::I16 => i16::from_ne_bytes([data[2 * i], data[2 * i + 1]]) as f64,
            Texel::F32 => f32::from_ne_bytes([
                data[4 * i],
                data[4 * i + 1],
                data[4 * i + 2],
                data[4 * i + 3],
            ]) as f64,
            Texel::L32 | Texel::L64 => self.id(data, i) as f64,
        }
    }

    /// The type's own range, for contrast limits when nothing better is known.
    pub fn range(self) -> (f64, f64) {
        match self {
            Texel::U8 => (0.0, 255.0),
            Texel::I8 => (-128.0, 127.0),
            Texel::U16 => (0.0, 65535.0),
            Texel::I16 => (-32768.0, 32767.0),
            Texel::F32 => (0.0, 1.0),
            Texel::L32 => (0.0, u32::MAX as f64),
            Texel::L64 => (0.0, u64::MAX as f64),
        }
    }
}

/// A 2-D affine map of (x, y): `[x', y'] = m * [x, y, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2 {
    pub m: [[f64; 3]; 2],
}

impl Affine2 {
    pub const IDENTITY: Affine2 = Affine2 {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };

    /// A shift by (`dx`, `dy`).
    pub fn translation(dx: f64, dy: f64) -> Self {
        Self {
            m: [[1.0, 0.0, dx], [0.0, 1.0, dy]],
        }
    }

    /// A turn by `degrees` about (`cx`, `cy`). With y pointing down (as image rows and
    /// the screen do) a positive angle turns clockwise.
    pub fn rotation(degrees: f64, cx: f64, cy: f64) -> Self {
        let (s, c) = degrees.to_radians().sin_cos();
        Self {
            m: [[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy]],
        }
    }

    /// `self` after `first`: x -> self(first(x)).
    pub fn after(&self, first: &Affine2) -> Self {
        let (a, b) = (&self.m, &first.m);
        let mut m = [[0.0; 3]; 2];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = a[r][0] * b[0][c] + a[r][1] * b[1][c];
            }
            row[2] += a[r][2];
        }
        Self { m }
    }

    /// Whether the linear part is the identity (only a shift), within `tol`.
    pub fn is_translation(&self, tol: f64) -> bool {
        let m = &self.m;
        (m[0][0] - 1.0).abs() <= tol
            && m[0][1].abs() <= tol
            && m[1][0].abs() <= tol
            && (m[1][1] - 1.0).abs() <= tol
    }

    pub fn is_finite(&self) -> bool {
        self.m.iter().flatten().all(|v| v.is_finite())
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.m;
        (
            m[0][0] * x + m[0][1] * y + m[0][2],
            m[1][0] * x + m[1][1] * y + m[1][2],
        )
    }

    /// The linear part applied to a step (`dx`, `dy`).
    pub fn linear(&self, dx: f64, dy: f64) -> (f64, f64) {
        let m = &self.m;
        (m[0][0] * dx + m[0][1] * dy, m[1][0] * dx + m[1][1] * dy)
    }

    pub fn det(&self) -> f64 {
        self.m[0][0] * self.m[1][1] - self.m[0][1] * self.m[1][0]
    }

    pub fn inverse(&self) -> Option<Self> {
        let d = self.det();
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        let m = &self.m;
        let (a, b, c, e) = (m[1][1] / d, -m[0][1] / d, -m[1][0] / d, m[0][0] / d);
        Some(Self {
            m: [
                [a, b, -(a * m[0][2] + b * m[1][2])],
                [c, e, -(c * m[0][2] + e * m[1][2])],
            ],
        })
    }
}

/// One resolution level.
pub struct Level {
    pub path: String,
    pub shape: Vec<u64>,
    array: SourceRef,
    pub width: u64,
    pub height: u64,
    /// Index (x, y) to world (x, y) in the plane.
    pub to_world: Affine2,
    pub to_index: Affine2,
    /// World units per pixel (the square root of the plane's area scale).
    pub pixel: f64,
    /// Index (x, y, z) to world (x, y, z) and back; z is the identity for a 2-D image.
    pub to_world3: Affine3,
    pub to_index3: Affine3,
    /// Voxels along z (1 for a 2-D image).
    pub depth: u64,
    /// Per axis: index to world scale and translation (used for the axes before y, x).
    lead: Vec<(f64, f64)>,
    /// What the store decodes at once (a sharded array's inner chunk, else its chunk),
    /// when the level is a plain Zarr array in a folder; None for mosaics, plates and
    /// zips (their tiles are read from blocks in their plane).
    pub unit: Option<Vec<u64>>,
}

impl Level {
    /// Bytes per element of the level's array.
    pub fn item(&self) -> u64 {
        self.array.dtype().size() as u64
    }

    /// A level of `shape` read from `array`, placed in world space by `m` (the level's
    /// matrix over its axes, homogeneous: index to world): the plane's y and x are the
    /// last two axes, `z_axis` the volume's z.
    fn placed(
        path: String,
        shape: Vec<u64>,
        array: SourceRef,
        m: &Matrix,
        z_axis: Option<usize>,
        unit: Option<Vec<u64>>,
    ) -> Result<Self, ViewerError> {
        let n = shape.len();
        let (y, x) = (n - 2, n - 1);
        if m.ndim() != n {
            return Err(err(format!(
                "level {path:?}: a matrix over {} axes for {n} axes",
                m.ndim()
            )));
        }
        let to_world = Affine2 {
            m: [
                [m.get(x, x), m.get(x, y), m.get(x, n)],
                [m.get(y, x), m.get(y, y), m.get(y, n)],
            ],
        };
        let to_index = to_world.inverse().ok_or_else(|| {
            err(format!(
                "level {path:?}: its y-x placement cannot be inverted"
            ))
        })?;
        let to_world3 = match z_axis {
            None => Affine3::from_2d(&to_world),
            Some(z) => Affine3 {
                m: [
                    [m.get(x, x), m.get(x, y), m.get(x, z), m.get(x, n)],
                    [m.get(y, x), m.get(y, y), m.get(y, z), m.get(y, n)],
                    [m.get(z, x), m.get(z, y), m.get(z, z), m.get(z, n)],
                ],
            },
        };
        let to_index3 = to_world3.inverse().ok_or_else(|| {
            err(format!(
                "level {path:?}: its z-y-x placement cannot be inverted"
            ))
        })?;
        Ok(Level {
            path,
            width: shape[x],
            height: shape[y],
            depth: z_axis.map_or(1, |z| shape[z]),
            to_world3,
            to_index3,
            shape,
            array,
            pixel: to_world.det().abs().sqrt(),
            to_world,
            to_index,
            lead: (0..n).map(|a| (m.get(a, a), m.get(a, n))).collect(),
            unit,
        })
    }
}

impl Level {
    /// Per axis, the world length of one index step: the lengths of the y-x placement's
    /// columns for y and x, the matrix's diagonal for the others.
    pub fn scales(&self) -> Vec<f64> {
        let n = self.shape.len();
        let m = &self.to_world.m;
        (0..n)
            .map(|a| {
                if a + 1 == n {
                    m[0][0].hypot(m[1][0])
                } else if a + 2 == n {
                    m[0][1].hypot(m[1][1])
                } else {
                    self.lead[a].0.abs()
                }
            })
            .collect()
    }
}

/// A channel as the image describes it (omero), or as defaults give it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelInfo {
    pub label: String,
    pub color: [f32; 3],
    /// omero's window (start, end), if given.
    pub window: Option<(f64, f64)>,
    pub active: bool,
}

/// An opened image.
pub struct Source {
    pub axes: Vec<String>,
    pub levels: Vec<Level>,
    pub channel_axis: Option<usize>,
    /// The z axis (see the module's notes), if the image is a volume.
    pub z_axis: Option<usize>,
    /// The axes before y and x other than the channel axis (z, t, ...).
    pub plane_axes: Vec<usize>,
    pub channels: Vec<ChannelInfo>,
    /// Where the image opens on its plane axes (level-0 indices): omero's defaultZ and
    /// defaultT where given, else 0.
    pub default_position: Vec<f64>,
    pub dtype: String,
    pub texel: Texel,
    pub version: String,
    /// The NGFF affine (n rows of n + 1, over the image's axes) of an edge from the
    /// image's own coordinate system to the "aligned" one (NGFF 0.6), if there is one.
    pub aligned: Option<Vec<Vec<f64>>>,
    /// A label image (its ids kept exact; see the module's notes).
    pub label: bool,
    /// Its ids are signed (shown as such when picked).
    pub signed: bool,
    /// Where the image is (for its label images); None for a file opened through
    /// microgate (the microscopes' own formats have no label images).
    pub(crate) location: Option<Location>,
    /// A plate: its layout (the image is its wells on a grid).
    pub plate: Option<PlateLayout>,
    /// A well or a collection: its members, each at its position (see `mosaic.rs`).
    pub members: Option<Placed>,
    /// A file read through microgate: which group of its images this is (decision
    /// V-7b: images that fit together share a layer), and the group's name (its first
    /// image's); None for OME-Zarr.
    pub part: Option<usize>,
    pub part_name: Option<String>,
    /// Per axis, the unit of its world coordinates as the image gives it (NGFF's axis
    /// unit, or the file's pixel size unit), None where it gives none.
    pub units: Vec<Option<String>>,
    /// Its zoomed-out levels made online, after the stored ones (see [`Downsample`]).
    pub overview: Overview,
    /// A file read through microgate: what the Contents panel lists beside its groups
    /// (None for OME-Zarr).
    pub file: Option<FileFacts>,
}

/// A file read through microgate, beside its groups of images: its format, the
/// attachments it holds (images that are not data: a label, a macro picture), and the
/// datasets derived from it that its folder holds (Yokogawa CQ1's projections beside
/// its measurement: they open on their own, see micro-reader's `folders::main_data`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FileFacts {
    pub format: String,
    pub attachments: Vec<String>,
    pub related: Vec<PathBuf>,
}

impl FileFacts {
    fn of(path: &Path, file: &microgate::File) -> Self {
        let attachments = file
            .images()
            .iter()
            .filter(|im| im.attachment)
            .map(|im| im.name.clone())
            .collect();
        Self {
            format: file.format().to_string(),
            attachments,
            related: related_sets(path),
        }
    }
}

/// The datasets derived from the one at `path` (an index file, or a folder that opens
/// its main data): the other OME companions beside it that share its UUID.
pub fn related_sets(path: &Path) -> Vec<PathBuf> {
    use microgate::reader::folders::derived_sets;
    if !path.is_dir() {
        return derived_sets(path);
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    files
        .iter()
        .map(|p| derived_sets(p))
        .find(|d| !d.is_empty())
        .unwrap_or_default()
}

/// A volume without stored levels gets levels made online (z too) until its larger side
/// in y-x is at most this many voxels: zoomed out, its bricks are then few.
const VOLUME_COARSEST: u64 = 256;
/// A plane image's levels made online go on until its larger side is at most this.
const PLANE_COARSEST: u64 = 2048;

/// How an image's zoomed-out levels are made online where its stored levels stop above
/// the overview size (an image without levels, a plate, a mosaic of fields; Bugra,
/// 2026-12-11): every f-th pixel (`Stride`: read by stepped reads, so a file's image
/// decodes only the rows and tiles that hold them; fast), the average of each f x f
/// block (`Mean`: smoother, reads every pixel), or none (`Off`: zoomed out reads the
/// coarsest stored level). A label image is always strided (an average mixes its ids).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Downsample {
    Off,
    #[default]
    Stride,
    Mean,
}

impl Downsample {
    /// Its name ("off", "stride", "mean").
    pub fn name(self) -> &'static str {
        match self {
            Downsample::Off => "off",
            Downsample::Stride => "stride",
            Downsample::Mean => "mean",
        }
    }

    /// The one named `name`.
    pub fn named(name: &str) -> Result<Self, ViewerError> {
        match name {
            "off" => Ok(Downsample::Off),
            "stride" => Ok(Downsample::Stride),
            "mean" => Ok(Downsample::Mean),
            other => Err(err(format!(
                "downsampling {other:?}: one of \"off\", \"stride\", \"mean\""
            ))),
        }
    }
}

/// How a layer opens, as chosen for it: a plate's wells packed (see
/// [`PlateInfo::cells`]), and how its zoomed-out levels are made online (None: by
/// default, `Stride` where the stored levels stop above the overview size).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choices {
    pub packed: bool,
    pub downsample: Option<Downsample>,
}

/// An image's zoomed-out levels made online (see [`Downsample`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overview {
    /// what was chosen (None: the default)
    pub chosen: Option<Downsample>,
    /// how its levels are made: the choice, else the default
    pub how: Downsample,
    /// its stored levels stop above the overview size: levels are made unless `Off`
    pub needed: bool,
    /// how many levels were made (after the stored ones)
    pub made: usize,
}

/// What the strided levels keep of their pieces (see `reduced.rs`): one store for the
/// process, holding at most what the gate grants it ([`gate`]).
fn reduced_store() -> &'static std::sync::Arc<crate::reduced::Store> {
    static STORE: std::sync::OnceLock<std::sync::Arc<crate::reduced::Store>> =
        std::sync::OnceLock::new();
    STORE
        .get_or_init(|| crate::reduced::Store::new(|| gate().shares().map_or(0, |s| s.kept) as u64))
}

/// [`Source::open_field`]'s field for every field of each well.
pub const ALL_FIELDS: usize = usize::MAX;

/// Image `i` of `file` as a member (see `mosaic.rs`): its levels as microgate's sources,
/// each level's matrix from the file's pixel sizes and position (see
/// [`Source::open_file`]), its channels' names and colours in omero's form.
fn file_member(file: &Arc<microgate::File>, i: usize) -> Result<Member, String> {
    microgate::model::Image::from_file(file, i)
        .map(Member::from_image)
        .map_err(|e| e.to_string())
}

/// Whether `path` opens through microgate as one of the microscopes' own formats: not an
/// OME-Zarr store (a folder) or an OME-Zarr zip (`.zip`, `.ozx`), which open as before.
pub(crate) fn is_original(path: &Path) -> bool {
    let zipped = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip") || e.eq_ignore_ascii_case("ozx"));
    !zipped && path.exists() && !microgate::is_ome_zarr(path)
}

/// The process's gate to the microscopes' own formats (decision V-10 = a): a quarter of
/// the machine's memory for reading (micro-reader's decoding and its cache), on every
/// thread the process may use. A quarter of that, at most 1 GB, is what the strided
/// levels keep (`reduced.rs`), taken from micro-reader's cache share so both stay within
/// the budget (Bugra, 2026-12-16); a Columbus plate of 10,640 fields in 4 channels keeps
/// about 600 MB. The viewer's own tile cache is apart from it.
fn gate() -> &'static microgate::Gate {
    static GATE: std::sync::OnceLock<microgate::Gate> = std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let memory = microgate::reader::memory::physical_memory().unwrap_or(8 << 30);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let gate = microgate::Gate::with_budget(memory / 4, threads);
        gate.keep((memory / 16).min(1 << 30));
        gate
    })
}

/// The one dataset `paths` make up (decision V-12): the path itself when there is one;
/// for several, the first of them whose file reads all the others (its file set's
/// members and side files: the TIFFs of an OME companion, a Leica XLEF's XLIFs). Paths
/// that are several datasets are refused, naming them: open one dataset at a time.
pub fn one_dataset(paths: &[PathBuf]) -> Result<PathBuf, ViewerError> {
    let (first, rest) = paths.split_first().ok_or_else(|| err("no path given"))?;
    if rest.is_empty() {
        return Ok(first.clone());
    }
    let key = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let wanted: Vec<PathBuf> = paths.iter().map(|p| key(p)).collect();
    for (i, path) in paths.iter().enumerate() {
        if !is_original(path) || path.is_dir() {
            continue;
        }
        let Ok(file) = gate().open(path) else {
            continue;
        };
        let mut covered: Vec<PathBuf> = file
            .member_files()
            .into_iter()
            .chain(file.side_files())
            .map(|p| key(&p))
            .collect();
        covered.push(wanted[i].clone());
        if wanted.iter().all(|w| covered.contains(w)) {
            return Ok(path.clone());
        }
    }
    let names: Vec<String> = paths
        .iter()
        .map(|p| {
            p.file_name()
                .map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into())
        })
        .collect();
    Err(err(format!(
        "several datasets: {}; open one dataset at a time (Add layer puts another on top)",
        names.join(", ")
    )))
}

/// Default colours for `n` channels without colours of their own.
fn default_colors(n: usize) -> Vec<[f32; 3]> {
    const CYCLE: [[f32; 3]; 7] = [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    match n {
        1 => vec![[1.0, 1.0, 1.0]],
        3 => vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        _ => (0..n).map(|i| CYCLE[i % CYCLE.len()]).collect(),
    }
}

/// The channels of an image with `n` of them, as its `omero` block (`omero`, as stored)
/// describes them (ozp's [`Omero`]), defaults filling in what it leaves out.
fn channels_from(omero: Option<&Omero>, n: usize) -> Vec<ChannelInfo> {
    let defaults = default_colors(n);
    let omero = omero.cloned().unwrap_or_default();
    let grey = omero.greyscale() && n == 1;
    (0..n)
        .map(|i| {
            let c = omero.channels.get(i).cloned().unwrap_or_default();
            let color = if grey {
                [1.0, 1.0, 1.0]
            } else {
                c.rgb()
                    .map(|[r, g, b]| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0])
                    .unwrap_or(defaults[i])
            };
            ChannelInfo {
                label: c.label.unwrap_or_else(|| format!("channel {i}")),
                color,
                window: c.window.and_then(|w| w.shown()),
                active: c.active.unwrap_or(true),
            }
        })
        .collect()
}

/// The channel axis and the z axis (see the module's notes) of `axes`, whose finest
/// level has `shape0`: a z of one plane is no volume's z (the image is drawn as 2-D).
pub(crate) fn axis_roles(axes: &[Axis], shape0: &[u64]) -> (Option<usize>, Option<usize>) {
    let n = axes.len();
    let y = n - 2;
    let channel_axis = axes[..y]
        .iter()
        .position(|a| a.kind.as_deref() == Some("channel"))
        .or_else(|| axes[..y].iter().position(|a| a.name == "c"));
    let z_axis = (n >= 3)
        .then_some(n - 3)
        .filter(|&a| Some(a) != channel_axis)
        .filter(|&a| axes[a].kind.as_deref() == Some("space") || axes[a].name == "z")
        .filter(|&a| shape0.get(a).is_some_and(|&s| s > 1));
    (channel_axis, z_axis)
}

/// Where an image opens on its plane axes: omero's defaultZ / defaultT, else 0.
fn default_position_of(
    omero: Option<&Omero>,
    axes: &[String],
    plane_axes: &[usize],
    shape: &[u64],
) -> Vec<f64> {
    let omero = omero.cloned().unwrap_or_default();
    plane_axes
        .iter()
        .map(|&a| {
            let v = match axes[a].as_str() {
                "z" => omero.default_z,
                "t" => omero.default_t,
                _ => return 0.0,
            };
            v.unwrap_or(0.0).clamp(0.0, (shape[a].max(1) - 1) as f64)
        })
        .collect()
}

impl Source {
    /// The image at `path`: a folder, or a zip file (`.zip`, `.ozx`) holding the image at
    /// its root, placed among its neighbours (ozp's `placement`). A plate opens with
    /// every field of every well at its position; a well with its fields, a
    /// bioformats2raw collection with its series, each at its position (see `mosaic.rs`).
    pub fn open(path: &Path) -> Result<Self, ViewerError> {
        Self::open_field(path, ALL_FIELDS)
    }

    /// As [`Source::open`]; a plate shows field `field` of every well ([`ALL_FIELDS`]:
    /// every field).
    pub fn open_field(path: &Path, field: usize) -> Result<Self, ViewerError> {
        Self::open_counted(path, field, &Progress::default())
    }

    /// As [`Source::open_field`], counting in `progress` the images opened (a plate's
    /// fields, a group's members; one for an image).
    pub fn open_counted(
        path: &Path,
        field: usize,
        progress: &Progress,
    ) -> Result<Self, ViewerError> {
        Self::open_with(path, field, Choices::default(), progress)
    }

    /// As [`Source::open_counted`], as `choices` says: a plate's rows and columns without
    /// a well that holds images left out (see [`PlateInfo::cells`]), the zoomed-out levels
    /// made online (see [`Downsample`]).
    pub fn open_with(
        path: &Path,
        field: usize,
        choices: Choices,
        progress: &Progress,
    ) -> Result<Self, ViewerError> {
        if is_original(path) {
            // the file's first group (Opened opens every group as a layer)
            return Ok(Self::open_file(path, Some(0), field, choices, progress)?.remove(0));
        }
        let location = Location::of(path);
        if let Some(plate) = model::Plate::read(&location) {
            return Self::open_plate(plate, field, choices, progress);
        }
        if let Some(group) = model::Group::read(&location) {
            return Self::open_group(group, choices.downsample, progress);
        }
        progress.start(1);
        let opened = Self::open_image(location, choices.downsample);
        progress.tick();
        opened
    }

    /// One image (not a plate or a group), with levels made online after its stored ones
    /// where those stop above the overview size (see [`Downsample`], `chosen`).
    fn open_image(location: Location, chosen: Option<Downsample>) -> Result<Self, ViewerError> {
        // microgate's model of the image: its first multiscale, every level's array and
        // matrix with its place among its neighbours (NGFF 0.6: its owner's scene; a
        // label image: its image's), its omero block and its role
        let image = model::Image::from_zarr(&location, "", "", None).map_err(|e| err(e.message))?;
        let label = image.role == model::Role::Label;
        let mut signed = false;
        let n = image.axes.len();
        if n < 2 {
            return Err(err("a plane needs at least two axes"));
        }
        let axes = image.axis_names();
        let y = n - 2;
        let (channel_axis, z_axis) = axis_roles(&image.axes, image.shape());
        let mut levels = Vec::new();
        let mut texel = None;
        let mut dtype_name = String::new();
        let mut last = None;
        for lv in &image.levels {
            let source = lv.array.clone();
            let shape = source.shape().to_vec();
            let dtype = source.dtype();
            let cast = match texel {
                None if label => {
                    dtype_name = dtype.name().to_string();
                    signed = matches!(
                        dtype,
                        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
                    );
                    let t = Texel::of_labels(dtype)?;
                    texel = Some(t);
                    (dtype == DType::Bool).then_some(DType::UInt8)
                }
                None => {
                    dtype_name = dtype.name().to_string();
                    let (t, cast) = Texel::of(dtype)?;
                    texel = Some(t);
                    cast
                }
                // labels: the bits as they are when the width matches
                Some(t) if label && dtype.size() == t.bytes() && dtype != DType::Bool => None,
                // a level of another type than the first is cast to the first's texels
                Some(t) => (dtype != t.dtype()).then_some(t.dtype()),
            };
            let array: SourceRef = match cast {
                Some(to) => Arc::new(Cast::new(source.clone(), to).map_err(err)?),
                None => source.clone(),
            };
            // folders only: a zip's or a mosaic's tiles are read from blocks in their plane
            let unit = match &location {
                Location::Folder(_) => lv.unit.clone(),
                Location::Zip { .. } => None,
            };
            last = Some((source, lv.matrix.clone(), lv.path.clone()));
            levels.push(Level::placed(
                lv.path.clone(),
                shape,
                array,
                &lv.matrix,
                z_axis,
                unit,
            )?);
        }
        let texel = texel.ok_or_else(|| err("the image has no levels"))?;
        let mut overview = Overview::default();
        if let Some((stored, m, path)) = last {
            let base = levels[levels.len() - 1].array.clone();
            let lv = &levels[levels.len() - 1];
            let (v, t) = (
                (lv.to_world.m[0][0], lv.to_world.m[1][1]),
                (lv.to_world.m[0][2], lv.to_world.m[1][2]),
            );
            let coarsest = if z_axis.is_some() {
                VOLUME_COARSEST
            } else {
                PLANE_COARSEST
            };
            overview = Self::overview_of(chosen, &base, n, coarsest, label);
            // a level that is not axis-aligned in y-x (turned, sheared) gets none
            let aligned_yx = lv.to_world.m[0][1] == 0.0 && lv.to_world.m[1][0] == 0.0;
            if aligned_yx {
                let made = Self::made_levels(
                    overview.how,
                    &base,
                    &[(stored, [0, 0])],
                    texel,
                    (v, t),
                    &m,
                    (n, z_axis, true),
                    coarsest,
                    &path,
                )?;
                overview.made = made.len();
                levels.extend(made);
            }
        }
        let plane_axes: Vec<usize> = (0..y).filter(|&a| Some(a) != channel_axis).collect();
        let nc = channel_axis.map_or(1, |c| levels[0].shape[c] as usize);
        let channels = channels_from(Some(&image.omero), nc);
        let default_position =
            default_position_of(Some(&image.omero), &axes, &plane_axes, &levels[0].shape);
        let name = |v: &Option<Value>| {
            v.as_ref()
                .and_then(|v| v.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string)
        };
        let aligned = image
            .edges
            .iter()
            .find(|e| {
                name(&e.output).as_deref() == Some(crate::ALIGNED)
                    && image.system.is_some()
                    && name(&e.input) == image.system
            })
            .and_then(|e| e.matrix(n).ok())
            .map(|m| m.rows());
        Ok(Self {
            part: None,
            part_name: None,
            units: image.units(),
            overview,
            file: None,
            label,
            signed,
            location: Some(location),
            aligned,
            z_axis,
            axes,
            levels,
            channel_axis,
            plane_axes,
            channels,
            default_position,
            dtype: dtype_name,
            texel,
            version: image.version,
            plate: None,
            members: None,
        })
    }

    /// A file in one of the microscopes' own formats (CZI, ND2, LIF, OME-TIFF, the slide
    /// scanners, ...), read through microgate (Workplan V12), opened whole (decision V-7):
    /// its images (a slide's label or macro picture aside, V-9) in groups that fit
    /// together (same axes, channels and pixel size, decision V-7b), each group one
    /// image with its members at their positions, in the file's order; then each plate
    /// the file describes (one per plate and acquisition) as one image, its wells on the
    /// plate's grid as an NGFF plate opens (see `plate.rs`; field `field` of each well,
    /// or every field at its position; `packed`: without the empty rows and columns).
    /// `part` picks one group or plate (a saved view's layer). A tiled scene opens
    /// stitched (V-8). The axes are micro-reader's t, c, z, y, x, with RGB samples as
    /// channels, as eubi-bridge converts them. Images micro-reader cannot read yet are
    /// named as left out.
    ///
    /// Placed as its converted OME-Zarr is: level 0's scale is the file's pixel sizes
    /// (1 where it gives none, in the units it gives) and its translation the image's
    /// position; a coarser level's scale is level 0's times the ratio of the shapes, and
    /// its translation moves by half a level pixel less half a level-0 pixel (the window
    /// centre ome-zarr-pyramid writes for the levels it builds).
    pub fn open_file(
        path: &Path,
        part: Option<usize>,
        field: usize,
        choices: Choices,
        progress: &Progress,
    ) -> Result<Vec<Self>, ViewerError> {
        let options = microgate::OpenOptions {
            mosaic: true,
            ..Default::default()
        };
        let file = Arc::new(gate().open_with(path, options).map_err(err)?);
        let picked: Vec<usize> = (0..file.images().len())
            .filter(|&i| !file.images()[i].attachment)
            .collect();
        progress.start(picked.len());
        // each image's metadata on several threads: a format may take its time per image
        // (a CZI of 500 scenes: 17 ms each, 8.4 s one after another)
        let opened: Vec<(usize, Result<Member, String>)> = par_map(&picked, |&i| {
            let m = file_member(&file, i);
            progress.tick();
            (i, m)
        });
        // the plates the file describes (microgate's model: one per plate, split by
        // acquisition only when a field of a well was taken in several); an image in a
        // well of one goes to that plate, the others into groups
        let plates = model::Plate::of_file(&file);
        let on_plate: std::collections::HashSet<usize> = plates
            .iter()
            .flat_map(|p| {
                (0..p.wells.len()).flat_map(move |w| {
                    (0..p.wells[w].fields.len()).filter_map(move |k| p.image_index(w, k))
                })
            })
            .collect();
        let mut skipped = Vec::new();
        let mut members = Vec::new();
        let mut placed: std::collections::HashMap<usize, Member> = Default::default();
        for (i, o) in opened {
            match o {
                Ok(m) if on_plate.contains(&i) => {
                    placed.insert(i, m);
                }
                Ok(m) => members.push(m),
                Err(e) => skipped.push(e),
            }
        }
        // a plate is one layer when at least one of its images opened
        let mut plated: Vec<(model::Plate, Vec<(usize, Member)>)> = Vec::new();
        for plate in plates {
            let mut fields = Vec::new();
            for (wi, w) in plate.wells.iter().enumerate() {
                for (k, f) in w.fields.iter().enumerate() {
                    let Some(mut m) = plate.image_index(wi, k).and_then(|i| placed.remove(&i))
                    else {
                        continue;
                    };
                    m.rel = f.path.clone();
                    fields.push((wi, m));
                }
            }
            if !fields.is_empty() {
                plated.push((plate, fields));
            }
        }
        if members.is_empty() && plated.is_empty() {
            return Err(err(format!(
                "{}: no image could be read{}",
                path.display(),
                if skipped.is_empty() {
                    String::new()
                } else {
                    format!(": {}", skipped.join("; "))
                }
            )));
        }
        let groups = if members.is_empty() {
            Vec::new()
        } else {
            crate::mosaic::groups(members)
        };
        let ngroups = groups.len();
        let total = ngroups + plated.len();
        if let Some(k) = part {
            if k >= total {
                return Err(err(format!(
                    "{}: no group {k} of images ({total} groups)",
                    path.display(),
                )));
            }
        }
        let mut out = Vec::new();
        for (k, group) in groups.into_iter().enumerate() {
            if part.is_some_and(|p| p != k) {
                continue;
            }
            let name = group[0].name.clone();
            let mut source = Self::from_members(group, skipped.clone(), None, choices.downsample)?;
            source.part = Some(k);
            source.part_name = Some(name);
            out.push(source);
        }
        for (j, (plate, fields)) in plated.into_iter().enumerate() {
            let k = ngroups + j;
            if part.is_some_and(|q| q != k) {
                continue;
            }
            let base = match &plate.name {
                Some(n) => format!("plate {n}"),
                None => "plate".to_string(),
            };
            let name = match plate.acquisition {
                Some(a) => format!("{base} acquisition {a}"),
                None => base,
            };
            let info = PlateInfo::from_model(&plate);
            // field `field` of each well (its "field" value), or every field
            let ok: Vec<(usize, Member)> = fields
                .into_iter()
                .filter(|(_, m)| field == ALL_FIELDS || m.rel == field.to_string())
                .collect();
            if ok.is_empty() {
                return Err(err(format!(
                    "{name} has no field {field} in any well (at most {} fields)",
                    info.field_count()
                )));
            }
            let mut source = Self::plate_from(info, ok, skipped.clone(), field, choices, None)?;
            source.part = Some(k);
            source.part_name = Some(name);
            out.push(source);
        }
        let facts = FileFacts::of(path, &file);
        for s in &mut out {
            s.file = Some(facts.clone());
        }
        Ok(out)
    }

    /// Each of `arrays` cast to `texel`'s type where it differs.
    fn cast_all(arrays: &[SourceRef], texel: Texel) -> Result<Vec<SourceRef>, ViewerError> {
        arrays
            .iter()
            .map(|a| {
                Ok(if a.dtype() == texel.dtype() {
                    a.clone()
                } else {
                    Arc::new(Cast::new(a.clone(), texel.dtype()).map_err(err)?) as SourceRef
                })
            })
            .collect()
    }

    /// The levels made online after the last stored one (see [`Downsample`]): by 2, 4,
    /// ... in y and x until the larger side is at most `coarsest`; z too while its voxels
    /// stay no longer than y-x's when `z_too`. `base` is the last stored level (cast to
    /// the texels), `pieces` its pieces as stored with their corners (one piece at (0, 0)
    /// for a single image), placed by y-x pixel `v` and corner `t` (x, y) and `refm` (over
    /// `n` axes); `name` names them. A mean's level sits at its windows' centres, a
    /// stride's at the first pixel of each.
    #[allow(clippy::too_many_arguments)]
    fn made_levels(
        how: Downsample,
        base: &SourceRef,
        pieces: &[(SourceRef, [u64; 2])],
        texel: Texel,
        (v, t): ((f64, f64), (f64, f64)),
        refm: &microgate::transforms::Matrix,
        (n, z_axis, z_too): (usize, Option<usize>, bool),
        coarsest: u64,
        name: &str,
    ) -> Result<Vec<Level>, ViewerError> {
        let (y, x) = (n - 2, n - 1);
        let mut out = Vec::new();
        if how == Downsample::Off {
            return Ok(out);
        }
        let shape = base.shape().to_vec();
        let lead = shape[..y].to_vec();
        let size = [shape[y], shape[x]];
        let extent = |a: &SourceRef| a.shape()[y].max(a.shape()[x]);
        let mut current = extent(base);
        let (mut f, mut fz) = (2u64, 1u64);
        // the pieces' every 8th pixel, kept for all the strided levels from 8 on (this
        // image's part of the process's store: gone with its levels)
        let scope = crate::reduced::Scope::new(reduced_store());
        while current > coarsest && f <= 1 << 16 {
            if let (true, Some(z)) = (z_too, z_axis) {
                // z thinned too while its voxels stay no longer than y-x's
                let (dz, dxy) = (refm.get(z, z).abs(), v.0.abs().min(v.1.abs()));
                if shape[z].div_ceil(fz * 2) > 1
                    && dz * (fz * 2) as f64 <= dxy * f as f64 * 1.000_001
                {
                    fz *= 2;
                }
            }
            let (array, centred): (SourceRef, bool) = match how {
                Downsample::Mean => {
                    let mut factors = vec![1u64; n];
                    factors[y] = f;
                    factors[x] = f;
                    if let Some(z) = z_axis {
                        factors[z] = fz;
                    }
                    (
                        Arc::new(Mean::new(base.clone(), &factors).map_err(err)?),
                        true,
                    )
                }
                _ => (
                    crate::mosaic::strided(
                        pieces,
                        &lead,
                        size,
                        (z_axis, fz),
                        f,
                        texel.dtype(),
                        Some(&scope),
                    )
                    .map_err(err)?,
                    false,
                ),
            };
            current = extent(&array);
            let k = f as f64;
            // a mean's window centre: half a level pixel less half a stored pixel on
            let (s, sz) = if centred {
                ((k - 1.0) / 2.0, (fz as f64 - 1.0) / 2.0)
            } else {
                (0.0, 0.0)
            };
            let what = match (how, fz > 1) {
                (Downsample::Mean, false) => format!("{name} / {f} (mean)"),
                (Downsample::Mean, true) => format!("{name} / {f} (z / {fz}, mean)"),
                (_, false) => format!("{name} / {f} (stride)"),
                (_, true) => format!("{name} / {f} (z / {fz}, stride)"),
            };
            out.push(Self::axis_level(
                what,
                array,
                (v.0 * k, v.1 * k),
                (t.0 + s * v.0, t.1 + s * v.1),
                refm,
                n,
                (z_axis, fz as f64, sz),
            )?);
            f *= 2;
        }
        Ok(out)
    }

    /// The overview of an image whose last stored level is `base` (see [`Overview`]):
    /// how its levels are made under `chosen` (a label image: never by mean).
    fn overview_of(
        chosen: Option<Downsample>,
        base: &SourceRef,
        n: usize,
        coarsest: u64,
        label: bool,
    ) -> Overview {
        let needed = base.shape()[n - 2].max(base.shape()[n - 1]) > coarsest;
        let mut how = chosen.unwrap_or(if needed {
            Downsample::Stride
        } else {
            Downsample::Off
        });
        if label && how == Downsample::Mean {
            how = Downsample::Stride;
        }
        Overview {
            chosen,
            how,
            needed,
            made: 0,
        }
    }

    /// A level placed by y-x pixel `v` (x, y) and corner `t` (x, y); its other axes as
    /// matrix `refm` (over `n` axes) places them, z thinned by `fz` with its first voxel
    /// moved on by `sz` of `refm`'s voxels (a mean's window centre: (fz - 1) / 2).
    fn axis_level(
        name: String,
        array: SourceRef,
        v: (f64, f64),
        t: (f64, f64),
        refm: &microgate::transforms::Matrix,
        n: usize,
        (z_axis, fz, sz): (Option<usize>, f64, f64),
    ) -> Result<Level, ViewerError> {
        let (y, x) = (n - 2, n - 1);
        let (vx, vy) = v;
        let (tx, ty) = t;
        // z (and the other leading axes) from `refm`, z thinned by `fz`
        let lead_of = |a: usize| {
            let (s, t) = (refm.get(a, a), refm.get(a, n));
            if Some(a) == z_axis {
                (s * fz, t + sz * s)
            } else {
                (s, t)
            }
        };
        let shape = array.shape().to_vec();
        let to_world = Affine2 {
            m: [[vx, 0.0, tx], [0.0, vy, ty]],
        };
        let to_index = to_world
            .inverse()
            .ok_or_else(|| err("the placement cannot be inverted"))?;
        let to_world3 = match z_axis {
            None => Affine3::from_2d(&to_world),
            Some(z) => Affine3 {
                m: [
                    [vx, 0.0, 0.0, tx],
                    [0.0, vy, 0.0, ty],
                    [0.0, 0.0, lead_of(z).0, lead_of(z).1],
                ],
            },
        };
        let to_index3 = to_world3
            .inverse()
            .ok_or_else(|| err("the placement cannot be inverted"))?;
        let lead = (0..n)
            .map(|a| match a {
                _ if a == x => (vx, tx),
                _ if a == y => (vy, ty),
                _ => lead_of(a),
            })
            .collect();
        Ok(Level {
            path: name,
            width: shape[x],
            height: shape[y],
            depth: z_axis.map_or(1, |z| shape[z]),
            to_world3,
            to_index3,
            shape,
            array,
            pixel: (vx * vy).sqrt(),
            to_world,
            to_index,
            lead,
            unit: None,
        })
    }

    /// The images `members` (path, name) of the group at `location` (a well, a
    /// collection) as one image, each at its position (see `mosaic.rs`); the first that
    /// opens sets the axes, channels and type. Coarser levels than the members have are
    /// added (the last level averaged by 2, 4, ...) until it fits about 2048 pixels.
    fn open_group(
        group: model::Group,
        chosen: Option<Downsample>,
        progress: &Progress,
    ) -> Result<Self, ViewerError> {
        progress.start(group.members.len());
        let ks: Vec<usize> = (0..group.members.len()).collect();
        let opened: Vec<Result<Member, String>> = par_map(&ks, |&k| {
            let m = group
                .image(k)
                .map(Member::from_image)
                .map_err(|e| e.to_string());
            progress.tick();
            m
        });
        let mut skipped = Vec::new();
        let mut ok = Vec::new();
        for ((_, name), o) in group.members.iter().zip(opened) {
            match o {
                Ok(m) => ok.push(((), m)),
                Err(e) => skipped.push(format!("{name}: {e}")),
            }
        }
        let (kept, more) = compatible(ok);
        skipped.extend(more);
        let kept: Vec<Member> = kept.into_iter().map(|(_, m)| m).collect();
        Self::from_members(kept, skipped, Some(group.location), chosen)
    }

    /// Members that fit together (see `mosaic.rs`) as one image, each at its position on
    /// one pixel grid, with levels made online (see [`Downsample`], `chosen`) while the
    /// coarsest stored one is larger than 2048 pixels (a volume: 256); `skipped` names the
    /// images left out.
    fn from_members(
        kept: Vec<Member>,
        skipped: Vec<String>,
        location: Option<Location>,
        chosen: Option<Downsample>,
    ) -> Result<Self, ViewerError> {
        let Some(first) = kept.first() else {
            return Err(err(format!(
                "no image of the group could be read: {}",
                skipped.join("; ")
            )));
        };
        let n = first.axes.len();
        if n < 2 {
            return Err(err("a plane needs at least two axes"));
        }
        let axes: Vec<String> = first.axes.clone();
        let y = n - 2;
        let (channel_axis, z_axis) = first.roles;
        let dtype = first.arrays[0].dtype();
        let (texel, _) = Texel::of(dtype)?;
        let nl = kept.iter().map(|m| m.arrays.len()).min().unwrap_or(0);
        let arr = arrange(&kept);
        let cast: Vec<Vec<SourceRef>> = kept
            .iter()
            .map(|m| Self::cast_all(&m.arrays[..nl], texel))
            .collect::<Result<_, _>>()?;
        let mut levels = Vec::new();
        let mut placed = Placed::default();
        let mut last = None;
        // `l` is the level in every member at once (arrays, cast, layout, ms.levels)
        #[allow(clippy::needless_range_loop)]
        for l in 0..nl {
            let lay = layout(&kept, &arr, l);
            if l == 0 {
                placed = Placed::of(&kept, &lay, arr.gridded, skipped.clone());
            }
            let lead: Vec<u64> = kept[0].arrays[l].shape()[..y].to_vec();
            let pieces = lay
                .pieces
                .iter()
                .map(|(i, at)| (cast[*i][l].clone(), *at))
                .collect();
            let array = mosaic_array(MosaicArray::new(pieces, lead, lay.size, texel.dtype()));
            let stored: Vec<(SourceRef, [u64; 2])> = lay
                .pieces
                .iter()
                .map(|(i, at)| (kept[*i].arrays[l].clone(), *at))
                .collect();
            last = Some((array.clone(), stored, lay.pixel, lay.origin));
            levels.push(Self::axis_level(
                first.paths[l].clone(),
                array,
                lay.pixel,
                lay.origin,
                &kept[0].matrices[l],
                n,
                (z_axis, 1.0, 0.0),
            )?);
        }
        let mut overview = Overview::default();
        if let Some((base, stored, v, t)) = last {
            // a volume is drawn from bricks zoomed out too: levels until it is small
            let coarsest = if z_axis.is_some() {
                VOLUME_COARSEST
            } else {
                PLANE_COARSEST
            };
            overview = Self::overview_of(chosen, &base, n, coarsest, false);
            let made = Self::made_levels(
                overview.how,
                &base,
                &stored,
                texel,
                (v, t),
                &kept[0].matrices[nl - 1],
                (n, z_axis, true),
                coarsest,
                &first.paths[nl - 1],
            )?;
            overview.made = made.len();
            levels.extend(made);
        }
        let plane_axes: Vec<usize> = (0..y).filter(|&a| Some(a) != channel_axis).collect();
        let nc = channel_axis.map_or(1, |c| levels[0].shape[c] as usize);
        let omero = Some(&first.omero);
        let channels = channels_from(omero, nc);
        let default_position = default_position_of(omero, &axes, &plane_axes, &levels[0].shape);
        let version = first.version.clone();
        Ok(Self {
            part: None,
            part_name: None,
            units: first.units.clone(),
            overview,
            file: None,
            label: false,
            signed: false,
            aligned: None,
            z_axis,
            axes,
            levels,
            channel_axis,
            plane_axes,
            channels,
            default_position,
            dtype: dtype.name().to_string(),
            texel,
            version,
            plate: None,
            members: Some(placed),
            location,
        })
    }

    /// A plate as one image (see `plate.rs`): in each well's cell the field `field` of
    /// the well ([`ALL_FIELDS`]: every field at its position, see `mosaic.rs`), the wells
    /// on a grid. The first field that opens sets the axes, channels and type; fields of
    /// other axes, pixel sizes or channels, or that cannot be read, are left out (named).
    fn open_plate(
        plate: model::Plate,
        field: usize,
        choices: Choices,
        progress: &Progress,
    ) -> Result<Self, ViewerError> {
        let info = PlateInfo::from_model(&plate);
        let all = field == ALL_FIELDS;
        let picks: Vec<(usize, usize)> = info
            .wells
            .iter()
            .enumerate()
            .flat_map(|(wi, w)| {
                let ks: Vec<usize> = if all {
                    (0..w.fields.len()).collect()
                } else if field < w.fields.len() {
                    vec![field]
                } else {
                    Vec::new()
                };
                ks.into_iter().map(move |k| (wi, k))
            })
            .collect();
        if picks.is_empty() {
            return Err(err(format!(
                "the plate has no field {field} in any well (at most {} fields)",
                info.field_count()
            )));
        }
        // the wells' scenes (NGFF 0.6 positions, one read per well), then every field, on
        // several threads
        let wis: Vec<usize> = (0..info.wells.len()).collect();
        let scenes: Vec<Option<Scene>> =
            par_map(&wis, |&wi| if all { plate.well_scene(wi) } else { None });
        progress.start(picks.len());
        let opened: Vec<Result<Member, String>> = par_map(&picks, |&(wi, k)| {
            let m = plate
                .field(wi, k, scenes[wi].as_ref())
                .map(Member::from_image)
                .map_err(|e| e.to_string());
            progress.tick();
            m
        });
        let mut skipped = Vec::new();
        let mut ok = Vec::new();
        for (&(wi, k), o) in picks.iter().zip(opened) {
            let w = &info.wells[wi];
            match o {
                Ok(m) => ok.push((wi, m)),
                Err(e) => skipped.push(format!("{} field {}: {e}", w.name, w.fields[k])),
            }
        }
        let location = plate.location().cloned();
        Self::plate_from(info, ok, skipped, field, choices, location)
    }

    /// A plate as one image (see [`Source::open_plate`]) from its fields `ok` (each with
    /// its well's index in `info.wells`); `skipped` names the fields left out. `packed`:
    /// the rows and columns that hold no well are left out of the grid, so the wells
    /// that hold images sit side by side.
    fn plate_from(
        info: PlateInfo,
        ok: Vec<(usize, Member)>,
        mut skipped: Vec<String>,
        field: usize,
        choices: Choices,
        location: Option<Location>,
    ) -> Result<Self, ViewerError> {
        let packed = choices.packed;
        let (kept, more) = compatible(ok);
        skipped.extend(more);
        let Some((_, first)) = kept.first() else {
            return Err(err(format!(
                "no well of the plate could be read: {}",
                skipped.join("; ")
            )));
        };
        let omero_ref = first.omero.clone();
        let version = first.version.clone();
        let units = first.units.clone();
        let paths = first.paths.clone();
        let dtype = first.arrays[0].dtype();
        let n = first.axes.len();
        if n < 2 {
            return Err(err("a plane needs at least two axes"));
        }
        let axes: Vec<String> = first.axes.clone();
        let y = n - 2;
        let (channel_axis, z_axis) = first.roles;
        let (texel, _) = Texel::of(dtype)?;
        let nl = kept
            .iter()
            .map(|(_, m)| m.arrays.len())
            .min()
            .unwrap_or(0)
            .min(first.paths.len());
        if nl == 0 {
            return Err(err("the plate's fields have no levels in common"));
        }
        // the fields by well, in the plate's order
        let mut by_well: Vec<Vec<Member>> = (0..info.wells.len()).map(|_| Vec::new()).collect();
        for (wi, m) in kept {
            by_well[wi].push(m);
        }
        let reference = by_well.iter().position(|w| !w.is_empty()).unwrap_or(0);
        let arrangements: Vec<Option<Arrangement>> = by_well
            .iter()
            .map(|w| (!w.is_empty()).then(|| arrange(w)))
            .collect();
        let casts: Vec<Vec<Vec<SourceRef>>> = by_well
            .iter()
            .map(|w| {
                w.iter()
                    .map(|m| Self::cast_all(&m.arrays[..nl], texel))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()?;
        let (cells, (rows, columns)) = info.cells(&by_well, packed);
        // per level and well: the fields' layout in the well's cell (see `mosaic.rs`)
        let mut lays: Vec<Vec<Option<crate::mosaic::LevelLayout>>> = Vec::new();
        for l in 0..nl {
            lays.push(
                by_well
                    .iter()
                    .zip(&arrangements)
                    .map(|(members, arr)| arr.as_ref().map(|a| layout(members, a, l)))
                    .collect(),
            );
        }
        let mut placed: Vec<Placed> = vec![Placed::default(); info.wells.len()];
        for (wi, members) in by_well.iter().enumerate() {
            if let (Some(arr), Some(lay)) = (&arrangements[wi], &lays[0][wi]) {
                placed[wi] = Placed::of(members, lay, arr.gridded, Vec::new());
            }
        }
        // the largest cell and the pitch: level 0 a gap of 4 % (at least 2 pixels), the
        // coarser levels the same world distance in their pixels
        let biggest = |l: usize, k: usize| {
            lays[l]
                .iter()
                .flatten()
                .map(|lay| lay.size[k])
                .max()
                .unwrap_or(1)
        };
        let cell0 = [biggest(0, 0), biggest(0, 1)];
        let pitch0 = [
            cell0[0] + (cell0[0] / 25).max(2),
            cell0[1] + (cell0[1] / 25).max(2),
        ];
        let reference_lay = |l: usize| lays[l][reference].as_ref().expect("the reference well");
        let (sx0, sy0) = reference_lay(0).pixel;
        let refm = by_well[reference][0].matrices.clone();
        // each level: ONE mosaic of every field, at its cell's corner plus its place in
        // the cell (views must not nest: a destination's offset is replaced, not added)
        let mut levels = Vec::new();
        let mut stored: Vec<(SourceRef, [u64; 2])> = Vec::new();
        for l in 0..nl {
            let (sx, sy) = reference_lay(l).pixel;
            if !(sx > 0.0 && sy > 0.0 && sx0 > 0.0 && sy0 > 0.0) {
                return Err(err(format!(
                    "plate level {l}: scales ({sx}, {sy}): plates need positive y-x scales"
                )));
            }
            let py = ((pitch0[0] as f64 * sy0 / sy).ceil() as u64).max(biggest(l, 0) + 1);
            let px = ((pitch0[1] as f64 * sx0 / sx).ceil() as u64).max(biggest(l, 1) + 1);
            let mut pieces = Vec::new();
            for (wi, lay) in lays[l].iter().enumerate() {
                let Some(lay) = lay else {
                    continue;
                };
                let [r, c] = cells[wi];
                let (cy, cx) = (r as u64 * py, c as u64 * px);
                for (i, at) in &lay.pieces {
                    pieces.push((casts[wi][*i][l].clone(), [cy + at[0], cx + at[1]]));
                    if l == nl - 1 {
                        stored.push((by_well[wi][*i].arrays[l].clone(), [cy + at[0], cx + at[1]]));
                    }
                }
            }
            let lead: Vec<u64> = by_well[reference][0].arrays[l].shape()[..y].to_vec();
            let array = mosaic_array(MosaicArray::new(
                pieces,
                lead,
                [rows as u64 * py, columns as u64 * px],
                texel.dtype(),
            ));
            // one pixel of this level: the level-0 pitch over this level's pitch
            let v = (
                sx0 * pitch0[1] as f64 / px as f64,
                sy0 * pitch0[0] as f64 / py as f64,
            );
            levels.push(Self::axis_level(
                paths[l].clone(),
                array,
                v,
                reference_lay(l).origin,
                &refm[l],
                n,
                (z_axis, 1.0, 0.0),
            )?);
        }
        drop(by_well);
        // coarser levels than the fields have, made online (see `Downsample`) until the
        // whole plate fits about 2048 pixels (a plate of few levels otherwise needs
        // thousands of tiles zoomed out); a level reads into a buffer of its own, so it
        // may sit on the mosaic
        let base = levels[nl - 1].array.clone();
        let (v, t) = {
            let lv = &levels[nl - 1];
            (
                (lv.to_world.m[0][0], lv.to_world.m[1][1]),
                (lv.to_world.m[0][2], lv.to_world.m[1][2]),
            )
        };
        let mut overview = Self::overview_of(choices.downsample, &base, n, PLANE_COARSEST, false);
        let made = Self::made_levels(
            overview.how,
            &base,
            &stored,
            texel,
            (v, t),
            &refm[nl - 1],
            (n, z_axis, false),
            PLANE_COARSEST,
            &paths[nl - 1],
        )?;
        overview.made = made.len();
        levels.extend(made);
        let plane_axes: Vec<usize> = (0..y).filter(|&a| Some(a) != channel_axis).collect();
        let nc = channel_axis.map_or(1, |c| levels[0].shape[c] as usize);
        let omero = Some(&omero_ref);
        let channels = channels_from(omero, nc);
        let default_position = default_position_of(omero, &axes, &plane_axes, &levels[0].shape);
        Ok(Self {
            part: None,
            part_name: None,
            units,
            overview,
            file: None,
            label: false,
            signed: false,
            location,
            aligned: None,
            z_axis,
            axes,
            levels,
            channel_axis,
            plane_axes,
            channels,
            default_position,
            dtype: dtype.name().to_string(),
            texel,
            version,
            plate: Some(PlateLayout {
                info,
                field,
                pitch: pitch0,
                cell: cell0,
                skipped,
                fields: placed,
                cells,
                packed,
            }),
            members: None,
        })
    }

    /// The level-`level` index on axis `a` of the plane at level-0 index `pos`.
    fn lead_index(&self, level: usize, a: usize, pos: f64) -> u64 {
        let (s0, t0) = self.levels[0].lead[a];
        let (s, t) = self.levels[level].lead[a];
        let i = if s != 0.0 {
            ((s0 * pos + t0 - t) / s).round()
        } else {
            pos.round()
        };
        i.clamp(0.0, (self.levels[level].shape[a].max(1) - 1) as f64) as u64
    }

    /// The plane at `position` (level-0 indices on the plane axes) at `level`: its index
    /// on every axis before y and x (the channel axis at 0), and its id.
    pub fn plane(&self, level: usize, position: &[f64]) -> (Vec<u64>, u64) {
        let n = self.axes.len();
        let mut idx = vec![0u64; n - 2];
        for (k, &a) in self.plane_axes.iter().enumerate() {
            idx[a] = self.lead_index(level, a, position.get(k).copied().unwrap_or(0.0));
        }
        let mut h = DefaultHasher::new();
        idx.hash(&mut h);
        (idx, h.finish())
    }

    /// The tile's region: rows `ty .. ty + h`, columns `tx .. tx + w` of channel
    /// `channel` of the plane `plane` (from [`Source::plane`]).
    pub fn region(
        &self,
        plane: &[u64],
        channel: usize,
        ty: u64,
        tx: u64,
        h: u64,
        w: u64,
    ) -> (Vec<u64>, Vec<u64>) {
        let mut start = plane.to_vec();
        if let Some(c) = self.channel_axis {
            start[c] = channel as u64;
        }
        let mut stop: Vec<u64> = start.iter().map(|i| i + 1).collect();
        start.extend([ty, tx]);
        stop.extend([ty + h, tx + w]);
        (start, stop)
    }

    /// The names of the image's label images (its `labels/` group), if any.
    pub fn label_names(&self) -> Vec<String> {
        let Some(location) = &self.location else {
            return Vec::new();
        };
        let Ok(attrs) = location.child("labels").attributes() else {
            return Vec::new();
        };
        let list = attrs
            .get("ome")
            .and_then(|o| o.get("labels"))
            .or_else(|| attrs.get("labels"));
        list.and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The volume's lead indices at `level` without z (its other plane axes, the channel
    /// axis at 0) and their id: what a brick shares with its neighbours in z.
    pub fn lead(&self, level: usize, position: &[f64]) -> (Vec<u64>, u64) {
        let (mut idx, _) = self.plane(level, position);
        if let Some(z) = self.z_axis {
            idx[z] = 0;
        }
        let mut h = DefaultHasher::new();
        (idx.clone(), 1u8).hash(&mut h);
        (idx, h.finish())
    }

    /// A brick's region: z `z0 .. z1`, rows `y0 .. y1`, columns `x0 .. x1` of channel
    /// `channel` (lead indices from [`Source::lead`]).
    pub fn region3(
        &self,
        lead: &[u64],
        channel: usize,
        z: (u64, u64),
        y: (u64, u64),
        x: (u64, u64),
    ) -> (Vec<u64>, Vec<u64>) {
        let za = self.z_axis.expect("a volume");
        let mut start = lead.to_vec();
        if let Some(c) = self.channel_axis {
            start[c] = channel as u64;
        }
        let mut stop: Vec<u64> = start.iter().map(|i| i + 1).collect();
        start[za] = z.0;
        stop[za] = z.1;
        start.extend([y.0, x.0]);
        stop.extend([y.1, x.1]);
        (start, stop)
    }

    pub fn array(&self, level: usize) -> SourceRef {
        self.levels[level].array.clone()
    }

    /// The bytes of `start .. stop` of level `level` (texels, native byte order), read on
    /// [`direct_threads`] threads: the reads made outside the tile loader (contrast,
    /// histograms) cover a whole view at once, and a plate spreads them over its wells.
    pub fn read(&self, level: usize, start: &[u64], stop: &[u64]) -> Result<Vec<u8>, ViewerError> {
        read_region_threads(
            self.levels[level].array.as_ref(),
            start,
            stop,
            direct_threads(),
        )
    }
}

/// The threads of a read made outside the tile loader: the machine's threads, 2 to 8 (as
/// the loader's workers).
pub fn direct_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 8)
}

/// How far an open has got: the images to open (a plate's fields, a group's members) and
/// those opened so far. Shared between the thread that opens and one that shows progress.
#[derive(Debug, Default)]
pub struct Progress {
    total: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
}

impl Progress {
    fn start(&self, total: usize) {
        use std::sync::atomic::Ordering;
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }

    fn tick(&self) {
        self.done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// (opened, to open); (0, 0) before the images are known.
    pub fn get(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering;
        (
            self.done.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }
}

/// A region of an array as bytes, on this thread (the tile loader's reads: each worker
/// reads one tile).
pub fn read_region(
    array: &dyn microgate::arrays::Source,
    start: &[u64],
    stop: &[u64],
) -> Result<Vec<u8>, ViewerError> {
    read(array, start, stop, 1).map_err(err)
}

/// A region of an array as bytes, on up to `threads` threads.
pub fn read_region_threads(
    array: &dyn microgate::arrays::Source,
    start: &[u64],
    stop: &[u64],
    threads: usize,
) -> Result<Vec<u8>, ViewerError> {
    read(array, start, stop, threads.max(1)).map_err(err)
}

/// The lowest and highest finite value of `data` (native byte order) of `dtype` (one of
/// the texel types), or None.
pub fn value_range(dtype: DType, data: &[u8]) -> Option<(f32, f32)> {
    let texel = match dtype {
        DType::UInt8 => Texel::U8,
        DType::Int8 => Texel::I8,
        DType::UInt16 => Texel::U16,
        DType::Int16 => Texel::I16,
        DType::Float32 => Texel::F32,
        _ => return None,
    };
    let n = data.len() / texel.bytes();
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in 0..n {
        let v = texel.value(data, i);
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (lo <= hi).then_some((lo as f32, hi as f32))
}

/// The `lo` and `hi` quantiles (0..1) of the finite values in `data`.
pub fn quantiles(texel: Texel, data: &[u8], lo: f64, hi: f64) -> Option<(f64, f64)> {
    let n = data.len() / texel.bytes();
    let mut v: Vec<f64> = (0..n)
        .map(|i| texel.value(data, i))
        .filter(|v| v.is_finite())
        .collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    Some((at(lo), at(hi)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_inverse_round_trips() {
        let a = Affine2 {
            m: [[0.5, 0.1, 3.0], [-0.2, 2.0, -7.0]],
        };
        let b = a.inverse().unwrap();
        let (x, y) = a.apply(11.0, -4.0);
        let (u, v) = b.apply(x, y);
        assert!((u - 11.0).abs() < 1e-12 && (v + 4.0).abs() < 1e-12);
        let id = b.after(&a);
        assert!(id.is_translation(1e-12) && id.m[0][2].abs() < 1e-12);
    }

    #[test]
    fn rotation_turns_clockwise_about_its_centre() {
        let r = Affine2::rotation(90.0, 10.0, 20.0);
        let (x, y) = r.apply(10.0, 20.0);
        assert!((x - 10.0).abs() < 1e-12 && (y - 20.0).abs() < 1e-12);
        // y down: the point to the right of the centre goes below it
        let (x, y) = r.apply(11.0, 20.0);
        assert!((x - 10.0).abs() < 1e-12 && (y - 21.0).abs() < 1e-12);
        let t = Affine2::translation(3.0, -1.0).after(&r);
        assert_eq!(t.apply(11.0, 20.0), (13.0, 20.0));
        assert!(!r.is_translation(1e-9) && t.is_finite());
    }

    #[test]
    fn omero_channels_and_defaults() {
        let o: Value = serde_json::json!({"channels": [
            {"color": "0000FF", "label": "LaminB1", "window": {"start": 0.0, "end": 1500.0}},
            {"color": "FFFF00", "active": false}
        ]});
        let c = channels_from(Some(&Omero::from_json(&o)), 2);
        assert_eq!(c[0].color, [0.0, 0.0, 1.0]);
        assert_eq!(c[0].window, Some((0.0, 1500.0)));
        assert_eq!(c[1].label, "channel 1");
        assert!(!c[1].active);
        let d = channels_from(None, 3);
        assert_eq!(d[2].color, [0.0, 0.0, 1.0]);
        assert!(d.iter().all(|c| c.active && c.window.is_none()));
    }
}
