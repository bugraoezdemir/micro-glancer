# Changelog

## Unreleased

### Added
- **Files in the microscopes' own formats open** (Workplan V12): any path that is not an
  OME-Zarr folder or zip opens through microgate (CZI, ND2, LIF, OME-TIFF, the slide
  scanners and the other formats micro-reader reads). A file opens whole (decision V-7):
  its images in groups that fit together (same axes, channels and pixel size), each group
  one layer with its images at their positions (V-7b), in the file's order; a VSI's
  overview and its 40x scan are two layers, the scan on top where it lies. A slide's
  label and macro pictures are left out (V-9); a tiled scene opens stitched (V-8). The
  axes are micro-reader's t, c, z, y, x, with RGB samples as channels; channel names and
  colours come from the file. Images are placed as their converted OME-Zarr is: the
  file's pixel sizes and positions, coarser levels scaled by their real shapes, and
  levels made online while the coarsest stored one is larger than 2048 pixels (see
  "Downsample online" below).
  Images micro-reader cannot read yet are named as left out. Reading shares one budget of
  a quarter of the machine's memory (micro-reader's decoding and cache; V-10).
- Layers list a file's group (`part`, `part_name`; the window shows "file: group"), and
  a saved view keeps each layer's group, so it reopens that group alone.
- **An "Image" panel** below Channels shows the current layer's name, format, data type,
  shape per axis, pixel size in z, y and x with units, physical size and levels
  (`micro_glancer.info`). `Viewer.image` gives each axis's unit (`units`) and each
  level's scale per axis (`levels[i]["scale"]`).
- **A scale bar** (toolbar "Scale bar", key B, `Viewer.scale_bar`): a bar of a round
  length with its label ("50 µm") in the image's bottom-right corner, in the current
  layer's unit (nm, µm, mm or m; the number alone for an image without a unit).
- `micro_glancer.one_dataset(paths)`: the one dataset several paths make up.
- **Plates in the microscopes' own files open as plates**: images that micro-reader
  places in a well (CellVoyager CV7000 and CQ1, Columbus, Opera, an OME-TIFF plate, ...)
  are laid out as an NGFF plate is, their wells on the plate's grid, each well's fields
  in its cell, one layer per plate (split by acquisition only when a field of a well
  was taken in several). The field control and the well under the pointer work as on
  NGFF plates. Before, every field of every well was stacked on one spot: the CV7000
  plate showed as 2338 x 2538 pixels, now as its 16 x 24 wells.
- **Packed wells** (`Viewer.set_packed`, "pack wells" in the Planes panel,
  `OpenJob(..., packed=True)`): a plate without its rows and columns that hold no well,
  so sparse wells sit side by side. `Viewer.plate()` gives each well's `cell` and the
  grid drawn (`shown`); a saved view keeps it.
- **Downsample online** (Bugra 2026-12-11; "downsample online" with a stride / mean
  selector in the Image panel, `Viewer.set_downsample("stride" | "mean" | "off" |
  None)`, `OpenJob(..., downsample=...)`, `Viewer.image["overview"]`): an image whose
  stored levels stop above the overview size (a single-level image, a plate of fields)
  gets coarser levels made as it is read. On by default where such levels are needed,
  with stride (every n-th pixel); mean (the mean of n x n pixels) is smoother and costs
  more. A label image is only strided. A saved view keeps the choice. A plate's stride
  levels read each field's kept pixels through micro-reader's stepped reads
  (microgate's `ImageSource::stepped`).
- **The Contents panel lists a microscope's own file** (it showed an error before): the
  file's groups of images (each a layer), a plate's wells with their fields, a group's
  images, the attachments the file holds, and the datasets derived from it beside it.
  Activating a group makes its layer current, a well or an image is shown whole, and a
  related dataset (Yokogawa CQ1's MIP and Sum projections beside its measurement) is
  added as a layer. `Viewer.layers[i]["file"]` and `Viewer.image["file"]` give the
  file's format, attachments and related datasets; `Viewer.show_member(k)` shows a
  group's image k.
- **A CQ1 measurement folder opens**: of OME companions that share one UUID, micro-reader
  opens the one that lists a file of its own under it (the measurement) and lists the
  projections derived from it as related datasets, instead of refusing the folder. The
  projection files open on their own too (micro-reader's third set check: a member that
  carries its companion's own UUID belongs).
- **The window opens images on a background thread**: the status bar shows how many
  images are read (with a progress bar), and the window stays usable while a large
  plate opens.

### Changed
- **Large plates open fast**: micro-reader no longer searches its file list linearly per
  plane nor rebuilds every image's facts per read. The Columbus plate of 10,640 fields
  (12 GB) opens in 1.05 s instead of 40.8 s.
- **Files of many images open faster**: each image's metadata is read on up to 8
  threads, and the channels' contrast at opening comes from one read for up to 8
  channels instead of one read per channel (same windows as before). A CZI of 500
  scenes (27.5 GB) opens in 2.2 s instead of 10.6 s and is sharp in 3.7 s instead of
  13 s; the Columbus plate opens in 2.0 s instead of 3.9 s.
- **Zooming through a plate's overview reads each field once**: the levels made by
  stride keep each field plane's every 8th pixel once read, and every coarser level
  takes its pixels from it (the same pixels). The kept planes are taken from the
  memory budget's cache share (a sixteenth of the computer's memory, at most 1 GB),
  so the viewer stays within the one budget; the least recently used leave first, and
  an image's planes leave when it is closed. On the Columbus plate in a 1280 x 960
  window, zooming in to half the view after the overview is sharp takes 0.2 s
  instead of 9 s, and a quarter 0.1 s instead of 3 s (Linux, 16 CPUs). Until the
  cache fills, the kept planes are memory on top of it: the peak was 1.2 GB instead
  of 0.8 GB. microgate is pinned at f1a99b1 (`Gate::keep`, which sets the kept share
  aside).
- **A plate's tiles read on more threads**: a tile read across a plate's channels runs
  on at least as many threads as a direct read (8 on most computers) instead of one per
  channel. The Columbus plate's overview is sharp in 9.5-10 s instead of 12.5-14.5 s.
- **Status messages go after a few seconds**, and opening an image clears what an
  earlier one left (an error, the values under the pointer).
- **The core reads through microgate** (Workplan V12, decision V-6 = d): it depends on
  microgate alone, which pins ome-zarr-pyramid's crate, dyna-zarr's crates and
  micro-reader's reader crate as one set (one dyna-zarr), instead of pinning
  ome-zarr-pyramid and dyna-zarr itself. OME-Zarr reads are unchanged; opening the
  microscopes' own formats follows.
- **OME-Zarr metadata is read by ome-zarr-pyramid's crate** (Workplan DR9, first step of
  MR70): where a store sits (a folder, or a place in a .zip / .ozx), plates and wells,
  label images, bioformats2raw series, omero channels, NGFF 0.6 scenes (where an image
  sits among its neighbours), arrays' decode units and the navigation tree (`tree`). The
  viewer keeps only how it shows them (plate and mosaic layouts, default colours).
  A member of a well, a collection, a plate or a file (its axes, levels with their
  matrices, channels, units) is now made from microgate's model of an image (decision
  MG-3 = b), the same for OME-Zarr and the microscopes' own formats, and so is one
  OME-Zarr image opened on its own; plates (an NGFF plate's or a file's wells and
  fields, split by acquisition as before) and groups of images come from microgate's
  model of a plate and of a group. What opens and how it looks is unchanged: on 16
  OME-Zarr stores (NGFF 0.4, 0.5 and 0.6 images, plates, a well, a field, label images,
  two .ozx zips) and 14 files (CZI, LIF, ND2, VSI, OIR, DICOM, OME-TIFF, and plates from
  CV7000, an OME companion, InCell, MetaXpress, ScanR and Flex) the layers, the trees and
  the frames drawn are identical.
- **One dataset at a time**: several files dropped or named on the command line open
  only when one of them reads the others (an OME companion's TIFFs, a Leica XLEF's
  XLIFs); several datasets are refused with a message naming them. "Add layer" still
  puts a second image on top. (`micro-glancer A B` no longer opens two images.)
- **An image with one z plane is drawn as 2-D**, not as a volume of one plane: it is
  always drawn, and the Planes panel shows no slider for an axis of one index. A layer
  whose planes the shared z lies outside reads "outside 0..n" instead of a negative
  index.
- **Opening starts flat**: looking along z, with the projection and linked views off,
  whatever the image before showed.
- **Volumes without stored levels turn fast zoomed out**: a file's volume gets levels
  averaged along z too (until its larger side is at most 256 voxels), so a zoomed-out
  3-D view no longer draws every voxel at full resolution.
- The wheels now also contain micro-reader's decoders: libjpeg-turbo (built with CMake,
  its x86 SIMD with NASM), jxrlib, OpenJPEG and libdeflate, listed with their licences in
  `THIRD_PARTY_LICENSES.txt`.

### Fixed
- **Opening a plate after a DICOM no longer hangs** (Workplan MG7): an InCell or
  MetaXpress plate opened after a DICOM left tiles pending for ever. microgate's budget
  kept micro-reader's decoding at its 64 MB floor after the DICOM's 1 MB read units, and
  micro-reader's reads waited for room they already held. microgate is pinned at
  19b4266 (its own model and the budget fix, on micro-reader 0.7.2 and ozp e49ebc4).

## 0.0.2 (2026-11-26)

### Changed
- **Stepping through planes no longer winks**: a step showed a coarser stand-in or, after
  a jump, an empty frame until the new plane's tiles arrived. Now:
  - when the decode units a view needs (a sharded array's inner chunks, else its chunks)
    fit half of the 512 MB block budget, tiles are put together from whole units, each
    decoded once and kept. A chunk 96 planes deep then serves all of its planes. On a
    96^3-chunked volume zoomed in, a step became sharp after 2 ms instead of 386 ms.
    Images whose units do not fit keep reading blocks in their own plane, within the same
    budget;
  - every plane change keeps the previous plane's tiles drawn where the new plane has
    none yet, so there is never an empty frame. After a jump (a slider dragged), a coarser
    tile of the new plane replaces them as soon as it arrives;
  - planes are read ahead in the direction of stepping (four ahead, one behind) when the
    cache has room.
- **Plates, wells and collections read their fields on several threads**: a read that
  covers many fields (a whole plate in view, a histogram, the contrast from the view)
  spreads them over the threads; fields that overlap keep their drawing order (the later
  one shows). A histogram of a whole 384-well plate in view (10,640 fields) took 0.25 s
  instead of 1.4 s.
- **The histogram panel no longer stops the window**: it reads on a thread of the core's
  own, and the window keeps drawing meanwhile; a refresh asked for while one is read
  follows when it is done. Before, every pause while panning over a whole plate froze
  the window for about a second (the histogram read every field in view), so the coarse
  tiles that stand in while finer ones load could not be drawn either.
- **The first viewer of a process starts sooner**: every Qt widget loads the GPU driver
  on a thread of its own when it is made, which took about 1.3 s at the first image
  opened (later viewers took 0.08 s).

### Added
- **A view bar below the canvas** (`micro_glancer.controls.ViewBar`, in the app and in
  eubi's GPU viewer), for volumes:
  - **Depth**: a slider moving the cutting plane along the viewing direction, as the
    Up / Down keys do, from where the plane first touches the layers to where it last does,
    one position per plane. The plane sliders keep moving along the image's own z, y, x;
  - **Tilt, Turn, Roll**: turning the view about its own axes (the screen's horizontal and
    vertical axes, and the viewing direction) by a step of 1, 5, 15, 45 or 90 degrees, or by
    an exact angle typed in; a readout of the viewing direction's angle from the dataset's
    x, y and z;
  - **the compass**: the dataset's own axes as seen from the view (x red, y green, z blue;
    an arrow pointing away dashed and faint), so its orientation stays readable after any
    turn. Dragging on it never mixes axes: on the outer ring it rolls, inside it tilts or
    turns, whichever way the drag starts; Shift snaps to 15 degrees. A double-click on an
    arrow looks along that axis of the dataset.
  - In Python: `Viewer.depth_range`, `Viewer.set_depth(depth)` and `Viewer.axes(layer)`.
- **Opening in the background**: `ViewerWidget.open_in_background(path, done=...)` reads
  an image's metadata (a plate: every field's) on a thread of the core's own while the
  window stays responsive, reports `opening(done, total)` (fields of a plate, members of
  a group), then shows it and calls `done(error)`; a newer call replaces an older one.
  Underneath, `micro_glancer.OpenJob(path)` with `start()` / `done` / `progress` /
  `error` (or `run()` on the calling thread) and `Viewer.open_job(job)` /
  `Viewer.add_job(job)`.
- `Viewer.histogram_job(...)`: the same histogram as `Viewer.histogram`, as a job:
  `start()` reads and counts on a thread of the core's own (`done`, `result()`), or
  `run()` on the calling thread without Python's lock. `HistogramWidget.wait()` waits
  for the newest histogram asked for, and its `read` signal tells when one arrives.
- `micro_glancer.warm_up(software=False, background=False)`: loads the GPU driver and
  makes a device once, so the first viewer need not wait for it.

### Fixed
- **A viewer freed on another thread** no longer raises "Viewer is unsendable, but is
  being dropped on another thread" (an error Python cannot raise, printed instead) and is
  no longer leaked. Python frees objects in reference cycles, such as Qt windows, from
  whichever thread its cycle collector runs on, for example zarr's event-loop thread. Such
  a viewer is now handed back to its own thread, which frees it the next time it uses a
  viewer. A viewer drawing into a native window is let go without freeing, because its
  window may already be gone. Using a viewer on another thread than the one that made it
  raises a `PanicException`, as before. Background work runs on the core's own threads,
  never on Python threads. CI fails on such errors (`PytestUnraisableExceptionWarning` as
  an error).

## 0.0.1 (2026-11-24)

The first release: a viewer for OME-Zarr images (NGFF 0.4, 0.5 and 0.6) that draws on
the GPU, with a Rust core and a Qt widget and app for Python. Wheels for Windows, macOS
and Linux, Python 3.11 and newer (one wheel per platform).

- Images from folders, `.zip` and `.ozx` files; smooth pan and zoom over the resolution
  levels, coarser tiles standing in while finer ones are read.
- Channels in colours or colour maps, contrast limits, gamma, auto contrast, and a
  histogram per channel; omero metadata as the starting point.
- Planes at any angle through a volume, linked XY / YZ / XZ views, and the whole volume
  as a maximum intensity projection, a composited volume or surfaces, with shading and
  opacity curves.
- Several images as layers, each moved and turned by hand; the transform saved into the
  image (a translation for NGFF 0.4 / 0.5, a transform to an "aligned" coordinate system
  for 0.6).
- Label images with exact 32 and 64-bit ids, outlines and selection.
- Image positions: plates with every field at its place, wells and collections as
  mosaics, NGFF 0.6 scenes; a navigation tree of plates, collections and label images.
- `micro-glancer` command (`pip install "micro-glancer[qt]"`); without PyQt6 it says what
  to install. Saving a translation into an NGFF 0.4 / 0.5 image needs ome_zarr_pyramid
  (`pip install "micro-glancer[save]"`).
- The Qt widget draws into its own native window on Windows and macOS, and off screen
  everywhere else. Asking for native drawing where Qt has no real windows (its
  `offscreen` or `minimal` platform) raises an error that names `mode='offscreen'`.
