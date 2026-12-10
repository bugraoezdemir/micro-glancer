"""Files in the microscopes' own formats, opened through microgate (Workplan V12): the
viewer draws them as it draws an OME-Zarr image. The test files are TIFFs written here
with tifffile, so CI needs no sample data.
"""
import numpy as np
import pytest

from micro_glancer import Viewer, ViewerError

tifffile = pytest.importorskip("tifffile")

BACKGROUND = round(0.08 * 255)
H, W = 300, 420


def _settled(v):
    v.settle(30.0)
    data, w, h, stats = v.render_rgba()
    return np.frombuffer(data, np.uint8).reshape(h, w, 4), stats


def _sample(level, w, h, camera, scale=1.0):
    """The level pixel each screen pixel shows, and which screen pixels it covers."""
    x0, y0, s = camera
    ix = np.floor((x0 + (np.arange(w) + 0.5) * s) / scale + 0.5).astype(int)
    iy = np.floor((y0 + (np.arange(h) + 0.5) * s) / scale + 0.5).astype(int)
    inside = ((iy[:, None] >= 0) & (iy[:, None] < level.shape[-2])
              & (ix[None, :] >= 0) & (ix[None, :] < level.shape[-1]))
    v = level[..., np.clip(iy, 0, level.shape[-2] - 1), :][..., np.clip(ix, 0, level.shape[-1] - 1)]
    return v, inside


def _grey(v, lo, hi):
    g = np.clip((v.astype(np.float32) - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    return np.round(g * 255).astype(int)


def _close(got, want, inside):
    diff = np.abs(got.astype(int) - want)
    assert diff[inside].max(initial=0) <= 1, np.argwhere((diff > 1) & inside)[:5]
    assert (got[~inside] == BACKGROUND).all()


@pytest.fixture(scope="module")
def plane(tmp_path_factory):
    yy, xx = np.mgrid[0:H, 0:W]
    data = ((yy * 37 + xx * 61) % 65536).astype("uint16")
    path = tmp_path_factory.mktemp("tiff") / "plane.tif"
    tifffile.imwrite(path, data, tile=(64, 64))
    return str(path), data


def test_a_tiff_opens_with_micro_readers_axes(plane):
    path, data = plane
    v = Viewer.offscreen(200, 160)
    v.open(path)
    info = v.image
    assert info["axes"] == ["t", "c", "z", "y", "x"]
    assert info["dtype"] == "uint16"
    assert info["channel_axis"] == "c" and info["plane_axes"] == ["t", "z"]
    assert info["levels"][0]["shape"] == [1, 1, 1, H, W]
    assert "micro-reader" in info["version"]


@pytest.mark.parametrize("camera", [(0.0, 0.0, 1.0), (37.0, 11.0, 0.5), (-50.0, -20.0, 1.75)])
def test_a_tiff_draws_its_pixels(plane, camera):
    path, data = plane
    v = Viewer.offscreen(320, 240)
    v.open(path)
    v.set_contrast(1000.0, 60000.0)
    v.set_camera(*camera)
    rgba, (visible, loaded, pending, level, missing) = _settled(v)
    assert level == 0 and missing == 0
    val, inside = _sample(data, 320, 240, camera)
    _close(rgba[..., 0], _grey(val, 1000.0, 60000.0), inside)


def test_an_rgb_tiff_opens_as_three_channels(tmp_path):
    yy, xx = np.mgrid[0:H, 0:W]
    rgb = np.stack([(yy % 256), (xx % 256), ((yy + xx) % 256)], axis=-1).astype("uint8")
    path = tmp_path / "rgb.tif"
    tifffile.imwrite(path, rgb, photometric="rgb")
    v = Viewer.offscreen(200, 160)
    v.open(str(path))
    info = v.image
    assert info["levels"][0]["shape"] == [1, 3, 1, H, W]
    assert info["dtype"] == "uint8"


def test_a_file_that_is_no_image_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not an image")
    v = Viewer.offscreen(200, 160)
    with pytest.raises(ViewerError):
        v.open(str(path))


def _two_series(path, sizes):
    """An OME-TIFF with two series of (y, x) planes, pixel sizes `sizes` (um)."""
    yy, xx = np.mgrid[0:120, 0:160]
    with tifffile.TiffWriter(path, ome=True) as tw:
        for k, size in enumerate(sizes):
            data = ((yy * 7 + xx * 3 + k * 1000) % 65536).astype("uint16")
            tw.write(data, metadata={"axes": "YX", "PhysicalSizeX": size,
                                     "PhysicalSizeY": size})
    return str(path)


def test_series_of_one_pixel_size_share_a_layer(tmp_path):
    path = _two_series(tmp_path / "same.ome.tif", [0.5, 0.5])
    v = Viewer.offscreen(200, 160)
    v.open(path)
    layers = v.layers
    assert len(layers) == 1
    assert layers[0]["part"] == 0


def test_series_of_other_pixel_sizes_open_as_layers(tmp_path):
    path = _two_series(tmp_path / "zooms.ome.tif", [2.0, 0.5])
    v = Viewer.offscreen(200, 160)
    v.open(path)
    layers = v.layers
    assert [l["part"] for l in layers] == [0, 1]
    assert all(l["path"] == path for l in layers)
    assert layers[0]["part_name"] != layers[1]["part_name"]
    # a saved view reopens each group as its own layer, no more
    state = v.view_state()
    w = Viewer.offscreen(200, 160)
    w.set_view_state(state)
    assert [l["part"] for l in w.layers] == [0, 1]
    assert w.view_state() == state
