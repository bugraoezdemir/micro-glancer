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


def test_each_channel_gets_its_own_contrast_when_read_together(tmp_path):
    """The channels' contrast tiles are read together, up to 8 channels at once: each
    channel still gets the contrast it gets in a file of its own (10 channels: a batch
    of 8 and one of 2; several t and z, so the plane picks one of each)."""
    rng = np.random.default_rng(7)
    t, z, c = 2, 3, 10
    data = np.stack(
        [rng.integers(k * 3000, k * 3000 + 400 + 250 * k, size=(t, z, 64, 80))
         for k in range(c)],
        axis=2,
    ).astype("uint16")
    path = tmp_path / "channels.ome.tif"
    tifffile.imwrite(path, data, metadata={"axes": "TZCYX"})
    v = Viewer.offscreen(200, 160)
    v.open(str(path))
    together = [(ch["lo"], ch["hi"]) for ch in v.channels]
    assert len(together) == c
    alone = []
    for k in range(c):
        one = tmp_path / f"channel{k}.ome.tif"
        tifffile.imwrite(one, data[:, :, k:k + 1], metadata={"axes": "TZCYX"})
        w = Viewer.offscreen(200, 160)
        w.open(str(one))
        (ch,) = w.channels
        alone.append((ch["lo"], ch["hi"]))
    assert together == alone
    # and they differ, so a channel given another's tile would show
    assert len(set(together)) == c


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


def test_one_z_plane_is_drawn_as_two_d(plane):
    """micro-reader gives every image a z axis; with one plane it is no volume (Bugra's
    first test, 2026-12-11: such a layer read 'z -4 / 0' and was cut away)."""
    path, _ = plane
    v = Viewer.offscreen(200, 160)
    v.open(path)
    assert not v.layers[0]["volume"]
    assert ("z", 0.0, 1) in v.position


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    data = (np.arange(6 * 40 * 50) % 251).astype("uint8").reshape(6, 40, 50)
    path = tmp_path_factory.mktemp("tiff") / "stack.ome.tif"
    tifffile.imwrite(path, data, metadata={"axes": "ZYX"})
    return str(path)


def test_a_z_stack_is_a_volume(stack):
    v = Viewer.offscreen(200, 160)
    v.open(stack)
    assert v.layers[0]["volume"]
    assert v.image["levels"][0]["shape"][2] == 6


def test_opening_starts_flat_without_projection(stack, plane):
    """A new image opens as a plane along z: the projection and linked views of the
    image before are not kept."""
    v = Viewer.offscreen(200, 160)
    v.open(stack)
    v.mip = True
    v.linked = True
    v.open(plane[0])
    assert not v.mip and not v.linked
    v.mip = True
    v.open(stack)
    assert not v.mip


def test_the_image_panel_shows_shape_pixel_sizes_and_size(stack):
    """Bugra's first test (2026-12-11): shape, pixel sizes in z, y, x and the physical
    size of the current layer."""
    from micro_glancer.info import facts
    # the stack has no pixel sizes: 1, no unit
    v = Viewer.offscreen(200, 160)
    v.open(stack)
    rows = dict(facts(v.image))
    assert rows["Shape"] == "t 1  c 1  z 6  y 40  x 50"
    assert rows["Pixel size"] == "z 1  y 1  x 1  (no unit given)"
    assert rows["Physical size"] == "z 6  y 40  x 50"
    assert rows["Data type"] == "uint8"


def test_the_image_panel_names_units(tmp_path):
    data = np.zeros((3, 20, 30), "uint16")
    path = tmp_path / "sized.ome.tif"
    tifffile.imwrite(path, data, metadata={
        "axes": "ZYX", "PhysicalSizeX": 0.25, "PhysicalSizeY": 0.5, "PhysicalSizeZ": 2.0,
        "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm", "PhysicalSizeZUnit": "µm"})
    from micro_glancer.info import facts
    v = Viewer.offscreen(200, 160)
    v.open(str(path))
    rows = dict(facts(v.image))
    assert rows["Pixel size"] == "z 2 µm  y 0.5 µm  x 0.25 µm"
    assert rows["Physical size"] == "z 6 µm  y 10 µm  x 7.5 µm"


def test_a_volume_without_levels_gets_levels_averaged_along_z_too(tmp_path):
    """Bugra's first test (2026-12-11): turning a volume zoomed out was slow, because a
    file without levels had no coarser one and every voxel was drawn. Averaged levels
    (dyna's Mean) now shrink z as well, while its voxels stay no longer than y-x's."""
    zz, yy, xx = np.mgrid[0:40, 0:300, 0:700]
    data = ((zz * 5 + yy + xx) % 251).astype("uint8")
    path = tmp_path / "deep.ome.tif"
    tifffile.imwrite(path, data, metadata={"axes": "ZYX", "PhysicalSizeX": 0.5,
                                           "PhysicalSizeY": 0.5, "PhysicalSizeZ": 1.0})
    v = Viewer.offscreen(200, 160)
    v.open(str(path))
    levels = v.image["levels"]
    shapes = [lv["shape"][2:] for lv in levels]
    scales = [lv["scale"][2:] for lv in levels]
    # 700 -> 350 -> 175; z waits one level (1 um against 0.5 um), then halves
    assert shapes == [[40, 300, 700], [40, 150, 350], [20, 75, 175]]
    assert scales == [[1.0, 0.5, 0.5], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]
    # turned and projected, zoomed out, it draws (from the averaged levels)
    v.set_orientation("xz")
    v.mip = True
    frame, stats = _settled(v)
    assert stats[4] == 0
    assert (frame[..., :3] != BACKGROUND).any()


def test_the_scale_bar_is_drawn_bottom_right_in_the_images_unit(tmp_path):
    """Decision V-13: a bar of a round length with its label, on the image."""
    data = np.zeros((200, 300), "uint16")
    path = tmp_path / "sized.ome.tif"
    tifffile.imwrite(path, data, metadata={"axes": "YX", "PhysicalSizeX": 0.3,
                                           "PhysicalSizeY": 0.3})
    v = Viewer.offscreen(400, 300)
    v.open(str(path))
    plain, _ = _settled(v)
    assert not v.scale_bar
    v.scale_bar = True
    frame, _ = _settled(v)
    white = (frame[..., :3] == 255).all(axis=-1)
    ys, xs = np.nonzero(white)
    assert len(xs) > 50
    # bottom right, nothing white elsewhere
    assert xs.min() > 400 // 2 and ys.min() > 300 // 2
    assert not (plain[..., :3] == 255).all(axis=-1).any()


def _tiny_plate(path):
    """A one-file OME-TIFF plate of 2 x 3 wells: A1 with two fields (1000, 2000), B3 with
    one (3000); 40 x 50 pixels of 0.5 um each, no field positions."""
    def image(i):
        return (f'<Image ID="Image:{i}" Name="f{i}"><Pixels ID="Pixels:{i}" '
                'DimensionOrder="XYZCT" Type="uint16" SizeX="50" SizeY="40" SizeZ="1" '
                'SizeC="1" SizeT="1" PhysicalSizeX="0.5" PhysicalSizeY="0.5">'
                f'<Channel ID="Channel:{i}:0" SamplesPerPixel="1"/>'
                f'<TiffData IFD="{i}" PlaneCount="1"/></Pixels></Image>')

    def sample(i, k):
        return (f'<WellSample ID="WellSample:{i}" Index="{i}"><ImageRef ID="Image:{k}"/>'
                '</WellSample>')
    xml = ('<?xml version="1.0" encoding="UTF-8"?>'
           '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
           '<Plate ID="Plate:0" Name="tiny" Rows="2" Columns="3">'
           f'<Well ID="Well:0" Row="0" Column="0">{sample(0, 0)}{sample(1, 1)}</Well>'
           f'<Well ID="Well:1" Row="1" Column="2">{sample(2, 2)}</Well>'
           '</Plate>' + "".join(image(i) for i in range(3)) + '</OME>')
    with tifffile.TiffWriter(path) as tw:
        for i in range(3):
            tw.write(np.full((40, 50), 1000 * (i + 1), "uint16"),
                     description=xml if i == 0 else None, metadata=None, contiguous=False)


def _wells_seen(v):
    """The value seen in each (well, field) across the view."""
    w, h = v.size
    seen = {}
    for sy in range(2, h, 4):
        for sx in range(2, w, 4):
            p = v.pick(sx + 0.5, sy + 0.5)
            value = p["values"][0]["value"] if p["values"] else None
            if p.get("well") and value:
                seen.setdefault(p["well"], set()).add(value)
    return seen


def test_a_plate_in_a_file_opens_as_a_plate(tmp_path):
    """A file that describes a plate opens as one: its wells on the plate's grid, each
    well's fields in its cell (not every field of every well on one spot), the well and
    field under the pointer; packed, the empty rows and columns are left out."""
    path = str(tmp_path / "tiny.ome.tif")
    _tiny_plate(path)
    v = Viewer.offscreen(400, 300)
    v.open(path)
    assert len(v.layers) == 1 and v.layers[0]["plate"]
    info = v.plate()
    assert info["name"] == "tiny" and info["grid"] == (2, 3) and info["fields"] == 2
    assert {w["name"]: w["fields"] for w in info["wells"]} == {"A1": ["0", "1"], "B3": ["0"]}
    ny, nx = v.image["levels"][0]["shape"][-2:]
    assert ny >= 2 * 40 and nx >= 3 * 2 * 50          # A1's two fields side by side
    assert v.image["levels"][0]["scale"][-2:] == [0.5, 0.5]
    v.set_contrast(0.0, 4000.0)
    v.fit()
    v.settle(30.0)
    want = {("A1", "field 0"): {1000.0}, ("A1", "field 1"): {2000.0},
            ("B3", "field 0"): {3000.0}}
    assert _wells_seen(v) == want
    v.set_packed(True)
    assert v.plate()["shown"] == (2, 2) and len(v.layers) == 1
    v.fit()
    v.settle(30.0)
    assert _wells_seen(v) == want
    v.set_field(1)                                       # one field: A1's second
    assert v.plate()["field"] == 1 and v.plate()["packed"]
    v.fit()
    v.settle(30.0)
    assert _wells_seen(v) == {("A1", "field 1"): {2000.0}}


# ------------------------------------------------------------------ Contents of a file

def _cq1_like(folder):
    """Yokogawa CQ1's layout, small: the measurement's companion lists its TIFF under its
    own UUID; the MIP and Sum projections' companions carry the same UUID and list their
    TIFFs under others (micro-reader's main-data rule, Bugra 2026-12-11)."""
    import os
    os.makedirs(folder, exist_ok=True)
    paths = []
    for k, (name, listed) in enumerate((("MeasurementResult", "a"),
                                        ("MeasurementResultMIP", "b"),
                                        ("MeasurementResultSum", "c"))):
        tifffile.imwrite(os.path.join(folder, f"{name}.ome.tif"),
                         np.full((30, 40), 1000 * (k + 1), "uint16"), ome=False,
                         metadata=None)
        xml = (f'<?xml version="1.0"?>\n<OME xmlns="http://www.openmicroscopy.org/Schemas/'
               f'OME/2016-06" UUID="urn:uuid:a"><Image ID="Image:0" Name="{name}">'
               '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="40" '
               'SizeY="30" SizeZ="1" SizeC="1" SizeT="1"><Channel ID="Channel:0:0" '
               'SamplesPerPixel="1"/><TiffData IFD="0" PlaneCount="1">'
               f'<UUID FileName="{name}.ome.tif">urn:uuid:{listed}</UUID></TiffData>'
               '</Pixels></Image></OME>')
        path = os.path.join(folder, f"{name}.ome.xml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
        paths.append(path)
    return paths


def test_contents_of_a_file_list_its_groups(tmp_path):
    from micro_glancer.contents import file_tree
    path = _two_series(tmp_path / "zooms.ome.tif", [2.0, 0.5])
    v = Viewer.offscreen(200, 160)
    v.open(path)
    t = file_tree(v, path)
    assert t["kind"] == "file" and t["name"] == "zooms.ome.tif" and t["format"]
    assert [(c["kind"], c["part"]) for c in t["children"]] == [("part", 0), ("part", 1)]
    assert v.layers[0]["file"] == {"format": t["format"], "attachments": [], "related": []}
    assert file_tree(v, tmp_path / "elsewhere.tif") is None


def test_contents_of_a_file_show_a_groups_images(tmp_path):
    from micro_glancer.contents import file_tree, open_node
    path = _two_series(tmp_path / "same.ome.tif", [0.5, 0.5])
    v = Viewer.offscreen(200, 160)
    v.open(path)
    group = file_tree(v, path)["children"][0]
    assert group["kind"] == "group" and [m["index"] for m in group["children"]] == [0, 1]
    rects = v.members()["rects"]
    second = group["children"][1]
    assert open_node(v, second) == f"image {second['name']}"
    px = v.image["levels"][0]["scale"][-1]              # world units per pixel
    y0, x0, y1, x1 = (r * px for r in rects[1])
    cx, cy = v.center
    assert x0 - px <= cx <= x1 and y0 - px <= cy <= y1   # its image, centred


def test_contents_of_a_plate_file_show_its_wells(tmp_path):
    from micro_glancer.contents import file_tree, open_node
    path = str(tmp_path / "tiny.ome.tif")
    _tiny_plate(path)
    v = Viewer.offscreen(400, 300)
    v.open(path)
    plate = file_tree(v, path)["children"][0]
    assert plate["kind"] == "plate" and plate["name"]
    wells = {w["name"]: w for w in plate["children"]}
    assert set(wells) == {"A1", "B3"} and wells["A1"]["fields"] == ["0", "1"]
    v.fit()
    whole = v.camera[2]
    assert open_node(v, wells["B3"]) == "well B3"
    assert v.camera[2] < whole                            # zoomed onto the well


def test_contents_list_the_datasets_derived_from_a_file(tmp_path):
    from micro_glancer.contents import file_tree, open_node
    main, mip, total = _cq1_like(str(tmp_path / "cq1"))
    v = Viewer.offscreen(200, 160)
    v.open(main)
    assert len(v.layers) == 1
    import os
    related = [os.path.normcase(p) for p in v.layers[0]["file"]["related"]]
    assert related == [os.path.normcase(mip), os.path.normcase(total)]
    t = file_tree(v, main)
    nodes = [c for c in t["children"] if c["kind"] == "related"]
    assert [n["name"] for n in nodes] == ["MeasurementResultMIP.ome.xml",
                                          "MeasurementResultSum.ome.xml"]
    assert "added as a layer" in open_node(v, nodes[0])
    assert len(v.layers) == 2


def test_a_folder_of_a_measurement_and_its_projections_opens_the_measurement(tmp_path):
    main, mip, total = _cq1_like(str(tmp_path / "cq1"))
    v = Viewer.offscreen(200, 160)
    v.open(str(tmp_path / "cq1"))
    assert len(v.layers) == 1
    v.set_contrast(0.0, 4000.0)
    v.fit()
    v.settle(30.0)
    p = v.pick(100.0, 80.0)
    assert p["values"][0]["value"] == 1000.0              # the measurement, not a projection
    assert len(v.layers[0]["file"]["related"]) == 2


def test_the_contents_panel_shows_a_file(qapp_or_skip, tmp_path):
    from micro_glancer.contents import ContentsPanel
    path = str(tmp_path / "tiny.ome.tif")
    _tiny_plate(path)
    v = Viewer.offscreen(400, 300)
    v.open(path)
    panel = ContentsPanel()
    t = panel.show_file(v, path)
    top = panel.view.topLevelItem(0)
    assert t is not None and top.text(0) == f"{t['format']}: tiny.ome.tif"
    plate = top.child(0)
    assert plate.text(0).startswith("plate: ")
    assert sorted(plate.child(k).text(0) for k in range(plate.childCount())) == [
        "A1  (2 fields)", "B3  (1 field)"]
    assert panel.info.text() == f"{t['format']}: 1 groups"


@pytest.fixture(scope="module")
def qapp_or_skip():
    qt = pytest.importorskip("PyQt6.QtWidgets")
    return qt.QApplication.instance() or qt.QApplication([])
