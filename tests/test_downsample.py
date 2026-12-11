"""Online downsampling (Bugra 2026-12-11): an image whose stored levels stop above the
overview size gets coarser levels made as it is read, by stride (every n-th pixel, the
default) or mean (the mean of n x n pixels), or none ("off"); ``Viewer.set_downsample``
opens the layer again with the choice, and the image panel's "downsample online" tick
box and stride / mean selector drive it.

The image is a checkerboard of 0 and 1000: every stride level keeps only its zeros (the
kept positions are even in y and x), every mean level is 500 throughout, so a zoomed-out
frame shows which way the level was made.
"""
import json
import time

import numpy as np
import pytest

from micro_glancer import Viewer, ViewerError

ozp = pytest.importorskip("ome_zarr_pyramid")

H, W = 2600, 3000                    # larger than the overview size (2048): levels made


def _write(path, data, axes="yx"):
    pyr = ozp.Pyramid().from_arrays([data], axis_order=axes, scales=[[1.0] * len(axes)],
                                    version="0.5")
    ozp.IO().write_pyramid(pyr, str(path), overwrite=True)
    return str(path)


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("downsample")
    yy, xx = np.mgrid[0:H, 0:W]
    checker = (((yy + xx) % 2) * 1000).astype("uint16")
    return {"large": _write(tmp / "large.ome.zarr", checker),
            "small": _write(tmp / "small.ome.zarr", checker[:300, :400])}


def _zoomed_out(v):
    """The frame's red channel inside the image, fitted (a made level)."""
    v.set_contrast(0.0, 1000.0)
    v.fit()
    v.settle(60.0)
    data, w, h, stats = v.render_rgba()
    rgba = np.frombuffer(data, np.uint8).reshape(h, w, 4)
    assert stats[4] == 0                                  # sharp
    red = rgba[..., 0]
    inside = red != round(0.08 * 255)                     # not the background
    return red[h // 4: 3 * h // 4, w // 4: 3 * w // 4], stats[3], inside.any()


def test_a_large_single_level_image_gets_stride_levels_by_default(stores):
    v = Viewer.offscreen(300, 260)
    v.open(stores["large"])
    ov = v.image["overview"]
    assert ov["needed"] and ov["how"] == "stride" and ov["chosen"] is None
    assert ov["stored"] == 1 and ov["made"] >= 1
    assert len(v.image["levels"]) == 1 + ov["made"]
    assert all("(stride)" in lv["path"] for lv in v.image["levels"][1:])
    centre, level, _ = _zoomed_out(v)
    assert level > 0
    assert (centre == 0).all()                            # the zeros, every n-th pixel


def test_mean_levels_are_the_mean_of_their_pixels(stores):
    v = Viewer.offscreen(300, 260)
    v.open(stores["large"])
    v.set_downsample("mean")
    ov = v.image["overview"]
    assert ov["how"] == ov["chosen"] == "mean" and ov["made"] >= 1
    assert all("(mean)" in lv["path"] for lv in v.image["levels"][1:])
    centre, level, _ = _zoomed_out(v)
    assert level > 0
    assert np.abs(centre.astype(int) - 128).max() <= 1    # 500 of 0 .. 1000


def test_off_makes_no_levels_and_the_default_comes_back(stores):
    v = Viewer.offscreen(300, 260)
    v.open(stores["large"])
    v.set_downsample("off")
    ov = v.image["overview"]
    assert ov["how"] == ov["chosen"] == "off" and ov["made"] == 0
    assert len(v.image["levels"]) == 1
    v.fit()
    assert v.level == 0
    v.set_downsample(None)                                # the default again
    ov = v.image["overview"]
    assert ov["how"] == "stride" and ov["chosen"] is None and ov["made"] >= 1


def test_an_image_within_the_overview_size_needs_none(stores):
    v = Viewer.offscreen(300, 260)
    v.open(stores["small"])
    ov = v.image["overview"]
    assert not ov["needed"] and ov["how"] == "off" and ov["made"] == 0
    assert len(v.image["levels"]) == 1


def test_an_unknown_way_is_refused(stores):
    v = Viewer.offscreen(300, 260)
    v.open(stores["large"])
    with pytest.raises(ViewerError, match="stride"):
        v.set_downsample("median")
    assert v.image["overview"]["how"] == "stride"


def test_the_view_state_keeps_the_choice(stores):
    a = Viewer.offscreen(300, 260)
    a.open(stores["large"])
    a.set_downsample("mean")
    state = a.view_state()
    assert json.loads(state)["layers"][0]["downsample"] == "mean"
    b = Viewer.offscreen(300, 260)
    b.set_view_state(state)
    assert b.image["overview"]["chosen"] == "mean"


# ------------------------------------------------------------------ the image panel

@pytest.fixture(scope="module")
def qapp():
    qt = pytest.importorskip("PyQt6.QtWidgets")
    return qt.QApplication.instance() or qt.QApplication([])


def _pump(qapp, seconds=0.3):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        qapp.processEvents()
        time.sleep(0.01)


def _opened(qapp, win, timeout=60.0):
    t0 = time.perf_counter()
    _pump(qapp, 0.1)
    while win.view.opening_now and time.perf_counter() - t0 < timeout:
        _pump(qapp, 0.05)
    assert not win.view.opening_now
    _pump(qapp, 0.2)


def test_the_image_panel_chooses_the_way(qapp, stores, monkeypatch):
    monkeypatch.setenv("MICRO_GLANCER_MODE", "offscreen")
    from micro_glancer.app import MainWindow
    win = MainWindow([stores["large"]])
    win.show()
    _opened(qapp, win)
    panel = win.info_panel
    panel.refresh()
    assert panel.downsample.isEnabled() and panel.downsample.isChecked()
    assert panel.how.isEnabled() and panel.how.currentText() == "stride"
    assert panel.text("Overview").startswith("stride")
    panel.how.setCurrentText("mean")                       # opens the layer again
    _pump(qapp)
    v = win.view.viewer
    assert v.image["overview"]["how"] == "mean"
    assert panel.how.currentText() == "mean"               # the rebuilt panel agrees
    panel.downsample.setChecked(False)                     # unticked: none made
    _pump(qapp)
    assert v.image["overview"]["how"] == "off" and v.image["overview"]["made"] == 0
    assert not panel.downsample.isChecked() and not panel.how.isEnabled()
    assert panel.text("Overview") == "off"
    # an image within the overview size: nothing to choose
    win.open_paths([stores["small"]], add=True)
    _opened(qapp, win)
    panel.refresh()
    assert not panel.downsample.isEnabled() and not panel.downsample.isChecked()
    win.close()
