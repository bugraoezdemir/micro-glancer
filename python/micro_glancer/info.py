"""The current layer's basic facts (Workplan V16): its name and format, data type, shape
per axis, pixel sizes in z, y and x with their units, and the physical size they span.

``ImagePanel`` reads ``Viewer.image`` (the current layer's image) and refreshes only
when the current layer changes. Units are the image's own (NGFF's axis units, or the
file's pixel size units); where an image gives none, its pixel size is 1 and the panel
says that no unit is given.

Below the facts, "downsample online" (Bugra 2026-12-11): an image whose stored levels stop
above the overview size (a single-level image, a plate of fields) gets coarser levels
made as it is read, so a zoomed-out view reads few pixels. Ticked by default where such
levels are needed; "stride" (every n-th pixel, the default) or "mean" (the mean of n x n
pixels: smoother, reads the same pixels and costs more). A label image is only strided,
its ids kept exact. Changing either opens the layer again (``Viewer.set_downsample``).
"""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QHBoxLayout,
                             QLabel, QWidget)

from . import ERRORS

#: short forms of the units NGFF and micro-reader use
SHORT = {"micrometer": "µm", "micron": "µm", "um": "µm", "nanometer": "nm",
         "millimeter": "mm", "centimeter": "cm", "meter": "m", "angstrom": "Å",
         "picometer": "pm", "second": "s", "millisecond": "ms", "microsecond": "µs",
         "minute": "min", "hour": "h"}

#: how the online levels are made, in the selector's order
HOW = ("stride", "mean")

#: the spatial axes the pixel sizes and physical size are given for, in this order
SPACE = ("z", "y", "x")


def unit_text(unit) -> str:
    return SHORT.get(unit, unit) if unit else ""


def number(value: float) -> str:
    return f"{value:.4g}"


def facts(image: dict) -> list[tuple[str, str]]:
    """The panel's rows for ``image`` (``Viewer.image``): (name, value)."""
    axes = image["axes"]
    level = image["levels"][0]
    shape, scale = level["shape"], level["scale"]
    units = image.get("units") or [None] * len(axes)
    name = os.path.basename(str(image.get("path") or "").rstrip("/\\"))
    if image.get("part_name"):
        name += f": {image['part_name']}"
    rows = [("Image", name or "-"),
            ("Format", image.get("version") or "-"),
            ("Data type", image["dtype"]),
            ("Shape", "  ".join(f"{a} {s}" for a, s in zip(axes, shape)))]
    space = [axes.index(a) for a in SPACE if a in axes and shape[axes.index(a)] > 0]
    pixel, extent = [], []
    missing = False
    for i in space:
        u = unit_text(units[i])
        missing |= not u
        pixel.append(f"{axes[i]} {number(scale[i])}{' ' + u if u else ''}")
        if shape[i] > 1:
            extent.append(f"{axes[i]} {number(scale[i] * shape[i])}{' ' + u if u else ''}")
    rows.append(("Pixel size", "  ".join(pixel) + ("  (no unit given)" if missing else "")))
    rows.append(("Physical size", "  ".join(extent) or "-"))
    levels = image["levels"]
    if len(levels) > 1:
        coarse = levels[-1]["shape"]
        rows.append(("Levels", f"{len(levels)} (coarsest {coarse[-2]} x {coarse[-1]})"))
    else:
        rows.append(("Levels", "1"))
    return rows


class ImagePanel(QWidget):
    """The current layer's facts (see the module's notes)."""

    def __init__(self, view, parent=None, note=None):
        super().__init__(parent)
        self.view = view
        self._note = note
        self._key = None
        self.form = QFormLayout(self)
        self.form.setContentsMargins(6, 4, 6, 4)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._values = {}
        self.downsample = None          # the "downsample online" tick box, when shown
        self.how = None                 # its stride / mean selector
        view.viewChanged.connect(self.refresh)

    def refresh(self) -> None:
        if self.view._viewer is None:
            return
        try:
            v = self.view.viewer
            if not v.layers:
                key, image = None, None
            else:
                lay = v.layers[v.current]
                image = v.image
                ov = (image or {}).get("overview") or {}
                key = (v.current, lay["path"], lay.get("part"), len(v.layers),
                       ov.get("how"), ov.get("made"))
                if key == self._key:
                    return
        except ERRORS:  # noqa: BLE001 (a host's slot must not raise)
            return
        self._key = key
        rows = facts(image) if image else []
        while self.form.rowCount():
            self.form.removeRow(0)
        self._values = {}
        self.downsample = self.how = None
        for name, value in rows:
            label = QLabel(value)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.form.addRow(name, label)
            self._values[name] = value
        if image and image.get("overview"):
            self.form.addRow("Overview", self._overview_row(image))

    def _overview_row(self, image: dict) -> QWidget:
        """The "downsample online" tick box and its stride / mean selector for ``image``."""
        ov = image["overview"]
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        box = QCheckBox("downsample online")
        how = QComboBox()
        how.addItems(HOW)
        on = ov["how"] != "off"
        box.setChecked(on and ov["needed"])
        how.setCurrentText(ov["how"] if ov["how"] in HOW else "stride")
        if image.get("label"):
            # a label image's ids stay exact: strided only
            how.model().item(HOW.index("mean")).setEnabled(False)
        if ov["needed"]:
            box.setToolTip("make coarser levels as the image is read, so a zoomed-out "
                           "view reads few pixels (its stored levels stop above the "
                           "overview size)")
            how.setToolTip("stride: every n-th pixel (fast); mean: the mean of n x n "
                           "pixels (smoother, slower)")
        else:
            box.setEnabled(False)
            box.setToolTip("its stored levels already reach the overview size")
        how.setEnabled(box.isChecked())
        box.toggled.connect(self._downsample_changed)
        how.currentTextChanged.connect(self._downsample_changed)
        lay.addWidget(box)
        lay.addWidget(how)
        lay.addStretch(1)
        self.downsample, self.how = box, how
        self._values["Overview"] = (f"{ov['how']}, {ov['made']} levels made"
                                    if on and ov["made"] else "off")
        return row

    def _downsample_changed(self, *_):
        """Open the current layer again with the tick box's and the selector's choice."""
        how = self.how.currentText() if self.downsample.isChecked() else "off"
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.view.viewer.set_downsample(how)
        except ERRORS as exc:  # noqa: BLE001 (a host's slot must not raise)
            if self._note:
                self._note(str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        # after this slot returns: the refresh replaces the widgets that called it
        QTimer.singleShot(0, self.view._changed)

    def text(self, name: str) -> str | None:
        """The value shown for ``name`` ("Shape", "Pixel size", "Overview", ...), for
        tests."""
        return self._values.get(name)
