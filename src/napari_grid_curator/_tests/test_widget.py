from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtWidgets import QApplication, QScrollArea

from napari_grid_curator import ExclusionWidget


def test_widget_can_be_created(make_napari_viewer):
    """Smoke test: the widget builds without a dataset loaded."""
    viewer = make_napari_viewer()
    widget = ExclusionWidget(viewer)
    assert widget.layout() is not None


def test_camera_helper(make_napari_viewer):
    """_camera works on old (viewer.camera) and new (viewer.scene.camera) napari."""
    viewer = make_napari_viewer()
    widget = ExclusionWidget(viewer)
    widget._camera.zoom = 1.5
    assert widget._camera.zoom == 1.5


def _wheel(widget, dy=-120):
    pos = QPointF(widget.rect().center())
    event = QWheelEvent(pos, QPointF(widget.mapToGlobal(pos.toPoint())), QPoint(0, 0),
                        QPoint(0, dy), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def test_panel_scrolls_and_wheel_does_not_change_unfocused_slider(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    widget = ExclusionWidget(viewer)
    assert isinstance(widget.scroll_area, QScrollArea)

    qtbot.addWidget(widget)
    widget.resize(400, 200)  # much smaller than the content -> must scroll
    widget.show()
    qtbot.waitExposed(widget)
    bar = widget.scroll_area.verticalScrollBar()
    assert bar.maximum() > 0, 'panel content should be scrollable in a small window'

    slider = widget.area_slider.slider
    value_before, scroll_before = slider.value(), bar.value()
    _wheel(slider)
    assert slider.value() == value_before, 'wheel must not change an unfocused slider'
    assert bar.value() != scroll_before, 'wheel over an unfocused slider must scroll the panel'
