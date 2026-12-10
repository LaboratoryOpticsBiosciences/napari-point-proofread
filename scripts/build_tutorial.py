from pathlib import Path

import napari
import numpy as np
from PIL import Image
from qtpy.QtCore import QEventLoop
from qtpy.QtWidgets import QApplication

from napari_point_proofread._image_widget import MainWidget, normalize
from napari_point_proofread._postprocess_widget import post_process_filters
from napari_point_proofread._proofread_widget import ProofreadWidget
from napari_point_proofread._sample_data import make_sample_data
from napari_point_proofread._score_widget import compute_score

OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'docs' / 'images'


def add_layer_data(viewer, layer_data):
    data, metadata, layer_type = layer_data
    return getattr(viewer, f'add_{layer_type}')(data, **metadata)


def make_viewer():
    viewer = napari.Viewer()
    image_layer, points_layer = (
        add_layer_data(viewer, layer_data) for layer_data in make_sample_data()
    )
    viewer.dims.ndisplay = 3
    return viewer, image_layer, points_layer


def add_dock(viewer, widget, title):
    viewer.window.add_dock_widget(widget, name=title, area='right')


def save_screenshot(viewer, filename):
    viewer.window._qt_window.showMaximized()
    QApplication.processEvents()
    screenshot = viewer.screenshot(canvas_only=False)
    Image.fromarray(screenshot).save(OUTPUT_DIR / filename)
    viewer.close()
    print(f'Saved {OUTPUT_DIR / filename}')


def capture_load_data():
    viewer, _, _ = make_viewer()
    save_screenshot(viewer, 'step-1-load-data.png')


def capture_preprocessing():
    viewer, image_layer, _ = make_viewer()
    widget = MainWidget()
    add_dock(viewer, widget, 'Prepare image')

    worker = normalize(image_layer, channel_axis=3, perc=99)
    loop = QEventLoop()

    def apply_contrast_limit(vmax):
        image_layer.contrast_limits = [image_layer.contrast_limits[0], vmax]

    worker.returned.connect(apply_contrast_limit)
    worker.finished.connect(loop.quit)
    worker.start()
    loop.exec()

    save_screenshot(viewer, 'step-2-image-prep.png')


def capture_grid():
    viewer, image_layer, _ = make_viewer()
    widget = ProofreadWidget()
    add_dock(viewer, widget, 'Grid overlay')
    widget.grid_widget.img_layer.value = image_layer
    widget.grid_widget(img_layer=image_layer, bins=(5, 5))
    save_screenshot(viewer, 'step-3-grid-overlay.png')


def capture_class_annotation():
    viewer, _, points_layer = make_viewer()
    widget = ProofreadWidget()
    add_dock(viewer, widget, 'Class annotation')
    widget.points_widget.point_layer.value = points_layer
    points_layer.selected_data = {0, 1, 2, 3}
    class_widget = widget.point_class_widget
    class_widget._class_spin.value = 4
    class_widget._enable_cb.value = True
    class_widget._assign_btn.native.click()
    save_screenshot(viewer, 'step-4-points-annotation.png')


def capture_probability_filter():
    viewer, _, points_layer = make_viewer()
    widget = post_process_filters()
    add_dock(viewer, widget, 'Filter by probability')
    widget.point_layer.value = points_layer
    widget.probability_threshold.value = 0.7
    widget.distance_threshold.value = 0
    widget(
        viewer=viewer,
        point_layer=points_layer,
        probability_threshold=0.7,
        distance_threshold=0,
    )
    save_screenshot(viewer, 'step-5-threshold-predictions.png')


def capture_f1_score():
    viewer, _, detections = make_viewer()
    rng = np.random.default_rng(17)
    annotation_data = detections.data[::2] + rng.normal(
        0, 0.25, size=detections.data[::2].shape
    )
    annotation_layer = viewer.add_points(
        annotation_data,
        name='manual_annotations',
        features={'class': detections.features['class'].to_numpy()[::2]},
        size=8,
        face_color='white',
        border_color='yellow',
    )

    widget = compute_score()
    add_dock(viewer, widget, 'Compute F1 score')
    score_form = widget[0]
    score_form.annotation_layer.value = annotation_layer
    score_form.detection_layer.value = detections
    score_form.greedy_threshold.value = 5
    score_form()
    save_screenshot(viewer, 'step-6-f1-score.png')


def main():
    np.random.seed(17)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capture_load_data()
    capture_preprocessing()
    capture_grid()
    capture_class_annotation()
    capture_probability_filter()
    capture_f1_score()


if __name__ == '__main__':
    main()
