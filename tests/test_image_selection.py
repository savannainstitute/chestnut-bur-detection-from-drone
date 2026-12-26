"""Tests of image selection."""

import numpy as np

from image_selection.canopy_to_image import (
    gimbal_pitch,
    sharpness_contrast_exposure,
)


def test_an_unreadable_image_has_no_pitch_and_is_named(tmp_path, caplog):
    image = tmp_path / "DJI_0001.JPG"
    image.write_bytes(b"no image")

    assert np.isnan(gimbal_pitch(str(image)))
    assert "Traceback" in caplog.text
    assert "DJI_0001.JPG" in caplog.text


def test_an_unreadable_image_has_no_sharpness_and_is_named(tmp_path, caplog):
    image = tmp_path / "DJI_0001.JPG"
    image.write_bytes(b"no image")
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4]])

    scores = sharpness_contrast_exposure(str(image), square)

    assert np.isnan(scores).all()
    assert "Traceback" in caplog.text
    assert "DJI_0001.JPG" in caplog.text
