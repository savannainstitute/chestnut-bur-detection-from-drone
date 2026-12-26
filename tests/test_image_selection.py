"""Tests of image selection."""

import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from image_selection.canopy_to_image import (
    gimbal_pitch,
    sharpness_contrast_exposure,
)

REPOSITORY = Path(__file__).resolve().parents[1]


def test_an_uppercase_shapefile_is_left_as_it_was(tmp_path):
    canopies = tmp_path / "canopies.shp"
    gpd.GeoDataFrame(
        {"tree_id": ["1"]},
        geometry=[box(500000, 4399990, 500010, 4400000)],
        crs="EPSG:32615",
    ).to_file(canopies)
    for part in tmp_path.glob("canopies.*"):
        part.rename(part.with_suffix(part.suffix.upper()))
    before = (tmp_path / "canopies.SHP").read_bytes()

    # No DSM exists, so the run ends after it has written the GeoJSON.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "image_selection.canopy_to_image",
            "--canopy_shapefile",
            str(tmp_path / "canopies.SHP"),
            "--dsm",
            str(tmp_path / "missing.tif"),
            "--metashape_project",
            str(tmp_path / "missing.psx"),
            "--raw_images",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
        ],
        cwd=REPOSITORY,
        capture_output=True,
        check=False,
    )

    assert (tmp_path / "canopies.SHP").read_bytes() == before
    assert len(gpd.read_file(tmp_path / "canopies.geojson")) == 1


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
