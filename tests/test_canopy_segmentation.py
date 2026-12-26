"""Tests of what canopy segmentation reports when an input does not load."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from canopy_segmentation.segmentation import TreeCanopySegmentation


def logged_errors(caplog):
    return [
        record.exc_info[0].__name__
        for record in caplog.records
        if record.exc_info
    ]


@pytest.fixture
def chm(tmp_path):
    path = tmp_path / "field_chm.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype="float32",
        crs="EPSG:32615",
        transform=from_origin(500000, 4400000, 0.5, 0.5),
    ) as dst:
        dst.write(np.full((40, 40), 3.0, dtype="float32"), 1)
    return path


def test_a_damaged_chm_is_reported_with_its_traceback(tmp_path, caplog):
    damaged = tmp_path / "field_chm.tif"
    damaged.write_bytes(b"no raster")

    assert TreeCanopySegmentation(str(damaged), 1.0).load_chm() is False
    assert logged_errors(caplog) == ["RasterioIOError"]
    assert "Error loading CHM" in caplog.text


def test_a_mistyped_id_column_is_reported_with_its_traceback(
    tmp_path, chm, caplog
):
    markers = tmp_path / "markers.shp"
    gpd.GeoDataFrame(
        {"Tree_ID": ["1"]},
        geometry=[Point(500010, 4399990)],
        crs="EPSG:32615",
    ).to_file(markers)
    segmentation = TreeCanopySegmentation(str(chm), 1.0)
    assert segmentation.load_chm()

    points = segmentation.load_tree_markers_from_shapefile(
        str(markers), buffer_meters=0.5, id_column="TreeID"
    )

    assert points is None
    assert logged_errors(caplog) == ["KeyError"]
    assert "Error loading tree tops shapefile: 'TreeID'" in caplog.text


def test_a_shapefile_part_that_cannot_be_removed_is_named(tmp_path, caplog):
    (tmp_path / "old.shp").mkdir()
    (tmp_path / "old.dbf").write_bytes(b"")

    TreeCanopySegmentation._remove_shapefile_if_exists(
        str(tmp_path / "old.shp")
    )

    assert "old.shp" in caplog.text
    assert not (tmp_path / "old.dbf").exists()
