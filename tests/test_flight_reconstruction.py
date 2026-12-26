"""Tests of what flight reconstruction reports when a step fails.

No project is opened and nothing is processed: Metashape is a stand-in
wherever a step would call it.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from flight_reconstruction import reconstruction, utils

STEPS = [
    "photos_loaded",
    "tie_points_exist",
    "boundary_built",
    "depth_maps_built",
    "point_cloud_built",
    "confidence_filtered",
    "ground_points_classified",
    "model_built",
    "dsm_built",
    "dtm_built",
    "chm_built",
    "orthomosaic_built",
]


class Unreadable:
    """An object whose every attribute raises, as a damaged project's may."""

    def __getattr__(self, name):
        raise RuntimeError(f"cannot read {name}")


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Return a function that runs the pipeline with one step failing."""
    (tmp_path / "DJI_0001.JPG").write_bytes(b"")
    metashape = MagicMock()
    chunk = metashape.Document.return_value.addChunk.return_value
    chunk.cameras = [
        SimpleNamespace(
            enabled=True,
            transform=True,
            center=None,
            sensor=SimpleNamespace(width=4000, height=3000),
        )
    ]
    monkeypatch.setattr(reconstruction, "Metashape", metashape)
    monkeypatch.setattr(utils, "Metashape", metashape)
    for name, answer in {
        "setup_license_cleanup": None,
        "activate_license": True,
        "has_valid_transform": True,
        "detect_sensor": None,
        "get_utm_zone_from_gps": "EPSG::32615",
        "get_elevation_by_label": MagicMock(),
    }.items():
        monkeypatch.setattr(utils, name, MagicMock(return_value=answer))
    shipped = Path(reconstruction.__file__).parent / "config.yml"
    config = tmp_path / "config.yml"
    config.write_text(
        shipped.read_text(encoding="utf-8").replace(
            "enabled: false", "enabled: true"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["reconstruction", "--config", str(config), "--folder", str(tmp_path)],
    )

    def run_with(call=None, not_built=()):
        monkeypatch.setattr(
            reconstruction,
            "check_processing_status",
            MagicMock(
                return_value={step: step not in not_built for step in STEPS}
            ),
        )
        if call is not None:
            chunk.configure_mock(
                **{f"{call}.side_effect": RuntimeError("step failed")}
            )
        with pytest.raises(SystemExit) as stop:
            reconstruction.run_reconstruction()
        return stop.value.code

    run_with.config = config
    return run_with


@pytest.mark.parametrize(
    ("not_built", "call", "message"),
    [
        (
            ["photos_loaded"],
            "addPhotos",
            "Error processing folder",
        ),
        (
            ["tie_points_exist"],
            "matchPhotos",
            "Error during photo matching/alignment: step failed",
        ),
        (
            ["boundary_built"],
            "transform.matrix.mulp",
            "Error building boundary shape: step failed",
        ),
        (
            ["depth_maps_built"],
            "buildDepthMaps",
            "Error building depth maps: step failed",
        ),
        (
            ["point_cloud_built"],
            "buildPointCloud",
            "Error building point cloud: step failed",
        ),
        (
            ["confidence_filtered", "ground_points_classified"],
            "point_cloud.setConfidenceFilter",
            "Error filtering point cloud by confidence: step failed",
        ),
        (
            ["ground_points_classified"],
            "point_cloud.classifyGroundPoints",
            "Error classifying ground points: step failed",
        ),
        (
            ["model_built"],
            "buildModel",
            "Error building model: step failed",
        ),
        (
            ["dsm_built"],
            "buildDem",
            "Error building DSM: step failed",
        ),
        (
            ["dtm_built"],
            "buildDem",
            "Error building DTM: step failed",
        ),
        (
            ["chm_built"],
            "transformRaster",
            "Error building CHM: step failed",
        ),
        (
            ["orthomosaic_built"],
            "buildOrthomosaic",
            "Error building orthomosaic: step failed",
        ),
        (
            [],
            "exportReport",
            "Error during export: step failed",
        ),
    ],
)
def test_a_step_that_fails_ends_the_run_with_its_traceback(
    run, caplog, not_built, call, message
):
    assert run(call, not_built) == 1
    assert message in caplog.text
    assert "RuntimeError: step failed" in caplog.text


def test_a_license_that_does_not_activate_ends_the_run_with_its_traceback(
    run, monkeypatch, caplog
):
    def refuse():
        raise RuntimeError("no license seat left")

    monkeypatch.setattr(utils, "activate_license", refuse)

    assert run() == 1
    assert "RuntimeError: no license seat left" in caplog.text


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"a: [1", id="syntax"),
        pytest.param(b"a: 2023-13-45", id="impossible date"),
        pytest.param(b"a: \x81", id="undecodable byte"),
        pytest.param(None, id="missing file"),
    ],
)
def test_a_config_that_does_not_load_is_named(tmp_path, capsys, content):
    config = tmp_path / "config.yml"
    if content is not None:
        config.write_bytes(content)

    with pytest.raises(SystemExit) as stop:
        reconstruction.load_config(str(config))

    assert stop.value.code == 1
    assert (
        f"Error loading configuration from {config}" in capsys.readouterr().out
    )


def test_a_config_value_of_an_impossible_type_ends_the_run_with_its_traceback(
    run, caplog
):
    run.config.write_bytes(b"a: !!bool maybe")

    assert run() == 1
    assert "KeyError: 'maybe'" in caplog.text


def test_a_folder_that_does_not_open_holds_no_files(tmp_path, capsys):
    folder = tmp_path / "missing"

    assert utils.find_files(str(folder), [".JPG"]) == []
    assert f"Error scanning folder {folder}" in capsys.readouterr().out


def test_a_mistake_in_the_extensions_is_not_taken_for_an_empty_folder(
    tmp_path,
):
    with pytest.raises(AttributeError):
        utils.find_files(str(tmp_path), [None])


def test_one_unreadable_photo_loses_its_position_and_is_named(
    tmp_path, caplog
):
    cameras = []
    for name in ("DJI_0001.JPG", "DJI_0002.JPG"):
        (tmp_path / name).write_bytes(b"no image")
        cameras.append(
            SimpleNamespace(
                label=name,
                photo=SimpleNamespace(path=str(tmp_path / name)),
                reference=SimpleNamespace(location_enabled=True),
            )
        )
    chunk = SimpleNamespace(cameras=cameras, updateTransform=lambda: None)

    utils.setup_rtk_accuracy(
        chunk, {"gps": {"enabled": True, "use_rtk": True}}
    )

    assert [c.reference.location_enabled for c in cameras] == [False, False]
    assert caplog.text.count("Traceback") == 2
    assert "DJI_0001.JPG" in caplog.text
    assert "DJI_0002.JPG" in caplog.text


@pytest.mark.parametrize(
    "probe",
    [
        utils.has_valid_transform,
        utils.has_boundary_shape,
        utils.point_cloud_confidence_filtered,
    ],
)
def test_a_chunk_that_does_not_read_counts_as_not_built_and_is_logged(
    probe, caplog
):
    assert probe(Unreadable()) is False
    assert "RuntimeError: cannot read" in caplog.text


def test_a_photo_with_no_readable_model_is_logged(tmp_path, caplog):
    photo = tmp_path / "DJI_0001.JPG"
    photo.write_bytes(b"no image")

    assert utils.detect_sensor(str(photo)) is None
    assert "Traceback" in caplog.text
    assert "DJI_0001.JPG" in caplog.text


def test_a_boundary_refused_in_two_dimensions_is_built_in_three(
    monkeypatch, caplog
):
    def polygon(vertices):
        if any(len(vertex) != 3 for vertex in vertices):
            raise RuntimeError("three coordinates expected")
        return vertices

    metashape = MagicMock()
    metashape.Vector = list
    metashape.Geometry.Polygon = polygon
    corners = [(0, 0), (10, 0), (0, 10)]
    metashape.CoordinateSystem.return_value.project = lambda corner: (
        SimpleNamespace(x=corner[0], y=corner[1])
    )
    monkeypatch.setattr(utils, "Metashape", metashape)
    chunk = MagicMock()
    chunk.shapes.shapes = []
    chunk.transform.matrix.mulp = lambda center: center
    chunk.cameras = [
        SimpleNamespace(enabled=True, transform=True, center=corner)
        for corner in corners
    ]

    assert utils.build_boundary_shape(chunk, "EPSG::32615", 1.0) is True

    shape = chunk.shapes.addShape.return_value
    assert {len(vertex) for vertex in shape.geometry} == {3}
    assert "RuntimeError: three coordinates expected" in caplog.text


def test_a_grid_check_that_gdal_cannot_make_is_logged(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "osgeo", None)

    assert utils.rasters_share_grid(["dsm.tif", "dtm.tif"]) is None
    assert "dsm.tif" in caplog.text
