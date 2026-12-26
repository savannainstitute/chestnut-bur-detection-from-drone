"""Tests of the notebook that tunes, trains and evaluates the detector."""

import json
from pathlib import Path
from unittest.mock import MagicMock

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "bur_detection"
    / "yolo_detection_ultralytics.ipynb"
)


def test_the_notebook_tunes_at_the_trial_limit_of_the_config():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = next(
        text
        for text in ("".join(cell["source"]) for cell in cells)
        if "YOLOTuner(" in text
    )
    tuner = MagicMock()

    exec(
        source,
        {
            "YOLOTuner": tuner,
            "config": {"ray_tune": {"max_concurrent_trials": 7}},
            "data_paths": MagicMock(),
            "inference_params": MagicMock(),
            "training_params": [],
            "training_steps": [],
            "tuning_space": {},
        },
    )

    assert tuner.call_args.kwargs["max_concurrent_trials"] == 7
