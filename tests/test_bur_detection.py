"""Tests of what the detector reports when a part of a run fails.

No model is trained and no trial is run: the model, the trial's trainer
and the tuner are stand-ins.
"""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from bur_detection import training, tuning, utils


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(training, "YOLO", MagicMock())
    trainer = training.YOLOTrainer(model_size="yolo11m-p2.yaml")
    trainer.model.model = torch.nn.Module()
    trainer.model.model.model = torch.nn.Sequential(
        *(torch.nn.Linear(1, 1) for _ in range(4))
    )
    trainer._original_stdout = sys.stdout
    trainer._original_stderr = sys.stderr
    return trainer


@pytest.fixture
def tuner(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    return tuning.YOLOTuner(
        num_samples=1,
        yolo_data_dir=str(tmp_path),
        training_steps=[{"max_epochs": 1, "patience": 1}],
        tuning_space={"lr0": {"uniform": [0.1, 0.2]}},
        outputs_dir=str(tmp_path / "tune"),
        registry_path=str(tmp_path / "registry.csv"),
    )


def test_missing_base_weights_leave_the_model_cold_and_are_logged(
    monkeypatch, caplog
):
    yolo = MagicMock()
    yolo.return_value.load.side_effect = FileNotFoundError("yolo11m.pt")
    monkeypatch.setattr(training, "YOLO", yolo)

    trainer = training.YOLOTrainer("yolo11m-p2.yaml", warmstart=True)

    assert trainer.model is yolo.return_value
    assert "warm-start from yolo11m.pt skipped" in caplog.text
    assert "FileNotFoundError: yolo11m.pt" in caplog.text


def test_training_goes_on_without_tqdm_and_says_so(
    trainer, monkeypatch, tmp_path, caplog
):
    monkeypatch.setenv("TQDM_DISABLE", "0")
    monkeypatch.setitem(sys.modules, "tqdm", None)

    with pytest.raises(FileNotFoundError, match=r"dataset\.yml"):
        trainer.train(tmp_path)

    assert "tqdm" in caplog.text


def test_a_step_starts_when_its_warmup_arguments_do_not_set(trainer, caplog):
    class Fixed:
        def __setattr__(self, name, value):
            raise RuntimeError(f"{name} is fixed")

    live = trainer.model.model
    ultralytics_trainer = SimpleNamespace(
        model=live,
        optimizer=torch.optim.SGD(live.parameters(), lr=0.1),
        args=Fixed(),
    )

    trainer._on_train_start(ultralytics_trainer)

    assert ultralytics_trainer.optimizer.param_groups[0]["lr"] == 0.0
    assert "RuntimeError: warmup_epochs is fixed" in caplog.text


def test_a_step_ends_when_its_last_weights_do_not_save(
    trainer, tmp_path, caplog
):
    ultralytics_trainer = MagicMock(last=tmp_path / "last.pt")
    ultralytics_trainer.save_model.side_effect = OSError("disk is full")

    trainer._on_train_end(ultralytics_trainer)

    assert "OSError: disk is full" in caplog.text


def test_an_epoch_whose_metrics_do_not_read_is_logged(
    trainer, monkeypatch, tmp_path, caplog
):
    monkeypatch.chdir(tmp_path)

    trainer._on_val_end(SimpleNamespace(metrics=None))

    assert "Error in _on_val_end" in caplog.text
    assert "AttributeError" in caplog.text
    assert "Error logging validation metrics" in (
        tmp_path / "validation_errors.log"
    ).read_text(encoding="utf-8")


def test_a_trial_goes_on_when_its_weights_and_reports_fail(
    tuner, monkeypatch, tmp_path, caplog, capsys
):
    class TwoEpochs:
        """A trainer that reports two epochs and trains nothing."""

        def __init__(self, ray_tune_callback, **_settings):
            self.report = ray_tune_callback
            self.current_step = 1
            self.total_epochs_so_far = 0
            self.model = MagicMock()
            self.model.save.side_effect = OSError("disk is full")

        def train(self, *_args, **_settings):
            for epoch in (1, 2):
                self.current_epoch = epoch
                self.report(
                    {"epoch": epoch, "val_loss": 1.0, "val_f1": 0.4 * epoch}
                )

    monkeypatch.setattr(tuning, "YOLOTrainer", TwoEpochs)
    monkeypatch.setattr(tuning.tune, "get_checkpoint", lambda: None)
    monkeypatch.setattr(
        tuning.tune,
        "report",
        MagicMock(side_effect=RuntimeError("no session")),
    )
    monkeypatch.setattr(
        tuning.session, "get_trial_dir", lambda: str(tmp_path / "trial_1")
    )

    assert tuner.train_yolo_with_ray({"model_size": "yolo11m-p2.yaml"}) == {}

    assert "epoch 2" in capsys.readouterr().out
    assert caplog.text.count("OSError: disk is full") == 2
    assert caplog.text.count("RuntimeError: no session") == 3


def test_a_finished_tuning_run_logs_what_its_analysis_and_ranking_raise(
    tuner, monkeypatch, caplog
):
    results = MagicMock(experiment_path=None)
    results.get_dataframe.side_effect = RuntimeError("no trial finished")
    monkeypatch.setattr(
        tuning.tune,
        "Tuner",
        MagicMock(return_value=MagicMock(fit=lambda: results)),
    )

    tuner.run()

    assert tuner.best_trial is None
    assert "Tuning analysis skipped" in caplog.text
    assert "Error in post-processing best trial" in caplog.text
    assert "RuntimeError: no trial finished" in caplog.text
    assert caplog.text.count("Traceback") == 2


def test_a_registry_that_does_not_open_is_logged(tuner, tmp_path, caplog):
    (tmp_path / "registry.csv").mkdir()
    tuner.best_output_dir = tmp_path

    tuner._append_model_registry(pd.Series({"objective": 1.0}), "yolo11m-p2")

    assert "Model registry update skipped" in caplog.text
    assert "Traceback" in caplog.text


def test_is_notebook_hides_no_error_but_a_missing_ipython(monkeypatch):
    broken = SimpleNamespace(
        get_ipython=MagicMock(side_effect=RuntimeError("broken shell"))
    )
    monkeypatch.setitem(sys.modules, "IPython.core.getipython", None)
    assert utils.is_notebook() is False

    monkeypatch.setitem(sys.modules, "IPython.core.getipython", broken)
    with pytest.raises(RuntimeError, match="broken shell"):
        utils.is_notebook()


def test_an_image_whose_label_does_not_read_is_plotted_and_logged(
    tmp_path, caplog
):
    image = tmp_path / "tree_0_0.jpg"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image)
    (tmp_path / "tree_0_0.txt").write_text("0 a b", encoding="utf-8")

    utils.plot_ground_truth_vs_predictions(
        [(image, [])], tmp_path, tmp_path, save_dir=tmp_path / "plots"
    )

    assert (tmp_path / "plots" / "tree_0_0.png").exists()
    assert "tree_0_0.txt" in caplog.text
    assert "Traceback" in caplog.text


@pytest.fixture
def experiment(tmp_path):
    for name, params in (("trial_a", '{"lr0": 0.1}'), ("trial_b", "{")):
        trial = tmp_path / name
        trial.mkdir()
        (trial / "params.json").write_text(params, encoding="utf-8")
        (trial / "progress.csv").write_text(
            "objective\n2.0\n", encoding="utf-8"
        )
    return tmp_path


def test_a_trial_that_does_not_read_is_left_out_and_logged(experiment, caplog):
    summary = utils.analyze_ray_results(experiment)

    assert list(summary["trial"]) == ["trial_a"]
    assert "trial_b" in caplog.text
    assert json.JSONDecodeError.__name__ in caplog.text


def test_a_plot_that_fails_leaves_the_trial_summary_and_is_logged(
    experiment, monkeypatch, caplog
):
    monkeypatch.setattr(
        utils.plt, "subplots", MagicMock(side_effect=RuntimeError("no canvas"))
    )

    assert len(utils.analyze_ray_results(experiment)) == 1

    assert (experiment / "trial_summary.csv").exists()
    assert "Analysis plotting skipped" in caplog.text
    assert "RuntimeError: no canvas" in caplog.text


def test_the_tile_size_comes_from_the_first_image_that_opens(tmp_path, caplog):
    damaged = tmp_path / "a.jpg"
    damaged.write_bytes(b"no image")
    tile = tmp_path / "b.jpg"
    Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8)).save(tile)

    assert utils._native_imgsz([damaged, tile]) == 40
    assert "a.jpg" in caplog.text
    assert "Traceback" in caplog.text
