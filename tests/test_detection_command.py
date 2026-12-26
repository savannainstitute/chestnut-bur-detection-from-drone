"""Tests of the process that the detector's command line starts."""

import os
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]

COMMAND_LINE_HELP = """
import runpy, sys
sys.argv = ["detection", "--help"]
try:
    runpy.run_module("bur_detection.detection", run_name="__main__")
except SystemExit:
    pass
"""


def torch_threads_after(code):
    """Return torch's CPU thread count after code ran in a new process."""
    # Importing Ultralytics in this process has set the variable here.
    environment = {
        k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"
    }
    output = subprocess.run(
        [
            sys.executable,
            "-c",
            f"{code}\nimport torch\nprint(torch.get_num_threads())",
        ],
        cwd=REPOSITORY,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    return int(output.split()[-1])


def test_the_command_line_leaves_torch_every_thread_it_starts_with():
    assert torch_threads_after(COMMAND_LINE_HELP) == torch_threads_after("")
