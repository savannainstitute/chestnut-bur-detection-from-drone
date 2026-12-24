"""Tests of the environment spec, bur-detection.yml."""

import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[1]


def pip_requirements():
    """Return the pip requirement lines of bur-detection.yml."""
    spec = yaml.safe_load(
        (REPOSITORY / "bur-detection.yml").read_text(encoding="utf-8")
    )
    return [
        line
        for entry in spec["dependencies"]
        if isinstance(entry, dict)
        for line in entry["pip"]
    ]


def test_the_spec_installs_no_file_by_a_path_of_the_repository():
    """No pip requirement of the spec is a local path."""
    by_path = [
        line
        for line in pip_requirements()
        if not line.startswith("-")
        and "://" not in line
        and ("/" in line or "\\" in line)
    ]

    assert by_path == []


@pytest.mark.skipif(
    not (REPOSITORY / ".git").exists(),
    reason="not a git checkout, so nothing says what is tracked",
)
def test_the_repository_tracks_no_wheel():
    """Git tracks no .whl file."""
    tracked = subprocess.run(
        ["git", "ls-files", "*.whl"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    assert tracked == []
