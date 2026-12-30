"""The live setup is part of the product, so it is tested like the rest.

Nothing here needs a server. These checks catch the quiet mistakes: a
library the lock file forgot, a schedule that points at a job that does
not exist, or a second scheduler waking up next to the first.
"""

from __future__ import annotations

import configparser
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "deploy" / "oracle"
UNITS = sorted((ORACLE / "systemd").iterdir())
SCRIPTS = sorted(ORACLE.glob("*.sh"))


def _unit(name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read(ORACLE / "systemd" / name, encoding="utf-8")
    return parser


def _requirement_names(lines) -> set[str]:
    names = (re.match(r"[A-Za-z0-9_.\-]+", line.strip(' ",')) for line in lines)
    return {re.sub(r"[-_.]+", "-", m.group()).lower() for m in names if m}


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_scripts_are_valid_and_have_linux_line_endings(script: Path) -> None:
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_every_library_the_program_needs_is_pinned() -> None:
    declared = re.search(
        r"^dependencies = \[(.*?)^\]", (ROOT / "pyproject.toml").read_text("utf-8"), re.S | re.M
    )
    lock = [
        line for line in (ROOT / "deploy" / "requirements.lock").read_text("utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert all("==" in line for line in lock), "every line must name one exact version"
    missing = _requirement_names(declared.group(1).strip().splitlines()) - _requirement_names(lock)
    assert not missing, f"not pinned: {missing}"


def test_the_installer_knows_about_every_unit_file() -> None:
    listed = re.search(r"^UNITS=\((.*?)\)", (ORACLE / "common.sh").read_text("utf-8"), re.M)
    assert sorted(listed.group(1).split()) == [u.name for u in UNITS]


@pytest.mark.parametrize("service", ["alpha-scan.service", "alpha-weekly.service"])
def test_jobs_exist_and_cannot_crowd_out_other_work(service: str) -> None:
    """The machine is shared. The model must be capped and must yield."""
    unit = _unit(service)["Service"]
    job = unit["ExecStart"].split()[-1]
    assert re.search(rf"^{job}\)$", (ORACLE / "job.sh").read_text("utf-8"), re.M)
    assert unit["User"] == "alpha-engine"
    assert "MemoryMax" in unit
    assert int(unit["OOMScoreAdjust"]) > 0
    assert unit["ProtectSystem"] == "strict"
    assert _unit(service)["Unit"]["OnFailure"].startswith("alpha-alert@")


def test_missed_runs_are_caught_up_after_a_restart() -> None:
    for timer in ("alpha-scan.timer", "alpha-weekly.timer"):
        assert _unit(timer)["Timer"]["Persistent"] == "true"


def test_github_does_not_run_a_second_copy() -> None:
    """Two schedulers would mean two trade records and double messages."""
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = workflow.read_text(encoding="utf-8")
        assert "schedule:" not in text, workflow.name
        assert "run-cycle" not in text, workflow.name
