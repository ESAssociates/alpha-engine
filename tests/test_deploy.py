"""The live setup is part of the product, so it is tested like the rest.

Nothing here needs a server. These checks catch the quiet mistakes: a
library the lock file forgot, a schedule that points at a job that does
not exist, or a second scheduler waking up next to the first.
"""

from __future__ import annotations

import configparser
import os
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


def test_every_word_in_the_help_text_does_something() -> None:
    """And every word that passes straight to the program is one it knows."""
    from alpha_engine.cli import app

    script = (ORACLE / "alpha-engine.sh").read_text(encoding="utf-8")
    offered = set(re.findall(r"^sudo alpha-engine ([a-z]+)", script, re.M)) | {"on"}
    branches = re.findall(r"^([a-z][a-z |]*?)\)", script[script.index('case "$word"'):], re.M)
    handled = {word for branch in branches for word in branch.split(" | ")}
    assert offered <= handled
    passed_on = re.search(r"^([a-z |]+)\) as_model \"\$word\"", script, re.M).group(1).split(" | ")
    assert {"trades", "journal", "binance"} == set(passed_on)
    called = {
        name for path in SCRIPTS
        for name in re.findall(r"(?:as_model|^\s*alpha) ([a-z][a-z-]+)", path.read_text("utf-8"), re.M)
    }
    assert {"send-signals", "run-cycle", "backup"} <= called
    assert called | set(passed_on) <= {command.name for command in app.registered_commands}


def test_missed_runs_are_caught_up_after_a_restart() -> None:
    for timer in ("alpha-scan.timer", "alpha-weekly.timer"):
        assert _unit(timer)["Timer"]["Persistent"] == "true"


def test_github_does_not_run_a_second_copy() -> None:
    """Two schedulers would mean two trade records and double messages."""
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = workflow.read_text(encoding="utf-8")
        assert "schedule:" not in text, workflow.name
        assert "run-cycle" not in text, workflow.name


# ---------------------------------------------------------------- waiting for the tests


def _wait_for_tests(tmp_path: Path, answers: list[str]) -> tuple[subprocess.CompletedProcess, int]:
    """Run the real waiting loop against a pretend GitHub. Returns (result, questions asked).

    Each answer is what GitHub replies to one question. The last one repeats.
    """
    replies = {
        "none": '{"check_runs": []}',
        "running": '{"check_runs": [{"name": "test", "status": "in_progress", "conclusion": null}]}',
        "passed": '{"check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}]}',
        "failed": '{"check_runs": [{"name": "test", "status": "completed", "conclusion": "failure"}]}',
        "other": '{"check_runs": [{"name": "lint", "status": "completed", "conclusion": "success"}]}',
    }
    for i, answer in enumerate(answers):
        if answer in replies:                       # anything else: GitHub does not answer
            (tmp_path / f"reply{i}").write_text(replies[answer], encoding="utf-8")
    fake_curl = tmp_path / "curl"
    fake_curl.write_text(
        f"""#!/bin/bash
n=$(cat "{tmp_path}/asked" 2>/dev/null || echo 0); echo $((n + 1)) > "{tmp_path}/asked"
last={len(answers) - 1}; [ "$n" -le "$last" ] || n=$last
[ -f "{tmp_path}/reply$n" ] || exit 22
cat "{tmp_path}/reply$n"
""",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)
    script = (ORACLE / "update.sh").read_text(encoding="utf-8")
    functions = script[script.index("test_state() {"): script.index("install_version() {")]
    program = f"""set -Eeuo pipefail
. "{ORACLE}/common.sh"
CHECKS_API=https://example.invalid
VENV={tmp_path}/venv; mkdir -p "$VENV/bin"; ln -sf "$(command -v python3)" "$VENV/bin/python"
{functions}
wait_for_tests abc123
echo INSTALLING
"""
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "ALPHA_WAIT_SECONDS": "0",
           "ALPHA_WAIT_TRIES": "5"}
    result = subprocess.run(["bash", "-c", program], env=env, capture_output=True, text=True)
    return result, int((tmp_path / "asked").read_text())


def test_an_update_waits_until_the_tests_have_passed(tmp_path) -> None:
    """The owner had to come back and repeat the command, twice in one day."""
    result, asked = _wait_for_tests(tmp_path, ["none", "running", "running", "passed"])
    assert result.returncode == 0, result.stderr
    assert asked == 4
    assert result.stdout.count("I will wait for it") == 1
    assert result.stdout.rstrip().endswith("INSTALLING")


def test_a_tested_version_installs_without_a_word_about_waiting(tmp_path) -> None:
    result, asked = _wait_for_tests(tmp_path, ["passed"])
    assert (result.returncode, asked) == (0, 1)
    assert "wait" not in result.stdout


@pytest.mark.parametrize(("answers", "asked", "message"), [
    (["running", "failed"], 2, "tests FAILED"),          # stops at once, no more waiting
    (["running"], 5, "has not finished testing"),
    (["other"], 5, "has not finished testing"),          # some other check is not the tests
    (["no answer"], 5, "has not finished testing"),      # silence is never taken for a pass
])
def test_nothing_is_installed_without_a_pass(tmp_path, answers, asked, message) -> None:
    result, questions = _wait_for_tests(tmp_path, answers)
    assert result.returncode != 0
    assert "INSTALLING" not in result.stdout
    assert message in result.stderr
    assert questions == asked


def test_a_short_silence_does_not_end_the_wait(tmp_path) -> None:
    result, _ = _wait_for_tests(tmp_path, ["no answer", "running", "passed"])
    assert result.returncode == 0
