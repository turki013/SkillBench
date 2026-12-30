"""Tests ensuring Skill-Bench does not modify README.md by default (Issue #3)."""
from __future__ import annotations

import inspect
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from skillbench import cli
from skillbench import report as R
from skillbench import shell as SH
from skillbench import theme as TH
from skillbench import ui as UI
from skillbench.config import DEFAULT_RESULTS_PATH, BenchConfig, Contestant


def _make_skill(tmp_path: Path) -> Path:
    sk = tmp_path / "SKILL.md"
    sk.write_text("# Test skill\nAudit duplicates, leakage, groups, and time order.\n", encoding="utf-8")
    return sk


def _make_cfg(tmp_path: Path, **overrides) -> BenchConfig:
    sk = _make_skill(tmp_path)
    kwargs = dict(
        contestants=[
            Contestant("careful_skill", "mock", "mock-careful", True),
            Contestant("naive_base", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "churn_leak", "size": "small"}],
        repetitions=1,
        seed=20261228,
        skill_path=str(sk),
        out_dir=str(tmp_path / "runs"),
        title="Default Output Test",
    )
    kwargs.update(overrides)
    return BenchConfig(**kwargs)


def _console() -> Console:
    return Console(file=StringIO(), width=120, force_terminal=False)


def test_default_paths():
    cfg = BenchConfig(
        contestants=[
            Contestant("a", "mock", "mock-careful", True),
            Contestant("b", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "churn_leak", "size": "small"}],
    )
    assert DEFAULT_RESULTS_PATH == "BENCHMARK_RESULTS.md"
    assert cfg.readme_path == DEFAULT_RESULTS_PATH
    assert inspect.signature(UI.run_wizard).parameters["default_readme"].default == DEFAULT_RESULTS_PATH
    assert cli.build_parser().parse_args(["wizard"]).readme == DEFAULT_RESULTS_PATH


def test_shell_default_run_preserves_readme(tmp_path: Path):
    readme = tmp_path / "README.md"
    original = b"# My Project\r\n\r\nLeave me byte-for-byte untouched.\r\n"
    readme.write_bytes(original)

    sh = SH.BenchShell(base_dir=tmp_path, console=_console(), jobs=1, restore_session=False)
    assert sh.cfg.readme_path == DEFAULT_RESULTS_PATH

    sh.cfg = _make_cfg(tmp_path)
    assert sh.cfg.readme_path == DEFAULT_RESULTS_PATH
    assert sh.execute("/run jobs=1") is True

    assert readme.read_bytes() == original
    results_md = tmp_path / DEFAULT_RESULTS_PATH
    assert results_md.is_file()
    txt = results_md.read_text(encoding="utf-8")
    assert R.README_START in txt and R.README_END in txt


def test_cli_run_default_preserves_readme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    readme = tmp_path / "README.md"
    original = b"# Existing README\n\nDo not touch.\n"
    readme.write_bytes(original)

    cfg = _make_cfg(tmp_path, out_dir="runs")
    cfg_path = tmp_path / "bench_config.json"
    cfg.save(cfg_path)

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["run", "--config", str(cfg_path), "--jobs", "1"])
    assert rc == 0

    assert readme.read_bytes() == original
    results_md = tmp_path / DEFAULT_RESULTS_PATH
    assert results_md.is_file()
    assert R.README_START in results_md.read_text(encoding="utf-8")


def test_cli_selftest_preserves_readme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    readme = tmp_path / "README.md"
    original = b"# Existing README\n\nSelftest must not touch this.\n"
    readme.write_bytes(original)

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["selftest", "--reps", "1", "--out", str(tmp_path), "--jobs", "1"])
    assert rc == 0
    assert readme.read_bytes() == original


def test_opt_in_config_readme_and_cli_flag_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    readme = tmp_path / "README.md"
    readme.write_text("# My Project\n\nIntro paragraph.\n", encoding="utf-8")

    # 1. Opt in via BenchShell /config readme README.md
    sh = SH.BenchShell(cfg=_make_cfg(tmp_path), base_dir=tmp_path, console=_console(), jobs=1, restore_session=False)
    assert sh.execute("/config readme README.md") is True
    assert sh.cfg.readme_path == "README.md"
    assert sh.execute("/run jobs=1") is True

    first = readme.read_text(encoding="utf-8")
    assert first.startswith("# My Project\n\nIntro paragraph.")
    assert first.count(R.README_START) == 1
    assert first.count(R.README_END) == 1

    # 2. Opt in again via CLI --readme README.md and verify idempotent replacement (single marker pair)
    cfg = _make_cfg(tmp_path, out_dir="runs")
    cfg_path = tmp_path / "bench_config.json"
    cfg.save(cfg_path)
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["run", "--config", str(cfg_path), "--readme", "README.md", "--jobs", "1"])
    assert rc == 0

    second = readme.read_text(encoding="utf-8")
    assert second.count(R.README_START) == 1
    assert second.count(R.README_END) == 1


@pytest.mark.parametrize("disabled_value", ["none", "NONE", ""])
def test_skip_external_markdown_via_config_and_report(tmp_path: Path, disabled_value: str):
    readme = tmp_path / "README.md"
    original = b"# Keep Untouched\n"
    readme.write_bytes(original)

    sh = SH.BenchShell(cfg=_make_cfg(tmp_path), base_dir=tmp_path, console=_console(), jobs=1, restore_session=False)
    assert sh.execute(f"/config readme {disabled_value}") is True
    assert sh.cfg.readme_path is None
    assert sh.execute("/run jobs=1") is True

    assert sh.last_run_dir is not None
    run_dir = Path(sh.last_run_dir)
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "summary.json").is_file()
    assert readme.read_bytes() == original
    assert not (tmp_path / DEFAULT_RESULTS_PATH).exists()
    assert not (tmp_path / "none").exists()

    # Re-running write_all_reports with readme_path=None / "" / "none" skips cleanly
    for arg in (None, "", "none"):
        artifacts = R.write_all_reports(run_dir, readme_path=arg)
        assert artifacts["readme"] is None
        assert artifacts["readme_action"] == "skipped"

    # Theme rendering stays safe when readme_path / artifacts["readme"] is None
    con = _console()
    TH.render_hero_dashboard(con, sh.cfg, [], None, tmp_path)
    TH.render_status(con, sh.cfg, None, 1)
    TH.render_summary_dashboard(con, artifacts["summary"], artifacts, lang="en")
    TH.render_run_complete(con, artifacts["summary"], artifacts)
    rendered = con.file.getvalue()
    assert "skipped" in rendered or "run dir only" in rendered


@pytest.mark.parametrize("cli_value", ["none", "NONE", ""])
def test_cli_run_readme_none_normalizes_config_and_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_value: str
):
    import json

    readme = tmp_path / "README.md"
    original = b"# Keep Untouched\n"
    readme.write_bytes(original)

    cfg = _make_cfg(tmp_path, out_dir="runs")
    cfg_path = tmp_path / "bench_config.json"
    cfg.save(cfg_path)

    monkeypatch.chdir(tmp_path)
    rc = cli.main(["run", "--config", str(cfg_path), "--readme", cli_value, "--jobs", "1"])
    assert rc == 0

    assert readme.read_bytes() == original
    assert not (tmp_path / DEFAULT_RESULTS_PATH).exists()
    assert not (tmp_path / "none").exists()

    run_dirs = sorted((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    run_cfg_raw = json.loads((run_dirs[0] / "config.json").read_text(encoding="utf-8"))
    assert run_cfg_raw["readme_path"] is None

    loaded_cfg = BenchConfig.load(run_dirs[0] / "config.json")
    assert loaded_cfg.readme_path is None

    con = _console()
    TH.render_hero_dashboard(con, loaded_cfg, [], None, tmp_path)
    assert "run dir only" in con.file.getvalue()
