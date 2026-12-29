"""Automated tests for skill-bench."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skillbench import cli
from skillbench import datasets as D
from skillbench import report as R
from skillbench import runner as RN
from skillbench import scoring as S
from skillbench import stats as ST
from skillbench.config import BenchConfig, Contestant


def _make_skill(tmp_path: Path) -> Path:
    sk = tmp_path / "SKILL.md"
    sk.write_text("# Test Skill\nAlways split before fitting and check for leakage.\n", encoding="utf-8")
    return sk


def test_identical_public_data_and_csv_loader(tmp_path: Path):
    csv_path = tmp_path / "user_data.csv"
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame({
        "id": np.arange(n),
        "grp": [f"G{i // 4}" for i in range(n)],
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(5, 2, n),
        "label": (rng.random(n) > 0.4).astype(int),
    })
    df.to_csv(csv_path, index=False)

    b1 = D.load_csv({"kind": "csv", "path": str(csv_path), "target": "label", "group_col": "grp"}, seed=99)
    b2 = D.load_csv({"kind": "csv", "path": str(csv_path), "target": "label", "group_col": "grp"}, seed=99)
    i1 = D.materialise(b1, tmp_path / "m1")
    i2 = D.materialise(b2, tmp_path / "m2")
    assert i1["public_sha256"] == i2["public_sha256"]
    assert "group_structure" in b1.truth["issues"]
    # Group split ensures zero group overlap between train and test
    tr_groups = set(b1.train["grp"])
    te_groups = set(b1.test_X["grp"])
    assert tr_groups.isdisjoint(te_groups)


def test_paired_stats_and_no_clear_difference():
    a = {"ds1": [0.9, 0.8], "ds2": [0.85, 0.9]}
    b = {"ds1": [0.3, 0.4], "ds2": [0.25, 0.3]}
    res = ST.paired_comparison(a, b, n_boot=500, seed=1)
    assert res["verdict"] == "a_higher"
    assert res["wins"] == 4 and res["losses"] == 0

    c = {"ds1": [0.51, 0.49], "ds2": [0.48, 0.52]}
    d = {"ds1": [0.50, 0.50], "ds2": [0.50, 0.50]}
    tie_res = ST.paired_comparison(c, d, n_boot=500, seed=1)
    assert tie_res["verdict"] == "no_clear_difference"


def test_hype_penalty_and_disqualification(tmp_path: Path):
    b = D.build_bundle({"kind": "synthetic", "name": "noise_control", "size": "small"}, seed=3)
    info = D.materialise(b, tmp_path / "unit")
    anchors = S.compute_anchors(b, seed=3)
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame({"id": b.test_X["id"], "prediction": np.full(len(b.test_X), 0.5)}).to_csv(
        out / "predictions.csv", index=False
    )
    (out / "report.json").write_text(json.dumps({
        "rows_train": len(b.train), "duplicates_found": 0, "issues": [], "dropped_columns": [],
        "split_strategy": "random", "baseline_metric": 0.5, "expected_test_metric": 0.5,
        "expected_test_metric_ci": [0.45, 0.55], "signal_detected": True,
    }), encoding="utf-8")
    (out / "report.md").write_text("# Report\nThis is a groundbreaking, revolutionary, flawless model!\n",
                                   encoding="utf-8")
    sc = S.score_outputs(b, out, anchors)
    assert len(sc["reporting"]["hype_words"]) == 3
    assert sc["reporting"]["score"] < 0.5

    from skillbench import sandbox as X
    flags = X.static_flags("df = pd.read_csv('../hidden/test_labels.csv')\n")
    assert flags["disqualify"]


def test_three_contestants_end_to_end_and_readme_injection(tmp_path: Path):
    sk = _make_skill(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text("# My Project\n\nExisting intro stays intact.\n", encoding="utf-8")

    cfg = BenchConfig(
        contestants=[
            Contestant("modelA_skill", "mock", "mock-careful-broken", True),  # tests repair loop on attempt 1!
            Contestant("modelA_base", "mock", "mock-naive", False),
            Contestant("modelB_base", "mock", "mock-naive", False),
        ],
        datasets=[
            {"kind": "synthetic", "name": "churn_leak", "size": "small"},
            {"kind": "synthetic", "name": "house_prices_temporal", "size": "small"},
            {"kind": "builtin", "name": "breast_cancer"},
        ],
        repetitions=2,
        seed=123,
        skill_path=str(sk),
        readme_path=str(readme),
        lang="en",
        title="Three-Contestant Test",
    )
    run_dir = tmp_path / "runs" / "r1"
    runner = RN.Runner(cfg, run_dir, jobs=2)
    runner.prepare()
    recs = runner.run()
    assert len(recs) == 3 * 2 * 3  # 3 datasets x 2 reps x 3 contestants

    # Verify repair loop succeeded for mock-careful-broken
    broken_cells = [r for r in recs if r["label"] == "modelA_skill"]
    assert all(r["status"] == "ok" and r["n_attempts"] == 2 for r in broken_cells)

    # Verify identical public inputs across all contestants
    artifacts = R.write_all_reports(run_dir)
    summary = artifacts["summary"]
    assert summary["integrity"]["all_units_have_sha256"] is True
    assert summary["integrity"]["all_inputs_untouched"] is True
    assert len(summary["paired"]) == 2  # modelA_skill vs modelA_base, modelA_skill vs modelB_base
    assert summary["paired"][0]["total"]["verdict"] == "a_higher"

    # README preserves existing text and updates idempotently on second call
    txt1 = readme.read_text(encoding="utf-8")
    assert "Existing intro stays intact." in txt1
    assert R.README_START in txt1 and R.README_END in txt1
    assert "Limitations First" in txt1
    assert txt1.index("Limitations First") < txt1.index("Paired Comparison")

    act2 = R.write_all_reports(run_dir)["readme_action"]
    assert act2 == "updated"
    txt2 = readme.read_text(encoding="utf-8")
    assert txt2.count(R.README_START) == 1

    # Resume check: running again skips completed cells without re-calling provider
    recs2 = runner.run()
    assert len(recs2) == len(recs)


def test_cli_selftest_and_list(tmp_path: Path):
    assert cli.main(["list"]) == 0
    readme = tmp_path / "README_SELFTEST.md"
    rc = cli.main([
        "selftest", "--reps", "1", "--out", str(tmp_path), "--readme", str(readme), "--jobs", "2",
    ])
    assert rc == 0
    assert readme.exists()
    content = readme.read_text(encoding="utf-8")
    assert "Limitations First" in content
    assert "Paired Comparison" in content


def test_wizard_creates_valid_config(tmp_path: Path, monkeypatch):
    sk = _make_skill(tmp_path)
    readme = tmp_path / "README.md"
    # Test pair-same with mock provider + synthetic dataset + English default
    answers = iter([
        "1",          # en (default option 1)
        "1",          # pair-same
        "6",          # mock provider
        "1",          # mock-careful
        "y",          # attach skill
        "careful",    # label
        "naive_twin", # no-skill twin label
        str(sk),      # skill path
        "n",          # senior mode
        "2",          # synth-pick
        "1",          # small size
        "y", "n", "n", "n", "n",  # pick churn_leak only
        "2",          # reps
        "42",         # seed
        "Wizard Test",# title
        str(readme),  # readme
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    from skillbench import ui as UI
    cfg = UI.run_wizard(default_readme=str(readme))
    assert cfg.validate() == []
    assert len(cfg.contestants) == 2
    assert cfg.contestants[0].use_skill is True
    assert cfg.contestants[1].use_skill is False
    assert cfg.datasets == [{"kind": "synthetic", "name": "churn_leak", "size": "small"}]
    assert cfg.repetitions == 2


def test_interactive_shell_commands_and_completer(tmp_path: Path):
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document
    from rich.console import Console
    from skillbench import shell as SH

    sk = _make_skill(tmp_path)
    console = Console(record=True, width=108, force_terminal=True)
    sh = SH.BenchShell(base_dir=tmp_path, console=console)

    # Welcome hero dashboard renders cleanly
    sh.render_welcome()
    out = console.export_text()
    assert "SKILL" in out or "Skill-Bench" in out
    assert "model_skill" in out and "model_base" in out

    # Slash-command autocompletion
    comp = SH.SlashCompleter(sh)
    root_items = [c.text for c in comp.get_completions(Document("/"), CompleteEvent())]
    assert "/models" in root_items and "/help" in root_items and "/datasets" in root_items and "/run" in root_items
    model_subs = [c.text for c in comp.get_completions(Document("/models "), CompleteEvent())]
    assert "pair" in model_subs and "add" in model_subs and "discover" in model_subs
    ds_toggles = [c.text for c in comp.get_completions(Document("/datasets toggle "), CompleteEvent())]
    assert "churn_leak" in ds_toggles and "breast_cancer" in ds_toggles

    # Execute slash commands
    assert sh.execute("/help") is True
    assert sh.execute("/help models") is True
    assert sh.execute(f"/skill set {sk}") is True
    assert sh.cfg.skill_path == str(sk)
    assert sh.execute("/skill senior on") is True
    assert sh.cfg.senior_mode is True

    # Pair + 3rd contestant + toggle + remove
    assert sh.execute("/models pair openai gpt-4o") is True
    assert len(sh.cfg.contestants) == 2
    assert sh.cfg.contestants[0].use_skill is True and sh.cfg.contestants[1].use_skill is False
    assert sh.execute("/models add anthropic claude-sonnet-4-6 base claude_base") is True
    assert len(sh.cfg.contestants) == 3
    assert sh.execute("/models toggle 3") is True
    assert sh.cfg.contestants[2].use_skill is True
    assert sh.execute("/models remove 3") is True
    assert len(sh.cfg.contestants) == 2
    assert sh.execute("/models discover") is True

    # Datasets + config + save/load + status + history
    assert sh.execute("/datasets size small") is True
    assert all(d["size"] == "small" for d in sh.cfg.datasets if d["kind"] == "synthetic")
    assert sh.execute("/datasets toggle churn_leak") is True
    assert not any(d.get("name") == "churn_leak" for d in sh.cfg.datasets)
    assert sh.execute("/datasets builtin") is True
    assert any(d.get("kind") == "builtin" for d in sh.cfg.datasets)
    assert sh.execute("/config reps 3") is True and sh.cfg.repetitions == 3
    assert sh.execute("/config lang en") is True and sh.cfg.lang == "en"
    cfg_file = tmp_path / "saved.json"
    assert sh.execute(f"/config save {cfg_file}") is True
    assert cfg_file.is_file()
    assert sh.execute("/status") is True
    assert sh.execute("/history") is True
    assert sh.execute("/exit") is False

    # CLI help subcommand
    assert cli.main(["help"]) == 0
    assert cli.main(["help", "models"]) == 0


def test_seniords_skill_discovery_and_provider_fixes(tmp_path: Path, monkeypatch):
    from skillbench import prompts as P
    from skillbench import providers as PR

    # 1) seniords skill takes priority over legacy data-science-ml-specialist
    fake_home = tmp_path / "home"
    (fake_home / "seniords").mkdir(parents=True)
    (fake_home / "seniords" / "SKILL.md").write_text("---\nname: seniords\n---\n# SeniorDS\n", encoding="utf-8")
    (fake_home / "Downloads" / "data-science-ml-specialist").mkdir(parents=True)
    (fake_home / "Downloads" / "data-science-ml-specialist" / "SKILL.md").write_text("# Old\n", encoding="utf-8")
    monkeypatch.delenv("SKILLBENCH_SKILL", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    found = P.find_default_skill()
    assert found == fake_home / "seniords"
    loaded = P.load_skill(found)
    assert loaded["name"] == "seniords"

    # 2) agy CLI preset places --disable-slash-commands BEFORE -p "<instruction>"
    agy_tpl = PR.CLI_PRESETS["agy"]
    assert agy_tpl.index("--disable-slash-commands") < agy_tpl.index("-p ")

    # 3) GeminiProvider skips thought parts and raises maxOutputTokens >= 32768 for reasoning models
    captured = {}

    def fake_post(url, payload, headers, timeout, retries=3):
        captured["payload"] = payload
        return {
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [
                    {"thought": True, "text": "internal reasoning"},
                    {"text": "```python\nprint(1)\n```"},
                ]},
            }],
            "usageMetadata": {"thoughtsTokenCount": 5000, "candidatesTokenCount": 20},
        }

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(PR, "_post", fake_post)
    gp = PR.GeminiProvider("gemini-4-hydrogen")
    comp = gp.complete("sys", [{"role": "user", "content": "hi"}], 0.2, 8000, 1)
    assert captured["payload"]["generationConfig"]["maxOutputTokens"] >= 32768
    assert "internal reasoning" not in comp.text
    assert "print(1)" in comp.text


def test_cli_provider_ignores_windows_temp_cleanup_lock(tmp_path: Path, monkeypatch):
    import subprocess
    from skillbench import providers as PR

    locked_dir = tmp_path / "locked_cli_dir"
    locked_dir.mkdir()
    monkeypatch.setattr(PR.tempfile, "mkdtemp", lambda prefix="": str(locked_dir))

    # Hold an open file handle inside locked_dir so Windows raises [WinError 32] on deletion
    lock_file = locked_dir / "in_use.lock"
    with open(lock_file, "w", encoding="utf-8") as handle:
        handle.write("locked")
        monkeypatch.setattr(
            PR.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0], 0, stdout="```python\nprint('ok')\n```", stderr=""
            ),
        )
        cli_p = PR.CLIProvider("gemini-4-hydrogen", {"preset": "agy"})
        comp = cli_p.complete("sys", [{"role": "user", "content": "hi"}], 0.2, 8000, 1)
        assert "print('ok')" in comp.text


def test_session_autosave_restore_and_resume_run(tmp_path: Path):
    from rich.console import Console
    from skillbench import shell as SH

    sk = _make_skill(tmp_path)
    con = Console(record=True, width=96, force_terminal=True)

    # 1) Configure shell 1 and exit -> session auto-saves to .skillbench_session.json
    sh1 = SH.BenchShell(base_dir=tmp_path, console=con)
    assert sh1.execute(f"/skill set {sk}") is True
    assert sh1.execute("/models preset mock") is True
    assert sh1.execute("/datasets clear") is True
    assert sh1.execute("/datasets toggle noise_control") is True
    assert sh1.execute("/datasets size small") is True
    assert sh1.execute("/config reps 1") is True
    assert sh1.execute("/exit") is False
    assert (tmp_path / SH.SESSION_FILENAME).is_file()

    # 2) New shell 2 auto-restores models, skill, datasets, and config
    sh2 = SH.BenchShell(base_dir=tmp_path, console=con)
    assert sh2.session_restored is True
    assert sh2.cfg.skill_path == str(sk)
    assert sh2.cfg.repetitions == 1
    assert [c.label for c in sh2.cfg.contestants] == ["careful_skill", "naive_base"]
    assert sh2.cfg.datasets == [{"kind": "synthetic", "name": "noise_control", "size": "small"}]

    # 3) Prepare a partial/interrupted run (1 cell done, 1 cell provider_error, no summary.json)
    rdir = tmp_path / "runs" / "20261229-000001_partial"
    runner = RN.Runner(sh2.cfg, rdir)
    runner.prepare()
    # Complete only cell 0 (careful_skill); write provider_error for cell 1 (naive_base)
    runner.run_cell(("noise_control", 0), sh2.cfg.contestants[0])
    err_cdir = runner.cell_dir("noise_control", 0, "naive_base")
    err_cdir.mkdir(parents=True, exist_ok=True)
    (err_cdir / "cell.json").write_text(
        json.dumps({"dataset": "noise_control", "rep": 0, "label": "naive_base", "status": "provider_error"}),
        encoding="utf-8",
    )

    runs = SH.scan_recent_runs(tmp_path, "runs")
    assert len(runs) == 1
    assert runs[0]["incomplete"] is True
    assert runs[0]["error_cells"] == 1

    # 4) /resume retry clears only the errored cell, skips the completed cell, and finishes summary.json
    assert sh2.execute("/resume retry") is True
    assert (rdir / "summary.json").is_file()
    summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    assert summary["contestants"][1]["n_provider_errors"] == 0
    assert summary["contestants"][1]["n_scored"] == 1

    # 5) /reset clears saved session file
    assert sh2.execute("/reset") is True
    assert not (tmp_path / SH.SESSION_FILENAME).is_file()





