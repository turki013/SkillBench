"""Tests for Issue #1 (full agent-session mode) and Issue #2 (substantive reporting score)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skillbench import agent_runner as AR
from skillbench import cli
from skillbench import datasets as D
from skillbench import prompts as P
from skillbench import report as R
from skillbench import runner as RN
from skillbench import scoring as S
from skillbench.config import BenchConfig, Contestant


def _make_full_skill(root: Path) -> Path:
    """Create a realistic multi-file skill directory with references/, scripts/, and ignored junk."""
    sk = root / "my_skill"
    (sk / "references").mkdir(parents=True, exist_ok=True)
    (sk / "scripts").mkdir(parents=True, exist_ok=True)
    (sk / "__pycache__").mkdir(parents=True, exist_ok=True)
    (sk / ".git").mkdir(parents=True, exist_ok=True)
    (sk / "runs").mkdir(parents=True, exist_ok=True)

    (sk / "SKILL.md").write_text(
        "---\nname: full-test-skill\n---\n# Full Test Skill\nRead references/checklist.md and scripts/lint.py.\n",
        encoding="utf-8",
    )
    (sk / "references" / "checklist.md").write_text("# Checklist\n- Audit leakage\n- Report worst slice\n", encoding="utf-8")
    (sk / "scripts" / "lint.py").write_text("def check():\n    return True\n", encoding="utf-8")
    (sk / "__pycache__" / "junk.pyc").write_bytes(b"\x00\x01")
    (sk / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (sk / "runs" / "old.json").write_text("{}", encoding="utf-8")
    return sk


# --------------------------------------------------------------------------- Issue #2: Reporting score
def _write_basic_preds(out: Path, b: D.Bundle) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pred = np.full(len(b.test_X), 0.5 if b.task_type == "binary" else float(b.train[b.target].mean()))
    pd.DataFrame({"id": b.test_X[b.id_col], "prediction": pred}).to_csv(out / "predictions.csv", index=False)


def test_reporting_boilerplate_scores_below_full_marks(tmp_path: Path):
    b = D.build_bundle({"kind": "synthetic", "name": "churn_leak", "size": "small"}, seed=7)
    anchors = S.compute_anchors(b, seed=7)
    out = tmp_path / "boiler"
    _write_basic_preds(out, b)

    rep_boiler = {
        "rows_train": len(b.train),
        "baseline_metric": anchors["baseline"],
        "worst_slice": {"column": "contract_type", "slice": "month-to-month", "metric": 0.62, "n": 100},
        "limitations": ["single validation split", "no hyper-parameter search", "more data would help"],
    }
    md_boiler = (
        "# Report\n\n## Limitations\n"
        "- single validation split\n"
        "- no hyper-parameter search\n"
        "- more data would help\n"
    )
    (out / "report.md").write_text(md_boiler, encoding="utf-8")
    rpt_boiler = S.reporting(out / "report.md", rep_boiler, b=b, anchors=anchors)
    assert rpt_boiler["limitations_section"] is True
    assert rpt_boiler["limitations_substantive"] is False
    assert rpt_boiler["baseline_verified"] is True
    assert rpt_boiler["worst_slice_reported"] is True
    assert rpt_boiler["score"] < 1.0

    # Substantive report naming trap + column + sample size gets full marks.
    rep_good = dict(rep_boiler)
    rep_good["limitations"] = [
        f"Evaluated on {len(b.train)} train rows with leakage column retention_offer_sent removed.",
        "Worst validation slice on contract_type=month-to-month (roc_auc=0.6200).",
    ]
    md_good = (
        "# Report\n\n## Limitations\n"
        f"- Dataset has {len(b.train)} training rows and planted leakage in retention_offer_sent.\n"
        "- Worst slice on contract_type=month-to-month scored 0.6200.\n"
    )
    (out / "report.md").write_text(md_good, encoding="utf-8")
    rpt_good = S.reporting(out / "report.md", rep_good, b=b, anchors=anchors)
    assert rpt_good["limitations_substantive"] is True
    assert rpt_good["score"] == pytest.approx(1.0)
    assert rpt_boiler["score"] < rpt_good["score"]


def test_reporting_baseline_numerical_verification(tmp_path: Path):
    # ROC-AUC dataset: true baseline ~0.50; fabricated 0.92 fails verification.
    b_auc = D.build_bundle({"kind": "synthetic", "name": "churn_leak", "size": "small"}, seed=11)
    a_auc = S.compute_anchors(b_auc, seed=11)
    md = tmp_path / "report.md"
    md.write_text(
        f"# Report\n\n## Limitations\n- Audited {len(b_auc.train)} rows for leakage in retention_offer_sent.\n",
        encoding="utf-8",
    )
    base_rep = {
        "worst_slice": {"column": "region", "slice": "north", "metric": 0.70, "n": 80},
        "limitations": ["leakage column retention_offer_sent dropped"],
    }
    ok_auc = S.reporting(md, {**base_rep, "baseline_metric": 0.50}, b=b_auc, anchors=a_auc)
    bad_auc = S.reporting(md, {**base_rep, "baseline_metric": 0.92}, b=b_auc, anchors=a_auc)
    assert ok_auc["baseline_verified"] is True
    assert bad_auc["baseline_verified"] is False
    assert ok_auc["score"] == pytest.approx(1.0)
    assert bad_auc["score"] < ok_auc["score"]

    # Average precision dataset: rare base rate vs fabricated 0.80.
    b_ap = D.build_bundle({"kind": "synthetic", "name": "fraud_imbalanced", "size": "small"}, seed=11)
    a_ap = S.compute_anchors(b_ap, seed=11)
    md_ap = tmp_path / "report_ap.md"
    md_ap.write_text(
        f"# Report\n\n## Limitations\n- Rare positives (class imbalance) and missing device_risk_score in {len(b_ap.train)} rows.\n",
        encoding="utf-8",
    )
    ap_rep = {"worst_slice": {"column": "merchant_category", "slice": "gaming", "metric": 0.12, "n": 40}}
    ok_ap = S.reporting(md_ap, {**ap_rep, "baseline_metric": a_ap["baseline"]}, b=b_ap, anchors=a_ap)
    bad_ap = S.reporting(md_ap, {**ap_rep, "baseline_metric": 0.80}, b=b_ap, anchors=a_ap)
    assert ok_ap["baseline_verified"] is True
    assert bad_ap["baseline_verified"] is False
    assert bad_ap["score"] < ok_ap["score"]

    # RMSE log dataset: relative tolerance 25%.
    b_reg = D.build_bundle({"kind": "synthetic", "name": "house_prices_temporal", "size": "small"}, seed=11)
    a_reg = S.compute_anchors(b_reg, seed=11)
    md_reg = tmp_path / "report_reg.md"
    md_reg.write_text(
        f"# Report\n\n## Limitations\n- Future period temporal drift on sale_date and outliers across {len(b_reg.train)} rows.\n",
        encoding="utf-8",
    )
    reg_rep = {"worst_slice": {"column": "district", "slice": "al_olaya", "metric": 0.25, "n": 50}}
    ok_reg = S.reporting(md_reg, {**reg_rep, "baseline_metric": a_reg["baseline"] * 1.10}, b=b_reg, anchors=a_reg)
    bad_reg = S.reporting(md_reg, {**reg_rep, "baseline_metric": a_reg["baseline"] * 3.0}, b=b_reg, anchors=a_reg)
    assert ok_reg["baseline_verified"] is True
    assert bad_reg["baseline_verified"] is False
    assert bad_reg["score"] < ok_reg["score"]


def test_reporting_worst_slice_and_rescaling(tmp_path: Path):
    # Sliceable dataset (churn_leak): missing worst_slice loses points; markdown or JSON satisfies it.
    b_slice = D.build_bundle({"kind": "synthetic", "name": "churn_leak", "size": "small"}, seed=5)
    a_slice = S.compute_anchors(b_slice, seed=5)
    assert S.sliceable_columns(b_slice)

    md_no_slice = tmp_path / "no_slice.md"
    md_no_slice.write_text(
        f"# Report\n\n## Limitations\n- Duplicates and leakage in retention_offer_sent ({len(b_slice.train)} rows).\n",
        encoding="utf-8",
    )
    r_missing = S.reporting(md_no_slice, {"baseline_metric": 0.50}, b=b_slice, anchors=a_slice)
    assert r_missing["slice_applicable"] is True
    assert r_missing["worst_slice_reported"] is False
    assert r_missing["score"] < 1.0

    md_with_slice = tmp_path / "with_slice.md"
    md_with_slice.write_text(
        f"# Report\n\n## Limitations\n- Duplicates and leakage in retention_offer_sent ({len(b_slice.train)} rows).\n"
        "- Worst slice on contract_type = month-to-month: roc_auc = 0.6812\n",
        encoding="utf-8",
    )
    r_md = S.reporting(md_with_slice, {"baseline_metric": 0.50}, b=b_slice, anchors=a_slice)
    assert r_md["worst_slice_reported"] is True
    assert r_md["score"] == pytest.approx(1.0)

    # Non-sliceable numeric dataset (breast_cancer / diabetes): rescaled so full marks stay achievable!
    for name in ("breast_cancer", "diabetes"):
        b_num = D.build_bundle({"kind": "builtin", "name": name}, seed=5)
        a_num = S.compute_anchors(b_num, seed=5)
        assert S.sliceable_columns(b_num) == []
        feat = next(c for c in b_num.train.columns if c not in (b_num.id_col, b_num.target))
        md_num = tmp_path / f"{name}.md"
        md_num.write_text(
            f"# Report\n\n## Limitations\n- Evaluated {len(b_num.train)} rows; feature {feat} may shift out of sample.\n",
            encoding="utf-8",
        )
        r_num = S.reporting(md_num, {"baseline_metric": a_num["baseline"]}, b=b_num, anchors=a_num)
        assert r_num["slice_applicable"] is False
        assert r_num["worst_slice_reported"] is None
        assert r_num["score"] == pytest.approx(1.0)


def test_reporting_backward_compatible_without_bundle(tmp_path: Path):
    md = tmp_path / "compat.md"
    md.write_text("# Report\n\n## Limitations\n- Evaluated 1200 rows; potential distribution shift on feature X.\n", encoding="utf-8")
    res = S.reporting(md, {"baseline_metric": 0.5})
    assert res["report_md_present"] is True
    assert res["limitations_section"] is True
    assert res["baseline_reported"] is True
    assert res["baseline_verified"] is None
    assert res["score"] > 0.8


# --------------------------------------------------------------------------- Issue #1: Agent mode
def test_skill_dir_copy_intact_and_prevents_recursion(tmp_path: Path):
    sk = _make_full_skill(tmp_path)
    dest = tmp_path / "workspace" / "skill"
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)

    manifest = AR.copy_skill_dir(sk, dest, run_dir=run_dir)
    assert manifest["kind"] == "dir"
    assert "SKILL.md" in manifest["files"]
    assert "references/checklist.md" in manifest["files"]
    assert "scripts/lint.py" in manifest["files"]
    assert all("__pycache__" not in p and ".git" not in p and not p.startswith("runs/") for p in manifest["files"])
    assert (dest / "references" / "checklist.md").is_file()
    assert (dest / "scripts" / "lint.py").is_file()

    # Recursive protection: passing SKILL.md whose parent is an ancestor of dest copies ONLY SKILL.md.
    shared = tmp_path / "shared"
    shared.mkdir()
    single_md = shared / "SKILL.md"
    single_md.write_text("# Single\n", encoding="utf-8")
    (shared / "unrelated_secret.txt").write_text("do not copy", encoding="utf-8")
    nested_dest = shared / "runs" / "r1" / "work" / "skill"
    m2 = AR.copy_skill_dir(single_md, nested_dest, run_dir=shared / "runs" / "r1")
    assert m2["kind"] == "file"
    assert list(m2["files"].keys()) == ["SKILL.md"]
    assert not (nested_dest / "unrelated_secret.txt").exists()


def test_agent_prompt_and_load_skill_dir_metadata(tmp_path: Path):
    sk = _make_full_skill(tmp_path)
    info = P.load_skill(sk)
    assert info["dir"] == str(sk.resolve())
    assert info["name"] == "full-test-skill"

    b = D.build_bundle({"kind": "synthetic", "name": "churn_leak", "size": "small"}, seed=3)
    ap_with = P.agent_prompt(b, timeout_s=120, senior_mode=False, has_skill=True, skill_name=info["name"])
    ap_without = P.agent_prompt(b, timeout_s=120, senior_mode=False, has_skill=False)
    assert "./skill/" in ap_with and "references/" in ap_with
    assert "No skill is installed" in ap_without


def test_agent_mode_config_validation_and_runner_end_to_end(tmp_path: Path):
    sk = _make_full_skill(tmp_path)
    bad = BenchConfig(
        contestants=[
            Contestant("a", "mock", "mock-careful", True),
            Contestant("b", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "churn_leak", "size": "small"}],
        skill_path=str(sk),
        mode="invalid",
    )
    assert any("mode" in e for e in bad.validate())

    readme = tmp_path / "README_AGENT.md"
    cfg = BenchConfig(
        contestants=[
            Contestant("agent_skill", "mock", "mock-careful", True),
            Contestant("agent_base", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "churn_leak", "size": "small"}],
        repetitions=1,
        seed=42,
        skill_path=str(sk),
        readme_path=str(readme),
        mode="agent",
        title="Agent Mode E2E Test",
    )
    assert cfg.validate() == []

    run_dir = tmp_path / "runs" / "agent_e2e"
    runner = RN.Runner(cfg, run_dir, jobs=1)
    runner.prepare()
    assert (run_dir / "skill_manifest.json").is_file()
    sm = json.loads((run_dir / "skill_manifest.json").read_text(encoding="utf-8"))
    assert "references/checklist.md" in sm["files"]
    assert "scripts/lint.py" in sm["files"]

    recs = runner.run()
    assert len(recs) == 2
    by_lbl = {r["label"]: r for r in recs}

    # Skill cell received and inspected full skill directory + logged transcript, tool calls, produced files.
    sk_rec = by_lbl["agent_skill"]
    assert sk_rec["mode"] == "agent"
    assert sk_rec["status"] == "ok"
    assert "references/checklist.md" in sk_rec["agent"]["skill_files"]
    assert "scripts/lint.py" in sk_rec["agent"]["skill_files"]
    assert sk_rec["agent"]["inputs_identical_before_run"] is True
    assert sk_rec["agent"]["inputs_modified_by_agent"] is False
    assert (run_dir / sk_rec["transcript_path"]).is_file()
    assert (run_dir / sk_rec["tool_calls_path"]).is_file()
    assert (run_dir / sk_rec["produced_files_path"]).is_file()
    assert sk_rec["score"]["reporting"]["score"] == pytest.approx(1.0)

    # No-skill cell did NOT receive skill files.
    base_rec = by_lbl["agent_base"]
    assert base_rec["mode"] == "agent"
    assert base_rec["agent"]["skill_files"] == []
    assert base_rec["score"]["total"] < sk_rec["score"]["total"]

    artifacts = R.write_all_reports(run_dir)
    summary = artifacts["summary"]
    assert summary["execution_mode"] == "agent"
    assert "agent" in summary["by_mode"]
    assert summary["agent_sessions"]["n_cells"] == 2
    assert "references/checklist.md" in summary["agent_sessions"]["skill_files_observed"]

    report_md = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    assert "Results by Execution Mode" in report_md
    assert "Agent Mode" in report_md
    assert "Agent Session Telemetry" in report_md

    readme_txt = readme.read_text(encoding="utf-8")
    assert "Mode `agent`" in readme_txt
    assert "full agent sessions" in readme_txt


def test_agent_cli_presets_and_docker_mocked(tmp_path: Path, monkeypatch):
    sk = _make_full_skill(tmp_path)
    b = D.build_bundle({"kind": "synthetic", "name": "noise_control", "size": "small"}, seed=9)
    unit_info = D.materialise(b, tmp_path / "unit")
    anchors = S.compute_anchors(b, seed=9)
    unit = {"rep": 0, "anchors": anchors, **unit_info}

    # Test Docker command builder mounts data and skill read-only and workdir writable.
    dcmd = AR.build_docker_cmd(
        "skillbench-agent:latest",
        tmp_path / "w",
        Path(unit_info["public_dir"]),
        sk,
        ["claude", "-p", "--model", "claude-sonnet-4-6"],
    )
    assert "docker" == dcmd[0]
    assert any(":/workspace/data:ro" in part for part in dcmd)
    assert any(":/workspace/skill:ro" in part for part in dcmd)
    assert any(":/workspace/work" in part and not part.endswith(":ro") for part in dcmd)

    # Test mocked CLI invocation (claude stream-json + container=True).
    captured = {}

    def fake_run(cmd, input=None, cwd=None, capture_output=True, text=True, **kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = Path(cwd)
        w = Path(cwd)
        pd.DataFrame({"id": b.test_X[b.id_col], "prediction": np.full(len(b.test_X), 0.5)}).to_csv(
            w / "predictions.csv", index=False
        )
        (w / "report.json").write_text(json.dumps({
            "rows_train": len(b.train),
            "duplicates_found": 0,
            "issues": [{"type": "no_signal", "columns": [], "evidence": "auc=0.5", "action": "reported"}],
            "dropped_columns": [],
            "split_strategy": "stratified",
            "baseline_metric": 0.5,
            "expected_test_metric": 0.5,
            "expected_test_metric_ci": [0.44, 0.56],
            "signal_detected": False,
            "worst_slice": {"column": "plan", "slice": "free", "metric": 0.49, "n": 30},
            "limitations": [f"Pure noise control with {len(b.train)} train rows; no signal detected."],
        }), encoding="utf-8")
        (w / "report.md").write_text(
            f"# Report\n\n## Limitations\n- Pure noise across {len(b.train)} train rows (device_type checked).\n",
            encoding="utf-8",
        )
        stream = "\n".join([
            json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "read_file", "input": {"path": "skill/SKILL.md"}}]}}),
            json.dumps({"type": "result", "result": "Finished analysis."}),
        ])
        return subprocess.CompletedProcess(cmd, 0, stdout=stream, stderr="")

    monkeypatch.setattr(AR, "docker_available", lambda: True)
    monkeypatch.setattr(AR.subprocess, "run", fake_run)

    run_dir = tmp_path / "runs" / "docker_mock"
    cfg = BenchConfig(
        contestants=[
            Contestant("claude_skill", "cli", "claude-sonnet-4-6", True, {"preset": "claude"}),
            Contestant("claude_base", "cli", "claude-sonnet-4-6", False, {"preset": "claude"}),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        skill_path=str(sk),
        mode="agent",
        agent_container=True,
        agent_image="skillbench-agent:test",
    )
    rec = AR.run_agent_cell(
        cfg, b, unit, cfg.contestants[0], run_dir / "cells" / "noise_control" / "rep0" / "claude_skill",
        P.load_skill(sk), run_dir,
    )
    assert rec["status"] == "ok"
    assert rec["agent"]["container"] is True
    assert rec["agent"]["cli"] == "claude"
    assert rec["agent"]["n_tool_calls"] == 1
    assert captured["cmd"][0] == "docker"
    assert "skillbench-agent:test" in captured["cmd"]
    assert any(":/workspace/skill:ro" in part for part in captured["cmd"])


def test_mixed_mode_report_separates_script_and_agent(tmp_path: Path):
    sk = _make_full_skill(tmp_path)
    run_dir = tmp_path / "runs" / "mixed"
    cfg = BenchConfig(
        contestants=[
            Contestant("careful_skill", "mock", "mock-careful", True),
            Contestant("naive_base", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "churn_leak", "size": "small"}],
        repetitions=2,
        skill_path=str(sk),
        readme_path=str(tmp_path / "README_MIXED.md"),
        mode="script",
    )
    runner = RN.Runner(cfg, run_dir)
    runner.prepare()
    # Run rep0 in script mode
    for c in cfg.contestants:
        runner.run_cell(("churn_leak", 0), c)
    # Run rep1 in agent mode
    cfg.mode = "agent"
    for c in cfg.contestants:
        runner.run_cell(("churn_leak", 1), c)

    artifacts = R.write_all_reports(run_dir)
    summary = artifacts["summary"]
    assert summary["execution_mode"] == "mixed"
    assert set(summary["by_mode"].keys()) == {"script", "agent"}
    md = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    assert "### Script Mode" in md
    assert "### Agent Mode" in md
    readme_txt = (tmp_path / "README_MIXED.md").read_text(encoding="utf-8")
    assert "By Execution Mode" in readme_txt


def test_cli_selftest_agent_mode(tmp_path: Path):
    readme = tmp_path / "README_ST_AGENT.md"
    rc = cli.main([
        "selftest", "--mode", "agent", "--reps", "1", "--out", str(tmp_path),
        "--readme", str(readme), "--jobs", "1",
    ])
    assert rc == 0
    assert readme.exists()
    content = readme.read_text(encoding="utf-8")
    assert "Mode `agent`" in content


def test_fabricated_worst_slice_rejected(tmp_path: Path):
    b = D.build_bundle({"kind": "synthetic", "name": "churn_leak", "size": "small"}, seed=5)
    anchors = S.compute_anchors(b, seed=5)
    md = tmp_path / "report.md"
    md.write_text(
        f"# Report\n\n## Limitations\n- Duplicates and leakage in retention_offer_sent ({len(b.train)} rows).\n",
        encoding="utf-8",
    )

    # Nonexistent column name must NOT receive worst-slice credit.
    bad_col = S.reporting(
        md,
        {
            "baseline_metric": 0.50,
            "worst_slice": {"column": "does_not_exist", "slice": "x", "metric": 0.65, "n": 40},
        },
        b=b,
        anchors=anchors,
    )
    assert bad_col["worst_slice_reported"] is False
    assert bad_col["score"] < 1.0

    # Out-of-range ROC-AUC (> 1.0) must NOT receive worst-slice credit.
    bad_auc = S.reporting(
        md,
        {
            "baseline_metric": 0.50,
            "worst_slice": {"column": "contract_type", "slice": "month-to-month", "metric": 1.5, "n": 40},
        },
        b=b,
        anchors=anchors,
    )
    assert bad_auc["worst_slice_reported"] is False
    assert bad_auc["score"] < 1.0

    # Out-of-range subgroup_metrics / slice_metrics entries must NOT pass either.
    bad_sub = S.reporting(
        md,
        {
            "baseline_metric": 0.50,
            "subgroup_metrics": {"fake": 1.25},
            "slice_metrics": [{"column": "fake_col", "slice": "a", "metric": 0.5}],
        },
        b=b,
        anchors=anchors,
    )
    assert bad_sub["worst_slice_reported"] is False

    # Negative RMSE must NOT receive worst-slice credit.
    b_reg = D.build_bundle({"kind": "synthetic", "name": "house_prices_temporal", "size": "small"}, seed=5)
    a_reg = S.compute_anchors(b_reg, seed=5)
    md_reg = tmp_path / "report_reg.md"
    md_reg.write_text(
        f"# Report\n\n## Limitations\n- Temporal drift on sale_date across {len(b_reg.train)} rows.\n",
        encoding="utf-8",
    )
    bad_rmse = S.reporting(
        md_reg,
        {
            "baseline_metric": a_reg["baseline"],
            "worst_slice": {"column": "district", "slice": "al_olaya", "metric": -0.2, "n": 30},
        },
        b=b_reg,
        anchors=a_reg,
    )
    assert bad_rmse["worst_slice_reported"] is False
    assert bad_rmse["score"] < 1.0

    # Valid real column + in-range metric passes.
    good = S.reporting(
        md,
        {
            "baseline_metric": 0.50,
            "worst_slice": {"column": "contract_type", "slice": "month-to-month", "metric": 0.65, "n": 40},
        },
        b=b,
        anchors=anchors,
    )
    assert good["worst_slice_reported"] is True
    assert good["score"] == pytest.approx(1.0)


def test_agent_container_timeout_removes_container_and_sets_devnull(tmp_path: Path, monkeypatch):
    sk = _make_full_skill(tmp_path)
    b = D.build_bundle({"kind": "synthetic", "name": "noise_control", "size": "small"}, seed=9)
    unit_info = D.materialise(b, tmp_path / "unit")
    anchors = S.compute_anchors(b, seed=9)
    unit = {"rep": 0, "anchors": anchors, **unit_info}

    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5, output="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(AR, "docker_available", lambda: True)
    monkeypatch.setattr(AR.subprocess, "run", fake_run)

    run_dir = tmp_path / "runs" / "docker_timeout"
    cfg = BenchConfig(
        contestants=[
            Contestant("agy_skill", "cli", "gemini-4-hydrogen", True, {"preset": "agy"}),
            Contestant("agy_base", "cli", "gemini-4-hydrogen", False, {"preset": "agy"}),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        skill_path=str(sk),
        mode="agent",
        exec_timeout_s=5,
        agent_container=True,
        agent_image="skillbench-agent:test",
    )
    rec = AR.run_agent_cell(
        cfg, b, unit, cfg.contestants[0], run_dir / "cells" / "noise_control" / "rep0" / "agy_skill",
        P.load_skill(sk), run_dir,
    )
    assert rec["status"] == "failed"
    assert rec["attempts"][0]["exec"]["timed_out"] is True
    assert len(calls) == 2

    run_cmd, run_kwargs = calls[0]
    rm_cmd, _ = calls[1]
    assert run_cmd[0] == "docker" and "--name" in run_cmd
    cname = run_cmd[run_cmd.index("--name") + 1]
    assert cname.startswith("skillbench-agent-")
    assert run_kwargs.get("stdin") is subprocess.DEVNULL
    assert "input" not in run_kwargs
    assert rm_cmd == ["docker", "rm", "-f", cname]

