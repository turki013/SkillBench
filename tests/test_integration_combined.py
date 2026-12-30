"""Cross-feature integration test verifying issues #1, #2, #3, #4, and #5 together."""
from __future__ import annotations

import json
from pathlib import Path

from skillbench import report as R
from skillbench import runner as RN
from skillbench.config import DEFAULT_RESULTS_PATH, BenchConfig, Contestant


def _make_skill_dir(root: Path) -> Path:
    sk = root / "combined_skill"
    (sk / "references").mkdir(parents=True, exist_ok=True)
    (sk / "SKILL.md").write_text(
        "---\nname: combined-test-skill\n---\n# Combined Skill\nAudit leakage, duplicates, groups, and worst slice.\n",
        encoding="utf-8",
    )
    (sk / "references" / "checklist.md").write_text(
        "# Checklist\nVerify baseline numerically and report dataset-specific limitations.\n",
        encoding="utf-8",
    )
    return sk


def test_agent_mode_default_output_and_telemetry_combined(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    readme_sentinel = b"# My Project\r\nDo not modify this file.\r\n"
    readme = tmp_path / "README.md"
    readme.write_bytes(readme_sentinel)

    sk = _make_skill_dir(tmp_path)
    cfg = BenchConfig(
        contestants=[
            Contestant("careful_skill", "mock", "mock-careful", True),
            Contestant("naive_base", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        repetitions=1,
        seed=42,
        skill_path=str(sk),
        mode="agent",
        lang="en",
        title="Combined Integration Test",
    )

    # #3 default output path & #4 default sandbox fields & #1 mode field
    assert cfg.readme_path == DEFAULT_RESULTS_PATH == "BENCHMARK_RESULTS.md"
    assert cfg.sandbox == "none"
    assert cfg.mode == "agent"
    assert cfg.validate() == []

    run_dir = tmp_path / "runs" / "combined_agent"
    runner = RN.Runner(cfg, run_dir)
    runner.prepare()
    recs = runner.run()
    assert len(recs) == 2

    # #1 + #5: agent-mode cell.json records both wall_time_s and telemetry
    for rec in recs:
        assert rec["mode"] == "agent"
        assert "wall_time_s" in rec and rec["wall_time_s"] >= 0.0
        assert "telemetry" in rec
        assert rec["telemetry"]["wall_time_s"] == rec["wall_time_s"]
        cell_file = run_dir / "cells" / rec["dataset"] / f"rep{rec['rep']}" / rec["label"] / "cell.json"
        persisted = json.loads(cell_file.read_text(encoding="utf-8"))
        assert persisted["wall_time_s"] == rec["wall_time_s"]
        assert persisted["telemetry"] == rec["telemetry"]

    artifacts = R.write_all_reports(run_dir)

    # #3: existing README.md is untouched byte-for-byte; BENCHMARK_RESULTS.md is written
    assert readme.read_bytes() == readme_sentinel
    results_md = tmp_path / DEFAULT_RESULTS_PATH
    assert results_md.is_file()
    assert Path(artifacts["readme"]).resolve() == results_md.resolve()

    # #1 + #5: summary.json includes execution_mode, mode metadata, telemetry, and tradeoff
    summary = json.loads(Path(artifacts["summary_json"]).read_text(encoding="utf-8"))
    assert summary["execution_mode"] == "agent"
    assert "agent" in summary["by_mode"]
    assert summary["agent_sessions"] is not None
    assert summary["agent_sessions"]["n_cells"] == 2

    for c in summary["contestants"]:
        assert {"modes", "n_agent_cells", "tokens", "time", "attempts", "cost", "efficiency"}.issubset(c.keys())
        assert "avg_attempts" in c and "avg_latency_s" in c
        assert c["modes"] == ["agent"]
        assert c["n_agent_cells"] == 1
        assert c["time"]["total_wall_s"] is not None

    assert "tradeoff" in summary["paired"][0]
    assert "tradeoff" in summary["by_mode"]["agent"]["paired"][0]

    # #1 + #5: report.md ordering and sections
    report_md = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    idx_overview = report_md.index("## Contestants Overview")
    idx_cost = report_md.index("## Cost, Tokens & Latency (Score vs Cost)")
    idx_paired = report_md.index("## Paired Comparison")
    assert idx_overview < idx_cost < idx_paired
    assert "### Agent Mode" in report_md
    assert "## Agent Session Telemetry" in report_md

    # #1 + #5: BENCHMARK_RESULTS.md block includes agent mode provenance and compact telemetry table
    results_txt = results_md.read_text(encoding="utf-8")
    assert "Mode `agent`" in results_txt
    assert "### Cost, Tokens & Latency" in results_txt
