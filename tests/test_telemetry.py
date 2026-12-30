"""Tests for token normalization, cost estimation, telemetry aggregation, and reporting."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillbench import report as R
from skillbench import runner as RN
from skillbench import telemetry as T
from skillbench.config import BenchConfig, Contestant


def _make_skill(tmp_path: Path) -> Path:
    sk = tmp_path / "SKILL.md"
    sk.write_text("# Test Skill\nAlways split before fitting.\n", encoding="utf-8")
    return sk


class TestNormalizeUsage:
    def test_openai_full(self):
        out = T.normalize_usage({"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500})
        assert out == {"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500}

    def test_openai_missing_total(self):
        out = T.normalize_usage({"prompt_tokens": 400, "completion_tokens": 150})
        assert out == {"input_tokens": 400, "output_tokens": 150, "total_tokens": 550}

    def test_anthropic(self):
        out = T.normalize_usage({"input_tokens": 800, "output_tokens": 250})
        assert out == {"input_tokens": 800, "output_tokens": 250, "total_tokens": 1050}

    def test_gemini_includes_thoughts_in_output_and_total(self):
        out = T.normalize_usage({
            "promptTokenCount": 1000,
            "candidatesTokenCount": 200,
            "thoughtsTokenCount": 500,
            "totalTokenCount": 1700,
        })
        assert out == {"input_tokens": 1000, "output_tokens": 700, "total_tokens": 1700}

    def test_gemini_without_prompt_tokens(self):
        out = T.normalize_usage({"candidatesTokenCount": 20, "thoughtsTokenCount": 5000})
        assert out == {"input_tokens": None, "output_tokens": 5020, "total_tokens": None}

    def test_ollama_raw_and_mapped(self):
        assert T.normalize_usage({"prompt_eval_count": 300, "eval_count": 100}) == {
            "input_tokens": 300,
            "output_tokens": 100,
            "total_tokens": 400,
        }
        assert T.normalize_usage({"prompt_tokens": 300, "completion_tokens": None}) == {
            "input_tokens": 300,
            "output_tokens": None,
            "total_tokens": None,
        }

    def test_empty_cli_and_none(self):
        expected = {"input_tokens": None, "output_tokens": None, "total_tokens": None}
        assert T.normalize_usage(None) == expected
        assert T.normalize_usage({}) == expected
        assert T.normalize_usage({"foo": "bar"}) == expected


class TestCostEstimation:
    def test_known_models_and_prefix_matching(self):
        # gpt-4o: $2.50 / $10.00 per 1M
        cost = T.estimate_cost_usd("openai", "gpt-4o-2024-08-06", 1_000_000, 1_000_000)
        assert cost == pytest.approx(12.50)

        # gpt-4o-mini must match gpt-4o-mini ($0.15 / $0.60), NOT gpt-4o
        cost_mini = T.estimate_cost_usd("openai", "gpt-4o-mini-2024-07-18", 1_000_000, 1_000_000)
        assert cost_mini == pytest.approx(0.75)

        # Provider-prefixed model name (e.g. OpenRouter style)
        cost_pref = T.estimate_cost_usd("openai", "anthropic/claude-sonnet-4-20250514", 500_000, 100_000)
        assert cost_pref == pytest.approx(0.5 * 3.00 + 0.1 * 15.00)

        # Gemini
        cost_gem = T.estimate_cost_usd("gemini", "gemini-2.5-flash", 200_000, 100_000)
        assert cost_gem == pytest.approx(0.2 * 0.30 + 0.1 * 2.50)

    def test_prefix_boundary_prevents_false_match(self):
        assert T.lookup_pricing("openai", "gpt-4other") is None
        assert T.estimate_cost_usd("openai", "gpt-4other", 10_000, 5_000) is None

    def test_custom_pricing_override(self):
        opts = {"pricing": {"input_per_1m": 4.0, "output_per_1m": 20.0}}
        cost = T.estimate_cost_usd("openai", "custom-model-x", 250_000, 100_000, options=opts)
        assert cost == pytest.approx(1.0 + 2.0)

    def test_local_providers_zero_when_tokens_known_none_when_unknown(self):
        assert T.estimate_cost_usd("ollama", "llama3.1:8b", 1000, 500) == 0.0
        assert T.estimate_cost_usd("mock", "mock-careful", 100, 50) == 0.0
        assert T.estimate_cost_usd("ollama", "llama3.1:8b", None, None) is None
        assert T.estimate_cost_usd("mock", "mock-careful", None, None) is None

    def test_unknown_model_or_tokens_returns_none(self):
        assert T.estimate_cost_usd("cli", "mystery-llm", 1000, 1000) is None
        assert T.estimate_cost_usd("openai", "gpt-4o", None, 1000) is None
        assert T.estimate_cost_usd("openai", "gpt-4o", 1000, None) is None


class TestCellTelemetryAndAggregation:
    def test_legacy_cell_fallback_wall_time(self):
        rec = {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "n_attempts": 2,
            "attempts": [
                {"attempt": 1, "latency_s": 1.2, "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
                 "exec": {"duration_s": 0.8}},
                {"attempt": 2, "latency_s": 1.5, "usage": {"prompt_tokens": 1500, "completion_tokens": 300},
                 "exec": {"duration_s": 1.0}},
            ],
        }
        tel = T.extract_cell_telemetry(rec)
        assert tel["tokens_in"] == 2500
        assert tel["tokens_out"] == 500
        assert tel["tokens_total"] == 3000
        assert tel["llm_latency_s"] == pytest.approx(2.7)
        assert tel["exec_duration_s"] == pytest.approx(1.8)
        assert tel["wall_time_s"] == pytest.approx(4.5)
        assert tel["attempts"] == 2
        assert tel["repair_attempts"] == 1
        # (2500 * 0.15 + 500 * 0.60) / 1e6 = 0.000675
        assert tel["estimated_cost_usd"] == pytest.approx(0.000675)

    def test_stored_wall_time_preferred_over_sum(self):
        rec = {
            "provider": "anthropic",
            "model": "claude-sonnet-4-6",
            "n_attempts": 1,
            "wall_time_s": 9.876,
            "attempts": [
                {"attempt": 1, "latency_s": 2.0, "usage": {"input_tokens": 1000, "output_tokens": 500},
                 "exec": {"duration_s": 1.0}},
            ],
        }
        tel = T.extract_cell_telemetry(rec)
        assert tel["wall_time_s"] == pytest.approx(9.876)
        assert tel["repair_attempts"] == 0

    def test_aggregate_and_tradeoff(self):
        a_recs = [
            {
                "provider": "openai",
                "model": "gpt-4o",
                "n_attempts": 2,
                "wall_time_s": 15.0,
                "attempts": [
                    {"latency_s": 5.0, "usage": {"prompt_tokens": 3000, "completion_tokens": 500}, "exec": {"duration_s": 2.0}},
                    {"latency_s": 6.0, "usage": {"prompt_tokens": 1000, "completion_tokens": 500}, "exec": {"duration_s": 2.0}},
                ],
            }
        ]
        b_recs = [
            {
                "provider": "openai",
                "model": "gpt-4o",
                "n_attempts": 1,
                "wall_time_s": 5.0,
                "attempts": [
                    {"latency_s": 3.0, "usage": {"prompt_tokens": 800, "completion_tokens": 200}, "exec": {"duration_s": 2.0}},
                ],
            }
        ]
        agg_a = T.aggregate_contestant_telemetry(a_recs, total_score_mean=0.80)
        assert agg_a["tokens"]["in"] == 4000
        assert agg_a["tokens"]["out"] == 1000
        assert agg_a["tokens"]["total"] == 5000
        assert agg_a["time"]["total_wall_s"] == pytest.approx(15.0)
        assert agg_a["attempts"] == {"total": 2, "avg": 2.0, "repair_total": 1, "avg_repair": 1.0}
        assert agg_a["cost"]["pricing_known"] is True
        assert agg_a["efficiency"]["score_per_1k_tokens"] == pytest.approx(0.16)

        tr = T.compute_paired_tradeoff(0.02, a_recs, b_recs)
        assert tr["score_diff"] == pytest.approx(0.02)
        assert tr["token_ratio"] == pytest.approx(5.0)
        assert tr["time_ratio"] == pytest.approx(3.0)
        assert tr["repair_attempt_diff"] == 1
        assert tr["cost_diff_usd"] is not None and tr["cost_diff_usd"] > 0


def test_end_to_end_runner_records_telemetry_and_report(tmp_path: Path):
    sk = _make_skill(tmp_path)
    readme = tmp_path / "README.md"
    cfg = BenchConfig(
        contestants=[
            Contestant("skill_c", "mock", "mock-careful-broken", True),
            Contestant("base_c", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        repetitions=1,
        seed=7,
        skill_path=str(sk),
        readme_path=str(readme),
        lang="en",
        title="Telemetry E2E",
    )
    run_dir = tmp_path / "run_e2e"
    runner = RN.Runner(cfg, run_dir)
    runner.prepare()
    recs = runner.run()
    assert len(recs) == 2

    for r in recs:
        assert "wall_time_s" in r and r["wall_time_s"] >= 0.0
        assert "telemetry" in r
        assert r["telemetry"]["wall_time_s"] == r["wall_time_s"]

    skill_rec = next(r for r in recs if r["label"] == "skill_c")
    assert skill_rec["telemetry"]["attempts"] == 2
    assert skill_rec["telemetry"]["repair_attempts"] == 1

    artifacts = R.write_all_reports(run_dir)
    summary = json.loads(Path(artifacts["summary_json"]).read_text(encoding="utf-8"))
    for c in summary["contestants"]:
        assert {"tokens", "time", "attempts", "cost", "efficiency"}.issubset(c.keys())
        assert "avg_attempts" in c and "avg_latency_s" in c
        assert c["time"]["total_wall_s"] is not None
    assert "tradeoff" in summary["paired"][0]

    report_md = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    idx_overview = report_md.index("## Contestants Overview")
    idx_cost = report_md.index("## Cost, Tokens & Latency (Score vs Cost)")
    idx_paired = report_md.index("## Paired Comparison")
    assert idx_overview < idx_cost < idx_paired
    assert "Tradeoff (skill_c vs base_c):" in report_md

    readme_txt = readme.read_text(encoding="utf-8")
    assert "### Cost, Tokens & Latency" in readme_txt


def test_report_renders_paid_provider_costs_and_ratios(tmp_path: Path):
    run_dir = tmp_path / "run_paid"
    (run_dir / "data" / "ds1" / "rep0").mkdir(parents=True)
    cfg = BenchConfig(
        contestants=[
            Contestant("gpt_skill", "openai", "gpt-4o", True),
            Contestant("gpt_base", "openai", "gpt-4o", False),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        repetitions=1,
        seed=1,
        skill_path="",
        readme_path=str(tmp_path / "README.md"),
        lang="en",
        title="Paid Telemetry",
    )
    cfg.save(run_dir / "config.json")
    (run_dir / "data" / "ds1" / "rep0" / "unit.json").write_text(json.dumps({
        "dataset": "ds1", "title": "DS1", "rep": 0, "seed": 1, "source": "synthetic",
        "spec": {}, "task_type": "binary", "metric": "roc_auc", "target": "y",
        "n_train": 100, "n_test": 50, "truth": {"issues": []},
        "anchors": {"baseline": 0.5, "reference": 0.8},
        "public_sha256": {"train.csv": "abc123"},
    }), encoding="utf-8")

    def _write_cell(label: str, total: float, wall_s: float, ptok: int, ctok: int, n_att: int):
        cdir = run_dir / "cells" / "ds1" / "rep0" / label
        cdir.mkdir(parents=True)
        (cdir / "cell.json").write_text(json.dumps({
            "dataset": "ds1", "rep": 0, "label": label, "provider": "openai", "model": "gpt-4o",
            "use_skill": label == "gpt_skill", "status": "ok", "n_attempts": n_att,
            "wall_time_s": wall_s,
            "attempts": [{"attempt": 1, "latency_s": wall_s * 0.8,
                          "usage": {"prompt_tokens": ptok, "completion_tokens": ctok},
                          "exec": {"duration_s": wall_s * 0.2}}],
            "score": {"total": total, "valid_predictions": True, "metric_value": 0.75,
                      "components": {"performance": total, "traps": total, "calibration": total, "reporting": total}},
        }), encoding="utf-8")

    _write_cell("gpt_skill", 0.82, 15.0, 4000, 1000, 2)
    _write_cell("gpt_base", 0.80, 5.0, 800, 200, 1)

    artifacts = R.write_all_reports(run_dir)
    summary = artifacts["summary"]
    cs = {c["label"]: c for c in summary["contestants"]}
    assert cs["gpt_skill"]["tokens"]["total"] == 5000
    assert cs["gpt_skill"]["cost"]["pricing_known"] is True
    assert cs["gpt_skill"]["cost"]["total_usd"] == pytest.approx(0.02)
    assert cs["gpt_base"]["cost"]["total_usd"] == pytest.approx(0.004)
    assert cs["gpt_skill"]["attempts"]["repair_total"] == 1
    assert cs["gpt_base"]["attempts"]["repair_total"] == 0

    tr = summary["paired"][0]["tradeoff"]
    assert tr["token_ratio"] == pytest.approx(5.0)
    assert tr["time_ratio"] == pytest.approx(3.0)
    assert tr["cost_ratio"] == pytest.approx(5.0)
    assert tr["score_diff"] == pytest.approx(0.02)

    report_md = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    assert "5.00x tokens" in report_md
    assert "3.00x wall time" in report_md
    assert "$0.02" in report_md


def test_report_null_safe_seconds_for_zero_scored_cells(tmp_path: Path):
    run_dir = tmp_path / "run_err"
    (run_dir / "data" / "ds1" / "rep0").mkdir(parents=True)
    readme = tmp_path / "README.md"
    cfg = BenchConfig(
        contestants=[Contestant("err_only", "openai", "gpt-4o", False)],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        repetitions=1,
        seed=1,
        skill_path="",
        readme_path=str(readme),
        lang="en",
        title="All Error Run",
    )
    cfg.save(run_dir / "config.json")
    (run_dir / "data" / "ds1" / "rep0" / "unit.json").write_text(json.dumps({
        "dataset": "ds1", "title": "DS1", "rep": 0, "seed": 1, "source": "synthetic",
        "spec": {}, "task_type": "binary", "metric": "roc_auc", "target": "y",
        "n_train": 100, "n_test": 50, "truth": {"issues": []},
        "anchors": {"baseline": 0.5, "reference": 0.8},
        "public_sha256": {"train.csv": "abc123"},
    }), encoding="utf-8")
    cdir = run_dir / "cells" / "ds1" / "rep0" / "err_only"
    cdir.mkdir(parents=True)
    (cdir / "cell.json").write_text(json.dumps({
        "dataset": "ds1", "rep": 0, "label": "err_only", "provider": "openai", "model": "gpt-4o",
        "use_skill": False, "status": "provider_error", "error": "timeout",
        "n_attempts": 1, "attempts": [{"attempt": 1, "error": "provider_error"}], "score": None,
    }), encoding="utf-8")

    artifacts = R.write_all_reports(run_dir)
    report_md = Path(artifacts["report_md"]).read_text(encoding="utf-8")
    readme_txt = readme.read_text(encoding="utf-8")
    assert "-s / -s" not in report_md
    assert "| -s |" not in report_md
    assert "| -s |" not in readme_txt
    assert "| err_only | **-** | - / - | - / - | 0 (0) | - | - | - |" in report_md
    assert "| err_only | **-** | - | - | 0 | - |" in readme_txt

