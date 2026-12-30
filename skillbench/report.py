"""Report aggregation, paired statistics, full Markdown report, and README injection."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import stats as ST
from . import telemetry as T
from .config import BenchConfig, normalize_readme_path

README_START = "<!-- SKILLBENCH:START -->"
README_END = "<!-- SKILLBENCH:END -->"

COMPONENTS = ("performance", "traps", "calibration", "reporting")


def _fmt(v, digits: int = 3, na: str = "-") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return na
    return f"{v:.{digits}f}"


def _fmt_signed(v, digits: int = 3, na: str = "-") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return na
    return f"{v:+.{digits}f}"


def _fmt_ci(lo, hi, digits: int = 3) -> str:
    if lo is None or hi is None:
        return "-"
    return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _fmt_ci_unsigned(lo, hi, digits: int = 3) -> str:
    if lo is None or hi is None:
        return "-"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_int(v, na: str = "-") -> str:
    if v is None:
        return na
    return f"{int(v):,}"


def _fmt_usd(v, na: str = "-") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return na
    if v == 0:
        return "$0.00"
    if abs(v) < 0.01:
        return f"${v:.4f}"
    return f"${v:.2f}"


def _fmt_usd_signed(v, na: str = "-") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return na
    if v == 0:
        return "+$0.00"
    sign = "+" if v > 0 else "-"
    av = abs(v)
    if av < 0.01:
        return f"{sign}${av:.4f}"
    return f"{sign}${av:.2f}"


def _fmt_ratio(v, na: str = "-") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return na
    return f"{v:.2f}x"


def _fmt_sec(v, digits: int = 2, na: str = "-") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return na
    return f"{v:.{digits}f}s"


def _tradeoff_note(p: dict) -> str:
    tr = p.get("tradeoff") or {}
    parts = []
    if tr.get("token_ratio") is not None:
        parts.append(f"{_fmt_ratio(tr['token_ratio'])} tokens")
    if tr.get("time_ratio") is not None:
        parts.append(f"{_fmt_ratio(tr['time_ratio'])} wall time")
    if tr.get("cost_diff_usd") is not None:
        cost_part = f"{_fmt_usd_signed(tr['cost_diff_usd'])} cost"
        if tr.get("cost_ratio") is not None:
            cost_part += f" ({_fmt_ratio(tr['cost_ratio'])})"
        parts.append(cost_part)
    if not parts:
        return "token/cost telemetry n/a"
    return ", ".join(parts)


def _verdict_text(verdict: str, a_label: str, b_label: str, lang: str) -> str:
    if verdict == "a_higher":
        return f"{a_label} > {b_label} (95% CI > 0)" if lang == "en" else f"{a_label} أعلى من {b_label} (فترة الثقة > 0)"
    if verdict == "b_higher":
        return f"{b_label} > {a_label} (95% CI < 0)" if lang == "en" else f"{b_label} أعلى من {a_label} (فترة الثقة < 0)"
    if verdict == "no_data":
        return "insufficient paired data" if lang == "en" else "بيانات مقترنة غير كافية"
    return "no clear difference (CI crosses 0)" if lang == "en" else "لا يوجد فرق واضح (فترة الثقة تعبر الصفر)"


def load_run_artifacts(run_dir: Path) -> tuple[BenchConfig, dict, dict, dict | None]:
    cfg = BenchConfig.load(run_dir / "config.json")
    units: dict[tuple[str, int], dict] = {}
    for uf in sorted((run_dir / "data").glob("*/rep*/unit.json")):
        u = json.loads(uf.read_text(encoding="utf-8"))
        units[(u["dataset"], int(u["rep"]))] = u
    cells: dict[tuple[str, int, str], dict] = {}
    for cf in sorted((run_dir / "cells").glob("*/rep*/*/cell.json")):
        c = json.loads(cf.read_text(encoding="utf-8"))
        cells[(c["dataset"], int(c["rep"]), c["label"])] = c
    skill_meta = None
    snap = run_dir / "skill_snapshot.md"
    if snap.is_file():
        import hashlib
        txt = snap.read_text(encoding="utf-8")
        skill_meta = {"chars": len(txt), "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()}
    manifest_file = run_dir / "skill_manifest.json"
    if manifest_file.is_file():
        try:
            mdata = json.loads(manifest_file.read_text(encoding="utf-8"))
            skill_meta = dict(skill_meta or {})
            skill_meta["kind"] = mdata.get("kind")
            skill_meta["total_files"] = mdata.get("total_files")
            skill_meta["files"] = sorted((mdata.get("files") or {}).keys())
        except (OSError, json.JSONDecodeError):
            pass
    return cfg, units, cells, skill_meta


def _compute_paired_list(
    cfg: BenchConfig,
    unit_keys: list[tuple[str, int]],
    cells: dict[tuple[str, int, str], dict],
    mode_filter: str | None = None,
) -> list[dict]:
    with_skill = [c for c in cfg.contestants if c.use_skill]
    no_skill = [c for c in cfg.contestants if not c.use_skill]
    paired = []
    for a in with_skill:
        for b in no_skill:
            a_tot, b_tot = {}, {}
            a_comp = {comp: {} for comp in COMPONENTS}
            b_comp = {comp: {} for comp in COMPONENTS}
            a_recs, b_recs = [], []
            for ds, rep in unit_keys:
                ra = cells.get((ds, rep, a.label))
                rb = cells.get((ds, rep, b.label))
                if not ra or not rb or ra.get("score") is None or rb.get("score") is None:
                    continue
                if mode_filter is not None:
                    ma = ra.get("mode") or cfg.mode or "script"
                    mb = rb.get("mode") or cfg.mode or "script"
                    if ma != mode_filter or mb != mode_filter:
                        continue
                a_recs.append(ra)
                b_recs.append(rb)
                a_tot.setdefault(ds, []).append(float(ra["score"]["total"]))
                b_tot.setdefault(ds, []).append(float(rb["score"]["total"]))
                for comp in COMPONENTS:
                    va = ra["score"]["components"].get(comp)
                    vb = rb["score"]["components"].get(comp)
                    if va is not None and vb is not None:
                        a_comp[comp].setdefault(ds, []).append(float(va))
                        b_comp[comp].setdefault(ds, []).append(float(vb))
            tot_cmp = ST.paired_comparison(a_tot, b_tot, n_boot=cfg.n_boot, seed=cfg.seed)
            comp_cmp = {
                comp: ST.paired_comparison(a_comp[comp], b_comp[comp], n_boot=cfg.n_boot, seed=cfg.seed)
                for comp in COMPONENTS
            }
            tradeoff = T.compute_paired_tradeoff(
                tot_cmp["mean_diff"],
                a_recs,
                b_recs,
                a_options=a.options,
                b_options=b.options,
            )
            paired.append({
                "a_label": a.label,
                "a_model": a.model,
                "b_label": b.label,
                "b_model": b.model,
                "total": tot_cmp,
                "components": comp_cmp,
                "tradeoff": tradeoff,
            })
    return paired


def summarise_run(run_dir: Path) -> dict:
    cfg, units, cells, skill_meta = load_run_artifacts(run_dir)
    unit_keys = sorted(units.keys(), key=lambda k: (k[0], k[1]))
    datasets_order = list(dict.fromkeys(k[0] for k in unit_keys))

    contestant_summaries = []
    for cont in cfg.contestants:
        total_by_ds: dict[str, list[float]] = {}
        comp_by_ds: dict[str, dict[str, list[float]]] = {c: {} for c in COMPONENTS}
        valid_n = 0
        ok_n = 0
        err_n = 0
        disq_n = 0
        attempts = []
        latencies = []
        scored_recs = []
        modes_seen: list[str] = []
        tool_counts: list[int] = []
        transcript_counts: list[int] = []
        produced_counts: list[int] = []
        for ds, rep in unit_keys:
            rec = cells.get((ds, rep, cont.label))
            if not rec:
                continue
            rmode = rec.get("mode") or cfg.mode or "script"
            if rmode not in modes_seen:
                modes_seen.append(rmode)
            st = rec.get("status")
            if st == "provider_error" or st == "harness_error" or rec.get("score") is None:
                err_n += 1
                continue
            if st == "ok":
                ok_n += 1
            if st == "disqualified":
                disq_n += 1
            sc = rec["score"]
            if sc.get("valid_predictions"):
                valid_n += 1
            total_by_ds.setdefault(ds, []).append(float(sc["total"]))
            for comp in COMPONENTS:
                val = sc.get("components", {}).get(comp)
                if val is not None:
                    comp_by_ds[comp].setdefault(ds, []).append(float(val))
            attempts.append(int(rec.get("n_attempts") or len(rec.get("attempts") or [])))
            cell_lat = sum(float(a.get("latency_s") or 0.0) for a in (rec.get("attempts") or []))
            latencies.append(cell_lat)
            scored_recs.append(rec)
            if isinstance(rec.get("agent"), dict):
                ag = rec["agent"]
                tool_counts.append(int(ag.get("n_tool_calls") or 0))
                transcript_counts.append(int(ag.get("n_transcript_entries") or 0))
                produced_counts.append(len(ag.get("produced_files") or []))

        boot_total = ST.cluster_bootstrap(total_by_ds, n_boot=cfg.n_boot, seed=cfg.seed)
        comp_means = {}
        for comp in COMPONENTS:
            cb = ST.cluster_bootstrap(comp_by_ds[comp], n_boot=cfg.n_boot, seed=cfg.seed)
            comp_means[comp] = cb["mean"]

        tel = T.aggregate_contestant_telemetry(
            scored_recs,
            options=cont.options,
            total_score_mean=boot_total["mean"],
        )

        contestant_summaries.append({
            "label": cont.label,
            "provider": cont.provider,
            "model": cont.model,
            "use_skill": cont.use_skill,
            "modes": modes_seen or [cfg.mode or "script"],
            "n_units_total": len(unit_keys),
            "n_scored": boot_total["n_units"],
            "n_valid_predictions": valid_n,
            "n_ok": ok_n,
            "n_disqualified": disq_n,
            "n_provider_errors": err_n,
            "total_mean": boot_total["mean"],
            "total_ci": [boot_total["lo"], boot_total["hi"]],
            "components_mean": comp_means,
            "avg_attempts": float(np.mean(attempts)) if attempts else None,
            "avg_latency_s": float(np.mean(latencies)) if latencies else None,
            "tokens": tel["tokens"],
            "time": tel["time"],
            "attempts": tel["attempts"],
            "cost": tel["cost"],
            "efficiency": tel["efficiency"],
            "avg_tool_calls": float(np.mean(tool_counts)) if tool_counts else None,
            "avg_transcript_entries": float(np.mean(transcript_counts)) if transcript_counts else None,
            "avg_produced_files": float(np.mean(produced_counts)) if produced_counts else None,
            "n_agent_cells": len(tool_counts),
            "per_dataset_mean": {ds: float(np.mean(v)) for ds, v in total_by_ds.items() if v},
        })

    # Paired comparisons: every (with_skill, without_skill) pair, evaluated ONLY on units where BOTH scored
    paired = _compute_paired_list(cfg, unit_keys, cells, mode_filter=None)

    # Group summaries strictly by execution mode (script vs agent)
    observed_modes = sorted({
        (rec.get("mode") or cfg.mode or "script") for rec in cells.values()
    }) or [cfg.mode or "script"]
    execution_mode = "mixed" if len(observed_modes) > 1 else observed_modes[0]
    by_mode: dict[str, dict] = {}
    for m in observed_modes:
        m_cells = [rec for rec in cells.values() if (rec.get("mode") or cfg.mode or "script") == m]
        m_contestants = []
        for cont in cfg.contestants:
            c_tot_by_ds: dict[str, list[float]] = {}
            c_comp_by_ds: dict[str, dict[str, list[float]]] = {comp: {} for comp in COMPONENTS}
            c_scored = 0
            c_valid = 0
            for ds, rep in unit_keys:
                rec = cells.get((ds, rep, cont.label))
                if not rec or (rec.get("mode") or cfg.mode or "script") != m:
                    continue
                if rec.get("status") in ("provider_error", "harness_error") or rec.get("score") is None:
                    continue
                sc = rec["score"]
                c_scored += 1
                if sc.get("valid_predictions"):
                    c_valid += 1
                c_tot_by_ds.setdefault(ds, []).append(float(sc["total"]))
                for comp in COMPONENTS:
                    val = sc.get("components", {}).get(comp)
                    if val is not None:
                        c_comp_by_ds[comp].setdefault(ds, []).append(float(val))
            if c_scored > 0:
                bt = ST.cluster_bootstrap(c_tot_by_ds, n_boot=cfg.n_boot, seed=cfg.seed)
                cmeans = {
                    comp: ST.cluster_bootstrap(c_comp_by_ds[comp], n_boot=cfg.n_boot, seed=cfg.seed)["mean"]
                    for comp in COMPONENTS
                }
                m_contestants.append({
                    "label": cont.label,
                    "model": cont.model,
                    "use_skill": cont.use_skill,
                    "n_scored": c_scored,
                    "n_valid_predictions": c_valid,
                    "total_mean": bt["mean"],
                    "total_ci": [bt["lo"], bt["hi"]],
                    "components_mean": cmeans,
                })
        by_mode[m] = {
            "n_cells": len(m_cells),
            "n_scored": sum(1 for r in m_cells if r.get("score") is not None),
            "contestants": m_contestants,
            "paired": _compute_paired_list(cfg, unit_keys, cells, mode_filter=m),
        }

    # Agent session telemetry (when any agent-mode cells exist)
    agent_recs = [
        rec for rec in cells.values()
        if (rec.get("mode") or cfg.mode or "script") == "agent" and isinstance(rec.get("agent"), dict)
    ]
    agent_sessions = None
    if agent_recs:
        all_skill_files = sorted({sf for r in agent_recs for sf in (r["agent"].get("skill_files") or [])})
        all_produced = sorted({pf for r in agent_recs for pf in (r["agent"].get("produced_files") or [])})
        agent_sessions = {
            "n_cells": len(agent_recs),
            "container_cells": sum(1 for r in agent_recs if r["agent"].get("container")),
            "avg_transcript_entries": float(np.mean([r["agent"].get("n_transcript_entries", 0) for r in agent_recs])),
            "avg_tool_calls": float(np.mean([r["agent"].get("n_tool_calls", 0) for r in agent_recs])),
            "avg_produced_files": float(np.mean([len(r["agent"].get("produced_files") or []) for r in agent_recs])),
            "skill_files_observed": all_skill_files,
            "produced_files_observed": all_produced,
            "cells": [
                {
                    "dataset": r["dataset"],
                    "rep": r["rep"],
                    "label": r["label"],
                    "use_skill": r.get("use_skill"),
                    "cli": r["agent"].get("cli"),
                    "container": r["agent"].get("container"),
                    "n_skill_files": r["agent"].get("n_skill_files", 0),
                    "n_transcript_entries": r["agent"].get("n_transcript_entries", 0),
                    "n_tool_calls": r["agent"].get("n_tool_calls", 0),
                    "produced_files": r["agent"].get("produced_files") or [],
                    "transcript_path": r.get("transcript_path"),
                    "tool_calls_path": r.get("tool_calls_path"),
                    "produced_files_path": r.get("produced_files_path"),
                }
                for r in sorted(agent_recs, key=lambda x: (x["dataset"], x["rep"], x["label"]))
            ],
        }

    # Per-dataset details
    per_dataset = []
    for ds in datasets_order:
        ds_units = [units[(ds, rep)] for d, rep in unit_keys if d == ds]
        u0 = ds_units[0]
        row = {
            "dataset": ds,
            "title": u0["title"],
            "source": u0["source"],
            "task_type": u0["task_type"],
            "metric": u0["metric"],
            "n_train": u0["n_train"],
            "n_test": u0["n_test"],
            "n_reps": len(ds_units),
            "baseline_mean": float(np.mean([u["anchors"]["baseline"] for u in ds_units])),
            "reference_mean": float(np.mean([u["anchors"]["reference"] for u in ds_units])),
            "truth_issues": u0["truth"].get("issues", []),
            "public_sha256_rep0": u0["public_sha256"],
            "contestants": {},
        }
        for cont in cfg.contestants:
            recs = [cells.get((ds, rep, cont.label)) for d, rep in unit_keys if d == ds]
            scored = [r for r in recs if r and r.get("score") is not None]
            vals = [r["score"]["metric_value"] for r in scored if r["score"].get("metric_value") is not None]
            tots = [r["score"]["total"] for r in scored]
            traps = [r["score"]["components"]["traps"] for r in scored if r["score"]["components"]["traps"] is not None]
            cals = [r["score"]["components"]["calibration"] for r in scored if r["score"]["components"]["calibration"] is not None]
            rpts = [r["score"]["components"]["reporting"] for r in scored if r["score"]["components"]["reporting"] is not None]
            perfs = [r["score"]["components"]["performance"] for r in scored if r["score"]["components"]["performance"] is not None]
            row["contestants"][cont.label] = {
                "n_scored": len(scored),
                "total_mean": float(np.mean(tots)) if tots else None,
                "metric_mean": float(np.mean(vals)) if vals else None,
                "perf_mean": float(np.mean(perfs)) if perfs else None,
                "traps_mean": float(np.mean(traps)) if traps else None,
                "calib_mean": float(np.mean(cals)) if cals else None,
                "report_mean": float(np.mean(rpts)) if rpts else None,
            }
        per_dataset.append(row)

    # Worst-performing slice across all scored contestants and datasets
    worst_slices = []
    for ds_row in per_dataset:
        for lbl, stats in ds_row["contestants"].items():
            if stats["total_mean"] is not None:
                worst_slices.append((stats["total_mean"], ds_row["dataset"], lbl, stats))
    worst_slices.sort(key=lambda x: x[0])

    # Data parity verification: confirm every unit has identical public_sha256 logged
    integrity = {
        "n_units": len(unit_keys),
        "all_units_have_sha256": all(bool(units[k].get("public_sha256")) for k in unit_keys),
        "all_inputs_untouched": all(
            not any(
                att.get("exec", {}).get("inputs_modified_by_script")
                or att.get("exec", {}).get("inputs_modified_by_agent")
                for att in (cells.get((ds, rep, c.label)) or {}).get("attempts", [])
            )
            for ds, rep in unit_keys
            for c in cfg.contestants
        ),
    }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "title": cfg.title,
        "execution_mode": execution_mode,
        "seed": cfg.seed,
        "repetitions": cfg.repetitions,
        "temperature": cfg.temperature,
        "senior_mode": cfg.senior_mode,
        "weights": cfg.weights,
        "skill": skill_meta,
        "integrity": integrity,
        "contestants": contestant_summaries,
        "paired": paired,
        "by_mode": by_mode,
        "agent_sessions": agent_sessions,
        "per_dataset": per_dataset,
        "worst_slice": {
            "dataset": worst_slices[0][1],
            "contestant": worst_slices[0][2],
            "total_mean": worst_slices[0][0],
        } if worst_slices else None,
    }


def build_markdown_report(summary: dict, cfg: BenchConfig, lang: str = "en") -> str:
    ar = lang == "ar"
    lines: list[str] = []
    lines.append(f"# {cfg.title}")
    lines.append("")
    exec_mode = summary.get("execution_mode", cfg.mode or "script")
    lines.append(f"- Generated: `{summary['generated_at']}` | Execution mode: `{exec_mode}` | Seed: `{cfg.seed}` | "
                 f"Repetitions: `{cfg.repetitions}` | Senior mode: `{cfg.senior_mode}`")
    if summary.get("skill"):
        lines.append(f"- Skill snapshot SHA-256: `{summary['skill']['sha256'][:16]}...` ({summary['skill']['chars']} chars)")
    lines.append(f"- Integrity: identical public files per unit (`{summary['integrity']['all_units_have_sha256']}`), "
                 f"no input tampering (`{summary['integrity']['all_inputs_untouched']}`)")
    lines.append("")

    # 1. Summary verdict
    lines.append("## " + ("الخلاصة (Summary)" if ar else "Summary"))
    for p in summary["paired"]:
        t = p["total"]
        vtxt = _verdict_text(t["verdict"], p["a_label"], p["b_label"], lang)
        lines.append(
            f"- **{p['a_label']}** vs **{p['b_label']}**: diff `{_fmt_signed(t['mean_diff'])}` "
            f"(95% CI `{_fmt_ci(t['ci_lo'], t['ci_hi'])}`, n = `{t['n_units']}` units across "
            f"`{t['n_datasets']}` datasets, W/T/L = `{t['wins']}/{t['ties']}/{t['losses']}`, "
            f"Wilcoxon p = `{_fmt(t['wilcoxon_p'], 4)}`) — **{vtxt}**."
        )
    lines.append("")

    # 2. Limitations and worst slices FIRST (anti-hype guardrail)
    lines.append("## " + ("القيود وأسوأ الشرائح (Limitations & Worst Slices)" if ar else "Limitations & Worst Slices"))
    if summary.get("worst_slice"):
        ws = summary["worst_slice"]
        if ar:
            lines.append(f"- **أسوأ شريحة مسجلة:** `{ws['contestant']}` على داتاسيت `{ws['dataset']}` بمتوسط `{ws['total_mean']:.3f}`.")
        else:
            lines.append(f"- **Worst recorded slice:** `{ws['contestant']}` on `{ws['dataset']}` with mean score `{ws['total_mean']:.3f}`.")
    for c in summary["contestants"]:
        if c["n_provider_errors"] > 0 or c["n_disqualified"] > 0 or c["n_valid_predictions"] < c["n_scored"]:
            lines.append(
                f"- `{c['label']}`: valid_predictions `{c['n_valid_predictions']}/{c['n_scored']}`, "
                f"provider_errors `{c['n_provider_errors']}`, disqualified `{c['n_disqualified']}`."
            )
    if ar:
        mode_note = (
            "- هذا التقرير يشمل جلسات وكيل كاملة (`agent` mode) مع مجلد المهارة الكامل وتسجيل المحادثات واستدعاءات الأدوات."
            if exec_mode == "agent"
            else "- التقييم يقيس جودة السكربت الناتج في جولة تنفيذ آلية واحدة (حتى "
            f"`{cfg.max_attempts}` محاولات إصلاح)، ويمكن تشغيل وضع الوكيل الكامل عبر `--mode agent`."
            if exec_mode == "script"
            else "- يضم هذا التقرير خلايا من وضعي `script` و `agent`، وتُعرض نتائجهما منفصلة أدناه."
        )
        lines.extend([
            mode_note,
            "- الداتاسيتات المولدة (synthetic) تفحص فخاخاً محددة مسبقاً (تسرب، تكرار، مجموعات، زمن، انحياز، غياب الإشارة) "
            "وقد لا تمثل كل تعقيدات بيانات الإنتاج.",
            "- إذا كان عدد الداتاسيتات أو التكرارات صغيراً، قد تبقى فترات الثقة واسعة وتعبر الصفر (`لا يوجد فرق واضح`).",
        ])
    else:
        mode_note = (
            "- Evaluates full agent sessions (`agent` mode) with the complete skill directory intact, recording transcripts, tool calls, and produced files."
            if exec_mode == "agent"
            else f"- Evaluates single-script unattended execution (up to `{cfg.max_attempts}` repair attempts), not multi-turn tool use. Use `--mode agent` for full agent sessions."
            if exec_mode == "script"
            else "- Contains both `script` and `agent` mode cells; results are separated by execution mode below."
        )
        lines.extend([
            mode_note,
            "- Synthetic benchmarks target known failure modes (leakage, duplicates, groups, time, imbalance, noise) rather than all real-world nuances.",
            "- Small numbers of datasets or repetitions produce wider cluster-bootstrap intervals.",
        ])
    if any(c["provider"] == "mock" for c in summary["contestants"]):
        lines.append(
            "- **Mock notice:** One or more contestants used the offline `mock` provider, which tests harness mechanics rather than a real LLM."
        )
    lines.append("")

    # 3. Contestant overview
    lines.append("## " + ("نتائج المتنافسين (Contestants Overview)" if ar else "Contestants Overview"))
    lines.append("| Contestant | Model | Skill | Total (95% CI) | Perf | Traps | Calib | Report | Valid | Avg Att | Avg Time (s) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in summary["contestants"]:
        sk = "Yes" if c["use_skill"] else "No"
        ci = _fmt_ci_unsigned(c["total_ci"][0], c["total_ci"][1])
        cm = c["components_mean"]
        lines.append(
            f"| {c['label']} | `{c['model']}` | {sk} | **{_fmt(c['total_mean'])}** {ci} | "
            f"{_fmt(cm['performance'])} | {_fmt(cm['traps'])} | {_fmt(cm['calibration'])} | "
            f"{_fmt(cm['reporting'])} | {c['n_valid_predictions']}/{c['n_scored']} | "
            f"{_fmt(c['avg_attempts'], 1)} | {_fmt(c['avg_latency_s'], 1)} |"
        )
    lines.append("")

    # 3b. Cost, Tokens & Latency (Score vs Cost) — directly adjacent to Contestants Overview
    lines.append("## " + ("التكلفة والتوكنز والزمن (Cost, Tokens & Latency)" if ar else "Cost, Tokens & Latency (Score vs Cost)"))
    lines.append("| Contestant | Total Score | Tokens (In / Out) | Wall Time (Total / Avg) | Attempts (Repair) | Est. Cost (USD) | Score / 1k Tok | Score / $ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in summary["contestants"]:
        tok = c.get("tokens") or {}
        tm = c.get("time") or {}
        att = c.get("attempts") or {}
        cost = c.get("cost") or {}
        eff = c.get("efficiency") or {}
        tok_str = f"{_fmt_int(tok.get('in'))} / {_fmt_int(tok.get('out'))}"
        wall_str = f"{_fmt_sec(tm.get('total_wall_s'), 2)} / {_fmt_sec(tm.get('avg_wall_s'), 2)}"
        att_str = f"{_fmt_int(att.get('total'))} ({_fmt_int(att.get('repair_total'))})"
        cost_str = _fmt_usd(cost.get("total_usd")) if cost.get("pricing_known") else "-"
        lines.append(
            f"| {c['label']} | **{_fmt(c['total_mean'])}** | {tok_str} | {wall_str} | "
            f"{att_str} | {cost_str} | {_fmt(eff.get('score_per_1k_tokens'), 3)} | "
            f"{_fmt(eff.get('score_per_usd'), 2)} |"
        )
    if summary["paired"]:
        lines.append("")
        for p in summary["paired"]:
            tr = p.get("tradeoff") or {}
            lines.append(
                f"- **Tradeoff ({p['a_label']} vs {p['b_label']}):** "
                f"`{_fmt_signed(tr.get('score_diff'))}` score at {_tradeoff_note(p)}."
            )
    lines.append("")

    # 4. Paired comparisons (overall + by component)
    lines.append("## " + ("المقارنة المقترنة (Paired Comparison: Skill vs No Skill)" if ar else "Paired Comparison (Skill vs No Skill)"))
    lines.append("| Pair (A vs B) | Scope | Mean Diff (A-B) | 95% Cluster CI | n (datasets) | W / T / L | Wilcoxon p | Sign p | Verdict |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for p in summary["paired"]:
        t = p["total"]
        lines.append(
            f"| {p['a_label']} vs {p['b_label']} | **TOTAL** | **{_fmt_signed(t['mean_diff'])}** | "
            f"`{_fmt_ci(t['ci_lo'], t['ci_hi'])}` | {t['n_units']} ({t['n_datasets']}) | "
            f"{t['wins']}/{t['ties']}/{t['losses']} | {_fmt(t['wilcoxon_p'], 4)} | {_fmt(t['sign_test_p'], 4)} | "
            f"{_verdict_text(t['verdict'], p['a_label'], p['b_label'], lang)} |"
        )
        for comp in COMPONENTS:
            cc = p["components"][comp]
            if cc["n_units"] == 0:
                continue
            lines.append(
                f"| {p['a_label']} vs {p['b_label']} | {comp} | {_fmt_signed(cc['mean_diff'])} | "
                f"`{_fmt_ci(cc['ci_lo'], cc['ci_hi'])}` | {cc['n_units']} ({cc['n_datasets']}) | "
                f"{cc['wins']}/{cc['ties']}/{cc['losses']} | {_fmt(cc['wilcoxon_p'], 4)} | {_fmt(cc['sign_test_p'], 4)} | "
                f"{_verdict_text(cc['verdict'], p['a_label'], p['b_label'], lang)} |"
            )
    lines.append("")

    # 4b. Results separated by execution mode (script vs agent)
    by_mode = summary.get("by_mode") or {}
    if by_mode:
        lines.append("## " + ("النتائج حسب وضع التنفيذ (Results by Execution Mode)" if ar else "Results by Execution Mode"))
        for m in ("script", "agent"):
            if m not in by_mode:
                continue
            md = by_mode[m]
            heading = "### " + (
                ("وضع السكربت (Script Mode)" if ar else "Script Mode")
                if m == "script"
                else ("وضع الوكيل الكامل (Agent Mode)" if ar else "Agent Mode")
            )
            lines.append(heading)
            lines.append(f"- Cells: `{md['n_cells']}` (scored: `{md['n_scored']}`)")
            if md.get("contestants"):
                lines.append("| Contestant | Skill | Total (95% CI) | Perf | Traps | Calib | Report | Valid |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
                for c in md["contestants"]:
                    cm = c["components_mean"]
                    lines.append(
                        f"| {c['label']} | {'Yes' if c['use_skill'] else 'No'} | "
                        f"**{_fmt(c['total_mean'])}** {_fmt_ci_unsigned(c['total_ci'][0], c['total_ci'][1])} | "
                        f"{_fmt(cm['performance'])} | {_fmt(cm['traps'])} | {_fmt(cm['calibration'])} | "
                        f"{_fmt(cm['reporting'])} | {c['n_valid_predictions']}/{c['n_scored']} |"
                    )
            lines.append("")

    # 4c. Agent session telemetry (transcript, tool calls, skill files, produced files)
    ag_sum = summary.get("agent_sessions")
    if ag_sum:
        lines.append("## " + ("تفاصيل جلسات الوكيل (Agent Session Telemetry)" if ar else "Agent Session Telemetry"))
        lines.append(
            f"- Agent cells: `{ag_sum['n_cells']}` (containerized: `{ag_sum['container_cells']}`) · "
            f"Avg transcript entries: `{_fmt(ag_sum['avg_transcript_entries'], 1)}` · "
            f"Avg tool calls: `{_fmt(ag_sum['avg_tool_calls'], 1)}` · "
            f"Avg produced files: `{_fmt(ag_sum['avg_produced_files'], 1)}`"
        )
        if ag_sum.get("skill_files_observed"):
            lines.append("- Skill files mounted: " + ", ".join(f"`{f}`" for f in ag_sum["skill_files_observed"][:20]))
        lines.append("")
        lines.append("| Dataset | Rep | Contestant | CLI | Container | Skill Files | Transcript | Tool Calls | Produced Files |")
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---|")
        for ac in ag_sum["cells"]:
            pf_str = ", ".join(f"`{p}`" for p in ac["produced_files"][:6]) or "-"
            lines.append(
                f"| `{ac['dataset']}` | {ac['rep']} | {ac['label']} | `{ac['cli']}` | "
                f"{'Yes' if ac['container'] else 'No'} | {ac['n_skill_files']} | "
                f"{ac['n_transcript_entries']} | {ac['n_tool_calls']} | {pf_str} |"
            )
        lines.append("")

    # 5. Per-dataset breakdown + data parity
    lines.append("## " + ("النتائج حسب الداتاسيت (Per-Dataset Breakdown)" if ar else "Per-Dataset Breakdown"))
    header = "| Dataset | Metric | Rows (Tr/Te) | Planted Traps | Baseline | Reference | " + " | ".join(
        f"{c['label']} (Total / Metric)" for c in summary["contestants"]
    ) + " | Public `train.csv` SHA-256 |"
    sep = "|---|---|---:|---|---:|---:|" + "|".join("---:" for _ in summary["contestants"]) + "|---|"
    lines.append(header)
    lines.append(sep)
    for ds in summary["per_dataset"]:
        traps = ", ".join(ds["truth_issues"]) or "-"
        cells_str = []
        for c in summary["contestants"]:
            st = ds["contestants"][c["label"]]
            cells_str.append(f"{_fmt(st['total_mean'])} / {_fmt(st['metric_mean'], 4)}")
        sha = ds["public_sha256_rep0"].get("train.csv", "")[:12]
        lines.append(
            f"| `{ds['dataset']}` | `{ds['metric']}` | {ds['n_train']}/{ds['n_test']} | {traps} | "
            f"{_fmt(ds['baseline_mean'], 4)} | {_fmt(ds['reference_mean'], 4)} | " + " | ".join(cells_str) + f" | `{sha}` |"
        )
    lines.append("")

    # 6. Methodology & Reproducibility
    lines.append("## " + ("المنهجية وإعادة الإنتاج (Methodology & Reproduction)" if ar else "Methodology & Reproduction"))
    if ar:
        lines.extend([
            "- كل تكرار (repetition) يولّد أو يقسّم الداتاسيت **مرة واحدة فقط** في مجلد `public/`، وتتحقق الأداة من مطابقة `SHA-256` قبل وبعد التشغيل لضمان حصول جميع المتنافسين على نفس البيانات حرفياً.",
            "- أوزان التقييم الحتمي (بدون حكم LLM): "
            f"`performance={cfg.weights['performance']:.2f}`, `traps={cfg.weights['traps']:.2f}`, "
            f"`calibration={cfg.weights['calibration']:.2f}`, `reporting={cfg.weights['reporting']:.2f}`.",
            "- فواصل الثقة تُحسب عبر Cluster Bootstrap بمستويين (الداتاسيت ثم التكرارات داخله) لتجنب تضخيم حجم العينة.",
        ])
    else:
        lines.extend([
            "- Each repetition materialises `public/` ONCE; SHA-256 hashes are verified before and after execution so every contestant receives byte-identical inputs.",
            "- Deterministic weights (no LLM judge): "
            f"`performance={cfg.weights['performance']:.2f}`, `traps={cfg.weights['traps']:.2f}`, "
            f"`calibration={cfg.weights['calibration']:.2f}`, `reporting={cfg.weights['reporting']:.2f}`.",
            "- Confidence intervals use two-level cluster bootstrap (datasets, then repetitions within each dataset).",
        ])
    lines.extend([
        "",
        "```bash",
        f"python -m skillbench run --config \"{Path(summary['run_dir']) / 'config.json'}\"",
        "```",
    ])
    return "\n".join(lines) + "\n"


def build_readme_block(summary: dict, cfg: BenchConfig, lang: str = "en") -> str:
    """Self-contained block inserted between SKILLBENCH markers in README.md."""
    ar = lang == "ar"
    exec_mode = summary.get("execution_mode", cfg.mode or "script")
    lines = [
        README_START,
        f"## {'نتائج البنشمارك: ' if ar else 'Benchmark Results: '}{cfg.title}",
        "",
        f"> **Provenance:** Mode `{exec_mode}` · Seed `{cfg.seed}` · Repetitions `{cfg.repetitions}` · "
        f"Datasets `{len(summary['per_dataset'])}` · Generated `{summary['generated_at']}` · "
        f"Byte-identical `public/` per unit (`SHA-256` verified).",
        "",
        "### " + ("القيود وأسوأ شريحة (Limitations First)" if ar else "Limitations First"),
    ]
    if summary.get("worst_slice"):
        ws = summary["worst_slice"]
        lines.append(
            f"- **{'أسوأ شريحة' if ar else 'Worst slice'}:** `{ws['contestant']}` on `{ws['dataset']}` (`{_fmt(ws['total_mean'])}`)."
        )
    if exec_mode == "agent":
        mode_desc = (
            "النتائج تقيس جلسات وكيل كاملة (`agent` mode) مع مجلد المهارة الكامل؛ الداتاسيتات المولدة تختبر فخاخاً معروفة مسبقاً."
            if ar else
            "Scores measure full agent sessions (`agent` mode) with the complete skill directory intact; synthetic datasets test pre-planted traps."
        )
    elif exec_mode == "mixed":
        mode_desc = (
            "النتائج تجمع بين وضعي `script` و `agent` وتُفصل حسب الوضع أدناه."
            if ar else
            "Results include both `script` and `agent` execution modes and are separated by mode below."
        )
    else:
        mode_desc = (
            "النتائج تعكس أداء توليد سكربت واحد غير تفاعلي؛ الداتاسيتات المولدة تختبر فخاخاً معروفة مسبقاً."
            if ar else
            "Scores measure single-script unattended generation; synthetic datasets test pre-planted traps."
        )
    lines.append("- " + mode_desc)
    if any(c["provider"] == "mock" for c in summary["contestants"]):
        lines.append("- **Note:** Includes `mock` offline baseline/harness test contestant(s).")
    by_mode = summary.get("by_mode") or {}
    if len(by_mode) > 1:
        lines.append("")
        lines.append("### " + ("حسب وضع التنفيذ (By Execution Mode)" if ar else "By Execution Mode"))
        lines.append("| Mode | Cells | Contestant | Total (95% CI) | Perf | Traps | Calib | Report |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for m in ("script", "agent"):
            if m not in by_mode:
                continue
            for c in by_mode[m]["contestants"]:
                cm = c["components_mean"]
                lines.append(
                    f"| `{m}` | {by_mode[m]['n_cells']} | {c['label']} | "
                    f"**{_fmt(c['total_mean'])}** `{_fmt_ci_unsigned(c['total_ci'][0], c['total_ci'][1])}` | "
                    f"{_fmt(cm['performance'])} | {_fmt(cm['traps'])} | {_fmt(cm['calibration'])} | {_fmt(cm['reporting'])} |"
                )
    lines.append("")
    lines.append("### " + ("المقارنة المقترنة (Paired Comparison)" if ar else "Paired Comparison"))
    lines.append("| Pair | Mean Diff (95% Cluster CI) | n | W / T / L | Wilcoxon p | Verdict |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for p in summary["paired"]:
        t = p["total"]
        lines.append(
            f"| **{p['a_label']}** vs **{p['b_label']}** | **{_fmt_signed(t['mean_diff'])}** `{_fmt_ci(t['ci_lo'], t['ci_hi'])}` | "
            f"{t['n_units']} ({t['n_datasets']} ds) | {t['wins']}/{t['ties']}/{t['losses']} | {_fmt(t['wilcoxon_p'], 4)} | "
            f"{_verdict_text(t['verdict'], p['a_label'], p['b_label'], lang)} |"
        )
    lines.append("")
    lines.append("### " + ("ملخص المتنافسين (Contestants)" if ar else "Contestants"))
    lines.append("| Contestant | Model | Skill | Total (95% CI) | Perf | Traps | Calib | Report | Valid |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in summary["contestants"]:
        cm = c["components_mean"]
        lines.append(
            f"| {c['label']} | `{c['model']}` | {'Yes' if c['use_skill'] else 'No'} | "
            f"**{_fmt(c['total_mean'])}** `{_fmt_ci_unsigned(c['total_ci'][0], c['total_ci'][1])}` | "
            f"{_fmt(cm['performance'])} | {_fmt(cm['traps'])} | {_fmt(cm['calibration'])} | {_fmt(cm['reporting'])} | "
            f"{c['n_valid_predictions']}/{c['n_scored']} |"
        )
    lines.append("")
    lines.append("### " + ("التكلفة والتوكنز والزمن (Cost, Tokens & Latency)" if ar else "Cost, Tokens & Latency"))
    lines.append("| Contestant | Total | Tokens (Total) | Wall Time (Avg) | Repair Att | Est. Cost |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for c in summary["contestants"]:
        tok = c.get("tokens") or {}
        tm = c.get("time") or {}
        att = c.get("attempts") or {}
        cost = c.get("cost") or {}
        lines.append(
            f"| {c['label']} | **{_fmt(c['total_mean'])}** | {_fmt_int(tok.get('total'))} | "
            f"{_fmt_sec(tm.get('avg_wall_s'), 2)} | {_fmt_int(att.get('repair_total'))} | "
            f"{_fmt_usd(cost.get('total_usd')) if cost.get('pricing_known') else '-'} |"
        )
    lines.append("")
    lines.append("### " + ("تفاصيل الداتاسيتات (Per-Dataset)" if ar else "Per-Dataset"))
    lines.append("| Dataset | Metric | Traps | " + " | ".join(c["label"] for c in summary["contestants"]) + " | `train.csv` SHA-256 |")
    lines.append("|---|---|---|" + "|".join("---:" for _ in summary["contestants"]) + "|---|")
    for ds in summary["per_dataset"]:
        vals = [f"{_fmt(ds['contestants'][c['label']]['total_mean'])} ({_fmt(ds['contestants'][c['label']]['metric_mean'], 3)})"
                for c in summary["contestants"]]
        sha = ds["public_sha256_rep0"].get("train.csv", "")[:10]
        lines.append(
            f"| `{ds['dataset']}` | `{ds['metric']}` | {', '.join(ds['truth_issues']) or '-'} | " +
            " | ".join(vals) + f" | `{sha}` |"
        )
    lines.append("")
    lines.append(f"Full report: `{Path(summary['run_dir']) / 'report.md'}` · Machine summary: `{Path(summary['run_dir']) / 'summary.json'}`")
    lines.append(README_END)
    return "\n".join(lines) + "\n"


def update_readme(readme_path: Path, block: str) -> str:
    """Insert or replace the SKILLBENCH section inside readme_path. Returns action ('created'|'updated'|'appended')."""
    readme_path = Path(readme_path)
    if not readme_path.exists():
        readme_path.parent.mkdir(parents=True, exist_ok=True)
        readme_path.write_text("# Benchmark Results\n\n" + block, encoding="utf-8", newline="\n")
        return "created"
    existing = readme_path.read_text(encoding="utf-8")
    if README_START in existing and README_END in existing:
        pre = existing.split(README_START, 1)[0]
        post = existing.split(README_END, 1)[1].lstrip("\r\n")
        new_text = pre.rstrip() + "\n\n" + block + ("\n" + post if post else "")
        readme_path.write_text(new_text, encoding="utf-8", newline="\n")
        return "updated"
    sep = "\n\n" if existing.strip() else ""
    readme_path.write_text(existing.rstrip() + sep + block, encoding="utf-8", newline="\n")
    return "appended"


def write_all_reports(run_dir: Path, readme_path: Path | str | None = None) -> dict:
    run_dir = Path(run_dir)
    cfg = BenchConfig.load(run_dir / "config.json")
    summary = summarise_run(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                          encoding="utf-8", newline="\n")
    md = build_markdown_report(summary, cfg, lang=cfg.lang)
    (run_dir / "report.md").write_text(md, encoding="utf-8", newline="\n")
    raw_readme = readme_path if readme_path is not None else cfg.readme_path
    normalized_readme = normalize_readme_path(raw_readme)
    if normalized_readme is None:
        return {
            "summary": summary,
            "report_md": str(run_dir / "report.md"),
            "summary_json": str(run_dir / "summary.json"),
            "readme": None,
            "readme_action": "skipped",
        }
    target_readme = Path(normalized_readme)
    block = build_readme_block(summary, cfg, lang=cfg.lang)
    readme_action = update_readme(target_readme, block)
    return {"summary": summary, "report_md": str(run_dir / "report.md"), "summary_json": str(run_dir / "summary.json"),
            "readme": str(target_readme), "readme_action": readme_action}
