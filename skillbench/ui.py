"""ASCII terminal UI, interactive wizard, live progress tracker, and ASCII results dashboard."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from . import datasets as D
from . import prompts as P
from . import providers as PR
from .config import DEFAULT_RESULTS_PATH, BenchConfig, Contestant

ASCII_LOGO = r"""
+===========================================================================+
|   ____  _  _____ _     _       ____  _____ _   _  ____ _   _              |
|  / ___|| |/ /_ _| |   | |     | __ )| ____| \ | |/ ___| | | |             |
|  \___ \| ' / | || |   | |_____|  _ \|  _| |  \| | |   | |_| |             |
|   ___) | . \ | || |___| |_____| |_) | |___| |\  | |___|  _  |             |
|  |____/|_|\_\___|_____|_____| |____/|_____|_| \_|\____|_| |_|  v1.0       |
|                                                                           |
|  Paired ML Skill Benchmark  |  Same Data (SHA-256)  |  Deterministic Judge |
+===========================================================================+
"""

# Enable ANSI colors on Windows safely
def _init_ansi() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    try:
        if os.name == "nt":
            import colorama
            colorama.just_fix_windows_console()
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        return sys.stdout.isatty() or os.name == "nt"
    except Exception:  # noqa: BLE001
        return False


USE_COLOR = _init_ansi()


def c_str(text: str, code: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def bold(t: str) -> str:
    return c_str(t, "1")


def cyan(t: str) -> str:
    return c_str(t, "36")


def green(t: str) -> str:
    return c_str(t, "32")


def yellow(t: str) -> str:
    return c_str(t, "33")


def red(t: str) -> str:
    return c_str(t, "31")


def dim(t: str) -> str:
    return c_str(t, "2")


def ascii_box(title: str, lines: list[str], width: int = 77) -> str:
    max_line = max((len(line) for raw in lines for line in (raw.splitlines() or [""])), default=0)
    width = min(110, max(width, max_line + 4, len(title) + 6))
    inner = width - 4
    out = [f"+- {title} " + "-" * max(1, width - len(title) - 4) + "+"]
    for raw in lines:
        for line in (raw.splitlines() or [""]):
            while len(line) > inner:
                out.append(f"| {line[:inner]} |")
                line = line[inner:]
            out.append(f"| {line.ljust(inner)} |")
    out.append("+" + "-" * (width - 2) + "+")
    return "\n".join(out)


def ascii_table(headers: list[str], rows: list[list[str]], align_right: set[int] | None = None) -> str:
    align_right = align_right or set()
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(r):
        parts = []
        for i, cell in enumerate(r):
            s = str(cell)
            parts.append(" " + (s.rjust(widths[i]) if i in align_right else s.ljust(widths[i])) + " ")
        return "|" + "|".join(parts) + "|"

    out = [sep, fmt_row(headers), sep.replace("-", "=")]
    for r in rows:
        out.append(fmt_row(r))
    out.append(sep)
    return "\n".join(out)


def ascii_bar(value: float | None, width: int = 24) -> str:
    if value is None:
        return "[" + "." * width + "]"
    v = max(0.0, min(1.0, float(value)))
    filled = int(round(v * width))
    return "[" + "#" * filled + "." * (width - filled) + "]"


# --------------------------------------------------------------------------- live runner UI
class ConsoleUI:
    def __init__(self, lang: str = "en"):
        self.lang = lang

    def header(self, cfg: BenchConfig, run_dir: Path):
        print(cyan(ASCII_LOGO))
        lines = [
            f"Title      : {cfg.title}",
            f"Run dir    : {run_dir}",
            f"Contestants: {', '.join(c.display for c in cfg.contestants)}",
            f"Datasets   : {', '.join(d.get('name') or Path(d['path']).stem for d in cfg.datasets)} (reps={cfg.repetitions})",
            f"Seed / Temp: {cfg.seed} / {cfg.temperature} | Senior mode: {cfg.senior_mode}",
        ]
        print(ascii_box("RUN CONFIG", lines))
        print()

    def event(self, kind: str, msg: str):
        tag = {
            "info": cyan("[INFO ]"),
            "data": green("[DATA ]"),
            "start": dim("[START]"),
            "warn": yellow("[WARN ]"),
        }.get(kind, f"[{kind.upper()[:5]:5s}]")
        print(f"{tag} {msg}", flush=True)

    def cell_done(self, done: int, total: int, rec: dict, c: Contestant, wall_s: float):
        pct = int(100 * done / max(1, total))
        bar = ascii_bar(done / max(1, total), width=16)
        st = rec.get("status", "?")
        sc = rec.get("score")
        if st == "ok" and sc:
            tot = f"{sc['total']:.3f}"
            met = f"{sc['metric_value']:.4f}" if sc.get("metric_value") is not None else "n/a"
            traps = sc.get("trap_checks") or {}
            tr_str = f"{sum(1 for v in traps.values() if v >= 0.99)}/{len(traps)}" if traps else "-"
            status_tag = green("OK   ")
            detail = f"score={bold(tot)} {sc['metric']}={met} traps={tr_str} att={rec.get('n_attempts', 1)}"
        elif st == "disqualified":
            status_tag = red("DISQ ")
            detail = rec.get("error", "disqualified")[:70]
        elif st == "provider_error":
            status_tag = yellow("P-ERR")
            detail = rec.get("error", "provider error")[:70]
        else:
            status_tag = red("FAIL ")
            detail = (rec.get("error") or (sc.get("prediction_error") if sc else None) or "failed")[:70]
        print(
            f"{bar} {done:2d}/{total:<2d} ({pct:3d}%) | {status_tag} | "
            f"{rec['dataset']}:rep{rec['rep']} | {c.label:14s} | {detail} ({wall_s:.1f}s)",
            flush=True,
        )


def print_summary(summary: dict, artifacts: dict, lang: str = "en"):
    print()
    ar = lang == "ar"
    # 1. Contestants bar chart
    bar_lines = []
    for c in summary["contestants"]:
        val = c["total_mean"]
        bar = ascii_bar(val, width=22)
        sk = "SKILL" if c["use_skill"] else "NO-SK"
        vstr = f"{val:.3f}" if val is not None else " n/a "
        ci = c["total_ci"]
        cistr = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else ""
        bar_lines.append(f"{c['label']:14s} ({sk}) {bar} {vstr} {cistr}")
    print(cyan(ascii_box("SCOREBOARD (0.000 - 1.000)" if not ar else "لوحة النتائج (0.000 - 1.000)", bar_lines)))
    print()

    # 2. Contestant details table
    headers = ["Label", "Model", "Skill", "Total", "95% CI", "Perf", "Traps", "Calib", "Report", "Valid"]
    rows = []
    for c in summary["contestants"]:
        cm = c["components_mean"]
        ci = c["total_ci"]
        rows.append([
            c["label"],
            c["model"][:22],
            "Yes" if c["use_skill"] else "No",
            f"{c['total_mean']:.3f}" if c["total_mean"] is not None else "-",
            f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "-",
            f"{cm['performance']:.3f}" if cm["performance"] is not None else "-",
            f"{cm['traps']:.3f}" if cm["traps"] is not None else "-",
            f"{cm['calibration']:.3f}" if cm["calibration"] is not None else "-",
            f"{cm['reporting']:.3f}" if cm["reporting"] is not None else "-",
            f"{c['n_valid_predictions']}/{c['n_scored']}",
        ])
    print(ascii_table(headers, rows, align_right={3, 5, 6, 7, 8, 9}))
    print()

    # 3. Paired comparison table
    p_headers = ["Pair (Skill vs Base)", "Mean Diff", "95% Cluster CI", "n (ds)", "W/T/L", "Wilcoxon p", "Verdict"]
    p_rows = []
    for p in summary["paired"]:
        t = p["total"]
        diff_s = f"{t['mean_diff']:+.3f}" if t["mean_diff"] is not None else "-"
        ci_s = f"[{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}]" if t["ci_lo"] is not None else "-"
        wp = f"{t['wilcoxon_p']:.4f}" if t["wilcoxon_p"] is not None else "-"
        p_rows.append([
            f"{p['a_label']} vs {p['b_label']}",
            diff_s,
            ci_s,
            f"{t['n_units']} ({t['n_datasets']})",
            f"{t['wins']}/{t['ties']}/{t['losses']}",
            wp,
            t["verdict"],
        ])
    print(bold("PAIRED COMPARISON (SAME DATA UNITS)" if not ar else "المقارنة المقترنة (نفس البيانات لكل المتنافسين)"))
    print(ascii_table(p_headers, p_rows, align_right={1, 3, 4, 5}))
    print()

    # 4. Per-dataset table
    ds_headers = ["Dataset", "Metric", "Traps"] + [c["label"] for c in summary["contestants"]] + ["SHA-256"]
    ds_rows = []
    for ds in summary["per_dataset"]:
        vals = []
        for c in summary["contestants"]:
            st = ds["contestants"][c["label"]]
            t_s = f"{st['total_mean']:.3f}" if st["total_mean"] is not None else "-"
            m_s = f"{st['metric_mean']:.3f}" if st["metric_mean"] is not None else "-"
            vals.append(f"{t_s} ({m_s})")
        ds_rows.append([
            ds["dataset"],
            ds["metric"],
            ",".join(ds["truth_issues"]) or "-",
            *vals,
            ds["public_sha256_rep0"].get("train.csv", "")[:10],
        ])
    print(bold("PER-DATASET BREAKDOWN" if not ar else "النتائج حسب الداتاسيت"))
    print(ascii_table(ds_headers, ds_rows))
    print()

    # 5. Limitations & outputs
    lim_lines = []
    if summary.get("worst_slice"):
        ws = summary["worst_slice"]
        lim_lines.append(f"Worst slice  : {ws['contestant']} on {ws['dataset']} ({ws['total_mean']:.3f})")
    lim_lines.extend([
        f"Full report  : {artifacts['report_md']}",
        f"JSON summary : {artifacts['summary_json']}",
        f"Results MD   : {artifacts['readme'] or 'skipped'} ({artifacts['readme_action']})",
    ])
    print(yellow(ascii_box("LIMITATIONS & OUTPUTS" if not ar else "القيود والملفات المخرجة", lim_lines)))


# --------------------------------------------------------------------------- interactive wizard
def _ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        try:
            ans = input(f"{prompt}{suffix}: ").strip()
        except EOFError:
            if default is not None:
                return default
            raise
        if ans:
            return ans
        if default is not None:
            return default


def _ask_yes_no(prompt: str, default: bool = True) -> bool:
    d = "y" if default else "n"
    while True:
        ans = _ask(f"{prompt} (y/n)", d).lower()
        if ans in ("y", "yes", "نعم", "1", "true"):
            return True
        if ans in ("n", "no", "لا", "0", "false"):
            return False


def _ask_int(prompt: str, default: int, lo: int = 1, hi: int = 1000000) -> int:
    while True:
        raw = _ask(prompt, str(default))
        try:
            val = int(raw)
            if lo <= val <= hi:
                return val
        except ValueError:
            pass
        print(red(f"  Enter an integer between {lo} and {hi}."))


def _ask_choice(prompt: str, options: list[tuple[str, str]], default_idx: int = 1) -> str:
    for idx, (key, desc) in enumerate(options, 1):
        print(f"  {cyan(str(idx))}) {bold(key):18s} - {desc}")
    while True:
        raw = _ask(prompt, str(default_idx))
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        for key, _ in options:
            if raw.lower() == key.lower():
                return key
        print(red("  Invalid choice."))


def _pick_contestant(slot: int, default_use_skill: bool, ar: bool) -> Contestant:
    print()
    print(cyan(f"--- {'المتنافس' if ar else 'Contestant'} #{slot} ---"))
    prov_opts = [(k, v) for k, v in PR.PROVIDERS.items()]
    provider = _ask_choice("Provider / المزود" if ar else "Provider", prov_opts, default_idx=1)

    options: dict = {}
    default_model = ""
    if provider == "ollama":
        installed = PR.list_ollama_models()
        if installed:
            print("  " + ("موديلات Ollama المتوفرة:" if ar else "Installed Ollama models:"))
            m_opts = [(m, "local ollama") for m in installed]
            default_model = _ask_choice("Model", m_opts, default_idx=1)
        else:
            default_model = _ask("Ollama model name (e.g. qwen2.5-coder:14b)", "qwen2.5-coder:7b")
    elif provider == "openai":
        base = _ask("Base URL", "https://api.openai.com/v1")
        options["base_url"] = base
        options["api_key_env"] = _ask("API key env var", "OPENAI_API_KEY")
        default_model = _ask("Model name (e.g. gpt-4o, deepseek-chat)", "gpt-4o")
    elif provider == "anthropic":
        options["api_key_env"] = _ask("API key env var", "ANTHROPIC_API_KEY")
        default_model = _ask("Model name", "claude-sonnet-4-6")
    elif provider == "gemini":
        options["api_key_env"] = _ask("API key env var", "GEMINI_API_KEY")
        default_model = _ask("Model name", "gemini-3.5-flash-lite")
    elif provider == "cli":
        preset_opts = [(k, v) for k, v in PR.CLI_PRESETS.items()] + [("custom", "Custom shell template")]
        preset = _ask_choice("CLI preset", preset_opts, default_idx=1)
        if preset == "custom":
            options["command"] = _ask("Command template ({model}, stdin prompt)", "mycli -m {model}")
        else:
            options["preset"] = preset
        default_model = _ask("Model flag value", "default")
    elif provider == "mock":
        default_model = _ask_choice("Mock contestant", [
            ("mock-careful", "Audits data, fixes traps, uses Pipeline"),
            ("mock-naive", "Skips audit, random split, fits everything"),
        ], default_idx=1 if default_use_skill else 2)

    use_skill = _ask_yes_no(
        "تفعيل السكيل لهذا المتنافس؟ (Use skill?)" if ar else "Attach skill to this contestant?",
        default=default_use_skill,
    )
    default_label = f"{default_model.split(':')[0][:12]}_{'skill' if use_skill else 'base'}"
    label = _ask("Contestant label / اسم مختصر" if ar else "Contestant label", default_label)
    return Contestant(label=label, provider=provider, model=default_model, use_skill=use_skill, options=options)


def _pick_csv_dataset(ar: bool) -> dict:
    while True:
        raw = _ask("CSV file path / مسار ملف CSV" if ar else "Path to CSV file")
        p = Path(raw.strip().strip('"').strip("'")).expanduser()
        if p.is_file():
            break
        print(red(f"  File not found: {p}"))
    df = pd.read_csv(p, nrows=200)
    cols = list(df.columns)
    print("  Columns:")
    for i, col in enumerate(cols, 1):
        print(f"    {i:2d}) {col} ({df[col].dtype}, nunique={df[col].nunique()})")
    while True:
        t_raw = _ask("Target column (name or number)" if ar else "Target column (name or number)")
        if t_raw.isdigit() and 1 <= int(t_raw) <= len(cols):
            target = cols[int(t_raw) - 1]
            break
        if t_raw in cols:
            target = t_raw
            break
        print(red("  Unknown column."))
    auto_task = "binary" if df[target].nunique() == 2 else "regression"
    task = _ask_choice("Task type", [("binary", "Binary classification"), ("regression", "Numeric regression")],
                       default_idx=1 if auto_task == "binary" else 2)
    metric = _ask_choice(
        "Scoring metric",
        [("roc_auc", "ROC-AUC"), ("average_precision", "Average Precision")] if task == "binary"
        else [("rmse", "RMSE"), ("rmse_log", "RMSE on log(target)")],
        default_idx=1,
    )
    group_col = _ask("Group column (or empty if none)" if ar else "Group column (leave empty if none)", "") or None
    time_col = _ask("Time/Date column (or empty if none)" if ar else "Time/Date column (leave empty if none)", "") or None
    name = _ask("Short dataset name", p.stem)
    return {
        "kind": "csv",
        "path": str(p),
        "name": name,
        "title": name,
        "target": target,
        "task_type": task,
        "metric": metric,
        "group_col": group_col,
        "time_col": time_col,
        "test_size": 0.3,
    }


def run_wizard(default_readme: str = DEFAULT_RESULTS_PATH) -> BenchConfig:
    print(cyan(ASCII_LOGO))
    lang = _ask_choice("Report language", [("en", "English (recommended for Windows Terminal)"), ("ar", "Arabic Markdown report")],
                       default_idx=1)
    ar = False
    print()
    print(ascii_box(
        "WIZARD",
        [
            "1. Choose 2 or 3 contestants (at least one WITH the skill, one WITHOUT).",
            "2. Pick auto-generated datasets, real datasets, or your own CSV (shared identically).",
        ],
    ))

    # 1. Contestants
    print()
    setup_mode = _ask_choice(
        "Contestant setup / طريقة اختيار المتنافسين" if ar else "Contestant setup",
        [
            ("pair-same", "Same model WITH skill vs WITHOUT skill (2 contestants)" if not ar
             else "نفس المودل: مع السكيل vs بدون السكيل (متنافسان)"),
            ("trio", "3 contestants (e.g. Model A+Skill vs Model A-Base vs Model B)" if not ar
             else "3 متنافسين (مثلاً: مودل مع السكيل + نفس المودل بدون + مودل ثالث)"),
            ("mock-demo", "Offline mock self-test (mock-careful+skill vs mock-naive)" if not ar
             else "تجربة أوفلاين سريعة بالمحاكي (mock-careful vs mock-naive)"),
        ],
        default_idx=1,
    )

    contestants: list[Contestant] = []
    if setup_mode == "mock-demo":
        contestants = [
            Contestant("careful_skill", "mock", "mock-careful", True),
            Contestant("naive_base", "mock", "mock-naive", False),
        ]
    elif setup_mode == "pair-same":
        c1 = _pick_contestant(1, True, ar)
        c1.use_skill = True
        c2 = Contestant(
            label=c1.label.replace("_skill", "") + "_noskill",
            provider=c1.provider,
            model=c1.model,
            use_skill=False,
            options=dict(c1.options),
        )
        c2.label = _ask("Label for no-skill twin / اسم النسخة بدون السكيل" if ar else "Label for no-skill twin", c2.label)
        contestants = [c1, c2]
    else:
        n_c = 3
        for i in range(1, n_c + 1):
            contestants.append(_pick_contestant(i, i == 1, ar))

    # 2. Skill path
    detected = P.find_default_skill()
    skill_default = str(detected) if detected else ""
    print()
    while True:
        sp = _ask("Path to SKILL.md or skill folder / مسار السكيل" if ar else "Path to SKILL.md or skill directory",
                  skill_default or None)
        p = Path(sp.strip().strip('"').strip("'")).expanduser()
        try:
            md = p / "SKILL.md" if p.is_dir() else p
            if md.is_file():
                with open(md, "r", encoding="utf-8") as f:
                    f.read(1)
                skill_path = str(p)
                break
            print(red(f"  Skill not found at {p}"))
        except OSError as e:
            print(red(f"  Cannot read skill at {p}: {e}"))

    senior_mode = _ask_yes_no("تفعيل Senior mode في البرومبت؟" if ar else "Trigger Senior mode in prompt?", default=False)

    # 3. Datasets
    print()
    ds_mode = _ask_choice(
        "Datasets source / مصدر الداتاسيتات" if ar else "Datasets source",
        [
            ("synth-all", "All 5 synthetic trap datasets (auto-generated, identical for all)" if not ar
             else "توليد كل الداتاسيتات الخمسة التلقائية (تسرب، تكرار، مجموعات، زمن، غياب إشارة)"),
            ("synth-pick", "Pick specific synthetic datasets" if not ar else "اختيار داتاسيتات محددة من المولّد التلقائي"),
            ("builtin", "Real bundled datasets (breast_cancer, diabetes)" if not ar
             else "داتاسيتات حقيقية مدمجة (breast_cancer, diabetes)"),
            ("csv", "My own CSV dataset(s)" if not ar else "رفع/اختيار ملف CSV خاص بي"),
            ("mix", "Combine synthetic + builtin + CSV" if not ar else "مزيج (مولّد تلقائي + حقيقي + CSV خاص)"),
        ],
        default_idx=1,
    )

    datasets: list[dict] = []
    if ds_mode in ("synth-all", "synth-pick", "mix"):
        size = _ask_choice("Synthetic size / حجم البيانات المولدة" if ar else "Synthetic dataset size", [
            ("small", "0.5x rows (fast)"),
            ("medium", "1.0x rows (default)"),
            ("large", "2.0x rows"),
        ], default_idx=2)
        if ds_mode == "synth-all":
            datasets.extend({"kind": "synthetic", "name": k, "size": size} for k in D.SYNTHETIC)
        else:
            print("  Synthetic datasets:")
            for k, (_, m, desc) in D.SYNTHETIC.items():
                if _ask_yes_no(f"    Include {k} ({m} - {desc})?", default=True):
                    datasets.append({"kind": "synthetic", "name": k, "size": size})
    if ds_mode in ("builtin", "mix"):
        for k, (m, desc) in D.BUILTIN.items():
            if _ask_yes_no(f"    Include {k} ({m} - {desc})?", default=True):
                datasets.append({"kind": "builtin", "name": k})
    if ds_mode in ("csv", "mix"):
        while True:
            datasets.append(_pick_csv_dataset(ar))
            if not _ask_yes_no("Add another CSV?" if not ar else "إضافة ملف CSV آخر؟", default=False):
                break

    if not datasets:
        datasets = [{"kind": "synthetic", "name": k, "size": "medium"} for k in D.SYNTHETIC]

    # 4. Run options
    print()
    default_reps = 2 if setup_mode == "mock-demo" else 3
    reps = _ask_int("Repetitions per dataset / عدد التكرارات" if ar else "Repetitions per dataset", default_reps, 1, 50)
    seed = _ask_int("Random seed / البذرة العشوائية" if ar else "Random seed", 20261228, 0, 2**31 - 1)
    title = _ask("Benchmark title", "SeniorDS Skill Benchmark")
    readme = _ask("Results Markdown path (use README.md to opt in)", default_readme)

    cfg = BenchConfig(
        contestants=contestants,
        datasets=datasets,
        repetitions=reps,
        seed=seed,
        skill_path=skill_path,
        senior_mode=senior_mode,
        readme_path=readme,
        lang=lang,
        title=title,
    )
    errs = cfg.validate()
    if errs:
        print(red("Configuration errors: " + "; ".join(errs)))
        raise SystemExit(2)
    return cfg
