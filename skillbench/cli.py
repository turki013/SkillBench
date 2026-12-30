"""Command-line interface for skill-bench."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from . import datasets as D
from . import prompts as P
from . import report as R
from . import runner as RN
from . import shell as SH
from . import theme as TH
from . import ui as UI
from .config import DEFAULT_RESULTS_PATH, BenchConfig, Contestant, normalize_readme_path


def _run_and_report(cfg: BenchConfig, base_dir: Path, run_dir: Path | None, jobs: int,
                    readme_override: str | None = None) -> tuple[Path, dict]:
    console = TH.make_console()
    errs = cfg.validate()
    if errs:
        console.print(f"[{TH.ROSE}]Invalid configuration:[/]\n  - " + "\n  - ".join(errs))
        raise SystemExit(2)
    rdir = Path(run_dir) if run_dir else RN.Runner.new_run_dir(cfg, base_dir)
    rui = TH.RichRunnerUI(lang=cfg.lang, console=console)
    rui.header(cfg, rdir)
    runner = RN.Runner(cfg, rdir, ui=rui, jobs=jobs)
    try:
        runner.prepare()
        runner.run()
    finally:
        rui.finish()
    report_readme: Path | str | None = None
    if readme_override is not None:
        normalized = normalize_readme_path(readme_override)
        report_readme = Path(normalized) if normalized is not None else "none"
    artifacts = R.write_all_reports(rdir, readme_path=report_readme)
    TH.render_run_complete(console, artifacts["summary"], artifacts)
    return rdir, artifacts


def _add_sandbox_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sandbox", choices=["none", "docker"], default=None,
                        help="Execution sandbox mode (none or docker)")
    parser.add_argument("--sandbox-image", default=None, help="Docker image for --sandbox docker")
    parser.add_argument("--sandbox-memory", default=None, help="Docker memory limit (e.g. 2g)")
    parser.add_argument("--sandbox-cpus", default=None, help="Docker CPU limit (e.g. 2)")


def _apply_sandbox_args(cfg: BenchConfig, args: argparse.Namespace) -> None:
    if getattr(args, "sandbox", None) is not None:
        cfg.sandbox = args.sandbox
    if getattr(args, "sandbox_image", None) is not None:
        cfg.sandbox_image = args.sandbox_image
    if getattr(args, "sandbox_memory", None) is not None:
        cfg.sandbox_memory = args.sandbox_memory
    if getattr(args, "sandbox_cpus", None) is not None:
        cfg.sandbox_cpus = args.sandbox_cpus


def cmd_shell(args: argparse.Namespace) -> int:
    cfg = BenchConfig.load(args.config) if getattr(args, "config", None) else None
    sh = SH.BenchShell(cfg=cfg, base_dir=Path.cwd(), jobs=getattr(args, "jobs", 2))
    if getattr(args, "lang", None):
        sh.cfg.lang = args.lang
    _apply_sandbox_args(sh.cfg, args)
    return sh.run_loop()


def cmd_help(args: argparse.Namespace) -> int:
    console = TH.make_console()
    TH.render_help(console, getattr(args, "topic", None), lang=getattr(args, "lang", "en"))
    return 0


def cmd_wizard(args: argparse.Namespace) -> int:
    cfg = UI.run_wizard(default_readme=args.readme)
    console = TH.make_console()
    TH.render_models_arena(console, cfg)
    save_path = Path(args.save) if args.save else Path("bench_config.json")
    cfg.save(save_path)
    console.print(f"  [bold {TH.EMERALD}]● Saved config -> {save_path}[/]")
    if args.run or UI._ask_yes_no("Run benchmark now?", default=True):
        _run_and_report(cfg, Path.cwd(), None, jobs=args.jobs, readme_override=args.readme)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = BenchConfig.load(args.config)
    if args.readme is not None:
        cfg.readme_path = normalize_readme_path(args.readme)
    _apply_sandbox_args(cfg, args)
    if getattr(args, "mode", None):
        cfg.mode = args.mode
    _run_and_report(cfg, Path.cwd(), Path(args.resume) if args.resume else None, jobs=args.jobs,
                    readme_override=args.readme)
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    base = Path.cwd()
    rdir = Path(args.run_dir) if args.run_dir else None
    if rdir is None:
        runs = SH.scan_recent_runs(base, "runs", limit=12)
        target = next((r for r in runs if r["incomplete"] or r["error_cells"] > 0), runs[0] if runs else None)
        if not target:
            TH.make_console().print(f"[{TH.AMBER}]No previous run found in runs/.[/]")
            return 1
        rdir = Path(target["path"])
    if not (rdir / "config.json").is_file():
        TH.make_console().print(f"[{TH.ROSE}]Not a valid run directory: {rdir}[/]")
        return 1
    if args.retry_errors:
        cleared = RN.clear_error_cells(rdir)
        TH.make_console().print(f"  [bold {TH.BLUE}]●[/] Cleared {cleared} errored cell(s) for retry.")
    cfg = BenchConfig.load(rdir / "config.json")
    _apply_sandbox_args(cfg, args)
    _run_and_report(cfg, base, rdir, jobs=args.jobs, readme_override=args.readme)
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    mode = getattr(args, "mode", "script")
    skill = P.find_default_skill()
    skill_path = str(skill) if skill else None
    if not skill_path:
        tmp_root = Path(tempfile.mkdtemp(prefix="skillbench_sk_"))
        (tmp_root / "SKILL.md").write_text(
            "---\nname: selftest-skill\n---\n# Self-test skill\nAlways audit duplicates, leakage, groups, time order.\n",
            encoding="utf-8",
        )
        if mode == "agent":
            (tmp_root / "references").mkdir(parents=True, exist_ok=True)
            (tmp_root / "references" / "audit_checklist.md").write_text(
                "# Audit Checklist\nVerify duplicates, leakage, groups, temporal order, and worst slice.\n",
                encoding="utf-8",
            )
            (tmp_root / "scripts").mkdir(parents=True, exist_ok=True)
            (tmp_root / "scripts" / "check_report.py").write_text(
                '"""Self-test helper script placeholder."""\nCHECK_NAME = "deliverable_gate"\n',
                encoding="utf-8",
            )
            skill_path = str(tmp_root)
        else:
            skill_path = str(tmp_root / "SKILL.md")

    datasets = [{"kind": "synthetic", "name": k, "size": "small"} for k in D.SYNTHETIC]
    if args.with_builtin:
        datasets += [{"kind": "builtin", "name": k} for k in D.BUILTIN]

    out_base = Path(args.out) if args.out else Path.cwd()
    readme = args.readme or str(out_base / "SELFTEST_README.md")
    cfg = BenchConfig(
        contestants=[
            Contestant("careful_skill", "mock", "mock-careful", True),
            Contestant("naive_noskill", "mock", "mock-naive", False),
        ],
        datasets=datasets,
        repetitions=args.reps,
        seed=args.seed,
        skill_path=skill_path,
        out_dir=args.runs_dir,
        readme_path=readme,
        lang=args.lang,
        mode=mode,
        title=f"Skill-Bench Offline Self-Test ({mode} mode: mock-careful vs mock-naive)",
    )
    _apply_sandbox_args(cfg, args)
    _, artifacts = _run_and_report(cfg, out_base, None, jobs=args.jobs, readme_override=readme)
    s = artifacts["summary"]
    p0 = s["paired"][0]["total"]
    console = TH.make_console()
    if p0["mean_diff"] is not None and p0["mean_diff"] > 0.2:
        console.print(f"[bold {TH.EMERALD}]● PASS:[/] careful_skill - naive_noskill = {p0['mean_diff']:+.3f}")
        return 0
    console.print(f"[bold {TH.ROSE}]● FAIL:[/] Unexpected self-test diff: {p0['mean_diff']}")
    return 1


def cmd_report(args: argparse.Namespace) -> int:
    rdir = Path(args.run_dir)
    cfg = BenchConfig.load(rdir / "config.json")
    report_readme: Path | str | None = None
    if args.readme is not None:
        normalized = normalize_readme_path(args.readme)
        report_readme = Path(normalized) if normalized is not None else "none"
    artifacts = R.write_all_reports(rdir, readme_path=report_readme)
    TH.render_summary_dashboard(TH.make_console(), artifacts["summary"], artifacts, lang=cfg.lang)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    console = TH.make_console()
    TH.render_gradient_banner(console)
    dummy_cfg = BenchConfig(
        contestants=[
            Contestant("model_skill", "mock", "mock-careful", True),
            Contestant("model_base", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": k, "size": "medium"} for k in D.SYNTHETIC],
        lang=getattr(args, "lang", "en"),
    )
    TH.render_datasets_view(console, dummy_cfg)
    ol, clis, keys, sk = SH.discover_environment()
    TH.render_discovery(console, ol, clis, keys, sk)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="skillbench", description="Paired ML Skill Benchmark CLI")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("shell", help="Launch the interactive TUI REPL with live /slash commands (default)")
    s.add_argument("--config", help="Optional config JSON to preload")
    s.add_argument("--jobs", type=int, default=2, help="Parallel worker threads")
    s.add_argument("--lang", choices=["ar", "en"], help="Override UI language")
    _add_sandbox_args(s)

    h = sub.add_parser("help", help="Show Store-CLI style command reference or detailed help for one command")
    h.add_argument("topic", nargs="?", help="Optional command name (e.g. models, datasets, run)")
    h.add_argument("--lang", choices=["en", "ar"], default="en")

    w = sub.add_parser("wizard", help="Linear guided wizard to configure & run a benchmark")
    w.add_argument("--save", default="bench_config.json", help="Path to write config JSON")
    w.add_argument("--readme", default=DEFAULT_RESULTS_PATH, help="Markdown results path (defaults to BENCHMARK_RESULTS.md; pass README.md to opt in)")
    w.add_argument("--jobs", type=int, default=1, help="Parallel worker threads")
    w.add_argument("--run", action="store_true", help="Run immediately without asking")

    r = sub.add_parser("run", help="Run a saved benchmark config JSON")
    r.add_argument("--config", required=True, help="Path to config JSON")
    r.add_argument("--resume", help="Existing run directory to resume")
    r.add_argument("--readme", help="Optional Markdown results path (e.g. README.md to opt in, or 'none' to skip)")
    r.add_argument("--mode", choices=["script", "agent"], default=None, help="Execution mode override")
    r.add_argument("--jobs", type=int, default=1, help="Parallel worker threads")
    _add_sandbox_args(r)

    rs = sub.add_parser("resume", help="Resume the latest (or specified) interrupted/errored run")
    rs.add_argument("run_dir", nargs="?", help="Optional run directory (defaults to latest incomplete/errored run)")
    rs.add_argument("--retry-errors", action="store_true", help="Retry provider_error / harness_error cells")
    rs.add_argument("--readme", help="Optional Markdown results path (e.g. README.md to opt in, or 'none' to skip)")
    rs.add_argument("--jobs", type=int, default=2, help="Parallel worker threads")
    _add_sandbox_args(rs)

    st = sub.add_parser("selftest", help="Offline self-test with mock-careful vs mock-naive")
    st.add_argument("--reps", type=int, default=2, help="Repetitions per dataset")
    st.add_argument("--seed", type=int, default=20261228)
    st.add_argument("--out", default=".", help="Base output directory")
    st.add_argument("--runs-dir", default="runs", help="Subdirectory for run artifacts")
    st.add_argument("--readme", default=None, help="README path (defaults to <out>/SELFTEST_README.md)")
    st.add_argument("--with-builtin", action="store_true", help="Include sklearn builtin datasets")
    st.add_argument("--mode", choices=["script", "agent"], default="script", help="Execution mode")
    st.add_argument("--lang", choices=["en", "ar"], default="en")
    st.add_argument("--jobs", type=int, default=2)
    _add_sandbox_args(st)

    rp = sub.add_parser("report", help="Re-generate report.md, summary.json, and README block from a run")
    rp.add_argument("run_dir", help="Path to a completed run directory")
    rp.add_argument("--readme", help="Optional Markdown results path (e.g. README.md to opt in, or 'none' to skip)")

    ls = sub.add_parser("list", help="List datasets, providers, and detected local models/skills")
    ls.add_argument("--lang", choices=["en", "ar"], default="en")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd is None:
        args = parser.parse_args(["shell"])
    handlers = {
        "shell": cmd_shell,
        "help": cmd_help,
        "wizard": cmd_wizard,
        "run": cmd_run,
        "resume": cmd_resume,
        "selftest": cmd_selftest,
        "report": cmd_report,
        "list": cmd_list,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
