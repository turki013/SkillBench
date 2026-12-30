"""Rich visual theme: Claude Code hero card, Antigravity live stream, Store CLI command tables."""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from . import __version__
from . import datasets as D
from . import providers as PR
from .config import BenchConfig, Contestant

# Palette harmonised across dark terminals (Windows Terminal, PowerShell, VS Code, JetBrains)
CORAL = "#2DD4BF"
BLUE = "#38BDF8"
SKY = "#5EEAD4"
ICE = "#CCFBF1"
VIOLET = "#A78BFA"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#F87171"
MUTED = "#64748B"
SUBTLE = "#94A3B8"
TEXT = "#E2E8F0"

BANNER_LINES = [
    "███████╗██╗  ██╗██╗██╗     ██╗       ██████╗ ███████╗███╗   ██╗ ██████╗██╗  ██╗",
    "██╔════╝██║ ██╔╝██║██║     ██║       ██╔══██╗██╔════╝████╗  ██║██╔════╝██║  ██║",
    "███████╗█████╔╝ ██║██║     ██║       ██████╔╝█████╗  ██╔██╗ ██║██║     ███████║",
    "╚════██║██╔═██╗ ██║██║     ██║       ██╔══██╗██╔══╝  ██║╚██╗██║██║     ██╔══██║",
    "███████║██║  ██╗██║███████╗███████╗  ██████╔╝███████╗██║ ╚████║╚██████╗██║  ██║",
    "╚══════╝╚═╝  ╚═╝╚═╝╚══════╝╚══════╝  ╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝╚═╝  ╚═╝",
]
BANNER_GRADIENT = ["#2563EB", "#0EA5E9", "#06B6D4", "#2DD4BF", "#14B8A6", "#0F766E"]
HERO_SPLIT_BOX = box.Box("    \n  │ \n    \n    \n    \n    \n    \n    \n")

# Command metadata used by both Store-CLI /help tables and prompt_toolkit live autocompletion
COMMANDS_SPEC: list[dict] = [
    # Category: arena
    {
        "name": "/models",
        "cat": "arena",
        "usage": "/models [pair|add|edit|remove|toggle|preset|pick|discover]",
        "en": "View 2-3 contestants side-by-side or pick/change models",
        "ar": "عرض الموديلات جنباً إلى جنب واختيار أو تعديل 2–3 متنافسين",
        "subs": {
            "pick": ("Interactive guided picker for 2 or 3 models", "معالج تفاعلي لاختيار 2 أو 3 موديلات"),
            "pair": ("<provider> <model>  Create Skill vs No-Skill twin pair", "<provider> <model>  تعيين نفس المودل مع وبدون السكيل"),
            "add": ("Add a 2nd or 3rd contestant (interactive or inline)", "إضافة متنافس ثانٍ أو ثالث"),
            "edit": ("<1|2|3>  Edit provider, model, or label of a slot", "<1|2|3>  تعديل مودل أو مزود خانة محددة"),
            "toggle": ("<1|2|3>  Switch SKILL ON/OFF for a slot", "<1|2|3>  تبديل تفعيل/تعطيل السكيل لخانة"),
            "remove": ("<1|2|3>  Remove a contestant slot", "<1|2|3>  حذف متنافس"),
            "preset": ("<mock|ollama|openai|anthropic|gemini|agy|cli>  Load quick pair", "Load quick pair"),
            "discover": ("Scan local Ollama models, CLIs, and API keys", "Scan local Ollama models, CLIs, and API keys"),
        },
        "examples": [
            "/models",
            "/models pair openai gpt-4o",
            "/models pair gemini gemini-3.5-flash-lite",
            "/models pair cli gemini-4-hydrogen agy",
            "/models pair ollama qwen2.5-coder:14b",
            "/models add anthropic claude-sonnet-4-6 base claude_base",
            "/models toggle 2",
            "/models discover",
        ],
    },
    {
        "name": "/skill",
        "cat": "arena",
        "usage": "/skill [pick|list|set <path>|senior <on|off>|auto|info]",
        "en": "Browse installed skills, load any SKILL.md, and toggle Senior mode",
        "ar": "Inspect or change the SKILL.md file and toggle Senior mode",
        "subs": {
            "info": ("Show current skill file, size, and SHA-256", "Show current skill file, size, and SHA-256"),
            "list": ("List installed skills in common agent folders", "List installed skills"),
            "pick": ("Open the TUI selector for installed skills", "Choose an installed skill interactively"),
            "set": ("<path>  Set path to SKILL.md or skill folder", "<path>  Set path to SKILL.md or skill folder"),
            "senior": ("<on|off>  Toggle Senior mode prefix in prompt", "<on|off>  Toggle Senior mode prefix in prompt"),
            "auto": ("Auto-detect installed seniords skill (~/seniords)", "Auto-detect installed seniords skill"),
        },
        "examples": [
            "/skill",
            "/skill list",
            "/skill pick",
            "/skill auto",
            "/skill set C:\\Users\\HUAWEI\\seniords",
            "/skill senior on",
        ],
    },
    # Category: data
    {
        "name": "/datasets",
        "cat": "data",
        "usage": "/datasets [list|all|toggle <name>|csv [path]|size <s|m|l>|builtin|clear]",
        "en": "Choose auto-generated trap datasets, real datasets, or your own CSV",
        "ar": "اختيار الداتاسيتات المولدة تلقائياً أو الحقيقية أو ملف CSV خاص بك",
        "subs": {
            "list": ("Show active and available datasets with planted traps", "عرض الداتاسيتات المفعّلة والمتاحة مع الفخاخ"),
            "all": ("Enable all 5 synthetic trap datasets", "تفعيل كل الداتاسيتات الخمسة المولدة تلقائياً"),
            "toggle": ("<name>  Enable or disable a synthetic/builtin dataset", "<name>  تفعيل أو تعطيل داتاسيت محدد"),
            "builtin": ("Toggle real sklearn datasets (breast_cancer, diabetes)", "إضافة الداتاسيتات الحقيقية المدمجة"),
            "csv": ("[path]  Add your own CSV with interactive target/group picker", "[path]  إضافة ملف CSV خاص مع اختيار الأعمدة"),
            "size": ("<small|medium|large>  Scale synthetic row counts", "<small|medium|large>  تغيير حجم البيانات المولدة"),
            "clear": ("Clear all selected datasets", "مسح قائمة الداتاسيتات المختارة"),
        },
        "examples": [
            "/datasets",
            "/datasets all",
            "/datasets toggle fraud_imbalanced",
            "/datasets size small",
            "/datasets csv data\\my_customers.csv",
        ],
    },
    {
        "name": "/config",
        "cat": "data",
        "usage": "/config [show|reps|seed|temp|jobs|timeout|sandbox|sandbox_image|readme|lang|title|save|load]",
        "en": "Configure repetitions, seed, parallel jobs, sandbox, results path, or save/load JSON",
        "ar": "ضبط عدد التكرارات، البذرة، التوازي، مسار README، أو حفظ/تحميل الإعدادات",
        "subs": {
            "show": ("Display all active benchmark parameters", "عرض كافة الإعدادات الحالية"),
            "reps": ("<N>  Repetitions per dataset (default 2)", "<N>  عدد التكرارات لكل داتاسيت"),
            "seed": ("<N>  Base random seed for identical splits", "<N>  البذرة العشوائية لتثبيت البيانات"),
            "temp": ("<float>  Sampling temperature (default 0.2)", "Sampling temperature"),
            "max_tokens": ("<N>  Max output tokens per LLM call (default 16384)", "Max output tokens"),
            "jobs": ("<N>  Parallel worker threads (default 2)", "Parallel worker threads"),
            "timeout": ("<sec>  Per-script execution timeout (default 600)", "<sec>  مهلة تنفيذ كل سكربت بالثواني"),
            "sandbox": ("<none|docker>  Execution sandbox mode (default none)", "<none|docker>  وضع عزل تنفيذ الأكواد"),
            "sandbox_image": ("<image>  Docker image for --sandbox docker", "<image>  صورة دوكر لوضع العزل"),
            "readme": ("<path|none>  Markdown results path (default BENCHMARK_RESULTS.md; README.md to opt in)", "<path|none>  مسار نتائج Markdown (الافتراضي BENCHMARK_RESULTS.md؛ استخدم README.md للتحديث الاختياري)"),
            "lang": ("<ar|en>  Switch UI and report language", "<ar|en>  تبديل لغة الواجهة والتقرير"),
            "title": ("<text>  Set benchmark report title", "<text>  تغيير عنوان البنشمارك"),
            "save": ("[path]  Save config JSON (default bench_config.json)", "[path]  حفظ الإعدادات في ملف JSON"),
            "load": ("<path>  Load config JSON into the current session", "<path>  تحميل إعدادات من ملف JSON"),
        },
        "examples": [
            "/config reps 3",
            "/config readme ../README.md",
            "/config lang en",
            "/config save my_bench.json",
        ],
    },
    {
        "name": "/status",
        "cat": "data",
        "usage": "/status",
        "en": "Show full pre-flight overview: models, skill, datasets, and parity checks",
        "ar": "عرض ملخص الجاهزية الكامل قبل التشغيل (الموديلات، السكيل، الداتاسيتات)",
        "subs": {},
        "examples": ["/status"],
    },
    # Category: run
    {
        "name": "/run",
        "cat": "run",
        "usage": "/run [jobs=<N>] [readme=<path>]",
        "en": "Execute the paired benchmark on identical data & write BENCHMARK_RESULTS.md",
        "ar": "Execute the paired benchmark on identical data & write BENCHMARK_RESULTS.md",
        "subs": {},
        "examples": ["/run", "/run jobs=2", "/run readme=README.md"],
    },
    {
        "name": "/resume",
        "cat": "run",
        "usage": "/resume [run_dir] [retry]",
        "en": "Resume the last interrupted or errored benchmark run (skips finished cells)",
        "ar": "Resume the last interrupted or errored benchmark run",
        "subs": {
            "retry": ("Retry cells that had provider_error or harness_error", "Retry errored cells"),
        },
        "examples": ["/resume", "/resume retry", "/resume runs\\20261229-183946_SeniorDS-Skill-Benchmark retry"],
    },
    {
        "name": "/reset",
        "cat": "data",
        "usage": "/reset",
        "en": "Clear saved session state and reset to default models/datasets",
        "ar": "Clear saved session state and reset to defaults",
        "subs": {},
        "examples": ["/reset"],
    },
    {
        "name": "/selftest",
        "cat": "run",
        "usage": "/selftest [reps=<N>]",
        "en": "Run an instant offline demo (mock-careful vs mock-naive, no API needed)",
        "ar": "تشغيل تجربة أوفلاين فورية بالمحاكي للتحقق من كامل المنظومة بدون مفاتيح API",
        "subs": {},
        "examples": ["/selftest", "/selftest reps=2"],
    },
    {
        "name": "/report",
        "cat": "run",
        "usage": "/report [run_dir] [readme=<path>]",
        "en": "Render visual dashboard & re-write Markdown results (default BENCHMARK_RESULTS.md)",
        "ar": "عرض لوحة النتائج وإعادة توليد التقرير ونتائج Markdown (الافتراضي BENCHMARK_RESULTS.md)",
        "subs": {},
        "examples": ["/report", "/report runs\\20261229-170000_bench"],
    },
    {
        "name": "/history",
        "cat": "run",
        "usage": "/history",
        "en": "List completed benchmark runs in runs/ with paired verdicts",
        "ar": "استعراض سجل التشغيلات السابقة مع الفروقات والأحكام الإحصائية",
        "subs": {},
        "examples": ["/history"],
    },
    {
        "name": "/logs",
        "cat": "run",
        "usage": "/logs [run_dir] [tail=<N>]",
        "en": "Open the detailed run log in a pager, or show its last N lines",
        "ar": "Open detailed run logs",
        "subs": {},
        "examples": ["/logs", "/logs tail=120", "/logs runs\\20261229-170000_bench"],
    },
    {
        "name": "/help",
        "cat": "run",
        "usage": "/help [command]",
        "en": "Show all slash commands or detailed help for one command",
        "ar": "عرض شرح جميع الأوامر أو شرح تفصيلي لأمر محدد",
        "subs": {},
        "examples": ["/help", "/help models", "/help datasets"],
    },
    {
        "name": "/clear",
        "cat": "run",
        "usage": "/clear",
        "en": "Clear screen and redraw the welcome dashboard",
        "ar": "مسح الشاشة وإعادة رسم الواجهة الرئيسية",
        "subs": {},
        "examples": ["/clear"],
    },
    {
        "name": "/exit",
        "cat": "run",
        "usage": "/exit",
        "en": "Exit Skill-Bench interactive shell",
        "ar": "الخروج من واجهة Skill-Bench التفاعلية",
        "subs": {},
        "examples": ["/exit"],
    },
]

COMMAND_MAP = {c["name"]: c for c in COMMANDS_SPEC}


def make_console(record: bool = False, width: int | None = None, force_terminal: bool | None = None) -> Console:
    try:
        if os.name == "nt":
            import colorama
            colorama.just_fix_windows_console()
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    kwargs = {"highlight": False, "record": record, "legacy_windows": False}
    if width is not None:
        kwargs["width"] = width
        kwargs["height"] = 48
    if force_terminal is not None:
        kwargs["force_terminal"] = force_terminal
    return Console(**kwargs)


def contestant_readiness(c: Contestant) -> tuple[str, str]:
    """Quick non-blocking readiness indicator for a contestant card."""
    p = c.provider
    if p == "mock":
        return "● Offline Mock", AMBER
    if p == "ollama":
        return "● Local Ollama", EMERALD
    if p == "openai":
        base = str(c.options.get("base_url") or "https://api.openai.com/v1")
        if "localhost" in base or "127.0.0.1" in base:
            return "● Local Endpoint", EMERALD
        env_var = c.options.get("api_key_env", "OPENAI_API_KEY")
        return ("● API Key Set", EMERALD) if os.environ.get(env_var) else (f"▲ Set {env_var}", AMBER)
    if p == "anthropic":
        env_var = c.options.get("api_key_env", "ANTHROPIC_API_KEY")
        return ("● API Key Set", EMERALD) if os.environ.get(env_var) else (f"▲ Set {env_var}", AMBER)
    if p == "gemini":
        env_var = c.options.get("api_key_env", "GEMINI_API_KEY")
        return ("● API Key Set", EMERALD) if os.environ.get(env_var) else (f"▲ Set {env_var}", AMBER)
    if p == "cli":
        tpl = c.options.get("command") or PR.CLI_PRESETS.get(c.options.get("preset", ""), "")
        exe = tpl.split()[0] if tpl.split() else ""
        if exe and shutil.which(exe):
            return f"● CLI ({exe})", EMERALD
        return f"▲ CLI missing ({exe or '?'})", AMBER
    return "○ Unknown", MUTED


def pixel_mascot() -> Text:
    """Small original pixel owl mark for the Skill-Bench welcome screen."""
    rows = [
        ("       \u2584\u2584\u2584\u2584\u2584", "#38BDF8"),
        ("    \u2584\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2584", "#2DD4BF"),
        ("   \u2588\u2588\u2588\u25c9\u2588\u2588\u2588\u25c9\u2588\u2588\u2588", "#5EEAD4"),
        ("   \u2588\u2588\u2588\u2588\u2584\u2580\u2584\u2588\u2588\u2588\u2588", "#CCFBF1"),
        ("    \u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588", "#0EA5E9"),
        ("      \u2580\u2588\u2588 \u2588\u2588\u2580", "#2DD4BF"),
        ("       \u2580\u2580 \u2580\u2580", "#2563EB"),
    ]
    result = Text()
    for index, (line, color) in enumerate(rows):
        result.append(line, style=f"bold {color}")
        if index < len(rows) - 1:
            result.append("\n")
    return result

def render_gradient_banner(console: Console, compact: bool = False) -> None:
    if compact or console.width < 80:
        t = Text()
        t.append("  ◆ ", style=f"bold {CORAL}")
        t.append("SKILL", style=f"bold {BLUE}")
        t.append("-", style=f"bold {ICE}")
        t.append("BENCH", style=f"bold {SKY}")
        t.append(f"  v{__version__}", style=MUTED)
        t.append("  ·  Paired ML Skill Benchmark", style=SUBTLE)
        console.print(t)
        return
    banner = Text()
    for i, line in enumerate(BANNER_LINES):
        banner.append(line + ("\n" if i < len(BANNER_LINES) - 1 else ""), style=f"bold {BANNER_GRADIENT[i]}")
    console.print(banner)
    sub = Text()
    sub.append(f"v{__version__}", style=f"bold {SUBTLE}")
    sub.append("  ·  ", style=MUTED)
    sub.append("Paired ML Skill Benchmark", style=ICE)
    sub.append("  ·  ", style=MUTED)
    sub.append("Byte-Identical SHA-256 Data", style=EMERALD)
    sub.append("  ·  ", style=MUTED)
    sub.append("Deterministic Judge", style=SKY)
    console.print(sub)


def render_hero_dashboard(
    console: Console,
    cfg: BenchConfig,
    recent_runs: list[dict],
    skill_info: dict | None,
    cwd: Path,
    session_restored: bool = False,
) -> None:
    """Render a compact teal welcome dashboard with a clear setup and run overview."""
    from rich.align import Align

    render_gradient_banner(console)
    console.print()

    skill = Text()
    if skill_info:
        skill.append("ACTIVE SKILL\n", style=f"bold {EMERALD}")
        skill.append(skill_info["name"] + "\n", style=f"bold {ICE}")
        skill.append(f"{skill_info['chars']:,} chars | sha256:{skill_info['sha256'][:10]}\n", style=SUBTLE)
    else:
        skill.append("NO SKILL SELECTED\n", style=f"bold {AMBER}")
        skill.append("/skill pick  |  /skill set <path>\n", style=SUBTLE)
    skill.append("Senior mode  ", style=SUBTLE)
    skill.append("ON" if cfg.senior_mode else "OFF", style=f"bold {EMERALD if cfg.senior_mode else MUTED}")
    skill.append(f"     {len(cfg.datasets)} datasets x {cfg.repetitions} reps", style=SUBTLE)
    if session_restored:
        skill.append("\nSession restored", style=f"bold {EMERALD}")

    if cfg.readme_path:
        readme_path = Path(cfg.readme_path)
        if not readme_path.is_absolute():
            readme_path = cwd / readme_path
        skill.append("\nMarkdown  ", style=SUBTLE)
        skill.append(readme_path.name, style=ICE)
        skill.append("  | ready" if readme_path.exists() else "  | created on run",
                     style=EMERALD if readme_path.exists() else AMBER)
    else:
        skill.append("\nMarkdown  ", style=SUBTLE)
        skill.append("run dir only", style=MUTED)
    skill.append("\nWorkspace  ", style=SUBTLE)
    skill.append(str(cwd), style=MUTED)

    left = Group(
        Align.center(Text("Welcome to Skill-Bench", style=f"bold {TEXT}")),
        Text(""),
        Align.center(pixel_mascot()),
        Text(""),
        Panel(skill, title=f"[bold {SKY}]WORKSPACE[/]", border_style=BLUE,
              box=box.ROUNDED, padding=(0, 1)),
    )

    arena = Table(box=box.SIMPLE, expand=True, pad_edge=False, show_lines=True,
                  header_style=f"bold {SKY}", border_style=MUTED)
    arena.add_column("#", width=3, justify="right", style=BLUE, no_wrap=True)
    arena.add_column("CONTESTANT", style=f"bold {TEXT}", ratio=2)
    arena.add_column("ARM", width=12, no_wrap=True)
    arena.add_column("MODEL / PROVIDER", ratio=4)
    arena.add_column("STATUS", width=12)
    for index, contestant in enumerate(cfg.contestants, 1):
        ready, ready_color = contestant_readiness(contestant)
        if contestant.provider == "mock":
            ready, ready_color = "Mock", MUTED
        arena.add_row(
            f"{index:02d}",
            contestant.label,
            f"[{EMERALD}]WITH SKILL[/]" if contestant.use_skill else f"[{AMBER}]BASE[/]",
            f"{contestant.model}  [{MUTED}]| {contestant.provider}[/]",
            f"[{ready_color}]{ready}[/]",
        )
    if len(cfg.contestants) < 3:
        arena.add_row("--", "[dim]Open slot[/]", "", "[dim]/models add[/]", "")

    errs = cfg.validate()
    readiness = Text()
    if errs:
        readiness.append("SETUP NEEDS ATTENTION  ", style=f"bold {AMBER}")
        readiness.append(errs[0], style=TEXT)
    else:
        n_skill = sum(1 for contestant in cfg.contestants if contestant.use_skill)
        readiness.append("READY TO RUN  ", style=f"bold {EMERALD}")
        readiness.append(f"{len(cfg.contestants)} models | {n_skill} with skill | identical datasets", style=TEXT)

    actions = Table.grid(padding=(0, 1))
    actions.add_column(style=f"bold {BLUE}", width=13, no_wrap=True)
    actions.add_column(style=TEXT, ratio=1)
    actions.add_row("/models", "pick and compare 2 or 3 models")
    actions.add_row("/skill pick", "choose an installed skill")
    actions.add_row("/datasets", "choose shared datasets or a CSV")
    actions.add_row("/run", "start benchmark and write Markdown results")
    actions.add_row("/help", "browse commands and examples")

    recent = Table(box=box.SIMPLE, expand=True, pad_edge=False, border_style=MUTED)
    recent.add_column("RECENT RUN", style=TEXT, ratio=3)
    recent.add_column("PROGRESS / DELTA", justify="right", style=SKY)
    recent.add_column("STATUS", style=SUBTLE)
    for run in recent_runs[:2]:
        if run.get("incomplete"):
            progress = f"{run.get('done_cells', 0)}/{run.get('total_cells', 0)}"
            status = "resume available"
            color = AMBER
        else:
            diff = run.get("diff")
            progress = f"delta {diff:+.3f}" if diff is not None else "-"
            status = run.get("verdict", "complete")
            color = EMERALD if (diff or 0) >= 0 else ROSE
        recent.add_row(run.get("name", "run")[:38], f"[{color}]{progress}[/]", status)
    if not recent_runs:
        recent.add_row("No benchmark runs yet", "-", "try /selftest")

    right = Group(
        Panel(arena, title=f"[bold {SKY}]MODEL ARENA[/]", border_style=BLUE,
              box=box.ROUNDED, padding=(0, 1)),
        readiness,
        Panel(actions, title=f"[bold {SKY}]QUICK START[/]", border_style=MUTED,
              box=box.ROUNDED, padding=(0, 1)),
        Panel(recent, title=f"[bold {SKY}]RECENT ACTIVITY[/]", border_style=MUTED,
              box=box.ROUNDED, padding=(0, 1)),
    )

    dashboard = Table.grid(expand=True, padding=(0, 1))
    dashboard.add_column(ratio=4, min_width=32, vertical="middle")
    dashboard.add_column(ratio=7, min_width=52, vertical="top")
    dashboard.add_row(left, right)
    console.print(Panel(
        dashboard,
        title=f"[bold {SKY}] SKILL-BENCH  |  PAIRED EVALUATION [/]",
        title_align="left",
        border_style=BLUE,
        box=box.ROUNDED,
        padding=(1, 1),
        width=console.width,
        height=console.height - 12 if console.is_terminal and console.height >= 46 else None,
    ))

def render_models_arena(console: Console, cfg: BenchConfig) -> None:
    """Side-by-side rounded cards so the user sees ALL 2 or 3 selected models at once."""
    ar = False
    cards = []
    for idx, c in enumerate(cfg.contestants, 1):
        border = EMERALD if c.use_skill else AMBER
        pill = f"[bold {EMERALD}]● WITH SKILL[/]" if c.use_skill else f"[bold {AMBER}]○ WITHOUT SKILL[/]"
        r_lbl, r_col = contestant_readiness(c)
        body = Text.from_markup(
            f"{pill}\n\n"
            f"[{SUBTLE}]Model   :[/] [bold {ICE}]{c.model}[/]\n"
            f"[{SUBTLE}]Provider:[/] [{TEXT}]{c.provider}[/]\n"
            f"[{SUBTLE}]Label   :[/] [{SKY}]{c.label}[/]\n"
            f"[{SUBTLE}]Status  :[/] [{r_col}]{r_lbl}[/]"
        )
        if c.options:
            opts_s = ", ".join(f"{k}={v}" for k, v in c.options.items())
            body.append(f"\nOptions : {opts_s[:34]}", style=MUTED)
        cards.append(
            Panel(
                body,
                title=f"[bold {border}] #{idx} {c.label[:16]} [/]",
                border_style=border,
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    if len(cfg.contestants) < 3:
        placeholder = Text.from_markup(
            f"[{MUTED}]Optional 3rd slot\n\n"
            f"Run [/][bold {BLUE}]/models add[/][{MUTED}]\n"
            f"to add a 3rd model on\n"
            f"the exact same data.[/]"
        )
        cards.append(
            Panel(
                placeholder,
                title=f"[{MUTED}] #3 Empty [/]",
                border_style=MUTED,
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    console.print()
    row_grid = Table.grid(expand=True, padding=(0, 1))
    for _ in cards:
        row_grid.add_column(ratio=1)
    row_grid.add_row(*cards)
    console.print(row_grid)

    errs = cfg.validate()
    if not errs:
        n_sk = sum(1 for c in cfg.contestants if c.use_skill)
        n_no = len(cfg.contestants) - n_sk
        msg = (
            f"[bold {EMERALD}]● Arena ready:[/] {len(cfg.contestants)} contestants "
            f"({n_sk} with skill vs {n_no} without skill) — identical inputs guaranteed."
            if not ar else
            f"[bold {EMERALD}]● الحلبة جاهزة:[/] {len(cfg.contestants)} متنافسين "
            f"({n_sk} مع السكيل مقابل {n_no} بدون السكيل) — نفس البيانات للجميع."
        )
        console.print("  " + msg)
    else:
        console.print(f"  [bold {AMBER}]▲ Setup warning:[/] " + " · ".join(errs))

    quick = Text()
    quick.append("  Actions: ", style=SUBTLE)
    for cmd in ("/models pick", "/models pair <prov> <model>", "/models add", "/models edit <n>",
                "/models toggle <n>", "/models remove <n>", "/models discover"):
        quick.append(cmd, style=BLUE)
        quick.append("  ·  ", style=MUTED)
    console.print(quick)
    console.print()


def render_datasets_view(console: Console, cfg: BenchConfig) -> None:
    ar = False
    active_keys = {(d.get("kind"), d.get("name")): d for d in cfg.datasets}
    tbl = Table(
        title=f"[bold {BLUE}]Datasets Suite (Shared Identically Across All Models)[/]" if not ar
              else f"[bold {BLUE}]مجموعة الداتاسيتات (متطابقة تماماً لجميع الموديلات)[/]",
        box=box.SQUARE,
        border_style=MUTED,
        header_style=f"bold {SKY}",
        expand=True,
    )
    tbl.add_column("State", width=8)
    tbl.add_column("Name", style=f"bold {ICE}")
    tbl.add_column("Kind", width=10, style=SUBTLE)
    tbl.add_column("Task / Metric", style=TEXT)
    tbl.add_column("Planted Traps / Notes", style=SUBTLE)

    for name, (_, metric, desc) in D.SYNTHETIC.items():
        spec = active_keys.get(("synthetic", name))
        state = f"[bold {EMERALD}]● ON[/]" if spec else f"[{MUTED}]○ off[/]"
        sz = f" ({spec.get('size', 'medium')})" if spec else ""
        tbl.add_row(state, name + sz, "synthetic", metric, desc)
    for name, (metric, desc) in D.BUILTIN.items():
        spec = active_keys.get(("builtin", name))
        state = f"[bold {EMERALD}]● ON[/]" if spec else f"[{MUTED}]○ off[/]"
        tbl.add_row(state, name, "builtin", metric, desc)
    for d in cfg.datasets:
        if d.get("kind") == "csv":
            tbl.add_row(
                f"[bold {EMERALD}]● ON[/]",
                d.get("name") or Path(d["path"]).stem,
                "csv",
                f"{d.get('task_type', '?')} / {d.get('metric', '?')}",
                f"target={d.get('target')} path={d.get('path')}",
            )
    console.print()
    console.print(tbl)
    console.print(
        f"  [{SUBTLE}]Commands:[/] [{BLUE}]/datasets all[/]  ·  [{BLUE}]/datasets toggle <name>[/]  ·  "
        f"[{BLUE}]/datasets size <small|medium|large>[/]  ·  [{BLUE}]/datasets builtin[/]  ·  [{BLUE}]/datasets csv [path][/]\n"
    )


def render_help(console: Console, topic: str | None = None, lang: str = "en") -> None:
    """Store-CLI inspired categorized help screen or detailed single-command card."""
    ar = False
    console.print()
    if topic:
        key = topic if topic.startswith("/") else "/" + topic
        spec = COMMAND_MAP.get(key.lower())
        if not spec:
            console.print(f"[{ROSE}]Unknown command '{topic}'. Type /help to see all commands.[/]")
            return
        body = Text()
        body.append("Usage\n", style=f"bold {CORAL}")
        body.append(f"  {spec['usage']}\n\n", style=f"bold {ICE}")
        body.append("Description\n", style=f"bold {CORAL}")
        body.append(f"  {spec['ar'] if ar else spec['en']}\n", style=TEXT)
        if ar:
            body.append(f"  {spec['en']}\n", style=SUBTLE)
        if spec["subs"]:
            body.append("\nSubcommands\n", style=f"bold {CORAL}")
            for sk, (en_d, ar_d) in spec["subs"].items():
                body.append(f"  {spec['name']} {sk:<10s} ", style=f"bold {BLUE}")
                body.append(f"{ar_d if ar else en_d}\n", style=TEXT)
        if spec["examples"]:
            body.append("\nExamples\n", style=f"bold {CORAL}")
            for ex in spec["examples"]:
                body.append(f"  ❯ {ex}\n", style=EMERALD)
        console.print(Panel(body, title=f"[bold {BLUE}] Help: {spec['name']} [/]", border_style=BLUE,
                            box=box.ROUNDED, padding=(1, 2)))
        console.print()
        return

    render_gradient_banner(console, compact=False)
    console.print()
    usage = Text()
    usage.append("Usage: ", style=SUBTLE)
    usage.append("skillbench ", style=f"bold {BLUE}")
    usage.append("[shell|wizard|run|selftest|report|list|help]", style=SKY)
    usage.append("\n       ", style=SUBTLE)
    usage.append("Inside interactive shell, type ", style=SUBTLE)
    usage.append("/<command>", style=f"bold {EMERALD}")
    usage.append(" (press Tab or type / for live autocomplete)\n", style=MUTED)
    usage.append("       Use ", style=SUBTLE)
    usage.append("/help <command>", style=f"bold {BLUE}")
    usage.append(" for detailed syntax and examples.", style=SUBTLE)
    console.print(usage)
    console.print()

    sections = [
        ("arena", "Arena & Models Commands:" if not ar else "أوامر الموديلات والسكيل (Arena & Models):"),
        ("data", "Datasets & Config Commands:" if not ar else "أوامر الداتاسيتات والإعدادات (Datasets & Config):"),
        ("run", "Benchmark & Report Commands:" if not ar else "أوامر التشغيل والتقارير (Execution & Reports):"),
    ]
    for cat_key, heading in sections:
        console.print(f"[bold {BLUE}]{heading}[/]")
        tbl = Table(box=box.SQUARE, border_style=MUTED, header_style=f"bold {TEXT}", show_edge=True, expand=True)
        tbl.add_column("command", style=f"bold {SKY}", width=16, no_wrap=True)
        tbl.add_column("description", style=TEXT)
        for cmd in COMMANDS_SPEC:
            if cmd["cat"] == cat_key:
                desc = cmd["ar"] + f"  [{MUTED}]({cmd['en']})[/]" if ar else cmd["en"]
                tbl.add_row(cmd["name"], desc)
        console.print(tbl)
        console.print()


def render_discovery(
    console: Console,
    ollama_models: list[str],
    cli_tools: dict[str, str | None],
    env_keys: dict[str, bool],
    detected_skill: Path | None,
) -> None:
    tbl = Table(title=f"[bold {BLUE}]Environment Discovery[/]", box=box.ROUNDED, border_style=MUTED, expand=True)
    tbl.add_column("Category", style=f"bold {CORAL}", width=18)
    tbl.add_column("Status & Detected Targets", style=TEXT)

    sk = f"[bold {EMERALD}]● {detected_skill}[/]" if detected_skill else f"[{AMBER}]▲ Not auto-detected[/]"
    tbl.add_row("Default Skill", sk)
    ol = ", ".join(ollama_models) if ollama_models else f"[{MUTED}]none detected / Ollama server offline[/]"
    tbl.add_row("Ollama Models", ol)

    cli_parts = []
    for name, path in cli_tools.items():
        cli_parts.append(f"[{EMERALD}]● {name}[/]" if path else f"[{MUTED}]○ {name}[/]")
    tbl.add_row("CLI Agents", "   ".join(cli_parts))

    key_parts = []
    for env_name, ok in env_keys.items():
        key_parts.append(f"[{EMERALD}]● {env_name}[/]" if ok else f"[{MUTED}]○ {env_name}[/]")
    tbl.add_row("API Env Keys", "   ".join(key_parts))

    console.print()
    console.print(tbl)
    console.print()


def render_status(console: Console, cfg: BenchConfig, skill_info: dict | None, jobs: int) -> None:
    render_models_arena(console, cfg)
    tbl = Table(title=f"[bold {BLUE}]Benchmark Parameters[/]", box=box.ROUNDED, border_style=MUTED, expand=True)
    tbl.add_column("Setting", style=f"bold {SKY}", width=20)
    tbl.add_column("Value", style=TEXT)
    total_cells = len(cfg.datasets) * cfg.repetitions * len(cfg.contestants)
    tbl.add_row("Title", cfg.title)
    tbl.add_row("Skill", f"{skill_info['name']} ({skill_info['path']})" if skill_info else f"[{AMBER}]Not set[/]")
    tbl.add_row("Senior mode", f"[{EMERALD}]ON[/]" if cfg.senior_mode else f"[{MUTED}]OFF[/]")
    tbl.add_row("Datasets", ", ".join(d.get("name") or Path(d["path"]).stem for d in cfg.datasets) or "-")
    tbl.add_row("Repetitions × Seed", f"{cfg.repetitions} reps  ·  seed={cfg.seed}  ·  total cells={total_cells}")
    tbl.add_row("LLM / Execution", f"temperature={cfg.temperature}  ·  max_tokens={cfg.max_tokens}  ·  "
                                   f"timeout={cfg.exec_timeout_s}s  ·  jobs={jobs}")
    sandbox_txt = (
        f"[{EMERALD}]docker[/] ({cfg.sandbox_image}, cpus={cfg.sandbox_cpus}, "
        f"mem={cfg.sandbox_memory}, pids={cfg.sandbox_pids_limit})"
        if cfg.sandbox == "docker"
        else f"[{AMBER}]none (unsandboxed host execution)[/]"
    )
    tbl.add_row("Sandbox", sandbox_txt)
    tbl.add_row("Results MD", cfg.readme_path or "none (run dir only)")
    tbl.add_row("Language", cfg.lang)
    console.print(tbl)
    console.print()


def render_sandbox_warning(console: Console) -> None:
    """Display a prominent warning before executing model-generated code directly on the host."""
    msg = Text()
    msg.append("WARNING: UNSANDBOXED HOST EXECUTION\n\n", style=f"bold {ROSE}")
    msg.append(
        "Model-generated Python scripts will run directly on your host machine "
        "without container isolation.\n",
        style=TEXT,
    )
    msg.append("Static checks are NOT a security sandbox.\n\n", style=f"bold {AMBER}")
    msg.append("To isolate execution in a hardened Docker container (no network, read-only data, limits):\n", style=SUBTLE)
    msg.append("  /config sandbox docker", style=f"bold {EMERALD}")
    msg.append("   or pass   ", style=SUBTLE)
    msg.append("--sandbox docker", style=f"bold {EMERALD}")
    console.print()
    console.print(Panel(
        msg,
        title=f"[bold {AMBER}] SECURITY WARNING [/]",
        border_style=AMBER,
        box=box.ROUNDED,
        padding=(0, 2),
    ))
    console.print()


def render_history(console: Console, runs: list[dict]) -> None:
    if not runs:
        console.print(f"[{MUTED}]No runs found in runs/. Try /selftest or /run.[/]")
        return
    tbl = Table(title=f"[bold {BLUE}]Recent Benchmark Runs[/]", box=box.ROUNDED, border_style=MUTED, expand=True)
    tbl.add_column("#", style=MUTED, width=3)
    tbl.add_column("Run ID", style=f"bold {ICE}")
    tbl.add_column("Progress", justify="right", width=12)
    tbl.add_column("Paired Diff", justify="right", width=11)
    tbl.add_column("Verdict / Status", style=SKY)
    for idx, r in enumerate(runs, 1):
        done_c, tot_c = r.get("done_cells", 0), r.get("total_cells", 0)
        err_c = r.get("error_cells", 0)
        prog_s = f"[{EMERALD}]{done_c}/{tot_c}[/]" if not r.get("incomplete") else f"[{AMBER}]{done_c}/{tot_c}[/]"
        if err_c:
            prog_s += f" [{ROSE}]({err_c}err)[/]"
        diff = r.get("diff")
        d_s = f"[bold {EMERALD}]{diff:+.3f}[/]" if (diff or 0) > 0 else (
            f"[bold {ROSE}]{diff:+.3f}[/]" if (diff or 0) < 0 else "-"
        )
        status_s = f"[{AMBER}]incomplete (/resume)[/]" if r.get("incomplete") else r.get("verdict", "-")
        tbl.add_row(str(idx), r["name"], prog_s, d_s, status_s)
    console.print()
    console.print(tbl)
    console.print(
        f"  [{SUBTLE}]Tips:[/] [{BLUE}]/resume[/] [{SUBTLE}]to continue an incomplete/errored run  ·  [/]"
        f"[{BLUE}]/report runs/<run_id>[/] [{SUBTLE}]to view results.[/]\n"
    )


# --------------------------------------------------------------------------- Live Runner UI (Antigravity style)
class RichRunnerUI:
    """Full-width live benchmark panel; detailed events are stored in run.log."""

    def __init__(self, lang: str = "en", console: Console | None = None):
        self.lang = lang
        self.console = console or make_console()
        self.total_cells = 0
        self.done_cells = 0
        self.log_path: Path | None = None
        self.current = "Preparing paired datasets"
        self.prepared = False
        self.started = 0.0
        self.rows: list[tuple] = []
        self.scores: dict[str, list[float]] = {}
        self.arms: dict[str, bool] = {}
        self.live: Live | None = None
        self._cfg: BenchConfig | None = None

    def header(self, cfg: BenchConfig, run_dir: Path) -> None:
        self._cfg = cfg
        self.total_cells = len(cfg.datasets) * cfg.repetitions * len(cfg.contestants)
        self.log_path = run_dir / "run.log"
        self.started = time.monotonic()
        self.scores = {c.label: [] for c in cfg.contestants}
        self.arms = {c.label: c.use_skill for c in cfg.contestants}
        if self.console.is_terminal:
            self.console.clear()
        self.live = Live(self._render(), console=self.console, auto_refresh=False,
                         transient=False, vertical_overflow="visible")
        self.live.start(refresh=True)

    def _render(self):
        cfg = self._cfg
        if cfg is None:
            return Text("Preparing benchmark...")
        elapsed = time.monotonic() - self.started if self.started else 0.0
        remaining = max(0, self.total_cells - self.done_cells)
        average = elapsed / self.done_cells if self.done_cells else 0.0
        eta = f"{average * remaining:.0f}s" if self.done_cells else "estimating"

        filled = round(36 * self.done_cells / max(1, self.total_cells))
        progress_bar = Text()
        progress_bar.append("=" * filled, style=EMERALD)
        progress_bar.append("-" * (36 - filled), style=MUTED)
        progress = Table.grid(expand=True, padding=(0, 1))
        progress.add_column(width=13, no_wrap=True)
        progress.add_column(ratio=1)
        progress.add_column(width=24, justify="right", no_wrap=True)
        progress.add_row(
            Text("PROGRESS", style=f"bold {SKY}"),
            progress_bar,
            f"{self.done_cells}/{self.total_cells}  {self.done_cells * 100 // max(1, self.total_cells)}%",
        )

        task = Text()
        task.append("CURRENT TASK  ", style=f"bold {SKY}")
        task.append(self.current[:100], style=TEXT)
        task.append(f"     ETA {eta}  |  ELAPSED {elapsed:.0f}s", style=SUBTLE)
        material = Text()
        material.append("DATASETS  ", style=f"bold {EMERALD if self.prepared else MUTED}")
        material.append("SHA-256 verified and shared" if self.prepared else "materialising identical inputs",
                        style=TEXT if self.prepared else SUBTLE)

        results = Table(box=box.SIMPLE, expand=True, pad_edge=False, show_lines=False,
                        header_style=f"bold {SKY}", border_style=MUTED)
        results.add_column("STATE", width=8, no_wrap=True)
        results.add_column("DATASET", ratio=2)
        results.add_column("REP", width=5, justify="right")
        results.add_column("MODEL", ratio=2)
        results.add_column("ARM", width=10, no_wrap=True)
        results.add_column("SCORE", width=8, justify="right")
        results.add_column("METRIC", width=16)
        results.add_column("TRAPS", width=7, justify="right")
        results.add_column("TIME", width=8, justify="right")
        for row in self.rows[-8:]:
            results.add_row(*row)

        skill_vals = [value for label, values in self.scores.items() if self.arms.get(label) for value in values]
        base_vals = [value for label, values in self.scores.items() if not self.arms.get(label) for value in values]
        summary = Text()
        if skill_vals or base_vals:
            skill_mean = sum(skill_vals) / len(skill_vals) if skill_vals else None
            base_mean = sum(base_vals) / len(base_vals) if base_vals else None
            summary.append("SKILL avg ", style=f"bold {EMERALD}")
            summary.append(f"{skill_mean:.3f}" if skill_mean is not None else "-", style=TEXT)
            summary.append("   BASE avg ", style=f"bold {BLUE}")
            summary.append(f"{base_mean:.3f}" if base_mean is not None else "-", style=TEXT)
            if skill_mean is not None and base_mean is not None:
                delta = skill_mean - base_mean
                summary.append(f"   delta {delta:+.3f}", style=f"bold {EMERALD if delta >= 0 else ROSE}")
            summary.append(f"   |   n={len(skill_vals) + len(base_vals)} cells", style=SUBTLE)
        else:
            summary.append("Waiting for the first paired result...", style=SUBTLE)

        footer = Text()
        footer.append(f"Models {len(cfg.contestants)}  |  Skill ", style=SUBTLE)
        footer.append(Path(cfg.skill_path).name if cfg.skill_path else "not set", style=ICE)
        footer.append(f"  |  Datasets {len(cfg.datasets)} x {cfg.repetitions}", style=SUBTLE)
        footer.append("  |  Ctrl+C stop  |  /logs details", style=SUBTLE)

        content = Group(
            Text(f"Skill-Bench v{__version__}  |  Running paired benchmark", style=f"bold {SKY}"),
            Text(cfg.title, style=f"bold {TEXT}"),
            Text(""),
            progress,
            task,
            material,
            Rule(style=MUTED),
            results,
            Rule(style=MUTED),
            summary,
            Rule(style=MUTED),
            footer,
        )
        return Panel(content, border_style=BLUE, box=box.ROUNDED, padding=(0, 2),
                     width=self.console.width,
                     height=self.console.height if self.console.is_terminal else None)

    def event(self, kind: str, msg: str) -> None:
        if kind == "info":
            self.current = "Loading selected skill"
        elif kind == "ready":
            self.prepared = True
            self.current = "Dispatching model jobs"
        elif kind == "start":
            self.current = msg
        if self.live:
            self.live.update(self._render(), refresh=True)

    def cell_done(self, done: int, total: int, rec: dict, c: Contestant, wall_s: float) -> None:
        status = rec.get("status", "?")
        score = rec.get("score") or {}
        value = score.get("total")
        if status == "ok" and value is not None:
            state, color, score_text = "DONE", EMERALD, f"{value:.3f}"
            self.scores.setdefault(c.label, []).append(float(value))
            metric_value = score.get("metric_value")
            metric_text = (f"{score.get('metric', '-')} {metric_value:.3f}"
                           if metric_value is not None else score.get("metric", "-"))
            checks = score.get("trap_checks") or {}
            trap_text = f"{sum(1 for v in checks.values() if v >= 0.99)}/{len(checks)}" if checks else "-"
        else:
            state = "ERROR" if status in ("provider_error", "harness_error") else "FAIL"
            color = AMBER if state == "ERROR" else ROSE
            score_text, metric_text, trap_text = "-", status, "-"
        self.done_cells = done
        self.current = f"Finished {rec.get('dataset', '-')} rep{rec.get('rep', 0)} / {c.label}"
        arm = "SKILL" if c.use_skill else "BASE"
        self.rows.append((
            f"[{color}]{state}[/]",
            rec.get("dataset", "-"),
            str(rec.get("rep", 0)),
            c.label,
            f"[{EMERALD if c.use_skill else AMBER}]{arm}[/]",
            f"[bold {ICE}]{score_text}[/]",
            metric_text,
            trap_text,
            f"{wall_s:.1f}s",
        ))
        if self.live:
            self.live.update(self._render(), refresh=True)

    def finish(self) -> None:
        if self.live:
            self.current = "Benchmark run finished"
            self.live.update(self._render(), refresh=True)
            self.live.stop()
            self.live = None


def _score_bar_rich(value: float | None, color: str, width: int = 24) -> Text:
    t = Text()
    if value is None:
        t.append("░" * width, style=MUTED)
        return t
    v = max(0.0, min(1.0, float(value)))
    filled = int(round(v * width))
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style=MUTED)
    return t


def render_summary_dashboard(console: Console, summary: dict, artifacts: dict, lang: str = "en") -> None:
    """Rich final benchmark results dashboard (Limitations first, then Scoreboard, Paired, Per-Dataset)."""
    ar = False
    console.print()


    console.print(Rule(f"[bold {BLUE}] {'النتائج النهائية' if ar else 'BENCHMARK RESULTS'} [/]", style=BLUE))

    # 1. Limitations & Worst Slice FIRST
    lim_lines = Text()
    if summary.get("worst_slice"):
        ws = summary["worst_slice"]
        lim_lines.append("▲ ", style=f"bold {AMBER}")
        lim_lines.append("أسوأ شريحة مسجلة: " if ar else "Worst recorded slice: ", style=f"bold {TEXT}")
        lim_lines.append(f"{ws['contestant']} on {ws['dataset']} ({ws['total_mean']:.3f})\n", style=AMBER)
    lim_lines.append(
        "• النتائج تقيس توليد سكربت واحد غير تفاعلي على داتاسيتات متطابقة (SHA-256).\n" if ar else
        "• Scores measure single-script unattended generation on byte-identical SHA-256 datasets.\n",
        style=SUBTLE,
    )
    if any(c["provider"] == "mock" for c in summary["contestants"]):
        lim_lines.append("• Contains offline mock contestant(s) for harness testing.\n", style=AMBER)
    console.print(Panel(
        lim_lines,
        title=f"[bold {AMBER}] {'القيود وأسوأ شريحة (Limitations First)' if ar else 'Limitations & Worst Slice'} [/]",
        border_style=AMBER,
        box=box.ROUNDED,
        padding=(0, 2),
    ))

    # 2. Visual Scoreboard Bars
    sb = Table.grid(padding=(0, 2))
    sb.add_column(style=f"bold {TEXT}", min_width=16)
    sb.add_column(width=12)
    sb.add_column(width=26)
    sb.add_column(justify="right", width=7)
    sb.add_column(style=SUBTLE)
    for c in summary["contestants"]:
        col = EMERALD if c["use_skill"] else AMBER
        pill = f"[bold {EMERALD}]● SKILL[/]" if c["use_skill"] else f"[bold {AMBER}]○ BASE [/]"
        val = c["total_mean"]
        ci = c["total_ci"]
        ci_s = f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else ""
        sb.add_row(
            c["label"],
            pill,
            _score_bar_rich(val, col, width=24),
            f"[bold {col}]{val:.3f}[/]" if val is not None else "-",
            ci_s,
        )
    console.print(Panel(
        sb,
        title=f"[bold {CORAL}] {'لوحة النتائج (0.000 – 1.000)' if ar else 'Scoreboard (0.000 – 1.000)'} [/]",
        border_style=CORAL,
        box=box.ROUNDED,
        padding=(1, 2),
    ))

    # 3. Contestants Breakdown Table
    ct = Table(box=box.ROUNDED, border_style=MUTED, header_style=f"bold {SKY}", expand=True)
    for col_name, just in [
        ("Contestant", "left"), ("Model", "left"), ("Skill", "center"),
        ("Total", "right"), ("Perf", "right"), ("Traps", "right"),
        ("Calib", "right"), ("Report", "right"), ("Valid", "right"),
    ]:
        ct.add_column(col_name, justify=just)
    for c in summary["contestants"]:
        cm = c["components_mean"]
        fmt = lambda v: f"{v:.3f}" if v is not None else "-"
        ct.add_row(
            f"[bold {TEXT}]{c['label']}[/]",
            f"[{ICE}]{c['model'][:22]}[/]",
            f"[{EMERALD}]Yes[/]" if c["use_skill"] else f"[{AMBER}]No[/]",
            f"[bold]{fmt(c['total_mean'])}[/]",
            fmt(cm["performance"]),
            fmt(cm["traps"]),
            fmt(cm["calibration"]),
            fmt(cm["reporting"]),
            f"{c['n_valid_predictions']}/{c['n_scored']}",
        )
    console.print(ct)

    # 4. Paired Comparison Table
    pt = Table(
        title=f"[bold {BLUE}]{'المقارنة المقترنة (نفس البيانات)' if ar else 'Paired Comparison (Same Data Units)'}[/]",
        box=box.ROUNDED,
        border_style=MUTED,
        header_style=f"bold {SKY}",
        expand=True,
    )
    pt.add_column("Pair (Skill vs Base)", style=f"bold {TEXT}")
    pt.add_column("Mean Diff", justify="right")
    pt.add_column("95% Cluster CI", justify="right", style=SUBTLE)
    pt.add_column("n (ds)", justify="right")
    pt.add_column("W/T/L", justify="right")
    pt.add_column("Wilcoxon p", justify="right")
    pt.add_column("Verdict")
    for p in summary["paired"]:
        t = p["total"]
        md = t["mean_diff"]
        v = t["verdict"]
        v_col = EMERALD if v == "a_higher" else ROSE if v == "b_higher" else AMBER
        pt.add_row(
            f"{p['a_label']} vs {p['b_label']}",
            f"[bold {v_col}]{md:+.3f}[/]" if md is not None else "-",
            f"[{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}]" if t["ci_lo"] is not None else "-",
            f"{t['n_units']} ({t['n_datasets']})",
            f"{t['wins']}/{t['ties']}/{t['losses']}",
            f"{t['wilcoxon_p']:.4f}" if t["wilcoxon_p"] is not None else "-",
            f"[bold {v_col}]{v}[/]",
        )
    console.print(pt)

    # 5. Per-Dataset Table
    dt = Table(
        title=f"[bold {BLUE}]{'النتائج حسب الداتاسيت' if ar else 'Per-Dataset Breakdown'}[/]",
        box=box.ROUNDED,
        border_style=MUTED,
        header_style=f"bold {SKY}",
        expand=True,
    )
    dt.add_column("Dataset", style=f"bold {ICE}")
    dt.add_column("Metric", style=SUBTLE)
    dt.add_column("Traps", style=SUBTLE)
    for c in summary["contestants"]:
        dt.add_column(c["label"], justify="right")
    dt.add_column("SHA-256", style=MUTED)
    for ds in summary["per_dataset"]:
        vals = []
        for c in summary["contestants"]:
            st = ds["contestants"][c["label"]]
            ts = f"{st['total_mean']:.3f}" if st["total_mean"] is not None else "-"
            ms = f"{st['metric_mean']:.3f}" if st["metric_mean"] is not None else "-"
            vals.append(f"{ts} ({ms})")
        dt.add_row(
            ds["dataset"],
            ds["metric"],
            ", ".join(ds["truth_issues"]) or "-",
            *vals,
            ds["public_sha256_rep0"].get("train.csv", "")[:10],
        )
    console.print(dt)

    # 6. Outputs panel
    out_t = Text.from_markup(
        f"[bold {EMERALD}]●[/] [{SUBTLE}]Full report  :[/] [{ICE}]{artifacts['report_md']}[/]\n"
        f"[bold {EMERALD}]●[/] [{SUBTLE}]JSON summary :[/] [{ICE}]{artifacts['summary_json']}[/]\n"
        f"[bold {EMERALD}]●[/] [{SUBTLE}]Results MD   :[/] [{ICE}]{artifacts['readme'] or 'skipped'}[/] [{MUTED}]({artifacts['readme_action']})[/]"
    )
    console.print(Panel(out_t, title=f"[bold {EMERALD}] Artifacts Saved [/]", border_style=EMERALD,
                        box=box.ROUNDED, padding=(0, 2)))
    console.print()


def render_run_complete(console: Console, summary: dict, artifacts: dict) -> None:
    """Show the short run result card; users can open /report for the full analysis."""
    if console.is_terminal:
        console.clear()
    scoreboard = Table(box=box.SIMPLE, expand=True, pad_edge=False, header_style=f"bold {SKY}")
    scoreboard.add_column("MODEL", style=f"bold {TEXT}", ratio=2)
    scoreboard.add_column("ARM", width=12)
    scoreboard.add_column("MEAN SCORE", justify="right", width=12)
    scoreboard.add_column("VALID", justify="right", width=10)
    for contestant in summary.get("contestants", []):
        arm = "SKILL" if contestant.get("use_skill") else "BASE"
        color = EMERALD if arm == "SKILL" else AMBER
        mean = contestant.get("total_mean")
        scoreboard.add_row(
            contestant.get("label", "-"),
            f"[{color}]{arm}[/]",
            f"{mean:.3f}" if mean is not None else "-",
            f"{contestant.get('n_valid_predictions', 0)}/{contestant.get('n_scored', 0)}",
        )

    compare = Text()
    pairs = summary.get("paired", [])
    if pairs:
        pair = pairs[0]
        total = pair.get("total", {})
        delta = total.get("mean_diff")
        compare.append("PAIRED RESULT  ", style=f"bold {SKY}")
        compare.append(f"{pair.get('a_label', '-')} vs {pair.get('b_label', '-')}  ", style=TEXT)
        compare.append(f"delta {delta:+.3f}" if delta is not None else "delta unavailable",
                       style=f"bold {EMERALD if (delta or 0) >= 0 else ROSE}")
        compare.append(f"  |  {total.get('verdict', '-')}  |  n={total.get('n_units', 0)}", style=SUBTLE)
    else:
        compare.append("No paired scores were available.", style=AMBER)

    outputs = Table.grid(padding=(0, 1))
    outputs.add_column(style=f"bold {SKY}", width=12, no_wrap=True)
    outputs.add_column(style=SUBTLE, ratio=1)
    outputs.add_row("REPORT", artifacts.get("report_md", "-"))
    outputs.add_row("RESULTS MD", artifacts.get("readme") or "skipped")
    outputs.add_row("DETAIL LOG", str(Path(artifacts.get("report_md", "-")).with_name("run.log")))
    content = Group(
        Text("Benchmark complete", style=f"bold {EMERALD}"),
        Text(summary.get("title", "Skill-Bench paired benchmark"), style=f"bold {TEXT}"),
        Text(""),
        scoreboard,
        Rule(style=MUTED),
        compare,
        Text(""),
        outputs,
        Text(""),
        Text("Use /report for the full breakdown, or /logs for detailed execution events.",
             style=SUBTLE),
    )
    console.print(Panel(content, title=f"[bold {SKY}] RUN COMPLETE [/]",
                        border_style=BLUE, box=box.ROUNDED, padding=(1, 2),
                        width=console.width))
