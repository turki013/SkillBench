"""Interactive TUI REPL shell with live slash-command autocomplete (Claude Code / Antigravity style)."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style as PTStyle
from rich.console import Console
from rich.rule import Rule

from . import datasets as D
from . import prompts as P
from . import providers as PR
from . import report as R
from . import runner as RN
from . import theme as TH
from . import ui as UI
from .config import DEFAULT_RESULTS_PATH, BenchConfig, Contestant, normalize_readme_path

PT_THEME = PTStyle.from_dict({
    "prompt": "bold #E07A5F",
    "completion-menu": "bg:#18181B #CBD5E1",
    "completion-menu.completion": "bg:#18181B #93C5FD",
    "completion-menu.completion.current": "bg:#27272A bold #A5B4FC",
    "completion-menu.meta.completion": "bg:#18181B #94A3B8",
    "completion-menu.meta.completion.current": "bg:#27272A #E2E8F0",
    "scrollbar.background": "bg:#18181B",
    "scrollbar.button": "bg:#475569",
    "bottom-toolbar": "bg:#0F172A #94A3B8",
    "bottom-toolbar.text": "#94A3B8",
})


class SlashCompleter(Completer):
    """Live slash-command and subcommand autocomplete matching Claude Code's command palette."""

    def __init__(self, shell: "BenchShell"):
        self.shell = shell

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text:
            if complete_event.completion_requested:
                yield from self._yield_root("")
            return
        if not text.startswith("/"):
            return

        parts = text.split()
        trailing_space = text.endswith(" ")

        # Root command completion: "/", "/mo", etc.
        if len(parts) == 1 and not trailing_space:
            yield from self._yield_root(parts[0])
            return

        cmd = parts[0].lower()
        sub_prefix = "" if trailing_space else parts[-1]
        arg_pos = len(parts) if trailing_space else len(parts) - 1

        # Subcommand completions (arg_pos == 1)
        if arg_pos == 1:
            spec = TH.COMMAND_MAP.get(cmd)
            if spec and spec["subs"]:
                for sk, (en_d, _ar_d) in spec["subs"].items():
                    if sk.startswith(sub_prefix.lower()):
                        yield Completion(sk, start_position=-len(sub_prefix), display=sk, display_meta=en_d)
                return
            if cmd == "/help":
                for s in TH.COMMANDS_SPEC:
                    bare = s["name"].lstrip("/")
                    if bare.startswith(sub_prefix.lower()):
                        yield Completion(bare, start_position=-len(sub_prefix), display=bare, display_meta=s["en"])
                return

        # Context-aware 2nd argument completions
        if arg_pos == 2:
            sub = parts[1].lower()
            if cmd == "/models" and sub in ("pair", "preset", "add"):
                for prov, desc in PR.PROVIDERS.items():
                    if prov.startswith(sub_prefix.lower()):
                        yield Completion(prov, start_position=-len(sub_prefix), display=prov, display_meta=desc)
            elif cmd == "/models" and sub in ("edit", "toggle", "remove"):
                for i, c in enumerate(self.shell.cfg.contestants, 1):
                    si = str(i)
                    if si.startswith(sub_prefix):
                        yield Completion(si, start_position=-len(sub_prefix), display=si, display_meta=c.display)
            elif cmd == "/datasets" and sub == "toggle":
                all_ds = list(D.SYNTHETIC.keys()) + list(D.BUILTIN.keys())
                for name in all_ds:
                    if name.startswith(sub_prefix.lower()):
                        meta = D.SYNTHETIC[name][2] if name in D.SYNTHETIC else D.BUILTIN[name][1]
                        yield Completion(name, start_position=-len(sub_prefix), display=name, display_meta=meta)
            elif cmd == "/datasets" and sub == "size":
                for sz, meta in (("small", "0.5x rows (fast)"), ("medium", "1.0x rows"), ("large", "2.0x rows")):
                    if sz.startswith(sub_prefix.lower()):
                        yield Completion(sz, start_position=-len(sub_prefix), display=sz, display_meta=meta)
            elif cmd == "/skill" and sub == "senior":
                for opt in ("on", "off"):
                    if opt.startswith(sub_prefix.lower()):
                        yield Completion(opt, start_position=-len(sub_prefix), display=opt)
            elif cmd == "/skill" and sub == "pick":
                for item in P.discover_skills():
                    label = Path(item["path"]).name
                    if label.casefold().startswith(sub_prefix.casefold()):
                        yield Completion(label, start_position=-len(sub_prefix), display=label,
                                         display_meta=item["path"])
            elif cmd == "/config" and sub == "lang":
                for opt, meta in (("en", "English report (default)"), ("ar", "Arabic Markdown report")):
                    if opt.startswith(sub_prefix.lower()):
                        yield Completion(opt, start_position=-len(sub_prefix), display=opt, display_meta=meta)
            elif cmd == "/config" and sub == "sandbox":
                for opt, meta in (
                    ("none", "Unsandboxed host execution (default)"),
                    ("docker", "Hardened Docker container (no network, ro data)"),
                ):
                    if opt.startswith(sub_prefix.lower()):
                        yield Completion(opt, start_position=-len(sub_prefix), display=opt, display_meta=meta)
            elif cmd == "/resume":
                if "retry".startswith(sub_prefix.lower()):
                    yield Completion("retry", start_position=-len(sub_prefix), display="retry",
                                     display_meta="Retry errored cells (provider_error / harness_error)")
                for r in scan_recent_runs(self.shell.base_dir, self.shell.cfg.out_dir, limit=8):
                    rel = f"{self.shell.cfg.out_dir}/{r['name']}"
                    if rel.startswith(sub_prefix) or r["name"].startswith(sub_prefix):
                        meta = f"{r['done_cells']}/{r['total_cells']} ({'incomplete' if r['incomplete'] else r['verdict']})"
                        yield Completion(rel, start_position=-len(sub_prefix), display=rel, display_meta=meta)

    def _yield_root(self, prefix: str):
        low = prefix.lower()
        for spec in TH.COMMANDS_SPEC:
            if spec["name"].startswith(low):
                yield Completion(
                    spec["name"],
                    start_position=-len(prefix),
                    display=spec["name"],
                    display_meta=spec["en"],
                )


def scan_recent_runs(base_dir: Path, out_dir: str = "runs", limit: int = 8) -> list[dict]:
    root = base_dir / out_dir
    if not root.is_dir():
        return []
    found = []
    for run_path in sorted(root.iterdir(), reverse=True):
        if not run_path.is_dir():
            continue
        cfg_file = run_path / "config.json"
        if not cfg_file.is_file():
            continue
        try:
            rcfg = BenchConfig.load(cfg_file)
            total_cells = len(rcfg.datasets) * rcfg.repetitions * len(rcfg.contestants)
            cell_files = list((run_path / "cells").glob("*/*/*/cell.json")) if (run_path / "cells").is_dir() else []
            herr_files = list((run_path / "cells").glob("*/*/*/harness_error.json")) if (run_path / "cells").is_dir() else []
            err_cells = len(herr_files)
            for cf in cell_files:
                try:
                    cdata = json.loads(cf.read_text(encoding="utf-8"))
                    if cdata.get("status") in ("provider_error", "harness_error"):
                        err_cells += 1
                except Exception:  # noqa: BLE001
                    pass
            sf = run_path / "summary.json"
            diff = None
            verdict = "-"
            title = rcfg.title
            incomplete = not sf.is_file() or len(cell_files) < total_cells
            if sf.is_file():
                data = json.loads(sf.read_text(encoding="utf-8"))
                paired = data.get("paired") or []
                diff = paired[0]["total"]["mean_diff"] if paired else None
                verdict = paired[0]["total"]["verdict"] if paired else "-"
                title = data.get("title", title)
            found.append({
                "name": run_path.name,
                "path": str(run_path),
                "title": title,
                "diff": diff,
                "verdict": verdict,
                "done_cells": len(cell_files),
                "total_cells": total_cells,
                "error_cells": err_cells,
                "incomplete": incomplete,
            })
        except Exception:  # noqa: BLE001
            continue
        if len(found) >= limit:
            break
    return found


def discover_environment() -> tuple[list[str], dict[str, str | None], dict[str, bool], Path | None]:
    ollama = PR.list_ollama_models()
    cli_tools = {k: shutil.which(v.split()[0]) for k, v in PR.CLI_PRESETS.items()}
    env_keys = {k: bool(os.environ.get(k)) for k in (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY"
    )}
    skill = P.find_default_skill()
    return ollama, cli_tools, env_keys, skill


SESSION_FILENAME = ".skillbench_session.json"


def _same_skill_path(configured: str | None, skill_dir: str) -> bool:
    if not configured:
        return False
    path = Path(configured).expanduser()
    skill_file = path / "SKILL.md" if path.is_dir() else path
    return skill_file.resolve() == (Path(skill_dir) / "SKILL.md").resolve()


class BenchShell:
    """Interactive slash-command benchmark workbench with automatic session persistence."""

    def __init__(
        self,
        cfg: BenchConfig | None = None,
        base_dir: Path | None = None,
        console: Console | None = None,
        jobs: int = 2,
        restore_session: bool = True,
    ):
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.console = console or TH.make_console()
        self.jobs = max(1, jobs)
        self.last_run_dir: str | None = None
        self.session_restored = False
        self.cfg = cfg if cfg is not None else self._load_or_default_config(restore_session)
        self._skill_cache: dict | None = None
        self._sandbox_warning_shown = False
        self._refresh_skill_cache()

    @property
    def session_file(self) -> Path:
        return self.base_dir / SESSION_FILENAME

    def save_session(self) -> None:
        from datetime import datetime
        try:
            payload = {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "jobs": self.jobs,
                "last_run_dir": self.last_run_dir,
                "config": self.cfg.to_dict(),
            }
            self.session_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _load_or_default_config(self, restore_session: bool) -> BenchConfig:
        if restore_session and self.session_file.is_file():
            try:
                data = json.loads(self.session_file.read_text(encoding="utf-8"))
                cfg = BenchConfig.from_dict(data["config"])
                self.jobs = max(1, int(data.get("jobs", self.jobs)))
                self.last_run_dir = data.get("last_run_dir")
                self.session_restored = True
                return cfg
            except Exception:  # noqa: BLE001
                pass
        return self._default_config()

    def _default_config(self) -> BenchConfig:
        saved = self.base_dir / "bench_config.json"
        if saved.is_file():
            try:
                return BenchConfig.load(saved)
            except Exception:  # noqa: BLE001
                pass
        skill = P.find_default_skill()
        skill_path = str(skill) if skill else None
        return BenchConfig(
            contestants=[
                Contestant("model_skill", "mock", "mock-careful", True),
                Contestant("model_base", "mock", "mock-naive", False),
            ],
            datasets=[{"kind": "synthetic", "name": k, "size": "medium"} for k in D.SYNTHETIC],
            repetitions=2,
            seed=20261228,
            skill_path=skill_path,
            readme_path=DEFAULT_RESULTS_PATH,
            lang="en",
            title="SeniorDS Skill Benchmark",
        )

    def _refresh_skill_cache(self) -> None:
        if not self.cfg.skill_path:
            self._skill_cache = None
            return
        try:
            self._skill_cache = P.load_skill(self.cfg.skill_path, self.cfg.skill_refs)
        except Exception:  # noqa: BLE001
            self._skill_cache = None

    def _toolbar_text(self) -> str:
        n_sk = sum(1 for c in self.cfg.contestants if c.use_skill)
        n_no = len(self.cfg.contestants) - n_sk
        sk_ok = self._skill_cache["name"] if self._skill_cache else "not set"
        return (
            f" Models: {len(self.cfg.contestants)} ({n_sk}● skill / {n_no}○ base)  │  "
            f"Skill: {sk_ok}  │  Datasets: {len(self.cfg.datasets)}×{self.cfg.repetitions}  │  "
            f"Type / for commands · Tab · /help · /exit "
        )

    def render_welcome(self) -> None:
        recent = scan_recent_runs(self.base_dir, self.cfg.out_dir, limit=3)
        TH.render_hero_dashboard(
            self.console, self.cfg, recent, self._skill_cache, self.base_dir,
            session_restored=self.session_restored,
        )

    # ------------------------------------------------------------------ interactive loop
    def run_loop(self) -> int:
        if self.console.is_terminal:
            self.console.clear()
        self.render_welcome()
        session = PromptSession(
            completer=SlashCompleter(self),
            complete_while_typing=True,
            complete_style=CompleteStyle.COLUMN,
            history=InMemoryHistory(),
            style=PT_THEME,
            reserve_space_for_menu=8,
        )
        while True:
            try:
                self.console.print(Rule(style=TH.MUTED))
                line = session.prompt(
                    [("class:prompt", "❯ ")],
                    bottom_toolbar=self._toolbar_text,
                )
            except KeyboardInterrupt:
                self.console.print(f"[{TH.MUTED}]Use /exit or Ctrl+D to quit.[/]")
                continue
            except EOFError:
                self.console.print(f"[{TH.MUTED}]Goodbye.[/]")
                return 0
            if not self.execute(line):
                return 0

    # ------------------------------------------------------------------ command dispatcher
    def execute(self, raw: str) -> bool:
        line = (raw or "").strip()
        if not line:
            return True
        if line == "?":
            line = "/help"
        elif not line.startswith("/"):
            first = line.split()[0].lower()
            if ("/" + first) in TH.COMMAND_MAP or first in ("model", "data", "runs", "quit"):
                line = "/" + line
            else:
                self.console.print(
                    f"[{TH.AMBER}]Hint:[/] type [{TH.BLUE}]/[/] to browse commands, "
                    f"[{TH.BLUE}]/help[/] for full reference, or [{TH.BLUE}]/models[/] to pick models."
                )
                return True

        try:
            tokens = shlex.split(line, posix=(os.name != "nt"))
        except ValueError as e:
            self.console.print(f"[{TH.ROSE}]Parse error: {e}[/]")
            return True

        cmd = tokens[0].lower()
        args = tokens[1:]

        # Friendly aliases
        aliases = {"/model": "/models", "/data": "/datasets", "/runs": "/history", "/quit": "/exit", "/q": "/exit"}
        cmd = aliases.get(cmd, cmd)

        if cmd == "/exit":
            self.save_session()
            self.console.print(f"[{TH.MUTED}]Session saved. Run skillbench anytime to continue.[/]")
            return False
        if cmd == "/reset":
            if self.session_file.is_file():
                self.session_file.unlink()
            self.last_run_dir = None
            self.session_restored = False
            self.cfg = self._default_config()
            self._refresh_skill_cache()
            self.console.print(f"  [bold {TH.EMERALD}]● Session reset to defaults.[/]")
            TH.render_models_arena(self.console, self.cfg)
            return True
        if cmd == "/clear":
            self.console.clear()
            self.render_welcome()
            return True
        if cmd == "/help":
            TH.render_help(self.console, args[0] if args else None, lang=self.cfg.lang)
            return True
        if cmd == "/models":
            self._cmd_models(args)
            self.save_session()
            return True
        if cmd == "/skill":
            self._cmd_skill(args)
            self.save_session()
            return True
        if cmd == "/datasets":
            self._cmd_datasets(args)
            self.save_session()
            return True
        if cmd == "/config":
            self._cmd_config(args)
            self.save_session()
            return True
        if cmd == "/status":
            TH.render_status(self.console, self.cfg, self._skill_cache, self.jobs)
            return True
        if cmd == "/history":
            TH.render_history(self.console, scan_recent_runs(self.base_dir, self.cfg.out_dir))
            return True
        if cmd == "/logs":
            self._cmd_logs(args)
            return True
        if cmd == "/run":
            self._cmd_run(args)
            self.save_session()
            return True
        if cmd == "/resume":
            self._cmd_resume(args)
            self.save_session()
            return True
        if cmd == "/selftest":
            self._cmd_selftest(args)
            self.save_session()
            return True
        if cmd == "/report":
            self._cmd_report(args)
            return True

        self.console.print(f"[{TH.ROSE}]Unknown command '{cmd}'. Type /help to see all commands.[/]")
        return True

    # ------------------------------------------------------------------ /models
    def _cmd_models(self, args: list[str]) -> None:
        if not args or args[0].lower() == "list":
            TH.render_models_arena(self.console, self.cfg)
            return
        sub = args[0].lower()
        rest = args[1:]

        if sub == "discover":
            ol, clis, keys, sk = discover_environment()
            TH.render_discovery(self.console, ol, clis, keys, sk)
            return

        if sub == "pair":
            if len(rest) < 2:
                self.console.print(f"[{TH.AMBER}]Usage:[/] /models pair <provider> <model> [base_url]")
                self.console.print(f"  Example: [{TH.EMERALD}]/models pair ollama qwen2.5-coder:14b[/]")
                return
            prov, model = rest[0].lower(), rest[1]
            if prov not in PR.PROVIDERS:
                self.console.print(f"[{TH.ROSE}]Unknown provider '{prov}'. Choose from: {', '.join(PR.PROVIDERS)}[/]")
                return
            opts = {}
            if len(rest) >= 3:
                if prov == "cli":
                    opts["preset"] = rest[2]
                else:
                    opts["base_url"] = rest[2]
            short = model.split("/")[-1].split(":")[0][:12]
            self.cfg.contestants = [
                Contestant(f"{short}_skill", prov, model, True, dict(opts)),
                Contestant(f"{short}_base", prov, model, False, dict(opts)),
            ]
            TH.render_models_arena(self.console, self.cfg)
            return

        if sub == "preset":
            kind = rest[0].lower() if rest else "mock"
            presets = {
                "mock": [
                    Contestant("careful_skill", "mock", "mock-careful", True),
                    Contestant("naive_base", "mock", "mock-naive", False),
                ],
                "ollama": [
                    Contestant("qwen_skill", "ollama", (PR.list_ollama_models() or ["qwen2.5-coder:7b"])[0], True),
                    Contestant("qwen_base", "ollama", (PR.list_ollama_models() or ["qwen2.5-coder:7b"])[0], False),
                ],
                "openai": [
                    Contestant("gpt4o_skill", "openai", "gpt-4o", True),
                    Contestant("gpt4o_base", "openai", "gpt-4o", False),
                ],
                "anthropic": [
                    Contestant("claude_skill", "anthropic", "claude-sonnet-4-6", True),
                    Contestant("claude_base", "anthropic", "claude-sonnet-4-6", False),
                ],
                "gemini": [
                    Contestant("gemini_skill", "gemini", "gemini-3.5-flash-lite", True),
                    Contestant("gemini_base", "gemini", "gemini-3.5-flash-lite", False),
                ],
                "agy": [
                    Contestant("agy_skill", "cli", "gemini-4-hydrogen", True, {"preset": "agy"}),
                    Contestant("agy_base", "cli", "gemini-4-hydrogen", False, {"preset": "agy"}),
                ],
                "cli": [
                    Contestant("codex_skill", "cli", "gpt-5", True, {"preset": "codex"}),
                    Contestant("codex_base", "cli", "gpt-5", False, {"preset": "codex"}),
                ],
            }
            if kind not in presets:
                self.console.print(f"[{TH.ROSE}]Unknown preset '{kind}'. Available: {', '.join(presets)}[/]")
                return
            self.cfg.contestants = presets[kind]
            TH.render_models_arena(self.console, self.cfg)
            return

        if sub == "add":
            if len(self.cfg.contestants) >= 3:
                self.console.print(f"[{TH.AMBER}]Maximum 3 contestants reached. Remove one with /models remove <n>.[/]")
                return
            if len(rest) >= 2:
                prov, model = rest[0].lower(), rest[1]
                if prov not in PR.PROVIDERS:
                    self.console.print(f"[{TH.ROSE}]Unknown provider '{prov}'.[/]")
                    return
                use_skill = (rest[2].lower() in ("skill", "yes", "true", "on", "1")) if len(rest) >= 3 else False
                short = model.split("/")[-1].split(":")[0][:12]
                label = rest[3] if len(rest) >= 4 else f"{short}_{'skill' if use_skill else 'base'}_{len(self.cfg.contestants)+1}"
                self.cfg.contestants.append(Contestant(label, prov, model, use_skill))
            else:
                slot = len(self.cfg.contestants) + 1
                self.cfg.contestants.append(UI._pick_contestant(slot, default_use_skill=False, ar=False))
            TH.render_models_arena(self.console, self.cfg)
            return

        if sub == "toggle":
            if not rest or not rest[0].isdigit():
                self.console.print(f"[{TH.AMBER}]Usage:[/] /models toggle <1|2|3>")
                return
            idx = int(rest[0]) - 1
            if not 0 <= idx < len(self.cfg.contestants):
                self.console.print(f"[{TH.ROSE}]No contestant in slot #{idx + 1}.[/]")
                return
            self.cfg.contestants[idx].use_skill = not self.cfg.contestants[idx].use_skill
            TH.render_models_arena(self.console, self.cfg)
            return

        if sub == "remove":
            if not rest or not rest[0].isdigit():
                self.console.print(f"[{TH.AMBER}]Usage:[/] /models remove <1|2|3>")
                return
            idx = int(rest[0]) - 1
            if not 0 <= idx < len(self.cfg.contestants):
                self.console.print(f"[{TH.ROSE}]No contestant in slot #{idx + 1}.[/]")
                return
            removed = self.cfg.contestants.pop(idx)
            self.console.print(f"[{TH.SUBTLE}]Removed slot #{idx + 1} ({removed.label}).[/]")
            TH.render_models_arena(self.console, self.cfg)
            return

        if sub == "edit":
            if not rest or not rest[0].isdigit():
                self.console.print(f"[{TH.AMBER}]Usage:[/] /models edit <1|2|3>")
                return
            idx = int(rest[0]) - 1
            if not 0 <= idx < len(self.cfg.contestants):
                self.console.print(f"[{TH.ROSE}]No contestant in slot #{idx + 1}.[/]")
                return
            cur = self.cfg.contestants[idx]
            self.cfg.contestants[idx] = UI._pick_contestant(idx + 1, default_use_skill=cur.use_skill, ar=False)
            TH.render_models_arena(self.console, self.cfg)
            return

        if sub == "pick":
            mode = UI._ask_choice(
                "Arena mode",
                [
                    ("pair", "Same model: WITH skill vs WITHOUT skill (2 contestants)"),
                    ("custom2", "2 different models (choose each)"),
                    ("custom3", "3 models side-by-side (choose all 3)"),
                ],
                default_idx=1,
            )
            if mode == "pair":
                c1 = UI._pick_contestant(1, True, False)
                c1.use_skill = True
                c2 = Contestant(c1.label.replace("_skill", "") + "_base", c1.provider, c1.model, False, dict(c1.options))
                self.cfg.contestants = [c1, c2]
            else:
                n = 2 if mode == "custom2" else 3
                self.cfg.contestants = [UI._pick_contestant(i, i == 1, False) for i in range(1, n + 1)]
            TH.render_models_arena(self.console, self.cfg)
            return

        self.console.print(f"[{TH.ROSE}]Unknown /models subcommand '{sub}'. Run /help models.[/]")

    # ------------------------------------------------------------------ /skill
    def _cmd_skill(self, args: list[str]) -> None:
        if not args or args[0].lower() == "info":
            if self._skill_cache:
                self.console.print(
                    f"  [bold {TH.EMERALD}]● Skill:[/] {self._skill_cache['name']}\n"
                    f"  [{TH.SUBTLE}]Path  :[/] {self._skill_cache['path']}\n"
                    f"  [{TH.SUBTLE}]SHA256:[/] {self._skill_cache['sha256'][:16]}... ({self._skill_cache['chars']:,} chars)\n"
                    f"  [{TH.SUBTLE}]Senior:[/] {'ON' if self.cfg.senior_mode else 'OFF'}"
                )
            else:
                self.console.print(f"  [{TH.AMBER}]▲ No readable skill configured.[/] Run [{TH.BLUE}]/skill set <path>[/].")
            return
        sub = args[0].lower()
        rest = args[1:]
        if sub == "senior":
            if rest and rest[0].lower() in ("on", "true", "1", "yes"):
                self.cfg.senior_mode = True
            elif rest and rest[0].lower() in ("off", "false", "0", "no"):
                self.cfg.senior_mode = False
            else:
                self.cfg.senior_mode = not self.cfg.senior_mode
            self.console.print(f"  [bold {TH.EMERALD}]● Senior mode:[/] {'ON' if self.cfg.senior_mode else 'OFF'}")
            return
        if sub == "auto":
            found = P.find_default_skill()
            if found:
                self.cfg.skill_path = str(found)
                self._refresh_skill_cache()
                self.console.print(f"  [bold {TH.EMERALD}]● Detected skill:[/] {found}")
            else:
                self.console.print(f"  [{TH.AMBER}]▲ No readable default skill found.[/]")
            return
        if sub in ("list", "pick"):
            skills = P.discover_skills()
            if not skills:
                self.console.print(f"[{TH.AMBER}]No installed SKILL.md files found in common agent skill folders.[/]")
                self.console.print(f"[{TH.SUBTLE}]Use /skill set <path> to load any skill directory or SKILL.md.[/]")
                return
            choices = []
            for item in skills:
                active = _same_skill_path(self.cfg.skill_path, item["path"])
                label = f"{'● ' if active else '○ '}{item['name']}  ·  {item['path']}"
                choices.append((item["path"], label))
            if sub == "list":
                from rich.table import Table
                table = Table(title="Installed Skills", header_style=f"bold {TH.SKY}",
                              border_style=TH.MUTED, expand=True)
                table.add_column("#", style=TH.BLUE, justify="right")
                table.add_column("Skill", style=f"bold {TH.TEXT}")
                table.add_column("Path", style=TH.SUBTLE)
                for idx, item in enumerate(skills, 1):
                    active = " ● active" if _same_skill_path(self.cfg.skill_path, item["path"]) else ""
                    table.add_row(str(idx), item["name"] + active, item["path"])
                self.console.print(table)
                self.console.print(f"[{TH.SUBTLE}]Run /skill pick to choose one.[/]")
                return
            default_path = next((item["path"] for item in skills
                                 if _same_skill_path(self.cfg.skill_path, item["path"])), skills[0]["path"])
            selected = None
            if getattr(self.console, "is_terminal", False):
                try:
                    from prompt_toolkit.shortcuts import radiolist_dialog

                    selected = radiolist_dialog(
                        title="Skill-Bench · Choose a skill",
                        text="Use ↑/↓ to browse installed skills, Enter to select, Esc to cancel.",
                        values=choices,
                        default=default_path,
                        style=PT_THEME,
                    ).run()
                except (EOFError, KeyboardInterrupt):
                    return
            if selected is None:
                if getattr(self.console, "is_terminal", False):
                    self.console.print(f"[{TH.MUTED}]Skill selection cancelled.[/]")
                    return
                selected = UI._ask_choice("Choose an installed skill", choices,
                                          default_idx=next((i for i, item in enumerate(skills, 1)
                                                            if _same_skill_path(self.cfg.skill_path, item["path"])), 1))
            self.cfg.skill_path = selected
            self._refresh_skill_cache()
            self.console.print(f"  [bold {TH.EMERALD}]● Active skill:[/] {self._skill_cache['name']} ({self._skill_cache['chars']:,} chars)")
            return
        if sub == "set":
            raw_path = " ".join(rest).strip().strip('"').strip("'")
            if not raw_path:
                raw_path = UI._ask("Path to SKILL.md or skill folder")
            p = Path(raw_path).expanduser()
            try:
                info = P.load_skill(p)
            except Exception as e:  # noqa: BLE001
                self.console.print(f"  [{TH.ROSE}]Failed to load skill from {p}: {e}[/]")
                return
            self.cfg.skill_path = str(p)
            self._skill_cache = info
            self.console.print(f"  [bold {TH.EMERALD}]● Loaded skill:[/] {info['name']} ({info['chars']:,} chars, sha256:{info['sha256'][:10]})")
            return
        self.console.print(f"[{TH.ROSE}]Unknown /skill subcommand '{sub}'. Run /help skill.[/]")

    # ------------------------------------------------------------------ /datasets
    def _cmd_datasets(self, args: list[str]) -> None:
        if not args or args[0].lower() == "list":
            TH.render_datasets_view(self.console, self.cfg)
            return
        sub = args[0].lower()
        rest = args[1:]
        if sub == "all":
            sz = rest[0].lower() if rest and rest[0].lower() in D.SIZE_SCALE else "medium"
            keep_other = [d for d in self.cfg.datasets if d.get("kind") != "synthetic"]
            self.cfg.datasets = [{"kind": "synthetic", "name": k, "size": sz} for k in D.SYNTHETIC] + keep_other
            TH.render_datasets_view(self.console, self.cfg)
            return
        if sub == "builtin":
            existing = {d.get("name") for d in self.cfg.datasets if d.get("kind") == "builtin"}
            if len(existing) == len(D.BUILTIN):
                self.cfg.datasets = [d for d in self.cfg.datasets if d.get("kind") != "builtin"]
            else:
                for k in D.BUILTIN:
                    if k not in existing:
                        self.cfg.datasets.append({"kind": "builtin", "name": k})
            TH.render_datasets_view(self.console, self.cfg)
            return
        if sub == "clear":
            self.cfg.datasets = []
            TH.render_datasets_view(self.console, self.cfg)
            return
        if sub == "size":
            if not rest or rest[0].lower() not in D.SIZE_SCALE:
                self.console.print(f"[{TH.AMBER}]Usage:[/] /datasets size <small|medium|large>")
                return
            sz = rest[0].lower()
            for d in self.cfg.datasets:
                if d.get("kind") == "synthetic":
                    d["size"] = sz
            TH.render_datasets_view(self.console, self.cfg)
            return
        if sub == "toggle":
            if not rest:
                self.console.print(f"[{TH.AMBER}]Usage:[/] /datasets toggle <dataset_name>")
                return
            name = rest[0]
            if name in D.SYNTHETIC:
                kind = "synthetic"
            elif name in D.BUILTIN:
                kind = "builtin"
            else:
                # Allow removing a CSV by name
                before = len(self.cfg.datasets)
                self.cfg.datasets = [d for d in self.cfg.datasets if d.get("name") != name]
                if len(self.cfg.datasets) < before:
                    TH.render_datasets_view(self.console, self.cfg)
                    return
                self.console.print(f"[{TH.ROSE}]Unknown dataset '{name}'.[/]")
                return
            hit = [d for d in self.cfg.datasets if d.get("kind") == kind and d.get("name") == name]
            if hit:
                self.cfg.datasets = [d for d in self.cfg.datasets if not (d.get("kind") == kind and d.get("name") == name)]
            else:
                spec = {"kind": kind, "name": name}
                if kind == "synthetic":
                    spec["size"] = "medium"
                self.cfg.datasets.append(spec)
            TH.render_datasets_view(self.console, self.cfg)
            return
        if sub == "csv":
            if rest:
                p = Path(" ".join(rest).strip().strip('"').strip("'")).expanduser()
                if not p.is_file():
                    self.console.print(f"[{TH.ROSE}]CSV not found: {p}[/]")
                    return
                # Quick inspect & ask target/group/time interactively
                import pandas as pd
                df = pd.read_csv(p, nrows=200)
                cols = list(df.columns)
                for i, col in enumerate(cols, 1):
                    self.console.print(f"  {i:2d}) [{TH.ICE}]{col}[/] [{TH.MUTED}]({df[col].dtype}, nunique={df[col].nunique()})[/]")
                t_raw = UI._ask("Target column (name or number)")
                target = cols[int(t_raw) - 1] if t_raw.isdigit() and 1 <= int(t_raw) <= len(cols) else t_raw
                auto_task = "binary" if df[target].nunique() == 2 else "regression"
                metric = "roc_auc" if auto_task == "binary" else "rmse"
                self.cfg.datasets.append({
                    "kind": "csv", "path": str(p), "name": p.stem, "title": p.stem,
                    "target": target, "task_type": auto_task, "metric": metric, "test_size": 0.3,
                })
            else:
                self.cfg.datasets.append(UI._pick_csv_dataset(ar=False))
            TH.render_datasets_view(self.console, self.cfg)
            return
        self.console.print(f"[{TH.ROSE}]Unknown /datasets subcommand '{sub}'. Run /help datasets.[/]")

    # ------------------------------------------------------------------ /config
    def _cmd_config(self, args: list[str]) -> None:
        if not args or args[0].lower() == "show":
            TH.render_status(self.console, self.cfg, self._skill_cache, self.jobs)
            return
        sub = args[0].lower()
        rest = args[1:]
        if sub == "reps" and rest:
            self.cfg.repetitions = max(1, int(rest[0]))
            self.console.print(f"  [bold {TH.EMERALD}]● repetitions = {self.cfg.repetitions}[/]")
        elif sub == "seed" and rest:
            self.cfg.seed = int(rest[0])
            self.console.print(f"  [bold {TH.EMERALD}]● seed = {self.cfg.seed}[/]")
        elif sub == "temp" and rest:
            self.cfg.temperature = float(rest[0])
            self.console.print(f"  [bold {TH.EMERALD}]● temperature = {self.cfg.temperature}[/]")
        elif sub == "max_tokens" and rest:
            self.cfg.max_tokens = max(512, int(rest[0]))
            self.console.print(f"  [bold {TH.EMERALD}]● max_tokens = {self.cfg.max_tokens}[/]")
        elif sub == "jobs" and rest:
            self.jobs = max(1, int(rest[0]))
            self.console.print(f"  [bold {TH.EMERALD}]● jobs = {self.jobs}[/]")
        elif sub == "timeout" and rest:
            self.cfg.exec_timeout_s = max(10, int(rest[0]))
            self.console.print(f"  [bold {TH.EMERALD}]● exec_timeout_s = {self.cfg.exec_timeout_s}s[/]")
        elif sub == "sandbox" and rest and rest[0].lower() in ("none", "docker"):
            self.cfg.sandbox = rest[0].lower()
            self.console.print(f"  [bold {TH.EMERALD}]● sandbox = {self.cfg.sandbox}[/]")
        elif sub == "sandbox_image" and rest:
            self.cfg.sandbox_image = " ".join(rest).strip()
            self.console.print(f"  [bold {TH.EMERALD}]● sandbox_image = {self.cfg.sandbox_image}[/]")
        elif sub == "readme":
            self.cfg.readme_path = normalize_readme_path(" ".join(rest))
            if self.cfg.readme_path is None:
                self.console.print(f"  [bold {TH.EMERALD}]● readme_path = None (run directory only)[/]")
            else:
                self.console.print(f"  [bold {TH.EMERALD}]● readme_path = {self.cfg.readme_path}[/]")
        elif sub == "lang" and rest and rest[0].lower() in ("ar", "en"):
            self.cfg.lang = rest[0].lower()
            self.console.print(f"  [bold {TH.EMERALD}]● lang = {self.cfg.lang}[/]")
        elif sub == "title" and rest:
            self.cfg.title = " ".join(rest)
            self.console.print(f"  [bold {TH.EMERALD}]● title = {self.cfg.title}[/]")
        elif sub == "save":
            target = Path(rest[0]) if rest else (self.base_dir / "bench_config.json")
            self.cfg.save(target)
            self.console.print(f"  [bold {TH.EMERALD}]● Saved config -> {target}[/]")
        elif sub == "load" and rest:
            target = Path(rest[0])
            self.cfg = BenchConfig.load(target)
            self._refresh_skill_cache()
            self.console.print(f"  [bold {TH.EMERALD}]● Loaded config <- {target}[/]")
            TH.render_models_arena(self.console, self.cfg)
        else:
            self.console.print(f"[{TH.AMBER}]Invalid /config arguments. Run /help config.[/]")

    # ------------------------------------------------------------------ /run, /selftest, /report
    def _ensure_skill_for_mock_if_missing(self, cfg: BenchConfig) -> BenchConfig:
        if any(c.use_skill for c in cfg.contestants) and not cfg.skill_path:
            if all(c.provider == "mock" for c in cfg.contestants):
                tmp_sk = Path(tempfile.mkdtemp(prefix="skillbench_sk_")) / "SKILL.md"
                tmp_sk.write_text("# Demo Skill\nAlways audit duplicates, leakage, groups, and time order.\n",
                                  encoding="utf-8")
                cfg.skill_path = str(tmp_sk)
        return cfg

    def _run_cfg(
        self,
        cfg: BenchConfig,
        jobs: int,
        readme_override: str | None = None,
        resume_dir: Path | None = None,
    ) -> tuple[Path, dict] | None:
        cfg = self._ensure_skill_for_mock_if_missing(cfg)
        errs = cfg.validate()
        if errs:
            self.console.print(f"[{TH.ROSE}]Cannot start run:[/] " + " · ".join(errs))
            return None
        if cfg.sandbox == "none" and not self._sandbox_warning_shown:
            TH.render_sandbox_warning(self.console)
            if self.console.is_terminal and sys.stdin.isatty():
                if not UI._ask_yes_no("Continue with unsandboxed host execution?", default=True):
                    self.console.print(f"[{TH.AMBER}]Run cancelled. Switch to Docker with /config sandbox docker.[/]")
                    return None
            self._sandbox_warning_shown = True
        rdir = Path(resume_dir) if resume_dir else RN.Runner.new_run_dir(cfg, self.base_dir)
        self.last_run_dir = str(rdir)
        self.save_session()
        raw_readme = readme_override if readme_override is not None else cfg.readme_path
        normalized_readme = normalize_readme_path(raw_readme)
        if normalized_readme is None:
            target_readme: Path | None = None
        else:
            p = Path(normalized_readme)
            target_readme = p if p.is_absolute() else self.base_dir / p
            if not target_readme.exists():
                target_readme.parent.mkdir(parents=True, exist_ok=True)
                target_readme.write_text(f"# {cfg.title}\n\nBenchmark results are generated by Skill-Bench and added below.\n",
                                         encoding="utf-8", newline="\n")
                self.console.print(f"[{TH.BLUE}]Created Markdown report target:[/] {target_readme}")
        rui = TH.RichRunnerUI(lang=cfg.lang, console=self.console)
        rui.header(cfg, rdir)
        runner = RN.Runner(cfg, rdir, ui=rui, jobs=jobs)
        try:
            runner.prepare()
            runner.run()
        finally:
            rui.finish()
        report_readme: Path | str | None = (
            target_readme if target_readme is not None else ("none" if readme_override is not None else None)
        )
        artifacts = R.write_all_reports(rdir, readme_path=report_readme)
        TH.render_run_complete(self.console, artifacts["summary"], artifacts)
        return rdir, artifacts

    def _cmd_resume(self, args: list[str]) -> None:
        retry = False
        rdir: Path | None = None
        for tok in args:
            if tok.lower() in ("retry", "--retry-errors", "--retry"):
                retry = True
            else:
                cand = Path(tok)
                rdir = cand if cand.is_absolute() else (self.base_dir / cand)
        if rdir is None:
            runs = scan_recent_runs(self.base_dir, self.cfg.out_dir, limit=12)
            target = next((r for r in runs if r["incomplete"] or r["error_cells"] > 0), runs[0] if runs else None)
            if target:
                rdir = Path(target["path"])
            elif self.last_run_dir and (Path(self.last_run_dir) / "config.json").is_file():
                rdir = Path(self.last_run_dir)
        if rdir is None or not (rdir / "config.json").is_file():
            self.console.print(f"[{TH.AMBER}]No previous run found to resume. Run /selftest or /run first.[/]")
            return
        if retry:
            cleared = RN.clear_error_cells(rdir)
            self.console.print(f"  [bold {TH.BLUE}]●[/] Cleared {cleared} errored cell(s) for retry.")
        cfg = BenchConfig.load(rdir / "config.json")
        self.cfg = cfg
        self._refresh_skill_cache()
        self._run_cfg(cfg, jobs=self.jobs, resume_dir=rdir)

    def _cmd_run(self, args: list[str]) -> None:
        jobs = self.jobs
        readme = None
        for tok in args:
            if tok.startswith("jobs="):
                jobs = max(1, int(tok.split("=", 1)[1]))
            elif tok.startswith("readme="):
                readme = tok.split("=", 1)[1]
        self._run_cfg(self.cfg, jobs=jobs, readme_override=readme)

    def _cmd_selftest(self, args: list[str]) -> None:
        reps = 1
        for tok in args:
            if tok.startswith("reps="):
                reps = max(1, int(tok.split("=", 1)[1]))
            elif tok.isdigit():
                reps = max(1, int(tok))
        demo_cfg = BenchConfig(
            contestants=[
                Contestant("careful_skill", "mock", "mock-careful", True),
                Contestant("naive_noskill", "mock", "mock-naive", False),
            ],
            datasets=[{"kind": "synthetic", "name": k, "size": "small"} for k in D.SYNTHETIC],
            repetitions=reps,
            seed=self.cfg.seed,
            skill_path=self.cfg.skill_path,
            out_dir=self.cfg.out_dir,
            readme_path=str(self.base_dir / "SELFTEST_README.md"),
            lang=self.cfg.lang,
            title="Skill-Bench Offline Self-Test",
            sandbox=self.cfg.sandbox,
            sandbox_image=self.cfg.sandbox_image,
            sandbox_memory=self.cfg.sandbox_memory,
            sandbox_cpus=self.cfg.sandbox_cpus,
            sandbox_pids_limit=self.cfg.sandbox_pids_limit,
        )
        self._run_cfg(demo_cfg, jobs=self.jobs, readme_override=demo_cfg.readme_path)

    def _cmd_report(self, args: list[str]) -> None:
        rdir = None
        readme = None
        for tok in args:
            if tok.startswith("readme="):
                readme = tok.split("=", 1)[1]
            else:
                rdir = Path(tok)
        if rdir is None:
            recent = scan_recent_runs(self.base_dir, self.cfg.out_dir, limit=1)
            if not recent:
                self.console.print(f"[{TH.AMBER}]No runs found yet. Run /selftest or /run first.[/]")
                return
            rdir = Path(recent[0]["path"])
        if not (rdir / "config.json").is_file():
            self.console.print(f"[{TH.ROSE}]Not a valid run directory: {rdir}[/]")
            return
        cfg = BenchConfig.load(rdir / "config.json")
        report_readme: Path | str | None = None
        if readme is not None:
            normalized = normalize_readme_path(readme)
            report_readme = Path(normalized) if normalized is not None else "none"
        artifacts = R.write_all_reports(rdir, readme_path=report_readme)
        TH.render_summary_dashboard(self.console, artifacts["summary"], artifacts, lang=cfg.lang)

    def _cmd_logs(self, args: list[str]) -> None:
        run_dir = Path(self.last_run_dir) if self.last_run_dir else None
        tail_count: int | None = 160
        for token in args:
            if token.startswith("tail="):
                value = token.split("=", 1)[1].lower()
                try:
                    tail_count = None if value == "all" else max(1, int(value))
                except ValueError:
                    self.console.print(f"[{TH.AMBER}]Use /logs tail=<number> or /logs tail=all.[/]")
                    return
            else:
                candidate = Path(token).expanduser()
                run_dir = candidate if candidate.is_absolute() else self.base_dir / candidate
        if run_dir is None or not (run_dir / "run.log").is_file():
            latest = scan_recent_runs(self.base_dir, self.cfg.out_dir, limit=1)
            if latest:
                run_dir = Path(latest[0]["path"])
        log_path = run_dir / "run.log" if run_dir else None
        if not log_path or not log_path.is_file():
            self.console.print(f"[{TH.AMBER}]No run log found yet. Start or resume a benchmark first.[/]")
            return
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        shown = lines[-tail_count:] if tail_count is not None else lines
        from rich.text import Text

        title = f"Run log · {log_path} · {len(shown)}/{len(lines)} lines"
        self.console.print()
        self.console.print(f"[bold {TH.SKY}]{title}[/]")
        if getattr(self.console, "is_terminal", False):
            with self.console.pager(styles=False):
                self.console.print(Text("\n".join(shown)))
        else:
            self.console.print(Text("\n".join(shown)))
