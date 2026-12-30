"""Full agent-session execution mode (`--mode agent`).

Runs a real agent CLI (`claude`, `codex`, `agy`) or the offline `mock` agent inside an isolated
session workspace (or optional Docker container) with the complete skill directory intact
(`SKILL.md`, `references/`, helper scripts, linters, and nested files). Records full transcript,
tool calls, skill manifest, and produced files per cell.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import datasets as D
from . import prompts as P
from . import sandbox as X
from . import scoring as S
from .config import BenchConfig, Contestant

OUTPUT_FILES = ("predictions.csv", "report.json", "report.md")

IGNORE_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "runs",
}

AGENT_CLI_PRESETS: dict[str, str] = {
    "claude": "claude -p --model {model} --output-format stream-json --verbose",
    "codex": "codex exec --skip-git-repo-check --json -m {model} -",
    "agy": (
        "agy --disable-slash-commands --model {model} "
        '-p "Follow the full instructions in {prompt_file} and produce predictions.csv, report.json, and report.md."'
    ),
}

_SECRET_ENV_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.I)


def docker_available() -> bool:
    """Return True if the `docker` CLI is available on PATH."""
    return shutil.which("docker") is not None


def _is_same_or_ancestor(parent: Path, child: Path) -> bool:
    """Return True if `parent` equals `child` or is an ancestor directory of `child`."""
    try:
        child_r = child.resolve()
        parent_r = parent.resolve()
    except OSError:
        return False
    return child_r == parent_r or child_r.is_relative_to(parent_r)


def _should_ignore_name(name: str) -> bool:
    return name in IGNORE_NAMES


def resolve_skill_source(
    skill_path: str | Path,
    dest_dir: Path | None = None,
    run_dir: Path | None = None,
) -> tuple[Path, str]:
    """Resolve `skill_path` to `(source_path, kind)` where kind is `'dir'` or `'file'`.

    Prevents recursively copying broad parent directories (filesystem root, home, temp root,
    or any ancestor of `dest_dir` / `run_dir`) when `skill_path` points to a single `SKILL.md`.
    """
    p = Path(skill_path).expanduser().resolve()
    if p.is_dir():
        return p, "dir"

    parent = p.parent.resolve()
    protected: list[Path] = [Path(parent.anchor), Path.home().resolve(), Path(tempfile.gettempdir()).resolve()]
    if dest_dir is not None:
        protected.append(dest_dir.resolve())
    if run_dir is not None:
        protected.append(run_dir.resolve())

    # If the parent is a dedicated skill folder (and not an ancestor of destination/run_dir or system root),
    # copy the entire directory so references/, scripts/, and nested assets remain intact.
    unsafe_parent = any(_is_same_or_ancestor(parent, target) for target in protected)
    if parent.is_dir() and not unsafe_parent:
        return parent, "dir"
    return p, "file"


def _file_entry(path: Path) -> dict:
    return {"sha256": D.sha256_file(path), "bytes": int(path.stat().st_size)}


def _walk_skill_files(root: Path, skip_targets: list[Path]) -> list[tuple[Path, str]]:
    """Return sorted `(abs_path, rel_posix)` for every file under `root`, excluding ignored/recursive dirs."""
    entries: list[tuple[Path, str]] = []
    root_r = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_r):
        dp = Path(dirpath)
        kept: list[str] = []
        for d in sorted(dirnames):
            if _should_ignore_name(d):
                continue
            cand = (dp / d).resolve()
            if any(_is_same_or_ancestor(cand, t) or cand == t for t in skip_targets):
                continue
            kept.append(d)
        dirnames[:] = kept
        for fname in sorted(filenames):
            if _should_ignore_name(fname):
                continue
            fp = dp / fname
            if not fp.is_file():
                continue
            rel = fp.relative_to(root_r).as_posix()
            entries.append((fp, rel))
    entries.sort(key=lambda item: item[1])
    return entries


def snapshot_skill_manifest(skill_path: str | Path, run_dir: Path | None = None) -> dict:
    """Build a deterministic manifest of the skill directory (or single file) without copying."""
    src, kind = resolve_skill_source(skill_path, dest_dir=None, run_dir=run_dir)
    if kind == "file":
        files = {"SKILL.md": _file_entry(src)} if src.is_file() else {}
        return {"source": str(src), "kind": "file", "total_files": len(files), "files": files}
    skip_targets = [run_dir.resolve()] if run_dir is not None else []
    files = {rel: _file_entry(fp) for fp, rel in _walk_skill_files(src, skip_targets)}
    return {"source": str(src), "kind": "dir", "total_files": len(files), "files": files}


def copy_skill_dir(skill_path: str | Path, dest_skill_dir: Path, run_dir: Path | None = None) -> dict:
    """Copy the complete skill directory (or single file as `SKILL.md`) into `dest_skill_dir`.

    Skips `.git`, `__pycache__`, `.pytest_cache`, `runs`, and any directory that is an ancestor
    of `dest_skill_dir` or `run_dir` to guarantee no recursive copy loops.
    """
    dest = Path(dest_skill_dir).resolve()
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)

    src, kind = resolve_skill_source(skill_path, dest_dir=dest, run_dir=run_dir)
    files: dict[str, dict] = {}
    if kind == "file":
        target = dest / "SKILL.md"
        shutil.copy2(src, target)
        files["SKILL.md"] = _file_entry(target)
        return {"source": str(src), "kind": "file", "dest": str(dest), "total_files": len(files), "files": files}

    skip_targets = [dest]
    if run_dir is not None:
        skip_targets.append(run_dir.resolve())
    for fp, rel in _walk_skill_files(src, skip_targets):
        target = dest / Path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp, target)
        files[rel] = _file_entry(target)
    return {"source": str(src), "kind": "dir", "dest": str(dest), "total_files": len(files), "files": files}


def resolve_agent_cli(contestant: Contestant, agent_cli: str | None = None) -> tuple[str, str]:
    """Return `(cli_name, command_template)` for a non-mock agent contestant."""
    opt = contestant.options or {}
    custom = opt.get("command")
    if custom:
        name = str(opt.get("preset") or agent_cli or "custom").lower()
        return name, str(custom)

    preset = opt.get("preset") or agent_cli
    if not preset:
        ml = contestant.model.lower()
        if "claude" in ml:
            preset = "claude"
        elif "codex" in ml or ml.startswith("o") or "gpt" in ml:
            preset = "codex"
        elif "gemini" in ml or "agy" in ml:
            preset = "agy"
    if not preset or str(preset).lower() not in AGENT_CLI_PRESETS:
        raise ValueError(
            f"Unsupported agent CLI preset '{preset}'. Choose one of {sorted(AGENT_CLI_PRESETS)} or pass options.command."
        )
    name = str(preset).lower()
    return name, AGENT_CLI_PRESETS[name]


def build_docker_cmd(
    image: str,
    work_dir: Path,
    public_dir: Path,
    skill_dir: Path | None,
    inner_cmd: list[str],
    env: dict[str, str] | None = None,
    network_none: bool = False,
    container_name: str | None = None,
) -> list[str]:
    """Construct a `docker run` command mounting public data and skill read-only and workdir writable."""
    cmd = ["docker", "run", "--rm"]
    if container_name:
        cmd += ["--name", container_name]
    if network_none:
        cmd += ["--network", "none"]
    cmd += [
        "-v", f"{Path(public_dir).resolve()}:/workspace/data:ro",
        "-v", f"{Path(work_dir).resolve()}:/workspace/work",
        "-w", "/workspace/work",
    ]
    if skill_dir is not None:
        cmd += ["-v", f"{Path(skill_dir).resolve()}:/workspace/skill:ro"]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd


def _format_cli_command(
    template: str,
    model: str,
    prompt_file: Path,
    work_dir: Path,
    public_dir: Path,
    skill_dir: Path | None,
    temperature: float,
    seed: int,
) -> list[str]:
    cmd_str = template.format(
        model=model,
        prompt_file=str(prompt_file),
        workdir=str(work_dir),
        public_dir=str(public_dir),
        skill_dir=str(skill_dir) if skill_dir is not None else "",
        temperature=temperature,
        seed=seed,
    )
    raw_args = shlex.split(cmd_str, posix=(os.name != "nt"))
    return [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ("'", '"') else a for a in raw_args]


def parse_cli_events(stdout: str, cli_name: str = "generic") -> tuple[list[dict], list[dict]]:
    """Parse JSONL/stream-json CLI output into `(transcript, tool_calls)`.

    Falls back gracefully to storing raw plain-text stdout as an assistant transcript message.
    """
    transcript: list[dict] = []
    tool_calls: list[dict] = []
    raw_text = (stdout or "").strip()
    if not raw_text:
        return transcript, tool_calls

    parsed_any_json = False
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        parsed_any_json = True
        etype = str(obj.get("type") or obj.get("event") or "").lower()

        if etype in ("tool_use", "tool_call", "function_call"):
            tool_calls.append({
                "tool": obj.get("name") or obj.get("tool") or "unknown",
                "input": obj.get("input") or obj.get("arguments") or {},
                "source": cli_name,
            })
        elif etype in ("item.completed", "item.started") and isinstance(obj.get("item"), dict):
            item = obj["item"]
            itype = str(item.get("type") or "").lower()
            if itype in ("command_execution", "tool_call", "mcp_tool_call"):
                tool_calls.append({
                    "tool": item.get("name") or itype,
                    "input": {"command": item.get("command")} if item.get("command") else item.get("arguments", {}),
                    "output_preview": str(item.get("aggregated_output") or item.get("output") or "")[:400],
                    "exit_code": item.get("exit_code"),
                    "source": cli_name,
                })
            elif itype in ("agent_message", "message") and item.get("text"):
                transcript.append({"role": "assistant", "content": str(item["text"])})
        elif etype == "assistant" and isinstance(obj.get("message"), dict):
            msg = obj["message"]
            blocks = msg.get("content")
            if isinstance(blocks, list):
                text_parts = []
                for blk in blocks:
                    if not isinstance(blk, dict):
                        continue
                    btype = str(blk.get("type") or "").lower()
                    if btype == "tool_use":
                        tool_calls.append({
                            "tool": blk.get("name") or "unknown",
                            "input": blk.get("input") or {},
                            "source": cli_name,
                        })
                    elif btype == "text" and blk.get("text"):
                        text_parts.append(str(blk["text"]))
                if text_parts:
                    transcript.append({"role": "assistant", "content": "\n".join(text_parts)})
            elif isinstance(blocks, str) and blocks.strip():
                transcript.append({"role": "assistant", "content": blocks})
        elif etype == "result" and obj.get("result"):
            transcript.append({"role": "assistant", "content": str(obj["result"])})
        elif "content" in obj and obj.get("role") in ("user", "assistant", "tool"):
            transcript.append({"role": obj["role"], "content": str(obj["content"])})
        elif obj.get("tool") or obj.get("tool_name"):
            tool_calls.append({
                "tool": obj.get("tool") or obj.get("tool_name"),
                "input": obj.get("input") or obj.get("args") or {},
                "source": cli_name,
            })

    if not parsed_any_json:
        transcript.append({"role": "assistant", "content": raw_text})
    elif not transcript:
        transcript.append({"role": "assistant", "content": raw_text[:4000]})
    return transcript, tool_calls


def _sanitized_exec_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not _SECRET_ENV_RE.search(k)}
    env.update({
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4"),
    })
    return env


def _collect_produced_files(work_dir: Path, public_names: set[str], skill_dir_name: str = "skill") -> list[dict]:
    """List files created in `work_dir` excluding untouched public input files and the skill mirror."""
    produced: list[dict] = []
    if not work_dir.is_dir():
        return produced
    for fp in sorted(work_dir.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(work_dir).as_posix()
        if rel == skill_dir_name or rel.startswith(skill_dir_name + "/"):
            continue
        if rel in public_names or rel == ".agent_prompt.txt":
            continue
        if any(_should_ignore_name(part) for part in fp.relative_to(work_dir).parts):
            continue
        produced.append({"path": rel, "sha256": D.sha256_file(fp), "bytes": int(fp.stat().st_size)})
    return produced


def _run_mock_agent_session(
    c: Contestant,
    work_dir: Path,
    skill_dir: Path | None,
    prompt_text: str,
    timeout_s: int,
    expected_hashes: dict[str, str],
) -> tuple[int, bool, str, str, list[dict], list[dict], dict]:
    """Offline mock agent that inspects the mounted skill directory, writes & runs solution.py."""
    from . import mock_models

    transcript: list[dict] = [{"role": "user", "content": prompt_text}]
    tool_calls: list[dict] = []

    pub_listing = sorted(p.name for p in work_dir.iterdir() if p.is_file())
    tool_calls.append({"tool": "list_dir", "input": {"path": "."}, "output": pub_listing})
    transcript.append({"role": "tool", "name": "list_dir", "content": json.dumps(pub_listing)})

    inspected_skill_files: list[str] = []
    if skill_dir is not None and skill_dir.is_dir():
        skill_files = sorted(
            p.relative_to(skill_dir).as_posix() for p in skill_dir.rglob("*") if p.is_file()
        )
        tool_calls.append({"tool": "list_dir", "input": {"path": "skill"}, "output": skill_files})
        transcript.append({"role": "tool", "name": "list_dir", "content": json.dumps(skill_files)})
        for rel in skill_files:
            fp = skill_dir / Path(rel)
            try:
                content = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                content = ""
            inspected_skill_files.append(rel)
            tool_calls.append({
                "tool": "read_file",
                "input": {"path": f"skill/{rel}"},
                "bytes": len(content.encode("utf-8")),
            })
            transcript.append({
                "role": "assistant",
                "content": f"Read skill/{rel} ({len(content)} chars).",
            })

    src = mock_models.CAREFUL if "careful" in c.model else mock_models.NAIVE
    flags = X.static_flags(src)
    sol_path = work_dir / "solution.py"
    sol_path.write_text(src, encoding="utf-8")
    tool_calls.append({"tool": "write_file", "input": {"path": "solution.py"}, "bytes": len(src.encode("utf-8"))})
    transcript.append({
        "role": "assistant",
        "content": (
            f"Wrote solution.py using {'skill-guided audit' if c.use_skill else 'baseline pipeline'}"
            + (f" after reading {len(inspected_skill_files)} skill file(s)." if inspected_skill_files else ".")
        ),
    })

    t0 = time.time()
    timed_out = False
    try:
        proc = subprocess.run(
            [sys.executable, "solution.py"],
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=_sanitized_exec_env(),
        )
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = -1
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = f"TIMEOUT after {timeout_s}s"
    dur = time.time() - t0
    tool_calls.append({
        "tool": "run_command",
        "input": {"command": f"{sys.executable} solution.py"},
        "returncode": rc,
        "timed_out": timed_out,
        "duration_s": round(dur, 2),
    })
    transcript.append({
        "role": "tool",
        "name": "run_command",
        "content": f"exit={rc}, duration={dur:.2f}s" + (f"\nstderr: {err[-500:]}" if err else ""),
    })

    after_ok = all(
        (work_dir / name).exists() and D.sha256_file(work_dir / name) == sha
        for name, sha in expected_hashes.items()
    )
    tool_calls.append({
        "tool": "verify_outputs",
        "input": {"files": list(OUTPUT_FILES)},
        "outputs_present": [n for n in OUTPUT_FILES if (work_dir / n).exists()],
        "inputs_untouched": after_ok,
    })
    transcript.append({
        "role": "assistant",
        "content": (
            f"Completed agent session for {c.label}: exit={rc}, "
            f"outputs={[n for n in OUTPUT_FILES if (work_dir / n).exists()]}."
        ),
    })
    meta = {"cli": "mock", "inspected_skill_files": inspected_skill_files, "flags": flags}
    return rc, timed_out, out, err, transcript, tool_calls, meta


def _run_cli_agent_session(
    cfg: BenchConfig,
    c: Contestant,
    work_dir: Path,
    public_dir: Path,
    skill_dir: Path | None,
    prompt_text: str,
    timeout_s: int,
) -> tuple[int, bool, str, str, list[dict], list[dict], dict]:
    """Run a real agent CLI (`claude`, `codex`, `agy`, or custom) locally or inside Docker."""
    cli_name, template = resolve_agent_cli(c, cfg.agent_cli)
    prompt_file = work_dir / ".agent_prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")

    in_container = bool(cfg.agent_container)
    if in_container and not docker_available():
        raise RuntimeError("agent_container=True requested, but `docker` is not available on PATH.")

    container_name: str | None = None
    if in_container:
        container_name = f"skillbench-agent-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        c_prompt = Path("/workspace/work/.agent_prompt.txt")
        c_work = Path("/workspace/work")
        c_pub = Path("/workspace/data")
        c_skill = Path("/workspace/skill") if skill_dir is not None else None
        inner_cmd = _format_cli_command(
            template, c.model, c_prompt, c_work, c_pub, c_skill, cfg.temperature, cfg.seed
        )
        cmd = build_docker_cmd(
            image=cfg.agent_image,
            work_dir=work_dir,
            public_dir=public_dir,
            skill_dir=skill_dir,
            inner_cmd=inner_cmd,
            env={"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"},
            network_none=bool(c.options.get("docker_network_none", False)),
            container_name=container_name,
        )
    else:
        cmd = _format_cli_command(
            template, c.model, prompt_file, work_dir, public_dir, skill_dir, cfg.temperature, cfg.seed
        )

    use_stdin = "{prompt_file}" not in template
    run_kwargs: dict = {
        "cwd": work_dir,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_s,
        "env": os.environ.copy(),
    }
    if use_stdin:
        run_kwargs["input"] = prompt_text
    else:
        run_kwargs["stdin"] = subprocess.DEVNULL

    t0 = time.time()
    timed_out = False
    try:
        proc = subprocess.run(cmd, **run_kwargs)
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = -1
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = f"TIMEOUT after {timeout_s}s"
        if in_container and container_name:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
    except FileNotFoundError as e:
        raise RuntimeError(f"Agent CLI command not found: {cmd[0]}") from e

    transcript, tool_calls = parse_cli_events(out, cli_name=cli_name)
    transcript.insert(0, {"role": "user", "content": prompt_text})
    meta = {
        "cli": cli_name,
        "container": in_container,
        "container_name": container_name,
        "command": cmd,
        "duration_s": round(time.time() - t0, 2),
    }
    return rc, timed_out, out, err, transcript, tool_calls, meta


def run_agent_cell(
    cfg: BenchConfig,
    b: D.Bundle,
    unit: dict,
    c: Contestant,
    cdir: Path,
    skill: dict | None,
    run_dir: Path,
) -> dict:
    """Execute one benchmark cell in full agent-session mode and return its `cell.json` record."""
    cdir = Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    agent_dir = cdir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)

    public_dir = Path(unit["public_dir"])
    expected_hashes: dict[str, str] = unit["public_sha256"]
    prompt_text = P.agent_prompt(
        b,
        timeout_s=cfg.exec_timeout_s,
        senior_mode=cfg.senior_mode,
        has_skill=bool(c.use_skill and cfg.skill_path),
        skill_name=(skill or {}).get("name") if c.use_skill else None,
        skill_rel_dir="skill",
    )
    (cdir / "agent_prompt.txt").write_text(prompt_text, encoding="utf-8")

    rec: dict = {
        "mode": "agent",
        "dataset": b.name,
        "rep": int(unit["rep"]),
        "label": c.label,
        "provider": c.provider,
        "model": c.model,
        "use_skill": c.use_skill,
        "status": "failed",
        "attempts": [],
        "error": None,
        "flags": {},
    }

    work_dir = Path(tempfile.mkdtemp(prefix="skillbench_agent_"))
    try:
        # 1. Copy public dataset files into isolated workspace & verify byte-identity.
        for f in public_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, work_dir / f.name)
        before_hashes = {n: D.sha256_file(work_dir / n) for n in expected_hashes if (work_dir / n).exists()}
        inputs_identical_before = before_hashes == expected_hashes

        # 2. Copy the complete skill directory intact into work_dir/skill when use_skill is enabled.
        skill_dir: Path | None = None
        skill_manifest: dict | None = None
        if c.use_skill and cfg.skill_path:
            skill_dir = work_dir / "skill"
            skill_manifest = copy_skill_dir(cfg.skill_path, skill_dir, run_dir=run_dir)
            (agent_dir / "skill_manifest.json").write_text(
                json.dumps(skill_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        # 3. Execute agent session (offline mock or real CLI, locally or in Docker).
        t0 = time.time()
        try:
            if c.provider == "mock":
                rc, timed_out, out, err, transcript, tool_calls, meta = _run_mock_agent_session(
                    c, work_dir, skill_dir, prompt_text, cfg.exec_timeout_s, expected_hashes
                )
            else:
                rc, timed_out, out, err, transcript, tool_calls, meta = _run_cli_agent_session(
                    cfg, c, work_dir, public_dir, skill_dir, prompt_text, cfg.exec_timeout_s
                )
        except RuntimeError as e:
            dur = round(time.time() - t0, 2)
            rec.update(
                status="provider_error",
                error=str(e)[:800],
                attempts=[{"attempt": 1, "error": "provider_error", "duration_s": dur}],
                final_dir=None,
                score=None,
                n_attempts=1,
                finished_at=datetime.now().isoformat(timespec="seconds"),
            )
            return rec
        dur = round(time.time() - t0, 2)

        # 4. Verify public files were NOT tampered with during the agent session.
        after_hashes = {
            n: D.sha256_file(work_dir / n) if (work_dir / n).exists() else None
            for n in expected_hashes
        }
        inputs_modified = after_hashes != expected_hashes

        # 5. Persist logs, transcript, tool calls, produced files manifest, and scoring outputs.
        (agent_dir / "stdout.txt").write_text((out or "")[-200_000:], encoding="utf-8")
        (agent_dir / "stderr.txt").write_text((err or "")[-200_000:], encoding="utf-8")
        (agent_dir / "transcript.json").write_text(
            json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (agent_dir / "tool_calls.json").write_text(
            json.dumps(tool_calls, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        produced = _collect_produced_files(work_dir, set(expected_hashes.keys()), skill_dir_name="skill")
        (agent_dir / "produced_files.json").write_text(
            json.dumps(produced, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        work_root = work_dir.resolve()
        for name in OUTPUT_FILES + ("solution.py",):
            src_out = work_dir / name
            if src_out.is_symlink():
                continue
            try:
                resolved_out = src_out.resolve()
            except OSError:
                continue
            if not resolved_out.is_relative_to(work_root):
                continue
            if src_out.is_file():
                shutil.copy2(src_out, agent_dir / name)

        # Static audit on generated solution.py if present.
        sol_copy = agent_dir / "solution.py"
        if sol_copy.is_file():
            flags = X.static_flags(sol_copy.read_text(encoding="utf-8", errors="replace"))
            if flags["warn"] or flags["disqualify"]:
                rec["flags"]["agent"] = flags
            if flags["disqualify"]:
                rec.update(
                    status="disqualified",
                    error=f"code references hidden artefacts: {flags['disqualify']}",
                )

        _, perr = S.load_predictions(agent_dir / "predictions.csv", b.test_y[b.id_col], b.metric)
        _, rerr = S.load_report_json(agent_dir / "report.json")
        problem = None
        if rec["status"] == "disqualified":
            problem = rec["error"]
        elif timed_out or rc != 0:
            problem = (err or "")[-3000:] or f"exit code {rc}"
        elif perr or rerr:
            problem = "; ".join(x for x in (perr, rerr) if x)

        if rec["status"] != "disqualified":
            rec["status"] = "ok" if not problem else "failed"
            rec["error"] = (problem or "")[:600] or None

        tool_summary: dict[str, int] = {}
        for tc in tool_calls:
            tname = str(tc.get("tool") or "unknown")
            tool_summary[tname] = tool_summary.get(tname, 0) + 1

        att = {
            "attempt": 1,
            "latency_s": dur,
            "error": rec["error"],
            "exec": {
                "returncode": rc,
                "timed_out": timed_out,
                "duration_s": dur,
                "inputs_identical_before_run": inputs_identical_before,
                "inputs_modified_by_script": inputs_modified,
                "inputs_modified_by_agent": inputs_modified,
                "outputs": [n for n in OUTPUT_FILES if (agent_dir / n).exists()],
            },
        }
        rec["attempts"].append(att)
        rec["n_attempts"] = 1
        rec["agent"] = {
            "cli": meta.get("cli", c.provider),
            "container": bool(cfg.agent_container and c.provider != "mock"),
            "skill_files": sorted((skill_manifest or {}).get("files", {}).keys()),
            "n_skill_files": int((skill_manifest or {}).get("total_files", 0)),
            "n_transcript_entries": len(transcript),
            "n_tool_calls": len(tool_calls),
            "tool_calls_summary": tool_summary,
            "produced_files": [item["path"] for item in produced],
            "inputs_identical_before_run": inputs_identical_before,
            "inputs_modified_by_agent": inputs_modified,
            "duration_s": dur,
            "returncode": rc,
        }
        rec["transcript_path"] = str((agent_dir / "transcript.json").relative_to(run_dir))
        rec["tool_calls_path"] = str((agent_dir / "tool_calls.json").relative_to(run_dir))
        rec["produced_files_path"] = str((agent_dir / "produced_files.json").relative_to(run_dir))
        rec["final_dir"] = str(agent_dir.relative_to(run_dir))

        if rec["status"] in ("ok", "failed"):
            rec["score"] = S.score_outputs(b, agent_dir, unit["anchors"], cfg.weights)
        else:
            from .runner import zero_score

            rec["score"] = zero_score(b, unit, cfg.weights)
        rec["finished_at"] = datetime.now().isoformat(timespec="seconds")
        return rec
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
