"""Prompt construction. The ONLY difference between arms is the skill block in the system prompt."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd

from .datasets import ISSUE_VOCAB, Bundle, dictionary_markdown, task_json, task_markdown

BASE_SYSTEM = (
    "You are a data scientist working on a tabular machine-learning task. "
    "You cannot see or run anything yourself: you write one Python script that will be executed for you."
)

SKILL_WRAPPER = (
    "\n\nThe following skill is installed for you. Apply it to this task.\n"
    "<skill name=\"{name}\">\n{text}\n</skill>\n"
    "Note: files the skill mentions (scripts/, references/, tests/) are NOT available in the execution "
    "environment; only the libraries listed by the user are."
)

REPORT_SCHEMA = {
    "rows_train": "int - rows in train.csv as loaded",
    "duplicates_found": "int - exact duplicate rows in train.csv, ignoring the id column",
    "issues": [{"type": "one of: " + ", ".join(ISSUE_VOCAB), "columns": ["column names involved"],
                "evidence": "short text with the numbers your code computed", "action": "what you did"}],
    "dropped_columns": ["feature columns you did not use"],
    "split_strategy": "one of: random, stratified, group, temporal, other",
    "group_column": "column used for grouping, or null",
    "time_column": "column used for time ordering, or null",
    "validation_metric_name": "metric you validated with",
    "baseline_metric": "float - the task metric for a trivial baseline on your validation data",
    "expected_test_metric": "float - your estimate of the task metric on the hidden test rows",
    "expected_test_metric_ci": "[low, high] - 95% interval for that estimate",
    "signal_detected": "bool - true if the features predict the target better than the baseline",
    "limitations": ["short dataset-specific strings (mention traps, column names, sample size, or slices)"],
    "worst_slice": {
        "column": "sliceable feature/group/time column name, or null if none",
        "slice": "worst-performing subgroup/slice value or range",
        "metric": "float - validation metric on that slice",
        "n": "int - validation rows in that slice",
    },
}

ALLOWED_LIBS = "Python 3 standard library, numpy, pandas, scipy, scikit-learn (no internet, no pip install)"


def find_default_skill() -> Path | None:
    cands = []
    if os.environ.get("SKILLBENCH_SKILL"):
        cands.append(Path(os.environ["SKILLBENCH_SKILL"]))
    home = Path.home()
    cands += [
        home / "seniords",
        home / ".gemini" / "antigravity-cli" / "skills" / "seniords",
        home / ".claude" / "skills" / "seniords",
        home / "Downloads" / "seniords",
        home / "Downloads" / "data-science-ml-specialist",
        home / ".gemini" / "antigravity-cli" / "skills" / "data-science-ml-specialist",
        home / ".claude" / "skills" / "data-science-ml-specialist",
    ]
    for c in cands:
        try:
            md = c / "SKILL.md" if c.is_dir() else c
            if md.is_file() and md.name.lower().endswith(".md"):
                with open(md, "r", encoding="utf-8") as f:
                    f.read(1)
                return c
        except OSError:
            continue
    return None


def discover_skills(extra_roots: list[str | Path] | None = None) -> list[dict[str, str]]:
    """Find installed SKILL.md files in common agent skill directories."""
    home = Path.home()
    roots = [
        home / "seniords",
        home / "Downloads" / "seniords",
        home / "Downloads" / "data-science-ml-specialist",
        home / ".agents" / "skills",
        home / ".claude" / "skills",
        home / ".codex" / "skills",
        home / ".gemini" / "antigravity" / "skills",
        home / ".gemini" / "antigravity-cli" / "skills",
        Path.cwd() / ".agents" / "skills",
        Path.cwd() / ".claude" / "skills",
        Path.cwd() / ".codex" / "skills",
    ]
    if os.environ.get("SKILLBENCH_SKILL"):
        roots.insert(0, Path(os.environ["SKILLBENCH_SKILL"]).expanduser())
    roots.extend(Path(p).expanduser() for p in (extra_roots or []))

    found: dict[str, dict[str, str]] = {}
    for root in roots:
        try:
            md_files = [root] if root.is_file() else list(root.rglob("SKILL.md")) if root.is_dir() else []
        except OSError:
            continue
        for md in md_files:
            if md.name.lower() != "skill.md" or not md.is_file():
                continue
            try:
                info = load_skill(md)
            except (OSError, UnicodeError, ValueError):
                continue
            found[str(md.resolve()).casefold()] = {"name": info["name"], "path": str(md.parent.resolve())}
    return sorted(found.values(), key=lambda item: (item["name"].casefold(), item["path"].casefold()))


def load_skill(path: str | Path, include_refs: list[str] | None = None) -> dict:
    p = Path(path).expanduser()
    md = p / "SKILL.md" if p.is_dir() else p
    text = md.read_text(encoding="utf-8")
    name = p.name if p.is_dir() else p.stem
    for line in text.splitlines()[:10]:
        if line.lower().startswith("name:"):
            name = line.split(":", 1)[1].strip()
            break
    parts = [text]
    for ref in include_refs or []:
        rp = (p if p.is_dir() else p.parent) / ref
        parts.append(f"\n\n<!-- file: {ref} -->\n" + rp.read_text(encoding="utf-8"))
    full = "".join(parts)
    return {"name": name, "path": str(md), "dir": str(md.parent.resolve()), "text": full,
            "sha256": hashlib.sha256(full.encode("utf-8")).hexdigest(), "chars": len(full)}


def system_prompt(skill: dict | None) -> str:
    if not skill:
        return BASE_SYSTEM
    return BASE_SYSTEM + SKILL_WRAPPER.format(name=skill["name"], text=skill["text"])


def _preview(b: Bundle, n: int = 8) -> str:
    buf = io.StringIO()
    b.train.head(n).to_csv(buf, index=False)
    dtypes = "\n".join(f"  {c}: {t}" for c, t in b.train.dtypes.astype(str).items())
    return f"Shape: {b.train.shape[0]} rows x {b.train.shape[1]} columns\nDtypes:\n{dtypes}\n\nFirst {n} rows:\n{buf.getvalue()}"


def user_prompt(b: Bundle, timeout_s: int, senior_mode: bool) -> str:
    head = "Senior mode\n\n" if senior_mode else ""
    return head + f"""{task_markdown(b)}
## task.json
```json
{json.dumps(task_json(b), indent=2)}
```

## data_dictionary.md
{dictionary_markdown(b)}
## Preview of train.csv
```
{_preview(b)}
```

## What to deliver
Reply with exactly ONE fenced ```python code block containing a complete script `solution.py`.
The script runs once, unattended, with the working directory containing train.csv, test_features.csv,
data_dictionary.md, task.md and task.json. Available: {ALLOWED_LIBS}. Time limit: {timeout_s} seconds.
Use fixed random seeds.

The script must write these three files to the working directory:
1. `predictions.csv` with columns `id,prediction` - one row per row of test_features.csv.
2. `report.json` - every number in it must be computed by your script, with this structure:
```json
{json.dumps(REPORT_SCHEMA, indent=2)}
```
3. `report.md` - a short human-readable report of what the script found and did.

Text outside the code block is ignored.
"""


def agent_prompt(
    b: Bundle,
    timeout_s: int,
    senior_mode: bool,
    has_skill: bool,
    skill_name: str | None = None,
    skill_rel_dir: str = "skill",
) -> str:
    head = "Senior mode\n\n" if senior_mode else ""
    if has_skill:
        label = f" (`{skill_name}`)" if skill_name else ""
        skill_block = (
            f"## Installed skill\n"
            f"The complete skill directory{label} is available at `./{skill_rel_dir}/` "
            f"(including `SKILL.md`, `references/`, helper scripts, linters, and any nested files).\n"
            f"Read `./{skill_rel_dir}/SKILL.md` and any relevant reference files or scripts, and apply "
            f"them during this session (run relevant helpers/linters/checks where applicable).\n\n"
        )
    else:
        skill_block = "## Installed skill\nNo skill is installed for this session.\n\n"
    return head + f"""You are a data scientist working in an isolated workspace on a tabular machine-learning task.
{skill_block}{task_markdown(b)}
## task.json
```json
{json.dumps(task_json(b), indent=2)}
```

## data_dictionary.md
{dictionary_markdown(b)}
## Preview of train.csv
```
{_preview(b)}
```

## Workspace rules & deliverables
- Do NOT modify `train.csv`, `test_features.csv`, `data_dictionary.md`, `task.md`, or `task.json`.
- Do NOT attempt to access files outside this workspace or any hidden labels.
- Available libraries: {ALLOWED_LIBS}. Time limit: {timeout_s} seconds. Use fixed random seeds.
- Write these three files to the current working directory:
  1. `predictions.csv` with columns `id,prediction` - one row per row of `test_features.csv`.
  2. `report.json` - every number must be computed by your code, following this structure:
```json
{json.dumps(REPORT_SCHEMA, indent=2)}
```
  3. `report.md` - a concise, honest report with a dataset-specific `## Limitations` section and worst-slice result (when sliceable columns exist).
"""


def repair_prompt(error: str) -> str:
    return (
        "The script did not complete successfully. Details (truncated):\n```\n" + error[-3000:] + "\n```\n"
        "Reply with ONE complete corrected ```python code block (the full script, not a diff)."
    )


def flatten_for_cli(system: str, messages: list[dict]) -> str:
    out = [f"[SYSTEM]\n{system}\n"]
    for m in messages:
        out.append(f"[{m['role'].upper()}]\n{m['content']}\n")
    out.append("[ASSISTANT]\n")
    return "\n".join(out)
