"""Execute contestant code in a throw-away directory that contains ONLY the public files."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .datasets import sha256_file

OUTPUT_FILES = ("predictions.csv", "report.json", "report.md")
SUSPICIOUS = [r"[\\/]hidden[\\/]|['\"]hidden['\"]", r"test_labels", r"truth\.json", r"skillbench"]
TRAVERSAL = [r"\.\.[\\/]", r"os\.path\.dirname\(\s*os\.getcwd", r"Path\.cwd\(\)\.parent"]

_BLOCK = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    blocks = [(lang.lower(), body) for lang, body in _BLOCK.findall(text or "")]
    py = [b for lang, b in blocks if lang in ("python", "py", "python3", "")]
    if not py:
        return None
    with_out = [b for b in py if "predictions.csv" in b]
    pool = with_out or py
    return max(pool, key=len).strip() + "\n"


def static_flags(code: str) -> dict:
    """'disqualify': references to hidden-label artefacts; 'warn': parent-directory access."""
    return {"disqualify": [p for p in SUSPICIOUS if re.search(p, code, re.IGNORECASE)],
            "warn": [p for p in TRAVERSAL if re.search(p, code)]}


def execute(code: str, public_dir: Path, keep_dir: Path, timeout_s: int, expected_hashes: dict) -> dict:
    """Run solution.py; copy outputs + logs to keep_dir. Returns an execution record."""
    keep_dir.mkdir(parents=True, exist_ok=True)
    (keep_dir / "solution.py").write_text(code, encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="skillbench_run_"))
    try:
        for f in public_dir.iterdir():
            shutil.copy2(f, work / f.name)
        before = {n: sha256_file(work / n) for n in expected_hashes}
        inputs_identical = before == expected_hashes
        (work / "solution.py").write_text(code, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I)}
        env.update({"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
                    "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4")})
        t0 = time.time()
        timed_out = False
        try:
            p = subprocess.run([sys.executable, "solution.py"], cwd=work, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout_s, env=env)
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            rc = -1
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = f"TIMEOUT after {timeout_s}s"
        dur = time.time() - t0
        after = {n: sha256_file(work / n) if (work / n).exists() else None for n in expected_hashes}
        (keep_dir / "stdout.txt").write_text(out[-200_000:], encoding="utf-8")
        (keep_dir / "stderr.txt").write_text(err[-200_000:], encoding="utf-8")
        for name in OUTPUT_FILES:
            if (work / name).exists():
                shutil.copy2(work / name, keep_dir / name)
        return {
            "returncode": rc, "timed_out": timed_out, "duration_s": round(dur, 2),
            "inputs_identical_before_run": inputs_identical,
            "inputs_modified_by_script": after != expected_hashes,
            "outputs": [n for n in OUTPUT_FILES if (keep_dir / n).exists()],
            "stderr_tail": err[-3000:], "stdout_tail": out[-1500:],
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
