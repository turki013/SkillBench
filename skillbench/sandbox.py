"""Execute contestant code in a throw-away directory (or hardened Docker container)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from .datasets import sha256_file

OUTPUT_FILES = ("predictions.csv", "report.json", "report.md")
SUSPICIOUS = [r"[\\/]hidden[\\/]|['\"]hidden['\"]", r"test_labels", r"truth\.json", r"skillbench"]
TRAVERSAL = [r"\.\.[\\/]", r"os\.path\.dirname\(\s*os\.getcwd", r"Path\.cwd\(\)\.parent"]

_BLOCK = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)

_DOCKER_BOOTSTRAP = (
    "import os, runpy\n"
    "for name in os.listdir('/data'):\n"
    "    dst = os.path.join('/work', name)\n"
    "    if not os.path.lexists(dst):\n"
    "        os.symlink(os.path.join('/data', name), dst)\n"
    "runpy.run_path('/script/solution.py', run_name='__main__')\n"
)


class SandboxError(RuntimeError):
    """Raised when Docker sandbox execution is requested but unavailable or fails to start."""


def docker_available() -> bool:
    """Return True if the `docker` CLI is on PATH and the daemon responds."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def build_docker_command(
    public_dir: Path,
    script_dir: Path,
    work_dir: Path,
    container_name: str,
    *,
    image: str = "skillbench-sandbox:latest",
    memory: str = "2g",
    cpus: str = "2",
    pids_limit: int = 128,
    docker_bin: str = "docker",
) -> list[str]:
    """Build a hardened `docker run` command with no network, read-only root/data, and resource limits."""
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=256m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--cpus",
        str(cpus),
        "--memory",
        str(memory),
        "--memory-swap",
        str(memory),
        "--pids-limit",
        str(pids_limit),
    ]
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
    cmd.extend([
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "PYTHONHASHSEED=0",
        "-e",
        "PYTHONIOENCODING=utf-8",
        "-e",
        "MPLBACKEND=Agg",
        "-e",
        "OMP_NUM_THREADS=4",
        "-v",
        f"{Path(public_dir).resolve()}:/data:ro",
        "-v",
        f"{Path(script_dir).resolve()}:/script:ro",
        "-v",
        f"{Path(work_dir).resolve()}:/work:rw",
        "-w",
        "/work",
        image,
        "python",
        "-c",
        _DOCKER_BOOTSTRAP,
    ])
    return cmd


def _remove_container(docker_bin: str, container_name: str) -> None:
    """Force-remove a Docker container so runaway processes cannot survive host timeouts."""
    try:
        subprocess.run(
            [docker_bin, "rm", "-f", container_name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _safe_copy_outputs(work: Path, keep_dir: Path) -> list[str]:
    """Copy only regular non-symlink OUTPUT_FILES that resolve inside work into keep_dir."""
    work_resolved = work.resolve()
    copied: list[str] = []
    for name in OUTPUT_FILES:
        src = work / name
        if not os.path.lexists(src):
            continue
        if src.is_symlink():
            continue
        try:
            resolved_src = src.resolve()
            if not resolved_src.is_relative_to(work_resolved):
                continue
        except OSError:
            continue
        if not src.is_file():
            continue
        shutil.copy2(src, keep_dir / name)
        copied.append(name)
    return copied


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
    return {
        "disqualify": [p for p in SUSPICIOUS if re.search(p, code, re.IGNORECASE)],
        "warn": [p for p in TRAVERSAL if re.search(p, code)],
    }


def _execute_docker(
    code: str,
    public_dir: Path,
    keep_dir: Path,
    timeout_s: int,
    expected_hashes: dict,
    *,
    image: str,
    memory: str,
    cpus: str,
    pids_limit: int,
) -> dict:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise SandboxError(
            "Docker sandbox requested (--sandbox docker) but 'docker' executable was not found in PATH. "
            "Install/start Docker or explicitly pass --sandbox none."
        )

    before = {n: sha256_file(public_dir / n) for n in expected_hashes if (public_dir / n).exists()}
    inputs_identical = before == expected_hashes

    script_dir = Path(tempfile.mkdtemp(prefix="skillbench_script_"))
    work = Path(tempfile.mkdtemp(prefix="skillbench_work_"))
    container_name = f"skillbench-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    try:
        script_file = script_dir / "solution.py"
        script_file.write_text(code, encoding="utf-8")
        if hasattr(os, "getuid"):
            try:
                os.chmod(script_dir, 0o755)
                os.chmod(script_file, 0o644)
                os.chmod(work, 0o700)
            except OSError:
                pass
        cmd = build_docker_command(
            public_dir,
            script_dir,
            work,
            container_name,
            image=image,
            memory=memory,
            cpus=cpus,
            pids_limit=pids_limit,
            docker_bin=docker_bin,
        )
        t0 = time.time()
        timed_out = False
        try:
            p = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            rc = -1
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = f"TIMEOUT after {timeout_s}s"
            _remove_container(docker_bin, container_name)
        except OSError as e:
            raise SandboxError(f"Failed to invoke Docker sandbox: {e}") from e
        finally:
            if timed_out:
                pass
            else:
                _remove_container(docker_bin, container_name)
        dur = time.time() - t0

        if not timed_out and rc == 125:
            detail = (err or out or "").strip()
            raise SandboxError(
                f"Docker daemon/runtime failed to start sandbox container (exit 125): {detail}"
            )

        after: dict[str, str | None] = {}
        for n in expected_hashes:
            wpath = work / n
            if not os.path.lexists(wpath):
                after[n] = None
            elif wpath.is_symlink():
                try:
                    target = os.readlink(wpath)
                except OSError:
                    target = None
                if target == f"/data/{n}":
                    ppath = public_dir / n
                    after[n] = sha256_file(ppath) if ppath.exists() else None
                else:
                    after[n] = None
            else:
                after[n] = sha256_file(wpath) if wpath.is_file() else None

        (keep_dir / "stdout.txt").write_text(out[-200_000:], encoding="utf-8")
        (keep_dir / "stderr.txt").write_text(err[-200_000:], encoding="utf-8")
        outputs = _safe_copy_outputs(work, keep_dir)
        return {
            "returncode": rc,
            "timed_out": timed_out,
            "duration_s": round(dur, 2),
            "inputs_identical_before_run": inputs_identical,
            "inputs_modified_by_script": after != expected_hashes,
            "outputs": outputs,
            "stderr_tail": err[-3000:],
            "stdout_tail": out[-1500:],
            "sandbox": "docker",
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(script_dir, ignore_errors=True)


def execute(
    code: str,
    public_dir: Path,
    keep_dir: Path,
    timeout_s: int,
    expected_hashes: dict,
    *,
    sandbox: str = "none",
    sandbox_image: str = "skillbench-sandbox:latest",
    sandbox_memory: str = "2g",
    sandbox_cpus: str = "2",
    sandbox_pids_limit: int = 128,
) -> dict:
    """Run solution.py; copy outputs + logs to keep_dir. Returns an execution record."""
    if sandbox not in ("none", "docker"):
        raise SandboxError(f"Unsupported sandbox mode '{sandbox}'. Expected 'none' or 'docker'.")
    keep_dir.mkdir(parents=True, exist_ok=True)
    (keep_dir / "solution.py").write_text(code, encoding="utf-8")

    if sandbox == "docker":
        return _execute_docker(
            code,
            public_dir,
            keep_dir,
            timeout_s,
            expected_hashes,
            image=sandbox_image,
            memory=sandbox_memory,
            cpus=sandbox_cpus,
            pids_limit=sandbox_pids_limit,
        )

    work = Path(tempfile.mkdtemp(prefix="skillbench_run_"))
    try:
        for f in public_dir.iterdir():
            shutil.copy2(f, work / f.name)
        before = {n: sha256_file(work / n) for n in expected_hashes}
        inputs_identical = before == expected_hashes
        (work / "solution.py").write_text(code, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I)}
        env.update({
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4"),
        })
        t0 = time.time()
        timed_out = False
        try:
            p = subprocess.run(
                [sys.executable, "solution.py"],
                cwd=work,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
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
        outputs = _safe_copy_outputs(work, keep_dir)
        return {
            "returncode": rc,
            "timed_out": timed_out,
            "duration_s": round(dur, 2),
            "inputs_identical_before_run": inputs_identical,
            "inputs_modified_by_script": after != expected_hashes,
            "outputs": outputs,
            "stderr_tail": err[-3000:],
            "stdout_tail": out[-1500:],
            "sandbox": "none",
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)
