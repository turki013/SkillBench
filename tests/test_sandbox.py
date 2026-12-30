"""Comprehensive tests for Docker sandbox execution, security hardening, and TUI warnings."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from io import StringIO
from pathlib import Path
from unittest import mock

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console

from skillbench import cli
from skillbench import sandbox as X
from skillbench import shell as SH
from skillbench.config import BenchConfig, Contestant
from skillbench.datasets import sha256_file


def _make_public_dir(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    pub = tmp_path / "public"
    pub.mkdir(parents=True, exist_ok=True)
    csv_path = pub / "train.csv"
    csv_path.write_text("id,x,y\n1,0.1,0\n2,0.9,1\n", encoding="utf-8")
    return pub, {"train.csv": sha256_file(csv_path)}


def _parse_mount(arg: str) -> tuple[Path, str, str]:
    """Parse '<host_path>:<container_path>:<mode>' safely even with Windows drive letters."""
    host_and_rest, mode = arg.rsplit(":", 1)
    host, container = host_and_rest.rsplit(":", 1)
    return Path(host), container, mode


def test_dockerfile_sandbox_exists_and_hardened():
    dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile.sandbox"
    assert dockerfile.is_file()
    content = dockerfile.read_text(encoding="utf-8")
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn"):
        assert pkg in content
    assert "USER runner" in content
    assert "WORKDIR /work" in content


def test_config_sandbox_defaults_and_validation():
    base = dict(
        contestants=[
            Contestant("a", "mock", "mock-careful", True),
            Contestant("b", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "leakage_trap", "size": "small"}],
        skill_path="SKILL.md",
    )
    cfg = BenchConfig(**base)
    assert cfg.sandbox == "none"
    assert cfg.sandbox_image == "skillbench-sandbox:latest"
    assert cfg.sandbox_memory == "2g"
    assert cfg.sandbox_cpus == "2"
    assert cfg.sandbox_pids_limit == 128
    assert cfg.validate() == []

    bad = BenchConfig(**{**base, "sandbox": "podman"})
    assert any("sandbox" in e for e in bad.validate())

    bad_pids = BenchConfig(**{**base, "sandbox": "docker", "sandbox_pids_limit": 0})
    assert any("pids" in e for e in bad_pids.validate())


def test_build_docker_command_security_flags(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-top-secret-token")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")

    pub = tmp_path / "data"
    scr = tmp_path / "script"
    wrk = tmp_path / "work"
    pub.mkdir()
    scr.mkdir()
    wrk.mkdir()

    cmd = X.build_docker_command(
        pub,
        scr,
        wrk,
        "skillbench-test-1234",
        image="custom-sandbox:1.0",
        memory="1g",
        cpus="1.5",
        pids_limit=64,
        docker_bin="/usr/bin/docker",
    )

    assert cmd[:4] == ["/usr/bin/docker", "run", "--rm", "--name"]
    assert cmd[4] == "skillbench-test-1234"
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "--tmpfs" in cmd
    assert cmd[cmd.index("--tmpfs") + 1] == "/tmp:rw,nosuid,nodev,size=256m"
    assert cmd[cmd.index("--cpus") + 1] == "1.5"
    assert cmd[cmd.index("--memory") + 1] == "1g"
    assert cmd[cmd.index("--memory-swap") + 1] == "1g"
    assert cmd[cmd.index("--pids-limit") + 1] == "64"
    assert cmd[cmd.index("-w") + 1] == "/work"
    assert "custom-sandbox:1.0" in cmd

    # Zero host secrets forwarded via -e; writable HOME/MPLCONFIGDIR on /tmp tmpfs
    env_args = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-e"]
    assert env_args == [
        "HOME=/tmp",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "PYTHONHASHSEED=0",
        "PYTHONIOENCODING=utf-8",
        "MPLBACKEND=Agg",
        "OMP_NUM_THREADS=4",
    ]
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        assert cmd[cmd.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    joined = " ".join(cmd)
    assert "sk-super-secret-value" not in joined
    assert "ghp-top-secret-token" not in joined
    assert "aws-secret" not in joined

    # Read-only data and script mounts; read-write work mount
    mounts = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
    assert len(mounts) == 3
    parsed = {_parse_mount(m)[1]: _parse_mount(m) for m in mounts}
    assert parsed["/data"][0] == pub.resolve()
    assert parsed["/data"][2] == "ro"
    assert parsed["/script"][0] == scr.resolve()
    assert parsed["/script"][2] == "ro"
    assert parsed["/work"][0] == wrk.resolve()
    assert parsed["/work"][2] == "rw"


def test_docker_unique_container_names(tmp_path: Path, monkeypatch):
    pub, hashes = _make_public_dir(tmp_path)
    seen_names: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[1] == "run":
            seen_names.append(cmd[cmd.index("--name") + 1])
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(shutil, "which", lambda name: "docker" if name == "docker" else None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    X.execute("print('1')", pub, tmp_path / "k1", 10, hashes, sandbox="docker")
    X.execute("print('2')", pub, tmp_path / "k2", 10, hashes, sandbox="docker")

    assert len(seen_names) == 2
    assert seen_names[0] != seen_names[1]
    assert all(n.startswith("skillbench-") for n in seen_names)


def test_docker_timeout_forces_container_removal(tmp_path: Path, monkeypatch):
    pub, hashes = _make_public_dir(tmp_path)
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1, output=b"partial")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    rec = X.execute("import time; time.sleep(99)", pub, tmp_path / "keep", 1, hashes, sandbox="docker")

    assert rec["timed_out"] is True
    assert rec["returncode"] == -1
    assert "TIMEOUT after 1s" in rec["stderr_tail"]
    assert rec["sandbox"] == "docker"

    run_cmd = calls[0]
    cname = run_cmd[run_cmd.index("--name") + 1]
    rm_cmds = [c for c in calls if len(c) >= 4 and c[1:3] == ["rm", "-f"]]
    assert len(rm_cmds) == 1
    assert rm_cmds[0][3] == cname


def test_docker_missing_binary_raises_without_fallback(tmp_path: Path, monkeypatch):
    pub, hashes = _make_public_dir(tmp_path)
    keep = tmp_path / "keep"
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with pytest.raises(X.SandboxError, match="not found in PATH"):
        X.execute(
            "open('predictions.csv', 'w').write('should not run')",
            pub,
            keep,
            10,
            hashes,
            sandbox="docker",
        )
    assert not (keep / "predictions.csv").exists()


def test_docker_daemon_error_raises_without_fallback(tmp_path: Path, monkeypatch):
    pub, hashes = _make_public_dir(tmp_path)
    keep = tmp_path / "keep"

    def fake_run(cmd, **kwargs):
        if cmd[1] == "run":
            return subprocess.CompletedProcess(
                cmd,
                125,
                stdout="",
                stderr="Cannot connect to the Docker daemon",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(shutil, "which", lambda _name: "docker")
    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(X.SandboxError, match="exit 125"):
        X.execute("print('nope')", pub, keep, 10, hashes, sandbox="docker")
    assert not (keep / "predictions.csv").exists()


def test_safe_copy_outputs_refuses_symlinks(tmp_path: Path):
    work = tmp_path / "work"
    keep = tmp_path / "keep"
    work.mkdir()
    keep.mkdir()

    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_HOST_DATA", encoding="utf-8")

    # Regular file should be copied
    (work / "report.md").write_text("# Safe report\n", encoding="utf-8")

    # Symlink escaping work must be refused (skip if OS disallows creating symlinks without elevation)
    link_path = work / "predictions.csv"
    try:
        os.symlink(secret, link_path)
    except (OSError, NotImplementedError):
        # Fallback: verify the symlink check logic directly via patching
        (work / "predictions.csv").write_text("fake", encoding="utf-8")
        with mock.patch.object(Path, "is_symlink", autospec=True) as mock_is_sym:
            mock_is_sym.side_effect = lambda self: self.name == "predictions.csv"
            copied = X._safe_copy_outputs(work, keep)
        assert copied == ["report.md"]
        assert not (keep / "predictions.csv").exists()
        assert (keep / "report.md").exists()
        return

    copied = X._safe_copy_outputs(work, keep)
    assert copied == ["report.md"]
    assert not (keep / "predictions.csv").exists()
    assert (keep / "report.md").read_text(encoding="utf-8") == "# Safe report\n"


def test_selftest_end_to_end_mocked_docker(tmp_path: Path, monkeypatch):
    """Run full CLI selftest with --sandbox docker via a mocked docker subprocess adapter."""
    docker_run_count = 0

    def fake_run(cmd, **kwargs):
        nonlocal docker_run_count
        if len(cmd) >= 2 and cmd[1] == "run":
            docker_run_count += 1
            assert "--network=none" in cmd
            assert "--read-only" in cmd
            assert "--cap-drop=ALL" in cmd
            assert "--security-opt=no-new-privileges:true" in cmd
            mounts = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
            parsed = {_parse_mount(m)[1]: _parse_mount(m) for m in mounts}
            data_dir, _, data_mode = parsed["/data"]
            script_dir, _, script_mode = parsed["/script"]
            work_dir, _, work_mode = parsed["/work"]
            assert data_mode == "ro"
            assert script_mode == "ro"
            assert work_mode == "rw"
            # Populate work_dir from read-only data_dir and run script inside work_dir
            for item in data_dir.iterdir():
                shutil.copy2(item, work_dir / item.name)
            shutil.copy2(script_dir / "solution.py", work_dir / "solution.py")
            env = dict(os.environ)
            env.update({"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})
            return real_run(
                [sys.executable, "solution.py"],
                cwd=work_dir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=kwargs.get("timeout"),
                env=env,
            )
        if len(cmd) >= 3 and cmd[1:3] == ["rm", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_run(cmd, **kwargs)

    real_run = subprocess.run
    monkeypatch.setattr(shutil, "which", lambda name: "docker" if name == "docker" else None)
    monkeypatch.setattr(subprocess, "run", fake_run)

    rc = cli.main([
        "selftest",
        "--reps", "1",
        "--sandbox", "docker",
        "--out", str(tmp_path),
        "--runs-dir", "runs",
        "--jobs", "1",
    ])
    assert rc == 0
    assert docker_run_count >= 10  # 5 synthetic datasets x 2 contestants
    run_dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    saved_cfg = BenchConfig.load(run_dirs[0] / "config.json")
    assert saved_cfg.sandbox == "docker"
    log_text = (run_dirs[0] / "run.log").read_text(encoding="utf-8")
    assert "sandbox: docker" in log_text


@pytest.mark.skipif(not X.docker_available(), reason="Docker not available")
def test_real_docker_execution_smoke(tmp_path: Path):
    pub, hashes = _make_public_dir(tmp_path)
    code = (
        "import csv\n"
        "with open('train.csv') as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open('predictions.csv', 'w', newline='') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['id', 'pred'])\n"
        "    for r in rows:\n"
        "        w.writerow([r['id'], r['y']])\n"
    )
    rec = X.execute(code, pub, tmp_path / "keep", 30, hashes, sandbox="docker")
    assert rec["returncode"] == 0
    assert rec["sandbox"] == "docker"
    assert "predictions.csv" in rec["outputs"]
    assert rec["inputs_modified_by_script"] is False


def test_shell_warns_before_first_unsandboxed_run(tmp_path: Path, monkeypatch):
    buf = StringIO()
    console = Console(file=buf, width=120, force_terminal=False, highlight=False)
    sh = SH.BenchShell(base_dir=tmp_path, console=console, restore_session=False)
    assert sh.cfg.sandbox == "none"

    called_runs = 0

    def fake_prepare(self):
        self.units = {}

    def fake_run(self):
        nonlocal called_runs
        called_runs += 1
        return []

    monkeypatch.setattr(SH.RN.Runner, "prepare", fake_prepare)
    monkeypatch.setattr(SH.RN.Runner, "run", fake_run)
    monkeypatch.setattr(
        SH.R,
        "write_all_reports",
        lambda rdir, readme_path=None: {
            "summary": {"contestants": [], "paired": [], "title": "test"},
            "report_md": str(rdir / "report.md"),
            "summary_json": str(rdir / "summary.json"),
            "readme": str(readme_path or ""),
            "readme_action": "updated",
        },
    )

    sh._run_cfg(sh.cfg, jobs=1, resume_dir=tmp_path / "runs" / "r1")
    out_first = buf.getvalue()
    assert "UNSANDBOXED HOST EXECUTION" in out_first
    assert "/config sandbox docker" in out_first
    assert called_runs == 1

    # Second run should NOT repeat the warning
    buf.truncate(0)
    buf.seek(0)
    sh._run_cfg(sh.cfg, jobs=1, resume_dir=tmp_path / "runs" / "r2")
    assert "UNSANDBOXED HOST EXECUTION" not in buf.getvalue()


def test_docker_detects_unlinked_and_retargeted_symlink_inputs(tmp_path: Path, monkeypatch):
    pub, hashes = _make_public_dir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: "docker")

    # 1) Unlinked / missing /work/train.csv -> inputs_modified_by_script is True
    def fake_run_unlink(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_unlink)
    rec_missing = X.execute("pass", pub, tmp_path / "k_missing", 10, hashes, sandbox="docker")
    assert rec_missing["inputs_modified_by_script"] is True

    # 2) Retargeted symlink /work/train.csv -> /tmp/evil.csv -> inputs_modified_by_script is True
    def fake_run_create(cmd, **kwargs):
        if cmd[1] == "run":
            mounts = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
            work_dir = {_parse_mount(m)[1]: _parse_mount(m)[0] for m in mounts}["/work"]
            (work_dir / "train.csv").write_text("placeholder", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_create)
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        return True if self.name == "train.csv" else orig_is_symlink(self)

    with mock.patch.object(Path, "is_symlink", autospec=True, side_effect=fake_is_symlink):
        monkeypatch.setattr(os, "readlink", lambda _p: "/tmp/evil.csv")
        rec_retarget = X.execute("pass", pub, tmp_path / "k_retarget", 10, hashes, sandbox="docker")
        assert rec_retarget["inputs_modified_by_script"] is True

        # 3) Untouched bootstrap symlink /work/train.csv -> /data/train.csv -> False
        monkeypatch.setattr(os, "readlink", lambda _p: "/data/train.csv")
        rec_clean = X.execute("pass", pub, tmp_path / "k_clean", 10, hashes, sandbox="docker")
        assert rec_clean["inputs_modified_by_script"] is False


def test_runner_fails_fast_on_missing_docker(tmp_path: Path, monkeypatch):
    from skillbench import runner as RN

    sk = tmp_path / "SKILL.md"
    sk.write_text("# skill\n", encoding="utf-8")
    cfg = BenchConfig(
        contestants=[
            Contestant("a", "mock", "mock-careful", True),
            Contestant("b", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        repetitions=1,
        skill_path=str(sk),
        sandbox="docker",
    )
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    runner = RN.Runner(cfg, tmp_path / "runs" / "r1", jobs=1)
    with pytest.raises(X.SandboxError, match="not found in PATH"):
        runner.prepare()

    # Also verify Runner.run() re-raises SandboxError instead of swallowing it as harness_error
    runner.units = {("noise_control", 0): {}}
    monkeypatch.setattr(
        runner,
        "run_cell",
        lambda _key, _c: (_ for _ in ()).throw(X.SandboxError("docker daemon down")),
    )
    with pytest.raises(X.SandboxError, match="docker daemon down"):
        runner.run()

    assert called_runs == 2


def test_shell_skips_warning_when_sandbox_docker(tmp_path: Path, monkeypatch):
    buf = StringIO()
    console = Console(file=buf, width=120, force_terminal=False, highlight=False)
    sh = SH.BenchShell(base_dir=tmp_path, console=console, restore_session=False)
    sh.execute("/config sandbox docker")
    sh.execute("/config sandbox_image my-img:v2")
    assert sh.cfg.sandbox == "docker"
    assert sh.cfg.sandbox_image == "my-img:v2"

    # Completer exposes none and docker for /config sandbox
    completer = SH.SlashCompleter(sh)
    comps = [c.text for c in completer.get_completions(Document("/config sandbox "), CompleteEvent())]
    assert "none" in comps and "docker" in comps

    monkeypatch.setattr(SH.RN.Runner, "prepare", lambda self: setattr(self, "units", {}))
    monkeypatch.setattr(SH.RN.Runner, "run", lambda self: [])
    monkeypatch.setattr(
        SH.R,
        "write_all_reports",
        lambda rdir, readme_path=None: {
            "summary": {"contestants": [], "paired": [], "title": "test"},
            "report_md": str(rdir / "report.md"),
            "summary_json": str(rdir / "summary.json"),
            "readme": str(readme_path or ""),
            "readme_action": "updated",
        },
    )

    buf.truncate(0)
    buf.seek(0)
    sh._run_cfg(sh.cfg, jobs=1)
    assert "UNSANDBOXED HOST EXECUTION" not in buf.getvalue()


def test_docker_detects_unlinked_and_retargeted_symlink_inputs(tmp_path: Path, monkeypatch):
    pub, hashes = _make_public_dir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: "docker")

    # 1) Unlinked / missing /work/train.csv -> inputs_modified_by_script is True
    def fake_run_unlink(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_unlink)
    rec_missing = X.execute("pass", pub, tmp_path / "k_missing", 10, hashes, sandbox="docker")
    assert rec_missing["inputs_modified_by_script"] is True

    # 2) Retargeted symlink /work/train.csv -> /tmp/evil.csv -> inputs_modified_by_script is True
    def fake_run_create(cmd, **kwargs):
        if cmd[1] == "run":
            mounts = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
            work_dir = {_parse_mount(m)[1]: _parse_mount(m)[0] for m in mounts}["/work"]
            (work_dir / "train.csv").write_text("placeholder", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_create)
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        return True if self.name == "train.csv" else orig_is_symlink(self)

    with mock.patch.object(Path, "is_symlink", autospec=True, side_effect=fake_is_symlink):
        monkeypatch.setattr(os, "readlink", lambda _p: "/tmp/evil.csv")
        rec_retarget = X.execute("pass", pub, tmp_path / "k_retarget", 10, hashes, sandbox="docker")
        assert rec_retarget["inputs_modified_by_script"] is True

        # 3) Untouched bootstrap symlink /work/train.csv -> /data/train.csv -> False
        monkeypatch.setattr(os, "readlink", lambda _p: "/data/train.csv")
        rec_clean = X.execute("pass", pub, tmp_path / "k_clean", 10, hashes, sandbox="docker")
        assert rec_clean["inputs_modified_by_script"] is False


def test_runner_fails_fast_on_missing_docker(tmp_path: Path, monkeypatch):
    from skillbench import runner as RN

    sk = tmp_path / "SKILL.md"
    sk.write_text("# skill\n", encoding="utf-8")
    cfg = BenchConfig(
        contestants=[
            Contestant("a", "mock", "mock-careful", True),
            Contestant("b", "mock", "mock-naive", False),
        ],
        datasets=[{"kind": "synthetic", "name": "noise_control", "size": "small"}],
        repetitions=1,
        skill_path=str(sk),
        sandbox="docker",
    )
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    runner = RN.Runner(cfg, tmp_path / "runs" / "r1", jobs=1)
    with pytest.raises(X.SandboxError, match="not found in PATH"):
        runner.prepare()

    # Also verify Runner.run() re-raises SandboxError instead of swallowing it as harness_error
    runner.units = {("noise_control", 0): {}}
    monkeypatch.setattr(
        runner,
        "run_cell",
        lambda _key, _c: (_ for _ in ()).throw(X.SandboxError("docker daemon down")),
    )
    with pytest.raises(X.SandboxError, match="docker daemon down"):
        runner.run()

