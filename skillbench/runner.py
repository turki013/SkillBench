"""Orchestrates a benchmark run: materialise data once per unit, run every contestant on it, score."""
from __future__ import annotations

import json
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from . import agent_runner as AR
from . import datasets as D
from . import prompts as P
from . import sandbox as X
from . import scoring as S
from . import telemetry as T
from .config import BenchConfig, Contestant
from .providers import ProviderError, make_provider


def unit_seed(cfg: BenchConfig, rep: int) -> int:
    return int(cfg.seed + 1000 * rep)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-")[:40] or "run"


class Runner:
    def __init__(self, cfg: BenchConfig, run_dir: Path, ui=None, jobs: int = 1):
        self.cfg, self.run_dir, self.ui, self.jobs = cfg, Path(run_dir), ui, max(1, jobs)
        self.bundles: dict[tuple[str, int], D.Bundle] = {}
        self.units: dict[tuple[str, int], dict] = {}
        self.skill = None
        self._lock = threading.Lock()
        self._done = 0
        self._total = 0

    # ------------------------------------------------------------------ setup
    @staticmethod
    def new_run_dir(cfg: BenchConfig, base: Path) -> Path:
        rid = datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + slug(cfg.title)
        d = base / cfg.out_dir / rid
        d.mkdir(parents=True, exist_ok=False)
        return d

    def log(self, kind: str, msg: str):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().isoformat(timespec="seconds")
        with self._lock:
            try:
                with (self.run_dir / "run.log").open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(f"{stamp} [{kind.upper()}] {msg}\n")
            except OSError:
                pass
            if self.ui:
                self.ui.event(kind, msg)

    def prepare(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.save(self.run_dir / "config.json")
        if any(c.use_skill for c in self.cfg.contestants):
            self.skill = P.load_skill(self.cfg.skill_path, self.cfg.skill_refs)
            (self.run_dir / "skill_snapshot.md").write_text(self.skill["text"], encoding="utf-8")
            manifest = AR.snapshot_skill_manifest(self.cfg.skill_path, run_dir=self.run_dir)
            (self.run_dir / "skill_manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self.log("info", f"skill '{self.skill['name']}' loaded: {self.skill['chars']} chars, "
                             f"{manifest['total_files']} file(s), sha256 {self.skill['sha256'][:12]}")
        data_root = self.run_dir / "data"
        for spec in self.cfg.datasets:
            for rep in range(self.cfg.repetitions):
                seed = unit_seed(self.cfg, rep)
                b = D.build_bundle(spec, seed)
                key = (b.name, rep)
                unit_file = data_root / b.name / f"rep{rep}" / "unit.json"
                info = D.materialise(b, data_root / b.name / f"rep{rep}")
                if unit_file.exists():
                    unit = json.loads(unit_file.read_text(encoding="utf-8"))
                    if unit["public_sha256"] != info["public_sha256"]:
                        raise RuntimeError(f"dataset {b.name} rep{rep} regenerated differently - aborting resume")
                else:
                    anchors = S.compute_anchors(b, seed)
                    unit = {"dataset": b.name, "title": b.title, "rep": rep, "seed": seed, "source": b.source,
                            "spec": spec, "task_type": b.task_type, "metric": b.metric, "target": b.target,
                            "n_train": int(len(b.train)), "n_test": int(len(b.test_X)), "truth": b.truth,
                            "anchors": anchors, "notes": b.notes, **info}
                    unit_file.write_text(json.dumps(unit, indent=2, default=float), encoding="utf-8")
                self.bundles[key] = b
                self.units[key] = unit
                self.log("data", f"{b.name} rep{rep}: train {unit['n_train']} / test {unit['n_test']} rows, "
                                 f"train.csv sha256 {unit['public_sha256']['train.csv'][:12]}")
        self.log("ready", f"{len(self.units)} dataset units materialised and SHA-256 verified")
        if self.cfg.sandbox == "docker":
            if not shutil.which("docker"):
                raise X.SandboxError(
                    "Docker sandbox requested (--sandbox docker) but 'docker' executable was not found in PATH. "
                    "Install/start Docker or explicitly pass --sandbox none."
                )
            self.log(
                "info",
                f"sandbox: docker (image={self.cfg.sandbox_image}, cpus={self.cfg.sandbox_cpus}, "
                f"memory={self.cfg.sandbox_memory}, pids_limit={self.cfg.sandbox_pids_limit})",
            )
        else:
            self.log("warn", "sandbox: none (UNSANDBOXED host execution)")

    # ------------------------------------------------------------------ cells
    def cell_dir(self, ds: str, rep: int, label: str) -> Path:
        return self.run_dir / "cells" / ds / f"rep{rep}" / label

    def run_cell(self, key, c: Contestant) -> dict:
        ds, rep = key
        b, unit = self.bundles[key], self.units[key]
        cdir = self.cell_dir(ds, rep, c.label)
        done = cdir / "cell.json"
        if done.exists():
            return json.loads(done.read_text(encoding="utf-8"))
        t_cell_start = time.perf_counter()
        cdir.mkdir(parents=True, exist_ok=True)
        if self.cfg.mode == "agent":
            rec = AR.run_agent_cell(
                self.cfg, b, unit, c, cdir, self.skill if c.use_skill else None, self.run_dir
            )
            rec["wall_time_s"] = round(time.perf_counter() - t_cell_start, 4)
            rec["telemetry"] = T.extract_cell_telemetry(rec, options=c.options)
            done.write_text(json.dumps(rec, indent=2, default=float), encoding="utf-8")
            return rec
        prov = make_provider(c.provider, c.model, c.options)
        system = P.system_prompt(self.skill if c.use_skill else None)
        messages = [{"role": "user", "content": P.user_prompt(b, self.cfg.exec_timeout_s, self.cfg.senior_mode)}]
        (cdir / "system_prompt.txt").write_text(system, encoding="utf-8")
        rec = {"mode": self.cfg.mode, "dataset": ds, "rep": rep, "label": c.label, "provider": c.provider,
               "model": c.model, "use_skill": c.use_skill, "status": "failed", "attempts": [], "error": None,
               "flags": {}}
        final_dir = None
        public = Path(unit["public_dir"])
        hashes = unit["public_sha256"]
        for k in range(1, self.cfg.max_attempts + 1):
            att = {"attempt": k}
            try:
                comp = prov.complete(system, messages, self.cfg.temperature, self.cfg.max_tokens,
                                     seed=unit_seed(self.cfg, rep))
            except ProviderError as e:
                rec.update(status="provider_error", error=str(e)[:800])
                att["error"] = "provider_error"
                rec["attempts"].append(att)
                break
            (cdir / f"response_{k}.md").write_text(comp.text, encoding="utf-8")
            att.update(latency_s=round(comp.latency_s, 2), usage=comp.usage, response_chars=len(comp.text))
            code = X.extract_code(comp.text)
            if not code:
                att["error"] = "no python code block in the answer"
                rec["attempts"].append(att)
                messages += [{"role": "assistant", "content": comp.text},
                             {"role": "user", "content": P.repair_prompt(att["error"])}]
                continue
            flags = X.static_flags(code)
            if flags["warn"] or flags["disqualify"]:
                rec["flags"][f"attempt{k}"] = flags
            if flags["disqualify"]:
                rec.update(status="disqualified", error=f"code references hidden artefacts: {flags['disqualify']}")
                (cdir / f"attempt{k}").mkdir(exist_ok=True)
                (cdir / f"attempt{k}" / "solution.py").write_text(code, encoding="utf-8")
                rec["attempts"].append(att)
                break
            adir = cdir / f"attempt{k}"
            ex = X.execute(
                code,
                public,
                adir,
                self.cfg.exec_timeout_s,
                hashes,
                sandbox=self.cfg.sandbox,
                sandbox_image=self.cfg.sandbox_image,
                sandbox_memory=self.cfg.sandbox_memory,
                sandbox_cpus=self.cfg.sandbox_cpus,
                sandbox_pids_limit=self.cfg.sandbox_pids_limit,
            )
            att["exec"] = {k2: v for k2, v in ex.items() if k2 not in ("stderr_tail", "stdout_tail")}
            final_dir = adir
            _, perr = S.load_predictions(adir / "predictions.csv", b.test_y[b.id_col], b.metric)
            _, rerr = S.load_report_json(adir / "report.json")
            problem = None
            if ex["returncode"] != 0:
                problem = ex["stderr_tail"] or f"exit code {ex['returncode']}"
            elif perr or rerr:
                problem = "; ".join(x for x in (perr, rerr) if x) + ("\nstdout tail:\n" + ex["stdout_tail"])
            att["error"] = (problem or "")[:600] or None
            rec["attempts"].append(att)
            if not problem:
                rec["status"] = "ok"
                break
            messages += [{"role": "assistant", "content": comp.text},
                         {"role": "user", "content": P.repair_prompt(problem)}]
        (cdir / "messages.json").write_text(json.dumps(messages, indent=1, ensure_ascii=False), encoding="utf-8")
        if rec["status"] in ("ok", "failed") and final_dir is not None:
            rec["final_dir"] = str(final_dir.relative_to(self.run_dir))
            rec["score"] = S.score_outputs(b, final_dir, unit["anchors"], self.cfg.weights)
        elif rec["status"] in ("failed", "disqualified"):
            rec["final_dir"] = None
            rec["score"] = zero_score(b, unit, self.cfg.weights)
        else:  # provider_error: excluded from paired statistics, not scored
            rec["final_dir"] = None
            rec["score"] = None
        rec["n_attempts"] = len(rec["attempts"])
        rec["wall_time_s"] = round(time.perf_counter() - t_cell_start, 4)
        rec["telemetry"] = T.extract_cell_telemetry(rec, options=c.options)
        rec["finished_at"] = datetime.now().isoformat(timespec="seconds")
        done.write_text(json.dumps(rec, indent=2, default=float), encoding="utf-8")
        return rec

    def run(self) -> list[dict]:
        rng = random.Random(self.cfg.seed)
        jobs = []
        for key in self.units:
            order = list(self.cfg.contestants)
            rng.shuffle(order)  # randomised order per unit
            jobs += [(key, c) for c in order]
        self._total = len(jobs)
        out = []

        def one(job):
            key, c = job
            t0 = time.time()
            self.log("start", f"{key[0]} rep{key[1]} | {c.display}")
            try:
                rec = self.run_cell(key, c)
            except X.SandboxError:
                raise
            except Exception as e:  # noqa: BLE001 - keep the run alive, record the harness error
                rec = {"dataset": key[0], "rep": key[1], "label": c.label, "status": "harness_error",
                       "error": f"{type(e).__name__}: {e}", "score": None, "attempts": []}
                cdir = self.cell_dir(key[0], key[1], c.label)
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "harness_error.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            with self._lock:
                self._done += 1
                done = self._done
            score = (rec.get("score") or {}).get("total")
            result = (f"{key[0]} rep{key[1]} | {c.label} | {c.model} | {rec.get('status')} | "
                      f"score={score if score is not None else '-'} | elapsed={time.time() - t0:.2f}s")
            if rec.get("error"):
                result += f" | error={rec['error']}"
            if rec.get("attempts"):
                result += f" | attempts={json.dumps(rec['attempts'], ensure_ascii=False, default=str)}"
            self.log("result", result)
            if self.ui:
                with self._lock:
                    self.ui.cell_done(done, self._total, rec, c, time.time() - t0)
            return rec

        if self.jobs == 1:
            out = [one(j) for j in jobs]
        else:
            with ThreadPoolExecutor(max_workers=self.jobs) as ex:
                futs = [ex.submit(one, j) for j in jobs]
                out = [f.result() for f in as_completed(futs)]
        return out


def clear_error_cells(run_dir: Path) -> int:
    """Remove cell.json / harness_error.json for errored cells so a resumed run retries them."""
    removed = 0
    cells_root = Path(run_dir) / "cells"
    if not cells_root.is_dir():
        return 0
    for cf in cells_root.glob("*/*/*/cell.json"):
        try:
            data = json.loads(cf.read_text(encoding="utf-8"))
            if data.get("status") in ("provider_error", "harness_error"):
                cf.unlink()
                removed += 1
        except Exception:  # noqa: BLE001
            continue
    for hf in cells_root.glob("*/*/*/harness_error.json"):
        try:
            hf.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def zero_score(b: D.Bundle, unit: dict, weights: dict) -> dict:
    perf_applicable = S.normalised_performance(b.metric, unit["anchors"]["reference"], unit["anchors"], b.truth)
    checks = S.trap_checks({}, b.truth)
    comps = {"performance": 0.0 if perf_applicable is not None else None,
             "traps": 0.0 if checks else None, "calibration": 0.0, "reporting": 0.0}
    total, used = S.combine(comps, weights)
    return {"valid_predictions": False, "prediction_error": "no executable output", "report_json_error": None,
            "metric": b.metric, "metric_value": None, "perf_norm_unclipped": None, "components": comps,
            "weights_used": used, "total": total, "trap_checks": {k: 0.0 for k in checks},
            "calibration": {"claimed": None, "ci": [None, None], "actual": None, "gap": None, "covered": None,
                            "score": 0.0},
            "reporting": {"score": 0.0}, "claimed_split": None, "unknown_issue_types": []}
