"""Benchmark configuration (JSON). The wizard writes one; `run --config` replays it exactly."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .scoring import DEFAULT_WEIGHTS

DEFAULT_RESULTS_PATH = "BENCHMARK_RESULTS.md"
_DISABLED_README_VALUES = {"", "none", "off", "null", "false"}


def normalize_readme_path(raw: str | Path | None) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip()
    if val.lower() in _DISABLED_README_VALUES:
        return None
    return val


@dataclass
class Contestant:
    label: str
    provider: str
    model: str
    use_skill: bool
    options: dict = field(default_factory=dict)

    @property
    def display(self) -> str:
        return f"{self.label}: {self.model} [{'skill' if self.use_skill else 'no skill'}]"


@dataclass
class BenchConfig:
    contestants: list[Contestant]
    datasets: list[dict]
    repetitions: int = 3
    seed: int = 20261228
    temperature: float = 0.2
    max_tokens: int = 16384
    max_attempts: int = 3
    exec_timeout_s: int = 600
    skill_path: str | None = None
    skill_refs: list[str] = field(default_factory=list)
    senior_mode: bool = False
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    n_boot: int = 5000
    out_dir: str = "runs"
    readme_path: str | None = DEFAULT_RESULTS_PATH
    lang: str = "en"
    title: str = "SeniorDS Skill Benchmark"
    sandbox: str = "none"
    sandbox_image: str = "skillbench-sandbox:latest"
    sandbox_memory: str = "2g"
    sandbox_cpus: str = "2"
    sandbox_pids_limit: int = 128
    mode: str = "script"
    agent_cli: str | None = None
    agent_container: bool = False
    agent_image: str = "skillbench-agent:latest"

    def __post_init__(self) -> None:
        self.readme_path = normalize_readme_path(self.readme_path)

    def validate(self) -> list[str]:
        errs = []
        if self.mode not in ("script", "agent"):
            errs.append("mode must be 'script' or 'agent'")
        if not 2 <= len(self.contestants) <= 3:
            errs.append("choose 2 or 3 contestants")
        labels = [c.label for c in self.contestants]
        if len(set(labels)) != len(labels):
            errs.append("contestant labels must be unique")
        if not any(c.use_skill for c in self.contestants):
            errs.append("at least one contestant must use the skill")
        if not any(not c.use_skill for c in self.contestants):
            errs.append("at least one contestant must run WITHOUT the skill")
        if any(c.use_skill for c in self.contestants) and not self.skill_path:
            errs.append("skill_path is required when a contestant uses the skill")
        if not self.datasets:
            errs.append("choose at least one dataset")
        if self.repetitions < 1:
            errs.append("repetitions must be >= 1")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            errs.append("weights must sum to 1")
        if self.sandbox not in ("none", "docker"):
            errs.append("sandbox must be 'none' or 'docker'")
        if self.sandbox_pids_limit < 1:
            errs.append("sandbox_pids_limit must be >= 1")
        return errs

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "BenchConfig":
        d = dict(d)
        d["contestants"] = [Contestant(**c) for c in d["contestants"]]
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> "BenchConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
