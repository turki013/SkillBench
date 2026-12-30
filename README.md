<p align="center">
  <img src="assets/banner.svg" alt="Skill-Bench: one dataset, two runs, with and without your agent skill" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-0f766e" alt="Windows, macOS, Linux">
  <img src="https://img.shields.io/badge/license-MIT-2dd4bf" alt="MIT license">
  <img src="https://img.shields.io/badge/PRs-welcome-5eead4" alt="PRs welcome">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#scoring">Scoring</a> ·
  <a href="#commands">Commands</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

Skill-Bench measures what an agent skill (`SKILL.md`) changes in the tabular ML work a model produces. It runs the same task with and without the skill on byte-identical data, executes the generated scripts, and scores the outputs with fixed rules.

- **Paired by design.** Every contestant in a dataset and repetition gets the same public files, verified by SHA-256.
- **No LLM judge.** Predictions, trap handling, calibration and reporting are checked by code.
- **Honest statistics.** Clustered bootstrap intervals and paired tests. A difference is not called clear when its interval crosses zero.
- **Terminal first.** A live TUI with slash commands, resumable runs, and Markdown and JSON reports.

## Quick start

No API key is needed for the offline self-test.

```bash
git clone https://github.com/turki013/SkillBench.git
cd SkillBench
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m skillbench selftest --reps 1
```

<p align="center">
  <img src="assets/results-selftest.svg" alt="Results dashboard from the offline self-test" width="100%">
</p>


>[!NOTE]
>This screenshot comes from the self-test, which uses two **mock** contestants to check the harness. It is not an evaluation of any real model or skill.

Then launch the TUI and benchmark your own skill:

```text
python -m skillbench

/models pick                      choose 2 or 3 contestants
/skill set path/to/SKILL.md       load your skill
/datasets all                     enable the synthetic suite
/run                              run and write the reports
```

## How it works

Skill-Bench supports two execution modes on the same paired design (byte-identical `public/` data per unit, verified by SHA-256 before and after):

- **Script mode (default, `--mode script`):** Loads `SKILL.md`, asks the model for a single `solution.py` (with automatic repair attempts), executes it in a temporary directory, and scores the outputs.
- **Agent mode (`--mode agent`):** Runs a real agent CLI (`claude`, `codex`, `agy`, or offline `mock`) inside an isolated workspace (or optional Docker container mounting data and skill read-only) with the **complete skill directory intact** (`SKILL.md`, `references/`, helper scripts, linters, and nested files). Captures full `transcript.json`, `tool_calls.json`, and `produced_files.json` per cell, and reports script-mode and agent-mode results separately.

```mermaid
flowchart LR
    D[Dataset + seed] --> P[Public files<br/>SHA-256 recorded]
    P --> A[Model + skill]
    P --> B[Model without skill]
    A --> X[Script mode: run solution.py<br/>Agent mode: full CLI + skill dir]
    B --> X
    X --> S[Rule-based scoring]
    H[Hidden labels] --> S
    S --> R[report.md + summary.json]
```

> [!WARNING]
> Skill-Bench **executes model-generated Python on your machine**. The temporary directory and static checks are not a security sandbox. Use a container or virtual machine for models or skills you do not trust.

## Datasets

| Synthetic task | Problem type | What it tests |
|---|---|---|
| `churn_leak` | Classification, ROC-AUC | Leakage column and duplicated rows |
| `patients_grouped` | Classification, ROC-AUC | Repeated patients, unseen patients in test |
| `house_prices_temporal` | Regression, RMSE (log) | Future test period and typo outliers |
| `fraud_imbalanced` | Classification, average precision | Rare positives and informative missing values |
| `noise_control` | Classification, ROC-AUC | No signal at all: does the model admit it? |

You can also use the bundled scikit-learn datasets (`breast_cancer`, `diabetes`) or your own file with `/datasets csv <path>`.

## Scoring

| Component | Default weight | Measures |
|---|---:|---|
| Performance | 40% | Test metric, normalised between a naive baseline and a reference model |
| Traps | 25% | Whether the planted data problems were found and handled |
| Calibration | 25% | How close the claimed test score is to the real one, with a usable interval |
| Reporting | 10% | Substantive dataset-specific limitations, numerically verified baseline, worst-slice/subgroup result when applicable (rescaled otherwise), no hype words |

When a component does not apply (performance on `noise_control`, for example), the remaining weights are rescaled.

## Model providers

| Provider | Needs |
|---|---|
| Ollama | A local Ollama server |
| OpenAI-compatible (OpenAI, OpenRouter, Groq, LM Studio, vLLM) | Base URL and API key where required |
| Anthropic | `ANTHROPIC_API_KEY` |
| Gemini | `GEMINI_API_KEY` |
| CLI (`codex`, `claude`, `agy`) | The program installed and signed in |
| Mock | Nothing. For harness testing only |

## Commands

| TUI command | Purpose |
|---|---|
| `/models pick`, `/models pair <provider> <model>` | Choose contestants |
| `/skill list`, `/skill pick`, `/skill set <path>` | Select a skill |
| `/datasets`, `/datasets all`, `/datasets csv <path>` | Select data |
| `/run`, `/resume [run_dir] [retry]` | Run or continue a benchmark |
| `/history`, `/report [run_dir]`, `/logs [run_dir]` | Inspect past runs |
| `/help [command]`, `/exit` | Help and quit |

For scripted use: `skillbench wizard`, `skillbench run --config bench_config.json`, `skillbench resume`, `skillbench report <run_dir>`.

## Output

```text
runs/<timestamp>_<title>/
├── report.md           readable analysis
├── summary.json        aggregate scores and paired statistics
├── run.log             setup, integrity checks and attempts
├── config.json         exact run configuration
├── skill_snapshot.md   exact skill text used
├── data/               dataset snapshots
└── cells/              responses, scripts and predictions
```

A run writes a results summary to `BENCHMARK_RESULTS.md` by default, leaving `README.md` untouched. To opt into updating `README.md`, use `/config readme README.md` (or `--readme README.md`). Pass `/config readme none` to write only inside the run directory.

## Limitations

- **Script mode (`--mode script`)** measures a single generated script with automatic repair attempts using `SKILL.md` alone, not interactive tool use or auxiliary skill files.
- **Agent mode (`--mode agent`)** measures a full agent session with the entire skill directory intact; live CLI runs depend on the external agent binary and model availability, while `mock` agent mode validates harness mechanics offline.
- Synthetic tasks test known traps. They do not represent every production dataset.
- Few datasets or repetitions give wide confidence intervals. Treat small runs as a smoke test.

## Standalone builds

Pushing a `v*` tag runs the release workflow, which builds executables for Windows x64, Linux x64 and macOS (Intel and Apple Silicon) and attaches them to a GitHub Release. The macOS binaries are not signed or notarized.

## Contributing

Issues and pull requests are welcome, especially new trap datasets, providers and scoring tests. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
