# Contributing

Thanks for helping improve Skill-Bench.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -e . pytest
pytest
```

## Pull requests

- Keep each pull request focused on one change.
- Add or update tests when behaviour changes.
- Scoring must stay deterministic: no LLM judge.
- A new trap dataset needs a generator, its ground truth and a scoring rule.
- Never commit `runs/`, session files or API keys.

## Bugs

Open an issue with your OS, Python version, the command you ran and the relevant part of `run.log`. Remove secrets and private data first.
