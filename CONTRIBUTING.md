# Contributing

Thanks for your interest. Alambique is small and opinionated; these rules keep it honest.

## Setup

```
git clone <your fork> && cd alambique
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip install -e ".[dev]"
scripts/install-hooks.sh               # Windows: scripts\install-hooks.ps1
```

## The rules

1. **Tests first.** Every new piece of logic starts with a test that defines it and fails.
   Then implement until it passes.
2. **The whole suite runs before every commit.** The pre-commit hook runs `ruff check`,
   `ruff format --check` and `pytest -q`; a failing check blocks the commit. Do not bypass
   it.
3. **External dependencies are faked in tests.** No test talks to a real model server, API
   or network; use `httpx.MockTransport` and the fixtures in `tests/`.
4. **Measure before claiming.** Performance or quality changes come with the number that
   motivated them, and with how it was measured.
5. **No silent caps.** Anything that drops, truncates or degrades data must count it and
   say so in its output.
6. **Never commit personal data.** Fixtures are synthetic. Do not add real transcripts,
   exports, `alambique.db` files, logs with paths or usernames, or credentials (even fake
   keys that match real formats need a comment saying they are fake).

## Pull requests

- Keep a PR to one concern, with a description of what changed and why.
- Include the test command you ran and its result.
- CI runs on Windows and Ubuntu with Python 3.10 and 3.13; Windows is a first-class
  platform, so mind paths and line endings.
