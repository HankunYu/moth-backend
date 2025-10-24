# Repository Guidelines

## Project Structure & Module Organization
- `moth_controller.py` orchestrates lifecycle control, UDP messaging, and config ingestion; treat it as the main entry point.
- `mask.py` hosts `GeneticMaskBlender` and imaging helpers—keep heavy OpenCV logic and SSIM tuning here.
- `udp_bridge_client.py` wraps UDP sockets; extend this client instead of opening ad-hoc sockets.
- Configuration lives in `config.json`; sample media in `liangzhu_cleaned/`; runtime artifacts go to `offspring_textures/` and `moth_controller.log`.
- Docs and setup helpers include `INSTALL.md`, `requirements*.txt`, `setup.py`, and utilities such as `check_ip*.bat` and `create_default_textures.py`.

## Build, Test, and Development Commands
- `python3 -m venv .venv && source .venv/bin/activate` (or `.venv\\Scripts\\activate`) creates an isolated environment.
- `pip install -r requirements.txt` installs runtime deps; add `-r requirements-dev.txt` for pytest/black/flake8/isort/mypy.
- `python moth_controller.py` starts the live controller using `config.json`; pass any future flags via the `main()` entry point.
- `pytest` runs the existing suite; `pytest --cov=moth_controller --cov=mask` keeps core coverage visible.
- `black . && isort .` format code, with `flake8` and `mypy moth_controller.py udp_bridge_client.py` closing lint/type gaps before a PR.

## Coding Style & Naming Conventions
- Target Python 3.8+ with PEP 8 defaults: 4-space indents, 88-char lines (black default), snake_case for functions/modules, CamelCase for classes and dataclasses.
- Prefer explicit type hints on public functions and data containers; keep module docstrings concise and action-focused.
- Use the shared `logging` setup instead of `print`; route new configuration toggles through `config.json` and document defaults in INSTALL docs.

## Testing Guidelines
- Place new tests beside the code (module-adjacent `test_*.py` or a future `tests/` package) and name functions `test_<behavior>`.
- Mock external services (Ollama HTTP, filesystem, UDP sockets) to keep runs deterministic and CI-friendly.
- Use `pytest --cov=moth_controller --cov=mask` and guard critical flows: breeding cooldowns, prompt sanitisation, and lifecycle adjustments.

## Commit & Pull Request Guidelines
- Recent history is terse and imperative (e.g., `update moth logic`); keep the imperative mood but add scope, such as `refine breeding cooldown window`.
- One logical change per commit; bundle config/schema adjustments with the code that consumes them.
- PRs should summarise intent, list test commands, flag config changes, and attach logs or screenshots when runtime behaviour shifts.
- Link issues in the PR body and ping domain reviewers (imaging, networking) when relevant components move.

## Configuration & Operational Notes
- Keep `config.json` in sync with new knobs; document changes in `INSTALL.md` and extend `setup.py` extras when dependencies shift.
- Sample assets in `liangzhu_cleaned/` are canonical—coordinate before replacing them and avoid committing derived binaries.
- Generated textures, logs, and prompt archives belong outside version control; update `.gitignore` if you introduce new ephemeral paths.
