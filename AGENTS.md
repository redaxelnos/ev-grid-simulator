# AGENTS.md

## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the checks executed in `.github/workflows/ci.yml`.

### 1. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Syntax Compilation Check

```bash
python -m py_compile grid_simulator.py
```

### 3. Dependency Import Smoke Check

Do not import `grid_simulator.py` directly in smoke checks because it invokes top-level Streamlit UI calls and runtime `DATABASE_URL` lookups. Verify all declared runtime dependencies instead:

```bash
python -c "
import streamlit
import geopandas
import pandas
import numpy
import requests
import psycopg2
import pydeck
import shapely
import pyarrow
print('All ev-grid-simulator dependencies imported successfully')
"
## Local Code Quality Checks

Before committing or opening a pull request, run the exact lint, formatting, and pre-commit checks enforced by CI:

```bash
ruff check .
ruff format --check .
pre-commit run --all-files
```

To automatically apply Ruff formatting fixes locally:

```bash
ruff format .
```

To run the test suite:

```bash
pytest
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.
## Dependency Management

- `pyproject.toml` is the source of truth for direct runtime dependencies (`requires-python = ">=3.11"`).
- `requirements.txt` is an exact-pinned (`==`) lockfile compiled for Linux Python 3.11 (`x86_64-unknown-linux-gnu`) and must use LF line endings. Do not hand-edit `requirements.txt`.

### Regenerating `requirements.txt`

After adding, removing, or modifying a direct dependency in `pyproject.toml`, regenerate `requirements.txt` with:

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

To intentionally upgrade pinned package versions:

```bash
uv pip compile pyproject.toml --upgrade --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

### Verifying the Lockfile Locally

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt && git diff --exit-code requirements.txt
```
