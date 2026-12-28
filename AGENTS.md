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
```
