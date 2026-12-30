# EV Grid Command & Empirical Analytics Terminal (DLC Footprint)

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + PyDeck + GeoPandas** 3D geospatial analytics terminal evaluating electric vehicle (EV) DC Fast-Charging (DCFC) infrastructure deficits, brownfield gas-station conversion candidates, and transmission corridor thermal stress across the Duquesne Light Company (DLC) service footprint (Allegheny and Beaver counties, Pennsylvania).

### Key Capabilities
- **3D Telemetry Mapping Modes:** Toggle between **Spatial Distance (Grid Deficit)** (2.0-mile urban access threshold) and **Provable Transmission Stress Index** (physical proximity to high-voltage transmission lines).
- **Empirical Data Integration (Zero Proxy):** Spatially joins PennDOT Average Annual Daily Traffic (AADT) and truck percentages (`dlc_traffic.parquet`), HUD Multi-Unit Dwelling (MUD) unit density (`dlc_hud_muds.parquet`), live NREL/NLR DCFC station telemetry, and PostGIS high-voltage transmission corridors.
- **Justice40 & Section 30C Policy Filters:** Isolates candidate brownfield sites inside Disadvantaged Communities (DACs) and applies IRS Alternative Fuel Vehicle Refueling Property Credit eligibility logic.
- **Kinetic Deficit Arcs:** Visualizes nearest-charger distance vectors linking candidate gas-station conversion sites to active DCFC network anchors.

## Live Demo

> **Status:** `pending_deployment` (see [`portfolio-metadata.json`](portfolio-metadata.json)). A verified public deployment URL has not yet been linked. Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `grid_simulator.py` as the entrypoint and configuring the required secrets below. Once a public deployment URL is confirmed live, update `homepage_url` and `live_demo_status` in `portfolio-metadata.json`, link it here, and run `python scripts/sync_github_metadata.py`.

## Repository Contents

| Path | Description |
| --- | --- |
| `grid_simulator.py` | Main Streamlit application, live NREL & PostGIS loaders, spatial join pipeline, and PyDeck 3D visualization. |
| `requirements.txt` | Pinned Python 3.11 dependencies. |
| `.streamlit/secrets.toml.example` | Template listing required Streamlit secrets (`NREL_API_KEY`, `DATABASE_URL`). |
| `county_boundaries.parquet` | Static GeoParquet of DLC footprint county boundaries (Allegheny & Beaver counties). |
| `gas_stations.parquet` | Static GeoParquet of candidate gas station brownfield conversion sites. |
| `chargers.parquet` | Static GeoParquet snapshot of EV charging stations (refreshable via NREL API). |
| `dlc_traffic.parquet` | Static GeoParquet of PennDOT AADT (`CUR_AADT`) and truck percentage (`TRK_PCT`) road segments. |
| `dlc_hud_muds.parquet` | Static GeoParquet of HUD Multi-Unit Dwelling (`TOTAL_UNIT_COUNT`) point locations. |
| `scripts/refresh_datasets.py` | Unified PennDOT traffic, optional NREL DCFC, and `data_manifest.json` refresh pipeline. |
| `data_manifest.json` | Verified dataset schemas, record counts, and refresh timestamps. |
| `portfolio-metadata.json` | Standardized GitHub repository metadata manifest (`description`, `topics`, `homepage_url`, `entrypoint`, `live_demo_status`). |
| `scripts/validate_readme_and_metadata.py` | Zero-dependency CI validator checking README structure and `portfolio-metadata.json`. |
| `scripts/sync_github_metadata.py` | Manual-dispatch script syncing `portfolio-metadata.json` to GitHub repository settings. |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Prerequisites
- Python 3.11+
- Optional: NREL Developer Network API key and Supabase/PostGIS database connection string for live transmission line queries.

### Installation
```bash
git clone https://github.com/redaxelnos/ev-grid-simulator.git
cd ev-grid-simulator
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment Variables & Secrets
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and populate your credentials (never commit `.streamlit/secrets.toml`):
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Required keys in `.streamlit/secrets.toml`:

| Secret Key | Required | Purpose |
| --- | --- | --- |
| `NREL_API_KEY` | Recommended | Queries live Pennsylvania EV DCFC stations from the NREL/NLR Alternative Fuel Stations v1 API (falls back to offline mode if unreachable). |
| `DATABASE_URL` | Required for live transmission layer | PostgreSQL / Supabase PostGIS connection URI hosting the `transmission_lines` spatial table. |

### Run the Application
```bash
streamlit run grid_simulator.py
```

## Data Sources & Freshness

### Static Local Parquet Datasets
| File | Source | Last-Known Refresh |
| --- | --- | --- |
| `county_boundaries.parquet` | U.S. Census TIGER/Line PA County Boundaries (Allegheny & Beaver) | **2026-09-02** |
| `gas_stations.parquet` | OpenStreetMap / Commercial Fuel Station extract (DLC footprint) | **2026-09-02** |
| `chargers.parquet` | NREL Alternative Fuel Data Center (AFDC) snapshot (refreshable via NREL API) | **2026-09-02** |
| `dlc_traffic.parquet` | PennDOT Annual Average Daily Traffic (AADT / Truck %) | **2026-09-03** |
| `dlc_hud_muds.parquet` | HUD Multi-Unit Dwelling (MUD) inventory | **2026-09-03** |

### Live Runtime Data Sources
- **NREL/NLR Alt Fuel Stations API (`developer.nlr.gov/api/alt-fuel-stations/v1.json`)**: Queried live on startup and cached via `@st.cache_data` (gracefully falls back to offline mode if unreachable).
- **Supabase PostGIS (`transmission_lines`)**: Queried live via `DATABASE_URL` within the DLC bounding envelope `(-81.0, 39.8, -79.0, 41.5)`.

### Automated & Manual Refresh
- **Automated Refresh:** Dataset validation and refresh runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, executing `scripts/refresh_datasets.py`, validating schemas and tests, and opening a pull request with updated [`data_manifest.json`](data_manifest.json).
- **Manual Refresh Steps:**
  1. Export updated GeoDataFrames from PennDOT, HUD, Census TIGER, or OSM in `EPSG:4326`.
  2. Save updated files using GeoPandas (`gdf.to_parquet("<dataset>.parquet", index=False)`) preserving expected columns (`CUR_AADT`, `TRK_PCT` in `dlc_traffic.parquet`; `TOTAL_UNIT_COUNT` in `dlc_hud_muds.parquet`).
  3. Run `python scripts/refresh_datasets.py --skip-fetch` (or omit `--skip-fetch` to pull fresh PennDOT traffic data) to update `data_manifest.json`, verify locally with `streamlit run grid_simulator.py`, and commit the refreshed files.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
