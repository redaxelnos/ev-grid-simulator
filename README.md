# EV Grid Command & Empirical Analytics Terminal (DLC Footprint)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + PyDeck + GeoPandas** 3D geospatial analytics terminal evaluating electric vehicle (EV) DC Fast-Charging (DCFC) infrastructure deficits and brownfield gas-station conversion candidates across the Duquesne Light Company (DLC) service footprint (Allegheny and Beaver counties, Pennsylvania).

### Key Capabilities
- **3D Telemetry Mapping Modes:** Toggle between **Spatial Distance (Grid Deficit)** (2.0-mile urban access threshold) and **Provable Transmission Stress Index** (physical proximity to high-voltage transmission lines).
- **Empirical Data Integration (Zero Proxy):** Spatially joins PennDOT Average Annual Daily Traffic (AADT) and truck percentages, HUD Multi-Unit Dwelling (MUD) unit density, live NREL/NLR DCFC station telemetry, and PostGIS high-voltage transmission corridors.
- **Justice40 & Section 30C Policy Filters:** Isolates candidate brownfield sites inside Disadvantaged Communities (DACs) and applies IRS Alternative Fuel Vehicle Refueling Property Credit eligibility logic.
- **Kinetic Deficit Arcs:** Visualizes nearest-charger distance vectors linking candidate gas-station conversion sites to active DCFC network anchors.

## Live Demo

> A verified public deployment URL has not yet been linked. Once deployed (e.g., on Streamlit Community Cloud), add the active URL to both this section and the GitHub repository's `Website` (`homepageUrl`) field.

## Repository Contents

| Path | Description |
| --- | --- |
| `grid_simulator.py` | Main Streamlit application, live NREL & PostGIS loaders, spatial join pipeline, and PyDeck 3D visualization. |
| `requirements.txt` | Pinned Python 3.11 dependencies. |
| `.streamlit/secrets.toml.example` | Template listing required Streamlit secrets (`NREL_API_KEY`, `DATABASE_URL`). |
| `county_boundaries.parquet` | Static GeoParquet of DLC footprint county boundaries (Allegheny & Beaver counties). |
| `gas_stations.parquet` | Static GeoParquet of candidate gas station brownfield conversion sites. |
| `chargers.parquet` | Static GeoParquet snapshot of EV charging stations. |
| `dlc_traffic.parquet` | Static GeoParquet of PennDOT AADT (`CUR_AADT`) and truck percentage (`TRK_PCT`) road segments. |
| `dlc_hud_muds.parquet` | Static GeoParquet of HUD Multi-Unit Dwelling (`TOTAL_UNIT_COUNT`) point locations. |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Prerequisites
- Python 3.11+
- Optional: NREL Developer Network API key and Supabase/PostGIS database connection string for live transmission line queries.

### Installation
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure Secrets
Copy the template and populate your credentials (never commit `.streamlit/secrets.toml`):
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Required keys in `.streamlit/secrets.toml`:

| Key | Purpose |
| --- | --- |
| `NREL_API_KEY` | API key for querying live Pennsylvania EV DCFC stations from the NREL/NLR Alternative Fuel Stations v1 API. |
| `DATABASE_URL` | PostgreSQL/PostGIS connection URI (e.g., Supabase) containing the `transmission_lines` spatial table. |

### Run the Application
```bash
streamlit run grid_simulator.py
```

## Data Sources & Manual Refresh

### Static Local Parquet Datasets
| File | Source | Last-Known Refresh |
| --- | --- | --- |
| `county_boundaries.parquet` | U.S. Census TIGER/Line PA County Boundaries (Allegheny & Beaver) | **2026-09-02** |
| `gas_stations.parquet` | OpenStreetMap / Commercial Fuel Station extract (DLC footprint) | **2026-09-02** |
| `chargers.parquet` | NREL Alternative Fuel Stations snapshot | **2026-09-02** |
| `dlc_traffic.parquet` | PennDOT Traffic Volume (AADT / Truck %) | **2026-09-03** |
| `dlc_hud_muds.parquet` | HUD Multi-Unit Dwelling (MUD) inventory | **2026-09-03** |

### Live Runtime Data Sources
- **NREL/NLR Alt Fuel Stations API (`developer.nlr.gov/api/alt-fuel-stations/v1.json`)**: Queried live on startup and cached via `@st.cache_data` (gracefully falls back to offline mode if unreachable).
- **Supabase PostGIS (`transmission_lines`)**: Queried live via `DATABASE_URL` within the DLC bounding envelope `(-81.0, 39.8, -79.0, 41.5)`.

### Manual Refresh Steps
1. Export updated GeoDataFrames from PennDOT, HUD, Census TIGER, or OSM in `EPSG:4326`.
2. Save updated files using GeoPandas (`gdf.to_parquet("<dataset>.parquet", index=False)`) preserving expected columns (`CUR_AADT`, `TRK_PCT` in `dlc_traffic.parquet`; `TOTAL_UNIT_COUNT` in `dlc_hud_muds.parquet`).
3. Verify locally with `streamlit run grid_simulator.py` and commit the refreshed `.parquet` files.
4. Automated GitHub Actions dataset-refresh workflows and `data_manifest.json` generation are tracked as a separate follow-up task.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
