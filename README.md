# EV Grid Command & Empirical Analytics Terminal (DLC Footprint)

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

## Overview

A 3D geospatial Streamlit and PyDeck application modeling electric vehicle DC Fast-Charging (DCFC) infrastructure deficits, brownfield gas station conversion candidates, and transmission corridor thermal stress across the Duquesne Light Company (DLC) footprint (Allegheny and Beaver counties, PA).

Key capabilities include:
- **Spatial Grid Deficit Analysis:** Measures physical distance from candidate gas station brownfields to active DCFC hubs against a 2.0-mile urban accessibility threshold.
- **Transmission Corridor Stress Model:** Queries high-voltage transmission line geometries from Supabase PostGIS to identify sites requiring utility Make-Ready upgrades.
- **Empirical Demand Integration:** Joins PennDOT AADT traffic volume (`dlc_traffic.parquet`) and HUD multi-unit dwelling density (`dlc_hud_muds.parquet`).
- **Justice40 & Section 30C Policy Filters:** Highlights Disadvantaged Community (DAC) sites eligible for federal clean energy incentives.

## Live Demo

Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `grid_simulator.py` as the entrypoint and configuring the required secrets below. Once a production deployment URL is verified, set it as the repository's GitHub `homepageUrl`.

## Local Setup

```bash
git clone https://github.com/redaxelnos/ev-grid-simulator.git
cd ev-grid-simulator
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml with your own credentials
streamlit run grid_simulator.py
```

## Environment Variables & Secrets

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (never commit `.streamlit/secrets.toml`):

| Secret Key | Required | Purpose |
| --- | --- | --- |
| `NREL_API_KEY` | Recommended | Queries live Pennsylvania DCFC stations from the NREL Alternative Fuel Stations API (falls back to offline mode if unreachable). |
| `DATABASE_URL` | Required for live transmission layer | PostgreSQL / Supabase PostGIS connection URI hosting the `transmission_lines` table. |

## Data Sources & Freshness

| Dataset | Type | Source |
| --- | --- | --- |
| `chargers.parquet` | Static GeoParquet (refreshable via NREL API) | NREL Alternative Fuel Data Center (AFDC) |
| `county_boundaries.parquet` | Static GeoParquet | U.S. Census TIGER/Line (Allegheny & Beaver Counties, PA) |
| `dlc_hud_muds.parquet` | Static Parquet | HUD Multi-Unit Dwelling (MUD) inventory |
| `dlc_traffic.parquet` | Static Parquet | PennDOT Annual Average Daily Traffic (AADT) |
| `gas_stations.parquet` | Static GeoParquet | OpenStreetMap candidate brownfield gas stations |
| `transmission_lines` | Live PostGIS table | HIFLD / Supabase PostGIS high-voltage transmission corridors |

Automated dataset validation and refresh runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, writing verified schemas, record counts, and timestamps to [`data_manifest.json`](data_manifest.json).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
