# Climate indices

Monthly indices used to relate the clusters to large-scale drivers. Read by `src/el_nino.py`
(`read_enso_data`) and `scripts/review/*.py` (`data/indices/...`, run from the repo root).

| File | Index | Source | Saved | Coverage |
|---|---|---|---|---|
| `oni_index.xlsx` | ONI (Oceanic Niño Index, 3-month running mean of Niño-3.4 SST anomalies) | NOAA CPC, ERSSTv5 (<https://origin.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php>, see also climate.gov "Oceanic Niño Index"), table copied to Excel: one row per year, columns DJF..NDJ | 2025-09-24 | 1950 – **2025-03** |
| `roni.txt` | RONI (Relative ONI: ONI minus the tropical-mean SST anomaly) | NOAA CPC, <https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt> | 2026-11-21 | 1950 – 2026 |
| `tna.data` | TNA (Tropical North Atlantic SST index) | NOAA PSL, <https://psl.noaa.gov/data/correlation/tna.data> | 2026-11-21 | 1948 – 2026 (HadISST1.1, 5.5–23.5N 15–57.5W, climatology 1991–2020; missing months = -99.99) |

`app_data/oni_index.xlsx` (read by the Streamlit app) is an identical copy of `oni_index.xlsx`, made by
`scripts/precompute_app_data.py`.

**Known gap:** the ONI table stops at 2025-03, so ONI-based statistics drop the last 9 months of the
data (2025-04..12). Refresh it from the CPC page before final results; RONI and TNA are current.
