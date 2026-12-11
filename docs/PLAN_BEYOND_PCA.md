# Plan: regional climate types that beat PCA + k-means

Started 2026-11-28 (REVIEW_2026-11 §14.20). Results go in `docs/REVIEW_2026-11.md`; this file holds the plan
and its status.

## Goal

Identify regional climate types automatically (Amazonia first, other regions later with the same pipeline), then
study how ENSO and other drivers act on them. PCA (EOF) + k-means on the surface fields is the baseline to beat.

## Why a new criterion is needed

PCA + k-means minimises within-cluster squared error on the fields, which is what η² and coherence measure, so it
wins those by construction (§14.14–14.19: MSN, mask-only MSN and P²OT all lost). A better method must win on
criteria that match the goal, fixed before running anything:

1. **Impact skill**: out-of-sample (held-out years) skill of the daily type in predicting local Tmin, Tmax and
   precipitation, including extremes (Brier score for exceedances, explained variance), at the same K.
2. **Stability**: agreement across seeds and between even / odd training years (ARI).
3. **Persistence**: realistic mean duration of a type and a transition structure (Markov predictability).
4. **Driver signal on held-out years**: ENSO, tropical Atlantic, MJO and SAM treated the same way; remote
   indices are never inputs (that would be circular).
5. **Transfer**: the same pipeline works on another region without retuning.

η², coherence and pattern distinctness stay as secondary diagnostics.

## Variables (ERA5, available for any region)

| Role | Variables | Reason |
|---|---|---|
| Target / impact | Tmin, Tmax, cbrt(tp) (current data) | the climate we want to describe |
| State: circulation | z500, u/v 850, MSLP | cold surges (friagem), monsoon, synoptic types |
| State: ENSO pathway | u/v 200 hPa (upper-level divergence) | Walker circulation, strongest in the eastern Amazon in DJF |
| State: moisture | vertically integrated moisture transport (east, north), its divergence; q850 | rain supply; Atlantic / ITCZ route |
| State: convection | top net thermal radiation (OLR) | cloudy vs clear days |
| State: land | soil moisture, layer 1 | land feedback |

State fields: daily means from 6-hourly data, 1° grid, domain 12°N–35°S, 85°W–30°W (the 0.25° Amazon target box
plus a margin for cold surges from the south and Atlantic moisture). Script: `scripts/download_state_era5.py`.

## Methods

Baselines:
- PCA + k-means on the surface fields (current).
- Persistence-regularised k-means (Falkena et al. 2020, arXiv 1912.10838): k-means with a penalty on type
  changes between consecutive days.
- Gaussian mixture on the EOFs (soft membership).
- PCA + k-means and SOM on the state variables (regional standard: Espinoza et al. 2012, Loikith et al. 2019).

Candidate method ("ours"): an encoder of the state variables (VAE; or MAE / frozen ClimaX or Prithvi WxC
features), soft clustering in latent space, a head that predicts local Tmin / Tmax / tp (impact-targeted, as
RMM-VAE, arXiv 2402.15379) and a persistence term. Trained on training years only, scored with criteria 1–5.

## Steps and status

1. **Cheap baselines on the current data** (no download): persistence-regularised k-means and a GMM on the
   60 EOFs, scored with criteria 1–4. Script `scripts/review/regimes_baselines.py`. *Done (REVIEW §14.21): persistence c 0.1–0.25 is nearly free; GMM worse; year-split stability is the weak point of all methods.*
2. **State variables**: download (about 3–4 GB at 1°), build anomalies, then PCA + k-means and SOM on the state
   alone and on state + surface. *Download in progress (started 2026-12-11; hourly ERA5 at 00/06/12/18 UTC, 1°, one request per dataset-year, ~2–3 h CDS queue each; log ../data/era5_state/download.log). OLR (ttr) and vimd are 1-h accumulations, so their daily value is a 4-sample mean; swvl1 needs a land mask. Scoring script ready and smoke-tested on synthetic data: `scripts/review/state_baselines.py` (representations surf / circ / state / state+surf × k-means, persistence k-means c 0.25, SOM; scored on the surface field with the step-1 criteria).*
3. **Impact-targeted model** against all baselines. *Not started.*

## References (abstracts read only; read the papers before citing)

- RMM-VAE, impact-targeted probabilistic regimes, arXiv 2402.15379
- Falkena et al. 2020, persistence-constrained regimes, arXiv 1912.10838; Falkena thesis 2022; HMM regimes arXiv 2206.11576
- Metastable regimes from HMMs, arXiv 2412.06933
- GMM-VAE for ENSO diversity, ICLR 2022
- Espinoza et al. 2012, Amazon 850 hPa wind SOM types (Clim. Dyn.)
- Loikith et al. 2019, southern South America circulation SOM types (Clim. Dyn.)
- Spatiotemporal contrastive classification of weather systems (GRL 2022); AtmoDist (2023)
- Prithvi WxC (arXiv 2409.13598); latent probes of monsoon modes (NeurIPS 2026)
- arXiv 2604.22909, deep clustering of daily temperature into prototype regimes for teleconnections
- Yoon & Zeng 2010 and Frontiers in Climate 2025 on ENSO → Amazon rainfall pathways
