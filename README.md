# Forest Road Spatial Lag Model — Türkiye

Replication code for:

> xxxx, x. x. (2026). **Spatial clustering of forest road construction across Türkiye’s provinces: implications for corridor-scale road network planning** *xxxxxxxx*.
> all version DOI: https://doi.org/10.5281/zenodo.22288997

---

## Overview

This repository contains the analysis code and provincial dataset used to examine spatial patterns in forest road investment across Türkiye's 81 provinces (2017–2024). The study applies Local Indicators of Spatial Association (LISA), Lagrange Multiplier specification tests, and Maximum Likelihood Spatial Lag Modelling (SLM) to GDF annual forestry statistics.

Key findings:
- New road construction intensity is spatially structured across provincial boundaries (ρ = 0.444, p < 0.001; Pseudo R² = 0.839)
- Operational indicators (wood extraction road intensity, road maintenance intensity) are more strongly associated with new construction than standing timber inventory
- Panel Fixed Effects SLM (ρ = 0.628, p < 0.001) is consistent with the cross-sectional result not being driven by time-stable provincial endowments

---

## Repository Structure

```
forest-road-slm-turkiye/
├── data/
│   ├── veri.xlsx            # Provincial forestry statistics, 81 provinces × 8 years (2017–2024)
│   └── turkiye_il.*         # Province boundary shapefile (OpenStreetMap contributors, ODbL)
├── 01_main_slm.py             # ESDA, LISA, LM tests, SLM estimation, MC impacts
├── 03_vif_standardized.py     # VIF table and standardized beta-weights
├── 04_panel_resm.py           # Panel FE-SLM, RE-SLM, Hausman test (df=11)
├── 05_regime_interaction.py   # LISA cluster maps, regime interaction LR test
├── 06_robustness.py           # Alternative weights matrices, terrain robustness
├── 06b_knn_sensitivity.py     # KNN degree vs UTM projected sensitivity
├── 07_sdm_lr_test.py          # Formal SDM vs. SLM LR test + MC impact decomposition
├── 08_variance_decomp.py      # Between/within variance decomposition (Table S1)
├── 09_region_fe_blacksea.py   # Regional FE + Black Sea exclusion sensitivity (Table S7)
├── 10_supply_demand_test.py   # Joint supply-vs-demand LR and Wald tests
├── 11_yearly_lisa.py          # Per-year LISA cluster table 2017-2024 (Table S8)
├── 12_fdr_lisa.py             # Benjamini-Hochberg FDR correction on LISA p-values (Table S9)
├── data_loader.py             # Shared data loading utilities
├── requirements.txt
└── README.md
```

---

## Data

`data/veri.xlsx` — 648 rows (81 provinces × 8 years), 23 columns. Variables derived from General Directorate of Forestry (GDF) annual statistical tables. Column names are in English. See Table 1 of the manuscript for full variable descriptions.

| Column | Description | Unit |
|---|---|---|
| PROV_ID | Province code | — |
| Province | Province name | — |
| Year | Year | 2017–2024 |
| Forest_Area_ha | Provincial forest area | ha |
| GrowingStock_m3 | Growing stock volume | m³ |
| NewRoad_km | New road construction | km |
| RoadMajorRepair_km | Major road repair | km |
| FireSafetyRoad_km | Fire safety road construction | km |
| WoodExtraction_* | Wood extraction road intensity | km |
| ForestRegen_ha | Forest regeneration activity | ha |
| Afforestation_ha | Afforestation activity | ha |
| ... | (see manuscript Table 1) | — |

`data/turkiye_il.*` — Province boundary shapefile. Source: OpenStreetMap contributors (ODbL). Stored in WGS84 (EPSG:4326); projected to UTM Zone 36N (EPSG:32636) for metric (KNN) distance calculations.

`data/terrain/MEAN_SLOPE_BY_PROVINCE.csv`: province-level slope statistics read by the terrain control in `06_robustness.py`. This file is not distributed with the repository because it is derived from FABDEM v1.1 (Hawker et al. 2022, CC BY-NC 4.0). To recreate it, compute slope in degrees from FABDEM v1.1, take zonal statistics over the province polygons in `data/turkiye_il.*` (zone field `UAVTKOD`, which equals `PROV_ID` in `veri.xlsx`), and save one row per province with the columns `UAVTKOD` and `Mean_Slope_deg` (the columns `Min_Slope_deg`, `Max_Slope_deg`, `Std_Slope_deg`, `Median_Slope_deg` and `P90_Slope_deg` are optional). Without this file `06_robustness.py` stops with a `FileNotFoundError` before writing any output; all other scripts run from the files in `data/`.

---

## Requirements

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
```

Core dependencies: `geopandas`, `spreg`, `libpysal`, `esda`, `matplotlib`, `pandas`, `numpy`, `scipy`, `openpyxl`.

---

## Version History

| Version | Description |
|---|---|
| v1.0.0 | Initial submission |
| v1.0.1 | Revision 2: ADI formula corrected (trace formula); Panel RE ρ corrected (time-major stacking); KNN weights reprojected to UTM Zone 36N (EPSG:32636); Table S2 expanded to 11 predictors |
| v1.0.2 | Revision 3: New scripts 06b, 08–12 added; `07_sdm_lr_test.py` extended with SDM MC impact decomposition; `statsmodels` added to requirements for BH-FDR correction (`12_fdr_lisa.py`) and Breusch-Pagan test (`01_main_slm.py`) |
| v1.0.3 | Current: LISA quadrant labels corrected for `geoda_quads=True` in `11_yearly_lisa.py` and `12_fdr_lisa.py` (LL and LH were swapped in v1.0.2); Hausman test in `04_panel_resm.py` now aligns the FE and RE coefficients and uses the pseudo-inverse of the covariance difference (H = 71.22, df = 11, as in the paper); data path fixed in `data_loader.py` and `08_variance_decomp.py` so that the scripts find `data/` in a fresh clone; terrain input of `06_robustness.py` documented (see Data); README corrections (EPSG:32636); MIT license file added |

---

## How to Run

Run scripts in numbered order. Each script reads from `data/` and writes to `output/`.

```bash
python 01_main_slm.py              # Baseline SLM, LISA, LM tests, MC impacts
python 03_vif_standardized.py      # VIF table, standardized betas
python 04_panel_resm.py            # Panel FE/RE SLM, Hausman test
python 05_regime_interaction.py    # LISA cluster maps, interaction LR test
python 06_robustness.py            # Weights matrix robustness, terrain control
python 06b_knn_sensitivity.py      # KNN degree vs. UTM sensitivity
python 07_sdm_lr_test.py           # SDM vs. SLM LR test + MC impact decomposition
python 08_variance_decomp.py       # Between/within variance decomposition
python 09_region_fe_blacksea.py    # Regional FE + Black Sea exclusion sensitivity
python 10_supply_demand_test.py    # Joint supply-vs-demand LR and Wald tests
python 11_yearly_lisa.py           # Per-year LISA cluster table 2017-2024
python 12_fdr_lisa.py              # FDR-adjusted LISA (Benjamini-Hochberg)
```

All outputs are saved to `output/` as `.csv` and `.txt` files. Runtime: approximately 10–15 minutes total on a standard desktop (panel script and MC impact loops are slowest).

---

## Spatial Setup

The Queen-contiguity spatial weights matrix is constructed from `turkiye_il.shp` using `libpysal.weights.Queen`. Row-standardization is applied before all spatial regression steps. The projected CRS used for metric (KNN) distance calculations is EPSG:32636 (UTM Zone 36N, WGS84).

---

## License

Code: MIT License.
Data (`veri.xlsx`): Derived from publicly available GDF annual statistics (https://www.ogm.gov.tr). Free to use with attribution.
Province boundaries: OpenStreetMap contributors, ODbL (https://www.openstreetmap.org/copyright).

---

## Citation

If you use this code or data, please cite the paper and the repository:

```bibtex
@article{xxxx2026,
  author  = {xxxxx, xxxx},
  title   = {Spatial clustering of forest road construction across Türkiye’s provinces: implications for corridor-scale road network planning},
  journal = {xxxxxxxx},
  year    = {2026},
  doi     = {)}
}
```

---

## Contact

xxxxxxxxxxxxx (PhD). — Department of xxxxxxxxxx, xxxxxxxxxxxxxxx
xxxxx@xxx.edu.tr
