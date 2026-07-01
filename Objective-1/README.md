# GeoMINT — Multi-source Satellite Air-quality Spatio-Temporal Network

A deep learning pipeline that fuses **INSAT-3D AOD**, **Sentinel-5P** trace-gas columns, and **ERA5** reanalysis fields to predict ground-level **PM2.5 / PM10** at CPCB monitoring stations, and generalizes zero-shot from a source city (**Delhi**) to a completely unseen target city (**Agra**).

## Repository Structure

```
├── data_loader.py     # loads INSAT / Sentinel / ERA5 rasters, builds 7-day x 7x7 spatial patch tensors per CPCB station
├── gap_filling.py      # spatio-temporal Inverse Distance Weighting (IDW) kriging for cloud/sensor gap filling
├── model.py             # GeoMINT architecture: 3-branch Conv2D + SE spatial gate -> BiLSTM -> Multi-Head Attention
├── train.py              # normalization, leakage-safe train/val split, weighted loss, training loop, evaluation
└── README.md
```

## Data Sources

| Source | Provider | Variables |
|---|---|---|
| INSAT-3D | MOSDAC (ISRO) | Aerosol Optical Depth (AOD) |
| Sentinel-5P | Google Earth Engine | NO2, SO2, CO, O3 |
| ERA5 | Google Earth Engine | Wind, Temperature, Pressure, Dewpoint |
| CPCB | Official CPCB website | Ground-truth PM2.5 / PM10 |

## Expected Data Layout

```
data/
├── train/
│   ├── insat/delhi/
│   ├── sentinel/delhi/
│   ├── era5/delhi/
│   └── master_train_cpcb.csv
└── test/
    ├── insat/agra/
    ├── sentinel/agra/
    ├── era5/agra/
    └── master_agra_cpcb.csv
```

## Pipeline Overview

1. **`data_loader.py`** — reads raw GeoTIFFs for INSAT / Sentinel / ERA5, aligns them to a common date grid per city, resamples INSAT onto the Sentinel grid, and extracts a `(7 days x 7 x 7 px x channels)` patch centered on every CPCB station for every valid date window.
2. **`gap_filling.py`** — cloud-contaminated or missing pixels inside each 7-day x 7x7 patch cube are reconstructed using **spatio-temporal Inverse Distance Weighting**, combining spatial distance and temporal distance to nearby valid pixels. Patches with more than 50% missing data are discarded rather than filled.
3. **`model.py`** — three parallel Conv2D branches (INSAT, Sentinel, ERA5) extract per-day spatial features. INSAT and Sentinel pass through a **Squeeze-and-Excitation spatial gate**; ERA5 does not, since it's already smooth and a gate risks overfitting to the source city's weather baseline. Features are pooled, concatenated into a `(7, 192)` sequence, passed through a **Bidirectional LSTM**, refined with **4-head Multi-Head Attention + residual connection**, and mapped to `[PM2.5, PM10]` through a dense regression head.
4. **`train.py`** — normalizes features with `StandardScaler` and targets with `log1p`, applies a **station-grouped blocked split** to prevent leakage, trains GeoMINT with a **pollutant-weighted Huber loss** (0.7 PM2.5 / 0.3 PM10) plus sample-level severity weighting to emphasize high-pollution days, and evaluates the model (R², RMSE, MAE + PM2.5/PM10 scatter plots) on both the Delhi validation split and the Agra zero-shot test set. Running it end-to-end (`python train.py`) trains the model and prints the full Delhi→Agra results summary.

## Validation Strategy

- **Station-grouped holdout** — 25% of Delhi stations are fully excluded from training so the model can't memorize a station's static spatial fingerprint.
- **Zero-shot cross-city test** — the model, trained only on Delhi, is evaluated on Agra, a city it has never seen, to test genuine spatial generalization.

## Requirements

```
tensorflow
keras
rasterio
numpy
pandas
scikit-learn
matplotlib
joblib
```

## Notes

- Targets are modeled in `log1p` space to compress the cross-city concentration gap and stabilize transfer learning.
- Training uses a Huber loss weighted 0.7/0.3 between PM2.5 and PM10, with sample-level severity weighting to upweight high-pollution days without letting extreme stubble-burning outliers dominate gradients.
