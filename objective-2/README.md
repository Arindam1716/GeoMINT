# Assessment of Biomass Burning Influence on Atmospheric HCHO Concentration Over India (2020)

A multi-source satellite and reanalysis based atmospheric assessment workflow that integrates Sentinel-5P HCHO observations, MODIS burned area products, and ERA5-Land meteorological fields to investigate the influence of biomass burning on atmospheric formaldehyde (HCHO) concentrations over India during 2020.

---

## Repository Structure

```
├── analysis.py
├── map_extraction.js
└── README.md
```

| File | Description |
|------|-------------|
| `map_extraction.js` | Google Earth Engine workflow for HCHO, biomass burning, wind analysis, hotspot detection, and export |
| `analysis.py` | Statistical analysis pipeline for temporal trends, correlation analysis, significance testing, and visualization |

---

## Data Sources

| Source | Provider | Variables |
|--------|----------|-----------|
| Sentinel-5P | Google Earth Engine | Tropospheric HCHO column density |
| MODIS MCD64A1 | Google Earth Engine | Burned area |
| ERA5-Land | Google Earth Engine | Wind speed |
| FAO GAUL | Google Earth Engine | India administrative boundary |

---

## Workflow

```
Sentinel-5P HCHO
        +
MODIS Burned Area
        +
ERA5-Land Wind
          ↓
Monthly Aggregation
          ↓
P95 Statistical Hotspot Detection
          ↓
Export CSV + GeoTIFF
          ↓
Python Statistical Analysis
          ↓
Temporal Trends
          +
Correlation Analysis
          +
Atmospheric Dispersion Assessment
```

---

## Google Earth Engine Workflow

`map_extraction.js` performs:

- India boundary extraction
- Monthly Sentinel-5P HCHO aggregation
- MODIS burned area estimation
- ERA5-Land wind speed computation
- P95 statistical hotspot detection
- Spatial visualization
- Export of monthly datasets and GeoTIFF products

---

## Python Workflow

`analysis.py` performs:

- Integration of exported HCHO, burned area, and wind datasets
- Temporal trend analysis
- Pearson correlation analysis
- Statistical significance testing
- Correlation matrix generation
- Visualization and result export

---

## Methodology

- Monthly aggregation to reduce short-term atmospheric variability
- P95 threshold-based hotspot detection
- Pearson correlation analysis
- Wind speed based atmospheric dispersion assessment
- Temporal trend analysis

---

## Key Results

| Parameter | Value |
|-----------|---------|
| HCHO–Burned Area Correlation | 0.642 |
| P-value | 0.024 |
| HCHO–Wind Speed Correlation | -0.284 |

---

## Major Findings

- Peak HCHO concentrations occurred during April-May and October-November.
- Maximum biomass burning activity occurred during November 2020.
- Major HCHO hotspots were identified over northern India and the Indo-Gangetic Plain.
- Biomass burning exhibited a statistically significant positive influence on atmospheric HCHO concentrations.
- Increased wind speeds promoted atmospheric dispersion and reduced HCHO accumulation.

---

## Requirements

```
pandas
matplotlib
scipy
```

---

## Notes

- Monthly mean composites were used to reduce short-term atmospheric variability and capture seasonal-scale relationships.
- HCHO hotspots were identified using a 95th percentile statistical threshold.
- Atmospheric dispersion assessment was performed using ERA5-Land wind speed analysis.
- Spatial analysis was performed for November 2020, representing the peak biomass burning period.
