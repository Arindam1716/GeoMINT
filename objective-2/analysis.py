"""
Assessment of Biomass Burning Influence on
Atmospheric HCHO Concentration Over India (2020)

This script performs statistical analysis and visualization
using monthly datasets exported from Google Earth Engine.

Input datasets:
- HCHO_2020.csv (Sentinel-5P OFFL L3 HCHO)
- BurnedArea_2020.csv (MODIS MCD64A1)
- Wind_2020_UV.csv (ERA5-Land Reanalysis)

Methods:
- Temporal trend analysis
- Pearson correlation analysis
- Correlation matrix generation
- Statistical visualization
"""


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

hcho = pd.read_csv("HCHO_2020.csv")
fire = pd.read_csv("BurnedArea_2020.csv")
wind = pd.read_csv("Wind_2020_UV.csv")

df = hcho.merge(fire, on="date")
df = df.merge(wind, on="date")

df["WindDirection"] = (
    np.degrees(
        np.arctan2(
            df["U10"],
            df["V10"]
        )
    ) + 360
) % 360

print("\nFinal Dataset")
print(df)

plt.figure(figsize=(10,5))
plt.plot(
    df["date"],
    df["HCHO"],
    marker='o'
)
plt.xticks(rotation=45)
plt.title("Monthly HCHO Concentration")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "HCHO_Trend.png",
    dpi=300
)
plt.show()

plt.figure(figsize=(10,5))
plt.plot(
    df["date"],
    df["BurnedArea_km2"],
    marker='o'
)
plt.xticks(rotation=45)
plt.title("Monthly Burned Area")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "BurnedArea_Trend.png",
    dpi=300
)
plt.show()

plt.figure(figsize=(10,5))
plt.plot(
    df["date"],
    df["WindSpeed"],
    marker='o'
)
plt.xticks(rotation=45)
plt.title("Monthly Wind Speed")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "WindSpeed_Trend.png",
    dpi=300
)
plt.show()

r, p = pearsonr(
    df["BurnedArea_km2"],
    df["HCHO"]
)

print("\nPearson Correlation")
print("Correlation =", r)
print("P-value =", p)

plt.figure(figsize=(7,5))
plt.scatter(
    df["BurnedArea_km2"],
    df["HCHO"]
)
plt.xlabel("Burned Area (km²)")
plt.ylabel("HCHO")
plt.title("Burned Area vs HCHO")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "BurnedArea_vs_HCHO.png",
    dpi=300
)
plt.show()

print("\nTop HCHO Months")
print(
    df.sort_values(
        "HCHO",
        ascending=False
    )[[
        "date",
        "HCHO"
    ]]
)

print("\nTop Burned Area Months")
print(
    df.sort_values(
        "BurnedArea_km2",
        ascending=False
    )[[
        "date",
        "BurnedArea_km2"
    ]]
)

print("\nTop Wind Speed Months")
print(
    df.sort_values(
        "WindSpeed",
        ascending=False
    )[[
        "date",
        "WindSpeed"
    ]]
)

print("\nWind Directions")
print(
    df[[
        "date",
        "WindDirection"
    ]]
)

corr = df[[
    "HCHO",
    "BurnedArea_km2",
    "WindSpeed"
]].corr()

print("\nCorrelation Matrix")
print(corr)

df.to_csv(
    "Objective2_FinalDataset_2020.csv",
    index=False
)

results = pd.DataFrame({
    "Metric": [
        "Pearson Correlation",
        "P-value"
    ],
    "Value": [
        r,
        p
    ]
})

results.to_csv(
    "Objective2_CorrelationResults.csv",
    index=False
)

corr.to_csv(
    "Objective2_CorrelationMatrix.csv"
)

print("\nFiles Generated")

print("""
HCHO_Trend.png
BurnedArea_Trend.png
WindSpeed_Trend.png
BurnedArea_vs_HCHO.png

Objective2_FinalDataset_2020.csv
Objective2_CorrelationResults.csv
Objective2_CorrelationMatrix.csv
""")