# ---
# jupyter:
#   jupytext:
#     notebook_metadata_filter: -kernelspec,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # TBE in Finland, 1995–2026: data exploration

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Patch

DATA_PATH = Path("../../../data/2026-autumn-bda-course-project/tbe_finland.csv")

# %%
tbe = pd.read_csv(DATA_PATH)
tbe.head()

# %%
print(f"{len(tbe)} rows: {tbe['area'].nunique()} areas x {tbe['year'].nunique()} years "
      f"({tbe['year'].min()}–{tbe['year'].max()})")
print("missing values per column:", tbe.isna().sum()[lambda s: s > 0].to_dict())
print("years with imputed population:",
      sorted(tbe.loc[tbe["population_imputed"] == 1, "year"].unique().tolist()))

# %%
code_of_area = (tbe.dropna(subset=["area_code"])
                .drop_duplicates("area")
                .set_index("area")["area_code"])
tbe["area_code"] = tbe["area"].map(code_of_area)
assert tbe["area_code"].notna().all()

recomputed = (1e5 * tbe["cases"] / tbe["population"]).round(2)
assert np.allclose(recomputed, tbe["incidence_per_100k"])

tbe["area_short"] = tbe["area"].str.removesuffix(" wellbeing services county")

# %%
national = tbe.groupby("year")[["cases", "population"]].sum()
national["incidence_per_100k"] = 1e5 * national["cases"] / national["population"]

in_progress = national.index == 2026
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.bar(national.index[~in_progress], national["cases"][~in_progress],
       width=0.8, color='b')
ax.bar(national.index[in_progress], national["cases"][in_progress],
       width=0.8, color="white", edgecolor='b', hatch="///",
       label="2026: year not over")
ax.set_xlabel("Year")
ax.set_ylabel("Reported TBE cases")
ax.set_title("TBE cases in Finland per year")
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="x", visible=False)
plt.show()

# national.loc[[1995, 2005, 2015, 2025, 2026]].round(2)

# %%
complete_years = tbe[tbe["year"] <= 2025]

per_county = complete_years.groupby("area_short")[["cases", "population"]].sum()
per_county["incidence_per_100k"] = 1e5 * per_county["cases"] / per_county["population"]
per_county = per_county.sort_values("incidence_per_100k", ascending=False)

fig, (ax_tot, ax_per100k) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                         layout="constrained")

ax_tot.bar(per_county.index, per_county["cases"],
       width=0.8, color='b')
ax_tot.set_ylabel("Reported TBE cases")
ax_tot.set_title("TBE cases in Finland per wellbeing county")
ax_tot.grid(axis="x", visible=False)
#ax_tot.set_xticks([])

ax_per100k.bar(per_county.index, per_county["incidence_per_100k"],
       width=0.8, color='b')
ax_per100k.set_xlabel("Wellbeing services county")
ax_per100k.set_ylabel("Reported TBE cases per 100k per year")
ax_per100k.grid(axis="x", visible=False)
ax_per100k.set_yscale("log")
ax_per100k.tick_params(axis="x", labelrotation=90)

plt.show()

# %%
import json
from urllib.request import urlopen
from matplotlib.collections import PolyCollection

# Wellbeing services county boundaries, Statistics Finland, 1:4 500 000, 2026 division
BOUNDARIES_URL = (
    "https://geo.stat.fi/geoserver/tilastointialueet/wfs?service=WFS&version=2.0.0"
    "&request=GetFeature&typeName=tilastointialueet:hyvinvointialue4500k_2026"
    "&outputFormat=json&srsName=EPSG:3067"
)
BOUNDARIES_PATH = DATA_PATH.parent / "hyvinvointialue4500k_2026.geojson"

if not BOUNDARIES_PATH.exists():
    with urlopen(BOUNDARIES_URL) as response:
        BOUNDARIES_PATH.write_bytes(response.read())
boundaries = json.loads(BOUNDARIES_PATH.read_text())

# The map's codes are "01"…"21", "90", "91"; ours are the same with "HVA" in front
area_of_code = tbe.drop_duplicates("area_code").set_index("area_code")["area_short"]

polygons, values = [], []
for feature in boundaries["features"]:
    area = area_of_code["HVA" + feature["properties"]["hyvinvointialue"]]
    geometry = feature["geometry"]
    parts = ([geometry["coordinates"]] if geometry["type"] == "Polygon"
             else geometry["coordinates"])
    for part in parts:  # islands are separate parts; none of these shapes has holes
        polygons.append(np.asarray(part[0]))
        values.append(per_county.loc[area, "incidence_per_100k"])

fig, ax = plt.subplots(figsize=(6, 9))
shapes = PolyCollection(polygons, array=np.array(values), cmap="viridis",
                        norm=LogNorm(), edgecolor="white", linewidth=0.5)
ax.add_collection(shapes)
ax.autoscale_view()
ax.set_aspect("equal")
ax.set_axis_off()
ax.set_title("Reported TBE cases per 100 000 per year, 1995–2025")
colorbar = fig.colorbar(shapes, ax=ax, shrink=0.6, label="Cases per 100 000 per year (log scale)")
colorbar.set_ticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20],
                   labels=["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
colorbar.minorticks_off()
plt.show()

# %%
incidence = tbe.pivot(index="area_short", columns="year", values="incidence_per_100k")
incidence = incidence.loc[incidence.mean(axis=1).sort_values(ascending=False).index]
years = incidence.columns.to_numpy()

nonzero = np.ma.masked_equal(incidence.to_numpy(), 0.0)
cmap = plt.colormaps["viridis"].with_extremes(bad='white')

fig, ax = plt.subplots(figsize=(10, 6.5))
image = ax.imshow(nonzero, cmap=cmap, aspect="auto", interpolation="nearest",
                  norm=LogNorm(vmin=nonzero.min(), vmax=nonzero.max()),
                  extent=(years[0] - 0.5, years[-1] + 0.5, len(incidence) - 0.5, -0.5))
ax.set_yticks(range(len(incidence)), incidence.index)
ax.set_xlabel("Year")
ax.set_title("TBE incidence per 100 000 by wellbeing services county")
ax.grid(False)
colorbar = fig.colorbar(image, ax=ax, label="Cases per 100 000 (log scale)")
colorbar.set_ticks([0.2, 0.5, 1, 2, 5, 10, 20, 50], labels=["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
colorbar.minorticks_off()
plt.show()

# %%

counts = complete_years["cases"]
per_area = complete_years.groupby("area_short")["cases"].agg(["mean", "var"])

fig, ax_hist = plt.subplots()

ax_hist.hist(counts, bins=np.arange(counts.max() + 2) - 0.5, color='blue')
ax_hist.set_xlabel("Cases in one area in one year")
ax_hist.set_ylabel("Number of area-years")
ax_hist.grid(axis="x", visible=False)

fig.tight_layout()
plt.show()

# %%
n_cols = 6
n_rows = int(np.ceil(len(incidence) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 2.4 * n_rows),
                         sharex=True, layout="constrained")

for ax, (area, row) in zip(axes.flat, incidence.iterrows()):
    complete = row.index <= 2025
    ax.plot(row.index[complete], row[complete], "o", markersize=3, color="b")
    ax.plot(row.index[~complete], row[~complete], "o", markersize=3,
            color="b", markerfacecolor="white")
    ax.set_title(area, fontsize=9)
    ax.set_ylim(bottom=0)

# 23 counties fill 23 of the 24 panels: hide the spare one and give the
# panel above it the year labels it would otherwise lose
for i in range(len(incidence), n_rows * n_cols):
    axes.flat[i].set_visible(False)
    axes.flat[i - n_cols].tick_params(labelbottom=True)

fig.supxlabel("Year")
fig.supylabel("TBE cases per 100 000 (each panel has its own scale)")
fig.suptitle("TBE incidence per wellbeing services county (hollow: 2026, year not over)")
plt.show()
