import sys
import pandas as pd

tbe_path, pop_path, out_path = sys.argv[1:4]

tbe = pd.read_csv(tbe_path, sep=";", encoding="utf-8-sig")
tbe = tbe[(tbe["Time"] != "All years") & (tbe["Area"] != "All areas")].copy()
tbe["year"] = tbe["Time"].str.replace("Year ", "", regex=False).astype(int)
tbe = tbe.rename(columns={"Area": "area", "val": "cases"})[["area", "year", "cases"]]

pop = pd.read_csv(pop_path, sep=";", skiprows=2, encoding="utf-8-sig")
pop = pop[pop["Area"].str.match(r"^HVA\d{2} ")].copy()
pop["area_code"] = pop["Area"].str[:5]
pop["area"] = pop["Area"].str[6:]
year_cols = [c for c in pop.columns if c.isdigit()]
pop = pop.melt(id_vars=["area_code", "area"], value_vars=year_cols,
               var_name="year", value_name="population")
pop["year"] = pop["year"].astype(int)

tbe_areas, pop_areas = set(tbe["area"]), set(pop["area"])
assert tbe_areas == pop_areas, (
    f"Only in TBE: {tbe_areas - pop_areas}\nOnly in population: {pop_areas - tbe_areas}")

df = tbe.merge(pop, on=["area", "year"], how="left")
last = pop[pop["year"] == pop["year"].max()].set_index("area")["population"]
missing = df["population"].isna()
df["population_imputed"] = missing.astype(int)
df.loc[missing, "population"] = df.loc[missing, "area"].map(last)
df["population"] = df["population"].astype(int)

df["incidence_per_100k"] = (df["cases"] / df["population"] * 1e5).round(2)
df = df.sort_values(["area_code", "year"])[
    ["area_code", "area", "year", "cases", "population",
     "population_imputed", "incidence_per_100k"]]
df.to_csv(out_path, index=False, encoding="utf-8")

print(f"Rows: {len(df)}  Areas: {df['area'].nunique()}  "
      f"Years: {df['year'].min()}-{df['year'].max()}")
print(f"Population imputed (2026 = 2025 value): {df['population_imputed'].sum()} rows")
print(f"Zero-case rows: {(df['cases'] == 0).mean():.0%}")
