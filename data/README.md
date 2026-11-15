# Data

## Files

| File | What it is |
|---|---|
| `raw/thl_tbe_cases_county_year.csv` | Original download from THL: reported tick-borne encephalitis (TBE) cases by wellbeing services county and year. Not edited. |
| `raw/statfin_11ra_population_1990_2025.csv` | Original download from Statistics Finland: population on 31 December by region, table 11ra. Not edited. |
| `tbe_finland.csv` | Analysis dataset: the two raw files merged by `scripts/merge_tbe.py`. One row per county and year. |

## Sources

**TBE cases.** Finnish National Infectious Diseases Register (THL), statistical database, cube "cases" (`fact_ttr_cases`), https://sampo.thl.fi/pivot/prod/en/ttr/cases/fact_ttr_cases.
Selection: disease TBE; rows = wellbeing services counties (2022 regional classification, which THL applies to all years), columns = year, 1995-2026. Exported as semicolon-separated CSV. Counts are by the patient's place of residence, not place of infection.

**Population.** Statistics Finland, StatFin database, table 11ra "Key figures on population by region, 1990-2025", https://pxdata.stat.fi/PxWeb/pxweb/en/StatFin/StatFin__vaerak/statfin_vaerak_pxt_11ra.px/.
Selection: Information = "Population 31 Dec"; Area = all areas; Year = 1990-2025. Saved as "Semicolon delimited with heading". Table 11ra uses the current regional division for all years, so the areas match the THL counties.

Both files were downloaded on 1 November 2026.

## Analysis dataset `tbe_finland.csv`

Built with (from the repository root):

```
python scripts/merge_tbe.py data/raw/thl_tbe_cases_county_year.csv data/raw/statfin_11ra_population_1990_2025.csv data/tbe_finland.csv
```

What the script does:
1. Drops the total rows ("All years", "All areas") from the THL file and turns "Year 1995" into the number 1995.
2. Keeps the 23 wellbeing services county rows (codes HVA01-HVA21, plus HVA90 City of Helsinki and HVA91 Aland) from the population file and reshapes it from one column per year to one row per year.
3. Checks that the 23 area names are identical in both files, then merges them by area and year.
4. 2026 population is not yet published, so the 2025 value is used for 2026 and flagged with `population_imputed = 1`.

Columns:

| Column | Meaning |
|---|---|
| `area_code` | Statistics Finland wellbeing services county code (HVA01-HVA21, HVA90, HVA91) |
| `area` | County name |
| `year` | 1995-2026 |
| `cases` | Reported TBE cases (THL) |
| `population` | Population on 31 December (Statistics Finland) |
| `population_imputed` | 1 if the population is the previous year's value (all 2026 rows), else 0 |
| `incidence_per_100k` | cases / population x 100,000, for exploration only (models use `cases` with log(population) as an offset) |

736 rows (23 areas x 32 years); 47% of rows have zero cases.

## Caveats
- 2026 was downloaded on 1 November 2026 and may be incomplete because of late reports. We fit the models on 1995-2025 and use 2026 as a held-out check.
- Counts are by place of residence (see above).
- The merge script was written with the help of an AI assistant (Claude); this is reported in the AI-use note of the report.
