# ---
# jupyter:
#   jupytext:
#     notebook_metadata_filter: -kernelspec,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# # Comparison of the models M0.1, M0.2, M1 and M2
#
# This notebook fits the four models again, exactly as they are defined in their own notebooks (same formula, same priors, same sampler settings), and puts their results side by side:
#
# 1. Convergence
# 2. Growth of the incidence rate
# 3. Posterior predictive checks
# 4. LOO comparison
# 5. Prediction for 2026
#
# All models use the same 713 rows (23 counties, years 1995--2025) and the same response (`cases`), so their LOO values can be compared directly.

# %%
import sys

sys.path.insert(1, "../lib")
import model_setup

tbe = model_setup.load_data()

# %%
import arviz
import bambi as bmb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, special

# %% [markdown]
# # Models
#
# | Model | Likelihood | Incidence rate in 2010 and growth factor |
# |---|---|---|
# | `M0.1` | Poisson | one pair for the whole country |
# | `M0.2` | Poisson | one pair per county, independent of each other |
# | `M1` | Poisson | one pair per county, drawn from a shared distribution |
# | `M2` | Negative Binomial | same as `M1` |
#
# The definitions below are copied from the notebooks of the models. If a model changes there, it has to be changed here as well.

# %%
alpha_prior = bmb.Prior("Normal", mu=np.log(1e-5), sigma=1.5)
beta_prior = bmb.Prior("Normal", mu=np.log(1.05), sigma=0.07)

hierarchical_formula = ("cases ~ year_since_reference + (1 + year_since_reference | area_short)"
                        " + offset(log(population))")
hierarchical_priors = {
    "Intercept": alpha_prior,
    "year_since_reference": beta_prior,
    "1|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
    "year_since_reference|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.07)),
}

definitions = {
    "M0.1": {
        "formula": "cases ~ year_since_reference + offset(log(population))",
        "family": "poisson",
        "priors": {"Intercept": alpha_prior, "year_since_reference": beta_prior},
        "fit": {"draws": 1000},
    },
    "M0.2": {
        "formula": "cases ~ 0 + area_short + area_short:year_since_reference + offset(log(population))",
        "family": "poisson",
        "priors": {"area_short": bmb.Prior("Normal", mu=np.log(1e-5), sigma=2.0),
                   "area_short:year_since_reference": bmb.Prior("Normal", mu=np.log(1.05), sigma=0.10)},
        "fit": {"draws": 1000},
    },
    "M1": {
        "formula": hierarchical_formula,
        "family": "poisson",
        "priors": hierarchical_priors,
        "fit": {"draws": 2000, "target_accept": 0.95},
    },
    "M2": {
        "formula": hierarchical_formula,
        "family": "negativebinomial",
        "priors": {**hierarchical_priors, "alpha": bmb.Prior("Exponential", lam=0.1)},
        "fit": {"draws": 1000},
    },
}


def fit_model(name, data):
    definition = definitions[name]
    model = bmb.Model(definition["formula"], data, family=definition["family"],
                      priors=definition["priors"])
    idata = model.fit(tune=1000, chains=4, random_seed=42, **definition["fit"])
    return model, idata


# %%
models, idatas = {}, {}
for name in definitions:
    models[name], idatas[name] = fit_model(name, tbe)

# %% [markdown]
# # Convergence

# %%
convergence = {}
for name, idata in idatas.items():
    summary = arviz.summary(idata)
    convergence[name] = {
        "parameters": len(summary),
        "divergences": int(idata["sample_stats"]["diverging"].sum()),
        "max tree depth": int(idata["sample_stats"]["tree_depth"].max()),
        "max R-hat": summary["r_hat"].max(),
        "min bulk ESS": summary["ess_bulk"].min(),
        "min tail ESS": summary["ess_tail"].min(),
    }

pd.DataFrame(convergence).T.round(3)

# %% [markdown]
# Observations:
# - No model has divergences, and no model reaches the maximum tree depth (10).
# - R-hat is below 1.01 for every parameter of every model, so the chains agree with each other.
# - The lowest ESS is in `M2` (about 770 bulk, about 980 tail); it is still well above the 400 that is needed for 4 chains.
# - `M1` needed `target_accept=0.95` and 2000 draws per chain to get there (see its notebook); the other models run with the default settings.

# %% [markdown]
# # Growth of the incidence rate

# %% [markdown]
# ## National growth
#
# `M0.2` has no national growth factor: each county has its own and they are not connected. The other three models have one.

# %%
national_growth = {}
for name in ["M0.1", "M1", "M2"]:
    beta_draws = idatas[name]["posterior"]["year_since_reference"].values.ravel()
    lo, med, hi = (np.exp(np.quantile(beta_draws, [0.025, 0.5, 0.975])) - 1) * 100
    national_growth[name] = {"growth_2.5%": lo, "growth_median": med, "growth_97.5%": hi}
    print(f"{name}: growth is {lo:.1f}--{hi:.1f} % per year; median is {med:.1f} % per year.")

# %% [markdown]
# ## Growth per county
#
# `M0.1` gives the same growth to every county, so it is shown as a horizontal band.

# %%
def county_beta_draws(name):
    """Draws of the log growth factor per county: rows are draws, columns are counties."""
    post = idatas[name]["posterior"]
    if name == "M0.2":
        beta = post["area_short:year_since_reference"]
    else:
        beta = post["year_since_reference"] + post["year_since_reference|area_short"]
    draws = beta.stack(sample=("chain", "draw")).to_pandas().T
    draws.columns = draws.columns.astype(str)
    return draws


county_growth = {name: ((np.exp(county_beta_draws(name)) - 1) * 100).quantile([0.025, 0.5, 0.975])
                 for name in ["M0.2", "M1", "M2"]}

total_cases = tbe.groupby("area_short")["cases"].sum().sort_values()
x = np.arange(len(total_cases))

_, ax = plt.subplots(figsize=(11, 5))

ax.axhspan(national_growth["M0.1"]["growth_2.5%"], national_growth["M0.1"]["growth_97.5%"],
           color="gray", alpha=0.3, label="M0.1, 95% interval")
for (name, q), shift, color in zip(county_growth.items(), [-0.25, 0.0, 0.25], ["k", "b", "r"]):
    q = q[total_cases.index]
    ax.errorbar(x + shift, q.loc[0.5], yerr=[q.loc[0.5] - q.loc[0.025], q.loc[0.975] - q.loc[0.5]],
                fmt="o", markersize=3, color=color, label=f"{name}, 95% interval")
ax.axhline(0, color="k", linewidth=0.5)
ax.set_xticks(x, [f"{area} ({cases})" for area, cases in total_cases.items()], rotation=90)
ax.set_xlabel("Wellbeing services county (total cases in 1995--2025), sorted by total cases")
ax.set_ylabel("Growth of incidence rate, % per year")
ax.legend()
plt.show()

# %%
growth_medians = pd.DataFrame({name: q.loc[0.5] for name, q in county_growth.items()})
growth_widths = pd.DataFrame({name: q.loc[0.975] - q.loc[0.025] for name, q in county_growth.items()})

growth_table = pd.concat({"median": growth_medians, "width of 95% interval": growth_widths}, axis=1)
growth_table[("total_cases", "")] = total_cases
growth_table.sort_values(("total_cases", "")).round(1)

# %% [markdown]
# Observations:
# - `M0.1` is very confident (10.0--11.4 % per year), but only because it assumes that all the counties grow at the same rate. The counties with most cases dominate this number.
# - `M1` and `M2` agree with each other: about 13 % per year in a typical county, with 10--16.5 % interval. The interval is wider than in `M0.1`, because the counties really are different, and the models now know this.
# - This is consistent with Dub et al. (2020), who found +15 % per year (10--20 %) for 2007--2017 with a non-Bayesian model.
# - Per county, the three models with county-level growth agree well. The medians range from about -1 % (Åland, Central Ostrobothnia) to about +20 % per year (Päijät-Häme, North Ostrobothnia, North Karelia, Kymenlaakso).
# - Partial pooling (`M0.2` -> `M1`) does what it should, but the effect is small: for the counties with few cases, the estimates move a bit towards the common value and the intervals become a bit narrower (Kainuu: width 25.6 -> 21.7; South Ostrobothnia: median 9.8 -> 12.2 %). For the counties with many cases nothing changes.
# - Negative Binomial (`M1` -> `M2`) makes the intervals wider for the counties with many cases (West Uusimaa: width 4.4 -> 7.0): the model now admits that the counts are noisier than Poisson, so it is less sure about the trend.
# - Åland and Central Ostrobothnia are the only two counties where no growth is plausible (the 95% interval includes 0).

# %% [markdown]
# # Posterior predictive checks
#
# For every model we generate fake datasets from the posterior (one per draw) and check what the real data looks like among them.

# %%
fakes = {}
for name in definitions:
    pred = models[name].predict(idatas[name], kind="response", inplace=False, random_seed=42)
    fakes[name] = pred["posterior_predictive"]["cases"].values.reshape(-1, len(tbe))

# %%
observed_by_year = tbe.groupby("year")["cases"].sum()
observed_by_county = tbe.groupby("area_short")["cases"].sum()


def number_covered(fake, observed, by):
    """Number of the observed totals (per year or per county) that fall inside the 95% interval."""
    totals = pd.DataFrame(fake.T, index=tbe[by].values).groupby(level=0).sum()
    lo, hi = np.quantile(totals, [0.025, 0.975], axis=1)
    return ((observed[totals.index] >= lo) & (observed[totals.index] <= hi)).sum()


def interval(values):
    lo, med, hi = np.quantile(values, [0.025, 0.5, 0.975])
    return f"{med:.0f} ({lo:.0f}--{hi:.0f})"


ppc = {"observed": {
    "county-years with zero cases": f"{(tbe['cases'] == 0).sum()}",
    "county-years with 20+ cases": f"{(tbe['cases'] >= 20).sum()}",
    "largest count in a county-year": f"{tbe['cases'].max()}",
    "years inside 95% interval (of 31)": "",
    "counties inside 95% interval (of 23)": "",
}}
for name, fake in fakes.items():
    ppc[name] = {
        "county-years with zero cases": interval((fake == 0).sum(axis=1)),
        "county-years with 20+ cases": interval((fake >= 20).sum(axis=1)),
        "largest count in a county-year": interval(fake.max(axis=1)),
        "years inside 95% interval (of 31)": f"{number_covered(fake, observed_by_year, 'year')}",
        "counties inside 95% interval (of 23)": f"{number_covered(fake, observed_by_county, 'area_short')}",
    }

pd.DataFrame(ppc)

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")

for ax, (name, fake) in zip(axes.flat, fakes.items()):
    national = pd.DataFrame(fake.T, index=tbe["year"].values).groupby(level=0).sum()
    lo, med, hi = np.quantile(national, [0.025, 0.5, 0.975], axis=1)

    ax.fill_between(national.index, lo, hi, color="blue", alpha=0.2)
    ax.plot(national.index, med, color="blue")
    ax.plot(observed_by_year.index, observed_by_year, color="black")
    ax.set_yscale("log")
    ax.set_title(name)
    ax.grid()

fig.supxlabel("Year")
fig.supylabel("Cases for the whole country")
fig.suptitle("Observed cases (black) and 95% posterior predictive interval (blue)")
plt.show()

# %% [markdown]
# Observations:
# - `M0.1` fails on the county level: it predicts about 217 county-years with zero cases while there are 347, and only 4 of 23 county totals are inside its 95% interval. This was expected: the only difference between the counties that it knows about is the population.
# - The three models with county-level parameters reproduce the number of zeros and all 23 county totals.
# - The Poisson models (`M0.2`, `M1`) are too confident about the yearly totals: 25--26 of 31 years are inside the 95% interval, while about 29--30 would be expected. `M2` has wider bands and covers 27.
# - No model covers the bump in 2000--2002 and the very first year (1995). A smooth exponential trend cannot produce a bump like this; an "unusual year" effect, shared by all the counties, would be needed for it.
# - High counts: there are 22 county-years with 20 or more cases. The Poisson models predict 16 (12--20), so the observed number is outside the interval; `M2` predicts 16 (11--22), so it is at the edge of it. `M2` is better here, but still not perfect.

# %% [markdown]
# # LOO comparison

# %%
loos = {}
for name in definitions:
    models[name].compute_log_likelihood(idatas[name])
    loos[name] = arviz.loo(idatas[name], pointwise=True)
    print(name)
    print(loos[name])
    print()

# %% [markdown]
# ## Rows with unreliable PSIS estimate
#
# Rows with Pareto-k above 0.7:

# %%
bad_rows = []
for name, loo in loos.items():
    bad = loo.pareto_k.values > 0.7
    rows = tbe.loc[bad, ["area_short", "year", "cases"]].copy()
    rows.insert(0, "model", name)
    rows["pareto_k"] = loo.pareto_k.values[bad]
    rows["elpd_psis"] = loo.elpd_i.values[bad]
    bad_rows.append(rows)

bad_rows = pd.concat(bad_rows)
bad_rows

# %% [markdown]
# For these rows, the exact value is computed (same approach as in the notebook of `M0.2`): the model is fitted again without the row, and then we check how well it predicts the row that it has not seen.

# %%
def exact_elpd(name, row_label):
    """Exact leave-one-out log predictive density of one row: refit the model without it."""
    left_out_row = tbe.loc[[row_label]]
    model_without, idata_without = fit_model(name, tbe.drop(index=row_label))

    pred = model_without.predict(idata_without, kind="response_params",
                                 data=left_out_row, inplace=False)
    mu_draws = pred["posterior"]["mu"].values.ravel()
    observed_cases = left_out_row["cases"].values[0]

    if definitions[name]["family"] == "poisson":
        log_p = stats.poisson.logpmf(observed_cases, mu_draws)
    else:
        # Bambi: variance = mu + mu^2 / alpha; scipy: n = alpha, p = alpha / (alpha + mu)
        alpha_draws = pred["posterior"]["alpha"].values.ravel()
        log_p = stats.nbinom.logpmf(observed_cases, alpha_draws, alpha_draws / (alpha_draws + mu_draws))

    return special.logsumexp(log_p) - np.log(len(mu_draws))


bad_rows["elpd_exact"] = [exact_elpd(name, row_label)
                          for name, row_label in zip(bad_rows["model"], bad_rows.index)]
bad_rows["difference"] = bad_rows["elpd_exact"] - bad_rows["elpd_psis"]
bad_rows.round(2)

# %% [markdown]
# ## Comparison table

# %%
arviz.compare(idatas)

# %% [markdown]
# Observations:
# - The only row with an unreliable PSIS estimate is the same for three models: North Savo in 2024 (18 cases). The exact values differ from the PSIS ones by at most 0.2, which is nothing compared to the differences between the models. So, the comparison can be trusted.
# - `M0.1` is far worse than everything else (about 1500 lower ELPD). Most of this (about 900) is Åland alone, the next one is West Uusimaa: these are the counties with the highest incidence rates.
# - `M1` and `M0.2` cannot be distinguished: the difference is 1.2, with the uncertainty of 1.5. With 31 years of data per county, each county has enough data on its own, and sharing information between the counties changes the predictions very little. `M1` is still the more reasonable model: it has a national growth factor, and it could predict for a county with no data.
# - `M2` is the best: it is 32 better than `M1`, with the uncertainty of the difference of 11 (about 3 SE). So, the yearly counts do vary more than a Poisson model allows.
# - `p_loo` tells the same: for `M0.2` and `M1` it is about 60 with 46--50 parameters, in `M2` it drops to 42 with 51 parameters. The Poisson models were "using up" flexibility to follow the noise.
# - About two thirds of the gain of `M2` (21.6 of 32) come from Åland. Åland has the most cases per person, and its counts jump a lot between the years around a flat trend; a possible reason is the vaccination programme that started there in 2006 (Tikkala et al. 2026), so the straight line (on the log scale) may be a wrong shape for this county. In the other counties, the gain is small but mostly positive.

# %% [markdown]
# # Prediction for 2026
#
# 2026 was not used for fitting. The year was also not over when the data was downloaded (1 November 2026), so the real count can only become higher.

# %%
tbe_with_2026 = model_setup.load_data(include_2026=True)
tbe_2026 = tbe_with_2026[tbe_with_2026["year"] == 2026]
observed_2026 = tbe_2026["cases"].sum()

fakes_2026 = {}
prediction_2026 = {}
for name in definitions:
    pred = models[name].predict(idatas[name], kind="response", data=tbe_2026,
                                inplace=False, random_seed=42)
    fakes_2026[name] = pred["posterior_predictive"]["cases"].values.reshape(-1, len(tbe_2026))
    national_draws = fakes_2026[name].sum(axis=1)
    lo, med, hi = np.quantile(national_draws, [0.025, 0.5, 0.975])

    county_lo, county_hi = np.quantile(fakes_2026[name], [0.025, 0.975], axis=0)
    counties_inside = ((tbe_2026["cases"] >= county_lo) & (tbe_2026["cases"] <= county_hi)).sum()

    prediction_2026[name] = {
        "predicted_2.5%": lo, "predicted_median": med, "predicted_97.5%": hi,
        "observed": observed_2026,
        "P(predicted >= observed)": (national_draws >= observed_2026).mean(),
        "counties inside 95% interval (of 23)": counties_inside,
    }

pd.DataFrame(prediction_2026).T

# %%
_, ax = plt.subplots()

bins = np.linspace(100, 500, 81)
for name, color in zip(definitions, ["gray", "k", "b", "r"]):
    ax.hist(fakes_2026[name].sum(axis=1), bins=bins, histtype="step", color=color,
            density=True, label=name)
ax.axvline(observed_2026, color="k", linestyle="--", label=f"Observed so far: {observed_2026}")
ax.set_xlabel("Cases for the whole country in 2026")
ax.set_ylabel("Density of posterior predictive draws")
ax.legend()
plt.show()

# %%
best_2026 = fakes_2026[best]
county_2026 = tbe_2026[["area_short", "cases"]].set_index("area_short")
county_2026["low"], county_2026["median"], county_2026["high"] = np.quantile(best_2026, [0.025, 0.5, 0.975], axis=0)
county_2026["P(predicted >= observed)"] = (best_2026 >= tbe_2026["cases"].values).mean(axis=0)

print(f"Prediction of {best} per county:")
county_2026.sort_values("P(predicted >= observed)").round(3)

# %% [markdown]
# Observations:
# - All four models expect about 220--260 cases in 2026 (`M2`: 184--349). So far 458 were reported, with the year not over yet.
# - For the Poisson models such a year is impossible (no draw out of 4000--8000 reaches it). For `M2` it is 1 draw in 2000. So, 2026 is unusual even for the model that allows the most noise.
# - It is not one county: with `M2`, 19 of 23 counties are inside their own 95% interval, but almost all of them are in the upper half of it. The clearest ones are North Savo (58 cases, predicted 2--25), North Karelia (24, predicted 1--20) and North Ostrobothnia (44, predicted 4--36). All three are in the east/north, where the models already see the fastest growth.
# - This is the same weakness as with 2000--2002 above: the models have no way to describe a year that is bad (or good) in the whole country at once. Each county-year is treated as independent, given the trend.
# - Before interpreting this further, the 2026 number should be checked against the THL register once more.

# %% [markdown]
# # Conclusions
#
# - **Preferred model: `M2`** (hierarchical Negative Binomial). It has the best LOO (32 +- 11 better than `M1`), and it is the only model whose posterior predictive checks are not clearly too narrow.
# - **Counties are very different** (`M0.1` -> `M0.2`): this is the largest step of all, about 1500 in ELPD. A single national rate cannot describe TBE in Finland.
# - **Partial pooling changes little** (`M0.2` -> `M1`): there is enough data per county. It still gives the national growth factor that the separate models do not have.
# - **The counts are noisier than Poisson** (`M1` -> `M2`).
# - **Growth**: about 13 % per year in a typical county (10--16 %), consistent with the +15 % of Dub et al. (2020). Between the counties: from no growth (Åland, Central Ostrobothnia) to about +20 % per year.
# - **What no model explains**: years that are unusual in the whole country (2000--2002, and 2026 with 458 cases against the predicted 184--349), and the flat-but-noisy shape of Åland. A year effect shared by all the counties would be the natural next step; latitude (`M3`) would not help with this.
