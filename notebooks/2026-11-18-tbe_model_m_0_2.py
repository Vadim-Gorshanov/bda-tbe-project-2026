# ---
# jupyter:
#   jupytext:
#     notebook_metadata_filter: -kernelspec,-jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %%
import sys

sys.path.insert(1, "../lib")
import model_setup

tbe = model_setup.load_data()

# %%
tbe.describe()

# %% [markdown]
# # Model
#
# Model is:
#
# Defining values as:
#
# `expected_cases_in_year_Y_in_county_Z` = $N_Y^Z$, e.g., $N_{2000}^{\mathrm{Helsinki}}$
#
# `population_in_year_Y_in_county_Z` = $P_Y^Z$, e.g., $P_{2000}^{\mathrm{Helsinki}}$
#
# `rate_per_person_in_year_Y_in_county_Z` = $r_Y^Z$, e.g., $r_{2010}^{\mathrm{Helsinki}}$ -- our reference year in Helsinki.
#
# `growth_factor_of_rate_per_person_in_year_in_county_Z` = $g^Z$, e.g., $g^{\mathrm{Helsinki}}$
#
# $$
# N_Y^Z=P_Y^Z r_{2010}^Z (g^Z)^{(Y-2010)}
# $$
#
# Reference year is taken as 2010, since it is in the very middle of the years range.
#
# taking a log:
# $$
# \log{N_Y^Z} = (Y-2010)\log{g^Z} + \log{r_{2010}^Z} + \log{P_Y^Z}
# $$
#
# The cases follow a Poisson distribution with some expected count. Then, the rest values are:
# - $(Y-2010)\log{g^Z}$ -- slope; $\log{g^Z} = \beta^Z$
# - $\log{r_{2010}^Z}$ -- intercept (unknown); $\alpha^Z$
# - $log{P_Y^Z}$ -- offset (known number)
#
# Rewriting equation above using this notation:
# $$
# \log{N_Y^Z} = (Y-2010)\beta^Z + \alpha^Z + \log{P_Y^Z}
# $$
#
# In Stan notation: `reported_y_z ~ poisson(n_y_z)`

# %% [markdown]
# # Prior

# %% [markdown]
# The two unknowns that were in the `M0.1` are now unknown per county:
#
# - Incidence rate *per person* during a reference year (2010 above), in county $Z$: $r_{2010}^Z$
# - Growth factor of incidence rate per person in county $Z$: $g^Z$
#
# Based on the same EU report, the highest incidence rate in EU is in Lithuania (25.4 per 100,000). No per-region statistics were found, so it may be assumed that the priors can be wider than the national incidence rate: the lowest incidence rate possible is obviously 0, but the highest oe may be higher than that within a nation-wide model. We can then have the same center of the incidence rate ($\log{1\cdot10^{-5}}$), but the SD of the normal distribution can be made wider. Then, the prior for the incidence rate is $\alpha^Z\sim\mathcal{N}(\log{1\cdot10^{-5}}, 2.0)$; which is $0.02\dots55$ per 100,00.
#
# Again, wider prior can be used for $g^Z$ than $g$ in `M0.1`. We will use $\beta^Z\sim\mathcal{N}(\log{1.05}, 0.1)$, which is $-14\dots+28\%$. Reasons for this:
# - The average nation-wide growth factor hides extremes in both direction.
# - The lowest numbers of cases per county can be in single digits, where $\pm$ several cases can easily be $\pm$ tens of percent per year.

# %%
import bambi as bmb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %%
alpha_prior = bmb.Prior("Normal", mu=np.log(1e-5), sigma=2.0)
beta_prior = bmb.Prior("Normal", mu=np.log(1.05), sigma=0.10)

model = bmb.Model("cases ~ 0 + area_short + area_short:year_since_reference + offset(log(population))", tbe, family="poisson",
                  priors={"area_short": alpha_prior, "area_short:year_since_reference": beta_prior})

print(model)

model.build()

# %%
model.graph()

# %%
prior_draws = model.prior_predictive(draws=6000, random_seed=42)
prior_cases_draws = prior_draws["prior_predictive"]["cases"]

national_prior = (pd.DataFrame(prior_cases_draws.values[0].T, index=tbe["year"].values)
                  .groupby(level=0).sum())

# %% [markdown]
# ## Prior predictive check

# %%
n_to_draw = 50

_, ax = plt.subplots()

quantiles = national_prior.quantile([0.025, 0.5, 0.975], axis=1)

ax.fill_between(national_prior.index,
                [quantiles[y][0.025] for y in national_prior.index],
                [quantiles[y][0.975] for y in national_prior.index],
                color='blue', alpha=0.2)
for i in range(n_to_draw):
    ax.plot(national_prior.index, national_prior[i],
            color="blue", alpha=0.1)
ax.plot(national_prior.index, [quantiles[y][0.5] for y in national_prior.index],
        color="blue")
ax.set_yscale("log")
ax.set_xlabel("Year")
ax.set_ylabel("Cases for the whole country")

# %% [markdown]
# ## Model fitting

# %%
import arviz

idata = model.fit(draws=1000, tune=1000, chains=4, random_seed=42)
print(arviz.summary(idata))

int(idata["sample_stats"]["diverging"].sum())

# %%
post = idata["posterior"]

alpha_draws = post["area_short"].stack(sample=("chain", "draw")).to_pandas().T
beta_draws = post["area_short:year_since_reference"].stack(sample=("chain", "draw")).to_pandas().T

rate_per_100k = (np.exp(alpha_draws) * 1e5).quantile([0.025, 0.5, 0.975]).T
growth_pct = ((np.exp(beta_draws) - 1) * 100).quantile([0.025, 0.5, 0.975]).T

rate_per_100k.columns = ["rate_2.5%", "rate_median", "rate_97.5%"]
growth_pct.columns = ["growth_2.5%", "growth_median", "growth_97.5%"]

county_summary = pd.concat([rate_per_100k, growth_pct], axis=1)
county_summary["total_cases"] = tbe.groupby("area_short")["cases"].sum()

county_summary.sort_values("growth_median").round(2)

# %% [markdown]
# # Posterior predictive check

# %%
posterior_draws = model.predict(idata, kind="response")
post_cases = idata["posterior_predictive"]["cases"]

national_posterior = post_cases.values.reshape(-1, len(tbe))

arviz.plot_ppc_rootogram(idata)

# %%
zeros_observed = (tbe["cases"] == 0).mean()
zeros_predicted = (national_posterior == 0).mean(axis=1)

lo, med, hi = np.quantile(zeros_predicted, [0.025, 0.5, 0.975])
print(f"Share of county-years with zero cases: observed {zeros_observed:.1%}; "
      f"model {med:.1%} (95% interval {lo:.1%} to {hi:.1%})")

# %% [markdown]
# From the data, we see that:
# - The prediction for number of `0` cases is correct
# - The model does not predict the rather irregular nature of the higher counts (where we have 4 counties at around 50 but none around that

# %%
national_posterior = (pd.DataFrame(post_cases.values.reshape(-1, len(tbe)).T, index=tbe["year"].values)
                      .groupby(level=0).sum())

# %%
n_to_draw = 50

_, ax = plt.subplots()

quantiles = national_posterior.quantile([0.025, 0.5, 0.975], axis=1)

observed_by_year = tbe.groupby("year")["cases"].sum()

ax.fill_between(national_posterior.index,
                [quantiles[y][0.025] for y in national_posterior.index],
                [quantiles[y][0.975] for y in national_posterior.index],
                color='blue', alpha=0.2)
for i in range(n_to_draw):
    ax.plot(national_posterior.index, national_posterior[i],
            color="blue", alpha=0.1)
ax.plot(national_posterior.index, [quantiles[y][0.5] for y in national_posterior.index],
        color="blue")
ax.plot(national_posterior.index, observed_by_year, color='black')
ax.set_yscale("log")
ax.set_xlabel("Year")
ax.grid()
ax.set_ylabel("Cases for the whole country")

# %%
national_posterior_by_county = (pd.DataFrame(post_cases.values.reshape(-1, len(tbe)).T, index=tbe["area_short"].values)
                                .groupby(level=0).sum())
observed_by_county = tbe.groupby("area_short")["cases"].sum()

quantiles_by_county = national_posterior_by_county.quantile([0.025, 0.5, 0.975], axis=1)
q = quantiles_by_county
x = np.arange(len(q.columns))

_, ax = plt.subplots()
ax.errorbar(x, q.loc[0.5], yerr=[q.loc[0.5] - q.loc[0.025], q.loc[0.975] - q.loc[0.5]],
            fmt='o', color='blue', label='Model, 95% interval', alpha=0.2)
ax.plot(x, observed_by_county[q.columns], 'k.', label='Observed')
ax.legend()
_ = ax.set_xticks(x, q.columns, rotation=90)

# %%
fake = post_cases.values.reshape(-1, len(tbe))             # 4000 fake datasets x 713 rows
fake_per_100k = 1e5 * fake / tbe["population"].values

bands = tbe[["area_short", "year", "incidence_per_100k"]].copy()
bands["low"], bands["median"], bands["high"] = np.quantile(fake_per_100k, [0.025, 0.5, 0.975], axis=0)

n_cols = 6
n_rows = 4
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 2.4 * n_rows),
                         sharex=True, layout="constrained")

for ax, (area, county) in zip(axes.flat, bands.groupby("area_short")):
    ax.fill_between(county["year"], county["low"], county["high"], color="b", alpha=0.2)
    ax.plot(county["year"], county["median"], color="b", linewidth=1)
    ax.plot(county["year"], county["incidence_per_100k"], "o", markersize=3, color="k")
    ax.set_title(area, fontsize=9)
    ax.set_ylim(bottom=0)

# 23 counties fill 23 of the 24 panels: hide the spare one and give the
# panel above it the year labels it would otherwise lose
n_areas = bands["area_short"].nunique()
for i in range(n_areas, n_rows * n_cols):
    axes.flat[i].set_visible(False)
    axes.flat[i - n_cols].tick_params(labelbottom=True)

fig.supxlabel("Year")
fig.supylabel("TBE cases per 100 000 (each panel has its own scale)")
fig.suptitle("M0.2: observed incidence (points) and 95% posterior predictive interval (band)")
plt.show()

# %% [markdown]
# # Observations:
# - Similar to the model `M0.1`, this model is, too, failing to explain the spread of the cases for the whole country. The overall trend is still captured reasonably well. This supports the suggestion that maybe the data has more noise than the model can explain.
# - The model captures _perfectly_ and by design the intra-county differences. This is an expected behavior for a separate model for each county.

# %% [markdown]
# # Diagnostics: LOO

# %%
model.compute_log_likelihood(idata)
loo_m02 = arviz.loo(idata, pointwise=True)
print(loo_m02)

# %% [markdown]
# We have one bad value; need to check where it is:

# %%
bad = loo_m02.pareto_k.values > 0.7
tbe.loc[bad, ["area_short", "year", "cases"]]
loo_m02.pareto_k[bad]

# %%
left_out_row = tbe.loc[bad]
tbe_without = tbe.loc[~bad]

model_without = bmb.Model("cases ~ 0 + area_short + area_short:year_since_reference + offset(log(population))",
                          tbe_without, family="poisson",
                          priors={"area_short": alpha_prior, "area_short:year_since_reference": beta_prior})
idata_without = model_without.fit(draws=1000, tune=1000, chains=4, random_seed=42)

# %%
observed_cases = left_out_row["cases"].values[0]

pred = model_without.predict(idata_without, kind="response_params",
                             data=left_out_row, inplace=False)
mu_draws = pred["posterior"]["mu"].values.ravel()

# %%
from scipy import stats, special

log_p = stats.poisson.logpmf(observed_cases, mu_draws)
exact_score = special.logsumexp(log_p) - np.log(len(mu_draws))

psis_score = loo_m02.elpd_i.values[bad][0]
print(f"PSIS: {psis_score:.2f}, exact: {exact_score:.2f}, difference: {exact_score - psis_score:.2f}")

# %% [markdown]
# From the LOO diagnostics, we see that:
# - $\mathrm{ELPD}_\mathrm{LOO}=-994.1\pm38.6$, which is significantly better than that of `M0.1`.
# - There was one row with an unreliable PSIS estimate of LOO ELPD; but the actual difference between PSIS estimate of LOO and an exact value is 0.09, which is significantly less than the error (38.6).
# - `p_loo` is 61.9, while the model has 46 parameters. This difference is not as dramatic as in `M0.1`, but more models are to be explored.
#
# Looking at what rows have the lowest ELPD_LOO:

# %%
tbe["ELPD_LOO"] = loo_m02.elpd_i
print(tbe.sort_values(["ELPD_LOO"], ascending=True)
        [["area_short", "year", "incidence_per_100k", "ELPD_LOO"]].head(20))

# %%
tbe.groupby("area_short")["ELPD_LOO"].sum().sort_values()

# %% [markdown]
# # Prior sensitivity

# %% [markdown]
# ## Using Arviz psense

# %%
import pymc

with model.backend.model:
    pymc.stats.compute_log_prior(idata)

psense_m02 = arviz.psense_summary(idata, var_names=["area_short", "area_short:year_since_reference"])
psense_m02.sort_values("prior", ascending=False)

total_cases = tbe.groupby("area_short")["cases"].sum()
county_of_row = psense_m02.index.str.extract(r"\[(.+)\]")[0]

psense_m02["total_cases"] = total_cases[county_of_row].values
psense_m02.sort_values("prior", ascending=False)

# %% [markdown]
# Observations:
# - The counties with potential prior-data conflicts are the counties with low counts of cases. It was expected for the case from the beginning.
