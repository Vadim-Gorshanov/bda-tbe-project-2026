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
# Based on the same EU report, the highest incidence rate in EU is in Lithuania (25.4 per 100,000). No per-region statistics were found, so it may be assumed that the priors can be wider than the national incidence rate: the lowest incidence rate possible is obviously 0, but the highest oe may be higher than that within a nation-wide model. We can then have the same center of the incidence rate ($\log{1\cdot10^{-5}}$), but the SD of the normal distribution can be made wider. Then, the prior for the incidence rate is $\alpha^Z\sim\mathcal{N}(\log{1\cdot10^{-5}}, 2.0)$.
#
# Again, wider prior can be used for $g^Z$ than $g$ in `M0.1`. We will use $\beta^Z\sim\mathcal{N}(\log{1.05}, 0.1)$. Reasons for this:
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
national_posterior = (pd.DataFrame(post_cases.values[0].T, index=tbe["year"].values)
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
