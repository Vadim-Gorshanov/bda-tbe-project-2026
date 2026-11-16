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
# `rate_per_person_across_country_in_year_Y` = $r_Y$, e.g., $r_{2010}$ -- our reference year.
#
# `growth_factor_of_rate_per_person_across_country_in_year` = $g$.
#
# $$
# N_Y^Z=P_Y^Z r_{2010} g^{(Y-2010)}
# $$
#
# Reference year is taken as 2010, since it is in the very middle of the years range.
#
# taking a log:
# $$
# \log{N_Y^Z} = (Y-2010)\log{g} + \log{r_{2010}} + \log{P_Y^Z}
# $$
#
# The cases follow a Poisson distribution with some expected count. Then, the rest values are:
# - $(Y-2010)\log{g}$ -- slope; $\log{g} = \beta$
# - $\log{r_{2010}}$ -- intercept (unknown); $\alpha$
# - $log{P_Y^Z}$ -- offset (known number)
#
# Rewriting equation above using this notation:
# $$
# \log{N_Y^Z} = (Y-2010)\beta + \alpha + \log{P_Y^Z}
# $$
#
# In Stan notation: `reported_y ~ poisson(n_y)`

# %% [markdown]
# # Priors
#
# We have two unknowns:
# - Incidence rate *per person* during a reference year (2010 above): $r_{2010}$
# - Growth factor of incidence rate per person across country: $g$
#
# Based on an EU report, https://www.ecdc.europa.eu/en/publications-data/tick-borne-encephalitis-annual-epidemiological-report-2022, the incidence rate within years 2018--2022 in EU countries ranged between 0.0 per 100,000 people to 25.4 in Lithuania in 2019. We can then assume a prior for the incidence rate within the reference year at $\alpha\sim\mathcal{N}(\log{1\cdot10^{-5}}, 1.5)$; this makes the $\pm 2\mathrm{SD}$ within 0.05-20 per 100,000.
#
# As for the growth factor:
# - We expect some growth (which we can see from the EU report). However, a weakly informative prior can also account for possible decline.
# - The growth is not extreme and is several to maybe several tens of percent per year. In the EU data (the 4 years), the growth factor has an average of 4.7% (across all countries incidence per 100,000, averaged between the years), spanning between (-22.3% to +14%). Overall trend is +14% over the 4 years.
# For a steady trend, we can expect the growth to be centered around +5% a year, with -10% and +20% covered within the $\pm2\mathrm{SD}$ range. This leads us to $\beta\sim \mathcal{N}(\log{1.05}, 0.07)$.

# %% [markdown]
# # Setting up the model

# %%
import bambi as bmb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %%
alpha_prior = bmb.Prior("Normal", mu=np.log(1e-5), sigma=1.5)
beta_prior = bmb.Prior("Normal", mu=np.log(1.05), sigma=0.07)

model = bmb.Model("cases ~ year_since_reference + offset(log(population))", tbe, family="poisson",
                  priors={"Intercept": alpha_prior, "year_since_reference": beta_prior})

print(model)

model.build()

# %%
prior_draws = model.prior_predictive(draws=6000, random_seed=42)
prior_cases_draws = prior_draws["prior_predictive"]["cases"]

national_prior = (pd.DataFrame(prior_cases_draws.values[0].T, index=tbe["year"].values)
                  .groupby(level=0).sum())

# %%
national_prior.describe()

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

# %%
import arviz

idata = model.fit(draws=1000, tune=1000, chains=4, random_seed=42)
print(arviz.summary(idata))

int(idata["sample_stats"]["diverging"].sum())

# %% [markdown]
#

# %%
beta_draws = idata["posterior"]["year_since_reference"].values.ravel()
beta_quantiles = beta_draws.quantile([0.025, 0.5, 0.975])
print(beta_quantiles)
