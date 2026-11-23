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
# - $\log{r_{2010}}$ -- intercept (u nknown); $\alpha$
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
beta_draws = idata["posterior"]["year_since_reference"].values.ravel()
beta_025, beta_median, beta_975 = np.quantile(beta_draws, [0.025, 0.5, 0.975])

alpha_draws = idata["posterior"]["Intercept"].values.ravel()
alpha_025, alpha_median, alpha_975 = np.quantile(alpha_draws, [0.025, 0.5, 0.975])

print(f"Incidence rate during reference year (2010) is {np.exp(alpha_025)*1e5:.3f}--{np.exp(alpha_975)*1e5:.3f} per 100,000 persons; median is {np.exp(alpha_median)*1e5:.3f} per 100,000.")
print(f"Average growth is {(np.exp(beta_025)-1)*100:.1f}--{(np.exp(beta_975)-1)*100:.1f} % per year; median is {(np.exp(beta_median)-1)*100:.1f} % per year.")

# %% [markdown]
# ## Posterior predictive check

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
# - The prediction is too low for `0` cases
# - The prediction is too high for low cases which are low but not zero (below approximately 20)
# - The prediction is too low for cases within interval 20-30.
# - At ~50 cases: model predicts nothing, yet there are souch counties.
#
# Therefore, the model predicts fewer zeros and fewer high counts than the real data.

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

# %%
national_posterior_by_county = (pd.DataFrame(post_cases.values.reshape(-1, len(tbe)).T, index=tbe["area_short"].values)
                                .groupby(level=0).sum())
observed_by_county = tbe.groupby("area_short")["cases"].sum()

quantiles_by_county = national_posterior_by_county.quantile([0.025, 0.5, 0.975], axis=1)
q = quantiles_by_county
x = np.arange(len(q.columns))

_, ax = plt.subplots()
ax.errorbar(x, q.loc[0.5], yerr=[q.loc[0.5] - q.loc[0.025], q.loc[0.975] - q.loc[0.5]],
            fmt='o', color='blue', label='Model, 95% interval')
ax.plot(x, observed_by_county[q.columns], 'k.', label='Observed')
ax.legend()
_ = ax.set_xticks(x, q.columns, rotation=90)

# %% [markdown]
# # Observations:
# - Model manages to explain reasonably well the national trend growth of cases. However, there are too many observations that are outside the 95% interval, which implies that the model is too confident in its result. This may be a limitation of the underlying Poisson model, which does not expect much noise in the data and thus fails to explain it. This prompts further tests also with a Negative Binomial distribution, that can capture noisy data better by parameterizing the noise.
# - When looking at the per-county level, we see that a single national incidence rate is not capturing differences between the counties:
#   - For counties with low counts (most of them), the model is predicting more cases than observed
#   - For counties that have many cases (Åland, West Uusimaa, Southwest Finland, South Karelia) have substantially more cases than the model predicts
#   - This is an expected behavior of a pooled model: the only difference captured by the model between the regions is the population (hence Helsinki which has largest population has higher -- and correct -- prediction)

# %% [markdown]
# # Diagnostics: LOO

# %%
model.compute_log_likelihood(idata)
loo_m01 = arviz.loo(idata, pointwise=True)
print(loo_m01)

# %% [markdown]
# From the LOO diagnostics, we see that:
# - $\mathrm{ELPD}_{\mathrm{LOO}} = -2482.2 \pm 258.5$
# - According to Pareto-k diagnostic, no values are bad (i.e., all below 0.7) - this means that Pareto Smoothed Importance Sampling estimate of $\mathrm{ELPD}_{\mathrm{LOO}}$ is reliable for each row.
# - p_loo is 20.8; meanwhile, the model in fact has only 2 parameters. Together with posterior predictive checks, done above, this indicates that the model is misspecified: some observations are far from what the model can produce, and leaving them out changes the fit more than it should.

# %% [markdown]
# Looking at what rows have the lowest ELPD_LOO:

# %%
tbe["ELPD_LOO"] = loo_m01.elpd_i
print(tbe.sort_values(["ELPD_LOO"], ascending=True)
        [["area_short", "year", "incidence_per_100k", "ELPD_LOO"]].head(20))

# %%
tbe.groupby("area_short")["ELPD_LOO"].sum().sort_values()

# %% [markdown]
# Observation: Åland dominates the values with lowest ELPD_LOO. This is expected; already from the preliminary data analysis it was known that the incidence rate in Åland is significantly higher than elsewhere in the country. West Uusimaa, which also makes it to the worst 20 rows, is also expected: it is county with 2nd highest overall incidence rate.
#
# These counties can be expected here also from looking at the observed-vs-modelled data above.

# %% [markdown]
# # Prior sensitivity

# %% [markdown]
# ## Using Arviz psense

# %%
import pymc

with model.backend.model:
    pymc.compute_log_prior(idata)

arviz.psense_summary(idata, var_names=["Intercept", "year_since_reference"])

# %% [markdown]
# ## Manually refitting with other priors

# %% [markdown]
# To see how the result depends on the preior, we select another prior which is also reasonable: now centering intercept at 0.5 cases per 100,000 (i.e., decreasing our believe about incidence by a factor of 2), and growth factor at 0 % (i.e., making an assumption of no growth as our base assumption).

# %%
alpha_prior_ = bmb.Prior("Normal", mu=np.log(0.5e-5), sigma=1.5)
beta_prior_ = bmb.Prior("Normal", mu=np.log(1.00), sigma=0.07)

# %%
model_ = bmb.Model("cases ~ year_since_reference + offset(log(population))", tbe, family="poisson",
                   priors={"Intercept": alpha_prior_, "year_since_reference": beta_prior_})

print(model_)

model_.build()

# %%
idata_ = model_.fit(draws=1000, tune=1000, chains=4, random_seed=42)
print(arviz.summary(idata_))

int(idata_["sample_stats"]["diverging"].sum())

# %% [markdown]
# Original priors:

# %%
beta_draws = idata["posterior"]["year_since_reference"].values.ravel()
beta_025, beta_median, beta_975 = np.quantile(beta_draws, [0.025, 0.5, 0.975])

alpha_draws = idata["posterior"]["Intercept"].values.ravel()
alpha_025, alpha_median, alpha_975 = np.quantile(alpha_draws, [0.025, 0.5, 0.975])

print(f"Incidence rate during reference year (2010) is {np.exp(alpha_025)*1e5:.3f}--{np.exp(alpha_975)*1e5:.3f} per 100,000 persons; median is {np.exp(alpha_median)*1e5:.3f} per 100,000.")
print(f"Average growth is {(np.exp(beta_025)-1)*100:.1f}--{(np.exp(beta_975)-1)*100:.1f} % per year; median is {(np.exp(beta_median)-1)*100:.1f} % per year.")

# %% [markdown]
# New priors:

# %%
beta_draws_ = idata_["posterior"]["year_since_reference"].values.ravel()
beta_025_, beta_median_, beta_975_ = np.quantile(beta_draws_, [0.025, 0.5, 0.975])

alpha_draws_ = idata_["posterior"]["Intercept"].values.ravel()
alpha_025_, alpha_median_, alpha_975_ = np.quantile(alpha_draws_, [0.025, 0.5, 0.975])

print(f"Incidence rate during reference year (2010) is {np.exp(alpha_025_)*1e5:.3f}--{np.exp(alpha_975_)*1e5:.3f} per 100,000 persons; median is {np.exp(alpha_median_)*1e5:.3f} per 100,000.")
print(f"Average growth is {(np.exp(beta_025_)-1)*100:.1f}--{(np.exp(beta_975_)-1)*100:.1f} % per year; median is {(np.exp(beta_median_)-1)*100:.1f} % per year.")

# %% [markdown]
# ## Observations

# %% [markdown]
# We used two methods:
# - `arviz.psense` doing minor power changes to the priors: result shown above indicates that the model depends on the data, not on the prior (prior sensitivity is far belo 0.05, likelihood sensitivity is above 0.05).
# - Manually refitting with different priors: the predicted incidence rate and growth factors barely change, highlighting the same result.

# %% [markdown]
# # Checking the model's prediction for 2026

# %%
tbe_with_2026 = model_setup.load_data(include_2026=True)
tbe_2026 = tbe_with_2026[tbe_with_2026["year"] == 2026]

pred_2026 = model.predict(idata, kind="response", data=tbe_2026, inplace=False)
draws_2026 = pred_2026["posterior_predictive"]["cases"].values.reshape(-1, len(tbe_2026))

# %%
print(tbe_2026["cases"].sum())

# %%
national_draws_2026 = draws_2026.sum(axis=1)
national_2026_025, national_2026_median, national_2026_975 = \
    np.quantile(national_draws_2026, [0.025, 0.50, 0.975])
print(f"Nation-wide expected cases in 2026 is {national_2026_025:.0f}--{national_2026_975:.0f}"
      f" (median {national_2026_median:.0f}). In reality, so far it is {tbe_2026['cases'].sum()}, "
      "indicating this year is unusual.")
