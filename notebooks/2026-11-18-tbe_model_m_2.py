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
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(1, "../lib")
import model_setup

tbe = model_setup.load_data()
assert tbe["year"].max() == 2025  # Exclude the incomplete 2026 observations.

# %% [markdown]
# # M2: hierarchical Negative Binomial model
#
# For each county-year observation, let $N_y^z$ be cases and $P_y^z$ be population.
# The expected count has a county-specific intercept and growth rate:
#
# $$
# N_y^z \sim \operatorname{NegativeBinomial}(\mu_y^z, \phi), \\
# \log \mu_y^z = \log P_y^z + a_z + b_z (y - 2010).
# $$
#
# Here $\phi$ is the Negative Binomial shape/precision parameter; the variance is
# $\mu + \mu^2/\phi$. As $\phi$ increases, the distribution approaches Poisson.
# County intercepts and slopes are partially pooled through shared Normal
# distributions. This lets counties with fewer cases borrow information while
# allowing their incidence levels and trends to differ.

# %% [markdown]
# ## Priors
#
# The county intercept population mean is centered on an incidence of 1 per
# 100,000 in 2010, matching the scale used for M0.1. Its 1.5 log-scale standard
# deviation is weakly informative. The national mean annual log-growth has the
# same prior as M0.1. Between-county standard deviations have HalfNormal priors;
# these are proper and allow meaningful heterogeneity while shrinking unsupported
# variation toward zero. Negative Binomial precision has a proper Exponential
# prior with mean 10, allowing both substantial overdispersion and large values
# close to the Poisson limit. All model parameters have explicit priors, so no
# package default priors are left unchanged or relied upon.

# %%
import bambi as bmb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arviz

# %%
priors = {
    "Intercept": bmb.Prior("Normal", mu=np.log(1e-5), sigma=1.5),
    "year_since_reference": bmb.Prior("Normal", mu=np.log(1.05), sigma=0.07),
    "1|area_short": bmb.Prior(
        "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1.0)
    ),
    "year_since_reference|area_short": bmb.Prior(
        "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.07)
    ),
    "alpha": bmb.Prior("Exponential", lam=0.1),
}

formula = "cases ~ year_since_reference + (1 + year_since_reference|area_short) + offset(log(population))"
model = bmb.Model(formula, tbe, family="negativebinomial", priors=priors)

print(model)
model.build()

# %% [markdown]
# ## Prior predictive check

# %%
prior_draws = model.prior_predictive(draws=2000, random_seed=42)
prior_cases = prior_draws["prior_predictive"]["cases"]

national_prior = (
    pd.DataFrame(prior_cases.values[0].T, index=tbe["year"].values)
    .groupby(level=0).sum()
)

# %%
quantiles = national_prior.quantile([0.025, 0.5, 0.975], axis=1)
_, ax = plt.subplots()
ax.fill_between(
    national_prior.index,
    [quantiles.loc[0.025, year] for year in national_prior.index],
    [quantiles.loc[0.975, year] for year in national_prior.index],
    color="blue", alpha=0.2,
)
for i in range(min(50, national_prior.shape[1])):
    ax.plot(national_prior.index, national_prior.iloc[:, i], color="blue", alpha=0.1)
ax.plot(national_prior.index, quantiles.loc[0.5], color="blue")
ax.set_yscale("log")
ax.set_xlabel("Year")
ax.set_ylabel("Annual cases for the whole country")

# %% [markdown]
# ## Model fitting

# %%
idata = model.fit(draws=1000, tune=1000, chains=4, cores=1, blas_cores=None, random_seed=42)
print(arviz.summary(idata))
print("Divergences:", int(idata["sample_stats"]["diverging"].sum()))

# %% [markdown]
# ## Posterior predictive check
#
# `kind="response"` asks Bambi to draw replicated observations from the fitted
# Negative Binomial likelihood, conditional on posterior parameter draws. These
# are case counts (not only fitted means). The final array dimension is checked
# against the input row order before aggregating it by year or region.

# %%
model.predict(idata, kind="response", data=tbe, inplace=True)
post_cases = idata["posterior_predictive"]["cases"]
assert post_cases.shape[-1] == len(tbe)
posterior_samples = post_cases.values.reshape(-1, len(tbe))
assert np.issubdtype(posterior_samples.dtype, np.integer)

arviz.plot_ppc_rootogram(idata)
plt.gcf().savefig("../data/m2_ppc_rootogram.png", dpi=180, bbox_inches="tight")

# %% [markdown]
# ### Count distribution and zeros
#
# The rootogram compares observed frequencies with the distribution of
# frequencies across replicated data sets. We also report a 95% predictive
# interval for the total number of zero-count region-years and the posterior
# predictive tail probability for at least as many zeros as observed.

# %%
observed_cases = tbe["cases"].to_numpy()
observed_zero_count = int((observed_cases == 0).sum())
replicated_zero_count = (posterior_samples == 0).sum(axis=1)
zero_interval = np.quantile(replicated_zero_count, [0.025, 0.5, 0.975])
zero_tail_probability = (1 + (replicated_zero_count >= observed_zero_count).sum()) / (len(replicated_zero_count) + 1)
print(f"Observed zero region-years: {observed_zero_count} / {len(tbe)}")
print(f"Replicated zero region-years (95% interval; median): {zero_interval[0]:.0f}--{zero_interval[2]:.0f}; {zero_interval[1]:.0f}")
print(f"Posterior predictive P(replicated zeros >= observed): {zero_tail_probability:.3f}")

# Compare frequencies in bins that keep the point mass at zero visible.
count_bins = [0, 1, 2, 3, 5, 10, 20, np.inf]
count_labels = ["0", "1", "2", "3-4", "5-9", "10-19", "20+"]
observed_frequency = np.histogram(observed_cases, bins=count_bins)[0]
replicated_frequency = np.stack([
    np.histogram(rep, bins=count_bins)[0] for rep in posterior_samples
])
frequency_interval = np.quantile(replicated_frequency, [0.025, 0.5, 0.975], axis=0)
count_frequency_summary = pd.DataFrame({
    "observed": observed_frequency,
    "replicated_lower": frequency_interval[0],
    "replicated_median": frequency_interval[1],
    "replicated_upper": frequency_interval[2],
}, index=count_labels)
count_frequency_summary.to_csv("../data/m2_ppc_count_frequencies.csv")
x = np.arange(len(count_labels))
_, ax = plt.subplots(figsize=(9, 4))
ax.errorbar(
    x, frequency_interval[1],
    yerr=[frequency_interval[1] - frequency_interval[0], frequency_interval[2] - frequency_interval[1]],
    fmt="o", color="blue", capsize=3, label="Replicated, median and 95% interval",
)
ax.plot(x, observed_frequency, "k.", markersize=10, label="Observed")
ax.set_xticks(x, count_labels)
ax.set_xlabel("Cases per region-year")
ax.set_ylabel("Number of region-years")
ax.legend()
plt.gcf().savefig("../data/m2_ppc_count_frequencies.png", dpi=180, bbox_inches="tight")

# %% [markdown]
# ### Annual national totals

# %%
national_posterior = (
    pd.DataFrame(posterior_samples.T, index=tbe["year"].values)
    .groupby(level=0).sum()
)
observed_by_year = tbe.groupby("year")["cases"].sum()
quantiles = national_posterior.quantile([0.025, 0.5, 0.975], axis=1)
annual_covered = pd.DataFrame({
    "observed": observed_by_year,
    "lower": quantiles.loc[0.025],
    "median": quantiles.loc[0.5],
    "upper": quantiles.loc[0.975],
})
annual_covered["covered"] = annual_covered["observed"].between(annual_covered["lower"], annual_covered["upper"])
print("Annual total predictive intervals:")
print(annual_covered)
print(f"Years covered by 95% predictive interval: {annual_covered['covered'].sum()} / {len(annual_covered)}")
annual_covered.to_csv("../data/m2_ppc_annual_totals.csv")

# %% [markdown]
# The saved baseline check shows a clear early-period mismatch: 1995 has 5
# observed cases, below its 6--28 posterior predictive interval; 2000, 2001,
# and 2002 have 42, 33, and 38 cases, respectively, above intervals 8--31,
# 8--32, and 9--33. The linear time trend smooths over this historical
# fluctuation. These are in-sample checks because the fitted posterior uses
# these same years; they do not establish out-of-sample forecasting performance.
# This pattern is a limitation worth discussing, but these four annual checks
# alone are not sufficient reason to change the model specification.

# %%
_, ax = plt.subplots()
ax.fill_between(
    national_posterior.index,
    [quantiles.loc[0.025, year] for year in national_posterior.index],
    [quantiles.loc[0.975, year] for year in national_posterior.index],
    color="blue", alpha=0.2,
)
for i in range(min(50, national_posterior.shape[1])):
    ax.plot(national_posterior.index, national_posterior.iloc[:, i], color="blue", alpha=0.1)
ax.plot(national_posterior.index, quantiles.loc[0.5], color="blue", label="Posterior median")
ax.plot(observed_by_year.index, observed_by_year.values, color="black", label="Observed")
ax.set_yscale("log")
ax.set_xlabel("Year")
ax.set_ylabel("Annual national cases")
ax.grid()
ax.legend()
plt.gcf().savefig("../data/m2_ppc_annual_totals.png", dpi=180, bbox_inches="tight")

# %% [markdown]
# ### Regional totals and upper-tail counts
#
# Regional totals are compared with 95% predictive intervals. The maximum
# region-year count checks whether the model can reproduce unusually high
# observations; this is a posterior predictive check, not a test that the
# maximum should be predicted exactly.

# %%
posterior_by_county = (
    pd.DataFrame(posterior_samples.T, index=tbe["area_short"].values)
    .groupby(level=0).sum()
)
observed_by_county = tbe.groupby("area_short")["cases"].sum()
county_quantiles = posterior_by_county.quantile([0.025, 0.5, 0.975], axis=1)
county_covered = pd.DataFrame({
    "observed": observed_by_county,
    "lower": county_quantiles.loc[0.025],
    "median": county_quantiles.loc[0.5],
    "upper": county_quantiles.loc[0.975],
})
county_covered["covered"] = county_covered["observed"].between(county_covered["lower"], county_covered["upper"])
print("Regional total predictive intervals:")
print(county_covered.sort_values("observed", ascending=False))
print(f"Regions covered by 95% predictive interval: {county_covered['covered'].sum()} / {len(county_covered)}")
county_covered.to_csv("../data/m2_ppc_regional_totals.csv")

replicated_max = posterior_samples.max(axis=1)
max_interval = np.quantile(replicated_max, [0.025, 0.5, 0.975])
observed_max = int(observed_cases.max())
max_tail_probability = (1 + (replicated_max >= observed_max).sum()) / (len(replicated_max) + 1)
print(f"Observed maximum region-year count: {observed_max}")
print(f"Replicated maximum (95% interval; median): {max_interval[0]:.0f}--{max_interval[2]:.0f}; {max_interval[1]:.0f}")
print(f"Posterior predictive P(replicated maximum >= observed): {max_tail_probability:.3f}")
x = np.arange(len(county_quantiles.columns))
_, ax = plt.subplots(figsize=(10, 5))
ax.errorbar(
    x,
    county_quantiles.loc[0.5],
    yerr=[
        county_quantiles.loc[0.5] - county_quantiles.loc[0.025],
        county_quantiles.loc[0.975] - county_quantiles.loc[0.5],
    ],
    fmt="o", color="blue", label="Model, 95% interval",
)
ax.plot(x, observed_by_county[county_quantiles.columns], "k.", label="Observed")
ax.set_xticks(x, county_quantiles.columns, rotation=90)
ax.set_ylabel("Cumulative regional cases, 1995–2025")
ax.legend()
plt.gcf().savefig("../data/m2_ppc_regional_totals.png", dpi=180, bbox_inches="tight")

# %% [markdown]
# ## Prior sensitivity analysis
#
# Alternative fits change one prior assumption at a time, leaving the likelihood,
# formula, data, and offset fixed. These are compared with the unchanged baseline.
# The wider regional-SD case is an extreme prior-predictive stress test, not a
# preferred or automatically plausible prior specification.

# %%
alternative_priors = {
    "Trend SD wider, same mean (plausible alternative)": {
        **priors,
        "year_since_reference": bmb.Prior("Normal", mu=np.log(1.05), sigma=0.14),
    },
    "Trend mean 0% (plausible alternative)": {
        **priors,
        "year_since_reference": bmb.Prior("Normal", mu=0.0, sigma=0.14),
    },
    "Regional SDs wider (stress test)": {
        **priors,
        "1|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=2.0)),
        "year_since_reference|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.14)),
    },
    "More overdispersion (plausible alternative)": {
        **priors,
        "alpha": bmb.Prior("Exponential", lam=0.2),
    },
}

alternative_idata = {}
alternative_models = {}
fit_diagnostics = {"Baseline": idata}
for fit_number, (label, fit_priors) in enumerate(alternative_priors.items(), start=1):
    print(f"\nFitting sensitivity model: {label}")
    sensitivity_model = bmb.Model(formula, tbe, family="negativebinomial", priors=fit_priors)
    sensitivity_model.build()
    fit_kwargs = {
        "draws": 1000, "tune": 1000, "chains": 4, "cores": 1,
        "blas_cores": None, "random_seed": 142 + fit_number,
    }
    if label.startswith("More overdispersion"):
        fit_kwargs["target_accept"] = 0.95
    sensitivity_idata = sensitivity_model.fit(**fit_kwargs)
    alternative_models[label] = sensitivity_model
    alternative_idata[label] = sensitivity_idata
    fit_diagnostics[label] = sensitivity_idata
    print(arviz.summary(sensitivity_idata))
    print("Divergences:", int(sensitivity_idata["sample_stats"]["diverging"].sum()))

# %% [markdown]
# Prior predictive summaries include the baseline and every alternative.
# Cumulative totals sum country-wide annual counts over 1995--2025; annual totals
# are maxima across years within each simulated data set. Keeping these distinct
# makes the very long-horizon scale of the regional-SD stress test visible.

# %%
prior_predictive_sets = {"Baseline": prior_draws}
for fit_number, (label, sensitivity_model) in enumerate(alternative_models.items(), start=1):
    prior_predictive_sets[label] = sensitivity_model.prior_predictive(
        draws=1000, random_seed=242 + fit_number
    )

prior_summary_rows = []
for label, prior_idata in prior_predictive_sets.items():
    prior_rep = prior_idata["prior_predictive"]["cases"].values.reshape(-1, len(tbe))
    annual_totals = pd.DataFrame(prior_rep.T, index=tbe["year"].values).groupby(level=0).sum()
    cumulative_totals = annual_totals.sum(axis=0).to_numpy()
    maximum_annual_totals = annual_totals.max(axis=0).to_numpy()
    prior_summary_rows.append({
        "prior": label,
        "cumulative national cases 1995-2025, median": np.median(cumulative_totals),
        "cumulative national cases 1995-2025, 95% lower": np.quantile(cumulative_totals, 0.025),
        "cumulative national cases 1995-2025, 95% upper": np.quantile(cumulative_totals, 0.975),
        "maximum annual national cases, median": np.median(maximum_annual_totals),
        "maximum annual national cases, 95% lower": np.quantile(maximum_annual_totals, 0.025),
        "maximum annual national cases, 95% upper": np.quantile(maximum_annual_totals, 0.975),
        "observed cumulative national cases 1995-2025": tbe["cases"].sum(),
    })
prior_predictive_summary = pd.DataFrame(prior_summary_rows).set_index("prior")
print(prior_predictive_summary)
prior_predictive_summary.to_csv("../data/m2_prior_predictive_summary.csv")

# %% [markdown]
# The wider regional-SD setting is deliberately an extreme stress test. Large
# regional intercept and slope deviations compound on the log-rate scale across
# 31 years, so very large cumulative prior-predictive totals are a warning that
# this is not a plausible default merely because the posterior can regularize
# it. Judge it against the observed cumulative total printed in the same table.
# The wider trend-SD prior that retains the baseline mean is the direct trend
# sensitivity check; the zero-mean trend and dispersion alternatives are shown
# separately so their assumptions are not conflated.

# %% [markdown]
# ### Posterior comparison and diagnostics
#
# Growth is reported on the annual percentage scale, `100 * (exp(beta) - 1)`.
# Regional SDs and Negative Binomial alpha are reported on their original
# parameter scales. Intervals are central 95% posterior intervals.

# %%
def interval_summary(values):
    values = np.asarray(values).reshape(-1)
    lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
    return f"{median:.4g} [{lower:.4g}, {upper:.4g}]"


posterior_comparison = {}
diagnostic_rows = []
for label, fit_idata in fit_diagnostics.items():
    posterior = fit_idata["posterior"]
    beta = posterior["year_since_reference"].values
    growth = 100 * (np.exp(beta) - 1)
    posterior_comparison[label] = {
        "Annual growth %, median [95% interval]": interval_summary(growth),
        "Regional intercept SD, median [95% interval]": interval_summary(posterior["1|area_short_sigma"].values),
        "Regional slope SD, median [95% interval]": interval_summary(posterior["year_since_reference|area_short_sigma"].values),
        "NB alpha, median [95% interval]": interval_summary(posterior["alpha"].values),
    }
    summary = arviz.summary(fit_idata, kind="diagnostics")
    diagnostic_rows.append({
        "fit": label,
        "max R-hat": summary["r_hat"].max(),
        "min bulk ESS": summary["ess_bulk"].min(),
        "min tail ESS": summary["ess_tail"].min(),
        "divergences": int(fit_idata["sample_stats"]["diverging"].sum()),
    })

posterior_comparison = pd.DataFrame(posterior_comparison).T
print(posterior_comparison)
diagnostic_table = pd.DataFrame(diagnostic_rows).set_index("fit")
print(diagnostic_table)

# Save compact artifacts alongside this script for the project team.
posterior_comparison.to_csv("../data/m2_prior_sensitivity_summary.csv")
diagnostic_table.to_csv("../data/m2_fit_diagnostics.csv")

# %% [markdown]
# ### Sensitivity interpretation
#
# Use the printed intervals and diagnostic table to judge whether conclusions
# are stable. If intervals shift materially or diagnostics are poor, report that
# uncertainty; the alternative fits are sensitivity checks, not a basis for
# selecting whichever prior gives a preferred result.

# %% [markdown]
# ## Model comparison
#
# Compute pointwise LOO for comparison with M0.1, M0.2, and M1, using the same
# observation unit (one county-year row) in each model. Check Pareto-$k$ values
# before interpreting the comparison.

# %%
model.compute_log_likelihood(idata)
loo_m2 = arviz.loo(idata, pointwise=True)
print(loo_m2)



