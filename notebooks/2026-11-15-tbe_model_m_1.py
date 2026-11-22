# %%
import sys

sys.path.insert(1, "../lib")
import model_setup

tbe = model_setup.load_data()

# %% [markdown]
# # Model M1: hierarchical Poisson
#
# M0.1 assumes one incidence rate and one growth factor for the whole country. M1 lets every county $Z$ have its own rate in the reference year and its own growth factor, while these county values are drawn from a shared national distribution (partial pooling).
#
# $$
# \mathrm{cases}_Y^Z \sim \mathrm{Poisson}(N_Y^Z), \qquad
# \log{N_Y^Z} = \alpha^Z + \beta^Z (Y-2010) + \log{P_Y^Z}
# $$
#
# $$
# \alpha^Z = \alpha + a^Z, \quad a^Z \sim \mathcal{N}(0, \tau_\alpha), \qquad
# \beta^Z = \beta + b^Z, \quad b^Z \sim \mathcal{N}(0, \tau_\beta)
# $$
#
# - $\alpha$, $\beta$: national log incidence rate per person in 2010 and national log growth factor (same meaning as in M0.1)
# - $a^Z$, $b^Z$: county deviations from the national values
# - $\tau_\alpha$, $\tau_\beta$: how much counties differ in their 2010 rate and in their growth
# - $\log{P_Y^Z}$: offset (known population)
#
# Bambi models $a^Z$ and $b^Z$ as independent (no correlation parameter) and samples them in the non-centred form $a^Z = \tau_\alpha z^Z$, $z^Z \sim \mathcal{N}(0, 1)$.
#
# Bambi formula: `cases ~ year_since_reference + (1 + year_since_reference | area_short) + offset(log(population))`

# %% [markdown]
# # Priors
#
# National parameters: the same priors as in M0.1, so that the models differ only in their structure.
# - $\alpha \sim \mathcal{N}(\log{10^{-5}}, 1.5)$: ECDC 2022 report, EU incidence 2018-2022 between 0.0 and 25.4 per 100,000; $\pm 2\mathrm{SD}$ covers 0.05-20 per 100,000.
# - $\beta \sim \mathcal{N}(\log{1.05}, 0.07)$: growth centred at +5% per year, $\pm 2\mathrm{SD}$ covers about -10% to +20% per year.
#
# County spreads:
# - $\tau_\alpha \sim \mathrm{HalfNormal}(1)$: counties can differ a lot in their rate; a county two spreads above the national value at $\tau_\alpha = 2$ has $e^4 \approx 55$ times the national rate. Across EU countries, rates differ by a factor of about 20 (Lithuania 13.4 vs EU 0.81 per 100,000 in 2022).
# - $\tau_\beta \sim \mathrm{HalfNormal}(0.07)$: county growth rates are expected to differ by a few percent per year (typically about 5-7%, up to about 15% in the tail); this is the same scale as the uncertainty in the national growth rate, and the same prior as in M2.
#
# A first version with $\tau_\alpha \sim \mathrm{HalfNormal}(2)$ and $\tau_\beta \sim \mathrm{HalfNormal}(0.1)$ produced impossible prior predictive counts (over a million cases in one county-year), because effects multiply on the log scale and the year term reaches $\pm 15$.

# %%
import bambi as bmb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

priors_m1 = {
    "Intercept": bmb.Prior("Normal", mu=np.log(1e-5), sigma=1.5),
    "year_since_reference": bmb.Prior("Normal", mu=np.log(1.05), sigma=0.07),
    "1|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
    "year_since_reference|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.07)),
}

model_m1 = bmb.Model(
    "cases ~ year_since_reference + (1 + year_since_reference | area_short) + offset(log(population))",
    tbe,
    family="poisson",
    priors=priors_m1,
)

print(model_m1)

model_m1.build()

# %% [markdown]
# ## Prior predictive check

# %%
prior_draws_m1 = model_m1.prior_predictive(draws=6000, random_seed=42)
prior_cases_m1 = prior_draws_m1["prior_predictive"]["cases"]

prior_summary_m1 = pd.DataFrame({
    "total_cases": prior_cases_m1.sum("__obs__").values.ravel(),
    "max_county_year": prior_cases_m1.max("__obs__").values.ravel(),
    "share_zeros": (prior_cases_m1 == 0).mean("__obs__").values.ravel(),
})
observed_summary = pd.Series({
    "total_cases": tbe["cases"].sum(),
    "max_county_year": tbe["cases"].max(),
    "share_zeros": (tbe["cases"] == 0).mean(),
}, name="observed")

pd.concat([prior_summary_m1.quantile([0.05, 0.5, 0.95]), observed_summary.to_frame().T])

# %%
national_prior_m1 = (pd.DataFrame(prior_cases_m1.values[0].T, index=tbe["year"].values)
                     .groupby(level=0).sum())

n_to_draw = 50

_, ax = plt.subplots()

quantiles = national_prior_m1.quantile([0.025, 0.5, 0.975], axis=1)

ax.fill_between(national_prior_m1.index, quantiles.loc[0.025], quantiles.loc[0.975],
                color="blue", alpha=0.2)
for i in range(n_to_draw):
    ax.plot(national_prior_m1.index, national_prior_m1[i], color="blue", alpha=0.1)
ax.plot(national_prior_m1.index, quantiles.loc[0.5], color="blue")
ax.set_yscale("log")
ax.set_xlabel("Year")
ax.set_ylabel("Cases for the whole country")
# %% [markdown]
# ## Model fitting
# %% [markdown]
# With the default `target_accept=0.8`, sampling gave 4 divergences. Bambi samples the county effects in non-centred form, which suits counties with little data but creates difficult posterior geometry for counties with a lot of data (e.g. Åland). We therefore use `target_accept=0.95` (smaller steps). With 1000 draws per chain, R-hat was still slightly above 1.01 for the national intercept and the intercepts of high-count counties, which mix slowly; we therefore use 2000 draws per chain.
# %%
import arviz

idata_m1 = model_m1.fit(draws=2000, tune=1000, chains=4, cores=1, random_seed=42, target_accept=0.95, omit_offsets=False)
print(arviz.summary(idata_m1, var_names=["Intercept", "year_since_reference",
                                          "1|area_short_sigma", "year_since_reference|area_short_sigma"]))

int(idata_m1["sample_stats"]["diverging"].sum())
# %%
summary_m1 = arviz.summary(idata_m1)
pd.Series({
    "divergences": int(idata_m1["sample_stats"]["diverging"].sum()),
    "max_r_hat": summary_m1["r_hat"].astype(float).max(),
    "min_ess_bulk": summary_m1["ess_bulk"].astype(float).min(),
    "min_ess_tail": summary_m1["ess_tail"].astype(float).min(),
})
# %% [markdown]
# ## Posterior estimates
# %%
posterior = idata_m1["posterior"]
alpha_draws = posterior["Intercept"].values.ravel()
beta_draws = posterior["year_since_reference"].values.ravel()
national_m1 = pd.DataFrame({
    "incidence_2010_per_100k": np.exp(alpha_draws) * 1e5,
    "growth_percent_per_year": (np.exp(beta_draws) - 1) * 100,
}).quantile([0.025, 0.5, 0.975]).T
national_m1
# %%
county_alpha = posterior["Intercept"] + posterior["1|area_short"]
county_beta = posterior["year_since_reference"] + posterior["year_since_reference|area_short"]
county_incidence_2010 = (np.exp(county_alpha) * 1e5).quantile([0.025, 0.5, 0.975], dim=("chain", "draw"))
county_growth = ((np.exp(county_beta) - 1) * 100).quantile([0.025, 0.5, 0.975], dim=("chain", "draw"))
county_m1 = pd.DataFrame({
    "incidence_2010_median": county_incidence_2010.sel(quantile=0.5).values,
    "incidence_2010_lower": county_incidence_2010.sel(quantile=0.025).values,
    "incidence_2010_upper": county_incidence_2010.sel(quantile=0.975).values,
    "growth_median": county_growth.sel(quantile=0.5).values,
    "growth_lower": county_growth.sel(quantile=0.025).values,
    "growth_upper": county_growth.sel(quantile=0.975).values,
}, index=county_alpha["area_short__factor_dim"].values)
county_m1.sort_values("growth_median", ascending=False).round(2)
# %% [markdown]
# ## Posterior predictive check
# %%
model_m1.predict(idata_m1, kind="response", data=tbe, inplace=True)
post_cases_m1 = idata_m1["posterior_predictive"]["cases"]
posterior_samples_m1 = post_cases_m1.values.reshape(-1, len(tbe))

arviz.plot_ppc_rootogram(idata_m1)
plt.gcf().savefig("../data/m1_ppc_rootogram.png", dpi=180, bbox_inches="tight")
# %%
observed_cases = tbe["cases"].to_numpy()
observed_zero_count = int((observed_cases == 0).sum())
replicated_zero_count_m1 = (posterior_samples_m1 == 0).sum(axis=1)
zero_interval_m1 = np.quantile(replicated_zero_count_m1, [0.025, 0.5, 0.975])
print(f"Observed zero region-years: {observed_zero_count} / {len(tbe)}")
print(f"Replicated zero region-years (95% interval; median): {zero_interval_m1[0]:.0f}--{zero_interval_m1[2]:.0f}; {zero_interval_m1[1]:.0f}")

count_bins = [0, 1, 2, 3, 5, 10, 20, np.inf]
count_labels = ["0", "1", "2", "3-4", "5-9", "10-19", "20+"]
observed_frequency = np.histogram(observed_cases, bins=count_bins)[0]
replicated_frequency_m1 = np.stack([np.histogram(rep, bins=count_bins)[0] for rep in posterior_samples_m1])
frequency_interval_m1 = np.quantile(replicated_frequency_m1, [0.025, 0.5, 0.975], axis=0)
count_frequency_m1 = pd.DataFrame({
    "observed": observed_frequency,
    "replicated_lower": frequency_interval_m1[0],
    "replicated_median": frequency_interval_m1[1],
    "replicated_upper": frequency_interval_m1[2],
}, index=count_labels)
count_frequency_m1
# %%
national_posterior_m1 = pd.DataFrame(posterior_samples_m1.T, index=tbe["year"].values).groupby(level=0).sum()
observed_by_year = tbe.groupby("year")["cases"].sum()
quantiles = national_posterior_m1.quantile([0.025, 0.5, 0.975], axis=1)
annual_m1 = pd.DataFrame({"observed": observed_by_year, "lower": quantiles.loc[0.025],
                          "median": quantiles.loc[0.5], "upper": quantiles.loc[0.975]})
annual_m1["covered"] = annual_m1["observed"].between(annual_m1["lower"], annual_m1["upper"])
print(f"Years covered by 95% predictive interval: {annual_m1['covered'].sum()} / {len(annual_m1)}")

_, ax = plt.subplots()
ax.fill_between(national_posterior_m1.index, quantiles.loc[0.025], quantiles.loc[0.975], color="blue", alpha=0.2)
ax.plot(national_posterior_m1.index, quantiles.loc[0.5], color="blue", label="Posterior median")
ax.plot(observed_by_year.index, observed_by_year.values, color="black", label="Observed")
ax.set_yscale("log")
ax.set_xlabel("Year")
ax.set_ylabel("Cases for the whole country")
ax.grid()
ax.legend()
plt.gcf().savefig("../data/m1_ppc_annual_totals.png", dpi=180, bbox_inches="tight")
annual_m1
# %%
posterior_by_county_m1 = pd.DataFrame(posterior_samples_m1.T, index=tbe["area_short"].values).groupby(level=0).sum()
observed_by_county = tbe.groupby("area_short")["cases"].sum()
county_quantiles_m1 = posterior_by_county_m1.quantile([0.025, 0.5, 0.975], axis=1)
regional_m1 = pd.DataFrame({"observed": observed_by_county, "lower": county_quantiles_m1.loc[0.025],
                            "median": county_quantiles_m1.loc[0.5], "upper": county_quantiles_m1.loc[0.975]})
regional_m1["covered"] = regional_m1["observed"].between(regional_m1["lower"], regional_m1["upper"])
print(f"Regions covered by 95% predictive interval: {regional_m1['covered'].sum()} / {len(regional_m1)}")

replicated_max_m1 = posterior_samples_m1.max(axis=1)
max_interval_m1 = np.quantile(replicated_max_m1, [0.025, 0.5, 0.975])
print(f"Observed maximum region-year count: {int(observed_cases.max())}; replicated 95%: {max_interval_m1[0]:.0f}--{max_interval_m1[2]:.0f} (median {max_interval_m1[1]:.0f})")

x = np.arange(len(county_quantiles_m1.columns))
_, ax = plt.subplots(figsize=(10, 5))
ax.errorbar(x, county_quantiles_m1.loc[0.5],
            yerr=[county_quantiles_m1.loc[0.5] - county_quantiles_m1.loc[0.025],
                  county_quantiles_m1.loc[0.975] - county_quantiles_m1.loc[0.5]],
            fmt="o", color="blue", label="Model, 95% interval")
ax.plot(x, observed_by_county[county_quantiles_m1.columns], "rx", markersize=8, zorder=3, label="Observed")
ax.set_xticks(x, county_quantiles_m1.columns, rotation=90)
ax.set_ylabel("Cases across observed years")
ax.legend()
plt.gcf().savefig("../data/m1_ppc_regional_totals.png", dpi=180, bbox_inches="tight")
regional_m1.sort_values("observed", ascending=False)
# %% [markdown]
# ## LOO cross-validation
# %%
model_m1.compute_log_likelihood(idata_m1)
loo_m1 = arviz.loo(idata_m1, pointwise=True)
loo_m1
# %%
tbe["elpd_loo_m1"] = loo_m1.elpd_i.values
tbe["pareto_k_m1"] = loo_m1.pareto_k.values
tbe.sort_values("pareto_k_m1", ascending=False)[["area_short", "year", "cases", "pareto_k_m1", "elpd_loo_m1"]].head(10)
# %%
tbe.groupby("area_short")["elpd_loo_m1"].sum().sort_values()
# %% [markdown]
# ## Prior sensitivity
#
# Power-scaling sensitivity analysis (`arviz.psense_summary`) for the top-level priors: the national intercept and trend, and the two county-level standard deviations. The standard-normal county offsets define the hierarchical population distribution and are part of the model structure, so they are not power-scaled.
# %%
import pymc

top_level = ["Intercept", "year_since_reference", "1|area_short_sigma", "year_since_reference|area_short_sigma"]

with model_m1.backend.model:
    pymc.compute_log_prior(idata_m1)

arviz.psense_summary(idata_m1, var_names=top_level, prior_var_names=top_level)
# %% [markdown]
# ### Refits with alternative priors
#
# Each alternative changes one group of priors while the rest stay at the baseline. (a) The national trend prior is centred at 0% growth and twice as wide, Normal(0, 0.14). (b) Both county-level standard deviation priors are twice as wide: HalfNormal(2) for intercepts and HalfNormal(0.14) for slopes. Sampler settings are the same as the baseline fit.
# %%
formula_m1 = "cases ~ year_since_reference + (1 + year_since_reference | area_short) + offset(log(population))"

alternative_priors_m1 = {
    "Trend wider, centered at 0%": {**priors_m1, "year_since_reference": bmb.Prior("Normal", mu=0.0, sigma=0.14)},
    "Regional SDs wider": {
        **priors_m1,
        "1|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=2.0)),
        "year_since_reference|area_short": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.14)),
    },
}

fits_m1 = {"Baseline": idata_m1}
for label, fit_priors in alternative_priors_m1.items():
    sensitivity_model = bmb.Model(formula_m1, tbe, family="poisson", priors=fit_priors)
    fits_m1[label] = sensitivity_model.fit(draws=2000, tune=1000, chains=4, cores=1, random_seed=42, target_accept=0.95)
# %%
def interval_summary(idata):
    posterior = idata.posterior
    quantities = {
        "Incidence 2010 per 100k": np.exp(posterior["Intercept"]) * 1e5,
        "Annual growth %": (np.exp(posterior["year_since_reference"]) - 1) * 100,
        "Regional intercept SD": posterior["1|area_short_sigma"],
        "Regional slope SD": posterior["year_since_reference|area_short_sigma"],
    }
    return {
        name: f"{values.median().item():.3g} [{values.quantile(0.025).item():.3g}, {values.quantile(0.975).item():.3g}]"
        for name, values in quantities.items()
    }

comparison_m1 = pd.DataFrame({label: interval_summary(fit) for label, fit in fits_m1.items()}).T
comparison_m1
# %%
diagnostics_m1 = {}
for label, fit in fits_m1.items():
    fit_summary = arviz.summary(fit)
    diagnostics_m1[label] = {
        "divergences": int(fit.sample_stats["diverging"].sum()),
        "max_r_hat": fit_summary["r_hat"].astype(float).max(),
        "min_ess_bulk": fit_summary["ess_bulk"].astype(float).min(),
        "min_ess_tail": fit_summary["ess_tail"].astype(float).min(),
    }

pd.DataFrame(diagnostics_m1).T
# %% [markdown]
# ## 2026 held-out check
#
# The 2026 counts were not used for fitting. We draw from the posterior predictive distribution for the 23 county-years of 2026 (year index 16, population as of 31 Dec 2025) and compare the observed counts with it, nationally and per county. The upper-tail probability $P(\tilde{y} \geq y_{\mathrm{obs}})$ measures how surprising the observed count is under M1.
# %%
tbe_all = model_setup.load_data(include_2026=True)
tbe_2026 = tbe_all[tbe_all["year"] == 2026].reset_index(drop=True)
prediction_2026_m1 = model_m1.predict(idata_m1, kind="response", data=tbe_2026, inplace=False, random_seed=42)
samples_2026_m1 = prediction_2026_m1["posterior_predictive"]["cases"].values.reshape(-1, len(tbe_2026))
# %%
national_2026_m1 = samples_2026_m1.sum(axis=1)
observed_2026 = int(tbe_2026["cases"].sum())
national_interval_2026_m1 = np.quantile(national_2026_m1, [0.025, 0.5, 0.975])
print(f"Observed 2026 total: {observed_2026}")
print(f"M1 predictive 95% interval (median): {national_interval_2026_m1[0]:.0f}--{national_interval_2026_m1[2]:.0f} ({national_interval_2026_m1[1]:.0f})")
print(f"P(predicted >= observed): {(national_2026_m1 >= observed_2026).mean():.3f}")
# %%
county_quantiles_2026_m1 = np.quantile(samples_2026_m1, [0.025, 0.5, 0.975], axis=0)
county_2026_m1 = pd.DataFrame({
    "observed": tbe_2026["cases"].to_numpy(),
    "lower": county_quantiles_2026_m1[0],
    "median": county_quantiles_2026_m1[1],
    "upper": county_quantiles_2026_m1[2],
    "p_at_least_observed": (samples_2026_m1 >= tbe_2026["cases"].to_numpy()).mean(axis=0),
}, index=tbe_2026["area_short"])
county_2026_m1["covered"] = county_2026_m1["observed"].between(county_2026_m1["lower"], county_2026_m1["upper"])
print(f"Regions covered in 2026: {county_2026_m1['covered'].sum()} / {len(county_2026_m1)}")
county_2026_m1.sort_values("observed", ascending=False).round(3)
# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(national_2026_m1, bins=60, color="lightblue", edgecolor="white")
ax.axvline(observed_2026, color="red", linewidth=2, label=f"Observed 2026: {observed_2026}")
ax.set_xlabel("Total cases in Finland, 2026")
ax.set_ylabel("Posterior predictive draws")
ax.set_title("M1: 2026 posterior predictive distribution vs observed")
ax.legend()
fig.savefig("../data/m1_2026_national.png", dpi=180, bbox_inches="tight")
# %%
