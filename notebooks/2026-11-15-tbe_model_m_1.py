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

idata_m1 = model_m1.fit(draws=2000, tune=1000, chains=4, cores=1, random_seed=42, target_accept=0.95)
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