<div align="center">

# AGCRS - Global Agricultural Yield, Climate Shocks & Parametric Insurance Risk
### FAO / World Bank Panel (101 Countries, 10 Food Crops), Multi-Station Deduplication, Climate Econometrics, Conformal Intervals & Parametric Crop Insurance

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Ridge FE](https://img.shields.io/badge/Panel-Ridge%20Fixed--Effects%20%2B%20LightGBM-1B4332?style=flat-square)
![Conformal](https://img.shields.io/badge/Uncertainty-Split--Conformal%2090%25-40916C?style=flat-square)
![Econometrics](https://img.shields.io/badge/Climate-Warming%20%2B2°C%20%26%20Drought%20--20%25-991B1B?style=flat-square)
![Insurance](https://img.shields.io/badge/Actuarial-Parametric%20Crop%20Insurance-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)

<br/>

**An agronomic, econometric and actuarial study of 101 countries and 10 global and African food crops (1990-2013): integrity audit and multi-station deduplication (28,242 to 13,130 unique observations, -53.51%), strict out-of-time (2011-2013) and Leave-One-Region-Out forecasting, 90% split-conformal prediction intervals, climate stress tests (+1°C, +2°C, -20% drought) and parametric crop insurance pricing with basis-risk decomposition.**  
From a dataset that silently duplicates rows up to 22 times to premiums an African risk pool could price.

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>13,130</h2><sub>unique panel rows (vs 28,242 raw, -53.5%)</sub></td>
<td align="center"><h2>0.9658</h2><sub>OOT R² 2011-2013 (Ridge fixed effects)</sub></td>
<td align="center"><h2>16,315</h2><sub>OOT RMSE (hg/ha), MAPE 15.02%</sub></td>
<td align="center"><h2>89.77%</h2><sub>adaptive split-conformal coverage (target 90%)</sub></td>
<td align="center"><h2>-7.39%</h2><sub>-20% drought shock on maize (95% CI significant)</sub></td>
<td align="center"><h2>3.83%</h2><sub>pure premium Sub-Saharan Africa (loss frequency 11.43%)</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Overview & Food-Security Problem](#overview--food-security-problem)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Integrity Audit & Panel Deduplication](#integrity-audit--panel-deduplication)
6. [Variable Dictionary & Hyperparameters](#variable-dictionary--hyperparameters)
7. [Methodology & Mathematical Formulation](#methodology--mathematical-formulation)
8. [Out-of-Time & LORO Forecasting Benchmark](#out-of-time--loro-forecasting-benchmark)
9. [Split-Conformal Prediction Intervals](#split-conformal-prediction-intervals)
10. [Climate Sensitivity Econometrics](#climate-sensitivity-econometrics)
11. [Parametric Crop Insurance Pricing](#parametric-crop-insurance-pricing)
12. [Visual Evidence](#visual-evidence)
13. [Interactive Dashboard & Notebook](#interactive-dashboard--notebook)
14. [Quickstart & Reproduction](#quickstart--reproduction)
15. [Project Structure](#project-structure)
16. [Scientific Conclusion & Limitations](#scientific-conclusion--limitations)
17. [Roadmap](#roadmap)
18. [FAQ](#faq)
19. [Author](#author)

---

## Overview & Food-Security Problem

Classic predictive analyses of the global crop-yield file (`yield_df.csv`, FAOSTAT x World Bank) suffer from three methodological biases that rule out operational use in food security and agricultural insurance:

| Challenge | Naive Approach | How AGCRS Handles It |
|---|---|---|
| **Multi-station join inflation (+115% phantom rows)** | Use all 28,242 rows; countries with several weather stations are duplicated up to 22 times (India 22x, Brazil 11x, Pakistan 9x, Mexico 8x) with identical yields, so a random split leaks the target | Deduplicate to one row per `(Area, Item, Year)` by averaging station temperatures |
| **Static rainfall and a missing year** | Treat `average_rain_fall_mm_per_year` as a yearly driver | Audit shows it is constant per country (0/101 vary); `avg_temp` varies (101/101); 2003 is missing, handled by `years_since_prev_obs` |
| **Random or in-sample validation** | Shuffle years and countries | Chronological split (train 1990-2008, calibration 2009-2010, test 2011-2013) + Leave-One-Region-Out |
| **No uncertainty, no basis risk** | Point forecasts smooth extreme shocks | 90% split-conformal intervals + parametric insurance with false-negative / false-positive basis risk |

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Panel Loader & Dedup Audit** | Group by `(Area, Item, Year)`, check that yield, rain and pesticides never vary inside a group | 15,112 redundant rows removed, target identity proven |
| **Region Taxonomy** | Deterministic map of 101 countries to 6 FAO macro-regions (26 in Sub-Saharan Africa) | Enables LORO and regional insurance pools |
| **Past-Only Feature Builder** | Lags, 3-year rolling mean and volatility with `shift(1)`, 5-year local reference, anomalies vs 1990-2008 means | No future yield or test-period statistics |
| **Panel Model Benchmark** | Ridge fixed effects (alpha chosen on 2009-2010), LightGBM, HistGB; OOT + LORO | Ridge FE wins in time and across regions |
| **Conformal Intervals** | Standard and adaptive (scaled by past volatility) split-conformal | 33.7% narrower median width, coverage fixed per crop |
| **Climate Econometrics** | Semi-log quadratic temperature model per crop, regional FE, 150 country-block bootstraps, within-country FE check | +1°C / +2°C / -20% drought elasticities with CI |
| **Parametric Insurance Simulator** | Pure premium on 1990-2010, trigger at 80% of local reference, 15% loading, loss ratios and basis risk | Prices per region and crop |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `scikit-learn` (`Ridge`, `HistGradientBoostingRegressor`), `lightgbm` |
| **Econometrics** | `statsmodels`, `scipy`, country-block bootstrap |
| **Explainability** | `shap` (TreeSHAP) |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `nbformat` |
| **Testing** | `pytest` (11 tests: deduplication, temporal leakage, conformal coverage, insurance, `ELMAS.md` AST audit) |

---

## System Architecture

### End-to-End Pipeline

```mermaid
flowchart LR
    A["data/raw/yield_df.csv<br/>28,242 x 8"] --> B["panel_loader.py<br/>audit + dedup to 13,130"]
    B --> C["region_taxonomy.py<br/>6 FAO macro-regions"]
    C --> D["temporal_feature_builder.py<br/>past-only lags, train-only anomalies"]
    D --> E["panel_splitter.py<br/>1990-2008 / 2009-10 / 2011-13 + LORO"]
    E --> F["panel_models.py<br/>Ridge FE, LightGBM, HistGB"]
    E --> G["climate_econometrics.py<br/>semi-log quadratic FE"]
    F --> H["conformal_intervals.py<br/>standard vs adaptive"]
    F --> I["parametric_insurance.py<br/>premium, loss ratio, basis risk"]
    F --> J["shap_drivers.py"]
    G --> K["images/ (4 PNG)<br/>dashboard.html, results.json"]
    H --> K
    I --> K
    J --> K

    style A fill:#EEF2FF,stroke:#6366F1,color:#1e1b4b
    style B fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style F fill:#ECFDF5,stroke:#10B981,color:#064e3b
    style K fill:#FDF2F8,stroke:#EC4899,color:#831843
```

### Chronological Split & Conformal Sequence

```mermaid
sequenceDiagram
    autonumber
    participant T as Train 1990-2008 (10,193)
    participant C as Calibration 2009-2010 (1,167)
    participant M as Ridge FE / LightGBM / HistGB
    participant Q as Conformal Quantile
    participant O as Test 2011-2013 (1,770)
    T->>T: Anomaly baselines computed on 1990-2008 only
    T->>M: Fit each model (Ridge alpha grid)
    M->>C: Predict 2009-2010, select model and alpha by RMSE
    C->>Q: Absolute residuals (scaled by past volatility for adaptive)
    Q-->>O: 90% intervals around 2011-2013 forecasts
    O-->>O: RMSE, MAPE, R², coverage per crop
```

---

## Integrity Audit & Panel Deduplication

[`src/ingestion/panel_loader.py`](src/ingestion/panel_loader.py) audits and cleans `data/raw/yield_df.csv` before any feature engineering:

| Check | Result |
|---|---:|
| Raw rows x columns | 28,242 x 8 |
| Unique `(Area, Item, Year)` observations | **13,130** |
| Redundant rows removed | 15,112 (-53.51%) |
| Groups varying in `hg/ha_yield`, rainfall or pesticides | **0** |
| Groups varying only in `avg_temp` | 3,690 |
| Exact duplicate rows | 2,310 |
| Countries / FAO macro-regions | 101 / 6 (26 Sub-Saharan) |
| Countries with time-varying rainfall | 0 / 101 |
| Missing year | 2003 |

**Crops**: `Maize`, `Cassava`, `Sorghum`, `Yams`, `Rice, paddy`, `Plantains and others`, `Wheat`, `Potatoes`, `Sweet potatoes`, `Soybeans`.

**Chronological split**: train 1990-2008 (10,193 obs.), conformal calibration 2009-2010 (1,167), out-of-time test 2011-2013 (1,770).

---

## Variable Dictionary & Hyperparameters

| Group | Variables |
|---|---|
| **Target** | `hg/ha_yield` (hectograms per hectare) |
| **Yield history (past only)** | `yield_lag_1`, `yield_lag_2`, `yield_roll3_mean`, `yield_roll3_std`, `yield_trend_pct`, `years_since_prev_obs` |
| **Temperature** | `avg_temp`, `temp_sq`, `temp_anomaly_c` (vs country mean 1990-2008) |
| **Rainfall** | `rainfall_mm`, `log_rainfall`, `rain_anomaly_pct` |
| **Interactions** | `temp_x_log_rain`, `hydrothermal_index` |
| **Inputs** | `pesticide_intensity_log`, `pesticide_anomaly_pct` |
| **Panel keys** | `year_centered`, `Area`, `Item`, `Region` |

| Model | Hyperparameters |
|---|---|
| **Ridge fixed effects** | `alpha` in {0.1, 1, 10, 50, 200}, selected on 2009-2010: `alpha = 50` |
| **LightGBM** | `n_estimators = 450`, `learning_rate = 0.04`, `num_leaves = 31`, `colsample_bytree = 0.85` |
| **HistGradientBoosting** | `max_iter = 350`, `learning_rate = 0.05`, `l2_regularization = 1.0` |
| **Bootstrap** | 150 country-block replicates, `seed = 42` |
| **Insurance** | Trigger yield below 80% of local 5-year reference, 15% loading |

---

## Methodology & Mathematical Formulation

### 1. Split-Conformal Intervals

Standard (homoscedastic) and adaptive (scaled by past volatility $\sigma_i$ = `yield_roll3_std`):

$$\hat{C}_{\text{std}}(x) = \hat{y} \pm q_{0.9}\left(|y - \hat{y}|\right), \qquad \hat{C}_{\text{adapt}}(x) = \hat{y} \pm \sigma_i \cdot q_{0.9}\left(\frac{|y - \hat{y}|}{\sigma}\right)$$

with quantiles taken on the 2009-2010 calibration residuals.

### 2. Semi-Log Quadratic Climate Model (per crop)

With centered temperature $\tilde{T} = T - \bar{T}$ and centered log rainfall $\tilde{R} = \log(1 + R) - \overline{\log(1+R)}$:

$$\log Y_{it} = \alpha_{r(i)} + \beta_1 \tilde{T}_{it} + \beta_2 \tilde{T}_{it}^2 + \gamma_1 \tilde{R}_i + \gamma_2 \tilde{R}_i^2 + \eta\, \tilde{T}_{it}\tilde{R}_i + \delta \log(1 + P_{it}) + \lambda t + \varepsilon_{it}$$

with regional fixed effects $\alpha_{r}$. Shocks are counterfactual predictions on the crop's own rows: temperature $+1$ or $+2$°C, or rainfall multiplied by 0.8 for the -20% drought. The percentage change in mean predicted yield is reported, with 95% CIs from 150 country-block bootstrap replicates. A within-country model with `Country x Crop` fixed effects (Within-FE R² 0.9218) cross-checks the warming effects.

### 3. Parametric Insurance

For policy $i$ with local reference yield $\bar{Y}_i$ (5-year rolling mean, as in ARC / USDA APH contracts):

$$\text{Trigger}_i = \mathbb{1}\left[\hat{Y}_i < 0.8\,\bar{Y}_i\right], \qquad \text{Loss}_i = \mathbb{1}\left[Y_i < 0.8\,\bar{Y}_i\right]$$

$$\text{FN basis risk} = P(\text{Loss} = 1, \text{Trigger} = 0), \qquad \text{FP basis risk} = P(\text{Loss} = 0, \text{Trigger} = 1)$$

Pure premium is the historical payout rate on 1990-2010, commercial premium adds a 15% loading.

---

## Out-of-Time & LORO Forecasting Benchmark

| Model | Cal RMSE (2009-10) | Test RMSE (2011-13) | Test MAE | Test MAPE | Test R² | LORO Mean R² | LORO Mean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ridge fixed effects (alpha = 50)** *(selected)* | **13,960.8** | **16,314.7** | **7,722.8** | 15.02% | **0.9658** | **0.9536** | **17,429.8** |
| HistGradientBoosting | 14,431.3 | 16,895.2 | 7,980.4 | 14.76% | 0.9633 | 0.9509 | 17,918.8 |
| LightGBM | 14,450.3 | 17,009.7 | 8,143.9 | **14.68%** | 0.9628 | 0.9518 | 17,789.4 |

On a `Country x Crop` panel with strong persistence, regularized Ridge fixed effects beat boosted trees in out-of-time RMSE and in cross-region transfer (LORO R² 0.9536, including **0.9256** zero-shot on the 26 Sub-Saharan countries).

---

## Split-Conformal Prediction Intervals

2011-2013:

| Method | Nominal | Empirical Coverage | Median Width (hg/ha) | Mean Width (hg/ha) | Cassava | Maize | Potatoes | Sorghum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard split-conformal | 90.00% | 90.56% | 37,656.5 | 36,128.2 | 76.42% | 96.36% | 73.94% | 96.94% |
| **Adaptive split-conformal** | 90.00% | **89.77%** | **24,958.8** | 43,118.1 | **90.24%** | **89.45%** | **92.96%** | 84.69% |

Adaptive scaling cuts the median width by **33.7%** and fixes the under-coverage of high-yield crops (Potatoes 73.94% to 92.96%, Cassava 76.42% to 90.24%).

---

## Climate Sensitivity Econometrics

Fitted on 1990-2008 (test log-R² 0.7602):

| Crop | Mean Temp. | +1°C | +2°C | -20% Drought (95% CI) | Within-Country FE +2°C |
|---|---:|---:|---:|---:|---:|
| **Sorghum** *(African)* | 20.6°C | -2.29% | **-4.82%** | **-6.29%** [-12.2%, -0.0%] | **-15.65%** |
| **Maize** *(African)* | 19.2°C | -0.77% | -1.22% | **-7.39%** [-12.3%, -2.1%] | **-11.26%** |
| **Wheat** | 16.4°C | -2.45% | **-4.75%** | -4.54% [-9.2%, +0.9%] | -3.84% |
| **Potatoes** | 17.8°C | -0.97% | -1.93% | -0.96% [-4.3%, +3.2%] | +9.70% |
| **Rice, paddy** *(African / tropical)* | 20.7°C | +0.04% | +0.17% | -1.75% [-5.9%, +1.5%] | -2.70% |
| **Cassava** *(African)* | 24.2°C | +4.87% | +10.22% | -0.26% [-10.6%, +11.5%] | +48.83% |
| **Yams** *(African)* | 24.2°C | +11.13% | +27.31% | **-6.15%** [-14.3%, +4.7%] | +88.21% |

Cereals (maize, sorghum, wheat) take a double heat and water penalty; the -20% drought effect is significant for maize (-7.39%) and sorghum (-6.29%). Heat-loving tropical tubers (cassava, yams) look heat-resilient but yams remain exposed to drought (-6.15%).

---

## Parametric Crop Insurance Pricing

2011-2013, trigger below 80% of local reference, 15% loading:

| Segment / Portfolio | Policies | Actual Loss Frequency (<80%) | Parametric Trigger Rate | Pure Premium (1990-2010) | Parametric Loss Ratio | FN Basis Risk (unpaid) | FP Basis Risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Global portfolio (101 countries)** | 1,770 | 7.40% | 3.45% | **2.20%** (commercial 2.53%) | 0.345 (actual 0.557) | **5.99%** | 2.03% |
| **Sub-Saharan Africa (26 countries)** | 551 | **11.43%** | 9.26% | **3.83%** | **0.595** | **7.80%** | 5.63% |
| **Sorghum** *(riskiest crop)* | 196 | **17.86%** | 12.24% | **3.87%** | **0.869** | 13.78% | 8.16% |
| Cassava | 123 | 10.57% | 4.07% | 1.48% | 0.129 | 6.50% | 0.00% |
| Maize | 275 | 7.64% | 1.45% | 2.72% | 0.266 | 6.55% | 0.36% |

The index triggers less often than real losses occur: most basis risk is on the false-negative side (farmers with a real loss who are not paid), highest for sorghum.

---

## Visual Evidence

<table align="center">
<tr>
<td align="center" width="50%">
<img src="images/agcrs_temporal_benchmark_conformal.png" alt="Benchmark and conformal" /><br/>
<sub><b>OOT / LORO benchmark & 90% conformal intervals.</b> Ridge FE leads (R² 0.9658); adaptive split-conformal stabilizes coverage per crop (89.77%).</sub>
</td>
<td align="center" width="50%">
<img src="images/agcrs_climate_shock_stress_test.png" alt="Climate stress test" /><br/>
<sub><b>Climate stress tests & thermal response curves.</b> +2°C and -20% drought elasticities per crop, non-linear semi-log quadratic curves.</sub>
</td>
</tr>
<tr>
<td align="center" width="50%">
<img src="images/agcrs_shap_yield_drivers.png" alt="SHAP and panel audit" /><br/>
<sub><b>TreeSHAP drivers & multi-station audit.</b> Lags dominate (46.5% + 33.9%), followed by thermal and water anomalies; duplication up to 22x (India).</sub>
</td>
<td align="center" width="50%">
<img src="images/agcrs_parametric_insurance_risk.png" alt="Parametric insurance" /><br/>
<sub><b>Parametric insurance & basis-risk frontier.</b> Sub-Saharan Africa over-exposed (11.43% loss frequency, 3.83% pure premium); premium vs FN basis risk across triggers (75% to 90%).</sub>
</td>
</tr>
</table>

---

## Interactive Dashboard & Notebook

- **Standalone Plotly dashboard**: [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Full results**: [`artifacts/results.json`](artifacts/results.json)
- **Study notebook**: [`notebooks/agcrs_agricultural_climate_study.ipynb`](notebooks/agcrs_agricultural_climate_study.ipynb)

---

## Quickstart & Reproduction

### 1. Get the data
Download the [Crop Yield Prediction Dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) (FAOSTAT x World Bank) and place `yield_df.csv` in `data/raw/`.

### 2. Install dependencies
```powershell
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt
```

### 3. Fast smoke run
```powershell
.\run.ps1 --fast-smoke
```

### 4. Full study
```powershell
.\run.ps1
```

### 5. Run the test suite
```powershell
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

---

## Project Structure

```text
AGCRS/
├── artifacts/
│   ├── dashboard.html                    # Plotly HTML dashboard
│   └── results.json                      # Full metrics export
├── data/
│   └── raw/                              # yield_df.csv + source tables (git-ignored)
├── images/
│   ├── agcrs_climate_shock_stress_test.png
│   ├── agcrs_parametric_insurance_risk.png
│   ├── agcrs_shap_yield_drivers.png
│   └── agcrs_temporal_benchmark_conformal.png
├── notebooks/
│   └── agcrs_agricultural_climate_study.ipynb
├── src/
│   ├── core/
│   │   ├── config.py                     # Frozen configs (splits, models, insurance)
│   │   ├── contracts.py                  # Typed domain contracts
│   │   └── region_taxonomy.py            # 101 countries to 6 FAO regions
│   ├── ingestion/
│   │   └── panel_loader.py               # Audit + multi-station deduplication
│   ├── features/
│   │   ├── panel_splitter.py             # Chronological split + LORO
│   │   └── temporal_feature_builder.py   # Past-only lags, train-only anomalies
│   ├── modeling/
│   │   ├── climate_econometrics.py       # Semi-log quadratic FE, bootstrap
│   │   └── panel_models.py               # Ridge FE, LightGBM, HistGB
│   ├── evaluation/
│   │   ├── conformal_intervals.py        # Standard vs adaptive
│   │   ├── parametric_insurance.py       # Premiums, loss ratios, basis risk
│   │   ├── regression_metrics.py
│   │   └── shap_drivers.py
│   └── visualization/
│       ├── agronomy_dashboard.py
│       ├── agronomy_plots.py
│       └── results_exporter.py
├── tests/
│   ├── test_conformal_and_insurance.py
│   ├── test_elmas_compliance.py
│   └── test_panel_dedup_and_leakage.py
├── ELMAS.md                              # ElmasCore development charter
├── main.py                               # Orchestrator (--fast-smoke)
├── pytest.ini
├── requirements.txt
└── run.ps1                               # One-click runner
```

---

## Scientific Conclusion & Limitations

> [!IMPORTANT]
> 1. **Half of the public dataset is duplicates.** The multi-station join repeats each `(Country, Crop, Year)` up to 22 times with identical yields. Any random split on the raw file leaks the target; deduplication removes 53.5% of rows.
> 2. **Persistence beats complexity.** Ridge fixed effects on past yields reach R² 0.966 out of time and 0.954 across regions, ahead of LightGBM and HistGB. Yield history explains most of the variance; climate explains the deviations.
> 3. **Uncertainty must scale with volatility.** Adaptive conformal intervals keep 90% coverage with a 34% narrower median width and fix the coverage of potatoes and cassava.
> 4. **African cereals are the most exposed.** A 20% drought cuts maize by 7.4% and sorghum by 6.3% (both significant). Sub-Saharan Africa carries the highest pure premium (3.83%), and sorghum the highest unpaid-loss basis risk (13.8%).

**Limitations**

- Rainfall is a single long-run national average per country, so "drought" effects are identified across countries, not from year-to-year rainfall shocks.
- National averages hide sub-national variation, which is where real parametric contracts (ARC, index insurance) operate.
- The data stops in 2013, so recent warming years are outside the sample.

---

## Roadmap

- [x] Multi-station deduplication with target-identity proof
- [x] OOT and LORO benchmark, Ridge FE selection on calibration years
- [x] Standard vs adaptive split-conformal intervals
- [x] Climate stress tests with country-block bootstrap
- [x] Parametric insurance pricing and basis risk
- [ ] Replace static rainfall with yearly gridded precipitation (CHIRPS / ERA5)
- [ ] Sub-national yields for Sub-Saharan Africa
- [ ] Conformalized quantile regression for asymmetric intervals
- [ ] Optimize the trigger level per crop on a premium vs basis-risk frontier

---

## FAQ

**Why does Ridge beat LightGBM?**  
Yields are highly persistent within each `Country x Crop` series, and the signal is mostly linear in past yields. Trees add variance without finding interactions that pay off out of time.

**How can a drought effect be estimated if rainfall never changes over time?**  
It cannot be estimated from within-country variation. The drought elasticity comes from differences between countries with different rainfall, which is why the within-country FE column reports only the temperature effect.

**What is basis risk?**  
The gap between the index and reality. A false negative is a farmer with a real loss whom the index does not pay; a false positive is a payout without a loss. Farmers mostly care about false negatives.

---

## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
