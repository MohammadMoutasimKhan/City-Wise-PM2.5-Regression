# Linear Regression (OLS) vs. Gaussian Log-Link GLM — 80/20 Chronological Split Comparison

Comparison of **OLS Linear Regression** and **Gaussian Log-Link GLM** across all four Pakistani cities using a **chronological 80/20 train/test split** (earlier 80% of unique dates for training + Z-score fitting, latest 20% for out-of-sample testing) on the exact same 12 features and `Raw_PM25` target.

---

## 1. Headline Scoreboard (80% Train & 20% Chronological Test)

| City | Total `N` (Train / Test) | Train `R²` (Lin / Log) | Test `R²` (Lin / Log) | Test RMSE (Lin / Log / Base) | Test MAE (Lin / Log / Base) | Test Neg. Preds (Lin / Log) | Winner (Train & Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Lahore** | 4,982 (3,685 / 1,297) | **63.87%** / 61.78% | **43.81%** / 37.53% | **53.84** / 56.77 / 73.42 | **40.00** / 41.80 / 57.23 | 0 / 0 *(22 on Train)* | **Linear OLS** |
| **Peshawar** | 1,111 (901 / 210) | 64.20% / **76.79%** | 22.49% / **27.62%** | 46.19 / **44.64** / 52.60 | 36.24 / **33.54** / 40.48 | **3** *(min `−65.77`)* / **0** *(52 on Train)* | **Log-Link GLM** |
| **Karachi** | 1,487 (1,258 / 229) | **52.91%** / 51.99% | **61.15%** / 56.38% | **16.18** / 17.14 / 26.41 | **12.25** / 12.65 / 21.15 | 0 / 0 | **Linear OLS** |
| **Islamabad** | 335 (248 / 87) | 79.05% / **80.26%** | 51.55% / **59.22%** | 20.11 / **18.45** / 30.51 | 16.48 / **15.16** / 26.18 | 0 / 0 *(2 on Train)* | **Log-Link GLM** |

### Key Takeaways
- **Every model beats the mean-predictor baseline** on unseen chronological test data (`Test RMSE` drops by `15%–39%` vs. `Test_Baseline_RMSE` in all 4 cities).
- **Valley/foothill cities (Peshawar, Islamabad)** favor **Log-Link GLM** both in-sample and out-of-sample (`+5.13 pp` Test `R²` in Peshawar, `+7.67 pp` Test `R²` in Islamabad).
- **Basin/coastal megacities (Lahore, Karachi)** favor **Linear OLS** (`+6.28 pp` Test `R²` in Lahore, `+4.77 pp` Test `R²` in Karachi).
- **Physical validity:** Log-Link GLM produces **0 negative PM2.5 predictions** on both Train and Test in all 4 cities, whereas Linear OLS predicts negative values on Train in Lahore (`22`), Peshawar (`52`), and Islamabad (`2`), and still produces `3` negative predictions on Peshawar's Test set (down to `−65.77 µg/m³`).

---

## 2. Comparison Files Inside `Master_folder/results/Comparison/`

| File | Contents |
| :--- | :--- |
| `01_MODEL_PERFORMANCE_SIDE_BY_SIDE.csv` | Full Train (80%) & Test (20%) scoreboard (R², RMSE, MAE, MAPE, AIC, BIC, negative preds, skew, BP heteroskedasticity, Durbin-Watson) |
| `02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv` | 80% Train Linear vs Log-Link betas, `% change per 1 SD`, significance, importance share, rank shift, and Simpson flag |
| `03_CROSS_CITY_BETA_MATRIX.csv` | Compact 12-variable cross-city matrix (80% Train betas & sign agreement) |
| `04_ONE_ON_ONE_CORR_SIDE_BY_SIDE.csv` | Univariate correlations on 80% Train across all 17 variables |
| `05_SIGN_FLIPS_AND_SUPPRESSORS.csv` | Model sign flips, Simpson's Paradox reversals, significance disagreements, and hidden drivers (80% Train) |
| `06_VIF_MULTICOLLINEARITY_SIDE_BY_SIDE.csv` | Variance Inflation Factors computed on each city's 80% Training matrix |
| `07_ERROR_BY_POLLUTION_REGIME.csv` | Out-of-sample 20% Test RMSE, MAE, bias & negative preds split by Low / Moderate / High / Severe PM2.5 |
| `08_CITY_DATA_PROFILES.csv` | Descriptive statistics, WHO exceedance rates, and driver means |
| `09_SEASONAL_BIAS_COMPARISON.csv` | Seasonal RMSE/MAE/Bias comparison across Winter, Spring, Summer/Monsoon, and Post-Monsoon/Smog |
| `10_CHRONO_80_20_SPLIT_AND_OVERFITTING.csv` | Exact Train/Test date cutoffs, baseline comparisons, and overfitting gaps |
| `11_COMPARISON_SUMMARY.md` | This summary |
