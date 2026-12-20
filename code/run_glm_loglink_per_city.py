"""
Run Gaussian Log-Link GLM for each city using a chronological 80/20 train/test split
(earlier 80% of dates for training, latest 20% of dates for testing) and save:
  - 01_ONE_ON_ONE_CORRELATIONS.csv
  - 02_OVERALL_MODEL_METRICS.csv
  - 03_INDIVIDUAL_VARIABLE_WEIGHTS.csv

Output directory:
  Master_folder/results/Log Link Regression/<City>/

Usage:
  python run_glm_loglink_per_city.py
  python run_glm_loglink_per_city.py --city Lahore
"""

import argparse
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2

warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = os.path.dirname(CODE_DIR)
RESULTS_DIR = os.path.join(MASTER_DIR, "results", "Log Link Regression")

CITIES = ["Lahore", "Peshawar", "Karachi", "Islamabad"]
TARGET = "Raw_PM25"

MASTER_VARS = [
    "PCA_CO_NO2",       # Direct Traffic Exhaust
    "S5P_CH4",          # General Urban/Waste Emissions
    "Built_Up_850m",    # Urban Heat/Friction
    "Cropland_5000m",   # Regional Dust/Burning
    "Bare_Soil_5000m",  # Natural Dust
    "S5P_AAI",          # Aerosol Index
    "Temp_C",           # Surface Temperature
    "Shrubland_1000m",  # Low-tier vegetative filter
    "Trees_50m",        # High-tier local biological filter
    "PBLH_max_m",       # Vertical Atmospheric Lid
    "RH_mean_pct",      # Relative Humidity (Particle Swelling)
    "Wind_Speed_ms",    # Horizontal Atmospheric Sweep
]

OTHER_VARS = ["S5P_CO", "S5P_NO2", "Precipitation_mm", "S5P_SO2", "S5P_HCHO"]


def load_city_dataframe(city: str) -> pd.DataFrame:
    city_dir = os.path.join(MASTER_DIR, city)
    csv_files = sorted(glob.glob(os.path.join(city_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No sensor CSVs found in {city_dir}")

    dfs = []
    for f in csv_files:
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def eval_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    return rmse, mae, r2


def run_city_glm(city: str) -> None:
    df = load_city_dataframe(city)
    all_vars = list(dict.fromkeys([v for v in MASTER_VARS + OTHER_VARS if v in df.columns]))

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in all_vars:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df_clean = df.dropna(subset=[TARGET] + MASTER_VARS).copy()
    df_clean["date_dt"] = pd.to_datetime(df_clean["date"])
    df_clean = df_clean.sort_values(["date_dt", "Location"]).reset_index(drop=True)

    # Chronological 80/20 split by unique dates
    unique_dates = np.sort(df_clean["date_dt"].unique())
    cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
    train_df = df_clean[df_clean["date_dt"] < cutoff_date].copy()
    test_df = df_clean[df_clean["date_dt"] >= cutoff_date].copy()

    # Standardize strictly using Training mean & std (no leakage)
    valid_vars = []
    for col in all_vars:
        mu = train_df[col].mean()
        sd = train_df[col].std()
        if sd and not np.isnan(sd) and sd > 0:
            train_df[f"Z_{col}"] = (train_df[col] - mu) / sd
            test_df[f"Z_{col}"] = (test_df[col] - mu) / sd
            valid_vars.append(col)
        else:
            train_df[f"Z_{col}"] = 0.0
            test_df[f"Z_{col}"] = 0.0

    out_dir = os.path.join(RESULTS_DIR, city)
    os.makedirs(out_dir, exist_ok=True)

    # 1. One-on-one GLM correlations (fitted on 80% Train)
    one_v_one = []
    for var in valid_vars:
        z_var = f"Z_{var}"
        mod = smf.glm(
            f"{TARGET} ~ {z_var}",
            data=train_df,
            family=sm.families.Gaussian(link=sm.families.links.Log()),
        ).fit()
        preds_tr = mod.predict(train_df)
        r = np.corrcoef(train_df[TARGET], preds_tr)[0, 1]

        pseudo_r = r * np.sign(mod.params[z_var])
        p_val = float(mod.pvalues[z_var])
        status = "✅ Highly Significant" if p_val < 0.05 else ("⚠️ Marginally Significant" if p_val < 0.10 else "❌ Insignificant")
        p_str = "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"

        one_v_one.append({
            "Variable": var,
            "Train_Pseudo_R_(Direction)": round(pseudo_r, 3),
            "Train_Pseudo_R_Squared_%": f"{round((r ** 2) * 100, 2)}%",
            "P_Value": p_str,
            "Statistical_Status": status,
            "_abs": abs(pseudo_r),
        })

    pd.DataFrame(one_v_one).sort_values(by="_abs", ascending=False).drop(columns=["_abs"]).to_csv(
        os.path.join(out_dir, "01_ONE_ON_ONE_CORRELATIONS.csv"), index=False
    )

    # 2. Master 12-variable GLM (fitted on 80% Train, evaluated on 20% Test)
    active_master = [v for v in MASTER_VARS if v in valid_vars]
    f_str = f"{TARGET} ~ {' + '.join(['Z_' + v for v in active_master])}"
    mod_master = smf.glm(
        f_str,
        data=train_df,
        family=sm.families.Gaussian(link=sm.families.links.Log()),
    ).fit()

    null_dev = float(mod_master.null_deviance)
    dev = float(mod_master.deviance)
    r2_train = 1.0 - (dev / null_dev)
    n_train = len(train_df)
    n_test = len(test_df)
    k = len(active_master)
    adj_r2_train = 1.0 - ((1.0 - r2_train) * (n_train - 1) / (n_train - k - 1))
    p_val_model = float(chi2.sf(null_dev - dev, k))

    y_tr, y_te = train_df[TARGET].values, test_df[TARGET].values
    tr_rmse, tr_mae, _ = eval_metrics(y_tr, mod_master.predict(train_df))
    te_rmse, te_mae, te_r2 = eval_metrics(y_te, mod_master.predict(test_df))
    base_rmse, base_mae, _ = eval_metrics(y_te, np.full_like(y_te, np.mean(y_tr)))

    pd.DataFrame([
        {"Metric": "Total Sample Size (N)", "Value": len(df_clean)},
        {"Metric": "Train Sample Size (80%)", "Value": n_train},
        {"Metric": "Test Sample Size (20%)", "Value": n_test},
        {"Metric": "Train Date Range", "Value": f"{train_df['date'].min()} to {train_df['date'].max()}"},
        {"Metric": "Test Date Range", "Value": f"{test_df['date'].min()} to {test_df['date'].max()}"},
        {"Metric": "Train Multiple R", "Value": round(np.sqrt(max(r2_train, 0)), 3)},
        {"Metric": "Train Pseudo R-Squared (80%)", "Value": f"{round(r2_train * 100, 2)}%"},
        {"Metric": "Train Adjusted Pseudo R-Squared", "Value": f"{round(adj_r2_train * 100, 2)}%"},
        {"Metric": "Train RMSE", "Value": round(tr_rmse, 2)},
        {"Metric": "Train MAE", "Value": round(tr_mae, 2)},
        {"Metric": "Test R-Squared (20% Chronological)", "Value": f"{round(te_r2 * 100, 2)}%"},
        {"Metric": "Test RMSE", "Value": round(te_rmse, 2)},
        {"Metric": "Test MAE", "Value": round(te_mae, 2)},
        {"Metric": "Baseline Test RMSE (Train Mean)", "Value": round(base_rmse, 2)},
        {"Metric": "Baseline Test MAE (Train Mean)", "Value": round(base_mae, 2)},
        {"Metric": "Model P-Value (Prob > LLR)", "Value": "< 0.0001" if p_val_model < 0.0001 else p_val_model},
    ]).to_csv(os.path.join(out_dir, "02_OVERALL_MODEL_METRICS.csv"), index=False)

    # 3. Individual variable weights (from 80% Training model)
    conf_int = mod_master.conf_int()
    res_list = []
    for var in mod_master.params.index:
        name = var.replace("Z_", "") if var != "Intercept" else "(Constant/Intercept)"
        p_val = float(mod_master.pvalues[var])
        sig = "✅ Highly Sig." if p_val < 0.05 else ("⚠️ Marginally Sig." if p_val < 0.10 else "❌ Insignificant")
        p_str = "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"

        beta_rounded = round(float(mod_master.params[var]), 4)
        se_rounded = round(float(mod_master.bse[var]), 4)
        z_rounded = round(beta_rounded / se_rounded, 3) if se_rounded != 0 else 0.0

        res_list.append({
            "Variable": name,
            "Coefficient(Beta)": beta_rounded,
            "Std_Error": se_rounded,
            "Z_Value": z_rounded,
            "P_Value": p_str,
            "Significance": sig,
            "CI_Lower": round(float(conf_int[0][var]), 3),
            "CI_Upper": round(float(conf_int[1][var]), 3),
            "_p_num": p_val,
        })

    pd.DataFrame(res_list).sort_values(by="_p_num").drop(columns=["_p_num"]).to_csv(
        os.path.join(out_dir, "03_INDIVIDUAL_VARIABLE_WEIGHTS.csv"), index=False
    )

    print(
        f"[Log-Link GLM] {city:<10} | Train={n_train:<4} Test={n_test:<4} | "
        f"Train_R2={round(r2_train * 100, 2)}% | Test_R2={round(te_r2 * 100, 2)}% (RMSE {round(te_rmse, 2)} vs Base {round(base_rmse, 2)})"
    )


def main():
    parser = argparse.ArgumentParser(description="Run 80/20 chronological Gaussian Log-Link GLM for each city.")
    parser.add_argument("--city", choices=CITIES, help="Optional: run only one city")
    args = parser.parse_args()

    target_cities = [args.city] if args.city else CITIES
    for city in target_cities:
        run_city_glm(city)


if __name__ == "__main__":
    main()
