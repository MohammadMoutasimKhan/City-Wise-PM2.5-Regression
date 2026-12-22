"""
Generate simple, viva-ready side-by-side Comparison CSVs comparing
OLS Linear Regression vs. Gaussian Log-Link GLM (80/20 chronological split).

Diagnostics kept: Breusch-Pagan (BP), VIF, Durbin-Watson (DW), and Sign Flip check.
Output directory:
  Master_folder/results/Comparison/
"""

import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = os.path.dirname(CODE_DIR)
CMP_ROOT = os.path.join(MASTER_DIR, "results", "Comparison")
os.makedirs(CMP_ROOT, exist_ok=True)

CITIES = ["Lahore", "Peshawar", "Karachi", "Islamabad"]
TARGET = "Raw_PM25"

MASTER_VARS = [
    "PCA_CO_NO2", "S5P_CH4", "Built_Up_850m", "Cropland_5000m",
    "Bare_Soil_5000m", "S5P_AAI", "Temp_C", "Shrubland_1000m",
    "Trees_50m", "PBLH_max_m", "RH_mean_pct", "Wind_Speed_ms",
]
OTHER_VARS = ["S5P_CO", "S5P_NO2", "Precipitation_mm", "S5P_SO2", "S5P_HCHO"]


def load_city_data(city: str):
    city_dir = os.path.join(MASTER_DIR, city)
    csv_files = sorted(glob.glob(os.path.join(city_dir, "*.csv")))
    dfs = []
    for f in csv_files:
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)

    all_vars = list(dict.fromkeys([v for v in MASTER_VARS + OTHER_VARS if v in df.columns]))
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in all_vars:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df_clean = df.dropna(subset=[TARGET] + MASTER_VARS).copy()
    df_clean["date_dt"] = pd.to_datetime(df_clean["date"])
    df_clean = df_clean.sort_values(["date_dt", "Location"]).reset_index(drop=True)

    unique_dates = np.sort(df_clean["date_dt"].unique())
    cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
    train_df = df_clean[df_clean["date_dt"] < cutoff_date].copy()
    test_df = df_clean[df_clean["date_dt"] >= cutoff_date].copy()

    # Standardize strictly using Training mean & std
    valid_vars = []
    for col in all_vars:
        mu, sd = train_df[col].mean(), train_df[col].std()
        if sd and not np.isnan(sd) and sd > 0:
            train_df[f"Z_{col}"] = (train_df[col] - mu) / sd
            test_df[f"Z_{col}"] = (test_df[col] - mu) / sd
            valid_vars.append(col)
        else:
            train_df[f"Z_{col}"] = 0.0
            test_df[f"Z_{col}"] = 0.0

    return df_clean, train_df, test_df, len(csv_files), all_vars, valid_vars


def fmt_p(p_val: float) -> str:
    return "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"


def season_of(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter (Dec-Feb)"
    if month in (3, 4, 5):
        return "Spring (Mar-May)"
    if month in (6, 7, 8):
        return "Summer/Monsoon (Jun-Aug)"
    return "Post-Monsoon/Smog (Sep-Nov)"


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    bias = float(np.mean(err))
    return rmse, mae, r2, bias


def main():
    # Remove old removed comparison files if present
    for old_fn in ("05_SIGN_FLIPS_AND_SUPPRESSORS.csv", "07_ERROR_BY_POLLUTION_REGIME.csv"):
        old_p = os.path.join(CMP_ROOT, old_fn)
        if os.path.exists(old_p):
            os.remove(old_p)

    city_perf_rows = []
    feature_cmp_rows = []
    one_v_one_cmp_rows = []
    vif_rows = []
    profile_rows = []
    seasonal_rows = []
    split_rows = []

    cross_city_beta_linear = {}
    cross_city_beta_loglink = {}
    cross_city_sig_linear = {}
    cross_city_sig_loglink = {}

    for city in CITIES:
        df_clean, train_df, test_df, n_files, all_vars, valid_vars = load_city_data(city)
        active_master = [v for v in MASTER_VARS if v in valid_vars]
        z_master = [f"Z_{v}" for v in active_master]
        f_str = f"{TARGET} ~ {' + '.join(z_master)}"

        n_total, n_train, n_test = len(df_clean), len(train_df), len(test_df)
        y_tr, y_te = train_df[TARGET].values, test_df[TARGET].values

        # 1. One-on-one models (80% Train) — keep only R2 and P-value
        for v in all_vars:
            if v not in valid_vars:
                continue
            z_var = f"Z_{v}"
            m_lin = smf.ols(f"{TARGET} ~ {z_var}", data=train_df).fit()
            _, _, r2_l, _ = calc_metrics(y_tr, m_lin.predict(train_df))
            m_log = smf.glm(f"{TARGET} ~ {z_var}", data=train_df, family=sm.families.Gaussian(link=sm.families.links.Log())).fit()
            _, _, r2_g, _ = calc_metrics(y_tr, m_log.predict(train_df))
            one_v_one_cmp_rows.append({
                "City": city,
                "Variable": v,
                "Train_Linear_R2_%": round(r2_l * 100, 2),
                "Linear_P": fmt_p(float(m_lin.pvalues[z_var])),
                "Train_LogLink_R2_%": round(r2_g * 100, 2),
                "LogLink_P": fmt_p(float(m_log.pvalues[z_var])),
            })

        # 2. Master models (80% Train)
        mod_lin = smf.ols(f_str, data=train_df).fit()
        mod_log = smf.glm(f_str, data=train_df, family=sm.families.Gaussian(link=sm.families.links.Log())).fit()

        pred_tr_lin, pred_te_lin = mod_lin.predict(train_df).values, mod_lin.predict(test_df).values
        pred_tr_log, pred_te_log = mod_log.predict(train_df).values, mod_log.predict(test_df).values

        tr_lin_rmse, tr_lin_mae, tr_lin_r2, _ = calc_metrics(y_tr, pred_tr_lin)
        tr_log_rmse, tr_log_mae, tr_log_r2, _ = calc_metrics(y_tr, pred_tr_log)
        te_lin_rmse, te_lin_mae, te_lin_r2, te_lin_bias = calc_metrics(y_te, pred_te_lin)
        te_log_rmse, te_log_mae, te_log_r2, te_log_bias = calc_metrics(y_te, pred_te_log)
        base_te_rmse, base_te_mae, _, _ = calc_metrics(y_te, np.full_like(y_te, np.mean(y_tr)))

        # Diagnostics: Breusch-Pagan & Durbin-Watson
        resid_tr_lin = y_tr - pred_tr_lin
        resid_tr_log = y_tr - pred_tr_log
        bp_lin_p = float(het_breuschpagan(resid_tr_lin, mod_lin.model.exog)[1])
        bp_log_p = float(het_breuschpagan(resid_tr_log, sm.add_constant(train_df[z_master].values))[1])
        dw_lin = float(durbin_watson(resid_tr_lin))
        dw_log = float(durbin_watson(resid_tr_log))

        train_winner = "Log-Link GLM" if tr_log_rmse < tr_lin_rmse else "Linear OLS"
        test_winner = "Log-Link GLM" if te_log_rmse < te_lin_rmse else "Linear OLS"

        # 01_MODEL_PERFORMANCE_SIDE_BY_SIDE.csv (cleaned & simplified)
        city_perf_rows.append({
            "City": city,
            "Total_N": n_total,
            "Train_N_80%": n_train,
            "Test_N_20%": n_test,
            "N_Sensors": n_files,
            "Train_Winner": train_winner,
            "Test_80_20_Winner": test_winner,
            "Train_Linear_R2_%": round(tr_lin_r2 * 100, 2),
            "Train_LogLink_R2_%": round(tr_log_r2 * 100, 2),
            "Test_Linear_R2_%": round(te_lin_r2 * 100, 2),
            "Test_LogLink_R2_%": round(te_log_r2 * 100, 2),
            "Train_Linear_RMSE": round(tr_lin_rmse, 2),
            "Train_LogLink_RMSE": round(tr_log_rmse, 2),
            "Test_Linear_RMSE": round(te_lin_rmse, 2),
            "Test_LogLink_RMSE": round(te_log_rmse, 2),
            "Test_Linear_MAE": round(te_lin_mae, 2),
            "Test_LogLink_MAE": round(te_log_mae, 2),
            "Test_Baseline_RMSE": round(base_te_rmse, 2),
            "Test_Baseline_MAE": round(base_te_mae, 2),
            "Train_Linear_NegPreds": int(np.sum(pred_tr_lin < 0)),
            "Test_Linear_NegPreds": int(np.sum(pred_te_lin < 0)),
            "Test_LogLink_NegPreds": int(np.sum(pred_te_log < 0)),
            "Breusch_Pagan_Linear_p": fmt_p(bp_lin_p),
            "Breusch_Pagan_LogLink_p": fmt_p(bp_log_p),
            "Durbin_Watson_Linear": round(dw_lin, 3),
            "Durbin_Watson_LogLink": round(dw_log, 3),
        })

        # 10_CHRONO_80_20_SPLIT_AND_OVERFITTING.csv
        split_rows.append({
            "City": city,
            "Train_Dates": f"{train_df['date'].min()} to {train_df['date'].max()}",
            "Test_Dates": f"{test_df['date'].min()} to {test_df['date'].max()}",
            "Train_N": n_train,
            "Test_N": n_test,
            "Baseline_Test_RMSE": round(base_te_rmse, 2),
            "Baseline_Test_MAE": round(base_te_mae, 2),
            "Linear_Train_R2_%": round(tr_lin_r2 * 100, 2),
            "Linear_Test_R2_%": round(te_lin_r2 * 100, 2),
            "Linear_Test_RMSE": round(te_lin_rmse, 2),
            "Linear_Test_MAE": round(te_lin_mae, 2),
            "Linear_Test_Bias": round(te_lin_bias, 2),
            "LogLink_Train_R2_%": round(tr_log_r2 * 100, 2),
            "LogLink_Test_R2_%": round(te_log_r2 * 100, 2),
            "LogLink_Test_RMSE": round(te_log_rmse, 2),
            "LogLink_Test_MAE": round(te_log_mae, 2),
            "LogLink_Test_Bias": round(te_log_bias, 2),
            "Better_Test_Model": test_winner,
        })

        # 02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv (cleaned & simple sign-flip check)
        for v in active_master:
            zv = f"Z_{v}"
            b_lin, se_lin, p_lin = float(mod_lin.params[zv]), float(mod_lin.bse[zv]), float(mod_lin.pvalues[zv])
            b_log, se_log, p_log = float(mod_log.params[zv]), float(mod_log.bse[zv]), float(mod_log.pvalues[zv])
            same_sign = (np.sign(b_lin) == np.sign(b_log))

            feature_cmp_rows.append({
                "City": city,
                "Variable": v,
                "Linear_Beta": round(b_lin, 4),
                "Linear_SE": round(se_lin, 4),
                "Linear_P": fmt_p(p_lin),
                "Linear_Sig": "Yes" if p_lin < 0.05 else "No",
                "LogLink_Beta": round(b_log, 4),
                "LogLink_SE": round(se_log, 4),
                "LogLink_P": fmt_p(p_log),
                "LogLink_Sig": "Yes" if p_log < 0.05 else "No",
                "Sign_Flipped_Between_Models": "No" if same_sign else "YES",
            })

            cross_city_beta_linear.setdefault(v, {})[city] = round(b_lin, 4)
            cross_city_beta_loglink.setdefault(v, {})[city] = round(b_log, 4)
            cross_city_sig_linear.setdefault(v, {})[city] = p_lin < 0.05
            cross_city_sig_loglink.setdefault(v, {})[city] = p_log < 0.05

        # 06_VIF_MULTICOLLINEARITY_SIDE_BY_SIDE.csv
        X_vif = sm.add_constant(train_df[z_master].values)
        for i, v in enumerate(active_master):
            vif_rows.append({"City": city, "Variable": v, "VIF": round(float(variance_inflation_factor(X_vif, i + 1)), 2)})

        # 09_SEASONAL_BIAS_COMPARISON.csv
        all_preds_lin = np.concatenate([pred_tr_lin, pred_te_lin])
        all_preds_log = np.concatenate([pred_tr_log, pred_te_log])
        all_y = np.concatenate([y_tr, y_te])
        all_months = np.concatenate([train_df["date_dt"].dt.month.values, test_df["date_dt"].dt.month.values])
        tmp_sea = pd.DataFrame({
            "y": all_y, "pred_lin": all_preds_lin, "pred_log": all_preds_log,
            "season": [season_of(m) for m in all_months],
        })
        for sea, g in tmp_sea.groupby("season"):
            rl, ml, _, bl = calc_metrics(g["y"], g["pred_lin"])
            rg, mg, _, bg = calc_metrics(g["y"], g["pred_log"])
            seasonal_rows.append({
                "City": city, "Season": sea, "N_Rows": len(g),
                "Actual_Mean_PM25": round(float(g["y"].mean()), 2),
                "Linear_Mean_Pred": round(float(g["pred_lin"].mean()), 2),
                "LogLink_Mean_Pred": round(float(g["pred_log"].mean()), 2),
                "Linear_RMSE": round(rl, 2), "LogLink_RMSE": round(rg, 2),
                "Linear_MAE": round(ml, 2), "LogLink_MAE": round(mg, 2),
                "Linear_Bias": round(bl, 2), "LogLink_Bias": round(bg, 2),
                "Winner_RMSE": "Log-Link GLM" if rg < rl else "Linear OLS",
            })

        # 08_CITY_DATA_PROFILES.csv (no skewness, kurtosis, or Days_Severe_gt150)
        y_all = df_clean[TARGET].values
        prof = {
            "City": city, "N_Rows": n_total, "Train_N": n_train, "Test_N": n_test, "N_Sensors": n_files,
            "Unique_Dates": int(df_clean["date"].nunique()),
            "Date_Min": str(df_clean["date"].min()), "Date_Max": str(df_clean["date"].max()),
            "PM25_Mean": round(float(np.mean(y_all)), 2),
            "PM25_Median": round(float(np.median(y_all)), 2),
            "PM25_SD": round(float(np.std(y_all, ddof=1)), 2),
            "PM25_Min": round(float(np.min(y_all)), 2),
            "PM25_Max": round(float(np.max(y_all)), 2),
            "Days_Exceeding_WHO_15_%": round(float(np.mean(y_all > 15) * 100), 1),
            "Days_Exceeding_WHO_25_%": round(float(np.mean(y_all > 25) * 100), 1),
        }
        for v in ["S5P_NO2", "S5P_CO", "S5P_CH4", "S5P_SO2", "S5P_HCHO", "S5P_AAI",
                  "Temp_C", "RH_mean_pct", "Wind_Speed_ms", "PBLH_max_m", "Precipitation_mm",
                  "Built_Up_850m", "Trees_50m", "Cropland_5000m", "Bare_Soil_5000m", "Shrubland_1000m"]:
            if v in df_clean.columns:
                val = float(df_clean[v].mean())
                prof[f"Mean_{v}"] = round(val, 6 if abs(val) < 0.01 else 2)
        profile_rows.append(prof)

    # Save simplified CSVs
    pd.DataFrame(city_perf_rows).to_csv(os.path.join(CMP_ROOT, "01_MODEL_PERFORMANCE_SIDE_BY_SIDE.csv"), index=False)
    pd.DataFrame(feature_cmp_rows).to_csv(os.path.join(CMP_ROOT, "02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv"), index=False)

    # 03_CROSS_CITY_BETA_MATRIX.csv (no PctChange)
    cross_rows = []
    for v in MASTER_VARS:
        row = {"Variable": v}
        lin_signs, log_signs = [], []
        for city in CITIES:
            bl = cross_city_beta_linear.get(v, {}).get(city)
            bg = cross_city_beta_loglink.get(v, {}).get(city)
            sl = "*" if cross_city_sig_linear.get(v, {}).get(city) else ""
            sg = "*" if cross_city_sig_loglink.get(v, {}).get(city) else ""
            row[f"{city}_Lin_Beta"] = f"{bl}{sl}" if bl is not None else ""
            row[f"{city}_Log_Beta"] = f"{bg}{sg}" if bg is not None else ""
            if bl is not None:
                lin_signs.append("+" if bl > 0 else "-")
            if bg is not None:
                log_signs.append("+" if bg > 0 else "-")
        row["Lin_Sign_Pattern"] = "".join(lin_signs)
        row["Log_Sign_Pattern"] = "".join(log_signs)
        row["All_4_Cities_Agree_Lin"] = "YES" if len(set(lin_signs)) == 1 else "NO"
        row["All_4_Cities_Agree_Log"] = "YES" if len(set(log_signs)) == 1 else "NO"
        cross_rows.append(row)
    pd.DataFrame(cross_rows).to_csv(os.path.join(CMP_ROOT, "03_CROSS_CITY_BETA_MATRIX.csv"), index=False)

    pd.DataFrame(one_v_one_cmp_rows).to_csv(os.path.join(CMP_ROOT, "04_ONE_ON_ONE_CORR_SIDE_BY_SIDE.csv"), index=False)

    vif_wide = pd.DataFrame(vif_rows).pivot(index="Variable", columns="City", values="VIF").reindex(MASTER_VARS).reset_index()
    vif_wide["Max_VIF"] = vif_wide[CITIES].max(axis=1).round(2)
    vif_wide["Any_High_gt10"] = np.where(vif_wide["Max_VIF"] > 10, "YES", "No")
    vif_wide.to_csv(os.path.join(CMP_ROOT, "06_VIF_MULTICOLLINEARITY_SIDE_BY_SIDE.csv"), index=False)

    pd.DataFrame(profile_rows).to_csv(os.path.join(CMP_ROOT, "08_CITY_DATA_PROFILES.csv"), index=False)
    pd.DataFrame(seasonal_rows).to_csv(os.path.join(CMP_ROOT, "09_SEASONAL_BIAS_COMPARISON.csv"), index=False)
    pd.DataFrame(split_rows).to_csv(os.path.join(CMP_ROOT, "10_CHRONO_80_20_SPLIT_AND_OVERFITTING.csv"), index=False)

    print(f"Saved simplified comparison CSVs to {CMP_ROOT}")


if __name__ == "__main__":
    main()
