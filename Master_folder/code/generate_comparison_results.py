"""
Generate all 10 side-by-side Comparison CSVs comparing OLS Linear Regression vs.
Gaussian Log-Link GLM across Lahore, Peshawar, Karachi, and Islamabad using the
exact chronological 80/20 train/test split (no data leakage).

Output directory:
  Master_folder/results/Comparison/

Usage:
  python generate_comparison_results.py
"""

import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import skew, kurtosis, spearmanr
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


def regime_of(pm: float) -> str:
    if pm < 35:
        return "1_Low (<35)"
    if pm < 75:
        return "2_Moderate (35-75)"
    if pm < 150:
        return "3_High (75-150)"
    return "4_Severe (>150)"


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    nz = y_true > 0
    mape = float(np.mean(np.abs(err[nz] / y_true[nz])) * 100.0) if nz.any() else np.nan
    bias = float(np.mean(err))
    return rmse, mae, r2, mape, bias


def main():
    city_perf_rows = []
    feature_cmp_rows = []
    one_v_one_cmp_rows = []
    sign_flip_rows = []
    vif_rows = []
    regime_rows = []
    profile_rows = []
    seasonal_rows = []
    split_rows = []

    cross_city_beta_linear = {}
    cross_city_beta_loglink = {}
    cross_city_pct_loglink = {}
    cross_city_sig_linear = {}
    cross_city_sig_loglink = {}

    for city in CITIES:
        df_clean, train_df, test_df, n_files, all_vars, valid_vars = load_city_data(city)
        active_master = [v for v in MASTER_VARS if v in valid_vars]
        z_master = [f"Z_{v}" for v in active_master]
        f_str = f"{TARGET} ~ {' + '.join(z_master)}"

        n_total = len(df_clean)
        n_train = len(train_df)
        n_test = len(test_df)
        k = len(active_master)
        y_tr = train_df[TARGET].values
        y_te = test_df[TARGET].values

        # 1. Univariate 1-on-1 models (fitted on 80% Train)
        lin_1v1_map, log_1v1_map = {}, {}
        for var in valid_vars:
            z_var = f"Z_{var}"
            m_lin = smf.ols(f"{TARGET} ~ {z_var}", data=train_df).fit()
            r_lin = np.corrcoef(y_tr, m_lin.predict(train_df))[0, 1]
            lin_1v1_map[var] = (r_lin * np.sign(m_lin.params[z_var]), r_lin ** 2, float(m_lin.pvalues[z_var]))

            m_log = smf.glm(f"{TARGET} ~ {z_var}", data=train_df, family=sm.families.Gaussian(link=sm.families.links.Log())).fit()
            r_log = np.corrcoef(y_tr, m_log.predict(train_df))[0, 1]
            log_1v1_map[var] = (r_log * np.sign(m_log.params[z_var]), r_log ** 2, float(m_log.pvalues[z_var]))

        # 2. Master models (fitted on 80% Train)
        mod_lin = smf.ols(f_str, data=train_df).fit()
        mod_log = smf.glm(f_str, data=train_df, family=sm.families.Gaussian(link=sm.families.links.Log())).fit()

        tr_r2_lin = float(mod_lin.rsquared)
        tr_adj_r2_lin = float(mod_lin.rsquared_adj)
        tr_r2_log = 1.0 - (float(mod_log.deviance) / float(mod_log.null_deviance))
        tr_adj_r2_log = 1.0 - ((1.0 - tr_r2_log) * (n_train - 1) / (n_train - k - 1))

        pred_tr_lin = mod_lin.predict(train_df).values
        pred_tr_log = mod_log.predict(train_df).values
        pred_te_lin = mod_lin.predict(test_df).values
        pred_te_log = mod_log.predict(test_df).values

        tr_lin_rmse, tr_lin_mae, _, tr_lin_mape, _ = calc_metrics(y_tr, pred_tr_lin)
        tr_log_rmse, tr_log_mae, _, tr_log_mape, _ = calc_metrics(y_tr, pred_tr_log)

        te_lin_rmse, te_lin_mae, te_lin_r2, te_lin_mape, te_lin_bias = calc_metrics(y_te, pred_te_lin)
        te_log_rmse, te_log_mae, te_log_r2, te_log_mape, te_log_bias = calc_metrics(y_te, pred_te_log)
        base_te_rmse, base_te_mae, _, base_te_mape, _ = calc_metrics(y_te, np.full_like(y_te, np.mean(y_tr)))

        resid_te_lin = y_te - pred_te_lin
        resid_te_log = y_te - pred_te_log
        resid_tr_lin = y_tr - pred_tr_lin
        resid_tr_log = y_tr - pred_tr_log

        bp_lin_p = float(het_breuschpagan(resid_tr_lin, mod_lin.model.exog)[1])
        bp_log_p = float(het_breuschpagan(resid_tr_log, sm.add_constant(train_df[z_master].values))[1])
        dw_lin = float(durbin_watson(resid_tr_lin))
        dw_log = float(durbin_watson(resid_tr_log))
        sp_te_lin = float(spearmanr(y_te, pred_te_lin).statistic)
        sp_te_log = float(spearmanr(y_te, pred_te_log).statistic)
        pred_te_corr = float(np.corrcoef(pred_te_lin, pred_te_log)[0, 1])

        p_params = k + 1
        aic_lin = 2 * p_params - 2 * float(mod_lin.llf)
        aic_log = 2 * p_params - 2 * float(mod_log.llf)
        bic_lin = p_params * np.log(n_train) - 2 * float(mod_lin.llf)
        bic_log = p_params * np.log(n_train) - 2 * float(mod_log.llf)

        train_winner = "Log-Link GLM" if tr_log_rmse < tr_lin_rmse else "Linear OLS"
        test_winner = "Log-Link GLM" if te_log_rmse < te_lin_rmse else "Linear OLS"

        te_neg_lin = int(np.sum(pred_te_lin < 0))
        tr_neg_lin = int(np.sum(pred_tr_lin < 0))

        city_perf_rows.append({
            "City": city, "Total_N": n_total, "Train_N_80%": n_train, "Test_N_20%": n_test, "N_Sensors": n_files,
            "Train_Winner": train_winner, "Test_80_20_Winner": test_winner,
            "Train_Linear_R2_%": round(tr_r2_lin * 100, 2), "Train_LogLink_Pseudo_R2_%": round(tr_r2_log * 100, 2),
            "Train_Linear_Adj_R2_%": round(tr_adj_r2_lin * 100, 2), "Train_LogLink_Adj_R2_%": round(tr_adj_r2_log * 100, 2),
            "Test_Linear_R2_%": round(te_lin_r2 * 100, 2), "Test_LogLink_R2_%": round(te_log_r2 * 100, 2),
            "Test_R2_Gain_Log_vs_Lin_pp": round((te_log_r2 - te_lin_r2) * 100, 2),
            "Train_Linear_RMSE": round(tr_lin_rmse, 2), "Train_LogLink_RMSE": round(tr_log_rmse, 2),
            "Test_Linear_RMSE": round(te_lin_rmse, 2), "Test_LogLink_RMSE": round(te_log_rmse, 2),
            "Test_RMSE_Diff_Log_minus_Lin": round(te_log_rmse - te_lin_rmse, 2),
            "Test_Linear_MAE": round(te_lin_mae, 2), "Test_LogLink_MAE": round(te_log_mae, 2),
            "Test_Linear_MAPE_%": round(te_lin_mape, 2), "Test_LogLink_MAPE_%": round(te_log_mape, 2),
            "Test_Baseline_RMSE": round(base_te_rmse, 2), "Test_Baseline_MAE": round(base_te_mae, 2),
            "Test_Linear_Spearman_R": round(sp_te_lin, 3), "Test_LogLink_Spearman_R": round(sp_te_log, 3),
            "Test_Pred_Corr_Lin_vs_Log": round(pred_te_corr, 4),
            "Train_Linear_AIC_LL": round(aic_lin, 1), "Train_LogLink_AIC_LL": round(aic_log, 1),
            "Delta_AIC_Lin_minus_Log": round(aic_lin - aic_log, 1),
            "Train_Linear_BIC_LL": round(bic_lin, 1), "Train_LogLink_BIC_LL": round(bic_log, 1),
            "Train_Linear_NegPreds": tr_neg_lin, "Test_Linear_NegPreds": te_neg_lin,
            "Test_LogLink_NegPreds": int(np.sum(pred_te_log < 0)),
            "Test_Linear_Min_Pred": round(float(np.min(pred_te_lin)), 2), "Test_LogLink_Min_Pred": round(float(np.min(pred_te_log)), 2),
            "Test_Linear_Max_Pred": round(float(np.max(pred_te_lin)), 2), "Test_LogLink_Max_Pred": round(float(np.max(pred_te_log)), 2),
            "Test_Linear_Resid_Skew": round(float(skew(resid_te_lin)), 3), "Test_LogLink_Resid_Skew": round(float(skew(resid_te_log)), 3),
            "Train_Linear_BP_p": fmt_p(bp_lin_p), "Train_LogLink_BP_p": fmt_p(bp_log_p),
            "Train_Linear_DW": round(dw_lin, 3), "Train_LogLink_DW": round(dw_log, 3),
        })

        split_rows.append({
            "City": city,
            "Train_Dates": f"{train_df['date'].min()} to {train_df['date'].max()}",
            "Test_Dates": f"{test_df['date'].min()} to {test_df['date'].max()}",
            "Train_N": n_train, "Test_N": n_test,
            "Train_PM25_Mean": round(float(y_tr.mean()), 2), "Test_PM25_Mean": round(float(y_te.mean()), 2),
            "Baseline_Test_RMSE": round(base_te_rmse, 2), "Baseline_Test_MAE": round(base_te_mae, 2),
            "Linear_Train_R2_%": round(tr_r2_lin * 100, 2), "Linear_Test_R2_%": round(te_lin_r2 * 100, 2),
            "Linear_Overfit_Gap_pp": round((tr_r2_lin - te_lin_r2) * 100, 2),
            "Linear_Train_RMSE": round(tr_lin_rmse, 2), "Linear_Test_RMSE": round(te_lin_rmse, 2),
            "Linear_Test_MAE": round(te_lin_mae, 2), "Linear_Test_Bias": round(te_lin_bias, 2),
            "Linear_Test_NegPreds": te_neg_lin,
            "LogLink_Train_R2_%": round(tr_r2_log * 100, 2), "LogLink_Test_R2_%": round(te_log_r2 * 100, 2),
            "LogLink_Overfit_Gap_pp": round((tr_r2_log - te_log_r2) * 100, 2),
            "LogLink_Train_RMSE": round(tr_log_rmse, 2), "LogLink_Test_RMSE": round(te_log_rmse, 2),
            "LogLink_Test_MAE": round(te_log_mae, 2), "LogLink_Test_Bias": round(te_log_bias, 2),
            "Better_Test_Model": test_winner,
        })

        lin_ranks = pd.Series({v: abs(float(mod_lin.params[f"Z_{v}"])) for v in active_master}).rank(ascending=False).astype(int).to_dict()
        log_ranks = pd.Series({v: abs(float(mod_log.params[f"Z_{v}"])) for v in active_master}).rank(ascending=False).astype(int).to_dict()
        sum_abs_lin = sum(abs(float(mod_lin.params[f"Z_{v}"])) for v in active_master)
        sum_abs_log = sum(abs(float(mod_log.params[f"Z_{v}"])) for v in active_master)

        for v in active_master:
            zv = f"Z_{v}"
            b_lin, se_lin, p_lin = float(mod_lin.params[zv]), float(mod_lin.bse[zv]), float(mod_lin.pvalues[zv])
            b_log, se_log, p_log = float(mod_log.params[zv]), float(mod_log.bse[zv]), float(mod_log.pvalues[zv])
            pct_log = (np.exp(b_log) - 1.0) * 100.0
            u_lin_r, _, u_lin_p = lin_1v1_map[v]
            u_log_r, _, u_log_p = log_1v1_map[v]

            same_sign_models = (np.sign(b_lin) == np.sign(b_log))
            simpson_lin = (np.sign(u_lin_r) != np.sign(b_lin)) and (u_lin_p < 0.05 or p_lin < 0.05)
            simpson_log = (np.sign(u_log_r) != np.sign(b_log)) and (u_log_p < 0.05 or p_log < 0.05)

            feature_cmp_rows.append({
                "City": city, "Variable": v,
                "Linear_Beta_ugm3_per_1SD": round(b_lin, 3), "Linear_SE": round(se_lin, 3),
                "Linear_P": fmt_p(p_lin), "Linear_Sig": "Yes" if p_lin < 0.05 else ("Marg" if p_lin < 0.10 else "No"),
                "Linear_Rank": lin_ranks[v], "Linear_Importance_%": round(abs(b_lin) / sum_abs_lin * 100, 1),
                "LogLink_Beta_log_per_1SD": round(b_log, 4), "LogLink_PctChange_per_1SD": round(pct_log, 2),
                "LogLink_SE": round(se_log, 4), "LogLink_P": fmt_p(p_log),
                "LogLink_Sig": "Yes" if p_log < 0.05 else ("Marg" if p_log < 0.10 else "No"),
                "LogLink_Rank": log_ranks[v], "LogLink_Importance_%": round(abs(b_log) / sum_abs_log * 100, 1),
                "Rank_Shift_Lin_to_Log": lin_ranks[v] - log_ranks[v],
                "Same_Sign_Lin_vs_Log": "Yes" if same_sign_models else "FLIP!",
                "Univariate_Linear_R": round(u_lin_r, 3), "Univariate_LogLink_R": round(u_log_r, 3),
                "Simpson_Paradox_Flag": "YES" if (simpson_lin or simpson_log) else "No",
            })

            cross_city_beta_linear.setdefault(v, {})[city] = round(b_lin, 3)
            cross_city_beta_loglink.setdefault(v, {})[city] = round(b_log, 4)
            cross_city_pct_loglink.setdefault(v, {})[city] = round(pct_log, 2)
            cross_city_sig_linear.setdefault(v, {})[city] = p_lin < 0.05
            cross_city_sig_loglink.setdefault(v, {})[city] = p_log < 0.05

            if not same_sign_models:
                sign_flip_rows.append({
                    "City": city, "Variable": v, "Discovery_Type": "Model Sign Flip (Linear vs Log-Link)",
                    "Linear_Univar_R": round(u_lin_r, 3), "Linear_Multiv_Beta": round(b_lin, 3), "Linear_P": fmt_p(p_lin),
                    "LogLink_Univar_R": round(u_log_r, 3), "LogLink_Multiv_Beta": round(b_log, 4), "LogLink_P": fmt_p(p_log),
                    "Note": "Linear and Log-Link disagree on effect direction (80% Train)",
                })
            if simpson_lin or simpson_log:
                which = "Both" if (simpson_lin and simpson_log) else ("Linear" if simpson_lin else "Log-Link")
                sign_flip_rows.append({
                    "City": city, "Variable": v, "Discovery_Type": f"Simpson's Paradox / Reversal ({which})",
                    "Linear_Univar_R": round(u_lin_r, 3), "Linear_Multiv_Beta": round(b_lin, 3), "Linear_P": fmt_p(p_lin),
                    "LogLink_Univar_R": round(u_log_r, 3), "LogLink_Multiv_Beta": round(b_log, 4), "LogLink_P": fmt_p(p_log),
                    "Note": "Direction reverses after controlling for other city drivers (80% Train)",
                })
            if (p_lin < 0.05) != (p_log < 0.05):
                sign_flip_rows.append({
                    "City": city, "Variable": v, "Discovery_Type": "Significance Disagreement (Linear vs Log-Link)",
                    "Linear_Univar_R": round(u_lin_r, 3), "Linear_Multiv_Beta": round(b_lin, 3), "Linear_P": fmt_p(p_lin),
                    "LogLink_Univar_R": round(u_log_r, 3), "LogLink_Multiv_Beta": round(b_log, 4), "LogLink_P": fmt_p(p_log),
                    "Note": f"Sig in {'Linear only' if p_lin < 0.05 else 'Log-Link only'} (p<0.05, 80% Train)",
                })
            if (u_log_p >= 0.10 and p_log < 0.05) or (u_lin_p >= 0.10 and p_lin < 0.05):
                sign_flip_rows.append({
                    "City": city, "Variable": v, "Discovery_Type": "Hidden / Masked Driver (Univar NS -> Multiv Sig)",
                    "Linear_Univar_R": round(u_lin_r, 3), "Linear_Multiv_Beta": round(b_lin, 3), "Linear_P": fmt_p(p_lin),
                    "LogLink_Univar_R": round(u_log_r, 3), "LogLink_Multiv_Beta": round(b_log, 4), "LogLink_P": fmt_p(p_log),
                    "Note": "Appeared insignificant alone, became significant in full model (80% Train)",
                })

        for v in all_vars:
            if v in valid_vars:
                ur_l, ur2_l, up_l = lin_1v1_map[v]
                ur_g, ur2_g, up_g = log_1v1_map[v]
                one_v_one_cmp_rows.append({
                    "City": city, "Variable": v,
                    "In_Master_12": "Yes" if v in MASTER_VARS else "No (Univar Only)",
                    "Train_Linear_R": round(ur_l, 3), "Train_Linear_R2_%": round(ur2_l * 100, 2), "Linear_P": fmt_p(up_l),
                    "Train_LogLink_Pseudo_R": round(ur_g, 3), "Train_LogLink_R2_%": round(ur2_g * 100, 2), "LogLink_P": fmt_p(up_g),
                    "R2_Diff_Log_minus_Lin_pp": round((ur2_g - ur2_l) * 100, 2),
                })

        X_vif = sm.add_constant(train_df[z_master].values)
        for i, v in enumerate(active_master):
            vif_rows.append({"City": city, "Variable": v, "VIF": round(float(variance_inflation_factor(X_vif, i + 1)), 2)})

        # Evaluate Error by Pollution Regime on 20% Test set
        tmp_te = pd.DataFrame({
            "y": y_te, "pred_lin": pred_te_lin, "pred_log": pred_te_log,
            "regime": [regime_of(val) for val in y_te],
        })
        for reg, g in tmp_te.groupby("regime"):
            rl, ml, _, _, bl = calc_metrics(g["y"], g["pred_lin"])
            rg, mg, _, _, bg = calc_metrics(g["y"], g["pred_log"])
            regime_rows.append({
                "City": city, "PM25_Regime_Test20%": reg, "N_Days": len(g), "Share_%": round(len(g) / n_test * 100, 1),
                "Actual_Mean": round(float(g["y"].mean()), 2),
                "Test_Linear_RMSE": round(rl, 2), "Test_LogLink_RMSE": round(rg, 2),
                "Test_Linear_MAE": round(ml, 2), "Test_LogLink_MAE": round(mg, 2),
                "Test_Linear_Bias": round(bl, 2), "Test_LogLink_Bias": round(bg, 2),
                "Test_Linear_NegPreds": int((g["pred_lin"] < 0).sum()),
                "Winner_RMSE": "Log-Link GLM" if rg < rl else "Linear OLS",
            })

        # Seasonal breakdown across full period (using Train/Test split predictions per row)
        all_preds_lin = np.concatenate([pred_tr_lin, pred_te_lin])
        all_preds_log = np.concatenate([pred_tr_log, pred_te_log])
        all_y = np.concatenate([y_tr, y_te])
        all_months = np.concatenate([train_df["date_dt"].dt.month.values, test_df["date_dt"].dt.month.values])
        tmp_sea = pd.DataFrame({
            "y": all_y, "pred_lin": all_preds_lin, "pred_log": all_preds_log,
            "season": [season_of(m) for m in all_months],
        })
        for sea, g in tmp_sea.groupby("season"):
            rl, ml, _, _, bl = calc_metrics(g["y"], g["pred_lin"])
            rg, mg, _, _, bg = calc_metrics(g["y"], g["pred_log"])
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

        y_all = df_clean[TARGET].values
        prof = {
            "City": city, "N_Rows": n_total, "Train_N": n_train, "Test_N": n_test, "N_Sensors": n_files,
            "Unique_Dates": int(df_clean["date"].nunique()),
            "Date_Min": str(df_clean["date"].min()), "Date_Max": str(df_clean["date"].max()),
            "PM25_Mean": round(float(np.mean(y_all)), 2), "PM25_Median": round(float(np.median(y_all)), 2),
            "PM25_SD": round(float(np.std(y_all, ddof=1)), 2), "PM25_Min": round(float(np.min(y_all)), 2),
            "PM25_Max": round(float(np.max(y_all)), 2), "PM25_Skewness": round(float(skew(y_all)), 3),
            "PM25_Kurtosis": round(float(kurtosis(y_all)), 3),
            "Days_Exceeding_WHO_15_%": round(float(np.mean(y_all > 15) * 100), 1),
            "Days_Exceeding_WHO_25_%": round(float(np.mean(y_all > 25) * 100), 1),
            "Days_Severe_gt150_%": round(float(np.mean(y_all > 150) * 100), 1),
        }
        for v in ["S5P_NO2", "S5P_CO", "S5P_CH4", "S5P_SO2", "S5P_HCHO", "S5P_AAI",
                  "Temp_C", "RH_mean_pct", "Wind_Speed_ms", "PBLH_max_m", "Precipitation_mm",
                  "Built_Up_850m", "Trees_50m", "Cropland_5000m", "Bare_Soil_5000m", "Shrubland_1000m"]:
            if v in df_clean.columns:
                val = float(df_clean[v].mean())
                prof[f"Mean_{v}"] = round(val, 6 if abs(val) < 0.01 else 2)
        profile_rows.append(prof)

    pd.DataFrame(city_perf_rows).to_csv(os.path.join(CMP_ROOT, "01_MODEL_PERFORMANCE_SIDE_BY_SIDE.csv"), index=False)
    pd.DataFrame(feature_cmp_rows).to_csv(os.path.join(CMP_ROOT, "02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv"), index=False)

    cross_rows = []
    for v in MASTER_VARS:
        row = {"Variable": v}
        lin_signs, log_signs = [], []
        for city in CITIES:
            bl = cross_city_beta_linear.get(v, {}).get(city)
            bg = cross_city_beta_loglink.get(v, {}).get(city)
            pg = cross_city_pct_loglink.get(v, {}).get(city)
            sl = "*" if cross_city_sig_linear.get(v, {}).get(city) else ""
            sg = "*" if cross_city_sig_loglink.get(v, {}).get(city) else ""
            row[f"{city}_Lin_Beta"] = f"{bl}{sl}" if bl is not None else ""
            row[f"{city}_Log_PctChg%"] = f"{pg}%{sg}" if pg is not None else ""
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
    pd.DataFrame(sign_flip_rows).to_csv(os.path.join(CMP_ROOT, "05_SIGN_FLIPS_AND_SUPPRESSORS.csv"), index=False)

    vif_wide = pd.DataFrame(vif_rows).pivot(index="Variable", columns="City", values="VIF").reindex(MASTER_VARS).reset_index()
    vif_wide["Max_VIF"] = vif_wide[CITIES].max(axis=1).round(2)
    vif_wide["Any_High_gt10"] = np.where(vif_wide["Max_VIF"] > 10, "YES", "No")
    vif_wide.to_csv(os.path.join(CMP_ROOT, "06_VIF_MULTICOLLINEARITY_SIDE_BY_SIDE.csv"), index=False)

    pd.DataFrame(regime_rows).to_csv(os.path.join(CMP_ROOT, "07_ERROR_BY_POLLUTION_REGIME.csv"), index=False)
    pd.DataFrame(profile_rows).to_csv(os.path.join(CMP_ROOT, "08_CITY_DATA_PROFILES.csv"), index=False)
    pd.DataFrame(seasonal_rows).to_csv(os.path.join(CMP_ROOT, "09_SEASONAL_BIAS_COMPARISON.csv"), index=False)
    pd.DataFrame(split_rows).to_csv(os.path.join(CMP_ROOT, "10_CHRONO_80_20_SPLIT_AND_OVERFITTING.csv"), index=False)

    print(f"Saved all 10 80/20 comparison CSVs to {CMP_ROOT}")


if __name__ == "__main__":
    main()
