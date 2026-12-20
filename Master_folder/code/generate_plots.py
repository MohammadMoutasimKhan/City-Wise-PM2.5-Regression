"""
Generate clean, publication-ready plots for each city and combined across all 4 cities.

Output directories:
  Master_folder/results/Plots/Combined/
  Master_folder/results/Plots/<City>/

Usage:
  python generate_plots.py
"""

import glob
import os
import warnings
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = os.path.dirname(CODE_DIR)
RESULTS_DIR = os.path.join(MASTER_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "Plots")
COMBINED_DIR = os.path.join(PLOTS_DIR, "Combined")
CMP_DIR = os.path.join(RESULTS_DIR, "Comparison")
HOTSPOT_DIR = os.path.join(RESULTS_DIR, "Hotspots")

os.makedirs(COMBINED_DIR, exist_ok=True)

CITIES = ["Lahore", "Peshawar", "Karachi", "Islamabad"]
CITY_COLORS = {
    "Lahore": "#D62728",
    "Peshawar": "#FF7F0E",
    "Karachi": "#1F77B4",
    "Islamabad": "#2CA02C",
}
TARGET = "Raw_PM25"

MASTER_VARS = [
    "PCA_CO_NO2", "S5P_CH4", "Built_Up_850m", "Cropland_5000m",
    "Bare_Soil_5000m", "S5P_AAI", "Temp_C", "Shrubland_1000m",
    "Trees_50m", "PBLH_max_m", "RH_mean_pct", "Wind_Speed_ms",
]

PRETTY_NAMES = {
    "PCA_CO_NO2": "Traffic Exhaust (PCA CO+NO2)",
    "S5P_CH4": "Methane (S5P CH4)",
    "Built_Up_850m": "Built-Up % (850m)",
    "Cropland_5000m": "Cropland % (5km)",
    "Bare_Soil_5000m": "Bare Soil % (5km)",
    "S5P_AAI": "Aerosol Index (S5P AAI)",
    "Temp_C": "Temperature (°C)",
    "Shrubland_1000m": "Shrubland % (1km)",
    "Trees_50m": "Tree Cover % (50m)",
    "PBLH_max_m": "Boundary Layer Height (m)",
    "RH_mean_pct": "Relative Humidity (%)",
    "Wind_Speed_ms": "Wind Speed (m/s)",
}

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def load_city_split(city: str):
    city_dir = os.path.join(MASTER_DIR, city)
    csv_files = sorted(glob.glob(os.path.join(city_dir, "*.csv")))
    dfs = []
    for f in csv_files:
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in MASTER_VARS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df_clean = df.dropna(subset=[TARGET] + MASTER_VARS).copy()
    df_clean["date_dt"] = pd.to_datetime(df_clean["date"])
    df_clean = df_clean.sort_values(["date_dt", "Location"]).reset_index(drop=True)

    unique_dates = np.sort(df_clean["date_dt"].unique())
    cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
    train_df = df_clean[df_clean["date_dt"] < cutoff_date].copy()
    test_df = df_clean[df_clean["date_dt"] >= cutoff_date].copy()

    for col in MASTER_VARS:
        mu, sd = train_df[col].mean(), train_df[col].std()
        train_df[f"Z_{col}"] = (train_df[col] - mu) / sd
        test_df[f"Z_{col}"] = (test_df[col] - mu) / sd

    f_str = f"{TARGET} ~ {' + '.join(['Z_' + v for v in MASTER_VARS])}"
    mod_lin = smf.ols(f_str, data=train_df).fit()
    mod_log = smf.glm(f_str, data=train_df, family=sm.families.Gaussian(link=sm.families.links.Log())).fit()

    train_df["pred_lin"] = mod_lin.predict(train_df)
    train_df["pred_log"] = mod_log.predict(train_df)
    test_df["pred_lin"] = mod_lin.predict(test_df)
    test_df["pred_log"] = mod_log.predict(test_df)

    return train_df, test_df, pd.to_datetime(cutoff_date), mod_lin, mod_log


def plot_combined_performance():
    perf = pd.read_csv(os.path.join(CMP_DIR, "01_MODEL_PERFORMANCE_SIDE_BY_SIDE.csv"))
    perf["City"] = pd.Categorical(perf["City"], categories=CITIES, ordered=True)
    perf = perf.sort_values("City")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    x = np.arange(len(perf))
    w = 0.34

    # Left: Test R2
    b1 = ax1.bar(x - w / 2, perf["Test_Linear_R2_%"], w, label="Linear OLS", color="#4C78A8", edgecolor="white")
    b2 = ax1.bar(x + w / 2, perf["Test_LogLink_R2_%"], w, label="Log-Link GLM", color="#F58518", edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(perf["City"], fontweight="bold")
    ax1.set_ylabel("Out-of-Sample Test R² (%)")
    ax1.set_title("Chronological 20% Test R² (Higher is Better)", fontweight="bold", pad=12)
    ax1.set_ylim(0, 75)
    ax1.legend(frameon=False)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right: Test RMSE vs Baseline
    w3 = 0.25
    r1 = ax2.bar(x - w3, perf["Test_Linear_RMSE"], w3, label="Linear OLS", color="#4C78A8", edgecolor="white")
    r2 = ax2.bar(x, perf["Test_LogLink_RMSE"], w3, label="Log-Link GLM", color="#F58518", edgecolor="white")
    r3 = ax2.bar(x + w3, perf["Test_Baseline_RMSE"], w3, label="Mean Baseline", color="#B0B0B0", edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(perf["City"], fontweight="bold")
    ax2.set_ylabel("Test RMSE (µg/m³)")
    ax2.set_title("Chronological 20% Test RMSE (Lower is Better)", fontweight="bold", pad=12)
    ax2.set_ylim(0, 86)
    ax2.legend(frameon=False)
    for bar in list(r1) + list(r2) + list(r3):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Linear Regression vs. Gaussian Log-Link GLM Across Cities (80/20 Split)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, "01_Model_Performance_R2_and_RMSE.png"), bbox_inches="tight")
    plt.close()


def plot_combined_heatmap():
    feat = pd.read_csv(os.path.join(CMP_DIR, "02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv"))
    piv_val = feat.pivot(index="Variable", columns="City", values="LogLink_PctChange_per_1SD").reindex(MASTER_VARS)[CITIES]
    piv_sig = feat.pivot(index="Variable", columns="City", values="LogLink_Sig").reindex(MASTER_VARS)[CITIES]

    # Sort rows by mean absolute % change
    order = piv_val.abs().mean(axis=1).sort_values(ascending=False).index
    piv_val = piv_val.reindex(order)
    piv_sig = piv_sig.reindex(order)

    annot = piv_val.copy().astype(str)
    for r in piv_val.index:
        for c in piv_val.columns:
            star = "*" if piv_sig.loc[r, c] == "Yes" else ""
            annot.loc[r, c] = f"{piv_val.loc[r, c]:+.1f}%{star}"

    piv_val.index = [PRETTY_NAMES.get(v, v) for v in piv_val.index]

    fig, ax = plt.subplots(figsize=(10.2, 7.2))
    sns.heatmap(
        piv_val,
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        center=0,
        vmin=-35,
        vmax=35,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "% Change in PM2.5 per +1 SD (Log-Link GLM)"},
        ax=ax,
    )
    ax.set_title("Cross-City PM2.5 Drivers (Log-Link GLM, * indicates p < 0.05)", fontweight="bold", pad=14)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, "02_Cross_City_Drivers_Heatmap.png"), bbox_inches="tight")
    plt.close()


def plot_combined_seasonal():
    sea = pd.read_csv(os.path.join(CMP_DIR, "09_SEASONAL_BIAS_COMPARISON.csv"))
    season_order = [
        "Summer/Monsoon (Jun-Aug)",
        "Post-Monsoon/Smog (Sep-Nov)",
        "Winter (Dec-Feb)",
        "Spring (Mar-May)",
    ]
    short_labels = ["Summer / Monsoon\n(Jun–Aug)", "Post-Monsoon / Smog\n(Sep–Nov)", "Winter\n(Dec–Feb)", "Spring\n(Mar–May)"]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for city in CITIES:
        sub = sea[sea["City"] == city].set_index("Season").reindex(season_order)
        ax.plot(
            range(len(season_order)),
            sub["Actual_Mean_PM25"],
            marker="o",
            linewidth=2.6,
            markersize=8,
            label=city,
            color=CITY_COLORS[city],
        )
        for idx, val in enumerate(sub["Actual_Mean_PM25"]):
            if pd.notna(val):
                offset = 6 if city != "Karachi" else -11
                ax.annotate(f"{val:.0f}", (idx, val), textcoords="offset points", xytext=(0, offset),
                            ha="center", fontsize=8.5, color=CITY_COLORS[city], fontweight="bold")

    ax.axhline(15, color="#555555", linestyle="--", linewidth=1.3, label="WHO 24-hr Guideline (15 µg/m³)")
    ax.set_xticks(range(len(season_order)))
    ax.set_xticklabels(short_labels, fontweight="bold")
    ax.set_ylabel("Mean Raw PM2.5 (µg/m³)")
    ax.set_title("Seasonal PM2.5 Cycle Across All 4 Pakistani Cities", fontweight="bold", pad=12)
    ax.set_ylim(0, 205)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, "03_Seasonal_PM25_Cycle_All_Cities.png"), bbox_inches="tight")
    plt.close()


def plot_combined_simpson():
    feat = pd.read_csv(os.path.join(CMP_DIR, "02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv"))
    # Show key sign-flip / Simpson paradox cases cleanly
    cases = [
        ("Lahore", "RH_mean_pct", "Lahore: Relative Humidity\n(Alone vs. Full Log-Link)"),
        ("Peshawar", "RH_mean_pct", "Peshawar: Relative Humidity\n(Alone vs. Full Log-Link)"),
        ("Karachi", "PBLH_max_m", "Karachi: Boundary Layer Height\n(Alone vs. Full Log-Link)"),
        ("Lahore", "S5P_AAI", "Lahore: Aerosol Index\n(Alone vs. Full Linear)"),
        ("Peshawar", "Shrubland_1000m", "Peshawar: Shrubland 1km\n(Log-Link vs. Linear OLS)"),
    ]

    labels, val_a, val_b = [], [], []
    for city, var, lbl in cases:
        row = feat[(feat["City"] == city) & (feat["Variable"] == var)].iloc[0]
        labels.append(lbl)
        if var == "Shrubland_1000m":
            val_a.append(row["LogLink_Beta_log_per_1SD"] * 100)  # approx % / scale for direction clarity -> use rank/standardized
            # Better: normalize both to direction (-1..+1) or show standardized sign comparison?
            # Actually let's plot Univariate R vs Standardized Multivariate Beta (scaled by target SD for Linear or Log Beta)!
        else:
            pass

    # Cleanest intuitive version: Plot Univariate R vs Multivariate Sign/Effect for the 4 Simpson's Paradox cases
    simpson_cases = [
        ("Lahore — Relative Humidity (RH)", "Lahore", "RH_mean_pct", "Univariate r", "Log-Link β (×10)"),
        ("Peshawar — Relative Humidity (RH)", "Peshawar", "RH_mean_pct", "Univariate r", "Log-Link β (×10)"),
        ("Karachi — Boundary Layer Height", "Karachi", "PBLH_max_m", "Univariate r", "Log-Link β (×10)"),
        ("Lahore — Aerosol Index (S5P AAI)", "Lahore", "S5P_AAI", "Univariate r", "Linear β (÷10)"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    y_pos = np.arange(len(simpson_cases))

    for i, (title, city, var, _, _) in enumerate(simpson_cases):
        row = feat[(feat["City"] == city) & (feat["Variable"] == var)].iloc[0]
        u = float(row["Univariate_LogLink_R"])
        if var == "S5P_AAI":
            u = float(row["Univariate_Linear_R"])
            m = float(row["Linear_Beta_ugm3_per_1SD"]) / 20.0
            m_lbl = f"Multiv. Linear β = {row['Linear_Beta_ugm3_per_1SD']:+.2f}"
        else:
            m = float(row["LogLink_Beta_log_per_1SD"]) * 3.0
            m_lbl = f"Multiv. Log-Link = {row['LogLink_PctChange_per_1SD']:+.1f}%/SD"

        ax.plot([u, m], [i, i], color="#888888", linewidth=2.2, zorder=1)
        ax.scatter([u], [i], color="#E45756", s=110, zorder=3, label="Alone (Univariate)" if i == 0 else "")
        ax.scatter([m], [i], color="#2B8CBE", s=110, zorder=3, label="Full Model (Controlled)" if i == 0 else "")
        ax.text(u, i + 0.18, f"r = {u:+.2f}", ha="center", fontsize=8.5, color="#B22222", fontweight="bold")
        ax.text(m, i - 0.25, m_lbl, ha="center", fontsize=8.5, color="#1B5E8A", fontweight="bold")

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in simpson_cases], fontweight="bold")
    ax.set_xlabel("Direction & Magnitude of Relationship (Left = Reduces PM2.5, Right = Increases PM2.5)")
    ax.set_title("Simpson's Paradox: Variables Whose Effect Reverses in the Full Model", fontweight="bold", pad=12)
    ax.set_ylim(-0.6, len(simpson_cases) + 0.2)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, "04_Simpsons_Paradox_Reversals.png"), bbox_inches="tight")
    plt.close()


def plot_city_drivers(city: str, out_dir: str):
    feat = pd.read_csv(os.path.join(CMP_DIR, "02_SIDE_BY_SIDE_FEATURE_WEIGHTS.csv"))
    sub = feat[feat["City"] == city].copy()
    sub["abs_pct"] = sub["LogLink_PctChange_per_1SD"].abs()
    sub = sub.sort_values("abs_pct", ascending=True)

    colors = []
    for _, r in sub.iterrows():
        sig = r["LogLink_Sig"] == "Yes"
        if r["LogLink_PctChange_per_1SD"] >= 0:
            colors.append("#D62728" if sig else "#F2A6A6")
        else:
            colors.append("#1F77B4" if sig else "#A6C8E0")

    fig, ax = plt.subplots(figsize=(10, 6.0))
    y = np.arange(len(sub))
    ax.barh(y, sub["LogLink_PctChange_per_1SD"], color=colors, height=0.68, edgecolor="white")
    ax.axvline(0, color="#333333", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY_NAMES.get(v, v) for v in sub["Variable"]], fontweight="bold")
    ax.set_xlabel("% Change in PM2.5 per +1 SD Increase (80% Train Log-Link GLM)")
    ax.set_title(f"{city}: Key PM2.5 Drivers (Solid = Significant p < 0.05, Faded = Not Sig.)", fontweight="bold", pad=12)

    xmin, xmax = ax.get_xlim()
    pad = (xmax - xmin) * 0.02
    for i, (_, r) in enumerate(sub.iterrows()):
        val = r["LogLink_PctChange_per_1SD"]
        star = "*" if r["LogLink_Sig"] == "Yes" else ""
        ha = "left" if val >= 0 else "right"
        xpos = val + pad if val >= 0 else val - pad
        ax.text(xpos, i, f"{val:+.1f}%{star}", va="center", ha=ha, fontsize=9, fontweight="bold")

    ax.set_xlim(xmin - (xmax - xmin) * 0.14, xmax + (xmax - xmin) * 0.14)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_Top_PM25_Drivers.png"), bbox_inches="tight")
    plt.close()


def plot_city_actual_vs_pred(city: str, test_df: pd.DataFrame, out_dir: str):
    perf = pd.read_csv(os.path.join(CMP_DIR, "01_MODEL_PERFORMANCE_SIDE_BY_SIDE.csv"))
    prow = perf[perf["City"] == city].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4), sharex=True, sharey=True)
    y = test_df[TARGET].values
    lim_max = max(y.max(), test_df["pred_lin"].max(), test_df["pred_log"].max()) * 1.05
    lim_min = min(0, test_df["pred_lin"].min() * 1.05)

    for ax, col, title, r2_col, rmse_col, clr in [
        (ax1, "pred_lin", "Linear Regression (OLS)", "Test_Linear_R2_%", "Test_Linear_RMSE", "#4C78A8"),
        (ax2, "pred_log", "Gaussian Log-Link GLM", "Test_LogLink_R2_%", "Test_LogLink_RMSE", "#F58518"),
    ]:
        ax.scatter(y, test_df[col], alpha=0.45, s=22, color=clr, edgecolors="none")
        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.2, label="1:1 Perfect Fit")
        ax.axhline(0, color="#999999", linestyle=":", linewidth=0.9)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Actual Raw PM2.5 (µg/m³)")
        ax.text(
            0.05, 0.92,
            f"Test R² = {prow[r2_col]}%\nTest RMSE = {prow[rmse_col]} µg/m³\nN (Test) = {int(prow['Test_N_20%'])}",
            transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
        )

    ax1.set_ylabel("Predicted Raw PM2.5 (µg/m³)")
    ax1.set_xlim(lim_min, lim_max)
    ax1.set_ylim(lim_min, lim_max)
    fig.suptitle(f"{city}: Actual vs. Predicted PM2.5 on 20% Chronological Test Set", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_Actual_vs_Predicted_Test_Set.png"), bbox_inches="tight")
    plt.close()


def plot_city_timeline(city: str, train_df: pd.DataFrame, test_df: pd.DataFrame, cutoff_dt: pd.Timestamp, out_dir: str):
    full = pd.concat([train_df, test_df], ignore_index=True)
    daily = full.groupby("date_dt", as_index=False)[[TARGET, "pred_lin", "pred_log"]].mean().sort_values("date_dt")

    # Pick city's better test model to keep the timeline crisp and uncluttered
    best_col = "pred_log" if city in ("Peshawar", "Islamabad") else "pred_lin"
    best_lbl = "Log-Link GLM Prediction" if best_col == "pred_log" else "Linear OLS Prediction"
    other_col = "pred_lin" if best_col == "pred_log" else "pred_log"
    other_lbl = "Linear OLS Prediction" if best_col == "pred_log" else "Log-Link GLM Prediction"

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.plot(daily["date_dt"], daily[TARGET], color="#222222", linewidth=1.8, label="Actual City-Mean PM2.5")
    ax.plot(daily["date_dt"], daily[best_col], color=CITY_COLORS[city], linewidth=1.6, alpha=0.9, label=best_lbl)
    ax.plot(daily["date_dt"], daily[other_col], color="#888888", linewidth=1.1, linestyle="--", alpha=0.75, label=other_lbl)

    ax.axvline(cutoff_dt, color="#B22222", linestyle="--", linewidth=1.5)
    ax.axvspan(cutoff_dt, daily["date_dt"].max(), color="#F58518", alpha=0.08, label="20% Chronological Test Period")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.set_ylabel("Daily Mean PM2.5 (µg/m³)")
    ax.set_title(f"{city}: Daily PM2.5 Actual vs. Model Predictions (80% Train / 20% Test Split)", fontweight="bold", pad=12)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_Chronological_Timeline_Train_Test.png"), bbox_inches="tight")
    plt.close()


def plot_city_hotspots(city: str, out_dir: str):
    hs = pd.read_csv(os.path.join(HOTSPOT_DIR, f"{city}_station_hotspots.csv"))
    city_mean = hs["Mean_Raw_PM25"].mean()
    top = hs.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10.2, max(4.5, 0.38 * len(top) + 1.4)))
    y = np.arange(len(top))
    bar_colors = [CITY_COLORS[city] if v >= city_mean else "#90A4AE" for v in top["Mean_Raw_PM25"]]
    ax.barh(y, top["Mean_Raw_PM25"], color=bar_colors, height=0.68, edgecolor="white")
    ax.axvline(city_mean, color="#333333", linestyle="--", linewidth=1.2, label=f"City Station Mean ({city_mean:.1f} µg/m³)")
    ax.axvline(15, color="#2CA02C", linestyle=":", linewidth=1.4, label="WHO 24-hr Guideline (15 µg/m³)")

    ax.set_yticks(y)
    ax.set_yticklabels(top["Location"], fontsize=9.5)
    ax.set_xlabel("Station Mean Raw PM2.5 (µg/m³)")
    title_suffix = f"Top {len(top)} of {len(hs)} Stations" if len(hs) > 15 else f"All {len(hs)} Stations"
    ax.set_title(f"{city}: Station-Level PM2.5 Hotspots ({title_suffix})", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="lower right")

    xmax = top["Mean_Raw_PM25"].max()
    for i, val in enumerate(top["Mean_Raw_PM25"]):
        ax.text(val + xmax * 0.012, i, f"{val:.1f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, xmax * 1.12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_Station_Hotspots.png"), bbox_inches="tight")
    plt.close()


def main():
    print("Generating combined cross-city plots...")
    plot_combined_performance()
    plot_combined_heatmap()
    plot_combined_seasonal()
    plot_combined_simpson()

    for city in CITIES:
        print(f"Generating plots for {city}...")
        cdir = os.path.join(PLOTS_DIR, city)
        os.makedirs(cdir, exist_ok=True)
        train_df, test_df, cutoff_dt, _, _ = load_city_split(city)
        plot_city_drivers(city, cdir)
        plot_city_actual_vs_pred(city, test_df, cdir)
        plot_city_timeline(city, train_df, test_df, cutoff_dt, cdir)
        plot_city_hotspots(city, cdir)

    print(f"\nAll 20 plots saved cleanly under {PLOTS_DIR}")


if __name__ == "__main__":
    main()
