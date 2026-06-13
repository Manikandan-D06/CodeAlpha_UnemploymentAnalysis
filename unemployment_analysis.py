"""
============================================================
CodeAlpha Data Science Internship — Task 2
Unemployment Analysis with Python
============================================================
Author  : MANIKANDAN D
Date    : June 2026
Dataset : unemployment_rate.csv (CodeAlpha provided dataset)
============================================================
"""

# ─── Imports ────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

# ─── Global Style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#c9d1d9",
    "axes.titlecolor":   "#f0f6fc",
    "text.color":        "#c9d1d9",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "figure.dpi":        150,
    "font.family":       "DejaVu Sans",
})

PALETTE   = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657",
             "#79c0ff", "#56d364", "#ff7b72", "#bc8cff", "#ffa657"]
ACCENT    = "#58a6ff"
DANGER    = "#f78166"
SUCCESS   = "#3fb950"
HIGHLIGHT = "#ffa657"

# ─── 1. LOAD & INSPECT DATA ─────────────────────────────────────────────────
print("=" * 60)
print(" UNEMPLOYMENT ANALYSIS — CodeAlpha Task 2")
print("=" * 60)

# ── Update path if your CSV has a different name ──────────────────────────
DATA_PATH = "unemployment_rate.csv"

try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    # Fallback: synthetic demo data so the script runs end-to-end
    print(f"\n[INFO] '{DATA_PATH}' not found — generating synthetic demo data.\n"
          "       Replace DATA_PATH with the actual file path to analyse real data.\n")
    np.random.seed(42)
    states = [
        "Andhra Pradesh", "Bihar", "Delhi", "Gujarat", "Haryana",
        "Karnataka", "Kerala", "Maharashtra", "Punjab", "Rajasthan",
        "Tamil Nadu", "Telangana", "Uttar Pradesh", "West Bengal",
    ]
    date_range = pd.date_range("2019-01-31", "2021-12-31", freq="ME")
    rows = []
    for state in states:
        base = np.random.uniform(4, 10)
        for d in date_range:
            month_idx = (d.year - 2019) * 12 + d.month
            covid_spike = 0
            if 2020 <= d.year <= 2021 and d.month in range(4, 10):
                covid_spike = np.random.uniform(8, 25)
            seasonal = 1.5 * np.sin(2 * np.pi * d.month / 12)
            noise     = np.random.normal(0, 0.8)
            rate      = max(0, base + seasonal + noise + covid_spike)
            rows.append({
                "Region":             state,
                "Date":               d,
                "Estimated Unemployment Rate (%)": round(rate, 2),
                "Estimated Employed":  int(np.random.uniform(500_000, 5_000_000)),
                "Estimated Labour Participation Rate (%)": round(
                    np.random.uniform(35, 55), 2),
                "Area":               np.random.choice(["Rural", "Urban"]),
            })
    df = pd.DataFrame(rows)

print(f"\n{'─'*40}")
print("DATASET OVERVIEW")
print(f"{'─'*40}")
print(f"Shape         : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Columns       : {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head().to_string(index=False))

# ─── 2. DATA CLEANING & PREPROCESSING ───────────────────────────────────────
print(f"\n{'─'*40}")
print("DATA CLEANING")
print(f"{'─'*40}")

df.columns = df.columns.str.strip()

# Standardise column names (handles slight variations in the CodeAlpha CSV)
rename_map = {}
for col in df.columns:
    lc = col.lower()
    if "region" in lc or "state" in lc:
        rename_map[col] = "Region"
    elif "date" in lc:
        rename_map[col] = "Date"
    elif "unemployment" in lc and "rate" in lc:
        rename_map[col] = "Unemployment_Rate"
    elif "employed" in lc and "estimated" in lc:
        rename_map[col] = "Employed"
    elif "labour" in lc or "labor" in lc:
        rename_map[col] = "Labour_Participation_Rate"
    elif "area" in lc:
        rename_map[col] = "Area"
df.rename(columns=rename_map, inplace=True)

# Ensure Date column is datetime
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
df.dropna(subset=["Date"], inplace=True)
df.sort_values("Date", inplace=True)
df.reset_index(drop=True, inplace=True)

# Drop full duplicates
before = len(df)
df.drop_duplicates(inplace=True)
print(f"Duplicates removed : {before - len(df)}")

# Check missing values
missing = df.isnull().sum()
print(f"\nMissing values:\n{missing[missing > 0].to_string() if missing.any() else '  None — dataset is clean ✓'}")

# Fill numeric NaN with column median (robust to outliers)
num_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Feature engineering
df["Year"]      = df["Date"].dt.year
df["Month"]     = df["Date"].dt.month
df["Month_Name"]= df["Date"].dt.strftime("%b")
df["Quarter"]   = df["Date"].dt.quarter
df["YearQuarter"]= df["Date"].dt.to_period("Q").astype(str)

# Covid flag: April 2020 → December 2021
df["Covid_Period"] = (
    (df["Date"] >= "2020-04-01") & (df["Date"] <= "2021-12-31")
).astype(int)

print(f"\nCleaned shape  : {df.shape}")
print(f"Date range     : {df['Date'].min().date()}  →  {df['Date'].max().date()}")

# ─── 3. EXPLORATORY DATA ANALYSIS ───────────────────────────────────────────
print(f"\n{'─'*40}")
print("EXPLORATORY DATA ANALYSIS")
print(f"{'─'*40}")

desc = df["Unemployment_Rate"].describe()
print(f"\nUnemployment Rate (%) — summary statistics:")
for k, v in desc.items():
    print(f"  {k:8s}: {v:.2f}")

# Correlation matrix
print("\nCorrelation matrix (numeric columns):")
corr = df[num_cols].corr()
print(corr.round(2).to_string())

# ─── 4. VISUALISATIONS ──────────────────────────────────────────────────────

# ── 4a. Monthly national average trend ──────────────────────────────────────
monthly_avg = df.groupby("Date")["Unemployment_Rate"].mean().reset_index()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(monthly_avg["Date"], monthly_avg["Unemployment_Rate"],
        color=ACCENT, linewidth=2, zorder=3)
ax.fill_between(monthly_avg["Date"], monthly_avg["Unemployment_Rate"],
                alpha=0.15, color=ACCENT)

# Covid shading
covid_start = pd.Timestamp("2020-04-01")
covid_end   = monthly_avg["Date"].max()
ax.axvspan(covid_start, covid_end, color=DANGER, alpha=0.07, label="Covid-19 period")
ax.axvline(covid_start, color=DANGER, linestyle="--", linewidth=1.2, alpha=0.8)
ax.text(covid_start, ax.get_ylim()[1] * 0.95, "  COVID-19\n  Lockdown →",
        color=DANGER, fontsize=8, va="top")

ax.set_title("National Average Unemployment Rate Over Time", fontsize=14, pad=14)
ax.set_xlabel("Date")
ax.set_ylabel("Unemployment Rate (%)")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.legend(framealpha=0.3)
ax.grid(True, axis="y")
plt.tight_layout()
plt.savefig("01_national_trend.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] 01_national_trend.png")

# ── 4b. Pre-Covid vs Covid comparison (box plot) ─────────────────────────────
df["Period"] = df["Covid_Period"].map({0: "Pre-Covid\n(< Apr 2020)",
                                        1: "Covid Era\n(Apr 2020 – Dec 2021)"})

fig, ax = plt.subplots(figsize=(8, 5))
order = ["Pre-Covid\n(< Apr 2020)", "Covid Era\n(Apr 2020 – Dec 2021)"]
colors = [SUCCESS, DANGER]
for i, (period, color) in enumerate(zip(order, colors)):
    data = df[df["Period"] == period]["Unemployment_Rate"]
    bp = ax.boxplot(data, positions=[i], widths=0.45,
                    patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=0.4, color=color),
                    medianprops=dict(color="white", linewidth=2),
                    whiskerprops=dict(color=color),
                    capprops=dict(color=color),
                    flierprops=dict(marker="o", color=color, alpha=0.5, markersize=3))

ax.set_xticks([0, 1])
ax.set_xticklabels(order, fontsize=10)
ax.set_ylabel("Unemployment Rate (%)")
ax.set_title("Unemployment Rate: Pre-Covid vs Covid Era", fontsize=13)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.grid(True, axis="y")
plt.tight_layout()
plt.savefig("02_precovid_vs_covid.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] 02_precovid_vs_covid.png")

# ── 4c. Region-wise average unemployment (horizontal bar) ────────────────────
if "Region" in df.columns:
    region_avg = (df.groupby("Region")["Unemployment_Rate"]
                    .mean()
                    .sort_values(ascending=True))

    fig, ax = plt.subplots(figsize=(10, max(5, len(region_avg) * 0.45)))
    bar_colors = [DANGER if v >= region_avg.quantile(0.75) else
                  (HIGHLIGHT if v >= region_avg.median() else SUCCESS)
                  for v in region_avg.values]
    bars = ax.barh(region_avg.index, region_avg.values,
                   color=bar_colors, edgecolor="none", height=0.6)
    for bar, val in zip(bars, region_avg.values):
        ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8, color="#c9d1d9")

    ax.set_xlabel("Average Unemployment Rate (%)")
    ax.set_title("Average Unemployment Rate by Region", fontsize=13)
    ax.axvline(region_avg.mean(), color=ACCENT, linestyle="--",
               linewidth=1.2, label=f"National avg: {region_avg.mean():.1f}%")
    ax.legend(framealpha=0.3)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    plt.tight_layout()
    plt.savefig("03_region_unemployment.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[Saved] 03_region_unemployment.png")

# ── 4d. Seasonal / monthly pattern ──────────────────────────────────────────
month_order = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
seasonal = (df.groupby("Month_Name")["Unemployment_Rate"]
              .mean()
              .reindex(month_order))

fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(seasonal.index, seasonal.values,
       color=[ACCENT if v == seasonal.max() else "#30363d" for v in seasonal.values],
       edgecolor="none", width=0.6)
ax.plot(seasonal.index, seasonal.values, color=HIGHLIGHT,
        marker="o", linewidth=1.5, markersize=5, zorder=5)
ax.set_title("Seasonal Pattern: Average Unemployment Rate by Month", fontsize=13)
ax.set_ylabel("Avg Unemployment Rate (%)")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.grid(True, axis="y")
plt.tight_layout()
plt.savefig("04_seasonal_pattern.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] 04_seasonal_pattern.png")

# ── 4e. Heatmap — Region × Year ─────────────────────────────────────────────
if "Region" in df.columns:
    heat_data = df.pivot_table(
        index="Region", columns="Year",
        values="Unemployment_Rate", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(10, max(5, len(heat_data) * 0.55)))
    sns.heatmap(heat_data, ax=ax, cmap="RdYlGn_r", annot=True,
                fmt=".1f", linewidths=0.4,
                cbar_kws={"label": "Avg Unemployment Rate (%)", "shrink": 0.8},
                annot_kws={"size": 8})
    ax.set_title("Unemployment Rate Heatmap: Region × Year", fontsize=13)
    ax.set_xlabel("Year")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig("05_heatmap_region_year.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[Saved] 05_heatmap_region_year.png")

# ── 4f. Correlation heatmap ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap="coolwarm", center=0,
            annot=True, fmt=".2f", linewidths=0.4,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=13)
plt.tight_layout()
plt.savefig("06_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("[Saved] 06_correlation_heatmap.png")

# ── 4g. Area-wise (Rural vs Urban) comparison ────────────────────────────────
if "Area" in df.columns:
    area_trend = (df.groupby(["Date", "Area"])["Unemployment_Rate"]
                    .mean().reset_index())

    fig, ax = plt.subplots(figsize=(14, 5))
    area_colors = {"Rural": SUCCESS, "Urban": ACCENT}
    for area, grp in area_trend.groupby("Area"):
        ax.plot(grp["Date"], grp["Unemployment_Rate"],
                label=area, color=area_colors.get(area, HIGHLIGHT), linewidth=2)
        ax.fill_between(grp["Date"], grp["Unemployment_Rate"],
                        alpha=0.08, color=area_colors.get(area, HIGHLIGHT))

    ax.axvspan(covid_start, area_trend["Date"].max(),
               color=DANGER, alpha=0.07, label="Covid-19 period")
    ax.set_title("Unemployment Rate: Rural vs Urban Over Time", fontsize=13)
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_xlabel("Date")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    ax.legend(framealpha=0.3)
    ax.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig("07_rural_vs_urban.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[Saved] 07_rural_vs_urban.png")

# ─── 5. STATISTICAL TESTS ───────────────────────────────────────────────────
print(f"\n{'─'*40}")
print("STATISTICAL ANALYSIS")
print(f"{'─'*40}")

pre_covid  = df[df["Covid_Period"] == 0]["Unemployment_Rate"]
post_covid = df[df["Covid_Period"] == 1]["Unemployment_Rate"]

t_stat, p_value = stats.ttest_ind(pre_covid, post_covid, equal_var=False)
print(f"\nWelch's t-test (Pre-Covid vs Covid Era):")
print(f"  t-statistic : {t_stat:.4f}")
print(f"  p-value     : {p_value:.6f}")
print(f"  Conclusion  : {'Statistically significant difference ✓' if p_value < 0.05 else 'No significant difference'}")

print(f"\nMean unemployment rates:")
print(f"  Pre-Covid  : {pre_covid.mean():.2f}%")
print(f"  Covid Era  : {post_covid.mean():.2f}%")
print(f"  Δ increase : +{post_covid.mean() - pre_covid.mean():.2f} percentage points")

# ─── 6. KEY INSIGHTS ────────────────────────────────────────────────────────
print(f"\n{'─'*40}")
print("KEY INSIGHTS")
print(f"{'─'*40}")

if "Region" in df.columns:
    top_region    = df.groupby("Region")["Unemployment_Rate"].mean().idxmax()
    bottom_region = df.groupby("Region")["Unemployment_Rate"].mean().idxmin()
    print(f"\n● Highest avg unemployment  : {top_region}")
    print(f"● Lowest  avg unemployment  : {bottom_region}")

peak_row = monthly_avg.loc[monthly_avg["Unemployment_Rate"].idxmax()]
print(f"● National peak             : {peak_row['Unemployment_Rate']:.1f}% in "
      f"{peak_row['Date'].strftime('%B %Y')}")
print(f"● Covid-19 impact           : +{post_covid.mean() - pre_covid.mean():.2f} pp rise in avg rate")
print(f"● Overall data range        : {df['Unemployment_Rate'].min():.1f}% – "
      f"{df['Unemployment_Rate'].max():.1f}%")

print(f"\n{'='*60}")
print(" Analysis complete. All charts saved as PNG files.")
print("="*60)