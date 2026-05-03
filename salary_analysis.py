"""
salary_analysis.py
------------------
Pulls NBA salary data, merges with predicted contribution scores,
and identifies the most undervalued and overvalued players.

Run: python3 salary_analysis.py
"""

import time
import pickle
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from bs4 import BeautifulSoup
from pathlib import Path

ROOT      = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS    = ROOT / "models"
OUTPUTS   = ROOT / "outputs"
RAW       = ROOT / "data" / "raw"
OUTPUTS.mkdir(exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


# ── scrape hoopshype salaries ──────────────────────────────────────────────────
def scrape_salaries(season_year: int = 2024) -> pd.DataFrame:
    csv_path = ROOT / "data" / "raw" / f"salaries_{season_year - 1}_{str(season_year)[2:]}.csv"
    print(f"Loading salaries from {csv_path}...")
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["player_name"])
    print(f"  → {len(df)} player salaries loaded")
    return df[["player_name", "salary", "season"]]

  
# ── name matching ──────────────────────────────────────────────────────────────

def normalize_name(s: pd.Series) -> pd.Series:
    return (
        s.str.lower()
         .str.replace(r"[^a-z\s]", "", regex=True)
         .str.strip()
    )


# ── merge salaries with predictions ───────────────────────────────────────────

def build_value_dataset(season: str = "2023-24") -> pd.DataFrame:
    # Load model and data
    df    = pd.read_csv(PROCESSED / "model_dataset.csv")
    model = pickle.load(open(MODELS / "ridge_model.pkl", "rb"))

    meta  = ["player_name", "season", "target"]
    feats = [c for c in df.columns if c not in meta]
    X     = df[feats].fillna(df[feats].median())

    df["predicted"] = model.predict(X)

    # Filter to target season and min minutes
    season_df = df[(df["season"] == season) & (df["min"] >= 20)].copy()

    # Pull salaries
    year      = int(season.split("-")[0]) + 1
    salary_df = scrape_salaries(year)

    # Normalize names for matching
    season_df["_key"] = normalize_name(season_df["player_name"])
    salary_df["_key"] = normalize_name(salary_df["player_name"])

    merged = season_df.merge(salary_df[["_key", "salary"]], on="_key", how="inner")
    merged = merged.drop(columns=["_key"])

    print(f"\nMatched {len(merged)} players with salary data")
    salary_df = scrape_salaries(year)
    salary_df = salary_df.drop_duplicates(subset=["player_name"])
    return merged


# ── value metrics ──────────────────────────────────────────────────────────────

def compute_value_metrics(df: pd.DataFrame) -> pd.DataFrame:
    # Salary in millions for readability
    df["salary_m"] = df["salary"] / 1_000_000

    # Points of predicted contribution per $1M
    df["value_ratio"] = df["predicted"] / df["salary_m"]

    # Expected salary based on predicted contribution
    # Fit a simple linear relationship: salary ~ predicted
    from sklearn.linear_model import LinearRegression
    mask    = df["predicted"] > 0
    X_fit   = df.loc[mask, "predicted"].values.reshape(-1, 1)
    y_fit   = df.loc[mask, "salary_m"].values
    lr      = LinearRegression().fit(X_fit, y_fit)

    df["expected_salary_m"] = lr.predict(df["predicted"].values.reshape(-1, 1))
    df["surplus_value_m"]   = df["expected_salary_m"] - df["salary_m"]
    # Positive surplus = underpaid (getting more than their salary implies)
    # Negative surplus = overpaid

    return df


# ── plots ──────────────────────────────────────────────────────────────────────

def plot_value_scatter(df: pd.DataFrame, season: str):
    fig, ax = plt.subplots(figsize=(12, 8))

    # Color by surplus value
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in df["surplus_value_m"]]
    ax.scatter(df["predicted"], df["salary_m"], c=colors, alpha=0.7, s=60, edgecolors="white", linewidth=0.5)

    # Trend line
    x_range = np.linspace(df["predicted"].min(), df["predicted"].max(), 100)
    from sklearn.linear_model import LinearRegression
    mask  = df["predicted"] > 0
    lr    = LinearRegression().fit(df.loc[mask, "predicted"].values.reshape(-1, 1), df.loc[mask, "salary_m"].values)
    ax.plot(x_range, lr.predict(x_range.reshape(-1, 1)), "k--", alpha=0.4, linewidth=1.5, label="Expected salary")

    # Label top undervalued and overvalued
    top_under = df.nlargest(8, "surplus_value_m")
    top_over  = df.nsmallest(8, "surplus_value_m")

    for _, row in pd.concat([top_under, top_over]).iterrows():
        ax.annotate(
            row["player_name"].split()[-1],  # last name only to avoid clutter
            (row["predicted"], row["salary_m"]),
            fontsize=7.5,
            xytext=(4, 4),
            textcoords="offset points",
            color="#222",
        )

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}M"))
    ax.set_xlabel("Predicted contribution score", fontsize=12)
    ax.set_ylabel("2023-24 salary", fontsize=12)
    ax.set_title(f"NBA player value map  ·  {season}\nGreen = underpaid  |  Red = overpaid", fontsize=13)
    ax.legend(fontsize=10)

    plt.tight_layout()
    path = OUTPUTS / f"value_scatter_{season.replace('-','_')}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✓ Saved → {path}")


def print_value_tables(df: pd.DataFrame, top_n: int = 15):
    cols = ["player_name", "predicted", "actual", "salary_m", "surplus_value_m"]
    # Rename actual col if needed
    if "target" in df.columns and "actual" not in df.columns:
        df = df.rename(columns={"target": "actual"})

    display_cols = ["player_name", "predicted", "actual", "salary_m", "surplus_value_m"]
    display_cols = [c for c in display_cols if c in df.columns]

    under = df.nlargest(top_n, "surplus_value_m")[display_cols].reset_index(drop=True)
    over  = df.nsmallest(top_n, "surplus_value_m")[display_cols].reset_index(drop=True)

    under.index += 1
    over.index  += 1

    under.columns = ["Player", "Predicted", "Actual", "Salary ($M)", "Surplus ($M)"]
    over.columns  = ["Player", "Predicted", "Actual", "Salary ($M)", "Surplus ($M)"]

    print(f"\n{'═' * 60}")
    print(f"  TOP {top_n} MOST UNDERVALUED PLAYERS (underpaid relative to contribution)")
    print(f"{'═' * 60}")
    print(under.to_string(float_format="%.2f"))

    print(f"\n{'═' * 60}")
    print(f"  TOP {top_n} MOST OVERVALUED PLAYERS (overpaid relative to contribution)")
    print(f"{'═' * 60}")
    print(over.to_string(float_format="%.2f"))


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEASON = "2023-24"

    df = build_value_dataset(SEASON)
    df = compute_value_metrics(df)
    df = df.rename(columns={"target": "actual"})

    print_value_tables(df, top_n=15)
    plot_value_scatter(df, SEASON)

    # Save for further analysis
    df.to_csv(OUTPUTS / "value_analysis.csv", index=False)
    print(f"\n✓ Full dataset saved → outputs/value_analysis.csv")
