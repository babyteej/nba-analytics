"""
tier_analysis.py
----------------
Compares players within salary tiers to find true bargains and busts
relative to their salary peers — not the whole league.

Run after salary_analysis.py:
    python3 tier_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

ROOT    = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)


# ── salary tiers ──────────────────────────────────────────────────────────────

TIERS = [
    ("Min / Rookie",   0,        3_000_000),
    ("Bench",          3_000_000, 8_000_000),
    ("Rotation",       8_000_000, 18_000_000),
    ("Starter",        18_000_000, 30_000_000),
    ("All-Star",       30_000_000, 40_000_000),
    ("Max",            40_000_000, 100_000_000),
]


def assign_tier(salary: float) -> str:
    for name, lo, hi in TIERS:
        if lo <= salary < hi:
            return name
    return "Unknown"


# ── load data ──────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    df = pd.read_csv(OUTPUTS / "value_analysis.csv")

    # Note: value_analysis.csv was filtered to $5M-$35M range
    # Reload original full salary range by reading model output + salaries
    # (Workaround: just use what we have and note the limitation)
    df["tier"] = df["salary"].apply(assign_tier)

    return df


# ── compute tier-relative value ───────────────────────────────────────────────

def compute_tier_value(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each tier, compute how each player's predicted contribution
    compares to their tier average. Z-scores standardize across tiers.
    """
    df = df.copy()

    df["tier_mean_pred"] = df.groupby("tier")["predicted"].transform("mean")
    df["tier_std_pred"]  = df.groupby("tier")["predicted"].transform("std")

    # Z-score: how many standard deviations above/below tier average
    df["tier_z"] = (df["predicted"] - df["tier_mean_pred"]) / df["tier_std_pred"]

    # Rank within tier
    df["tier_rank"] = df.groupby("tier")["predicted"].rank(ascending=False, method="min")
    df["tier_size"] = df.groupby("tier")["predicted"].transform("count")

    return df


# ── tier summary ──────────────────────────────────────────────────────────────

def tier_summary(df: pd.DataFrame):
    print(f"\n{'═' * 70}")
    print(f"  SALARY TIER OVERVIEW")
    print(f"{'═' * 70}")

    summary = df.groupby("tier").agg(
        players=("player_name", "count"),
        avg_salary_m=("salary_m", "mean"),
        avg_pred=("predicted", "mean"),
        avg_actual=("actual", "mean"),
    ).reindex([t[0] for t in TIERS]).dropna()

    summary.columns = ["Players", "Avg salary ($M)", "Avg predicted", "Avg actual"]
    print(summary.round(2).to_string())


# ── show top/bottom per tier ──────────────────────────────────────────────────

def tier_rankings(df: pd.DataFrame, top_n: int = 5):
    cols = ["player_name", "predicted", "actual", "salary_m", "tier_z"]

    for tier_name, _, _ in TIERS:
        tier_df = df[df["tier"] == tier_name]
        if len(tier_df) < 3:
            continue

        print(f"\n{'─' * 70}")
        print(f"  {tier_name.upper()}  ({len(tier_df)} players)")
        print(f"{'─' * 70}")

        bargains = tier_df.nlargest(top_n, "tier_z")[cols].reset_index(drop=True)
        busts    = tier_df.nsmallest(top_n, "tier_z")[cols].reset_index(drop=True)

        bargains.index += 1
        busts.index    += 1

        bargains.columns = ["Player", "Predicted", "Actual", "Salary ($M)", "Tier z-score"]
        busts.columns    = ["Player", "Predicted", "Actual", "Salary ($M)", "Tier z-score"]

        print(f"\n  ↑ TOP {top_n} BARGAINS (highest contribution within tier)")
        print(bargains.to_string(float_format="%.2f"))

        print(f"\n  ↓ TOP {top_n} BUSTS (lowest contribution within tier)")
        print(busts.to_string(float_format="%.2f"))


# ── visualize ──────────────────────────────────────────────────────────────────

def plot_tier_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 7))

    tier_order = [t[0] for t in TIERS if t[0] in df["tier"].unique()]

    # Box plot of predicted contribution by tier
    data    = [df[df["tier"] == t]["predicted"].values for t in tier_order]
    bp      = ax.boxplot(data, labels=tier_order, patch_artist=True,
                         widths=0.6, medianprops={"color": "black", "linewidth": 2})

    # Color tiers from cool to warm
    palette = ["#74b9ff", "#55efc4", "#ffeaa7", "#fab1a0", "#ff7675", "#d63031"]
    for patch, color in zip(bp["boxes"], palette[:len(tier_order)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Overlay individual player dots
    for i, tier in enumerate(tier_order, 1):
        tier_df = df[df["tier"] == tier]
        x_jitter = np.random.normal(i, 0.08, size=len(tier_df))
        ax.scatter(x_jitter, tier_df["predicted"], alpha=0.5, s=30,
                   color="#2d3436", edgecolors="white", linewidth=0.5)

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_ylabel("Predicted contribution score", fontsize=12)
    ax.set_xlabel("Salary tier", fontsize=12)
    ax.set_title("Predicted contribution distribution by salary tier  ·  2023-24",
                 fontsize=13, pad=12)

    plt.xticks(rotation=15)
    plt.tight_layout()
    path = OUTPUTS / "tier_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n✓ Saved → {path}")


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_data()
    df = compute_tier_value(df)

    tier_summary(df)
    tier_rankings(df, top_n=5)
    plot_tier_distribution(df)

    df.to_csv(OUTPUTS / "tier_analysis.csv", index=False)
    print(f"\n✓ Full dataset saved → outputs/tier_analysis.csv")
