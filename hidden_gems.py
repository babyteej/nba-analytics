"""
hidden_gems.py
--------------
Identifies undervalued players on bad teams — players whose predicted
contribution is high but whose actual e_net_rating got dragged down by
team context. These are buy-low targets for contending teams.

Run after team_context.py:
    python3 hidden_gems.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT    = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

# ── thresholds ─────────────────────────────────────────────────────────────────

BAD_TEAM_WIN_CAP   = 35      # teams under this many wins = "bad"
GOOD_TEAM_WIN_FLOOR = 50      # teams at or above this = "good"
PREDICTED_FLOOR    = 3.0     # solid starter level by predicted score
MIN_MPG            = 20      # avoid role player noise


# ── load ───────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    df = pd.read_csv(OUTPUTS / "team_context.csv")
    return df


# ── hidden gems on bad teams ───────────────────────────────────────────────────

def find_hidden_gems(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    Players on bad teams with high predicted scores whose actual got crushed
    by team context. The bigger the negative context premium, the more
    severely the bad team is hiding them.
    """
    mask = (
        (df["w"] < BAD_TEAM_WIN_CAP) &
        (df["predicted"] >= PREDICTED_FLOOR) &
        (df["min"] >= MIN_MPG) &
        (df["context_premium"] < 0)
    )

    gems = df[mask].copy()
    # Rank by how much team context is hiding them
    # (most negative context premium = most hidden)
    gems = gems.sort_values("context_premium", ascending=True).head(top_n)

    cols = ["player_name", "team_abbreviation", "w", "predicted",
            "actual", "context_premium", "min"]
    return gems[cols].reset_index(drop=True)


# ── inflated stars on good teams (the inverse) ────────────────────────────────

def find_inflated_stars(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """
    Players on good teams whose actual e_net_rating looks better than their
    individual skill profile suggests — getting carried by team context.
    """
    mask = (
        (df["w"] >= GOOD_TEAM_WIN_FLOOR) &
        (df["min"] >= MIN_MPG) &
        (df["context_premium"] > 0)
    )

    inflated = df[mask].copy()
    inflated = inflated.sort_values("context_premium", ascending=False).head(top_n)

    cols = ["player_name", "team_abbreviation", "w", "predicted",
            "actual", "context_premium", "min"]
    return inflated[cols].reset_index(drop=True)


# ── plot ───────────────────────────────────────────────────────────────────────

def plot_gems_vs_inflated(gems: pd.DataFrame, inflated: pd.DataFrame, df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot all qualifying players in grey
    bg = df[df["min"] >= MIN_MPG]
    ax.scatter(bg["predicted"], bg["actual"], alpha=0.2, s=30, color="#999",
               edgecolors="none", label="All qualifying players")

    # Diagonal y = x line
    lim_low  = min(bg["predicted"].min(), bg["actual"].min()) - 1
    lim_high = max(bg["predicted"].max(), bg["actual"].max()) + 1
    ax.plot([lim_low, lim_high], [lim_low, lim_high], "k--", alpha=0.4,
            linewidth=1, label="Predicted = Actual")

    # Gems in green
    ax.scatter(gems["predicted"], gems["actual"], s=120, color="#2ecc71",
               edgecolors="white", linewidth=1.5, alpha=0.9,
               label=f"Hidden gems (bad teams)", zorder=4)
    for _, r in gems.iterrows():
        last_name = r["player_name"].split()[-1]
        ax.annotate(last_name, (r["predicted"], r["actual"]),
                    fontsize=8.5, xytext=(5, 4), textcoords="offset points",
                    color="#0f6e56", fontweight="bold")

    # Inflated stars in red
    ax.scatter(inflated["predicted"], inflated["actual"], s=120, color="#e74c3c",
               edgecolors="white", linewidth=1.5, alpha=0.9,
               label="Context-inflated (good teams)", zorder=4)
    for _, r in inflated.iterrows():
        last_name = r["player_name"].split()[-1]
        ax.annotate(last_name, (r["predicted"], r["actual"]),
                    fontsize=8.5, xytext=(5, 4), textcoords="offset points",
                    color="#993c1d", fontweight="bold")

    ax.axhline(0, color="grey", linewidth=0.5, alpha=0.4)
    ax.axvline(0, color="grey", linewidth=0.5, alpha=0.4)

    ax.set_xlabel("Predicted contribution (individual skill signal)", fontsize=12)
    ax.set_ylabel("Actual e_net_rating (team-adjusted impact)", fontsize=12)
    ax.set_title(
        "Buy-low and sell-high targets · 2023-24\n"
        "Below diagonal = team context dragging player down  |  "
        "Above diagonal = team context boosting player up",
        fontsize=12, pad=12
    )
    ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    path = OUTPUTS / "hidden_gems.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n✓ Saved → {path}")


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df       = load_data()
    gems     = find_hidden_gems(df, top_n=15)
    inflated = find_inflated_stars(df, top_n=15)

    print("═" * 75)
    print(f"  HIDDEN GEMS — high predicted, low actual, on losing teams")
    print(f"  Filters: <{BAD_TEAM_WIN_CAP} wins, predicted ≥ {PREDICTED_FLOOR}, ≥ {MIN_MPG} mpg")
    print("═" * 75)
    g = gems.copy()
    g.index += 1
    g.columns = ["Player", "Team", "Wins", "Predicted", "Actual", "Premium", "MPG"]
    print(g.to_string(float_format="%.2f"))

    print("\n" + "═" * 75)
    print(f"  CONTEXT-INFLATED — high actual, lower predicted, on winning teams")
    print(f"  Filters: ≥{GOOD_TEAM_WIN_FLOOR} wins, ≥ {MIN_MPG} mpg")
    print("═" * 75)
    i = inflated.copy()
    i.index += 1
    i.columns = ["Player", "Team", "Wins", "Predicted", "Actual", "Premium", "MPG"]
    print(i.to_string(float_format="%.2f"))

    plot_gems_vs_inflated(gems, inflated, df)

    gems.to_csv(OUTPUTS / "hidden_gems.csv", index=False)
    inflated.to_csv(OUTPUTS / "inflated_stars.csv", index=False)
    print(f"\n✓ Saved hidden_gems.csv and inflated_stars.csv")
