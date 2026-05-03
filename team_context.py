"""
team_context.py
---------------
Tests whether e_net_rating systematically inflates players on good teams
and deflates players on bad teams, relative to predicted contribution.

Computes a "context premium" per player (actual minus predicted) and
plots it against team win total to expose any systematic bias.

Run: python3 team_context.py
"""

import time
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from curl_cffi import requests as curl_requests

ROOT      = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
RAW       = ROOT / "data" / "raw"
MODELS    = ROOT / "models"
OUTPUTS   = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}


# ── pull team standings ───────────────────────────────────────────────────────

def fetch_team_standings(season: str = "2023-24") -> pd.DataFrame:
    """
    Pull team-level wins, losses, and net rating for the given season.
    """
    url = "https://stats.nba.com/stats/leaguedashteamstats"
    params = {
        "LastNGames": "0",
        "MeasureType": "Advanced",
        "Month": "0",
        "OpponentTeamID": "0",
        "PaceAdjust": "N",
        "PerMode": "PerGame",
        "Period": "0",
        "PlusMinus": "N",
        "Rank": "N",
        "Season": season,
        "SeasonType": "Regular Season",
        "LeagueID": "00",
    }

    print(f"Fetching team standings for {season}...")
    resp = curl_requests.get(url, params=params, headers=HEADERS,
                             impersonate="chrome110", timeout=60)
    resp.raise_for_status()

    data    = resp.json()
    cols    = data["resultSets"][0]["headers"]
    rows    = data["resultSets"][0]["rowSet"]
    df      = pd.DataFrame(rows, columns=cols)

    keep = ["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "W_PCT", "NET_RATING", "OFF_RATING", "DEF_RATING"]
    df   = df[keep].copy()
    df.columns = [c.lower() for c in df.columns]

    print(f"  → {len(df)} teams")
    return df


# ── pull player-team mappings ─────────────────────────────────────────────────

def fetch_player_team_map(season: str = "2023-24") -> pd.DataFrame:
    """
    Pull which team each player primarily played for in the season.
    """
    url = "https://stats.nba.com/stats/leaguedashplayerstats"
    params = {
        "LastNGames": "0",
        "MeasureType": "Base",
        "Month": "0",
        "OpponentTeamID": "0",
        "PaceAdjust": "N",
        "PerMode": "Totals",
        "Period": "0",
        "PlusMinus": "N",
        "Rank": "N",
        "Season": season,
        "SeasonType": "Regular Season",
        "LeagueID": "00",
    }

    print(f"Fetching player-team map for {season}...")
    resp = curl_requests.get(url, params=params, headers=HEADERS,
                             impersonate="chrome110", timeout=60)
    resp.raise_for_status()

    data = resp.json()
    cols = data["resultSets"][0]["headers"]
    rows = data["resultSets"][0]["rowSet"]
    df   = pd.DataFrame(rows, columns=cols)

    df = df[["PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GP", "MIN"]].copy()
    df.columns = ["player_name", "team_id", "team_abbreviation", "gp", "min_total"]

    # Sort by minutes and keep the team where they played the most
    df = df.sort_values("min_total", ascending=False).drop_duplicates(
        subset="player_name", keep="first"
    )

    print(f"  → {len(df)} player-team mappings")
    return df


# ── load model and compute predictions ─────────────────────────────────────────

def load_predictions(season: str = "2023-24") -> pd.DataFrame:
    df    = pd.read_csv(PROCESSED / "model_dataset.csv")
    model = pickle.load(open(MODELS / "ridge_model.pkl", "rb"))

    meta  = ["player_name", "season", "target"]
    feats = [c for c in df.columns if c not in meta]
    X     = df[feats].fillna(df[feats].median())

    df["predicted"] = model.predict(X)
    df["actual"]    = df["target"]
    df["context_premium"] = df["actual"] - df["predicted"]

    season_df = df[(df["season"] == season) & (df["min"] >= 15)].copy()
    return season_df


# ── merge everything ──────────────────────────────────────────────────────────

def build_team_dataset(season: str = "2023-24") -> pd.DataFrame:
    pred       = load_predictions(season)
    teams      = fetch_team_standings(season)
    time.sleep(2)
    player_map = fetch_player_team_map(season)

    # Normalize names for matching
    def norm(s):
        return s.str.lower().str.replace(r"[^a-z\s]", "", regex=True).str.strip()

    pred["_key"]       = norm(pred["player_name"])
    player_map["_key"] = norm(player_map["player_name"])

    merged = pred.merge(
        player_map[["_key", "team_id", "team_abbreviation"]],
        on="_key",
        how="inner",
    )

    merged = merged.merge(
        teams[["team_id", "team_name", "w", "l", "net_rating"]],
        on="team_id",
        how="inner",
    )

    merged = merged.drop(columns=["_key"])
    print(f"\nFinal merged: {len(merged)} player-team-context records")
    return merged


# ── analysis: team-level summary ───────────────────────────────────────────────

def team_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby(["team_abbreviation", "team_name"]).agg(
        wins=("w", "first"),
        team_net_rating=("net_rating", "first"),
        n_players=("player_name", "count"),
        avg_predicted=("predicted", "mean"),
        avg_actual=("actual", "mean"),
        avg_context_premium=("context_premium", "mean"),
    ).reset_index().sort_values("wins", ascending=False)

    return summary


# ── main plot ──────────────────────────────────────────────────────────────────

def plot_context_bias(team_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 7))

    x = team_df["wins"]
    y = team_df["avg_context_premium"]

    # Color points by sign
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in y]
    ax.scatter(x, y, c=colors, s=120, alpha=0.75, edgecolors="white", linewidth=1.2)

    # Trend line
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    x_range = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_range, p(x_range), "k--", alpha=0.5, linewidth=1.5,
            label=f"Trend: {z[0]:+.3f} per win")

    # Label every team
    for _, row in team_df.iterrows():
        ax.annotate(
            row["team_abbreviation"],
            (row["wins"], row["avg_context_premium"]),
            fontsize=8.5,
            xytext=(5, 4),
            textcoords="offset points",
            color="#333",
        )

    ax.axhline(0, color="grey", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Team wins (2023-24)", fontsize=12)
    ax.set_ylabel("Avg context premium (actual − predicted)", fontsize=12)
    ax.set_title(
        "Does e_net_rating systematically favor good teams?\n"
        "Each dot = one team's average gap between actual and predicted contribution",
        fontsize=13, pad=14
    )
    ax.legend(fontsize=10, loc="upper left")

    plt.tight_layout()
    path = OUTPUTS / "team_context_bias.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n✓ Saved → {path}")

    # Correlation
    corr = np.corrcoef(x, y)[0, 1]
    print(f"\nCorrelation between team wins and average context premium: {corr:+.3f}")
    print(f"Slope: {z[0]:+.3f} points of context premium per additional win")


# ── second plot: top vs bottom teams ──────────────────────────────────────────

def plot_top_vs_bottom(df: pd.DataFrame, team_df: pd.DataFrame, top_n: int = 5):
    top_teams    = team_df.head(top_n)["team_abbreviation"].tolist()
    bottom_teams = team_df.tail(top_n)["team_abbreviation"].tolist()

    top_players    = df[df["team_abbreviation"].isin(top_teams)]
    bottom_players = df[df["team_abbreviation"].isin(bottom_teams)]

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(-15, 15, 30)
    ax.hist(top_players["context_premium"], bins=bins, alpha=0.6,
            label=f"Top {top_n} teams ({len(top_players)} players)",
            color="#2ecc71", edgecolor="white")
    ax.hist(bottom_players["context_premium"], bins=bins, alpha=0.6,
            label=f"Bottom {top_n} teams ({len(bottom_players)} players)",
            color="#e74c3c", edgecolor="white")

    ax.axvline(top_players["context_premium"].mean(), color="#1d9e75",
               linestyle="--", linewidth=2,
               label=f"Top mean: {top_players['context_premium'].mean():+.2f}")
    ax.axvline(bottom_players["context_premium"].mean(), color="#c0392b",
               linestyle="--", linewidth=2,
               label=f"Bottom mean: {bottom_players['context_premium'].mean():+.2f}")
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("Context premium (actual − predicted)", fontsize=12)
    ax.set_ylabel("Number of players", fontsize=12)
    ax.set_title(f"Distribution of context premium · Top vs bottom teams",
                 fontsize=13, pad=12)
    ax.legend(fontsize=10)

    plt.tight_layout()
    path = OUTPUTS / "team_context_distributions.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✓ Saved → {path}")


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df       = build_team_dataset("2023-24")
    team_df  = team_summary(df)

    print("\n" + "═" * 70)
    print("  TEAM-LEVEL SUMMARY (sorted by wins)")
    print("═" * 70)
    display = team_df[["team_abbreviation", "wins", "team_net_rating",
                       "avg_predicted", "avg_actual", "avg_context_premium"]].copy()
    display.columns = ["Team", "Wins", "Net Rating", "Avg Pred", "Avg Actual", "Avg Premium"]
    print(display.to_string(index=False, float_format="%.2f"))

    plot_context_bias(team_df)
    plot_top_vs_bottom(df, team_df)

    df.to_csv(OUTPUTS / "team_context.csv", index=False)
    team_df.to_csv(OUTPUTS / "team_context_summary.csv", index=False)
    print(f"\n✓ Saved team_context.csv and team_context_summary.csv")
