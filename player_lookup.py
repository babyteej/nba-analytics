"""
player_lookup.py
----------------
Look up any player's predicted contribution score and see exactly
why the model scored them that way via a SHAP waterfall chart.

Run: python3 player_lookup.py
"""

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT      = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS    = ROOT / "models"
OUTPUTS   = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)


# ── load artifacts ─────────────────────────────────────────────────────────────

def load_artifacts():
    df    = pd.read_csv(PROCESSED / "model_dataset.csv")
    model = pickle.load(open(MODELS / "ridge_model.pkl", "rb"))
    meta  = ["player_name", "season", "target"]
    feats = [c for c in df.columns if c not in meta]
    X     = df[feats].fillna(df[feats].median())
    return df, model, X, feats


# ── fuzzy name match ───────────────────────────────────────────────────────────

def find_player(df, name):
    return df[df["player_name"].str.lower().str.contains(name.lower().strip(), na=False)]


# ── waterfall chart ────────────────────────────────────────────────────────────

def plot_waterfall(model, X_row, player_name, season, predicted):
    scaler  = model.named_steps["scaler"]
    ridge   = model.named_steps["model"]

    # Use standardized values so all contributions are on the same scale
    X_scaled = scaler.transform(X_row)
    contribs = ridge.coef_ * X_scaled[0]

    contrib_df = pd.DataFrame({
        "feature":      X_row.columns.tolist(),
        "contribution": contribs,
        "raw_value":    X_row.values[0],
    })

    # Sort by absolute contribution, take top 10
    contrib_df["abs"] = contrib_df["contribution"].abs()
    contrib_df = contrib_df.sort_values("abs", ascending=False).head(10).drop(columns="abs")
    contrib_df = contrib_df.reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    for i, row in contrib_df.iterrows():
        color = "#2ecc71" if row["contribution"] >= 0 else "#e74c3c"
        ax.barh(i, row["contribution"], color=color, edgecolor="white", height=0.6)

        # Label with raw stat value
        x      = row["contribution"]
        offset = 0.03 if x >= 0 else -0.03
        align  = "left" if x >= 0 else "right"
        ax.text(x + offset, i, f"{row['raw_value']:.2f}",
                va="center", ha=align, fontsize=9, color="#444")

    ax.set_yticks(range(len(contrib_df)))
    ax.set_yticklabels(contrib_df["feature"], fontsize=11)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to predicted score (standardized units)", fontsize=11)
    ax.set_title(
        f"{player_name}  ·  {season}\n"
        f"Predicted: {predicted:.2f}  |  Baseline: {ridge.intercept_:.2f}",
        fontsize=13, pad=14
    )

    plt.tight_layout()
    safe = player_name.replace(" ", "_").lower()
    path = OUTPUTS / f"waterfall_{safe}_{season}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✓ Saved → {path}")


# ── lookup ─────────────────────────────────────────────────────────────────────

def lookup(player_name, season=None):
    df, model, X, feats = load_artifacts()
    matches = find_player(df, player_name)

    if matches.empty:
        print(f"No player found matching '{player_name}'")
        return

    if season is None:
        if len(matches) == 1:
            row = matches.iloc[0]
        else:
            print(f"Found {len(matches)} seasons:")
            for _, r in matches.iterrows():
                print(f"  {r['player_name']}  —  {r['season']}")
            print("\nRe-run with a season: lookup('name', '2023-24')")
            return
    else:
        sub = matches[matches["season"] == season]
        if sub.empty:
            print(f"No data for '{player_name}' in {season}")
            print(f"Available: {matches['season'].tolist()}")
            return
        row = sub.iloc[0]

    X_row     = pd.DataFrame([row[feats].values], columns=feats)
    X_row     = X_row.fillna(X[feats].median())
    predicted = model.predict(X_row)[0]
    actual    = row["target"]

    print(f"\n{'─' * 45}")
    print(f"  Player   : {row['player_name']}")
    print(f"  Season   : {row['season']}")
    print(f"  Predicted: {predicted:.2f}")
    print(f"  Actual   : {actual:.2f}")
    print(f"  Error    : {abs(predicted - actual):.2f}")
    print(f"{'─' * 45}\n")

    plot_waterfall(model, X_row, row["player_name"], row["season"], predicted)


# ── league rankings ────────────────────────────────────────────────────────────

def league_rankings(season=None, top_n=20):
    df, model, X, feats = load_artifacts()

    X_feats         = df[feats].fillna(X[feats].median())
    df["predicted"] = model.predict(X_feats)

    if season:
        subset = df[(df["season"] == season) & (df["min"] >= 20)].copy()
    else:
        latest = df["season"].max()
        subset = df[(df["season"] == season) & (df["min"] >= 20)].copy()
        print(f"Showing {latest}")

    ranked = subset.sort_values("predicted", ascending=False)[
        ["player_name", "season", "predicted", "target"]
    ].head(top_n).reset_index(drop=True)

    ranked.index += 1
    ranked.columns = ["Player", "Season", "Predicted", "Actual"]
    print(f"\nTop {top_n} predicted contributors:\n")
    print(ranked.to_string())
    return ranked


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    league_rankings("2023-24")
    lookup("Nikola Jokić", "2023-24")
