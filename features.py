"""
features.py
-----------
Loads nba_api stats, engineers features, and saves a
model-ready dataset to data/processed/model_dataset.csv

Run after data_pull.py:
    python3 features.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT      = Path(__file__).resolve().parent
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# ── load ───────────────────────────────────────────────────────────────────────

def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW / "nba_api_stats.csv")
    print(f"Loaded nba_api_stats.csv: {df.shape}")
    print(f"Seasons: {sorted(df['SEASON'].unique())}")
    print(f"Columns: {list(df.columns)}")
    return df


# ── clean ──────────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Lowercase all column names for consistency
    df.columns = [c.lower() for c in df.columns]

    # Drop players with no minutes
    df = df[df["min"] > 0].copy()

    # Cast numeric columns
    numeric_cols = [c for c in df.columns if c not in ["player_name", "team_abbreviation", "season"]]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"After clean: {df.shape}")
    return df


# ── feature engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    # AST/TOV ratio — decision quality
    df["ast_tov_ratio"] = df["ast"] / (df["tov"].replace(0, np.nan))

    # Points per field goal attempt — shot quality
    df["pts_per_fga"] = df["pts"] / (df["fga"].replace(0, np.nan))

    # 3-point attempt rate — spacing value
    df["three_rate"] = df["fg3a"] / (df["fga"].replace(0, np.nan))

    # Free throw rate — ability to draw fouls
    df["ft_rate"] = df["fta"] / (df["fga"].replace(0, np.nan))

    # True shooting % if not already present
    if "ts_pct" not in df.columns:
        df["ts_pct"] = df["pts"] / (2 * (df["fga"] + 0.44 * df["fta"])).replace(0, np.nan)

    # USG% x TS% interaction — volume AND efficiency together
    if "usg_pct" in df.columns:
        df["usg_x_ts"] = df["usg_pct"] * df["ts_pct"]

    # Stocks per 36 minutes — defensive activity
    df["stocks_per_36"] = (df["stl"] + df["blk"]) / df["min"] * 36

    # Versatility — contribution across all three main categories
    df["versatility"] = (
        df["pts"].rank(pct=True) +
        df["reb"].rank(pct=True) +
        df["ast"].rank(pct=True)
    ) / 3

    # Net rating as target proxy if E_NET_RATING available
    # nba_api advanced includes E_NET_RATING (estimated net rating) per player
    # This is our best available BPM proxy from nba_api alone
    if "e_net_rating" in df.columns:
        df["target"] = df["e_net_rating"]
        print("Target: e_net_rating (estimated net rating)")
    elif "net_rating" in df.columns:
        df["target"] = df["net_rating"]
        print("Target: net_rating")
    else:
        # Fallback: construct a simple composite from available stats
        df["target"] = (
            df["pts"].rank(pct=True) * 0.3 +
            df["ts_pct"].rank(pct=True) * 0.25 +
            df["ast_tov_ratio"].rank(pct=True) * 0.2 +
            df["stocks_per_36"].rank(pct=True) * 0.15 +
            df["reb"].rank(pct=True) * 0.1
        )
        print("Target: composite score (fallback)")

    print(f"After feature engineering: {df.shape}")
    return df


# ── year over year delta ──────────────────────────────────────────────────────

def add_yoy_delta(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["player_name", "season"])
    df["target_prev"]  = df.groupby("player_name")["target"].shift(1)
    df["target_delta"] = df["target"] - df["target_prev"]
    return df


# ── build final model dataset ─────────────────────────────────────────────────

FEATURE_COLS = [
    "ts_pct",
    "usg_pct",
    "ast_tov_ratio",
    "three_rate",
    "ft_rate",
    "pts_per_fga",
    "stocks_per_36",
    "versatility",
    "usg_x_ts",
    "min",
    "gp",
    "target_delta",
]

# Add advanced rate cols if present
OPTIONAL_COLS = ["ast_pct", "oreb_pct", "dreb_pct", "reb_pct"]

TARGET_COL = "target"


def build_model_dataset(df: pd.DataFrame) -> pd.DataFrame:
    available  = [c for c in FEATURE_COLS if c in df.columns]
    optional   = [c for c in OPTIONAL_COLS if c in df.columns]
    all_feats  = available + optional

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"[INFO] Features not found (skipped): {missing}")

    cols = ["player_name", "season"] + all_feats + [TARGET_COL]
    out  = df[cols].dropna(subset=[TARGET_COL]).copy()

    # Require at least 75% of features to be non-null
    thresh = int(len(all_feats) * 0.75)
    out    = out.dropna(thresh=thresh + 2)

    print(f"\nModel dataset: {len(out)} rows × {len(all_feats)} features")
    print(f"Target range: {out[TARGET_COL].min():.2f} to {out[TARGET_COL].max():.2f}")

    path = PROCESSED / "model_dataset.csv"
    out.to_csv(path, index=False)
    print(f"✓ Saved: {path}")
    return out


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_raw()
    df = clean(df)
    df = engineer_features(df)
    df = add_yoy_delta(df)
    model_data = build_model_dataset(df)
    print("\nNext step: python3 model.py")
