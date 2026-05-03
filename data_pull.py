"""
data_pull.py
------------
Pulls player stats from nba_api using curl_cffi to bypass blocking.
Includes retry logic for timeouts and 503 errors.
Saves raw CSV to data/raw/nba_api_stats.csv

Run: python3 data_pull.py
"""

import time
import pandas as pd
from pathlib import Path
from curl_cffi import requests as curl_requests

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
RAW  = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# ── config ─────────────────────────────────────────────────────────────────────
SEASONS     = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]
DELAY       = 5.0
MAX_RETRIES = 4
RETRY_WAIT  = 15.0  # seconds to wait between retries

HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Connection": "keep-alive",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}


# ── fetch one endpoint with retries ───────────────────────────────────────────

def fetch_endpoint(season: str, measure_type: str) -> pd.DataFrame:
    url = "https://stats.nba.com/stats/leaguedashplayerstats"
    params = {
        "LastNGames": "0",
        "MeasureType": measure_type,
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

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = curl_requests.get(
                url,
                params=params,
                headers=HEADERS,
                impersonate="chrome110",
                timeout=90,
            )
            response.raise_for_status()
            data    = response.json()
            headers = data["resultSets"][0]["headers"]
            rows    = data["resultSets"][0]["rowSet"]
            return pd.DataFrame(rows, columns=headers)

        except Exception as e:
            print(f"    [attempt {attempt}/{MAX_RETRIES}] {e}")
            if attempt < MAX_RETRIES:
                print(f"    waiting {RETRY_WAIT}s before retry...")
                time.sleep(RETRY_WAIT)
            else:
                raise


# ── pull one season ────────────────────────────────────────────────────────────

def pull_season(season: str) -> pd.DataFrame:
    print(f"  pulling {season}...")

    trad = fetch_endpoint(season, "Base")
    time.sleep(DELAY)

    adv  = fetch_endpoint(season, "Advanced")
    time.sleep(DELAY)

    overlap  = set(trad.columns) & set(adv.columns)
    adv_trim = adv.drop(columns=[c for c in overlap if c != "PLAYER_ID"])
    merged   = trad.merge(adv_trim, on="PLAYER_ID", how="left")

    merged["SEASON"] = season
    merged = merged[(merged["GP"] >= 20) & (merged["MIN"] >= 15)].copy()

    print(f"    → {len(merged)} qualifying players")
    return merged


# ── main ───────────────────────────────────────────────────────────────────────

# Load any already-pulled seasons so we don't re-pull them
existing_seasons = set()
existing_path    = RAW / "nba_api_stats.csv"

if existing_path.exists():
    existing_df      = pd.read_csv(existing_path)
    existing_seasons = set(existing_df["SEASON"].unique())
    print(f"Already have: {sorted(existing_seasons)}")
    frames = [existing_df]
else:
    frames = []

for season in SEASONS:
    if season in existing_seasons:
        print(f"\n── {season} — skipping (already pulled)")
        continue

    print(f"\n── {season} ──")
    try:
        frames.append(pull_season(season))
        # Save incrementally after each successful season
        pd.concat(frames, ignore_index=True).to_csv(existing_path, index=False)
        print(f"  ✓ Saved incrementally")
    except Exception as e:
        print(f"  [FAILED] {season}: {e}")

if frames:
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(existing_path, index=False)
    print(f"\n✓ Final save: nba_api_stats.csv ({len(df)} rows, {len(df.columns)} columns)")
    print(f"  Seasons: {sorted(df['SEASON'].unique())}")
    print("\nNext step: python3 features.py")
else:
    print("\n[FAILED] No data pulled")
