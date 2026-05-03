# NBA Player Contribution Model · 2023-24

A predictive model for NBA player contribution built from public box score data, used to surface a systematic bias in how individual impact is measured at the team level.

---

## TL;DR

I set out to build a model predicting NBA player contribution to winning. The model itself ended up being secondary to a more interesting finding: the metric I used as a target — `e_net_rating` — is roughly 22% team context and 78% individual signal, which means it systematically inflates players on good teams and deflates players on bad ones. The real value of the project is using the gap between predicted and actual scores to identify players being hidden by their team situation, and players whose numbers will likely regress in a worse environment.

---

## The question

What box score statistics best predict a player's contribution to winning, and what can a model trained on public data tell us about player evaluation?

## Data

Pulled five seasons of NBA player stats (2019-20 through 2023-24) from `nba_api`, covering both traditional and advanced box score categories. Filtered to players with at least 20 games and 15 minutes per game to remove garbage-time noise. Final dataset: roughly 1,600 player-seasons across four seasons after one season failed to pull due to API blocking.

The target variable is `e_net_rating` — Estimated Net Rating, the league's best publicly available proxy for individual on-court impact. It measures how many points a team outscores opponents per 100 possessions when a given player is on the floor.

## Features

Sixteen features across four categories:

**Efficiency:** True shooting percentage, points per field goal attempt, three-point attempt rate, free throw rate

**Playmaking:** Assist-to-turnover ratio, assist percentage

**Defense:** Steals plus blocks per 36 minutes, defensive rebound percentage

**Context and engineered:** Usage rate, USG×TS interaction term, year-over-year contribution delta, games played, minutes per game, versatility composite

## Modeling approach

Started with a Ridge regression baseline, then ran XGBoost for non-linear comparison. Both used 5-fold cross-validation. Surprisingly, Ridge outperformed XGBoost (R² 0.51 vs 0.42, MAE 3.33 vs 3.61), suggesting the relationships in this feature set are largely linear and gradient boosting added complexity without payoff at this dataset size.

The first run included team rating columns (`e_off_rating`, `e_def_rating`) as features and posted an R² near 0.9 — but those are partially derived from the target itself, making the result largely circular. The honest version of the model excluded them and achieved 0.51. The reframing matters: this isn't a model that predicts what a team will do, it's a model that predicts what individual stats suggest about a player's contribution, stripped of team context.

## Feature importance findings

After removing the rating features, the most predictive features were:

1. **AST/TOV ratio** — decision quality under pressure was the single strongest signal
2. **Year-over-year contribution delta** — trajectory matters; improving players are genuinely more valuable than stagnant ones
3. **True shooting percentage** — shooting efficiency remains a core signal
4. **Stocks per 36 minutes** — disruptive defensive activity contributes meaningfully
5. **Assist percentage** — playmaking volume

The features that contributed almost nothing once these were controlled for: three-point rate, versatility composite, raw usage rate, free throw rate, rebound percentages.

![SHAP feature importance](outputs/shap_importance_bar.png)

![SHAP summary](outputs/shap_summary.png)

## Where the model fails

The model has clear blind spots. Looking at the largest prediction errors reveals what public box score data cannot capture:

**Off-ball value.** Derrick White predicted +6.94 with actual +12.7. His value is screen navigation, switch communication, and timely cuts — none of which appear in any public stat.

**Curated bench efficiency.** Sam Merrill, Delon Wright, and similar players posted strong AST/TOV and TS% in limited, sheltered minutes. The model doesn't penalize this enough.

**Injury and role context.** Tyrese Haliburton's individual stats screamed elite (+9.86 predicted) but his actual impact (+4.9) reflected an injury-affected season the model couldn't see.

These aren't fixable with model tuning. They're fundamental limits of what box score statistics can tell us about basketball.

## The systematic bias finding

Investigating those errors led to the most analytically interesting finding in the project. I computed each player's "context premium" — actual minus predicted — and plotted the team-average premium against team wins.

The relationship was nearly perfectly linear. Slope of +0.223 context premium per win. A player on a 60-win team gets credited with roughly 9 points more context premium per 100 possessions than the same player would on a 15-win team, just from team context alone.

This means `e_net_rating` is doing far more "team measurement" than "player measurement." Front office decisions made primarily on net rating differentials are systematically biased toward acquiring players from winning teams (whose numbers will deflate elsewhere) and against players from losing teams (whose numbers will inflate elsewhere).

This finding emerged from the model's failures, not its successes — which is itself a useful methodological point.

![Team context bias](outputs/team_context_bias.png)

## Applied analysis: hidden gems and inflated stars

Using the predicted vs actual gap as a corrective lens, I built two lists for the 2023-24 season:

**Hidden gems** (high predicted, dragged down by bad team context):
- Devin Vassell (SAS, 22 wins): predicted +3.94, actual -7.10 — an 11-point gap
- Victor Wembanyama (SAS): predicted +6.08, actual -3.50
- Tre Jones (SAS): predicted +5.78, actual -1.10
- Jakob Poeltl (TOR, 25 wins): predicted +3.05, actual -0.30

**Context-inflated stars** (high actual, lifted by good team context):
- Aaron Gordon (DEN, 57 wins): predicted +0.30, actual +8.10 — a 7.8-point premium
- KCP (DEN): predicted +3.52, actual +11.10
- Jrue Holiday (BOS, 64 wins): predicted +3.04, actual +9.90
- Five Celtics in the top ten

The actionable insight from the inflated-star list: these are players whose free agency and trade valuations will likely overshoot what they actually deliver in a worse situation. Aaron Gordon's individual statistical profile in 2023-24 was that of an average rotation player. His team context made him look like an All-Star. Front offices extrapolating that forward will overpay.

![Buy-low sell-high targets](outputs/hidden_gems.png)

## Salary value analysis

Cross-referenced 2023-24 contracts with predicted contribution. Within-tier z-scores surfaced the cleanest insights:

**Bench tier ($3-8M) bargains:** Payton Pritchard, Trey Murphy III, Tyrese Haliburton (pre-extension)

**Rotation tier ($8-18M) bargains:** Mike Conley, Al Horford, Naz Reid

**Starter tier ($18-30M) busts:** Jordan Poole, Kyle Kuzma, Jerami Grant, Anfernee Simons

**Max tier ($40M+) busts:** Zach LaVine, Klay Thompson, Trae Young

The most actionable finding was that the Starter tier (median predicted contribution -0.9) underperformed the Rotation tier (median +1.0) on average — teams systematically overpay for the second tier of talent.

![Salary tier distribution](outputs/tier_distribution.png)

![Value scatter](outputs/value_scatter_2023_24.png)

## Honest limitations

This model is built from public data and that limits what it can claim. It cannot capture:

- Off-ball offensive impact (gravity, spacing, screening)
- Positional defense and switch communication
- Injury history and load management
- Lineup-specific synergies and team scheme fit
- Coaching effects on usage and role

The gap between this model's R² of 0.51 and the higher R² of professionally-built models like RAPTOR or EPM is exactly the gap between public box score data and proprietary tracking data, on/off splits, and play-type information. The model is useful as a hypothesis generator and a corrective lens for context bias, not as a definitive measure of player value.

## Tech stack

Python (pandas, scikit-learn, xgboost, shap, matplotlib), nba_api with curl_cffi for bypassing the league's bot detection, Ridge regression baseline with XGBoost comparison, SHAP for interpretation.

## What I'd build next

The next-most-valuable extensions, in order:

1. Replace `e_net_rating` with RAPM or EPM as the target. Both are publicly downloadable and methodologically cleaner.
2. Add positional context. The model treats centers and guards identically — a defensive rebound from a guard is different from one by a center.
3. Multi-season aggregation. Career trajectory is a stronger signal than any single season, especially for younger players.
4. Salary curve modeling. The current analysis uses a single league-wide line; a piecewise or non-linear salary curve would better capture the structure of NBA contracts.

## File structure

```
nba_analytics/
├── data_pull.py          # nba_api scraping with curl_cffi
├── features.py            # feature engineering pipeline
├── model.py               # Ridge + XGBoost training
├── player_lookup.py       # individual player analysis with waterfall charts
├── salary_analysis.py     # league-wide salary value comparison
├── tier_analysis.py       # within-tier salary efficiency
├── team_context.py        # team-level bias analysis
├── hidden_gems.py         # buy-low / sell-high target lists
└── outputs/               # all charts and CSVs
```

---

*Built as a portfolio project exploring quantitative analysis applied to basketball. Code available in this repository.*
