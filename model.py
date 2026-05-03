"""
model.py
--------
Trains Ridge regression baseline and XGBoost model on processed data.
Outputs cross-validated scores, SHAP feature importance, and saves model artifacts.

Run after features.py:
    python src/model.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import pickle
from pathlib import Path

from sklearn.linear_model    import Ridge, Lasso
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics         import mean_absolute_error, r2_score
from xgboost                 import XGBRegressor

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS    = ROOT / "models"
OUTPUTS   = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)


# ── load data ──────────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(PROCESSED / "model_dataset.csv")

    meta_cols    = ["player_name", "season", "target"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df["target"]

    print(f"X shape: {X.shape}, y range: {y.min():.1f}–{y.max():.1f}")
    return X, y, df


# ── cross-validation helper ───────────────────────────────────────────────────

def cv_report(name: str, pipeline, X, y, cv=5) -> dict:
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)

    r2_scores  = cross_val_score(pipeline, X, y, cv=kf, scoring="r2")
    mae_scores = -cross_val_score(pipeline, X, y, cv=kf, scoring="neg_mean_absolute_error")

    print(f"\n── {name} ──")
    print(f"  R²  : {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")
    print(f"  MAE : {mae_scores.mean():.3f} ± {mae_scores.std():.3f} BPM points")

    return {
        "name":    name,
        "r2_mean": r2_scores.mean(),
        "r2_std":  r2_scores.std(),
        "mae_mean": mae_scores.mean(),
    }


# ── baseline: ridge regression ────────────────────────────────────────────────

def train_ridge(X, y):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=50.0)),
    ])
    stats = cv_report("Ridge regression (baseline)", pipeline, X, y)

    # Fit on full dataset and inspect coefficients
    pipeline.fit(X, y)
    coefs = pd.Series(
        pipeline.named_steps["model"].coef_,
        index=X.columns
    ).sort_values(key=abs, ascending=False)

    print("\n  Top 10 features by coefficient magnitude:")
    print(coefs.head(10).to_string())

    pickle.dump(pipeline, open(MODELS / "ridge_model.pkl", "wb"))
    return pipeline, stats


# ── main model: xgboost + shap ────────────────────────────────────────────────

def train_xgboost(X, y):
    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    stats = cv_report("XGBoost", xgb, X, y)

    # Fit on full dataset for SHAP
    xgb.fit(X, y)
    pickle.dump(xgb, open(MODELS / "xgb_model.pkl", "wb"))
    return xgb, stats


# ── shap interpretation ───────────────────────────────────────────────────────

def plot_shap(xgb_model, X):
    print("\nComputing SHAP values...")
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X)

    # Summary plot — the key deliverable
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X, show=False)
    plt.title("Feature impact on BPM prediction (SHAP)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "shap_summary.png", dpi=150, bbox_inches="tight")
    print(f"✓ Saved SHAP plot → outputs/shap_summary.png")

    # Bar chart of mean absolute SHAP — easier to read for reporting
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.title("Mean feature importance (|SHAP|)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUTPUTS / "shap_importance_bar.png", dpi=150, bbox_inches="tight")
    print(f"✓ Saved SHAP bar chart → outputs/shap_importance_bar.png")

    # Return feature importance as a DataFrame for inspection
    importance = pd.DataFrame({
        "feature":    X.columns,
        "mean_shap":  np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_shap", ascending=False)

    print("\n  Top 10 features by SHAP importance:")
    print(importance.head(10).to_string(index=False))

    importance.to_csv(OUTPUTS / "feature_importance.csv", index=False)
    return importance


# ── compare models ────────────────────────────────────────────────────────────

def compare_models(results: list[dict]):
    print("\n── Model comparison ──")
    comp = pd.DataFrame(results).set_index("name")
    print(comp[["r2_mean", "r2_std", "mae_mean"]].round(3).to_string())
    comp.to_csv(OUTPUTS / "model_comparison.csv")


# ── run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    X, y, df = load_data()

    ridge_model, ridge_stats = train_ridge(X, y)
    xgb_model,   xgb_stats   = train_xgboost(X, y)

    compare_models([ridge_stats, xgb_stats])
    plot_shap(xgb_model, X)

    print("\nDone. Check outputs/ for SHAP plots and model_comparison.csv")
    print("Next: open notebooks/02_model_eval.ipynb for deeper analysis")
