"""QGIF model comparison training pipeline.

Trains MLP, Random Forest, and XGBoost on the same spectral features used by
live Google Earth Engine detection. Evaluates all models on one stratified
holdout set and evaluates a transparent non-ML GEE spectral baseline.

The deployment models are retrained on the full labeled dataset after metrics
are recorded. Outputs are pure JSON so the Node backend can run inference
without Python in production.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "cnn_tiles_dataset.csv"
FEATURES = ["ndvi", "bsi", "mndwi", "iron_oxide", "deg_gap"]
SEED = 42
TEST_SIZE = 0.20


def balanced_indices(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Randomly oversample the minority class for MLP training only."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if not len(pos) or not len(neg) or len(pos) == len(neg):
        return np.arange(len(y))
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(minority, size=len(majority) - len(minority), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    rng.shuffle(idx)
    return idx


def gee_baseline_probability(X: np.ndarray) -> np.ndarray:
    """Transparent current-state spectral baseline (not a trained classifier).

    Inputs are [NDVI, BSI, MNDWI, IOR, degradation_gap]. The rule combines
    exposed soil, iron-rich surfaces, local vegetation degradation, vegetation
    stress, and low water-index evidence. It is deliberately fixed rather than
    fitted to labels, so it can serve as a baseline against trained models.
    """
    ndvi, bsi, mndwi, ior, gap = [X[:, i] for i in range(5)]
    clip = lambda z: np.clip(z, 0.0, 1.0)
    bare = clip((bsi + 0.20) / 0.40)
    iron = clip((ior - 1.00) / 0.90)
    degradation = clip((gap - 0.10) / 0.30)
    vegetation_stress = clip((0.65 - ndvi) / 0.45)
    dry_surface = clip((-mndwi - 0.15) / 0.55)
    return (
        0.30 * bare
        + 0.25 * iron
        + 0.25 * degradation
        + 0.10 * vegetation_stress
        + 0.10 * dry_surface
    )


def metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (probability >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1]).tolist()
    return {
        "accuracy_pct": round(float(accuracy_score(y_true, pred) * 100), 1),
        "precision_pct": round(float(precision_score(y_true, pred, zero_division=0) * 100), 1),
        "recall_pct": round(float(recall_score(y_true, pred, zero_division=0) * 100), 1),
        "f1_pct": round(float(f1_score(y_true, pred, zero_division=0) * 100), 1),
        "roc_auc": round(float(roc_auc_score(y_true, probability)), 3),
        "threshold": threshold,
        "confusion_matrix": {"tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1]},
    }


def make_mlp() -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        alpha=0.001,
        max_iter=2000,
        random_state=SEED,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=60,
    )


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )


def make_xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.035,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_lambda=1.0,
        reg_alpha=0.05,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        base_score=0.5,
    )


def export_mlp(model: MLPClassifier, scaler: StandardScaler, rows: int, path: Path) -> None:
    payload = {
        "type": "MLP_COMPARISON",
        "features": FEATURES,
        "n_features": len(FEATURES),
        "hidden_layer_sizes": [64, 32, 16],
        "activation": "relu",
        "classes": ["not_mining", "mining"],
        "training_samples": rows,
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "layers": [
            {"weights": w.tolist(), "biases": b.tolist()}
            for w, b in zip(model.coefs_, model.intercepts_)
        ],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def export_rf(model: RandomForestClassifier, rows: int, path: Path) -> None:
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        # sklearn >=1.4 stores normalized class proportions in value; traversal
        # below normalizes again, which is safe for both counts and proportions.
        trees.append({
            "children_left": t.children_left.tolist(),
            "children_right": t.children_right.tolist(),
            "feature": t.feature.tolist(),
            "threshold": t.threshold.tolist(),
            "value": [v[0].tolist() for v in t.value],
        })
    payload = {
        "type": "RANDOM_FOREST_COMPARISON",
        "features": FEATURES,
        "classes": ["not_mining", "mining"],
        "training_samples": rows,
        "n_estimators": len(trees),
        "trees": trees,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def export_xgb(model: XGBClassifier, rows: int, path: Path) -> None:
    payload = {
        "type": "XGBOOST_COMPARISON",
        "features": FEATURES,
        "classes": ["not_mining", "mining"],
        "training_samples": rows,
        "base_score_probability": 0.5,
        "trees": [json.loads(t) for t in model.get_booster().get_dump(dump_format="json")],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATASET)
    df = df.dropna(subset=FEATURES + ["label"]).copy()
    df = df[df["label"].isin(["mining", "not_mining"])]
    X = df[FEATURES].astype(float).to_numpy()
    y = (df["label"] == "mining").astype(int).to_numpy()

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler().fit(X_train)
    mlp_balanced = balanced_indices(y_train)
    mlp = make_mlp()
    mlp.fit(scaler.transform(X_train[mlp_balanced]), y_train[mlp_balanced])

    rf = make_rf()
    rf.fit(X_train, y_train)

    ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    xgb = make_xgb(ratio)
    xgb.fit(X_train, y_train)

    comparison = {
        "methodology": {
            "dataset": DATASET.name,
            "usable_samples": int(len(df)),
            "mining_samples": int(y.sum()),
            "not_mining_samples": int((1 - y).sum()),
            "features": FEATURES,
            "split": "80/20 stratified holdout",
            "random_state": SEED,
            "important_note": "Metrics compare all trained models on the same holdout set. GEE baseline is a fixed spectral-index rule, not an ML classifier.",
        },
        "models": {
            "gee_baseline": metrics(y_test, gee_baseline_probability(X_test)),
            "random_forest": metrics(y_test, rf.predict_proba(X_test)[:, 1]),
            "xgboost": metrics(y_test, xgb.predict_proba(X_test)[:, 1]),
            "mlp": metrics(y_test, mlp.predict_proba(scaler.transform(X_test))[:, 1]),
        },
    }
    ranked = sorted(
        ["random_forest", "xgboost", "mlp"],
        key=lambda n: comparison["models"][n]["f1_pct"],
        reverse=True,
    )
    comparison["ranking_by_f1"] = ranked
    comparison["best_trained_model"] = ranked[0]

    (ROOT / "model_comparison_metrics.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    # Retrain deployment models on all labeled samples.
    full_scaler = StandardScaler().fit(X)
    full_balanced = balanced_indices(y)
    mlp_full = make_mlp()
    mlp_full.fit(full_scaler.transform(X[full_balanced]), y[full_balanced])
    rf_full = make_rf()
    rf_full.fit(X, y)
    full_ratio = float((y == 0).sum() / max(1, (y == 1).sum()))
    xgb_full = make_xgb(full_ratio)
    xgb_full.fit(X, y)

    export_mlp(mlp_full, full_scaler, len(df), ROOT / "qgif_comparison_mlp.json")
    export_rf(rf_full, len(df), ROOT / "qgif_comparison_rf.json")
    export_xgb(xgb_full, len(df), ROOT / "qgif_comparison_xgb.json")

    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
