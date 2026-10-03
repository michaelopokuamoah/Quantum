from __future__ import annotations

import base64
import io
import json
import math
import random
import time
import warnings
from copy import deepcopy
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from xgboost import XGBClassifier

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================
# QGIF FINAL RESEARCH EXPERIMENT
# ============================================================
# Purpose:
#   Produce department/paper-ready, reproducible evaluation results
#   from the real cnn_tiles_dataset.csv dataset.
#
# Classical branch:
#   GEE spectral baseline, Random Forest, XGBoost, MLP
#
# Quantum / hybrid branch (state-vector simulation, no hardware claim):
#   VQC, Quantum Kernel SVM, Quantum-Feature Random Forest, Quantum-Feature XGBoost, Hybrid Quantum MLP, Hybrid Quantum CNN
#
# Image branch:
#   CNN trained on the real base64 tile_image records in the CSV
#
# Scientific controls:
#   - one fixed test partition shared by all models
#   - location-aware holdout when feasible; otherwise stratified holdout
#   - all preprocessing fitted only on training data
#   - test data never used for training
#   - CNN model selection uses a validation subset inside training only
#   - seed = 42
# ============================================================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "cnn_tiles_dataset.csv"

OUT = ROOT / "final_research_results"
MODELS_DIR = OUT / "models"
CM_DIR = OUT / "confusion_matrices"

OUT.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
CM_DIR.mkdir(exist_ok=True)

FEATURES = ["ndvi", "bsi", "mndwi", "iron_oxide", "deg_gap"]
SEED = 42
TEST_SIZE = 0.20
VAL_SIZE_WITHIN_TRAIN = 0.15
BOOTSTRAPS = 500

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# HELPERS
# ============================================================

def now():
    return time.perf_counter()


def pct(x: float) -> float:
    return round(float(x) * 100.0, 2)


def safe_auc(y_true, score):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def balanced_indices(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Random oversampling of the minority class using training data only."""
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


def specificity_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()
    return tn / max(1, tn + fp)


def bootstrap_ci(y_true, y_pred, score, n_boot=BOOTSTRAPS, seed=SEED):
    """Non-parametric 95% bootstrap confidence intervals on the locked test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)

    values = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "specificity": [],
        "f1": [],
        "roc_auc": [],
    }

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)

        yt = y_true[idx]
        yp = y_pred[idx]
        sc = score[idx]

        cm = confusion_matrix(yt, yp, labels=[0, 1])

        values["accuracy"].append(accuracy_score(yt, yp))
        values["precision"].append(precision_score(yt, yp, zero_division=0))
        values["recall"].append(recall_score(yt, yp, zero_division=0))
        values["specificity"].append(specificity_from_cm(cm))
        values["f1"].append(f1_score(yt, yp, zero_division=0))

        if len(np.unique(yt)) > 1:
            values["roc_auc"].append(roc_auc_score(yt, sc))

    out = {}
    for name, vals in values.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[name] = {
                "lower": round(float(lo), 4),
                "upper": round(float(hi), 4),
            }
        else:
            out[name] = {"lower": None, "upper": None}

    return out


def evaluate_model(
    model_name,
    category,
    y_true,
    score,
    y_pred,
    train_time_sec,
    inference_time_sec,
    notes="",
):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    score = np.asarray(score, dtype=float)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    specificity = specificity_from_cm(cm)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = safe_auc(y_true, score)

    ci = bootstrap_ci(y_true, y_pred, score)

    return {
        "model": model_name,
        "category": category,
        "test_samples": int(len(y_true)),
        "accuracy_pct": pct(accuracy),
        "precision_pct": pct(precision),
        "recall_sensitivity_pct": pct(recall),
        "specificity_pct": pct(specificity),
        "f1_pct": pct(f1),
        "roc_auc": round(float(auc), 4) if np.isfinite(auc) else None,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "train_time_sec": round(float(train_time_sec), 4),
        "inference_ms_per_sample": round(
            float(inference_time_sec) * 1000.0 / max(1, len(y_true)), 6
        ),
        "ci95": ci,
        "notes": notes,
    }


def save_confusion_matrix(model_name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1], ["Not mining", "Mining"])
    ax.set_yticks([0, 1], ["Not mining", "Mining"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} — Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )
    fig.savefig(CM_DIR / f"{safe_name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# DATASET
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET}")

raw = pd.read_csv(DATASET)
raw_rows = len(raw)

for col in FEATURES:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")

# Final common cohort: valid label + five spectral features + real image field.
df = raw.dropna(subset=FEATURES + ["label", "tile_image"]).copy()
df = df[df["label"].isin(["mining", "not_mining"])].copy()
df = df[df["tile_image"].astype(str).str.startswith("data:image/")].reset_index(drop=True)

if len(df) < 100:
    raise RuntimeError("Too few valid rows for final research evaluation.")

X = df[FEATURES].astype(float).to_numpy()
y = (df["label"] == "mining").astype(int).to_numpy()

# Group for leakage control.
if "location_name" in df.columns:
    groups = df["location_name"].fillna("").astype(str).str.strip()
else:
    groups = pd.Series([""] * len(df))

# Use row id as a unique fallback group for missing location names.
if "id" in df.columns:
    fallback_ids = df["id"].astype(str)
else:
    fallback_ids = pd.Series([f"row_{i}" for i in range(len(df))])

groups = np.array(
    [
        g if g and g.lower() not in {"nan", "none", "unknown"} else f"__{fallback_ids.iloc[i]}"
        for i, g in enumerate(groups)
    ],
    dtype=object,
)

unique_groups = len(np.unique(groups))

# Prefer location-disjoint 5-fold split when there are enough real groups.
split_strategy = "80/20 stratified holdout"
train_idx = test_idx = None

try:
    # Require enough groups and more than one group contributing to each class.
    group_labels = pd.DataFrame({"group": groups, "y": y}).groupby("group")["y"].agg(["min", "max", "count"])
    if unique_groups >= 10:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        candidates = list(sgkf.split(X, y, groups))
        # Select fold whose test proportion is closest to 20%.
        train_idx, test_idx = min(
            candidates,
            key=lambda pair: abs(len(pair[1]) / len(df) - TEST_SIZE),
        )
        # Confirm both classes exist.
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            raise ValueError("Group split lost a class")
        split_strategy = "location-disjoint StratifiedGroupKFold holdout (5 folds; one fold locked as test)"
except Exception:
    train_idx = test_idx = None

if train_idx is None:
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# Locked test set exported immediately.
test_identity_cols = [c for c in ["id", "location_name", "lat", "lng", "satellite_date", "source"] if c in df.columns]
locked_test = df.iloc[test_idx][test_identity_cols + FEATURES + ["label"]].copy()
locked_test.to_csv(OUT / "locked_test_set.csv", index=False)


# ============================================================
# GEE FIXED SPECTRAL BASELINE
# ============================================================

def gee_baseline_probability(Xv: np.ndarray) -> np.ndarray:
    ndvi, bsi, mndwi, ior, gap = [Xv[:, i] for i in range(5)]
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


# ============================================================
# CLASSICAL MODELS
# ============================================================

def make_mlp():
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


def make_rf():
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )


def make_xgb(scale_pos_weight):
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
        scale_pos_weight=float(scale_pos_weight),
        base_score=0.5,
    )


results = []
prediction_store = {}
roc_store = {}

# GEE
t0 = now()
gee_score = gee_baseline_probability(X_test)
gee_infer = now() - t0
gee_pred = (gee_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "GEE Spectral Baseline",
        "Fixed rule baseline",
        y_test,
        gee_score,
        gee_pred,
        0.0,
        gee_infer,
        "Fixed, transparent spectral rule; not a trained classifier.",
    )
)
prediction_store["GEE Spectral Baseline"] = (gee_score, gee_pred)
roc_store["GEE Spectral Baseline"] = gee_score

# MLP
scaler = StandardScaler().fit(X_train)
mlp_bal = balanced_indices(y_train)

mlp = make_mlp()
t0 = now()
mlp.fit(scaler.transform(X_train[mlp_bal]), y_train[mlp_bal])
mlp_train_time = now() - t0

t0 = now()
mlp_score = mlp.predict_proba(scaler.transform(X_test))[:, 1]
mlp_infer = now() - t0
mlp_pred = (mlp_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "MLP",
        "Classical ML",
        y_test,
        mlp_score,
        mlp_pred,
        mlp_train_time,
        mlp_infer,
        "StandardScaler fitted on training set; minority-class oversampling applied to training only.",
    )
)
prediction_store["MLP"] = (mlp_score, mlp_pred)
roc_store["MLP"] = mlp_score
joblib.dump({"model": mlp, "scaler": scaler}, MODELS_DIR / "final_mlp.joblib")

# Random Forest
rf = make_rf()
t0 = now()
rf.fit(X_train, y_train)
rf_train_time = now() - t0

t0 = now()
rf_score = rf.predict_proba(X_test)[:, 1]
rf_infer = now() - t0
rf_pred = (rf_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "Random Forest",
        "Classical ML",
        y_test,
        rf_score,
        rf_pred,
        rf_train_time,
        rf_infer,
        "400 trees; class_weight='balanced'; training data only.",
    )
)
prediction_store["Random Forest"] = (rf_score, rf_pred)
roc_store["Random Forest"] = rf_score
joblib.dump(rf, MODELS_DIR / "final_random_forest.joblib")

# XGBoost
ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
xgb = make_xgb(ratio)

t0 = now()
xgb.fit(X_train, y_train)
xgb_train_time = now() - t0

t0 = now()
xgb_score = xgb.predict_proba(X_test)[:, 1]
xgb_infer = now() - t0
xgb_pred = (xgb_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "XGBoost",
        "Classical ML",
        y_test,
        xgb_score,
        xgb_pred,
        xgb_train_time,
        xgb_infer,
        f"scale_pos_weight={ratio:.4f}; training data only.",
    )
)
prediction_store["XGBoost"] = (xgb_score, xgb_pred)
roc_store["XGBoost"] = xgb_score
joblib.dump(xgb, MODELS_DIR / "final_xgboost.joblib")


# ============================================================
# 4-QUBIT STATE-VECTOR QUANTUM SIMULATOR
# ============================================================
# State amplitudes are real because this research circuit uses only RY + CNOT.
# No physical quantum hardware or quantum speedup is claimed.

N_QUBITS = 4
STATE_DIM = 2 ** N_QUBITS
Q_DEPTH = 2
Q_EPOCHS = 80
Q_LR = 0.05


def apply_ry_batch(state: np.ndarray, qubit: int, theta) -> np.ndarray:
    """Apply RY to a batch of statevectors. theta may be scalar or length-N vector."""
    mask = 1 << qubit
    idx0 = np.array([i for i in range(STATE_DIM) if (i & mask) == 0], dtype=int)
    idx1 = idx0 | mask

    a = state[:, idx0].copy()
    b = state[:, idx1].copy()

    th = np.asarray(theta, dtype=float)
    if th.ndim == 0:
        c = math.cos(float(th) / 2.0)
        s = math.sin(float(th) / 2.0)
    else:
        c = np.cos(th / 2.0)[:, None]
        s = np.sin(th / 2.0)[:, None]

    out = state.copy()
    out[:, idx0] = c * a - s * b
    out[:, idx1] = s * a + c * b
    return out


def apply_cnot_batch(state: np.ndarray, control: int, target: int) -> np.ndarray:
    mapping = np.arange(STATE_DIM)
    for i in range(STATE_DIM):
        if ((i >> control) & 1) == 1:
            mapping[i] = i ^ (1 << target)

    out = np.empty_like(state)
    out[:, mapping] = state
    return out


def encode_quantum_features(X4: np.ndarray) -> np.ndarray:
    n = len(X4)
    state = np.zeros((n, STATE_DIM), dtype=np.float64)
    state[:, 0] = 1.0

    for q in range(N_QUBITS):
        state = apply_ry_batch(state, q, np.pi * X4[:, q])

    # Ring entanglement.
    state = apply_cnot_batch(state, 0, 1)
    state = apply_cnot_batch(state, 1, 2)
    state = apply_cnot_batch(state, 2, 3)
    state = apply_cnot_batch(state, 3, 0)

    return state


def vqc_probability(X4: np.ndarray, theta: np.ndarray) -> np.ndarray:
    state = encode_quantum_features(X4)

    for layer in range(theta.shape[0]):
        for q in range(N_QUBITS):
            state = apply_ry_batch(state, q, theta[layer, q])

        state = apply_cnot_batch(state, 0, 1)
        state = apply_cnot_batch(state, 1, 2)
        state = apply_cnot_batch(state, 2, 3)
        state = apply_cnot_batch(state, 3, 0)

    readout_idx = np.array(
        [i for i in range(STATE_DIM) if ((i >> 0) & 1) == 1],
        dtype=int,
    )
    p1 = np.sum(state[:, readout_idx] ** 2, axis=1)
    return np.clip(p1, 1e-7, 1.0 - 1e-7)


def train_vqc(X4: np.ndarray, yv: np.ndarray, seed=SEED):
    """Full-batch parameter-shift optimization with Adam."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 0.20, size=(Q_DEPTH, N_QUBITS))

    # Balance training only.
    bi = balanced_indices(yv, seed)
    Xb = X4[bi]
    yb = yv[bi].astype(float)

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    history = []
    best_theta = theta.copy()
    best_loss = float("inf")
    stale = 0

    for epoch in range(1, Q_EPOCHS + 1):
        p = vqc_probability(Xb, theta)
        loss = -np.mean(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p))

        dL_dp = (p - yb) / (p * (1.0 - p))
        grad = np.zeros_like(theta)

        for layer in range(Q_DEPTH):
            for q in range(N_QUBITS):
                plus = theta.copy()
                minus = theta.copy()
                plus[layer, q] += np.pi / 2.0
                minus[layer, q] -= np.pi / 2.0

                dp = 0.5 * (
                    vqc_probability(Xb, plus)
                    - vqc_probability(Xb, minus)
                )

                grad[layer, q] = np.mean(dL_dp * dp)

        # Small L2 regularization.
        grad += 1e-4 * theta

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        mhat = m / (1.0 - beta1 ** epoch)
        vhat = v / (1.0 - beta2 ** epoch)

        theta -= Q_LR * mhat / (np.sqrt(vhat) + eps)

        history.append({"epoch": epoch, "loss": float(loss)})

        if loss < best_loss - 1e-6:
            best_loss = float(loss)
            best_theta = theta.copy()
            stale = 0
        else:
            stale += 1

        if stale >= 20:
            break

    return best_theta, history


def prepare_quantum_projection(train_matrix, test_matrix):
    """Fit all dimensionality reduction and scaling on training data only."""
    std = StandardScaler().fit(train_matrix)
    tr_std = std.transform(train_matrix)
    te_std = std.transform(test_matrix)

    pca = PCA(n_components=4, random_state=SEED).fit(tr_std)
    tr_pca = pca.transform(tr_std)
    te_pca = pca.transform(te_std)

    mm = MinMaxScaler(feature_range=(0.05, 0.95)).fit(tr_pca)
    tr4 = np.clip(mm.transform(tr_pca), 0.0, 1.0)
    te4 = np.clip(mm.transform(te_pca), 0.0, 1.0)

    return tr4, te4, {"standard_scaler": std, "pca": pca, "minmax": mm}


# ============================================================
# VQC — TABULAR QUANTUM CLASSIFIER
# ============================================================

q_train, q_test, q_transform = prepare_quantum_projection(X_train, X_test)

t0 = now()
vqc_theta, vqc_history = train_vqc(q_train, y_train, SEED)
vqc_train_time = now() - t0

t0 = now()
vqc_score = vqc_probability(q_test, vqc_theta)
vqc_infer = now() - t0
vqc_pred = (vqc_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "VQC",
        "Quantum-simulated ML",
        y_test,
        vqc_score,
        vqc_pred,
        vqc_train_time,
        vqc_infer,
        "4-qubit RY+CNOT variational classifier; PCA(5→4) and scaling fitted on training data only; state-vector simulation on classical hardware.",
    )
)
prediction_store["VQC"] = (vqc_score, vqc_pred)
roc_store["VQC"] = vqc_score

np.save(MODELS_DIR / "final_vqc_theta.npy", vqc_theta)
joblib.dump(q_transform, MODELS_DIR / "final_vqc_preprocessing.joblib")
(OUT / "vqc_training_history.json").write_text(
    json.dumps(vqc_history, indent=2), encoding="utf-8"
)


# ============================================================
# QUANTUM KERNEL SVM
# ============================================================

def quantum_feature_state(X4: np.ndarray) -> np.ndarray:
    state = encode_quantum_features(X4)

    # Data re-uploading layer for a richer fixed feature map.
    second = np.roll(X4, shift=-1, axis=1)
    for q in range(N_QUBITS):
        theta = np.pi * (0.5 * X4[:, q] + 0.5 * second[:, q])
        state = apply_ry_batch(state, q, theta)

    state = apply_cnot_batch(state, 0, 1)
    state = apply_cnot_batch(state, 1, 2)
    state = apply_cnot_batch(state, 2, 3)
    state = apply_cnot_batch(state, 3, 0)

    return state


t0 = now()
qk_train_state = quantum_feature_state(q_train)
qk_test_state = quantum_feature_state(q_test)

# ============================================================
# QUANTUM-FEATURE RANDOM FOREST
# ============================================================
# Pipeline:
# Sentinel-2 spectral features
# -> train-only StandardScaler/PCA/MinMax
# -> 4-qubit RY+CNOT quantum feature map
# -> 16-D state-vector features
# -> Random Forest classifier
#
# Quantum stage is classical state-vector simulation.
# This is a hybrid quantum-classical model, not quantum hardware.

t0 = now()

qrf = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1,
)

qrf.fit(qk_train_state, y_train)
qrf_train_time = now() - t0

t0 = now()
qrf_score = qrf.predict_proba(qk_test_state)[:, 1]
qrf_pred = (qrf_score >= 0.5).astype(int)
qrf_infer = now() - t0

results.append(
    evaluate_model(
        "Quantum-Feature Random Forest",
        "Hybrid quantum-classical",
        y_test,
        qrf_score,
        qrf_pred,
        qrf_train_time,
        qrf_infer,
        "4-qubit RY+CNOT quantum feature map -> 16-D state-vector representation -> Random Forest; preprocessing fitted on training data only; classical state-vector simulation; no physical quantum hardware.",
    )
)

prediction_store["Quantum-Feature Random Forest"] = (qrf_score, qrf_pred)
roc_store["Quantum-Feature Random Forest"] = qrf_score

joblib.dump(
    {
        "model": qrf,
        "preprocessing": q_transform,
        "feature_map": "4-qubit RY+CNOT state-vector",
        "input_features": FEATURES,
        "quantum_hardware": False,
        "quantum_simulation": "classical state-vector",
    },
    MODELS_DIR / "final_quantum_feature_random_forest.joblib",
)


# ============================================================
# QUANTUM-FEATURE XGBOOST
# ============================================================
# Quantum feature-map output is used as the input representation
# for a classical XGBoost classifier.

qfxgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=float((y_train == 0).sum() / max(1, (y_train == 1).sum())),
    random_state=SEED,
    n_jobs=-1,
)

t0 = now()
qfxgb.fit(qk_train_state, y_train)
qfxgb_train_time = now() - t0

t0 = now()
qfxgb_score = qfxgb.predict_proba(qk_test_state)[:, 1]
qfxgb_pred = (qfxgb_score >= 0.5).astype(int)
qfxgb_infer = now() - t0

results.append(
    evaluate_model(
        "Quantum-Feature XGBoost",
        "Hybrid quantum-classical",
        y_test,
        qfxgb_score,
        qfxgb_pred,
        qfxgb_train_time,
        qfxgb_infer,
        "4-qubit RY+CNOT quantum feature map -> 16-D state-vector representation -> XGBoost; preprocessing fitted on training data only; classical state-vector simulation; no physical quantum hardware.",
    )
)

prediction_store["Quantum-Feature XGBoost"] = (qfxgb_score, qfxgb_pred)
roc_store["Quantum-Feature XGBoost"] = qfxgb_score

joblib.dump(
    {
        "model": qfxgb,
        "preprocessing": q_transform,
        "feature_map": "4-qubit RY+CNOT state-vector",
        "input_features": FEATURES,
        "quantum_hardware": False,
        "quantum_simulation": "classical state-vector",
    },
    MODELS_DIR / "final_quantum_feature_xgboost.joblib",
)


# Fidelity kernel |<psi(x)|psi(z)>|^2.
K_train = (qk_train_state @ qk_train_state.T) ** 2
K_test = (qk_test_state @ qk_train_state.T) ** 2

qksvm = SVC(
    kernel="precomputed",
    C=1.0,
    class_weight="balanced",
    random_state=SEED,
)
qksvm.fit(K_train, y_train)
qk_train_time = now() - t0

t0 = now()
qk_decision = qksvm.decision_function(K_test)
qk_pred = qksvm.predict(K_test)
qk_infer = now() - t0

# Decision function is the proper continuous score for ROC-AUC.
qk_score = np.asarray(qk_decision, dtype=float)

results.append(
    evaluate_model(
        "Quantum Kernel SVM",
        "Quantum-simulated ML",
        y_test,
        qk_score,
        qk_pred,
        qk_train_time,
        qk_infer,
        "4-qubit fidelity kernel with precomputed state-vector kernel matrix; SVM trained on the training partition only; no physical quantum hardware.",
    )
)
prediction_store["Quantum Kernel SVM"] = (qk_score, qk_pred)
roc_store["Quantum Kernel SVM"] = qk_score
joblib.dump(
    {
        "svc": qksvm,
        "preprocessing": q_transform,
        "train_quantum_states": qk_train_state,
    },
    MODELS_DIR / "final_quantum_kernel_svm.joblib",
)


# ============================================================
# HYBRID QUANTUM MLP
# ============================================================

def mlp_last_hidden_features(model: MLPClassifier, X_scaled: np.ndarray):
    a = X_scaled
    # All matrices except final output layer are hidden layers.
    for W, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        a = np.maximum(0.0, a @ W + b)
    return a


mlp_hidden_train = mlp_last_hidden_features(mlp, scaler.transform(X_train))
mlp_hidden_test = mlp_last_hidden_features(mlp, scaler.transform(X_test))

hqmlp_train4, hqmlp_test4, hqmlp_transform = prepare_quantum_projection(
    mlp_hidden_train, mlp_hidden_test
)

t0 = now()
hqmlp_theta, hqmlp_history = train_vqc(hqmlp_train4, y_train, SEED + 11)
hqmlp_head_time = now() - t0
hqmlp_train_time = mlp_train_time + hqmlp_head_time

t0 = now()
# End-to-end inference timing: MLP hidden extraction + SAVED training transforms + quantum head.
hidden_test_timed = mlp_last_hidden_features(mlp, scaler.transform(X_test))
std_h = hqmlp_transform["standard_scaler"]
pca_h = hqmlp_transform["pca"]
mm_h = hqmlp_transform["minmax"]
timed_test4 = np.clip(
    mm_h.transform(pca_h.transform(std_h.transform(hidden_test_timed))), 0.0, 1.0
)
hqmlp_score = vqc_probability(timed_test4, hqmlp_theta)
hqmlp_infer = now() - t0
hqmlp_pred = (hqmlp_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "Hybrid Quantum MLP",
        "Hybrid classical-quantum",
        y_test,
        hqmlp_score,
        hqmlp_pred,
        hqmlp_train_time,
        hqmlp_infer,
        "Classical MLP hidden representation (16-D) → training-only PCA(16→4) → 4-qubit variational quantum head; state-vector simulation.",
    )
)
prediction_store["Hybrid Quantum MLP"] = (hqmlp_score, hqmlp_pred)
roc_store["Hybrid Quantum MLP"] = hqmlp_score

np.save(MODELS_DIR / "final_hqmlp_theta.npy", hqmlp_theta)
joblib.dump(hqmlp_transform, MODELS_DIR / "final_hqmlp_preprocessing.joblib")
(OUT / "hqmlp_training_history.json").write_text(
    json.dumps(hqmlp_history, indent=2), encoding="utf-8"
)


# ============================================================
# REAL IMAGE CNN
# ============================================================

class TileDataset(Dataset):
    def __init__(self, dataframe, ids, augment=False):
        self.df = dataframe
        self.ids = np.asarray(ids, dtype=int)
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        row = self.df.iloc[self.ids[i]]

        data_url = str(row["tile_image"])
        b64 = data_url.split(",", 1)[1]
        raw_bytes = base64.b64decode(b64)

        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((64, 64))
        x = np.asarray(image, dtype=np.float32) / 255.0

        if self.augment and random.random() < 0.5:
            x = x[:, ::-1].copy()

        x = torch.from_numpy(x.transpose(2, 0, 1))
        target = torch.tensor(float(row["label"] == "mining"), dtype=torch.float32)

        return x, target


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(32, 1)

    def extract_features(self, x):
        return self.features(x).flatten(1)

    def forward(self, x):
        return self.fc(self.extract_features(x)).squeeze(1)


# Validation split is strictly inside the training partition.
train_core_idx, val_idx = train_test_split(
    train_idx,
    test_size=VAL_SIZE_WITHIN_TRAIN,
    stratify=y[train_idx],
    random_state=SEED,
)

train_loader = DataLoader(
    TileDataset(df, train_core_idx, augment=True),
    batch_size=32,
    shuffle=True,
)
val_loader = DataLoader(TileDataset(df, val_idx), batch_size=64, shuffle=False)
test_loader = DataLoader(TileDataset(df, test_idx), batch_size=64, shuffle=False)
all_train_loader = DataLoader(TileDataset(df, train_idx), batch_size=64, shuffle=False)

cnn = SmallCNN().to(DEVICE)

pos_weight = float((y[train_core_idx] == 0).sum() / max(1, (y[train_core_idx] == 1).sum()))
loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=DEVICE)
)
optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)


def cnn_predict(loader):
    cnn.eval()
    ys, scores = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = cnn(xb)
            p = torch.sigmoid(logits).cpu().numpy()

            scores.extend(p.tolist())
            ys.extend(yb.numpy().tolist())

    return np.asarray(ys, dtype=int), np.asarray(scores, dtype=float)


best_state = None
best_val_auc = -np.inf
cnn_history = []
patience = 5
stale = 0

t0 = now()

for epoch in range(1, 21):
    cnn.train()
    epoch_loss = 0.0
    seen = 0

    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()
        logits = cnn(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()

        epoch_loss += float(loss.item()) * len(xb)
        seen += len(xb)

    val_y, val_score = cnn_predict(val_loader)
    val_pred = (val_score >= 0.5).astype(int)
    val_auc = safe_auc(val_y, val_score)
    val_acc = accuracy_score(val_y, val_pred)

    cnn_history.append(
        {
            "epoch": epoch,
            "loss": epoch_loss / max(1, seen),
            "val_auc": val_auc,
            "val_accuracy": float(val_acc),
        }
    )

    if val_auc > best_val_auc + 1e-6:
        best_val_auc = val_auc
        best_state = deepcopy(cnn.state_dict())
        stale = 0
    else:
        stale += 1

    if stale >= patience:
        break

if best_state is None:
    raise RuntimeError("CNN training failed to produce a valid model.")

cnn.load_state_dict(best_state)
cnn_train_time = now() - t0

t0 = now()
cnn_y_test, cnn_score = cnn_predict(test_loader)
cnn_infer = now() - t0

# Confirm the CNN test labels align with locked test indices.
if not np.array_equal(cnn_y_test, y_test):
    raise RuntimeError("CNN test labels do not align with the locked common test set.")

cnn_pred = (cnn_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "CNN",
        "Image deep learning",
        y_test,
        cnn_score,
        cnn_pred,
        cnn_train_time,
        cnn_infer,
        "Real base64 tile_image records decoded from cnn_tiles_dataset.csv; 64×64 RGB; best checkpoint selected on validation AUC; locked test untouched.",
    )
)
prediction_store["CNN"] = (cnn_score, cnn_pred)
roc_store["CNN"] = cnn_score

torch.save(
    {
        "state_dict": cnn.state_dict(),
        "architecture": "Conv(3→8)-Pool-Conv(8→16)-Pool-Conv(16→32)-GAP-Dense",
        "test_split_seed": SEED,
    },
    MODELS_DIR / "final_cnn.pt",
)
(OUT / "cnn_training_history.json").write_text(
    json.dumps(cnn_history, indent=2), encoding="utf-8"
)


# ============================================================
# HYBRID QUANTUM CNN
# ============================================================

def cnn_latent(loader):
    cnn.eval()
    feats, ys = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            f = cnn.extract_features(xb).cpu().numpy()
            feats.append(f)
            ys.extend(yb.numpy().tolist())

    return np.vstack(feats), np.asarray(ys, dtype=int)


t0 = now()
cnn_latent_train, latent_y_train = cnn_latent(all_train_loader)
cnn_latent_test, latent_y_test = cnn_latent(test_loader)
latent_extract_time = now() - t0

if not np.array_equal(latent_y_train, y_train):
    raise RuntimeError("HQ-CNN training latent labels misaligned.")

if not np.array_equal(latent_y_test, y_test):
    raise RuntimeError("HQ-CNN test latent labels misaligned.")

hqcnn_train4, hqcnn_test4, hqcnn_transform = prepare_quantum_projection(
    cnn_latent_train, cnn_latent_test
)

t0 = now()
hqcnn_theta, hqcnn_history = train_vqc(hqcnn_train4, y_train, SEED + 23)
hqcnn_head_time = now() - t0
hqcnn_train_time = cnn_train_time + latent_extract_time + hqcnn_head_time

t0 = now()
# End-to-end test inference: image → CNN latent → saved transform → VQC.
cnn_latent_test_timed, _ = cnn_latent(test_loader)
std_c = hqcnn_transform["standard_scaler"]
pca_c = hqcnn_transform["pca"]
mm_c = hqcnn_transform["minmax"]
hqcnn_test4_timed = np.clip(
    mm_c.transform(pca_c.transform(std_c.transform(cnn_latent_test_timed))),
    0.0,
    1.0,
)
hqcnn_score = vqc_probability(hqcnn_test4_timed, hqcnn_theta)
hqcnn_infer = now() - t0
hqcnn_pred = (hqcnn_score >= 0.5).astype(int)

results.append(
    evaluate_model(
        "Hybrid Quantum CNN",
        "Hybrid classical-quantum",
        y_test,
        hqcnn_score,
        hqcnn_pred,
        hqcnn_train_time,
        hqcnn_infer,
        "CNN 32-D latent representation → training-only PCA(32→4) → 4-qubit variational quantum head; real tile images; state-vector simulation.",
    )
)
prediction_store["Hybrid Quantum CNN"] = (hqcnn_score, hqcnn_pred)
roc_store["Hybrid Quantum CNN"] = hqcnn_score

np.save(MODELS_DIR / "final_hqcnn_theta.npy", hqcnn_theta)
joblib.dump(hqcnn_transform, MODELS_DIR / "final_hqcnn_preprocessing.joblib")
(OUT / "hqcnn_training_history.json").write_text(
    json.dumps(hqcnn_history, indent=2), encoding="utf-8"
)


# ============================================================
# RESULTS + FIGURES
# ============================================================

# Save confusion matrix for every model.
for model_name, (_, pred) in prediction_store.items():
    save_confusion_matrix(model_name, y_test, pred)

# ROC curves — one figure, many model curves.
fig, ax = plt.subplots(figsize=(8, 6))
for model_name, score in roc_store.items():
    fpr, tpr, _ = roc_curve(y_test, score)
    auc = roc_auc_score(y_test, score)
    ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")

ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("QGIF Final ROC Curves — Locked Test Set")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "final_roc_curves.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# Model comparison — F1.
result_df = pd.DataFrame(results).sort_values("f1_pct", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(result_df["model"], result_df["f1_pct"])
ax.set_ylabel("F1-score (%)")
ax.set_title("QGIF Final Model Comparison — F1-score")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(OUT / "final_model_comparison.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# Dataset distribution.
class_counts = df["label"].value_counts().reindex(["not_mining", "mining"], fill_value=0)

fig, ax = plt.subplots(figsize=(6, 5))
ax.bar(["Not mining", "Mining"], class_counts.values)
ax.set_ylabel("Samples")
ax.set_title("QGIF Final Dataset Class Distribution")
for i, value in enumerate(class_counts.values):
    ax.text(i, value, str(int(value)), ha="center", va="bottom")
fig.tight_layout()
fig.savefig(OUT / "final_dataset_distribution.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# Test predictions.
pred_df = locked_test.reset_index(drop=True).copy()
for model_name, (score, pred) in prediction_store.items():
    safe = model_name.lower().replace(" ", "_").replace("-", "_")
    pred_df[f"{safe}_score"] = score
    pred_df[f"{safe}_prediction"] = np.where(pred == 1, "mining", "not_mining")

pred_df.to_csv(OUT / "final_test_predictions.csv", index=False)

# Flatten CI columns for CSV.
csv_rows = []
for r in results:
    row = {k: v for k, v in r.items() if k != "ci95"}
    for metric_name, bounds in r["ci95"].items():
        row[f"{metric_name}_ci95_lower"] = bounds["lower"]
        row[f"{metric_name}_ci95_upper"] = bounds["upper"]
    csv_rows.append(row)

pd.DataFrame(csv_rows).sort_values("f1_pct", ascending=False).to_csv(
    OUT / "final_model_results.csv", index=False
)

# Full JSON.
final_json = {
    "dataset": {
        "file": DATASET.name,
        "raw_rows": int(raw_rows),
        "final_common_cohort": int(len(df)),
        "mining_samples": int(y.sum()),
        "not_mining_samples": int((1 - y).sum()),
        "features": FEATURES,
        "image_field": "tile_image",
    },
    "split": {
        "strategy": split_strategy,
        "seed": SEED,
        "training_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "training_mining": int(y_train.sum()),
        "training_not_mining": int((1 - y_train).sum()),
        "test_mining": int(y_test.sum()),
        "test_not_mining": int((1 - y_test).sum()),
        "unique_location_groups": int(unique_groups),
        "test_set_locked_file": "locked_test_set.csv",
    },
    "quantum_execution": {
        "type": "classical state-vector simulation",
        "qubits": 4,
        "physical_quantum_hardware": False,
        "quantum_speedup_claimed": False,
        "vqc_gates": "RY encoding + CNOT ring entanglement + trainable RY layers",
        "kernel": "state fidelity squared",
    },
    "hyperparameters": {
        "random_forest": {
            "n_estimators": 400,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
        },
        "xgboost": {
            "n_estimators": 400,
            "max_depth": 4,
            "learning_rate": 0.035,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "scale_pos_weight": ratio,
        },
        "mlp": {
            "hidden_layers": [64, 32, 16],
            "activation": "relu",
            "alpha": 0.001,
            "max_iter": 2000,
            "early_stopping": True,
        },
        "cnn": {
            "input": "64x64 RGB tile_image",
            "architecture": "Conv(3→8)-Pool-Conv(8→16)-Pool-Conv(16→32)-GAP-Dense",
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "max_epochs": 20,
            "early_stopping_patience": 5,
        },
        "vqc": {
            "qubits": 4,
            "depth": Q_DEPTH,
            "max_epochs": Q_EPOCHS,
            "learning_rate": Q_LR,
            "optimizer": "Adam with parameter-shift gradient",
            "feature_reduction": "StandardScaler + PCA to 4 + MinMaxScaler",
        },
        "quantum_kernel": {
            "qubits": 4,
            "classifier": "SVC with precomputed fidelity kernel",
            "C": 1.0,
            "class_weight": "balanced",
        },
    },
    "results": sorted(results, key=lambda x: x["f1_pct"], reverse=True),
}

(OUT / "final_model_results.json").write_text(
    json.dumps(final_json, indent=2), encoding="utf-8"
)

manifest = {
    "experiment_name": "QGIF Final Department Research Evaluation",
    "created_at_utc": pd.Timestamp.utcnow().isoformat(),
    "seed": SEED,
    "dataset_sha256_note": "Compute with PowerShell Get-FileHash cnn_tiles_dataset.csv -Algorithm SHA256 and record before presentation.",
    "dataset_rows_used": int(len(df)),
    "split_strategy": split_strategy,
    "locked_test_samples": int(len(test_idx)),
    "test_data_used_for_training": False,
    "physical_quantum_hardware": False,
    "outputs": [
        "final_model_results.csv",
        "final_model_results.json",
        "final_test_predictions.csv",
        "locked_test_set.csv",
        "final_roc_curves.png",
        "final_model_comparison.png",
        "final_dataset_distribution.png",
        "confusion_matrices/",
        "models/",
    ],
}

(OUT / "final_experiment_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)

print("\n" + "=" * 72)
print("QGIF FINAL RESEARCH EXPERIMENT COMPLETE")
print("=" * 72)
print(f"Device: {DEVICE}")
print(f"Dataset rows used: {len(df)}")
print(f"Mining: {int(y.sum())}")
print(f"Not mining: {int((1-y).sum())}")
print(f"Split: {split_strategy}")
print(f"Train: {len(train_idx)}")
print(f"Locked test: {len(test_idx)}")
print("\nFINAL RANKING BY F1:")
print(
    result_df[
        [
            "model",
            "accuracy_pct",
            "precision_pct",
            "recall_sensitivity_pct",
            "specificity_pct",
            "f1_pct",
            "roc_auc",
        ]
    ].to_string(index=False)
)
print(f"\nResults folder: {OUT}")
print("=" * 72)
