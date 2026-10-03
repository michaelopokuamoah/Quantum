from __future__ import annotations

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "qgif_research_expansion_candidates.csv"

OUTDIR = ROOT / "stage_b_results"
OUTDIR.mkdir(exist_ok=True)

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap"
]

SEED = 42


# ============================================================
# LOAD + CLEAN
# ============================================================

df = pd.read_csv(INPUT)

required = FEATURES + [
    "label",
    "site_id",
    "satellite_date",
    "sentinel_image_id"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        "Missing required columns: " + ", ".join(missing)
    )


df = df[
    df["label"].isin(
        ["mining", "not_mining"]
    )
].copy()


for c in FEATURES:
    df[c] = pd.to_numeric(
        df[c],
        errors="coerce"
    )


df = df.dropna(
    subset=FEATURES + [
        "site_id",
        "label"
    ]
).reset_index(drop=True)


# Prevent repeated identical site/image observations.
df = df.drop_duplicates(
    subset=[
        "site_id",
        "sentinel_image_id",
        "label"
    ]
).reset_index(drop=True)


df["target"] = (
    df["label"] == "mining"
).astype(int)


X = df[FEATURES].to_numpy(
    dtype=float
)

y = df["target"].to_numpy(
    dtype=int
)

groups = df["site_id"].astype(
    str
).to_numpy()


# ============================================================
# DATASET HASH
# ============================================================

sha = hashlib.sha256(
    INPUT.read_bytes()
).hexdigest()


# ============================================================
# GEE FIXED SPECTRAL BASELINE
# ============================================================

def clip01(x):
    return np.clip(x, 0.0, 1.0)


def gee_probability(Xv):

    ndvi = Xv[:, 0]
    bsi = Xv[:, 1]
    mndwi = Xv[:, 2]
    ior = Xv[:, 3]
    gap = Xv[:, 4]

    vegetation_stress = clip01(
        (0.65 - ndvi) / 0.45
    )

    exposed_soil = clip01(
        (bsi + 0.20) / 0.50
    )

    dry_surface = clip01(
        (-mndwi - 0.15) / 0.55
    )

    iron_signal = clip01(
        (ior - 0.90) / 1.30
    )

    degradation = clip01(
        gap / 0.50
    )

    score = (
        0.25 * vegetation_stress +
        0.20 * exposed_soil +
        0.20 * dry_surface +
        0.15 * iron_signal +
        0.20 * degradation
    )

    return clip01(score)


# ============================================================
# METRICS
# ============================================================

def evaluate(
    name,
    yt,
    probability
):

    probability = np.asarray(
        probability,
        dtype=float
    )

    pred = (
        probability >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        yt,
        pred,
        labels=[0,1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    try:
        auc = roc_auc_score(
            yt,
            probability
        )
    except Exception:
        auc = np.nan

    return {
        "model": name,

        "accuracy":
            accuracy_score(
                yt,
                pred
            ),

        "precision":
            precision_score(
                yt,
                pred,
                zero_division=0
            ),

        "recall":
            recall_score(
                yt,
                pred,
                zero_division=0
            ),

        "specificity":
            specificity,

        "f1":
            f1_score(
                yt,
                pred,
                zero_division=0
            ),

        "auc":
            auc,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ============================================================
# SITE-DISJOINT CROSS VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=SEED
)


model_names = [
    "GEE Spectral Baseline",
    "Random Forest",
    "XGBoost",
    "MLP"
]


oof = {
    name: np.full(
        len(df),
        np.nan
    )
    for name in model_names
}


fold_records = []


for fold, (
    train_idx,
    test_idx
) in enumerate(
    cv.split(
        X,
        y,
        groups
    ),
    start=1
):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_sites = sorted(
        set(groups[train_idx])
    )

    test_sites = sorted(
        set(groups[test_idx])
    )


    # --------------------------------------------------------
    # GEE BASELINE
    # --------------------------------------------------------

    gee_prob = gee_probability(
        X_test
    )

    oof[
        "GEE Spectral Baseline"
    ][test_idx] = gee_prob


    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    rf = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=SEED + fold,
        min_samples_leaf=2
    )

    rf.fit(
        X_train,
        y_train
    )

    rf_prob = rf.predict_proba(
        X_test
    )[:,1]

    oof[
        "Random Forest"
    ][test_idx] = rf_prob


    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    negatives = max(
        1,
        int(
            (y_train == 0).sum()
        )
    )

    positives = max(
        1,
        int(
            (y_train == 1).sum()
        )
    )

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.90,
        eval_metric="logloss",
        scale_pos_weight=
            negatives / positives,
        random_state=SEED + fold
    )

    xgb.fit(
        X_train,
        y_train
    )

    xgb_prob = xgb.predict_proba(
        X_test
    )[:,1]

    oof[
        "XGBoost"
    ][test_idx] = xgb_prob


    # --------------------------------------------------------
    # MLP
    # --------------------------------------------------------

    mlp = Pipeline([
        (
            "scale",
            StandardScaler()
        ),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(
                    32,
                    16
                ),
                activation="relu",
                alpha=1e-3,
                learning_rate_init=1e-3,
                max_iter=2000,
                early_stopping=True,
                validation_fraction=0.20,
                random_state=SEED + fold
            )
        )
    ])

    mlp.fit(
        X_train,
        y_train
    )

    mlp_prob = mlp.predict_proba(
        X_test
    )[:,1]

    oof[
        "MLP"
    ][test_idx] = mlp_prob


    fold_records.append({
        "fold": fold,

        "training_rows":
            len(train_idx),

        "test_rows":
            len(test_idx),

        "training_sites":
            ";".join(
                train_sites
            ),

        "test_sites":
            ";".join(
                test_sites
            ),

        "test_mining":
            int(
                y_test.sum()
            ),

        "test_not_mining":
            int(
                len(y_test)
                - y_test.sum()
            )
    })


# ============================================================
# FINAL OOF METRICS
# ============================================================

results = []

for model_name in model_names:

    probability = oof[
        model_name
    ]

    if np.isnan(
        probability
    ).any():

        raise RuntimeError(
            f"Missing OOF predictions for {model_name}"
        )

    results.append(
        evaluate(
            model_name,
            y,
            probability
        )
    )


result_df = pd.DataFrame(
    results
)

for metric in [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "auc"
]:

    result_df[
        metric
    ] = (
        result_df[
            metric
        ] * 100
    )


# ============================================================
# SAVE
# ============================================================

clean_columns = [
    "id",
    "site_id",
    "location_name",
    "lat",
    "lng",
    "satellite_date",
    "label",
    "verification_method",
    "verification_reference",
    "label_confidence",
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
    "sentinel_image_id",
    "cloud_percentage"
]

clean_columns = [
    c for c in clean_columns
    if c in df.columns
]


df[
    clean_columns
].to_csv(
    OUTDIR /
    "stage_b_clean_dataset.csv",
    index=False
)


pd.DataFrame(
    fold_records
).to_csv(
    OUTDIR /
    "stage_b_grouped_folds.csv",
    index=False
)


result_df.to_csv(
    OUTDIR /
    "stage_b_classical_metrics.csv",
    index=False
)


prediction_df = df[
    [
        "site_id",
        "location_name",
        "satellite_date",
        "label"
    ]
].copy()


for name in model_names:

    safe = (
        name.lower()
        .replace(" ", "_")
    )

    prediction_df[
        safe + "_probability"
    ] = oof[
        name
    ]


prediction_df.to_csv(
    OUTDIR /
    "stage_b_oof_predictions.csv",
    index=False
)


metadata = {

    "experiment":
        "QGIF Stage-B spectral site-disjoint evaluation",

    "dataset":
        str(
            INPUT.name
        ),

    "dataset_sha256":
        sha,

    "samples":
        int(
            len(df)
        ),

    "mining_observations":
        int(
            y.sum()
        ),

    "not_mining_observations":
        int(
            len(y)-y.sum()
        ),

    "unique_sites":
        int(
            len(
                np.unique(
                    groups
                )
            )
        ),

    "positive_sites":
        sorted(
            df.loc[
                df.target == 1,
                "site_id"
            ].unique().tolist()
        ),

    "negative_sites":
        sorted(
            df.loc[
                df.target == 0,
                "site_id"
            ].unique().tolist()
        ),

    "features":
        FEATURES,

    "split_strategy":
        "4-fold StratifiedGroupKFold; site_id is the group; no site may appear in both training and testing within a fold",

    "seed":
        SEED,

    "important_limitations": [
        "Temporal observations from the same site are not independent spatial sites.",
        "Known-location negative labels remain candidate provenance until external verification is documented.",
        "CNN and Hybrid Quantum CNN are not evaluated on Stage-B because this spectral collector does not contain real tile_image inputs.",
        "Illegal status cannot be inferred from spectral imagery alone; detected mining activity must later be compared with concession/licence data."
    ]
}


with open(
    OUTDIR /
    "stage_b_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=2
    )


print()
print("=" * 78)
print("QGIF STAGE-B SITE-DISJOINT RESULTS")
print("=" * 78)

print(
    result_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "auc",
            "tn",
            "fp",
            "fn",
            "tp"
        ]
    ].to_string(
        index=False,
        float_format=lambda x:
            f"{x:.2f}"
    )
)

print()
print("Samples:", len(df))
print("Mining:", int(y.sum()))
print("Not mining:", int(len(y)-y.sum()))
print("Unique sites:", len(np.unique(groups)))

print()
print("Results saved to:")
print(OUTDIR)

