from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


ROOT = Path.cwd()

RELEASE = ROOT / "TerraGuard_Ground_Truth_v1_FINAL"

DEV_FILE = (
    RELEASE /
    "terraguard_ground_truth_features_trainval_v1.csv"
)

OUT = ROOT / "terraguard_gt_v1_retraining"

OUT.mkdir(exist_ok=True)


print()
print("====================================================")
print("TERRAGUARD STAGE A1 - GROUP-AWARE CV")
print("====================================================")


# ------------------------------------------------------------
# LOAD DEVELOPMENT DATA ONLY
# ------------------------------------------------------------

if not DEV_FILE.exists():
    raise SystemExit(
        "ERROR: frozen development feature file not found."
    )

df = pd.read_csv(DEV_FILE)

if len(df) != 18:
    raise SystemExit(
        f"ERROR: expected 18 development rows, found {len(df)}."
    )


required = [
    "ground_truth_id",
    "site_group",
    "ground_truth_label",
    "split",
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise SystemExit(
        "ERROR: missing columns: "
        + ", ".join(missing)
    )


df["split"] = (
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["ground_truth_label"] = (
    df["ground_truth_label"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# ------------------------------------------------------------
# ABSOLUTE LOCKED-TEST GUARD
# ------------------------------------------------------------

if (df["split"] == "test").any():
    raise SystemExit(
        "CRITICAL ERROR: locked test records entered Stage A1."
    )


allowed = {
    "train",
    "validation",
}

if not set(df["split"].unique()).issubset(allowed):
    raise SystemExit(
        "ERROR: unexpected split value found."
    )


print("Development rows:", len(df))
print(
    "Original train rows:",
    int((df["split"] == "train").sum())
)
print(
    "Original validation rows:",
    int((df["split"] == "validation").sum())
)
print("LOCKED TEST RECORDS LOADED: 0")


# ------------------------------------------------------------
# FEATURES
# ------------------------------------------------------------

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]


for feature in FEATURES:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )


if df[FEATURES].isna().any().any():
    raise SystemExit(
        "ERROR: invalid development feature values."
    )


label_map = {
    "not_mining": 0,
    "mining": 1,
}


y_series = (
    df["ground_truth_label"]
    .map(label_map)
)


if y_series.isna().any():
    raise SystemExit(
        "ERROR: unexpected ground-truth label."
    )


X = (
    df[FEATURES]
    .to_numpy(dtype=float)
)

y = (
    y_series
    .to_numpy(dtype=int)
)

groups = (
    df["site_group"]
    .astype(str)
    .to_numpy()
)


unique_groups = sorted(
    set(groups)
)


print(
    "Unique development site groups:",
    len(unique_groups)
)


print()
print("Development site groups:")

print(
    df.groupby(
        [
            "site_group",
            "ground_truth_label"
        ]
    )
    .size()
    .to_string()
)


# ------------------------------------------------------------
# MODEL FACTORIES
# ------------------------------------------------------------

def make_mlp():

    return Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(8,),
                    activation="relu",
                    solver="lbfgs",
                    alpha=0.01,
                    max_iter=5000,
                    random_state=42,
                )
            ),
        ]
    )


def make_rf():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=3,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def make_xgb():

    return XGBClassifier(
        objective="binary:logistic",
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=1.0,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )


factories = {
    "MLP": make_mlp,
    "Random_Forest": make_rf,
    "XGBoost": make_xgb,
}


# ------------------------------------------------------------
# LEAVE-ONE-SITE-GROUP-OUT CV
# ------------------------------------------------------------

logo = LeaveOneGroupOut()

result_rows = []
prediction_rows = []


for model_name, factory in factories.items():

    print()
    print(
        "Cross-validating:",
        model_name
    )


    oof_pred = np.full(
        len(df),
        -1,
        dtype=int
    )

    oof_prob = np.full(
        len(df),
        np.nan,
        dtype=float
    )

    fold_number = 0


    for train_idx, hold_idx in logo.split(
        X,
        y,
        groups
    ):

        fold_number += 1

        held_group = str(
            groups[hold_idx][0]
        )


        # Safety check:
        # held group must not appear in training fold.
        train_fold_groups = set(
            groups[train_idx]
        )

        if held_group in train_fold_groups:
            raise SystemExit(
                "CRITICAL ERROR: site-group leakage detected."
            )


        # Training fold must retain both classes.
        if len(np.unique(y[train_idx])) != 2:
            raise SystemExit(
                "ERROR: training fold lost one class "
                f"while holding out {held_group}."
            )


        model = factory()

        model.fit(
            X[train_idx],
            y[train_idx]
        )


        pred = model.predict(
            X[hold_idx]
        )


        prob = (
            model
            .predict_proba(
                X[hold_idx]
            )[:, 1]
        )


        oof_pred[
            hold_idx
        ] = pred

        oof_prob[
            hold_idx
        ] = prob


        for local_i, global_i in enumerate(
            hold_idx
        ):

            prediction_rows.append({
                "model":
                    model_name,

                "fold":
                    fold_number,

                "ground_truth_id":
                    df.iloc[
                        global_i
                    ]["ground_truth_id"],

                "site_group":
                    held_group,

                "original_split":
                    df.iloc[
                        global_i
                    ]["split"],

                "actual_label":
                    df.iloc[
                        global_i
                    ]["ground_truth_label"],

                "predicted_label":
                    (
                        "mining"
                        if int(pred[local_i]) == 1
                        else "not_mining"
                    ),

                "mining_probability":
                    float(
                        prob[local_i]
                    ),
            })


    if (oof_pred < 0).any():
        raise SystemExit(
            f"ERROR: missing predictions for {model_name}."
        )

    if np.isnan(oof_prob).any():
        raise SystemExit(
            f"ERROR: missing probabilities for {model_name}."
        )


    accuracy = float(
        accuracy_score(
            y,
            oof_pred
        )
    )


    balanced = float(
        balanced_accuracy_score(
            y,
            oof_pred
        )
    )


    precision = float(
        precision_score(
            y,
            oof_pred,
            zero_division=0
        )
    )


    recall = float(
        recall_score(
            y,
            oof_pred,
            zero_division=0
        )
    )


    f1 = float(
        f1_score(
            y,
            oof_pred,
            zero_division=0
        )
    )


    try:

        auc = float(
            roc_auc_score(
                y,
                oof_prob
            )
        )

    except Exception:

        auc = float("nan")


    loss = float(
        log_loss(
            y,
            oof_prob,
            labels=[0, 1]
        )
    )


    cm = confusion_matrix(
        y,
        oof_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()


    result_rows.append({
        "model":
            model_name,

        "development_rows":
            int(len(df)),

        "site_groups":
            int(len(unique_groups)),

        "logo_folds":
            int(fold_number),

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced,

        "precision_mining":
            precision,

        "recall_mining":
            recall,

        "f1_mining":
            f1,

        "roc_auc":
            auc,

        "log_loss":
            loss,

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp),

        "locked_test_rows_loaded":
            0,
    })


    print(
        "  Accuracy:",
        round(
            accuracy,
            4
        )
    )

    print(
        "  Balanced Accuracy:",
        round(
            balanced,
            4
        )
    )

    print(
        "  Precision:",
        round(
            precision,
            4
        )
    )

    print(
        "  Recall:",
        round(
            recall,
            4
        )
    )

    print(
        "  F1:",
        round(
            f1,
            4
        )
    )

    print(
        "  ROC-AUC:",
        round(
            auc,
            4
        )
    )

    print(
        "  Log Loss:",
        round(
            loss,
            4
        )
    )


# ------------------------------------------------------------
# SAVE COMPARISON
# ------------------------------------------------------------

results = pd.DataFrame(
    result_rows
)


# Pre-test selection rule:
# 1. highest balanced accuracy
# 2. highest ROC-AUC
# 3. lowest log-loss

results = (
    results
    .sort_values(
        by=[
            "balanced_accuracy",
            "roc_auc",
            "log_loss",
        ],
        ascending=[
            False,
            False,
            True,
        ]
    )
    .reset_index(
        drop=True
    )
)


leader = str(
    results.iloc[0]["model"]
)


results_file = (
    OUT /
    "stage_a1_group_cv_model_comparison.csv"
)

results.to_csv(
    results_file,
    index=False
)


prediction_file = (
    OUT /
    "stage_a1_group_cv_predictions.csv"
)

pd.DataFrame(
    prediction_rows
).to_csv(
    prediction_file,
    index=False
)


# ------------------------------------------------------------
# PRE-TEST DECISION RECORD
# ------------------------------------------------------------

decision = {
    "stage":
        "GT_V1_STAGE_A1_GROUP_AWARE_CV",

    "created_at_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "development_rows":
        int(len(df)),

    "development_site_groups":
        int(len(unique_groups)),

    "locked_test_rows_loaded":
        0,

    "method":
        "LeaveOneGroupOut grouped by site_group",

    "features":
        FEATURES,

    "model_selection_rule": [
        "highest out-of-fold balanced accuracy",
        "highest out-of-fold ROC-AUC",
        "lowest out-of-fold log-loss",
    ],

    "provisional_group_cv_leader":
        leader,

    "note":
        (
            "This is a pilot-scale development dataset. "
            "The locked test set remains unopened."
        ),
}


(
    OUT /
    "STAGE_A1_PRETEST_DECISION.json"
).write_text(
    json.dumps(
        decision,
        indent=2
    ),
    encoding="utf-8"
)


# ------------------------------------------------------------
# REPORT
# ------------------------------------------------------------

report = []

report.append(
    "TERRAGUARD GT V1 - STAGE A1 GROUP-AWARE CV"
)

report.append(
    "=" * 55
)

report.append("")

report.append(
    f"Development rows: {len(df)}"
)

report.append(
    f"Independent site groups: {len(unique_groups)}"
)

report.append(
    "Locked test rows loaded: 0"
)

report.append("")

report.append(
    "MODEL RESULTS"
)

report.append(
    results.to_string(
        index=False
    )
)

report.append("")

report.append(
    "Pre-test selection rule:"
)

report.append(
    "1. Highest balanced accuracy"
)

report.append(
    "2. Highest ROC-AUC"
)

report.append(
    "3. Lowest log-loss"
)

report.append("")

report.append(
    "Provisional group-CV leader: "
    + leader
)

report.append("")

report.append(
    "IMPORTANT:"
)

report.append(
    "The locked test set was not loaded."
)

report.append(
    "These results remain pilot-scale because "
    "the number of independent sites is small."
)


report_file = (
    OUT /
    "STAGE_A1_GROUP_CV_REPORT.txt"
)

report_file.write_text(
    "\n".join(report),
    encoding="utf-8"
)


# ------------------------------------------------------------
# TERMINAL OUTPUT
# ------------------------------------------------------------

print()
print("====================================================")
print("STAGE A1 GROUP-CV RESULTS")
print("====================================================")

print(
    results.to_string(
        index=False
    )
)

print()
print(
    "Provisional group-CV leader:",
    leader
)

print()
print(
    "LOCKED TEST RECORDS LOADED: 0"
)

print(
    "LOCKED TEST REMAINS UNTOUCHED: PASS"
)

print()
print(
    "Report:",
    report_file
)

print()
print(
    "STAGE A1 GROUP-AWARE CV: PASS"
)

print()
print(
    "DO NOT OPEN LOCKED TEST YET."
)
