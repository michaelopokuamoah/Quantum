from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd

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


# ============================================================
# PATHS
# ============================================================

ROOT = Path.cwd()

RELEASE = ROOT / "TerraGuard_Ground_Truth_v1_FINAL"

DEV_FILE = (
    RELEASE /
    "terraguard_ground_truth_features_trainval_v1.csv"
)

RELEASE_MANIFEST = (
    RELEASE /
    "TerraGuard_Ground_Truth_v1_FINAL_manifest.json"
)

OUTPUT = ROOT / "terraguard_gt_v1_retraining"

MODELS = OUTPUT / "models"

OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def safe_auc(y_true, probability):

    try:
        return float(
            roc_auc_score(
                y_true,
                probability
            )
        )
    except Exception:
        return float("nan")


# ============================================================
# VERIFY FROZEN RELEASE
# ============================================================

print()
print("====================================================")
print("TERRAGUARD GT V1 - RETRAINING STAGE A")
print("====================================================")

if not RELEASE.exists():
    raise SystemExit(
        "ERROR: Frozen Ground Truth v1 directory not found."
    )

if not DEV_FILE.exists():
    raise SystemExit(
        "ERROR: Frozen train/validation feature file missing."
    )

if not RELEASE_MANIFEST.exists():
    raise SystemExit(
        "ERROR: Frozen release manifest missing."
    )


manifest = json.loads(
    RELEASE_MANIFEST.read_text(
        encoding="utf-8"
    )
)

expected_hash = (
    manifest
    .get("files", {})
    .get(
        "terraguard_ground_truth_features_trainval_v1.csv"
    )
)

current_hash = sha256(
    DEV_FILE
)

if expected_hash:

    if current_hash != expected_hash:
        raise SystemExit(
            "ERROR: Frozen development dataset hash mismatch."
        )

    print(
        "Frozen development dataset hash: PASS"
    )

else:

    print(
        "WARNING: development hash not found in manifest."
    )


# ============================================================
# LOAD DEVELOPMENT DATA ONLY
# ============================================================

df = pd.read_csv(
    DEV_FILE
)

if len(df) != 18:

    raise SystemExit(
        f"ERROR: expected 18 development records, found {len(df)}."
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


# ============================================================
# TEST-SET LEAKAGE GUARD
# ============================================================

if (df["split"] == "test").any():

    raise SystemExit(
        "CRITICAL ERROR: locked test data entered Stage A."
    )


train = df[
    df["split"] == "train"
].copy()

validation = df[
    df["split"] == "validation"
].copy()


if len(train) != 14:

    raise SystemExit(
        f"ERROR: expected 14 train records, found {len(train)}."
    )

if len(validation) != 4:

    raise SystemExit(
        f"ERROR: expected 4 validation records, found {len(validation)}."
    )


# ============================================================
# SITE GROUP LEAKAGE CHECK
# ============================================================

train_groups = set(
    train["site_group"].astype(str)
)

validation_groups = set(
    validation["site_group"].astype(str)
)

overlap = (
    train_groups
    &
    validation_groups
)

if overlap:

    raise SystemExit(
        "CRITICAL ERROR: train/validation group leakage: "
        + ", ".join(sorted(overlap))
    )


print(
    "Train/validation site-group separation: PASS"
)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]


for feature in FEATURES:

    train[feature] = pd.to_numeric(
        train[feature],
        errors="coerce"
    )

    validation[feature] = pd.to_numeric(
        validation[feature],
        errors="coerce"
    )


if train[FEATURES].isna().any().any():
    raise SystemExit(
        "ERROR: invalid training feature values."
    )

if validation[FEATURES].isna().any().any():
    raise SystemExit(
        "ERROR: invalid validation feature values."
    )


label_map = {
    "not_mining": 0,
    "mining": 1,
}


X_train = (
    train[FEATURES]
    .to_numpy(dtype=float)
)

X_val = (
    validation[FEATURES]
    .to_numpy(dtype=float)
)

y_train = (
    train["ground_truth_label"]
    .map(label_map)
    .to_numpy()
)

y_val = (
    validation["ground_truth_label"]
    .map(label_map)
    .to_numpy()
)


if np.isnan(y_train.astype(float)).any():
    raise SystemExit(
        "ERROR: invalid training labels."
    )

if np.isnan(y_val.astype(float)).any():
    raise SystemExit(
        "ERROR: invalid validation labels."
    )


print()
print(
    "Training samples:",
    len(y_train)
)

print(
    "Validation samples:",
    len(y_val)
)

print(
    "LOCKED TEST RECORDS LOADED:",
    0
)


# ============================================================
# PREDECLARED MODELS
# ============================================================

models = {}


models["MLP"] = Pipeline(
    steps=[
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


models["Random_Forest"] = (
    RandomForestClassifier(
        n_estimators=300,
        max_depth=3,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
)


models["XGBoost"] = (
    XGBClassifier(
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
)


# ============================================================
# TRAIN AND VALIDATE
# ============================================================

results = []
prediction_rows = []


for model_name, model in models.items():

    print()
    print(
        "Training:",
        model_name
    )

    model.fit(
        X_train,
        y_train
    )


    pred = model.predict(
        X_val
    )


    probability = (
        model
        .predict_proba(
            X_val
        )[:, 1]
    )


    accuracy = float(
        accuracy_score(
            y_val,
            pred
        )
    )

    balanced_accuracy = float(
        balanced_accuracy_score(
            y_val,
            pred
        )
    )

    precision = float(
        precision_score(
            y_val,
            pred,
            zero_division=0
        )
    )

    recall = float(
        recall_score(
            y_val,
            pred,
            zero_division=0
        )
    )

    f1 = float(
        f1_score(
            y_val,
            pred,
            zero_division=0
        )
    )

    auc = safe_auc(
        y_val,
        probability
    )

    ll = float(
        log_loss(
            y_val,
            probability,
            labels=[0, 1]
        )
    )


    cm = confusion_matrix(
        y_val,
        pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()


    results.append({
        "model":
            model_name,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "precision_mining":
            precision,

        "recall_mining":
            recall,

        "f1_mining":
            f1,

        "roc_auc":
            auc,

        "log_loss":
            ll,

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp),

        "train_records":
            14,

        "validation_records":
            4,

        "locked_test_records_loaded":
            0,
    })


    for i, (_, row) in enumerate(
        validation.iterrows()
    ):

        prediction_rows.append({
            "model":
                model_name,

            "ground_truth_id":
                row["ground_truth_id"],

            "site_group":
                row["site_group"],

            "actual_label":
                row["ground_truth_label"],

            "predicted_label":
                (
                    "mining"
                    if int(pred[i]) == 1
                    else "not_mining"
                ),

            "mining_probability":
                float(
                    probability[i]
                ),
        })


    joblib.dump(
        model,
        MODELS /
        f"{model_name}_TRAIN_ONLY.joblib"
    )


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
            balanced_accuracy,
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


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT /
    "validation_model_comparison.csv",
    index=False
)


pd.DataFrame(
    prediction_rows
).to_csv(
    OUTPUT /
    "validation_predictions.csv",
    index=False
)


# ============================================================
# VALIDATION STATUS
# ============================================================

best_balanced = (
    results_df[
        "balanced_accuracy"
    ]
    .max()
)

leaders = (
    results_df[
        results_df[
            "balanced_accuracy"
        ]
        == best_balanced
    ]
)


if len(leaders) == 1:

    validation_status = (
        "UNIQUE_BALANCED_ACCURACY_LEADER"
    )

    provisional_model = (
        leaders.iloc[0]["model"]
    )

else:

    validation_status = (
        "BALANCED_ACCURACY_TIE"
    )

    provisional_model = None


# ============================================================
# LOCK CONFIGURATION BEFORE TEST
# ============================================================

config = {
    "stage":
        "GT_V1_RETRAINING_STAGE_A",

    "created_at_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "ground_truth_release":
        "TerraGuard_Ground_Truth_v1_FINAL",

    "development_file_sha256":
        current_hash,

    "production_features":
        FEATURES,

    "records": {
        "train":
            14,

        "validation":
            4,

        "locked_test_loaded":
            0,
    },

    "preprocessing": {
        "MLP":
            "StandardScaler fit on training records only",

        "Random_Forest":
            "No scaling",

        "XGBoost":
            "No scaling",
    },

    "validation_selection_status":
        validation_status,

    "provisional_validation_leader":
        provisional_model,

    "test_policy":
        (
            "Locked test data was not loaded during "
            "training or validation. Final test evaluation "
            "must occur only after Stage A review."
        ),
}


(
    OUTPUT /
    "STAGE_A_MODEL_CONFIG_LOCK.json"
).write_text(
    json.dumps(
        config,
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# REPORT
# ============================================================

report_lines = []

report_lines.append(
    "TERRAGUARD GT V1 - RETRAINING STAGE A"
)

report_lines.append(
    "=" * 48
)

report_lines.append("")

report_lines.append(
    "Train records: 14"
)

report_lines.append(
    "Validation records: 4"
)

report_lines.append(
    "Locked test records loaded: 0"
)

report_lines.append(
    "Site-group leakage: NO"
)

report_lines.append("")

report_lines.append(
    "VALIDATION RESULTS"
)

report_lines.append(
    results_df.to_string(
        index=False
    )
)

report_lines.append("")

report_lines.append(
    "Validation status: "
    + validation_status
)

report_lines.append(
    "Provisional validation leader: "
    + str(
        provisional_model
    )
)

report_lines.append("")

report_lines.append(
    "IMPORTANT: only four independent validation "
    "records are available, so validation metrics "
    "have very high uncertainty."
)

report_lines.append("")

report_lines.append(
    "LOCKED TEST SET HAS NOT BEEN OPENED."
)


(
    OUTPUT /
    "STAGE_A_VALIDATION_REPORT.txt"
).write_text(
    "\n".join(
        report_lines
    ),
    encoding="utf-8"
)


# ============================================================
# TERMINAL SUMMARY
# ============================================================

print()
print("====================================================")
print("STAGE A VALIDATION RESULTS")
print("====================================================")

print(
    results_df.to_string(
        index=False
    )
)

print()
print(
    "Validation selection status:",
    validation_status
)

print(
    "Provisional validation leader:",
    provisional_model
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
    "Output directory:",
    OUTPUT
)

print()
print(
    "RETRAINING STAGE A: PASS"
)

print()
print(
    "DO NOT RUN FINAL TEST YET."
)
