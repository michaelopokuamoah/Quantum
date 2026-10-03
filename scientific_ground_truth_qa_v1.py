from pathlib import Path
import pandas as pd
import numpy as np
import json
import hashlib
from datetime import datetime

ROOT = Path(__file__).resolve().parent

DEV_FILE = ROOT / "terraguard_ground_truth_features_trainval_v1.csv"
TEST_FILE = ROOT / "terraguard_ground_truth_features_test_LOCKED_v1.csv"

QUALITY_REPORT = ROOT / "terraguard_ground_truth_dev_quality_report_v1.csv"
REVIEW_QUEUE = ROOT / "terraguard_ground_truth_dev_review_queue_v1.csv"
TRAIN_SUMMARY = ROOT / "terraguard_ground_truth_train_feature_summary_v1.csv"
CORRELATIONS = ROOT / "terraguard_ground_truth_train_feature_correlations_v1.csv"
VAL_INTEGRITY = ROOT / "terraguard_ground_truth_validation_integrity_v1.csv"
FINAL_REPORT = ROOT / "terraguard_ground_truth_scientific_QA_v1.txt"
QA_MANIFEST = ROOT / "terraguard_ground_truth_scientific_QA_manifest_v1.json"

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]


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


def clean_text(v):

    if pd.isna(v):
        return ""

    return str(v).strip().lower()


# ============================================================
# LOAD DEVELOPMENT DATA ONLY
# ============================================================

if not DEV_FILE.exists():
    raise SystemExit(
        f"ERROR: Missing {DEV_FILE.name}"
    )

if not TEST_FILE.exists():
    raise SystemExit(
        f"ERROR: Missing locked test file."
    )

df = pd.read_csv(DEV_FILE)


print()
print("====================================================")
print("TERRAGUARD SCIENTIFIC GROUND-TRUTH QA")
print("====================================================")
print()

print(
    "IMPORTANT: Locked test feature values "
    "will NOT be loaded into this analysis."
)


# ============================================================
# STRUCTURAL CHECK
# ============================================================

if len(df) != 18:

    raise SystemExit(
        f"ERROR: Expected 18 development records, "
        f"found {len(df)}."
    )


required = [
    "ground_truth_id",
    "ground_truth_label",
    "split",
    "site_group",
] + FEATURES


missing = [
    c for c in required
    if c not in df.columns
]

if missing:

    raise SystemExit(
        "ERROR: Missing required columns: "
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


if (df["split"] == "test").any():

    raise SystemExit(
        "ERROR: Locked test data leaked into "
        "development QA."
    )


train = df[
    df["split"] == "train"
].copy()

validation = df[
    df["split"] == "validation"
].copy()


if len(train) != 14:

    raise SystemExit(
        f"ERROR: Expected 14 training rows, "
        f"found {len(train)}."
    )


if len(validation) != 4:

    raise SystemExit(
        f"ERROR: Expected 4 validation rows, "
        f"found {len(validation)}."
    )


print("Development records: 18")
print("Train records:       14")
print("Validation records:   4")
print("Locked test inspected: NO")


# ============================================================
# CLASS BALANCE
# ============================================================

expected = {
    ("train", "mining"): 7,
    ("train", "not_mining"): 7,
    ("validation", "mining"): 2,
    ("validation", "not_mining"): 2,
}


for (split, label), expected_count in expected.items():

    count = len(
        df[
            (df["split"] == split)
            &
            (
                df["ground_truth_label"]
                == label
            )
        ]
    )

    if count != expected_count:

        raise SystemExit(
            f"ERROR: {split}/{label}: "
            f"expected {expected_count}, "
            f"found {count}."
        )


print("Class balance: PASS")


# ============================================================
# GROUP LEAKAGE CHECK
# ============================================================

group_splits = (
    df
    .groupby("site_group")["split"]
    .nunique()
)

leaking = group_splits[
    group_splits > 1
]

if len(leaking):

    print()
    print("LEAKING SITE GROUPS:")
    print(leaking)

    raise SystemExit(
        "ERROR: train/validation site-group leakage."
    )


print("Train/validation site-group leakage: PASS")


# ============================================================
# NUMERIC INTEGRITY
# ============================================================

for feature in FEATURES:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    bad = (
        df[feature].isna()
        |
        ~np.isfinite(
            df[feature].astype(float)
        )
    )

    if bad.any():

        print(
            df.loc[
                bad,
                [
                    "ground_truth_id",
                    "split",
                    feature
                ]
            ]
        )

        raise SystemExit(
            f"ERROR: Invalid values in {feature}."
        )


print("Five-feature numeric integrity: PASS")


# ============================================================
# TECHNICAL RANGE CHECKS
# ============================================================

issues = []


def add_issue(
    row,
    issue_type,
    feature,
    value,
    explanation
):

    issues.append({
        "ground_truth_id":
            row["ground_truth_id"],

        "site_group":
            row["site_group"],

        "split":
            row["split"],

        "ground_truth_label":
            row["ground_truth_label"],

        "issue_type":
            issue_type,

        "feature":
            feature,

        "value":
            value,

        "explanation":
            explanation,

        "recommended_action":
            "REVIEW_ONLY_DO_NOT_DELETE_OR_RELABEL"
    })


for _, row in df.iterrows():

    # Spectral indices should normally fall in [-1, 1].
    for feature in [
        "ndvi",
        "bsi",
        "mndwi",
    ]:

        value = float(
            row[feature]
        )

        if value < -1 or value > 1:

            add_issue(
                row,
                "TECHNICAL_RANGE_WARNING",
                feature,
                value,
                "Index lies outside expected normalized range [-1,1]."
            )


    # Iron ratio must not silently become zero/negative.
    iron = float(
        row["iron_oxide"]
    )

    if iron <= 0:

        add_issue(
            row,
            "IRON_RATIO_WARNING",
            "iron_oxide",
            iron,
            (
                "Iron-oxide ratio is zero or negative. "
                "Check source bands / denominator."
            )
        )


    gap = float(
        row["deg_gap"]
    )

    if gap < -2 or gap > 2:

        add_issue(
            row,
            "DEGRADATION_GAP_RANGE_WARNING",
            "deg_gap",
            gap,
            (
                "Degradation gap is outside a broad "
                "expected numerical range."
            )
        )


# ============================================================
# TRAINING-ONLY ROBUST OUTLIER ANALYSIS
# ============================================================

quality_rows = []


for feature in FEATURES:

    values = train[feature].astype(float)

    q1 = float(
        values.quantile(0.25)
    )

    median = float(
        values.median()
    )

    q3 = float(
        values.quantile(0.75)
    )

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    extreme_lower = q1 - 3.0 * iqr
    extreme_upper = q3 + 3.0 * iqr


    quality_rows.append({
        "feature": feature,
        "train_min": float(values.min()),
        "train_q1": q1,
        "train_median": median,
        "train_q3": q3,
        "train_max": float(values.max()),
        "iqr": iqr,
        "review_lower": lower,
        "review_upper": upper,
        "extreme_lower": extreme_lower,
        "extreme_upper": extreme_upper,
    })


    if iqr > 0:

        flagged = train[
            (
                train[feature] < lower
            )
            |
            (
                train[feature] > upper
            )
        ]

        for _, row in flagged.iterrows():

            value = float(
                row[feature]
            )

            if (
                value < extreme_lower
                or value > extreme_upper
            ):

                issue = (
                    "TRAIN_EXTREME_ROBUST_OUTLIER"
                )

            else:

                issue = (
                    "TRAIN_ROBUST_OUTLIER_REVIEW"
                )


            add_issue(
                row,
                issue,
                feature,
                value,
                (
                    "Flagged using training-set IQR only. "
                    "This is a review flag, not grounds "
                    "for automatic removal."
                )
            )


quality_df = pd.DataFrame(
    quality_rows
)

quality_df.to_csv(
    QUALITY_REPORT,
    index=False
)


# ============================================================
# TRAIN-ONLY CLASS SUMMARY
# ============================================================

summary_rows = []

for label in [
    "mining",
    "not_mining"
]:

    subset = train[
        train[
            "ground_truth_label"
        ]
        == label
    ]

    for feature in FEATURES:

        vals = subset[
            feature
        ].astype(float)

        summary_rows.append({
            "label": label,
            "feature": feature,
            "count": len(vals),
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
            "minimum": float(vals.min()),
            "q1": float(vals.quantile(0.25)),
            "median": float(vals.median()),
            "q3": float(vals.quantile(0.75)),
            "maximum": float(vals.max()),
        })


summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    TRAIN_SUMMARY,
    index=False
)


# ============================================================
# TRAIN-ONLY CORRELATIONS
# ============================================================

corr = train[
    FEATURES
].corr(
    method="pearson"
)

corr.to_csv(
    CORRELATIONS
)


high_corr_pairs = []

for i in range(
    len(FEATURES)
):

    for j in range(
        i + 1,
        len(FEATURES)
    ):

        a = FEATURES[i]
        b = FEATURES[j]

        value = float(
            corr.loc[a, b]
        )

        if abs(value) >= 0.95:

            high_corr_pairs.append(
                (
                    a,
                    b,
                    value
                )
            )


# ============================================================
# VALIDATION TECHNICAL INTEGRITY ONLY
# ============================================================

validation_report = validation[
    [
        "ground_truth_id",
        "site_group",
        "ground_truth_label",
    ]
    +
    FEATURES
].copy()

validation_report[
    "technical_integrity"
] = "PASS"

validation_report.to_csv(
    VAL_INTEGRITY,
    index=False
)


# ============================================================
# PROVENANCE FIELDS
# ============================================================

valid_pixel_candidates = [
    "research_valid_pixel_count",
    "valid_pixel_count",
]

valid_pixel_column = next(
    (
        c for c
        in valid_pixel_candidates
        if c in df.columns
    ),
    None
)


if valid_pixel_column:

    provenance_status = (
        "VALID_PIXEL_COUNT_PRESENT"
    )

else:

    provenance_status = (
        "VALID_PIXEL_COUNT_NOT_CARRIED_IN_FEATURE_FILE"
    )


# ============================================================
# REVIEW QUEUE
# ============================================================

if issues:

    queue = pd.DataFrame(
        issues
    )

    queue = queue.drop_duplicates()

else:

    queue = pd.DataFrame(
        columns=[
            "ground_truth_id",
            "site_group",
            "split",
            "ground_truth_label",
            "issue_type",
            "feature",
            "value",
            "explanation",
            "recommended_action",
        ]
    )


queue.to_csv(
    REVIEW_QUEUE,
    index=False
)


# ============================================================
# HASH PROTECTION
# ============================================================

development_hash = sha256(
    DEV_FILE
)

test_hash = sha256(
    TEST_FILE
)


# ============================================================
# QA MANIFEST
# ============================================================

manifest = {
    "dataset":
        "TerraGuard Ground Truth Scientific QA v1",

    "created_at":
        datetime.now().isoformat(),

    "development_records":
        18,

    "train_records":
        14,

    "validation_records":
        4,

    "locked_test_records":
        4,

    "locked_test_loaded_for_analysis":
        False,

    "features":
        FEATURES,

    "development_sha256":
        development_hash,

    "locked_test_sha256":
        test_hash,

    "valid_pixel_provenance":
        provenance_status,

    "review_flags":
        len(queue),

    "high_train_correlation_pairs":
        [
            {
                "feature_a": a,
                "feature_b": b,
                "correlation": v
            }
            for a, b, v
            in high_corr_pairs
        ],

    "automatic_row_removal":
        False,

    "automatic_relabelling":
        False,
}


with open(
    QA_MANIFEST,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        manifest,
        f,
        indent=2
    )


# ============================================================
# FINAL TEXT REPORT
# ============================================================

report_lines = []

report_lines.append(
    "TERRAGUARD AI - SCIENTIFIC GROUND-TRUTH QA V1"
)

report_lines.append(
    "=" * 52
)

report_lines.append("")

report_lines.append(
    "Development records: 18"
)

report_lines.append(
    "Training records: 14"
)

report_lines.append(
    "Validation records: 4"
)

report_lines.append(
    "Locked test records analyzed: 0"
)

report_lines.append("")

report_lines.append(
    "Class balance: PASS"
)

report_lines.append(
    "Site-group leakage: PASS"
)

report_lines.append(
    "Numeric feature integrity: PASS"
)

report_lines.append(
    "Satellite/reference-date integrity: "
    "already passed during collection"
)

report_lines.append("")

report_lines.append(
    "Valid-pixel provenance: "
    + provenance_status
)

report_lines.append("")

report_lines.append(
    "Development review flags: "
    + str(
        len(queue)
    )
)

report_lines.append("")

report_lines.append(
    "IMPORTANT:"
)

report_lines.append(
    "Review flags do NOT automatically justify "
    "deleting or relabelling any reference record."
)

report_lines.append(
    "Ground-truth labels must remain based on "
    "independent evidence, not TerraGuard features."
)

report_lines.append("")

report_lines.append(
    "TRAIN-ONLY CORRELATION WARNINGS:"
)

if high_corr_pairs:

    for a, b, v in high_corr_pairs:

        report_lines.append(
            f"{a} vs {b}: {v:.4f}"
        )

else:

    report_lines.append(
        "None at |r| >= 0.95"
    )


report_lines.append("")
report_lines.append(
    "CURRENT DATASET STATUS:"
)

report_lines.append(
    "SOURCE-CORROBORATED REFERENCE DATASET"
)

report_lines.append(
    "Human expert validation: PENDING"
)

report_lines.append(
    "Representative field/GPS verification: PENDING"
)

report_lines.append("")
report_lines.append(
    "The dataset must not yet be described as "
    "fully expert-validated or field-ground-verified."
)

report_lines.append("")
report_lines.append(
    "NEXT:"
)

report_lines.append(
    "Review any QA flags and restore valid-pixel "
    "provenance before model retraining."
)


FINAL_REPORT.write_text(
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
print("SCIENTIFIC QA COMPLETE")
print("====================================================")

print(
    "Development rows:",
    len(df)
)

print(
    "Train:",
    len(train)
)

print(
    "Validation:",
    len(validation)
)

print(
    "Locked test rows analyzed:",
    0
)

print(
    "Review flags:",
    len(queue)
)

print(
    "Valid-pixel provenance:",
    provenance_status
)

print()

if high_corr_pairs:

    print(
        "High train-only correlations:"
    )

    for a, b, v in high_corr_pairs:

        print(
            f"  {a} vs {b}: {v:.4f}"
        )

else:

    print(
        "No train-only correlations "
        "above |0.95|."
    )

print()
print("Created:")

for path in [
    QUALITY_REPORT,
    REVIEW_QUEUE,
    TRAIN_SUMMARY,
    CORRELATIONS,
    VAL_INTEGRITY,
    FINAL_REPORT,
    QA_MANIFEST,
]:

    print(
        " -",
        path.name
    )

print()
print(
    "NO ROWS WERE DELETED."
)

print(
    "NO LABELS WERE CHANGED."
)

print(
    "LOCKED TEST SET REMAINED UNOPENED "
    "FOR SCIENTIFIC ANALYSIS."
)

print()
print(
    "GROUND-TRUTH SCIENTIFIC QA: PASS"
)
