from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

DEV = (
    ROOT /
    "TerraGuard_Ground_Truth_v1_FINAL" /
    "terraguard_ground_truth_features_trainval_v1.csv"
)

PRED = (
    ROOT /
    "terraguard_gt_v1_retraining" /
    "stage_a1_group_cv_predictions.csv"
)

OUT = (
    ROOT /
    "terraguard_gt_v1_retraining"
)

if not DEV.exists():
    raise SystemExit("ERROR: development feature file missing.")

if not PRED.exists():
    raise SystemExit("ERROR: Stage A1 prediction file missing.")


dev = pd.read_csv(DEV)

pred = pd.read_csv(PRED)


# ------------------------------------------------------------
# Locked-test guard
# ------------------------------------------------------------

dev["split"] = (
    dev["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

if (dev["split"] == "test").any():
    raise SystemExit(
        "CRITICAL ERROR: locked test record found."
    )


rf = (
    pred[
        pred["model"] == "Random_Forest"
    ]
    .copy()
)


if len(rf) != len(dev):
    raise SystemExit(
        f"ERROR: expected {len(dev)} RF OOF predictions, "
        f"found {len(rf)}."
    )


# ------------------------------------------------------------
# Merge predictions with feature values
# ------------------------------------------------------------

features = [
    "ground_truth_id",
    "site_group",
    "ground_truth_label",
    "split",
    "location_name",
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

available = [
    c for c in features
    if c in dev.columns
]

merged = rf.merge(
    dev[available],
    on=[
        "ground_truth_id",
        "site_group"
    ],
    how="left",
    suffixes=("_prediction", "_reference")
)


merged["correct"] = (
    merged["actual_label"]
    ==
    merged["predicted_label"]
)


merged["error_type"] = "CORRECT"

merged.loc[
    (
        (merged["actual_label"] == "not_mining")
        &
        (merged["predicted_label"] == "mining")
    ),
    "error_type"
] = "FALSE_POSITIVE"

merged.loc[
    (
        (merged["actual_label"] == "mining")
        &
        (merged["predicted_label"] == "not_mining")
    ),
    "error_type"
] = "FALSE_NEGATIVE"


# ------------------------------------------------------------
# Print mistakes
# ------------------------------------------------------------

mistakes = (
    merged[
        ~merged["correct"]
    ]
    .copy()
)


display_cols = [
    "ground_truth_id",
    "site_group",
]

if "location_name" in merged.columns:
    display_cols.append(
        "location_name"
    )

display_cols += [
    "actual_label",
    "predicted_label",
    "mining_probability",
    "error_type",
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]


print()
print("====================================================")
print("RANDOM FOREST GROUP-CV ERROR ANALYSIS")
print("====================================================")

print()
print("Development records:", len(merged))
print("Correct:", int(merged["correct"].sum()))
print("Errors:", int((~merged["correct"]).sum()))
print("Locked test records loaded: 0")


print()
print("ERROR COUNTS")
print(
    merged[
        "error_type"
    ]
    .value_counts()
    .to_string()
)


print()
print("MISCLASSIFIED DEVELOPMENT LOCATIONS")
print("-----------------------------------")

if len(mistakes) == 0:

    print("None")

else:

    print(
        mistakes[
            display_cols
        ]
        .sort_values(
            by=[
                "error_type",
                "mining_probability"
            ]
        )
        .to_string(
            index=False
        )
    )


# ------------------------------------------------------------
# Correct records
# ------------------------------------------------------------

print()
print("CORRECTLY CLASSIFIED LOCATIONS")
print("------------------------------")

print(
    merged[
        merged["correct"]
    ][
        display_cols
    ]
    .sort_values(
        by="actual_label"
    )
    .to_string(
        index=False
    )
)


# ------------------------------------------------------------
# Feature summaries by class
# ------------------------------------------------------------

feature_cols = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

print()
print("FEATURE SUMMARY BY REFERENCE CLASS")
print("----------------------------------")

summary = (
    dev.groupby(
        "ground_truth_label"
    )[feature_cols]
    .agg(
        [
            "mean",
            "median",
            "min",
            "max"
        ]
    )
)

print(
    summary.to_string()
)


# ------------------------------------------------------------
# Probability uncertainty
# ------------------------------------------------------------

merged["distance_from_0_5"] = (
    merged["mining_probability"]
    - 0.5
).abs()

uncertain = (
    merged.sort_values(
        "distance_from_0_5"
    )
    .head(8)
)


print()
print("MOST UNCERTAIN RANDOM FOREST PREDICTIONS")
print("----------------------------------------")

uncertain_cols = [
    "ground_truth_id",
    "site_group",
]

if "location_name" in merged.columns:
    uncertain_cols.append(
        "location_name"
    )

uncertain_cols += [
    "actual_label",
    "predicted_label",
    "mining_probability",
    "correct",
]


print(
    uncertain[
        uncertain_cols
    ]
    .to_string(
        index=False
    )
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

merged.to_csv(
    OUT /
    "stage_a2_random_forest_error_analysis.csv",
    index=False
)

mistakes.to_csv(
    OUT /
    "stage_a2_random_forest_misclassified_sites.csv",
    index=False
)

summary.to_csv(
    OUT /
    "stage_a2_feature_summary_by_class.csv"
)


print()
print("====================================================")
print("STAGE A2 ERROR ANALYSIS: PASS")
print("====================================================")

print()
print("LOCKED TEST RECORDS LOADED: 0")
print("LOCKED TEST REMAINS UNTOUCHED: PASS")

print()
print("Next decision:")
print(
    "Use these errors to design Ground Truth v2 "
    "with more independent site groups."
)
