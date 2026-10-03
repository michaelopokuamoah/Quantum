from pathlib import Path
import pandas as pd
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent

REF = ROOT / "terraguard_ground_truth_reference_v1.csv"
FEATURES = ROOT / "terraguard_ground_truth_features.csv"

OUT_ALL = ROOT / "terraguard_ground_truth_features_v1.csv"

OUT_DEV = (
    ROOT /
    "terraguard_ground_truth_features_trainval_v1.csv"
)

OUT_TEST = (
    ROOT /
    "terraguard_ground_truth_features_test_LOCKED_v1.csv"
)

REPORT = (
    ROOT /
    "terraguard_ground_truth_feature_integrity_v1.txt"
)

LOCK = (
    ROOT /
    "terraguard_ground_truth_feature_lock_v1.json"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


ref = pd.read_csv(REF)
feat = pd.read_csv(FEATURES)


# ====================================================
# BASIC IDENTIFIER CHECK
# ====================================================

if "ground_truth_id" not in ref.columns:
    raise SystemExit(
        "ERROR: reference file has no ground_truth_id."
    )

if "ground_truth_id" not in feat.columns:
    raise SystemExit(
        "ERROR: feature file has no ground_truth_id."
    )


reference_ids = set(
    ref["ground_truth_id"]
    .astype(str)
)

feature_ids = set(
    feat["ground_truth_id"]
    .astype(str)
)


missing = (
    reference_ids
    - feature_ids
)

unexpected = (
    feature_ids
    - reference_ids
)


print()
print(
    "=============================================="
)

print(
    "GROUND-TRUTH FEATURE INTEGRITY AUDIT"
)

print(
    "=============================================="
)

print(
    "Reference IDs:",
    len(reference_ids)
)

print(
    "Feature IDs:",
    len(feature_ids)
)


if missing:

    print()
    print(
        "MISSING IDs:"
    )

    for x in sorted(missing):
        print(" -", x)

    raise SystemExit(
        "ERROR: Some locked reference records "
        "have no collected features."
    )


if unexpected:

    print()
    print(
        "UNEXPECTED IDs:"
    )

    for x in sorted(unexpected):
        print(" -", x)

    raise SystemExit(
        "ERROR: Feature output contains records "
        "outside the locked reference dataset."
    )


# ====================================================
# DUPLICATE CHECK
# ====================================================

dup_counts = (
    feat["ground_truth_id"]
    .astype(str)
    .value_counts()
)

duplicates = (
    dup_counts[
        dup_counts > 1
    ]
)

if len(duplicates):

    print()
    print(
        "DUPLICATE FEATURE RECORDS:"
    )

    print(
        duplicates.to_string()
    )

    raise SystemExit(
        "ERROR: Expected one final feature sample "
        "per ground-truth record."
    )


if len(feat) != 22:

    raise SystemExit(
        f"ERROR: Expected exactly 22 feature rows, "
        f"found {len(feat)}."
    )


print(
    "Exactly 22 unique feature rows: PASS"
)


# ====================================================
# MERGE OFFICIAL SPLIT/LABEL FROM LOCKED REFERENCE
# ====================================================

reference_fields = [
    "ground_truth_id",
    "review_site_id",
    "site_group",
    "ground_truth_label",
    "split",
    "model_use_role",
]

available_reference_fields = [
    c for c in reference_fields
    if c in ref.columns
]

ref_small = (
    ref[
        available_reference_fields
    ]
    .copy()
)


# Remove conflicting collector copies before authoritative merge
for col in [
    "review_site_id",
    "site_group",
    "ground_truth_label",
    "split",
    "model_use_role",
]:

    if col in feat.columns:
        feat = feat.drop(
            columns=[col]
        )


merged = feat.merge(
    ref_small,
    on="ground_truth_id",
    how="left",
    validate="one_to_one"
)


# ====================================================
# DETECT FIVE PRODUCTION FEATURES
# ====================================================

aliases = {

    "ndvi": [
        "ndvi"
    ],

    "bsi": [
        "bsi",
        "bsi_mean"
    ],

    "mndwi": [
        "mndwi",
        "mndwi_mean"
    ],

    "iron_oxide": [
        "iron_oxide",
        "iron_oxide_ratio"
    ],

    "deg_gap": [
        "deg_gap",
        "degradation_gap",
        "ndvi_minus_ndvip10",
        "ndvi_minus_ndvi_p10"
    ],
}


resolved = {}

for canonical, candidates in aliases.items():

    found = [
        c for c in candidates
        if c in merged.columns
    ]

    if not found:

        raise SystemExit(
            f"ERROR: Could not locate production feature "
            f"'{canonical}'. Tried: {candidates}"
        )

    resolved[
        canonical
    ] = found[0]


print()
print(
    "Production feature mapping:"
)

for k, v in resolved.items():
    print(
        f"  {k}: {v}"
    )


# ====================================================
# NUMERIC / FINITE CHECK
# ====================================================

technical_failures = []

for canonical, column in resolved.items():

    numeric = pd.to_numeric(
        merged[column],
        errors="coerce"
    )

    invalid = numeric.apply(
        lambda x:
        pd.isna(x)
        or not math.isfinite(float(x))
    )

    if invalid.any():

        bad_ids = (
            merged.loc[
                invalid,
                "ground_truth_id"
            ]
            .astype(str)
            .tolist()
        )

        technical_failures.append(
            (
                canonical,
                bad_ids
            )
        )


if technical_failures:

    print()
    print(
        "INVALID FEATURE VALUES:"
    )

    for feature, ids in technical_failures:

        print(
            feature,
            ":",
            ", ".join(ids)
        )

    raise SystemExit(
        "ERROR: Missing or non-finite "
        "production feature values detected."
    )


print()
print(
    "Five-feature numeric integrity: PASS"
)


# ====================================================
# OPTIONAL VALID-PIXEL CHECK
# ====================================================

valid_pixel_columns = [
    "research_valid_pixel_count",
    "valid_pixel_count",
]

valid_col = next(
    (
        x for x in valid_pixel_columns
        if x in merged.columns
    ),
    None
)


if valid_col:

    counts = pd.to_numeric(
        merged[valid_col],
        errors="coerce"
    )

    bad = (
        counts.isna()
        |
        (counts <= 0)
    )

    if bad.any():

        print()
        print(
            "INVALID VALID-PIXEL COUNTS:"
        )

        print(
            merged.loc[
                bad,
                [
                    "ground_truth_id",
                    valid_col
                ]
            ].to_string(
                index=False
            )
        )

        raise SystemExit(
            "ERROR: One or more records "
            "has zero/invalid valid pixels."
        )

    print(
        "Valid-pixel integrity: PASS"
    )

else:

    print(
        "WARNING: valid-pixel-count column "
        "not present in feature output."
    )


# ====================================================
# DATE WINDOW TECHNICAL CHECK
# ====================================================

date_candidates = [
    "satellite_date",
    "image_date",
    "scene_date",
]

sat_date_col = next(
    (
        x for x in date_candidates
        if x in merged.columns
    ),
    None
)


if sat_date_col:

    date_ref = ref[
        [
            "ground_truth_id",
            "date_start",
            "date_end"
        ]
    ].copy()

    merged = merged.merge(
        date_ref,
        on="ground_truth_id",
        how="left",
        validate="one_to_one"
    )

    sat = pd.to_datetime(
        merged[sat_date_col],
        errors="coerce"
    )

    start = pd.to_datetime(
        merged["date_start"],
        errors="coerce"
    )

    end = pd.to_datetime(
        merged["date_end"],
        errors="coerce"
    )

    has_window = (
        start.notna()
        &
        end.notna()
    )

    outside = (
        has_window
        &
        (
            sat.isna()
            |
            (sat < start)
            |
            (sat > end)
        )
    )

    if outside.any():

        print()
        print(
            "SATELLITE DATE OUTSIDE REFERENCE WINDOW:"
        )

        print(
            merged.loc[
                outside,
                [
                    "ground_truth_id",
                    sat_date_col,
                    "date_start",
                    "date_end"
                ]
            ].to_string(
                index=False
            )
        )

        raise SystemExit(
            "ERROR: Satellite-date integrity failed."
        )

    print(
        "Satellite-date/reference-window check: PASS"
    )

else:

    print(
        "WARNING: No satellite-date column detected."
    )


# ====================================================
# SPLIT COUNTS
# ====================================================

print()
print(
    "Split counts:"
)

print(
    merged[
        "split"
    ]
    .value_counts()
    .to_string()
)


expected = {
    "train": 14,
    "validation": 4,
    "test": 4,
}

for split, count in expected.items():

    actual = int(
        (
            merged["split"]
            == split
        ).sum()
    )

    if actual != count:

        raise SystemExit(
            f"ERROR: {split} expected "
            f"{count}, found {actual}."
        )


print(
    "Split integrity: PASS"
)


# ====================================================
# DEVELOPMENT VS LOCKED TEST
# ====================================================

development = merged[
    merged["split"].isin(
        [
            "train",
            "validation"
        ]
    )
].copy()


locked_test = merged[
    merged["split"]
    == "test"
].copy()


if len(development) != 18:
    raise SystemExit(
        "ERROR: Expected 18 train+validation records."
    )


if len(locked_test) != 4:
    raise SystemExit(
        "ERROR: Expected 4 locked-test records."
    )


# ====================================================
# SAVE
# ====================================================

merged.to_csv(
    OUT_ALL,
    index=False
)

development.to_csv(
    OUT_DEV,
    index=False
)

locked_test.to_csv(
    OUT_TEST,
    index=False
)


test_hash = sha256(
    OUT_TEST
)

all_hash = sha256(
    OUT_ALL
)


lock = {

    "dataset":
        "TerraGuard Ground Truth Features v1",

    "records":
        22,

    "development_records":
        18,

    "locked_test_records":
        4,

    "production_features":
        resolved,

    "all_features_sha256":
        all_hash,

    "locked_test_features_sha256":
        test_hash,

    "locked_test_policy":
        (
            "Test feature values may undergo technical "
            "integrity checks only. Do not inspect class "
            "separation, tune thresholds, remove outliers, "
            "select features, select models or adjust "
            "hyperparameters using locked-test data."
        ),
}


with open(
    LOCK,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        lock,
        f,
        indent=2
    )


REPORT.write_text(
    f"""
TERRAGUARD GROUND-TRUTH FEATURE INTEGRITY V1
============================================

Total records: 22

Development set:
18
  Train: 14
  Validation: 4

Locked test:
4

Five production features:
{resolved}

Identifier integrity:
PASS

Duplicate check:
PASS

Numeric feature integrity:
PASS

Split integrity:
PASS

Locked-test feature SHA256:
{test_hash}

IMPORTANT
---------
The test set remains locked.

Technical integrity checks are permitted.

Do not use test labels or test feature distributions
for:

- feature engineering
- feature selection
- outlier removal decisions
- threshold selection
- model selection
- hyperparameter tuning
- scaler fitting
- PCA fitting

Model-development decisions must use only
TRAIN and VALIDATION.

""",
    encoding="utf-8"
)


print()
print(
    "=============================================="
)

print(
    "FINAL FEATURE COLLECTION: PASS"
)

print(
    "=============================================="
)

print(
    "All features:",
    OUT_ALL.name
)

print(
    "Development features:",
    OUT_DEV.name
)

print(
    "Locked test features:",
    OUT_TEST.name
)

print(
    "Feature lock:",
    LOCK.name
)

print(
    "Integrity report:",
    REPORT.name
)

print()
print(
    "Locked-test feature SHA256:"
)

print(
    test_hash
)

print()
print(
    "NEXT:"
)

print(
    "Run train/validation-only scientific "
    "feature-quality analysis before retraining."
)
