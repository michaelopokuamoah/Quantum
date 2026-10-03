from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

FILE = ROOT / "terraguard_ground_truth_features.csv"
REPORT = ROOT / "terraguard_feature_quality_report.csv"
REVIEW = ROOT / "terraguard_feature_review_queue.csv"

if not FILE.exists():
    raise SystemExit(
        "terraguard_ground_truth_features.csv not found"
    )

df = pd.read_csv(FILE)

features = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

required = [
    "ground_truth_id",
    "site_group",
    "location_name",
    "label",
    "split",
    "satellite_date",
] + features

missing = [c for c in required if c not in df.columns]

if missing:
    raise SystemExit(
        "Missing columns: " + ", ".join(missing)
    )

for c in features + ["cloud_percentage"]:
    if c in df.columns:
        df[c] = pd.to_numeric(
            df[c],
            errors="coerce"
        )


print()
print("====================================================")
print("TERRAGUARD FEATURE QUALITY AUDIT")
print("====================================================")
print("Records:", len(df))


# ----------------------------------------------------
# BASIC MISSING VALUE CHECK
# ----------------------------------------------------

print()
print("=== MISSING FEATURE VALUES ===")

missing_counts = (
    df[features]
    .isna()
    .sum()
)

print(missing_counts)


# ----------------------------------------------------
# FEATURE SUMMARY
# ----------------------------------------------------

print()
print("=== OVERALL FEATURE RANGES ===")

summary = (
    df[features]
    .agg([
        "min",
        "mean",
        "median",
        "max",
        "std",
    ])
    .T
)

print(summary.round(4))


# ----------------------------------------------------
# CLASS-WISE FEATURE SUMMARY
# ----------------------------------------------------

print()
print("=== FEATURE MEANS BY LABEL ===")

class_means = (
    df
    .groupby("label")[features]
    .mean()
)

print(class_means.round(4))


print()
print("=== FEATURE MEDIANS BY LABEL ===")

class_medians = (
    df
    .groupby("label")[features]
    .median()
)

print(class_medians.round(4))


# ----------------------------------------------------
# BUILD QUALITY FLAGS
# ----------------------------------------------------

audit_rows = []

for _, row in df.iterrows():

    reasons = []

    ndvi = row["ndvi"]
    bsi = row["bsi"]
    mndwi = row["mndwi"]
    iron = row["iron_oxide"]
    gap = row["deg_gap"]

    # NDVI should mathematically remain within [-1, 1].
    if pd.isna(ndvi) or ndvi < -1 or ndvi > 1:
        reasons.append(
            "invalid_ndvi_range"
        )

    # MNDWI should mathematically remain within [-1, 1].
    if pd.isna(mndwi) or mndwi < -1 or mndwi > 1:
        reasons.append(
            "invalid_mndwi_range"
        )

    # BSI normally remains near [-1, 1].
    if pd.isna(bsi) or bsi < -1 or bsi > 1:
        reasons.append(
            "unusual_bsi_range"
        )

    # Iron oxide is a ratio rather than normalized index.
    # Very high or zero values deserve inspection.
    if pd.isna(iron):
        reasons.append(
            "missing_iron_oxide"
        )
    elif iron <= 0:
        reasons.append(
            "zero_or_negative_iron_oxide"
        )
    elif iron > 5:
        reasons.append(
            "extreme_iron_oxide_ratio"
        )

    # mean NDVI - P10 should normally be >= 0.
    if pd.isna(gap):
        reasons.append(
            "missing_deg_gap"
        )
    elif gap < 0:
        reasons.append(
            "negative_deg_gap"
        )
    elif gap > 1:
        reasons.append(
            "extreme_deg_gap"
        )

    # The GEE route filters scenes with cloud percentage <20.
    if "cloud_percentage" in df.columns:

        cloud = row.get(
            "cloud_percentage"
        )

        if pd.notna(cloud) and cloud >= 20:
            reasons.append(
                "cloud_percentage_ge_20"
            )

    name = str(
        row["location_name"]
    ).lower()

    # Dedicated sanity check for known water controls.
    if (
        "lake" in name
        or "water control" in name
    ):

        if pd.notna(mndwi) and mndwi <= 0:
            reasons.append(
                "water_control_nonpositive_mndwi"
            )

    audit_rows.append({
        "ground_truth_id":
            row["ground_truth_id"],

        "site_group":
            row["site_group"],

        "location_name":
            row["location_name"],

        "label":
            row["label"],

        "split":
            row["split"],

        "satellite_date":
            row["satellite_date"],

        "sentinel_image_id":
            row.get(
                "sentinel_image_id",
                ""
            ),

        "cloud_percentage":
            row.get(
                "cloud_percentage",
                np.nan
            ),

        "ndvi":
            ndvi,

        "bsi":
            bsi,

        "mndwi":
            mndwi,

        "iron_oxide":
            iron,

        "deg_gap":
            gap,

        "quality_status":
            "REVIEW"
            if reasons
            else "PASS",

        "review_reasons":
            ";".join(reasons),
    })


audit = pd.DataFrame(audit_rows)

audit.to_csv(
    REPORT,
    index=False
)

review = audit[
    audit["quality_status"] == "REVIEW"
].copy()

review.to_csv(
    REVIEW,
    index=False
)


# ----------------------------------------------------
# DUPLICATE / SCENE CHECKS
# ----------------------------------------------------

print()
print("=== DUPLICATE SAMPLE IDS ===")

if "sample_id" in df.columns:

    dup_samples = df[
        df["sample_id"].duplicated(
            keep=False
        )
    ]

    print(
        len(dup_samples)
    )

else:
    print(
        "sample_id column unavailable"
    )


print()
print("=== DUPLICATE SITE + IMAGE OBSERVATIONS ===")

if "sentinel_image_id" in df.columns:

    scene_dup = (
        df
        .groupby([
            "ground_truth_id",
            "sentinel_image_id",
        ])
        .size()
        .reset_index(
            name="count"
        )
    )

    scene_dup = scene_dup[
        scene_dup["count"] > 1
    ]

    if len(scene_dup) == 0:
        print("PASS - none")
    else:
        print(scene_dup)

else:
    print(
        "sentinel_image_id unavailable"
    )


# ----------------------------------------------------
# SITE-GROUP LEAKAGE RECHECK
# ----------------------------------------------------

print()
print("=== SITE GROUP LEAKAGE CHECK ===")

leakage = (
    df
    .groupby("site_group")["split"]
    .nunique()
)

leaked = leakage[
    leakage > 1
]

if len(leaked) == 0:
    print(
        "PASS - no site_group occurs "
        "in multiple splits."
    )
else:
    print(
        "FAIL"
    )
    print(leaked)


# ----------------------------------------------------
# IMPORTANT INDIVIDUAL ROWS
# ----------------------------------------------------

print()
print("=== RECORDS REQUIRING REVIEW ===")

if len(review) == 0:

    print(
        "No automatic quality flags."
    )

else:

    cols = [
        "location_name",
        "label",
        "split",
        "satellite_date",
        "ndvi",
        "bsi",
        "mndwi",
        "iron_oxide",
        "deg_gap",
        "review_reasons",
    ]

    print(
        review[cols]
        .to_string(
            index=False
        )
    )


print()
print("====================================================")
print("AUDIT COMPLETE")
print("====================================================")

print(
    "PASS records:",
    int(
        (audit["quality_status"] == "PASS")
        .sum()
    )
)

print(
    "REVIEW records:",
    len(review)
)

print()
print(
    "Quality report:",
    REPORT
)

print(
    "Review queue:",
    REVIEW
)

print()
print(
    "IMPORTANT: This audit does not change "
    "any ground-truth label or split."
)
