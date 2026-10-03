from pathlib import Path
import pandas as pd

p = Path("terraguard_ground_truth_features.csv")

if not p.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_features.csv missing."
    )

df = pd.read_csv(p)

print()
print("====================================================")
print("FINAL GROUND-TRUTH PROVENANCE VERIFICATION")
print("====================================================")

print("Rows:", len(df))

if len(df) != 22:
    raise SystemExit(
        f"ERROR: expected 22 records, found {len(df)}"
    )

if "ground_truth_id" not in df.columns:
    raise SystemExit(
        "ERROR: ground_truth_id missing."
    )

unique_ids = (
    df["ground_truth_id"]
    .astype(str)
    .nunique()
)

print("Unique ground_truth_id:", unique_ids)

if unique_ids != 22:
    raise SystemExit(
        "ERROR: ground_truth IDs are not unique."
    )


required = [
    "research_valid_pixel_count",
    "research_scene_count",
    "research_cloud_mask",
]


for col in required:

    if col not in df.columns:
        raise SystemExit(
            f"ERROR: provenance column missing: {col}"
        )

    print()
    print(col)
    print(
        "  missing:",
        int(df[col].isna().sum())
    )


# ------------------------------------------------------------
# VALID PIXELS
# ------------------------------------------------------------

pixels = pd.to_numeric(
    df["research_valid_pixel_count"],
    errors="coerce"
)

bad_pixels = (
    pixels.isna()
    |
    (pixels <= 0)
)


if bad_pixels.any():

    print()
    print("INVALID PIXEL COUNTS:")

    print(
        df.loc[
            bad_pixels,
            [
                "ground_truth_id",
                "research_valid_pixel_count"
            ]
        ].to_string(index=False)
    )

    raise SystemExit(
        "ERROR: valid pixel check failed."
    )


# ------------------------------------------------------------
# SCENE COUNTS
# ------------------------------------------------------------

scenes = pd.to_numeric(
    df["research_scene_count"],
    errors="coerce"
)

bad_scenes = (
    scenes.isna()
    |
    (scenes <= 0)
)


if bad_scenes.any():

    print()
    print("INVALID SCENE COUNTS:")

    print(
        df.loc[
            bad_scenes,
            [
                "ground_truth_id",
                "research_scene_count"
            ]
        ].to_string(index=False)
    )

    raise SystemExit(
        "ERROR: scene count check failed."
    )


# ------------------------------------------------------------
# CLOUD MASK
# ------------------------------------------------------------

cloud = (
    df["research_cloud_mask"]
    .fillna("")
    .astype(str)
    .str.strip()
)

bad_cloud = cloud.eq("")

if bad_cloud.any():

    raise SystemExit(
        "ERROR: cloud-mask provenance missing."
    )


# ------------------------------------------------------------
# PRODUCTION FEATURES
# ------------------------------------------------------------

features = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

for feature in features:

    if feature not in df.columns:
        raise SystemExit(
            f"ERROR: missing feature {feature}"
        )

    numeric = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    if numeric.isna().any():
        raise SystemExit(
            f"ERROR: invalid values in {feature}"
        )


print()
print("22 unique records: PASS")
print("Five production features: PASS")
print("Valid-pixel counts: PASS")
print("Scene counts: PASS")
print("Cloud-mask provenance: PASS")
print()
print("22-RECORD PROVENANCE: PASS")
