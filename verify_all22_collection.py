from pathlib import Path
import pandas as pd
import numpy as np

p = Path(
    "terraguard_ground_truth_features.csv"
)

if not p.exists():
    raise SystemExit(
        "ERROR: feature CSV missing."
    )

df = pd.read_csv(p)

print()
print("====================================================")
print("ALL-22 FEATURE / PROVENANCE VERIFICATION")
print("====================================================")

print("Rows:", len(df))

if len(df) != 22:
    raise SystemExit(
        f"ERROR: expected 22 rows, found {len(df)}."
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

print(
    "Unique IDs:",
    unique_ids
)

if unique_ids != 22:
    raise SystemExit(
        "ERROR: duplicate ground_truth_id values."
    )


required_provenance = [
    "research_valid_pixel_count",
    "research_scene_count",
    "research_cloud_mask",
]


for col in required_provenance:

    if col not in df.columns:
        raise SystemExit(
            f"ERROR: missing {col}"
        )


pixels = pd.to_numeric(
    df["research_valid_pixel_count"],
    errors="coerce"
)

if (
    pixels.isna()
    |
    (pixels <= 0)
).any():

    print()
    print("BAD VALID PIXEL RECORDS:")

    print(
        df.loc[
            pixels.isna()
            |
            (pixels <= 0),
            [
                "ground_truth_id",
                "research_valid_pixel_count"
            ]
        ].to_string(index=False)
    )

    raise SystemExit(
        "ERROR: valid-pixel check failed."
    )


scenes = pd.to_numeric(
    df["research_scene_count"],
    errors="coerce"
)

if (
    scenes.isna()
    |
    (scenes <= 0)
).any():

    raise SystemExit(
        "ERROR: scene-count check failed."
    )


cloud = (
    df["research_cloud_mask"]
    .fillna("")
    .astype(str)
    .str.strip()
)

if cloud.eq("").any():

    raise SystemExit(
        "ERROR: cloud-mask provenance missing."
    )


production_features = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]


for feature in production_features:

    if feature not in df.columns:
        raise SystemExit(
            f"ERROR: missing {feature}"
        )

    values = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

    if (
        values.isna()
        |
        ~np.isfinite(values)
    ).any():

        raise SystemExit(
            f"ERROR: invalid {feature} values."
        )


print()
print("22 locked records: PASS")
print("22 unique IDs: PASS")
print("Five production features: PASS")
print("Valid-pixel provenance: PASS")
print("Scene-count provenance: PASS")
print("SCL cloud-mask provenance: PASS")

print()
print("ALL-22 COLLECTION: PASS")
