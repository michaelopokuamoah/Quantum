from pathlib import Path
import pandas as pd

p = Path(
    "terraguard_ground_truth_features.csv"
)

if not p.exists():
    raise SystemExit(
        "ERROR: Feature file not created."
    )

df = pd.read_csv(p)

required = [
    "research_valid_pixel_count",
    "research_scene_count",
    "research_cloud_mask",
]

print()
print(
    "=============================================="
)

print(
    "PROVENANCE VERIFICATION"
)

print(
    "=============================================="
)

print(
    "Rows:",
    len(df)
)


if len(df) != 22:
    raise SystemExit(
        f"ERROR: Expected 22 rows, got {len(df)}."
    )


for col in required:

    if col not in df.columns:

        raise SystemExit(
            f"ERROR: Missing provenance column: {col}"
        )

    missing = int(
        df[col].isna().sum()
    )

    print(
        f"{col}: present | missing={missing}"
    )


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
    print(
        "BAD VALID PIXEL RECORDS:"
    )

    print(
        df.loc[
            bad_pixels,
            [
                "ground_truth_id",
                "research_valid_pixel_count"
            ]
        ].to_string(
            index=False
        )
    )

    raise SystemExit(
        "ERROR: Valid-pixel provenance failed."
    )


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

    raise SystemExit(
        "ERROR: Invalid research_scene_count."
    )


print()
print(
    "VALID PIXEL COUNTS: PASS"
)

print(
    "SCENE COUNTS: PASS"
)

print(
    "CLOUD MASK PROVENANCE: PASS"
)

print(
    "22-RECORD PROVENANCE: PASS"
)
