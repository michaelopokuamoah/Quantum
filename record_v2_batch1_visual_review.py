from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

qa_file = ROOT / "terraguard_v2_batch1_coordinate_qa.csv"

out_file = ROOT / "terraguard_v2_batch1_visual_review.csv"

if not qa_file.exists():
    raise SystemExit(
        "ERROR: terraguard_v2_batch1_coordinate_qa.csv missing."
    )

df = pd.read_csv(qa_file)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 rows, found {len(df)}."
    )


decisions = {

    "V2C001": (
        "VISUAL_PASS",
        "Large disturbed grey surface, engineered mine area "
        "and dark water/impoundment are visually consistent "
        "with mining-related surface disturbance."
    ),

    "V2C002": (
        "VISUAL_PASS",
        "Central exposed and disturbed surface surrounded by "
        "vegetation is visually consistent with an open-pit "
        "gold-mining complex."
    ),

    "V2C003": (
        "MANUAL_REVIEW",
        "Pit-like disturbed surface is visible, but chip is "
        "bright/saturated and technical QA provided only one "
        "scene with 136 valid pixels. Additional imagery required."
    ),

    "V2C004": (
        "VISUAL_PASS",
        "Disturbed surface together with dark pit/water feature "
        "and surrounding vegetation is consistent with a mining "
        "surface."
    ),

    "V2C027": (
        "MANUAL_REVIEW",
        "Mixed vegetation, disturbed reddish surfaces and "
        "water-like features are visible, but the 64x64 chip "
        "does not unambiguously establish that this coordinate "
        "is on the intended gold-mining disturbance."
    ),

    "V2C031": (
        "VISUAL_PASS",
        "Linear engineered/runway-like surface visible and "
        "consistent with the proposed airport control."
    ),

    "V2C032": (
        "VISUAL_PASS",
        "Prominent linear runway-like engineered surface visible "
        "and consistent with the proposed airport control."
    ),

    "V2C035": (
        "VISUAL_PASS",
        "Predominantly continuous dense vegetation canopy "
        "consistent with a forest control."
    ),

    "V2C036": (
        "VISUAL_PASS",
        "Uniform dense vegetation canopy consistent with a "
        "protected forest control."
    ),

    "V2C058": (
        "VISUAL_PASS",
        "Strong extractive disturbance, pits and engineered "
        "surfaces visible. Suitable as a non-gold extractive "
        "hard negative under the gold-mining target definition."
    ),
}


df["manual_visual_status"] = ""
df["manual_visual_notes"] = ""

for idx, row in df.iterrows():

    cid = str(row["candidate_id"])

    if cid not in decisions:
        raise SystemExit(
            f"ERROR: no visual decision defined for {cid}"
        )

    status, note = decisions[cid]

    df.at[
        idx,
        "manual_visual_status"
    ] = status

    df.at[
        idx,
        "manual_visual_notes"
    ] = note


# Absolutely no automatic promotion.
df["include_in_v2"] = "no"


df.to_csv(
    out_file,
    index=False
)


print()
print("====================================================")
print("BATCH 1 VISUAL REVIEW RECORDED")
print("====================================================")

print()

print(
    df[
        [
            "candidate_id",
            "location_name",
            "qa_status",
            "manual_visual_status",
            "include_in_v2",
        ]
    ].to_string(
        index=False
    )
)

print()
print("Visual decisions:")

print(
    df["manual_visual_status"]
    .value_counts()
    .to_string()
)

print()
print("Expected:")
print("VISUAL_PASS       8")
print("MANUAL_REVIEW     2")

print()
print("Automatic promotion: NO")

print()
print("Output:")
print(out_file)

print()
print("BATCH 1 VISUAL REVIEW: PASS")
