from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

QA = ROOT / "terraguard_v2_batch3_coordinate_qa.csv"
OUT = ROOT / "terraguard_v2_batch3_visual_review.csv"

if not QA.exists():
    raise SystemExit(
        "ERROR: terraguard_v2_batch3_coordinate_qa.csv missing."
    )

df = pd.read_csv(QA)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-3 rows, found {len(df)}."
    )

decisions = {

    "V2C019": (
        "MANUAL_REVIEW",
        "Predominantly vegetated/mixed surface. "
        "Artisanal mining morphology is not visually "
        "unambiguous in the current 64x64 chip."
    ),

    "V2C020": (
        "MANUAL_REVIEW",
        "Substantial exposed/reddish surface is visible, "
        "but the appearance may also be explained by "
        "agriculture or non-mining bare soil."
    ),

    "V2C021": (
        "MANUAL_REVIEW",
        "Heterogeneous disturbed and possibly settled surface "
        "is visible, but mining-related disturbance cannot "
        "be confidently isolated from this chip."
    ),

    "V2C022": (
        "MANUAL_REVIEW",
        "A substantial bare/disturbed surface is visible, "
        "but the false-colour chip alone cannot establish "
        "that the disturbance is mining-related."
    ),

    "V2C025": (
        "MANUAL_REVIEW",
        "Image is consistent with substantial revegetation. "
        "The documented abandoned-mining source remains useful, "
        "but mining morphology is not visually obvious in the "
        "current image."
    ),

    "V2C026": (
        "MANUAL_REVIEW",
        "Predominantly vegetated surface with localized "
        "brown/disturbed areas. Multi-date imagery is required."
    ),

    "V2C044": (
        "REJECT_COORDINATE",
        "Current agricultural-control coordinate produces a "
        "chip dominated substantially by reservoir/water. "
        "Replace with a coordinate centered on irrigated fields."
    ),

    "V2C052": (
        "VISUAL_PASS",
        "Broad exposed and engineered urban-industrial surface "
        "is visually consistent with the intended non-mining "
        "scrap-yard hard negative."
    ),

    "V2C053": (
        "VISUAL_PASS",
        "Mixed disturbed urban surface is visually consistent "
        "with the intended municipal-dump/urban-industrial "
        "hard negative."
    ),

    "V2C055": (
        "VISUAL_PASS",
        "Exposed engineered transport/mechanic-yard surface "
        "is visually consistent with the intended non-mining "
        "road/exposed-surface hard negative."
    ),
}

df["manual_visual_status"] = ""
df["manual_visual_notes"] = ""

for idx, row in df.iterrows():

    cid = str(row["candidate_id"])

    if cid not in decisions:
        raise SystemExit(
            f"ERROR: missing visual decision for {cid}"
        )

    status, notes = decisions[cid]

    df.at[idx, "manual_visual_status"] = status
    df.at[idx, "manual_visual_notes"] = notes


# Safety: visual QA does not promote anything.
df["include_in_v2"] = "no"

df.to_csv(
    OUT,
    index=False
)

counts = (
    df["manual_visual_status"]
    .value_counts()
)

print()
print("====================================================")
print("BATCH 3 VISUAL REVIEW RECORDED")
print("====================================================")
print()

print(
    df[
        [
            "candidate_id",
            "location_name",
            "manual_visual_status",
            "include_in_v2",
        ]
    ].to_string(index=False)
)

print()
print("STATUS COUNTS")
print(counts.to_string())

print()
print("Expected:")
print("VISUAL_PASS        3")
print("MANUAL_REVIEW      6")
print("REJECT_COORDINATE  1")

print()
print("Automatic promotion: NO")
print("Training eligibility remains: NO")
print("include_in_v2 remains: NO")
print("Ground Truth v1 modified: NO")

print()
print("Output:")
print(OUT)

print()
print("BATCH 3 VISUAL REVIEW: PASS")
