from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

QA = ROOT / "terraguard_v2_batch4_satellite_qa.csv"
OUT = ROOT / "terraguard_v2_batch4_visual_review.csv"

if not QA.exists():
    raise SystemExit(
        "ERROR: Batch-4 satellite QA file missing."
    )

df = pd.read_csv(QA)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 rows, found {len(df)}."
    )


decisions = {

    "B4P001": (
        "VISUAL_PASS",
        "Clear exposed reddish disturbed surface is visible "
        "within surrounding vegetation. This visual result "
        "does not establish gold commodity."
    ),

    "B4P002": (
        "MANUAL_REVIEW",
        "Several exposed disturbed patches are visible, but "
        "agriculture, settlement or other bare-soil land use "
        "cannot be excluded from this single image."
    ),

    "B4P003": (
        "MANUAL_REVIEW",
        "Predominantly vegetated surface with only weak "
        "scattered disturbance."
    ),

    "B4P004": (
        "MANUAL_REVIEW",
        "Predominantly vegetated surface with a linear feature; "
        "mining-related morphology is not sufficiently clear."
    ),

    "B4P005": (
        "VISUAL_PASS",
        "Broad exposed and engineered-looking disturbed surface "
        "is visually consistent with a mining/processing-site "
        "candidate. Gold commodity remains unconfirmed."
    ),

    "B4P006": (
        "MANUAL_REVIEW",
        "Vegetation dominates and the most visible disturbance "
        "is linear. Mining-related surface disturbance remains "
        "ambiguous."
    ),

    "B4P007": (
        "MANUAL_REVIEW",
        "A substantial pale exposed surface is visible, but "
        "agriculture, construction or other bare-soil land use "
        "cannot be confidently excluded."
    ),

    "B4P008": (
        "MANUAL_REVIEW",
        "Surface is predominantly vegetated with insufficient "
        "mine-like disturbance visible in this chip."
    ),

    "B4P009": (
        "MANUAL_REVIEW",
        "Broad exposed surface is visible but lacks sufficiently "
        "distinctive morphology in the single-date image."
    ),

    "B4P010": (
        "VISUAL_PASS",
        "Disturbed and engineered surface is visually consistent "
        "with the independently corroborated Gbane gold-project "
        "surface-facility location."
    ),
}


df["manual_visual_status"] = ""
df["manual_visual_notes"] = ""

for idx, row in df.iterrows():

    cid = str(row["candidate_id"])

    if cid not in decisions:
        raise SystemExit(
            f"ERROR: missing decision for {cid}"
        )

    status, notes = decisions[cid]

    df.at[idx, "manual_visual_status"] = status
    df.at[idx, "manual_visual_notes"] = notes


# No promotion.
df["training_eligibility"] = "no"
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
print("BATCH 4 VISUAL REVIEW RECORDED")
print("====================================================")
print()

print(
    df[
        [
            "candidate_id",
            "location_name",
            "manual_visual_status",
            "gold_specific_corroboration_required",
            "training_eligibility",
            "include_in_v2",
        ]
    ].to_string(index=False)
)

print()
print("STATUS COUNTS")
print(counts.to_string())

print()
print("Expected:")
print("VISUAL_PASS:    3")
print("MANUAL_REVIEW:  7")
print("REJECT:         0")

print()
print("Master V2 modified: NO")
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Gold inferred from imagery: NO")
print("Legality inferred from imagery: NO")

print()
print("Output:")
print(OUT)

print()
print("V2 BATCH 4 VISUAL REVIEW: PASS")
