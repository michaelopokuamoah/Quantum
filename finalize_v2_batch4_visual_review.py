from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

REVIEW = ROOT / "terraguard_v2_batch4_visual_review.csv"
RECHECK = ROOT / "terraguard_v2_batch4_targeted_recheck.csv"

OUT = ROOT / "terraguard_v2_batch4_visual_review_FINAL.csv"

if not REVIEW.exists():
    raise SystemExit(
        "ERROR: Batch-4 visual review file missing."
    )

if not RECHECK.exists():
    raise SystemExit(
        "ERROR: Batch-4 targeted recheck file missing."
    )


df = pd.read_csv(REVIEW)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-4 rows, found {len(df)}."
    )


final_decisions = {

    "B4P001": (
        "VISUAL_PASS",
        "Single-date imagery showed a clear exposed reddish "
        "disturbed surface. Gold-specific corroboration remains required."
    ),

    "B4P002": (
        "VISUAL_PASS",
        "Multi-date imagery shows persistent exposed/disturbed "
        "surfaces across 2019, 2022 and 2025, including the wider "
        "context. Gold-specific corroboration remains required."
    ),

    "B4P003": (
        "MANUAL_REVIEW",
        "Multi-date imagery remains predominantly vegetated with "
        "only weak scattered disturbance."
    ),

    "B4P004": (
        "MANUAL_REVIEW",
        "2019 and 2022 imagery is predominantly vegetated with a "
        "linear feature, while 2025 imagery is partly obscured or "
        "washed out. Surface interpretation remains insufficient."
    ),

    "B4P005": (
        "VISUAL_PASS",
        "Broad exposed and engineered-looking disturbed surface "
        "is consistent with the documented mining/processing-site "
        "candidate. Gold-specific corroboration remains required."
    ),

    "B4P006": (
        "VISUAL_PASS",
        "Persistent broad exposed reddish disturbance is visible "
        "across 2019, 2022, 2025 and the wider view. Gold-specific "
        "corroboration remains required."
    ),

    "B4P007": (
        "VISUAL_PASS",
        "A large persistent exposed surface remains visible across "
        "all reviewed dates and the wider context. Gold-specific "
        "corroboration remains required."
    ),

    "B4P008": (
        "MANUAL_REVIEW",
        "The location remains predominantly vegetated across all "
        "reviewed dates with insufficient persistent disturbance."
    ),

    "B4P009": (
        "VISUAL_PASS",
        "Broad exposed/disturbed surface persists across 2019, "
        "2022, 2025 and the wider view. Gold-specific corroboration "
        "remains required."
    ),

    "B4P010": (
        "VISUAL_PASS",
        "Disturbed engineered surface is visually consistent with "
        "the independently corroborated Gbane gold-project "
        "surface-facility location."
    ),
}


df["manual_visual_status"] = ""
df["manual_visual_notes"] = ""

for idx, row in df.iterrows():

    cid = str(row["candidate_id"])

    if cid not in final_decisions:
        raise SystemExit(
            f"ERROR: missing final decision for {cid}"
        )

    status, notes = final_decisions[cid]

    df.at[idx, "manual_visual_status"] = status
    df.at[idx, "manual_visual_notes"] = notes


# Nothing becomes trainable or enters V2 here.
df["training_eligibility"] = "no"
df["include_in_v2"] = "no"


counts = (
    df["manual_visual_status"]
    .value_counts()
)


if int(counts.get("VISUAL_PASS", 0)) != 7:
    raise SystemExit(
        "ERROR: expected 7 VISUAL_PASS."
    )

if int(counts.get("MANUAL_REVIEW", 0)) != 3:
    raise SystemExit(
        "ERROR: expected 3 MANUAL_REVIEW."
    )


df.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("BATCH 4 FINAL VISUAL REVIEW RECORDED")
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
print("FINAL COUNTS")
print(counts.to_string())

print()
print("Expected:")
print("VISUAL_PASS:    7")
print("MANUAL_REVIEW:  3")
print("REJECT:         0")

print()
print("Master V2 modified: NO")
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Gold inferred from imagery: NO")
print("Legal status inferred from imagery: NO")

print()
print("Output:")
print(OUT)

print()
print("V2 BATCH 4 FINAL VISUAL REVIEW: PASS")
