from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

QA = ROOT / "terraguard_v2_batch2_coordinate_qa.csv"
OUT = ROOT / "terraguard_v2_batch2_visual_review.csv"

if not QA.exists():
    raise SystemExit(
        "ERROR: terraguard_v2_batch2_coordinate_qa.csv missing."
    )

df = pd.read_csv(QA)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 rows, found {len(df)}."
    )


decisions = {

    "V2C005": (
        "VISUAL_PASS",
        "Strong pit/excavation morphology, disturbed surface "
        "and mine-like water features are visually consistent "
        "with mining-related surface disturbance."
    ),

    "V2C018": (
        "MANUAL_REVIEW",
        "Concession-centroid chip is predominantly vegetated. "
        "Some disturbance is visible, but the coordinate does "
        "not clearly identify an active artisanal mining patch."
    ),

    "V2C023": (
        "MANUAL_REVIEW",
        "Broad reddish disturbed surface is visible, but the "
        "64x64 Sentinel-2 chip cannot confidently distinguish "
        "historical mining disturbance from settlement or "
        "other bare-soil land use."
    ),

    "V2C024": (
        "MANUAL_REVIEW",
        "Surface is predominantly vegetated/revegetated with "
        "scattered disturbed patches. Historical open-pit "
        "location requires more precise spatial confirmation."
    ),

    "V2C028": (
        "MANUAL_REVIEW",
        "Project-site coordinate is predominantly vegetated "
        "with limited local disturbance. More precise mine "
        "infrastructure or pit coordinates are required."
    ),

    "V2C039": (
        "VISUAL_PASS",
        "Large water body and engineered reservoir edge are "
        "clearly visible and consistent with the intended "
        "water hard-negative category."
    ),

    "V2C043": (
        "VISUAL_PASS",
        "Vegetated agricultural mosaic is visually consistent "
        "with an agricultural control surface."
    ),

    "V2C051": (
        "REJECT_COORDINATE",
        "Selected coordinate falls predominantly on water and "
        "does not represent the intended Tema Port urban/"
        "industrial surface. Replace with an on-land port "
        "terminal or industrial-yard coordinate."
    ),

    "V2C059": (
        "REJECT_COORDINATE",
        "Selected coordinate does not visibly show the intended "
        "limestone quarry/extractive surface. Replace with a "
        "verified quarry-pit coordinate."
    ),

    "V2C060": (
        "VISUAL_PASS",
        "Exposed reddish disturbed surfaces surrounded by "
        "vegetation are visually consistent with a non-gold "
        "bauxite extractive hard negative."
    ),
}


df["manual_visual_status"] = ""
df["manual_visual_notes"] = ""

for idx, row in df.iterrows():

    cid = str(row["candidate_id"])

    if cid not in decisions:
        raise SystemExit(
            f"ERROR: no decision for {cid}"
        )

    status, notes = decisions[cid]

    df.at[
        idx,
        "manual_visual_status"
    ] = status

    df.at[
        idx,
        "manual_visual_notes"
    ] = notes


# Nothing is promoted automatically.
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
print("BATCH 2 VISUAL REVIEW RECORDED")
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
    ].to_string(
        index=False
    )
)

print()
print("Visual decision counts:")

print(
    counts.to_string()
)

print()
print("Expected:")
print("VISUAL_PASS        4")
print("MANUAL_REVIEW      4")
print("REJECT_COORDINATE  2")

print()
print("Automatic promotion: NO")
print("Ground Truth v1 modified: NO")

print()
print("Output:")
print(OUT)

print()
print("BATCH 2 VISUAL REVIEW: PASS")
