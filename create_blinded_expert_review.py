from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "terraguard_ground_truth_split_manifest.csv"

KEY_OUT = ROOT / "terraguard_expert_blind_key_INTERNAL.csv"
R1_OUT = ROOT / "terraguard_expert_reviewer_1_BLINDED.csv"
R2_OUT = ROOT / "terraguard_expert_reviewer_2_BLINDED.csv"

if not SOURCE.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_split_manifest.csv not found."
    )

df = pd.read_csv(SOURCE)

if len(df) == 0:
    raise SystemExit("ERROR: Ground-truth manifest is empty.")

required = [
    "ground_truth_id",
    "lat",
    "lng",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise SystemExit(
        "ERROR: Missing required columns: "
        + ", ".join(missing)
    )


# ====================================================
# CREATE ANONYMOUS REVIEW IDS
# ====================================================

work = df.copy().reset_index(drop=True)

work["review_site_id"] = [
    f"TG-{i:03d}"
    for i in range(1, len(work) + 1)
]


# ====================================================
# INTERNAL KEY
# NEVER GIVE THIS FILE TO THE EXPERT REVIEWERS
# ====================================================

key_columns = [
    "review_site_id",
    "ground_truth_id",
    "site_id",
    "site_group",
    "location_name",
    "lat",
    "lng",
    "ground_truth_label",
    "split",
    "source_type",
    "source_reference",
    "verification_date",
    "date_start",
    "date_end",
    "radius_km",
    "evidence_notes",
]

key = pd.DataFrame()

for col in key_columns:
    if col in work.columns:
        key[col] = work[col]
    else:
        key[col] = ""

key.to_csv(
    KEY_OUT,
    index=False
)


# ====================================================
# BLINDED REVIEW TEMPLATE
# ====================================================

def build_reviewer_sheet(data, reviewer_number):

    out = pd.DataFrame()

    out["review_site_id"] = data["review_site_id"]

    out["latitude"] = data["lat"]

    out["longitude"] = data["lng"]

    if "radius_km" in data.columns:
        out["review_radius_km"] = data["radius_km"]
    else:
        out["review_radius_km"] = ""

    if "date_start" in data.columns:
        out["reference_period_start"] = data["date_start"]
    else:
        out["reference_period_start"] = ""

    if "date_end" in data.columns:
        out["reference_period_end"] = data["date_end"]
    else:
        out["reference_period_end"] = ""

    out["reviewer_name"] = ""

    out["imagery_source"] = ""
    # Examples:
    # Google Earth Pro
    # Maxar
    # ESRI World Imagery
    # Planet
    # other high-resolution imagery

    out["imagery_acquisition_date"] = ""

    out["imagery_reference_or_screenshot"] = ""

    out["interpreted_label"] = ""
    # Allowed only:
    # mining
    # not_mining
    # uncertain

    out["confidence"] = ""
    # high
    # medium
    # low

    out["visible_land_cover"] = ""

    out["visual_evidence"] = ""
    # Examples:
    # excavation/open pit
    # tailings/waste material
    # haul roads
    # mining ponds
    # processing infrastructure
    # forest
    # agriculture
    # water
    # built-up area
    # airport/runway
    # uncertain disturbance

    out["review_notes"] = ""

    out["review_date"] = ""

    out["reviewer_number"] = reviewer_number

    return out


review1 = build_reviewer_sheet(
    work,
    1
)

review2 = build_reviewer_sheet(
    work,
    2
)


# Different ordering reduces copying/influence
review1 = review1.sample(
    frac=1,
    random_state=35
).reset_index(drop=True)

review2 = review2.sample(
    frac=1,
    random_state=73
).reset_index(drop=True)


review1.to_csv(
    R1_OUT,
    index=False
)

review2.to_csv(
    R2_OUT,
    index=False
)


print()
print("====================================================")
print("BLINDED EXPERT REVIEW FILES CREATED")
print("====================================================")
print()

print("Records:", len(work))

print()
print("Reviewer 1:")
print(R1_OUT)

print()
print("Reviewer 2:")
print(R2_OUT)

print()
print("INTERNAL KEY - DO NOT GIVE TO REVIEWERS:")
print(KEY_OUT)

print()
print("IMPORTANT:")
print(
    "Reviewers must not see TerraGuard predictions, "
    "existing reference labels, spectral indices, "
    "consensus scores or train/validation/test assignments."
)

print()
print(
    "Each reviewer must interpret the high-resolution "
    "imagery independently."
)
