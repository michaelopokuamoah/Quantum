from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "terraguard_ground_truth_split_manifest.csv"

EXPERT_OUT = ROOT / "terraguard_expert_review_sheet.csv"
FIELD_OUT  = ROOT / "terraguard_field_verification_sheet.csv"

if not SOURCE.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_split_manifest.csv not found."
    )

df = pd.read_csv(SOURCE)

print()
print("====================================================")
print("TERRAGUARD GROUND-TRUTH VALIDATION PREPARATION")
print("====================================================")
print("Records loaded:", len(df))


# ====================================================
# 1. EXPERT IMAGE-INTERPRETATION SHEET
# ====================================================

expert = pd.DataFrame()

copy_columns = [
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

for col in copy_columns:
    if col in df.columns:
        expert[col] = df[col]
    else:
        expert[col] = ""


# --------------------------------------------
# Reviewer 1
# --------------------------------------------

expert["reviewer_1_name"] = ""

expert["reviewer_1_imagery_source"] = ""
# Example:
# Google Earth Pro
# Maxar
# ESRI World Imagery
# Planet
# Other high-resolution source

expert["reviewer_1_imagery_date"] = ""

expert["reviewer_1_label"] = ""
# Allowed:
# mining
# not_mining
# uncertain

expert["reviewer_1_confidence"] = ""
# high
# medium
# low

expert["reviewer_1_visual_evidence"] = ""
# Example:
# visible excavation
# open pit
# tailings
# haul roads
# processing infrastructure
# stable forest
# water body
# agriculture
# airport
# uncertain disturbance

expert["reviewer_1_notes"] = ""

expert["reviewer_1_review_date"] = ""


# --------------------------------------------
# Reviewer 2
# --------------------------------------------

expert["reviewer_2_name"] = ""

expert["reviewer_2_imagery_source"] = ""

expert["reviewer_2_imagery_date"] = ""

expert["reviewer_2_label"] = ""

expert["reviewer_2_confidence"] = ""

expert["reviewer_2_visual_evidence"] = ""

expert["reviewer_2_notes"] = ""

expert["reviewer_2_review_date"] = ""


# --------------------------------------------
# Independent agreement / adjudication
# --------------------------------------------

expert["reviewer_agreement"] = "PENDING"

expert["adjudication_required"] = "PENDING"

expert["adjudicator_name"] = ""

expert["adjudicated_label"] = ""

expert["adjudication_notes"] = ""

expert["final_expert_label"] = ""

expert["expert_validation_status"] = "NOT_REVIEWED"

expert["eligible_for_training_after_expert_review"] = "NO"


expert.to_csv(
    EXPERT_OUT,
    index=False
)


# ====================================================
# 2. FIELD / GPS / ADMINISTRATIVE VERIFICATION SHEET
# ====================================================

field = pd.DataFrame()

for col in [
    "ground_truth_id",
    "site_id",
    "site_group",
    "location_name",
    "lat",
    "lng",
    "ground_truth_label",
    "split",
]:
    if col in df.columns:
        field[col] = df[col]
    else:
        field[col] = ""


# Prioritise validation/test observations,
# but keep every point available for verification.

def priority(row):

    split = str(
        row.get(
            "split",
            ""
        )
    ).strip().lower()

    if split == "test":
        return "HIGH"

    if split == "validation":
        return "HIGH"

    return "MEDIUM"


field["field_check_priority"] = df.apply(
    priority,
    axis=1
)

field["field_verification_status"] = "NOT_CHECKED"

field["field_team_or_verifier"] = ""

field["field_visit_date"] = ""

field["gps_latitude_observed"] = ""

field["gps_longitude_observed"] = ""

field["gps_accuracy_m"] = ""

field["observed_land_use"] = ""

field["field_label"] = ""
# mining
# not_mining
# uncertain

field["photograph_reference"] = ""

field["administrative_record_source"] = ""

field["administrative_record_reference"] = ""

field["administrative_record_date"] = ""

field["local_or_official_confirmation"] = ""

field["field_notes"] = ""

field["ground_verification_confidence"] = ""
# high
# medium
# low

field["ground_verified"] = "NO"


field.to_csv(
    FIELD_OUT,
    index=False
)


# ====================================================
# SUMMARY
# ====================================================

print()
print("Expert review records:", len(expert))

print(
    "Mining:",
    (
        expert["ground_truth_label"]
        .astype(str)
        .str.lower()
        .eq("mining")
    ).sum()
)

print(
    "Not mining:",
    (
        expert["ground_truth_label"]
        .astype(str)
        .str.lower()
        .eq("not_mining")
    ).sum()
)

print()

print(
    "HIGH field-verification priority:",
    (
        field["field_check_priority"]
        == "HIGH"
    ).sum()
)

print(
    "MEDIUM field-verification priority:",
    (
        field["field_check_priority"]
        == "MEDIUM"
    ).sum()
)

print()
print("Created:")
print(EXPERT_OUT)
print(FIELD_OUT)

print()
print("====================================================")
print("IMPORTANT SCIENTIFIC RULE")
print("====================================================")

print(
    "Experts must NOT use TerraGuard model predictions, "
    "spectral features, model probabilities or consensus "
    "votes when assigning reference labels."
)

print(
    "Labels must come from independent image interpretation "
    "and independent supporting evidence."
)

print()
print("GROUND-TRUTH PREPARATION COMPLETE")
