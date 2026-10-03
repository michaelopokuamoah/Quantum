from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import shutil

ROOT = Path.cwd()

MASTER = ROOT / "terraguard_ground_truth_v2_candidates.csv"

BATCH_REVIEW = (
    ROOT /
    "terraguard_v2_batch2_visual_review.csv"
)

if not MASTER.exists():
    raise SystemExit(
        "ERROR: master V2 candidate file missing."
    )

master = pd.read_csv(MASTER)

if len(master) != 60:
    raise SystemExit(
        f"ERROR: expected 60 master rows, found {len(master)}."
    )


# ============================================================
# BACKUP
# ============================================================

stamp = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S")

backup_dir = (
    ROOT /
    "ground_truth_backups" /
    f"v2_batch2_coordinate_repair_{stamp}"
)

backup_dir.mkdir(
    parents=True,
    exist_ok=True
)

shutil.copy2(
    MASTER,
    backup_dir / MASTER.name
)

if BATCH_REVIEW.exists():
    shutil.copy2(
        BATCH_REVIEW,
        backup_dir / BATCH_REVIEW.name
    )


# ============================================================
# ENSURE TRACKING COLUMNS
# ============================================================

defaults = {
    "visual_review_status": "",
    "visual_review_notes": "",
    "v2_reference_status": "candidate",
    "training_eligibility": "no",
    "training_eligibility_reason": "",
    "coordinate_verification_status": "",
    "source_quality": "",
    "v2_review_version": "",
    "v2_review_date": "",
}

for col, default in defaults.items():

    if col not in master.columns:
        master[col] = default

    master[col] = master[col].astype("object")


# ============================================================
# V2C051 - TEMA PORT REPAIR
# ============================================================

tema = (
    master["candidate_id"]
    .astype(str)
    .eq("V2C051")
)

if int(tema.sum()) != 1:
    raise SystemExit(
        "ERROR: V2C051 not uniquely found."
    )


master.loc[tema, "lat"] = 5.625681
master.loc[tema, "lng"] = 0.000000

master.loc[
    tema,
    "location_name"
] = "Tema Port - MPS Terminal Centreline Control"

master.loc[
    tema,
    "coordinate_verification_status"
] = "REPAIRED_VISUALLY_CONFIRMED_INDUSTRIAL_TERMINAL"

master.loc[
    tema,
    "visual_review_status"
] = "VISUAL_PASS"

master.loc[
    tema,
    "visual_review_notes"
] = (
    "Replacement coordinate visually shows the MPS "
    "container-terminal/industrial yard and avoids the "
    "open-water bias of the original Tema Port coordinate."
)

master.loc[
    tema,
    "v2_reference_status"
] = "PROVISIONAL_SOURCE_CORROBORATED_REFERENCE"

master.loc[
    tema,
    "training_eligibility"
] = "no"

master.loc[
    tema,
    "training_eligibility_reason"
] = (
    "Coordinate repaired and visually consistent, but "
    "Ground Truth v2 has not yet been frozen."
)

master.loc[
    tema,
    "v2_review_version"
] = "BATCH2_COORDINATE_REPAIR"

master.loc[
    tema,
    "v2_review_date"
] = "2026-09-25"

master.loc[
    tema,
    "include_in_v2"
] = "no"


# ============================================================
# V2C059 - YONGWA
# ============================================================

yongwa = (
    master["candidate_id"]
    .astype(str)
    .eq("V2C059")
)

if int(yongwa.sum()) != 1:
    raise SystemExit(
        "ERROR: V2C059 not uniquely found."
    )


master.loc[
    yongwa,
    "visual_review_status"
] = "REJECT_COORDINATE"

master.loc[
    yongwa,
    "visual_review_notes"
] = (
    "Published centre plus north, south, east and west "
    "repair offsets did not produce a visually identifiable "
    "limestone quarry surface in the Sentinel-2 chips. "
    "Do not force a replacement from these candidates."
)

master.loc[
    yongwa,
    "v2_reference_status"
] = "PENDING_REPLACEMENT_COORDINATE"

master.loc[
    yongwa,
    "coordinate_verification_status"
] = "REJECTED_AFTER_MULTI_POINT_VISUAL_REVIEW"

master.loc[
    yongwa,
    "training_eligibility"
] = "no"

master.loc[
    yongwa,
    "training_eligibility_reason"
] = (
    "No tested coordinate clearly represents the intended "
    "limestone quarry surface."
)

master.loc[
    yongwa,
    "v2_review_version"
] = "BATCH2_COORDINATE_REPAIR"

master.loc[
    yongwa,
    "v2_review_date"
] = "2026-09-25"

master.loc[
    yongwa,
    "include_in_v2"
] = "no"


# ============================================================
# SAFETY CHECK
# ============================================================

check = master[
    master["candidate_id"]
    .astype(str)
    .isin(
        [
            "V2C051",
            "V2C059",
        ]
    )
].copy()


if (
    check["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: repaired candidate became training eligible."
    )


if (
    check["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: repaired candidate was prematurely included."
    )


# ============================================================
# SAVE
# ============================================================

master.to_csv(
    MASTER,
    index=False
)


out = (
    ROOT /
    "terraguard_v2_batch2_coordinate_repair_FINAL.csv"
)

check.to_csv(
    out,
    index=False
)


print()
print("====================================================")
print("BATCH 2 COORDINATE REPAIR RECORDED")
print("====================================================")

print()

print(
    check[
        [
            "candidate_id",
            "location_name",
            "lat",
            "lng",
            "visual_review_status",
            "v2_reference_status",
            "training_eligibility",
            "include_in_v2",
        ]
    ].to_string(
        index=False
    )
)

print()
print("Expected:")
print("V2C051 = VISUAL_PASS")
print("V2C059 = REJECT_COORDINATE")

print()
print("Training eligibility: NO")
print("include_in_v2: NO")
print("Ground Truth v1 modified: NO")

print()
print("Backup:")
print(backup_dir)

print()
print("BATCH 2 COORDINATE REPAIR: PASS")
