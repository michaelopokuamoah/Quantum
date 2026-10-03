from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import shutil

ROOT = Path.cwd()

MASTER = ROOT / "terraguard_ground_truth_v2_candidates.csv"
REVIEW = ROOT / "terraguard_v2_batch3_visual_review.csv"

if not MASTER.exists():
    raise SystemExit(
        "ERROR: V2 master file missing."
    )

if not REVIEW.exists():
    raise SystemExit(
        "ERROR: Batch-3 visual review file missing."
    )

master = pd.read_csv(MASTER)
review = pd.read_csv(REVIEW)

if len(master) != 60:
    raise SystemExit(
        f"ERROR: expected 60 master rows, found {len(master)}."
    )

if len(review) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-3 review rows, found {len(review)}."
    )


# ============================================================
# BACKUP
# ============================================================

stamp = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S")

backup = (
    ROOT /
    "ground_truth_backups" /
    f"v2_batch3_final_lock_{stamp}"
)

backup.mkdir(
    parents=True,
    exist_ok=True
)

shutil.copy2(
    MASTER,
    backup / MASTER.name
)


# ============================================================
# ENSURE COLUMNS
# ============================================================

defaults = {
    "visual_review_status": "not_reviewed",
    "visual_review_notes": "",
    "v2_reference_status": "candidate",
    "training_eligibility": "no",
    "training_eligibility_reason": "",
    "coordinate_verification_status": "pending",
    "v2_review_version": "",
    "v2_review_date": "",
}

for col, value in defaults.items():

    if col not in master.columns:
        master[col] = value

    master[col] = master[col].astype("object")


# ============================================================
# FINAL BATCH-3 DECISIONS
# ============================================================

decisions = {

    "V2C019": (
        "VISUAL_PASS",
        "Multi-date Sentinel-2 imagery shows repeated exposed/"
        "disturbed surfaces consistent with the independently "
        "documented artisanal mining site."
    ),

    "V2C020": (
        "VISUAL_PASS",
        "Multi-date and wider Sentinel-2 views show persistent "
        "exposed reddish/disturbed surfaces consistent with the "
        "documented artisanal mining location."
    ),

    "V2C021": (
        "MANUAL_REVIEW",
        "Persistent heterogeneous disturbance is visible, but "
        "settlement, agriculture or other bare-soil land use "
        "cannot be confidently excluded."
    ),

    "V2C022": (
        "MANUAL_REVIEW",
        "Multi-date imagery remains predominantly vegetated "
        "with linear/road-like and localized disturbance. "
        "Mining morphology is not sufficiently clear."
    ),

    "V2C025": (
        "VISUAL_PASS",
        "Multi-date imagery is consistent with a documented "
        "abandoned and naturally revegetating mining surface. "
        "The underlying location has stronger field-GPS "
        "source support."
    ),

    "V2C026": (
        "MANUAL_REVIEW",
        "Multi-date imagery remains predominantly vegetated "
        "with only weak localized disturbance. Additional "
        "independent review is required."
    ),

    "V2C044": (
        "VISUAL_PASS",
        "Original coordinate contained substantial reservoir "
        "water. A predefined southwest offset provides a "
        "water-free mixed vegetated/cultivated surface "
        "consistent with an agricultural control."
    ),

    "V2C052": (
        "VISUAL_PASS",
        "Exposed engineered urban-industrial surface is "
        "consistent with the intended scrap-yard hard negative."
    ),

    "V2C053": (
        "VISUAL_PASS",
        "Mixed disturbed urban surface is consistent with "
        "the intended municipal-dump hard negative."
    ),

    "V2C055": (
        "VISUAL_PASS",
        "Exposed engineered transport/mechanic-yard surface "
        "is consistent with the intended road/exposed-surface "
        "hard negative."
    ),
}


# ============================================================
# APPLY DECISIONS
# ============================================================

batch_ids = set(
    review["candidate_id"]
    .astype(str)
)

for cid in batch_ids:

    if cid not in decisions:
        raise SystemExit(
            f"ERROR: final decision missing for {cid}"
        )

    mask = (
        master["candidate_id"]
        .astype(str)
        .eq(cid)
    )

    if int(mask.sum()) != 1:
        raise SystemExit(
            f"ERROR: {cid} not uniquely present in master."
        )

    status, notes = decisions[cid]

    master.loc[
        mask,
        "visual_review_status"
    ] = status

    master.loc[
        mask,
        "visual_review_notes"
    ] = notes


    if status == "VISUAL_PASS":

        master.loc[
            mask,
            "v2_reference_status"
        ] = "PROVISIONAL_SOURCE_CORROBORATED_REFERENCE"

        master.loc[
            mask,
            "training_eligibility_reason"
        ] = (
            "Source corroboration and internal satellite "
            "visual QA passed; V2 dataset not yet frozen."
        )

    elif status == "MANUAL_REVIEW":

        master.loc[
            mask,
            "v2_reference_status"
        ] = "PENDING_ADDITIONAL_REVIEW"

        master.loc[
            mask,
            "training_eligibility_reason"
        ] = (
            "Satellite interpretation remains ambiguous; "
            "additional review required."
        )


    master.loc[
        mask,
        "training_eligibility"
    ] = "no"

    master.loc[
        mask,
        "include_in_v2"
    ] = "no"

    master.loc[
        mask,
        "v2_review_version"
    ] = "BATCH3_FINAL"

    master.loc[
        mask,
        "v2_review_date"
    ] = "2026-09-28"


# ============================================================
# APPLY VEA COORDINATE REPAIR
# ============================================================

vea = (
    master["candidate_id"]
    .astype(str)
    .eq("V2C044")
)

if int(vea.sum()) != 1:
    raise SystemExit(
        "ERROR: V2C044 not uniquely found."
    )

master.loc[
    vea,
    "lat"
] = 10.856700

master.loc[
    vea,
    "lng"
] = -0.860000

master.loc[
    vea,
    "coordinate_verification_status"
] = "PREDEFINED_OFFSET_VISUALLY_CONFIRMED_AGRICULTURAL_SURFACE"

master.loc[
    vea,
    "location_name"
] = "Vea Irrigation Agricultural Control - Southwest Field"

master.loc[
    vea,
    "v2_review_version"
] = "BATCH3_FINAL_WITH_VEA_REPAIR"


# ============================================================
# FINAL CHECK
# ============================================================

batch = master[
    master["candidate_id"]
    .astype(str)
    .isin(batch_ids)
].copy()


counts = (
    batch["visual_review_status"]
    .value_counts()
)

passes = int(
    counts.get(
        "VISUAL_PASS",
        0
    )
)

manual = int(
    counts.get(
        "MANUAL_REVIEW",
        0
    )
)

rejected = int(
    counts.get(
        "REJECT_COORDINATE",
        0
    )
)


if passes != 7:
    raise SystemExit(
        f"ERROR: expected 7 VISUAL_PASS, found {passes}."
    )

if manual != 3:
    raise SystemExit(
        f"ERROR: expected 3 MANUAL_REVIEW, found {manual}."
    )

if rejected != 0:
    raise SystemExit(
        f"ERROR: expected 0 rejected coordinates, found {rejected}."
    )


if (
    batch["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: Batch-3 record became training eligible."
    )


if (
    batch["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: Batch-3 record prematurely included."
    )


# ============================================================
# SAVE
# ============================================================

master.to_csv(
    MASTER,
    index=False
)

STATUS = (
    ROOT /
    "terraguard_v2_batch3_locked_status.csv"
)

batch.to_csv(
    STATUS,
    index=False
)


print()
print("====================================================")
print("V2 BATCH 3 FINAL STATUS LOCKED")
print("====================================================")
print()

print(
    batch[
        [
            "candidate_id",
            "location_name",
            "visual_review_status",
            "v2_reference_status",
            "training_eligibility",
            "include_in_v2",
        ]
    ].to_string(index=False)
)

print()
print("VISUAL STATUS COUNTS")
print(
    batch[
        "visual_review_status"
    ]
    .value_counts()
    .to_string()
)

print()
print("Expected:")
print("VISUAL_PASS:   7")
print("MANUAL_REVIEW: 3")
print("REJECTED:      0")

print()
print("Vea coordinate:")
print("10.856700, -0.860000")

print()
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Human expert validation: PENDING")
print("Field/GPS verification: PENDING")
print("Ground Truth v1 modified: NO")

print()
print("Backup:")
print(backup)

print()
print("Status file:")
print(STATUS)

print()
print("V2 BATCH 3 STATUS LOCK: PASS")
