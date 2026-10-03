from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import shutil

ROOT = Path.cwd()

MASTER = ROOT / "terraguard_ground_truth_v2_candidates.csv"

REVIEW = ROOT / "terraguard_v2_batch2_visual_review.csv"

REPAIR = ROOT / "terraguard_v2_batch2_coordinate_repair_FINAL.csv"

if not MASTER.exists():
    raise SystemExit(
        "ERROR: master V2 candidate file missing."
    )

if not REVIEW.exists():
    raise SystemExit(
        "ERROR: Batch-2 visual review file missing."
    )


master = pd.read_csv(MASTER)
review = pd.read_csv(REVIEW)

if len(master) != 60:
    raise SystemExit(
        f"ERROR: expected 60 master records, found {len(master)}."
    )

if len(review) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-2 review records, found {len(review)}."
    )


# ============================================================
# BACKUP MASTER
# ============================================================

stamp = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S")

backup = (
    ROOT /
    "ground_truth_backups" /
    f"v2_batch2_final_lock_{stamp}"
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
# STATUS COLUMNS
# ============================================================

defaults = {
    "visual_review_status": "not_reviewed",
    "visual_review_notes": "",
    "v2_reference_status": "candidate",
    "training_eligibility": "no",
    "training_eligibility_reason": "V2 dataset not frozen",
    "coordinate_verification_status": "pending",
    "v2_review_version": "",
    "v2_review_date": "",
}

for col, default in defaults.items():

    if col not in master.columns:
        master[col] = default

    master[col] = master[col].astype("object")


# ============================================================
# APPLY ORIGINAL BATCH-2 VISUAL REVIEW
# ============================================================

for _, row in review.iterrows():

    cid = str(
        row["candidate_id"]
    )

    mask = (
        master["candidate_id"]
        .astype(str)
        .eq(cid)
    )

    if int(mask.sum()) != 1:
        raise SystemExit(
            f"ERROR: master record not unique for {cid}"
        )


    status = str(
        row["manual_visual_status"]
    )

    notes = str(
        row.get(
            "manual_visual_notes",
            ""
        )
    )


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

        reason = (
            "Source, Sentinel-2 technical QA and internal "
            "visual review passed; V2 release not yet frozen."
        )


    elif status == "MANUAL_REVIEW":

        master.loc[
            mask,
            "v2_reference_status"
        ] = "PENDING_ADDITIONAL_REVIEW"

        reason = (
            "Surface interpretation remains ambiguous; "
            "not approved as a V2 reference."
        )


    elif status == "REJECT_COORDINATE":

        master.loc[
            mask,
            "v2_reference_status"
        ] = "PENDING_REPLACEMENT_COORDINATE"

        reason = (
            "Coordinate does not adequately represent "
            "the intended reference surface."
        )


    else:

        raise SystemExit(
            f"ERROR: unexpected review status {status} for {cid}"
        )


    master.loc[
        mask,
        "training_eligibility"
    ] = "no"

    master.loc[
        mask,
        "training_eligibility_reason"
    ] = reason

    master.loc[
        mask,
        "include_in_v2"
    ] = "no"

    master.loc[
        mask,
        "v2_review_version"
    ] = "BATCH2_FINAL"

    master.loc[
        mask,
        "v2_review_date"
    ] = "2026-09-25"


# ============================================================
# APPLY COORDINATE-REPAIR OVERRIDES
#
# Tema must become VISUAL_PASS.
# Yongwa remains REJECT_COORDINATE.
# ============================================================

if REPAIR.exists():

    repaired = pd.read_csv(REPAIR)

    for _, row in repaired.iterrows():

        cid = str(
            row["candidate_id"]
        )

        mask = (
            master["candidate_id"]
            .astype(str)
            .eq(cid)
        )

        if int(mask.sum()) != 1:
            raise SystemExit(
                f"ERROR: repair record not unique for {cid}"
            )


        # Updated coordinate/name where applicable
        for col in [
            "location_name",
            "lat",
            "lng",
            "visual_review_status",
            "v2_reference_status",
            "coordinate_verification_status",
        ]:

            if col in row.index and pd.notna(row[col]):

                master.loc[
                    mask,
                    col
                ] = row[col]


        if cid == "V2C051":

            master.loc[
                mask,
                "visual_review_notes"
            ] = (
                "Original Tema coordinate landed primarily on "
                "water. Replacement MPS terminal centreline "
                "coordinate visibly represents an industrial/"
                "container-terminal surface."
            )

            master.loc[
                mask,
                "training_eligibility_reason"
            ] = (
                "Coordinate repaired and visually consistent; "
                "V2 release not yet frozen."
            )


        elif cid == "V2C059":

            master.loc[
                mask,
                "visual_review_notes"
            ] = (
                "Published Yongwa centre and four predefined "
                "offsets did not provide a clearly identifiable "
                "limestone-quarry surface. Replacement required."
            )

            master.loc[
                mask,
                "training_eligibility_reason"
            ] = (
                "Rejected coordinate; replacement surface "
                "reference required."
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
        ] = "BATCH2_FINAL_WITH_REPAIR"


# ============================================================
# IDENTIFY BATCH-2 RECORDS
# ============================================================

batch_ids = set(
    review["candidate_id"]
    .astype(str)
)

batch = master[
    master["candidate_id"]
    .astype(str)
    .isin(batch_ids)
].copy()


# ============================================================
# FINAL COUNTS
# ============================================================

visual_counts = (
    batch["visual_review_status"]
    .value_counts()
)

passes = int(
    visual_counts.get(
        "VISUAL_PASS",
        0
    )
)

manual = int(
    visual_counts.get(
        "MANUAL_REVIEW",
        0
    )
)

rejected = int(
    visual_counts.get(
        "REJECT_COORDINATE",
        0
    )
)


reference_counts = (
    batch["v2_reference_status"]
    .value_counts()
)

provisional = int(
    reference_counts.get(
        "PROVISIONAL_SOURCE_CORROBORATED_REFERENCE",
        0
    )
)

pending_review = int(
    reference_counts.get(
        "PENDING_ADDITIONAL_REVIEW",
        0
    )
)

pending_replacement = int(
    reference_counts.get(
        "PENDING_REPLACEMENT_COORDINATE",
        0
    )
)


# ============================================================
# EXPECTED FINAL STATE
# ============================================================

if passes != 5:
    raise SystemExit(
        f"ERROR: expected 5 visual passes, found {passes}."
    )

if manual != 4:
    raise SystemExit(
        f"ERROR: expected 4 manual-review records, found {manual}."
    )

if rejected != 1:
    raise SystemExit(
        f"ERROR: expected 1 rejected coordinate, found {rejected}."
    )

if provisional != 5:
    raise SystemExit(
        f"ERROR: expected 5 provisional references, found {provisional}."
    )

if pending_review != 4:
    raise SystemExit(
        f"ERROR: expected 4 pending-review records, found {pending_review}."
    )

if pending_replacement != 1:
    raise SystemExit(
        f"ERROR: expected 1 pending replacement, found {pending_replacement}."
    )


if (
    batch["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL ERROR: Batch-2 record became training eligible."
    )


if (
    batch["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL ERROR: Batch-2 record prematurely included in V2."
    )


# ============================================================
# SAVE
# ============================================================

master.to_csv(
    MASTER,
    index=False
)

status_file = (
    ROOT /
    "terraguard_v2_batch2_locked_status.csv"
)

batch.to_csv(
    status_file,
    index=False
)


print()
print("====================================================")
print("BATCH 2 FINAL STATUS LOCKED")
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
    ].to_string(
        index=False
    )
)

print()
print("VISUAL STATUS")

print(
    batch[
        "visual_review_status"
    ]
    .value_counts()
    .to_string()
)

print()
print("REFERENCE STATUS")

print(
    batch[
        "v2_reference_status"
    ]
    .value_counts()
    .to_string()
)

print()
print("Expected:")
print("VISUAL_PASS:        5")
print("MANUAL_REVIEW:      4")
print("REJECT_COORDINATE:  1")

print()
print("Provisional references: 5")
print("Pending review:          4")
print("Pending replacement:     1")

print()
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Ground Truth v1 modified: NO")

print()
print("Backup:")
print(backup)

print()
print("Status file:")
print(status_file)

print()
print("V2 BATCH 2 STATUS LOCK: PASS")
