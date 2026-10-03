from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import shutil

ROOT = Path.cwd()

MASTER = ROOT / "terraguard_ground_truth_v2_candidates.csv"

REVIEW = ROOT / "terraguard_v2_batch1_visual_review_FINAL.csv"

if not MASTER.exists():
    raise SystemExit(
        "ERROR: master V2 candidate file missing."
    )

if not REVIEW.exists():
    raise SystemExit(
        "ERROR: final Batch-1 visual review file missing."
    )


master = pd.read_csv(MASTER)
review = pd.read_csv(REVIEW)


if len(master) != 60:
    raise SystemExit(
        f"ERROR: expected 60 master rows, found {len(master)}."
    )

if len(review) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-1 review rows, found {len(review)}."
    )


# ============================================================
# BACKUP MASTER
# ============================================================

stamp = datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S")

backup_dir = (
    ROOT /
    "ground_truth_backups" /
    f"v2_batch1_review_lock_{stamp}"
)

backup_dir.mkdir(
    parents=True,
    exist_ok=True
)

shutil.copy2(
    MASTER,
    backup_dir /
    MASTER.name
)


# ============================================================
# ADD STATUS COLUMNS IF MISSING
# ============================================================

defaults = {
    "visual_review_status":
        "not_reviewed",

    "visual_review_notes":
        "",

    "v2_reference_status":
        "candidate",

    "training_eligibility":
        "no",

    "training_eligibility_reason":
        "V2 dataset not yet frozen",

    "v2_review_version":
        "",

    "v2_review_date":
        "",
}


for col, default in defaults.items():

    if col not in master.columns:
        master[col] = default


# ============================================================
# APPLY BATCH 1 REVIEW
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
            f"ERROR: expected exactly one master row for {cid}"
        )


    visual_status = str(
        row["manual_visual_status"]
    )

    visual_notes = str(
        row.get(
            "manual_visual_notes",
            ""
        )
    )


    master.loc[
        mask,
        "visual_review_status"
    ] = visual_status


    master.loc[
        mask,
        "visual_review_notes"
    ] = visual_notes


    if visual_status == "VISUAL_PASS":

        master.loc[
            mask,
            "v2_reference_status"
        ] = "PROVISIONAL_SOURCE_CORROBORATED_REFERENCE"

        master.loc[
            mask,
            "training_eligibility"
        ] = "no"

        master.loc[
            mask,
            "training_eligibility_reason"
        ] = (
            "Passed source, technical Sentinel-2 and "
            "internal visual review; V2 dataset not yet "
            "frozen and expert/field validation remain pending."
        )

    elif visual_status == "MANUAL_REVIEW":

        master.loc[
            mask,
            "v2_reference_status"
        ] = "PENDING_ADDITIONAL_REVIEW"

        master.loc[
            mask,
            "training_eligibility"
        ] = "no"

        master.loc[
            mask,
            "training_eligibility_reason"
        ] = (
            "Coordinate/land-cover interpretation remains ambiguous."
        )

    else:

        master.loc[
            mask,
            "v2_reference_status"
        ] = "REJECTED_OR_PENDING"

        master.loc[
            mask,
            "training_eligibility"
        ] = "no"


    master.loc[
        mask,
        "v2_review_version"
    ] = "BATCH1_FINAL"


    master.loc[
        mask,
        "v2_review_date"
    ] = "2026-09-25"


# ============================================================
# IMPORTANT:
# include_in_v2 remains NO until V2 release construction.
# ============================================================

batch_ids = set(
    review["candidate_id"]
    .astype(str)
)

batch_mask = (
    master["candidate_id"]
    .astype(str)
    .isin(batch_ids)
)

master.loc[
    batch_mask,
    "include_in_v2"
] = "no"


# ============================================================
# VERIFY
# ============================================================

batch = master[
    batch_mask
].copy()


passes = int(
    (
        batch["v2_reference_status"]
        ==
        "PROVISIONAL_SOURCE_CORROBORATED_REFERENCE"
    ).sum()
)

pending = int(
    (
        batch["v2_reference_status"]
        ==
        "PENDING_ADDITIONAL_REVIEW"
    ).sum()
)


if passes != 9:
    raise SystemExit(
        f"ERROR: expected 9 provisional references, found {passes}."
    )

if pending != 1:
    raise SystemExit(
        f"ERROR: expected 1 pending candidate, found {pending}."
    )


if (
    batch["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL ERROR: Batch-1 record became training eligible."
    )


if (
    batch["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL ERROR: Batch-1 record was prematurely included."
    )


# ============================================================
# SAVE MASTER
# ============================================================

master.to_csv(
    MASTER,
    index=False
)


status_file = (
    ROOT /
    "terraguard_v2_batch1_locked_status.csv"
)

batch.to_csv(
    status_file,
    index=False
)


print()
print("====================================================")
print("BATCH 1 REVIEW STATUS LOCKED")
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
print(
    "Provisional source-corroborated references:",
    passes
)

print(
    "Pending additional review:",
    pending
)

print()
print("Expected:")
print("Provisional references: 9")
print("Pending:                1")

print()
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Ground Truth v1 modified: NO")

print()
print("Backup:")
print(backup_dir)

print()
print("Status file:")
print(status_file)

print()
print("V2 BATCH 1 STATUS LOCK: PASS")
