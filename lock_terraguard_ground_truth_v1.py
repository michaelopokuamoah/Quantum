from pathlib import Path
import pandas as pd
import hashlib
import json
import shutil
from datetime import datetime

ROOT = Path(__file__).resolve().parent

KEY_FILE = ROOT / "terraguard_expert_blind_key_INTERNAL.csv"
MANIFEST_FILE = ROOT / "terraguard_ground_truth_split_manifest.csv"
MASTER_FILE = ROOT / "terraguard_ground_truth_v2.csv"

FILES_TO_PATCH = [
    MASTER_FILE,
    MANIFEST_FILE,
    ROOT / "terraguard_ground_truth_train.csv",
    ROOT / "terraguard_ground_truth_validation.csv",
    ROOT / "terraguard_ground_truth_test.csv",
]

OUTPUT_REFERENCE = ROOT / "terraguard_ground_truth_reference_v1.csv"
OUTPUT_TRAIN = ROOT / "terraguard_ground_truth_train_v1.csv"
OUTPUT_VALIDATION = ROOT / "terraguard_ground_truth_validation_v1.csv"
OUTPUT_TEST = ROOT / "terraguard_ground_truth_test_LOCKED_v1.csv"
OUTPUT_EXCLUDED = ROOT / "terraguard_ground_truth_unverified_candidates.csv"

LOCK_MANIFEST = ROOT / "terraguard_ground_truth_lock_manifest_v1.json"
STATUS_REPORT = ROOT / "terraguard_ground_truth_status_report_v1.txt"


# ============================================================
# SOURCE-CORROBORATED BLINDED IDS
# ============================================================

SUPPORTED = {
    # MINING
    "TG-026": "mining",
    "TG-027": "mining",
    "TG-028": "mining",
    "TG-029": "mining",
    "TG-030": "mining",
    "TG-031": "mining",

    # NON-MINING
    "TG-037": "not_mining",
    "TG-038": "not_mining",
    "TG-039": "not_mining",
    "TG-040": "not_mining",
    "TG-041": "not_mining",
    "TG-042": "not_mining",

    # MINING
    "TG-043": "mining",
    "TG-044": "mining",
    "TG-045": "mining",
    "TG-046": "mining",
    "TG-047": "mining",

    # NON-MINING
    "TG-048": "not_mining",
    "TG-049": "not_mining",
    "TG-050": "not_mining",
    "TG-051": "not_mining",
    "TG-052": "not_mining",
}


# ============================================================
# FINAL CORRECTED COORDINATES
# ============================================================

COORDINATE_PATCHES = {
    # Modern documented Damang location
    "TG-046": {
        "lat": 5.5226083,
        "lng": -1.850475,
        "description": "Damang Gold Mine"
    },

    # Lake Volta water-control reference
    "TG-050": {
        "lat": 7.40057,
        "lng": 0.19472,
        "description": "Lake Volta"
    }
}


# ============================================================
# BASIC CHECKS
# ============================================================

for p in [KEY_FILE, MANIFEST_FILE]:
    if not p.exists():
        raise SystemExit(
            f"ERROR: Required file missing: {p.name}"
        )

key = pd.read_csv(KEY_FILE)
manifest = pd.read_csv(MANIFEST_FILE)

required_key = [
    "review_site_id",
    "ground_truth_id",
    "lat",
    "lng",
]

missing = [
    c for c in required_key
    if c not in key.columns
]

if missing:
    raise SystemExit(
        "ERROR: Internal key missing columns: "
        + ", ".join(missing)
    )

if "ground_truth_id" not in manifest.columns:
    raise SystemExit(
        "ERROR: split manifest has no ground_truth_id column."
    )


# ============================================================
# BACKUP BEFORE ANY PATCH
# ============================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_dir = (
    ROOT /
    "ground_truth_backups" /
    f"reference_v1_{timestamp}"
)

backup_dir.mkdir(
    parents=True,
    exist_ok=True
)

for p in [KEY_FILE] + FILES_TO_PATCH:
    if p.exists():
        shutil.copy2(
            p,
            backup_dir / p.name
        )

print()
print("Backups created:")
print(backup_dir)


# ============================================================
# PATCH INTERNAL KEY COORDINATES
# ============================================================

for review_id, patch in COORDINATE_PATCHES.items():

    mask = (
        key["review_site_id"]
        .astype(str)
        .str.strip()
        == review_id
    )

    if mask.sum() != 1:
        raise SystemExit(
            f"ERROR: {review_id} appears "
            f"{mask.sum()} times in internal key."
        )

    gt_id = str(
        key.loc[
            mask,
            "ground_truth_id"
        ].iloc[0]
    )

    old_lat = key.loc[mask, "lat"].iloc[0]
    old_lng = key.loc[mask, "lng"].iloc[0]

    key.loc[mask, "lat"] = patch["lat"]
    key.loc[mask, "lng"] = patch["lng"]

    print()
    print(
        f"{review_id} / {patch['description']}"
    )

    print(
        f"  old: {old_lat}, {old_lng}"
    )

    print(
        f"  new: {patch['lat']}, {patch['lng']}"
    )

    # Patch every ground-truth CSV containing the same GT ID
    for csv_file in FILES_TO_PATCH:

        if not csv_file.exists():
            continue

        df = pd.read_csv(csv_file)

        if "ground_truth_id" not in df.columns:
            continue

        rowmask = (
            df["ground_truth_id"]
            .astype(str)
            == gt_id
        )

        if rowmask.sum() == 0:
            continue

        if "lat" in df.columns:
            df.loc[
                rowmask,
                "lat"
            ] = patch["lat"]

        if "lng" in df.columns:
            df.loc[
                rowmask,
                "lng"
            ] = patch["lng"]

        df.to_csv(
            csv_file,
            index=False
        )


key.to_csv(
    KEY_FILE,
    index=False
)

# Reload patched manifest
manifest = pd.read_csv(
    MANIFEST_FILE
)


# ============================================================
# BUILD REVIEW-ID -> GT-ID CROSSWALK
# ============================================================

crosswalk = key[
    [
        "review_site_id",
        "ground_truth_id"
    ]
].copy()

if crosswalk["review_site_id"].duplicated().any():
    raise SystemExit(
        "ERROR: Duplicate review_site_id values."
    )

if crosswalk["ground_truth_id"].duplicated().any():
    raise SystemExit(
        "ERROR: Duplicate ground_truth_id values "
        "in internal key."
    )

work = manifest.merge(
    crosswalk,
    on="ground_truth_id",
    how="left",
    validate="one_to_one"
)


# ============================================================
# VERIFY ALL 22 REFERENCE RECORDS EXIST
# ============================================================

found_ids = set(
    work[
        "review_site_id"
    ]
    .dropna()
    .astype(str)
)

missing_ids = (
    set(SUPPORTED)
    - found_ids
)

if missing_ids:
    raise SystemExit(
        "ERROR: Supported review IDs missing "
        "from split manifest: "
        + ", ".join(sorted(missing_ids))
    )


# ============================================================
# ASSIGN SOURCE-SUPPORTED LABEL
# ============================================================

work["source_supported_label"] = (
    work["review_site_id"]
    .map(SUPPORTED)
)

work["source_corroboration_status"] = (
    work["review_site_id"]
    .apply(
        lambda x:
        "SOURCE_CORROBORATED"
        if x in SUPPORTED
        else "UNVERIFIED_CANDIDATE"
    )
)


# ============================================================
# CREATE THE 22-ROW REFERENCE SET
# ============================================================

reference = work[
    work[
        "source_corroboration_status"
    ]
    == "SOURCE_CORROBORATED"
].copy()


if len(reference) != 22:
    raise SystemExit(
        f"ERROR: Expected 22 reference rows, "
        f"found {len(reference)}."
    )


# ============================================================
# CHECK ORIGINAL LABEL AGAINST INDEPENDENT SUPPORT
# ============================================================

if "ground_truth_label" not in reference.columns:
    raise SystemExit(
        "ERROR: ground_truth_label missing."
    )

reference[
    "ground_truth_label"
] = (
    reference[
        "ground_truth_label"
    ]
    .astype(str)
    .str.strip()
    .str.lower()
)

reference[
    "source_supported_label"
] = (
    reference[
        "source_supported_label"
    ]
    .astype(str)
    .str.strip()
    .str.lower()
)


mismatch = reference[
    reference[
        "ground_truth_label"
    ]
    !=
    reference[
        "source_supported_label"
    ]
]

if len(mismatch):

    print()
    print("LABEL CONFLICT DETECTED:")
    print(
        mismatch[
            [
                "review_site_id",
                "ground_truth_id",
                "ground_truth_label",
                "source_supported_label",
            ]
        ].to_string(
            index=False
        )
    )

    raise SystemExit(
        "STOPPED: Existing labels disagree "
        "with independent source support."
    )


# ============================================================
# VALIDATION STATUS
# ============================================================

reference[
    "reference_dataset_version"
] = "TerraGuard_GT_v1"

reference[
    "reference_status"
] = "SOURCE_CORROBORATED_REFERENCE"

reference[
    "expert_validation_status"
] = "PENDING"

reference[
    "ground_verification_status"
] = "PENDING"

reference[
    "human_expert_validated"
] = "NO"

reference[
    "field_or_gps_verified"
] = "NO"


# ============================================================
# MODEL USE ROLE
# ============================================================

if "split" not in reference.columns:
    raise SystemExit(
        "ERROR: split column missing."
    )

reference[
    "split"
] = (
    reference[
        "split"
    ]
    .astype(str)
    .str.strip()
    .str.lower()
)


def model_role(split):

    if split == "train":
        return "MODEL_DEVELOPMENT_TRAIN"

    if split == "validation":
        return "MODEL_SELECTION_VALIDATION"

    if split == "test":
        return "LOCKED_FINAL_TEST"

    return "INVALID_SPLIT"


reference[
    "model_use_role"
] = (
    reference[
        "split"
    ]
    .apply(model_role)
)


reference[
    "include_in_training"
] = (
    reference[
        "split"
    ]
    .apply(
        lambda x:
        "yes"
        if x == "train"
        else "no"
    )
)


# ============================================================
# CLASS BALANCE
# ============================================================

print()
print(
    "===================================================="
)
print(
    "REFERENCE DATASET CLASS BALANCE"
)
print(
    "===================================================="
)

balance = pd.crosstab(
    reference["split"],
    reference["ground_truth_label"]
)

print(balance)


# ============================================================
# EXPECTED SPLIT COUNTS
# ============================================================

expected_counts = {
    ("train", "mining"): 7,
    ("train", "not_mining"): 7,

    ("validation", "mining"): 2,
    ("validation", "not_mining"): 2,

    ("test", "mining"): 2,
    ("test", "not_mining"): 2,
}


for (
    split,
    label
), expected in expected_counts.items():

    actual = len(
        reference[
            (
                reference["split"]
                == split
            )
            &
            (
                reference[
                    "ground_truth_label"
                ]
                == label
            )
        ]
    )

    if actual != expected:
        raise SystemExit(
            f"ERROR: {split}/{label} "
            f"expected {expected}, "
            f"found {actual}."
        )


# ============================================================
# GROUP LEAKAGE CHECK
# ============================================================

if "site_group" not in reference.columns:
    raise SystemExit(
        "ERROR: site_group column missing."
    )

group_splits = (
    reference
    .groupby("site_group")["split"]
    .nunique()
)

leaking_groups = (
    group_splits[
        group_splits > 1
    ]
)

if len(leaking_groups):

    print()
    print(
        "LEAKING SITE GROUPS:"
    )

    print(
        leaking_groups
    )

    raise SystemExit(
        "ERROR: Site-group leakage detected."
    )

print()
print("SITE-GROUP LEAKAGE CHECK: PASS")


# ============================================================
# COORDINATE ASSERTIONS
# ============================================================

def verify_coord(
    review_id,
    expected_lat,
    expected_lng,
    tolerance=0.00001
):

    row = reference[
        reference[
            "review_site_id"
        ]
        == review_id
    ]

    if len(row) != 1:
        raise SystemExit(
            f"ERROR: {review_id} "
            "not uniquely found."
        )

    lat = float(
        row["lat"].iloc[0]
    )

    lng = float(
        row["lng"].iloc[0]
    )

    if (
        abs(lat - expected_lat)
        > tolerance
        or
        abs(lng - expected_lng)
        > tolerance
    ):

        raise SystemExit(
            f"ERROR: {review_id} "
            f"coordinate mismatch: "
            f"{lat}, {lng}"
        )


verify_coord(
    "TG-046",
    5.5226083,
    -1.850475
)

verify_coord(
    "TG-050",
    7.40057,
    0.19472
)

print(
    "DAMANG COORDINATE: PASS"
)

print(
    "LAKE VOLTA COORDINATE: PASS"
)


# ============================================================
# CREATE SPLIT FILES
# ============================================================

train = reference[
    reference["split"]
    == "train"
].copy()

validation = reference[
    reference["split"]
    == "validation"
].copy()

test = reference[
    reference["split"]
    == "test"
].copy()

excluded = work[
    work[
        "source_corroboration_status"
    ]
    != "SOURCE_CORROBORATED"
].copy()

excluded[
    "reference_status"
] = "EXCLUDED_UNVERIFIED"

excluded[
    "include_in_training"
] = "no"


reference.to_csv(
    OUTPUT_REFERENCE,
    index=False
)

train.to_csv(
    OUTPUT_TRAIN,
    index=False
)

validation.to_csv(
    OUTPUT_VALIDATION,
    index=False
)

test.to_csv(
    OUTPUT_TEST,
    index=False
)

excluded.to_csv(
    OUTPUT_EXCLUDED,
    index=False
)


# ============================================================
# HASH LOCKED TEST SET
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


test_hash = sha256(
    OUTPUT_TEST
)

reference_hash = sha256(
    OUTPUT_REFERENCE
)


lock_data = {

    "dataset_name":
        "TerraGuard Ground Truth Reference v1",

    "created_at":
        datetime.now().isoformat(),

    "reference_records":
        len(reference),

    "train_records":
        len(train),

    "validation_records":
        len(validation),

    "locked_test_records":
        len(test),

    "mining_records":
        int(
            (
                reference[
                    "ground_truth_label"
                ]
                == "mining"
            ).sum()
        ),

    "not_mining_records":
        int(
            (
                reference[
                    "ground_truth_label"
                ]
                == "not_mining"
            ).sum()
        ),

    "expert_validation_status":
        "PENDING",

    "field_verification_status":
        "PENDING",

    "reference_sha256":
        reference_hash,

    "locked_test_sha256":
        test_hash,

    "rule":
        (
            "Locked test records must not be used "
            "for training, feature selection, "
            "threshold tuning, model selection "
            "or hyperparameter tuning."
        )
}


with open(
    LOCK_MANIFEST,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        lock_data,
        f,
        indent=2
    )


# ============================================================
# STATUS REPORT
# ============================================================

report = f"""
TERRAGUARD AI GROUND-TRUTH STATUS
=================================

Dataset:
TerraGuard Ground Truth Reference v1

Reference records:
{len(reference)}

Mining:
{(reference["ground_truth_label"] == "mining").sum()}

Not mining:
{(reference["ground_truth_label"] == "not_mining").sum()}

TRAIN:
{len(train)}

VALIDATION:
{len(validation)}

LOCKED TEST:
{len(test)}

Excluded / unverified candidates:
{len(excluded)}

Independent public-source corroboration:
COMPLETE for 22 reference records

Human expert validation:
PENDING

Representative field/GPS verification:
PENDING

Site-group leakage:
PASS

Damang corrected coordinate:
5.5226083, -1.850475

Lake Volta corrected coordinate:
7.40057, 0.19472

Locked test SHA256:
{test_hash}

IMPORTANT:
This dataset may currently be described as a
SOURCE-CORROBORATED REFERENCE DATASET.

Do NOT yet describe the complete dataset as
HUMAN EXPERT-VALIDATED or FIELD/GPS GROUND-VERIFIED.

The locked test set must never be used for:
- training
- feature selection
- model selection
- hyperparameter tuning
- threshold selection

"""


STATUS_REPORT.write_text(
    report,
    encoding="utf-8"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print(
    "===================================================="
)

print(
    "TERRAGUARD GROUND-TRUTH REFERENCE V1 CREATED"
)

print(
    "===================================================="
)

print(
    f"REFERENCE:   {len(reference)}"
)

print(
    f"TRAIN:       {len(train)}"
)

print(
    f"VALIDATION:  {len(validation)}"
)

print(
    f"LOCKED TEST: {len(test)}"
)

print(
    f"EXCLUDED:    {len(excluded)}"
)

print()

print(
    "Mining:",
    (
        reference[
            "ground_truth_label"
        ]
        == "mining"
    ).sum()
)

print(
    "Not mining:",
    (
        reference[
            "ground_truth_label"
        ]
        == "not_mining"
    ).sum()
)

print()

print(
    "Test SHA256:"
)

print(
    test_hash
)

print()

print("Created:")

for p in [
    OUTPUT_REFERENCE,
    OUTPUT_TRAIN,
    OUTPUT_VALIDATION,
    OUTPUT_TEST,
    OUTPUT_EXCLUDED,
    LOCK_MANIFEST,
    STATUS_REPORT,
]:

    print(
        " -",
        p.name
    )

print()
print(
    "GROUND-TRUTH LOCKING STAGE: PASS"
)

print()
print(
    "NEXT STAGE:"
)

print(
    "Re-extract Sentinel-2 features ONLY "
    "for the 22 locked reference records."
)
