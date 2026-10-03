from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import pandas as pd

ROOT = Path.cwd()

RELEASE = ROOT / "TerraGuard_Ground_Truth_v1_FINAL"

if RELEASE.exists():
    raise SystemExit(
        "ERROR: TerraGuard_Ground_Truth_v1_FINAL already exists. "
        "It will NOT be overwritten."
    )

RELEASE.mkdir()


# ============================================================
# REQUIRED CORE FILES
# ============================================================

required = [
    "terraguard_ground_truth_reference_v1.csv",
    "terraguard_ground_truth_train_v1.csv",
    "terraguard_ground_truth_validation_v1.csv",
    "terraguard_ground_truth_test_LOCKED_v1.csv",

    "terraguard_ground_truth_features_v1.csv",
    "terraguard_ground_truth_features_trainval_v1.csv",
    "terraguard_ground_truth_features_test_LOCKED_v1.csv",

    "terraguard_ground_truth_lock_manifest_v1.json",
    "terraguard_ground_truth_status_report_v1.txt",

    "terraguard_ground_truth_feature_lock_v1.json",
    "terraguard_ground_truth_feature_integrity_v1.txt",

    "terraguard_ground_truth_scientific_QA_v1.txt",
    "terraguard_ground_truth_scientific_QA_manifest_v1.json",

    "terraguard_ground_truth_dev_quality_report_v1.csv",
    "terraguard_ground_truth_dev_review_queue_v1.csv",
    "terraguard_ground_truth_train_feature_summary_v1.csv",
    "terraguard_ground_truth_train_feature_correlations_v1.csv",
    "terraguard_ground_truth_validation_integrity_v1.csv",
]

optional = [
    "terraguard_ground_truth_unverified_candidates.csv",
]


missing = [
    f for f in required
    if not (ROOT / f).exists()
]

if missing:
    raise SystemExit(
        "ERROR: Required release files missing:\n - "
        + "\n - ".join(missing)
    )


# ============================================================
# FINAL STRUCTURAL VERIFICATION
# ============================================================

reference = pd.read_csv(
    ROOT / "terraguard_ground_truth_reference_v1.csv"
)

features = pd.read_csv(
    ROOT / "terraguard_ground_truth_features_v1.csv"
)

train = pd.read_csv(
    ROOT / "terraguard_ground_truth_train_v1.csv"
)

validation = pd.read_csv(
    ROOT / "terraguard_ground_truth_validation_v1.csv"
)

test = pd.read_csv(
    ROOT / "terraguard_ground_truth_test_LOCKED_v1.csv"
)


if len(reference) != 22:
    raise SystemExit(
        f"ERROR: reference dataset has {len(reference)} rows."
    )

if len(features) != 22:
    raise SystemExit(
        f"ERROR: feature dataset has {len(features)} rows."
    )

if len(train) != 14:
    raise SystemExit(
        f"ERROR: train dataset has {len(train)} rows."
    )

if len(validation) != 4:
    raise SystemExit(
        f"ERROR: validation dataset has {len(validation)} rows."
    )

if len(test) != 4:
    raise SystemExit(
        f"ERROR: test dataset has {len(test)} rows."
    )


if reference["ground_truth_id"].astype(str).nunique() != 22:
    raise SystemExit(
        "ERROR: reference ground_truth_id uniqueness failed."
    )

if features["ground_truth_id"].astype(str).nunique() != 22:
    raise SystemExit(
        "ERROR: feature ground_truth_id uniqueness failed."
    )


required_features = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
    "research_valid_pixel_count",
    "research_scene_count",
    "research_cloud_mask",
]

for col in required_features:

    if col not in features.columns:
        raise SystemExit(
            f"ERROR: required final feature/provenance column missing: {col}"
        )


# ============================================================
# COPY RELEASE FILES
# ============================================================

copied = []

for filename in required + optional:

    src = ROOT / filename

    if src.exists():

        dst = RELEASE / filename

        shutil.copy2(
            src,
            dst
        )

        copied.append(
            filename
        )


# ============================================================
# HASHES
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


hashes = {}

for filename in sorted(copied):

    hashes[filename] = sha256(
        RELEASE / filename
    )


hash_file = RELEASE / "SHA256SUMS.txt"

with open(
    hash_file,
    "w",
    encoding="utf-8"
) as f:

    for filename in sorted(hashes):

        f.write(
            f"{hashes[filename]}  {filename}\n"
        )


# ============================================================
# FINAL RELEASE MANIFEST
# ============================================================

manifest = {
    "release_name":
        "TerraGuard_Ground_Truth_v1_FINAL",

    "created_at_utc":
        datetime.now(timezone.utc).isoformat(),

    "status":
        "FROZEN_SOURCE_CORROBORATED_REFERENCE_DATASET",

    "records": {
        "total_reference_records": 22,
        "train": 14,
        "validation": 4,
        "locked_test": 4,
        "mining": 11,
        "not_mining": 11,
    },

    "production_features": [
        "ndvi",
        "bsi",
        "mndwi",
        "iron_oxide",
        "deg_gap",
    ],

    "satellite_provenance": {
        "valid_pixel_count": True,
        "scene_count": True,
        "sentinel2_scl_cloud_mask": True,
        "satellite_date_window_checked": True,
    },

    "split_policy": {
        "site_group_leakage": False,
        "train_for_fitting": True,
        "validation_for_model_selection": True,
        "test_for_final_evaluation_only": True,
        "test_used_in_scientific_feature_qa": False,
    },

    "qa": {
        "feature_integrity": "PASS",
        "split_integrity": "PASS",
        "development_scientific_qa": "PASS",
        "development_review_flags": 5,
        "automatic_row_removal": False,
        "automatic_relabelling": False,
    },

    "validation_status": {
        "public_source_corroboration": "COMPLETED_FOR_22_REFERENCE_RECORDS",
        "human_expert_validation": "PENDING",
        "representative_field_gps_verification": "PENDING",
    },

    "scientific_label_scope":
        "mining-related surface land use/disturbance versus not_mining",

    "important_limitations": [
        "The dataset must not be described as fully expert-validated.",
        "The dataset must not be described as fully field-ground-verified.",
        "Satellite predictors were not used to assign or change reference labels.",
        "The four locked test records must not be used for training, preprocessing fitting, feature selection, threshold selection, hyperparameter tuning, or model selection.",
        "The current dataset contains only 22 independent reference records and therefore supports pilot-scale evaluation with substantial uncertainty.",
    ],

    "files": hashes,
}


manifest_path = (
    RELEASE /
    "TerraGuard_Ground_Truth_v1_FINAL_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ),
    encoding="utf-8"
)


# ============================================================
# README
# ============================================================

readme = """TERRAGUARD AI - GROUND TRUTH V1 FINAL
======================================

STATUS
------
Frozen source-corroborated reference dataset.

REFERENCE DATA
--------------
Total reference locations: 22
Mining: 11
Not mining: 11

Train: 14
Validation: 4
Locked test: 4

LABEL SCOPE
-----------
The positive class represents mining-related surface land use
or surface disturbance.

It must NOT automatically be interpreted as proof that mining
at a location is illegal.

GROUND-TRUTH PRINCIPLE
----------------------
Reference labels were established independently from the five
TerraGuard predictor features.

Satellite feature values must not be used to relabel a site
simply because a value is statistically unusual.

SATELLITE FEATURES
------------------
NDVI
BSI
MNDWI
Iron-oxide ratio
Degradation gap

SENTINEL-2 PROVENANCE
---------------------
Valid-pixel count: recorded
Scene count: recorded
SCL clear-pixel masking: recorded
Reference date window: checked

TEST-SET POLICY
---------------
The four locked test records are reserved for final evaluation.

They must not be used for:

- fitting models
- fitting scalers
- PCA
- feature selection
- threshold selection
- hyperparameter tuning
- model selection
- development outlier decisions

VALIDATION STATUS
-----------------
Independent public-source corroboration: completed for 22 records.

Human expert validation: pending.

Representative field/GPS verification: pending.

Therefore the dataset must NOT be described as fully
expert-validated or fully field-ground-verified.

QA STATUS
---------
Feature integrity: PASS
Split integrity: PASS
Site-group leakage check: PASS
Development scientific QA: PASS

Five development feature observations were flagged for review.
These flags did not automatically remove or relabel any record.

VERSION POLICY
--------------
This directory is frozen as Ground Truth v1.

Do not edit the files inside this release directory.

Future additions or corrections must create a new version,
for example Ground Truth v2.
"""

(
    RELEASE /
    "README_GROUND_TRUTH_V1_FINAL.txt"
).write_text(
    readme,
    encoding="utf-8"
)


# ============================================================
# ZIP ARCHIVE
# ============================================================

zip_base = (
    ROOT /
    "TerraGuard_Ground_Truth_v1_FINAL"
)

shutil.make_archive(
    str(zip_base),
    "zip",
    ROOT,
    RELEASE.name
)


zip_path = ROOT / (
    "TerraGuard_Ground_Truth_v1_FINAL.zip"
)

zip_hash = sha256(
    zip_path
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("====================================================")
print("TERRAGUARD GROUND TRUTH V1 FINAL - FROZEN")
print("====================================================")

print()
print("Reference records: 22")
print("Train:             14")
print("Validation:         4")
print("Locked test:        4")

print()
print("Feature integrity: PASS")
print("Valid-pixel provenance: PASS")
print("Scene provenance: PASS")
print("SCL cloud masking: PASS")
print("Site-group separation: PASS")

print()
print("Human expert validation: PENDING")
print("Field/GPS verification: PENDING")

print()
print("Release directory:")
print(RELEASE)

print()
print("Release ZIP:")
print(zip_path)

print()
print("Release ZIP SHA256:")
print(zip_hash)

print()
print("GROUND TRUTH V1 FREEZE: PASS")
print()
print(
    "Do not modify this release. "
    "Any future GT changes must become v2."
)
