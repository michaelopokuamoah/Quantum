from pathlib import Path
from datetime import date
import pandas as pd

ROOT = Path.cwd()

p = ROOT / "terraguard_ground_truth_v2_candidates.csv"

if not p.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_v2_candidates.csv missing."
    )

df = pd.read_csv(p)

if len(df) != 60:
    raise SystemExit(
        f"ERROR: expected 60 rows, found {len(df)}."
    )


# ============================================================
# NORMALIZE EMPTY CSV COLUMN TYPES
#
# Pandas may infer completely empty text columns as float64.
# Convert text/metadata columns to object dtype before assigning
# strings such as site_group, source_reference, confidence, etc.
# ============================================================

numeric_columns = {
    "lat",
    "lng",
    "radius_km",
}

for col in df.columns:

    if col not in numeric_columns:

        df[col] = (
            df[col]
            .astype("object")
        )



# ============================================================
# HELPER
# ============================================================

def empty_mask(series):
    return (
        series.isna()
        |
        series.astype(str).str.strip().eq("")
    )


def fill_next(label, category, values):

    mask = (
        df["proposed_label"].astype(str).eq(label)
        &
        df["site_category"].astype(str).eq(category)
        &
        empty_mask(df["location_name"])
    )

    matches = df.index[mask].tolist()

    if not matches:
        raise RuntimeError(
            f"No empty slot for {label} / {category}"
        )

    idx = matches[0]

    for key, value in values.items():
        df.at[idx, key] = value

    return df.at[idx, "candidate_id"]


TODAY = "2026-09-25"

added = []


# ============================================================
# GOLD-MINING TARGET CANDIDATES
# ============================================================

added.append(
    fill_next(
        "mining",
        "open_pit_mine",
        {
            "site_group":
                "bibiani_mine_complex_v2",

            "location_name":
                "Bibiani Gold Mine",

            "lat":
                6.47559,

            "lng":
                -2.30517,

            "source_type":
                "operator_plus_secondary_coordinate_registry",

            "source_reference":
                "Asante Gold Bibiani Operations; "
                "Mindat locality 29726",

            "verification_date":
                TODAY,

            "date_start":
                "2024-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.50,

            "evidence_notes":
                "Asante documents Bibiani as an operating "
                "open-pit gold mine. Published locality "
                "coordinate used as candidate point. "
                "Requires satellite-image confirmation "
                "before V2 inclusion.",

            "confidence":
                "medium_high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "public_coordinate_needs_imagery_confirmation",

            "source_quality":
                "high_operation_medium_coordinate",
        }
    )
)


added.append(
    fill_next(
        "mining",
        "open_pit_mine",
        {
            "site_group":
                "asanko_nkran_mine_complex_v2",

            "location_name":
                "Asanko Gold Mine / Nkran Area",

            "lat":
                6.345556,

            "lng":
                -1.991944,

            "source_type":
                "international_certification_plus_government",

            "source_reference":
                "International Cyanide Management Code "
                "Asanko Gold Mine operation; "
                "Ghana Minerals Commission operating mines",

            "verification_date":
                TODAY,

            "date_start":
                "2024-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.50,

            "evidence_notes":
                "Published operation coordinate for Asanko "
                "Gold Mine. Government operating-mine list "
                "independently identifies Asanko in Amansie West. "
                "Image confirmation still required.",

            "confidence":
                "high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "published_operation_coordinate",

            "source_quality":
                "high",
        }
    )
)


added.append(
    fill_next(
        "mining",
        "open_pit_mine",
        {
            "site_group":
                "edikan_mine_complex_v2",

            "location_name":
                "Edikan Gold Mine - Chirawewa Open Pit",

            "lat":
                5.940325,

            "lng":
                -1.891550,

            "source_type":
                "peer_reviewed_field_study_plus_operator_report",

            "source_reference":
                "SpringerPlus DOI 10.1186/s40064-016-1716-5; "
                "Perseus Edikan Technical Report",

            "verification_date":
                TODAY,

            "date_start":
                "2015-01-01",

            "date_end":
                "2016-12-31",

            "radius_km":
                0.20,

            "evidence_notes":
                "Peer-reviewed study identifies this coordinate "
                "specifically as the Chirawewa open pit within "
                "the Perseus/Edikan mining concession.",

            "confidence":
                "high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "published_open_pit_coordinate",

            "source_quality":
                "high",
        }
    )
)


added.append(
    fill_next(
        "mining",
        "open_pit_mine",
        {
            "site_group":
                "wassa_mine_complex_v2",

            "location_name":
                "Wassa Gold Mine",

            "lat":
                5.49417,

            "lng":
                -1.71806,

            "source_type":
                "technical_report_plus_secondary_coordinate_registry",

            "source_reference":
                "Wassa Gold Mine NI 43-101 Technical Report "
                "March 2021; Mindat locality 257111",

            "verification_date":
                TODAY,

            "date_start":
                "2020-01-01",

            "date_end":
                "2021-12-31",

            "radius_km":
                0.50,

            "evidence_notes":
                "NI 43-101 report places Wassa near Akyempim "
                "within the documented mine property. "
                "Candidate coordinate from locality registry; "
                "requires imagery confirmation.",

            "confidence":
                "medium_high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "public_coordinate_needs_imagery_confirmation",

            "source_quality":
                "high_operation_medium_coordinate",
        }
    )
)


# ------------------------------------------------------------
# KIBI / OSINO
#
# The company publishes a GPS location and describes
# gold-mining operations, while Minerals Commission lists
# Kibi Goldfields at Osino.
#
# We deliberately keep this as MEDIUM confidence until
# satellite imagery establishes that the point itself lies
# on disturbed mining surface rather than office/infrastructure.
# ------------------------------------------------------------

added.append(
    fill_next(
        "mining",
        "other_documented_mining_surface",
        {
            "site_group":
                "kibi_osino_goldfields_v2",

            "location_name":
                "Kibi Goldfields - Osino Candidate",

            "lat":
                6.322278,

            "lng":
                -0.506500,

            "source_type":
                "operator_published_gps_plus_government",

            "source_reference":
                "Kibi Goldfields published GPS location; "
                "Ghana Minerals Commission operating mines",

            "verification_date":
                TODAY,

            "date_start":
                "2024-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.40,

            "evidence_notes":
                "Kibi Goldfields documents gold-mining operations "
                "and publishes this GPS location at Osino. "
                "Point must be checked against satellite imagery "
                "to ensure it represents mining-related surface "
                "disturbance rather than an office location.",

            "confidence":
                "medium",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "operator_gps_needs_surface_confirmation",

            "source_quality":
                "medium_high",
        }
    )
)


# ============================================================
# HARD NEGATIVE CANDIDATES
# ============================================================

# ------------------------------------------------------------
# NON-GOLD EXTRACTIVE SURFACE
# Very important hard negative.
# ------------------------------------------------------------

added.append(
    fill_next(
        "not_mining",
        "non_gold_extractive_surface",
        {
            "site_group":
                "nsuta_manganese_complex_v2",

            "location_name":
                "Nsuta Manganese Mine",

            "lat":
                5.28333,

            "lng":
                -1.96667,

            "source_type":
                "government_mineral_classification_plus_coordinate_registry",

            "source_reference":
                "Ghana Minerals Commission operating mines; "
                "Mindat locality 17129",

            "verification_date":
                TODAY,

            "date_start":
                "2024-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.40,

            "evidence_notes":
                "Minerals Commission identifies Nsuta as a "
                "manganese operation, not a gold mine. "
                "Included as a deliberately difficult "
                "non-target extractive-surface candidate.",

            "confidence":
                "medium_high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "public_coordinate_needs_imagery_confirmation",

            "source_quality":
                "high_classification_medium_coordinate",
        }
    )
)


# ------------------------------------------------------------
# ANKASA FOREST
# ------------------------------------------------------------

added.append(
    fill_next(
        "not_mining",
        "forest",
        {
            "site_group":
                "ankasa_conservation_area_v2",

            "location_name":
                "Ankasa Conservation Area Forest Control",

            "lat":
                5.283333,

            "lng":
                -2.650000,

            "source_type":
                "peer_reviewed_protected_area_reference",

            "source_reference":
                "Ecosphere 2022 Ankasa study; "
                "University of Ghana protected-area study",

            "verification_date":
                TODAY,

            "date_start":
                "2024-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.50,

            "evidence_notes":
                "Published studies identify Ankasa as protected "
                "wet evergreen forest at approximately "
                "5 degrees 17 minutes N, 2 degrees 39 minutes W. "
                "Candidate serves as dense-forest hard negative.",

            "confidence":
                "high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "published_protected_area_coordinate",

            "source_quality":
                "high",
        }
    )
)


# ------------------------------------------------------------
# BIA FOREST
# Use a documented core-area coordinate rather than a town.
# ------------------------------------------------------------

added.append(
    fill_next(
        "not_mining",
        "forest",
        {
            "site_group":
                "bia_national_park_v2",

            "location_name":
                "Bia National Park Forest Control",

            "lat":
                6.502778,

            "lng":
                -3.083333,

            "source_type":
                "government_protected_area_plus_geospatial_reference",

            "source_reference":
                "Ghana Forestry Commission Bia boundary description; "
                "Bia National Park mapped core-area coordinate",

            "verification_date":
                TODAY,

            "date_start":
                "2024-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.50,

            "evidence_notes":
                "Bia is a legally protected forest area. "
                "Candidate coordinate lies within the mapped "
                "Bia National Park core area and is intended "
                "as a forest hard negative.",

            "confidence":
                "high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "protected_area_internal_coordinate",

            "source_quality":
                "high",
        }
    )
)


# ------------------------------------------------------------
# YENDI AIRPORT
# ------------------------------------------------------------

added.append(
    fill_next(
        "not_mining",
        "airport",
        {
            "site_group":
                "yendi_airport_v2",

            "location_name":
                "Yendi Airport Control",

            "lat":
                9.42728,

            "lng":
                -0.00244,

            "source_type":
                "aviation_authority_plus_open_geospatial_coordinate",

            "source_reference":
                "Ghana Civil Aviation Authority airport list "
                "ICAO DGLY; OpenStreetMap/GeoNames coordinate",

            "verification_date":
                TODAY,

            "date_start":
                "2025-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.30,

            "evidence_notes":
                "GCAA identifies Yendi Airport as DGLY. "
                "Airport/runway surface included as a hard "
                "negative for bright bare/engineered surfaces.",

            "confidence":
                "medium_high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "entity_official_coordinate_secondary",

            "source_quality":
                "high_entity_medium_coordinate",
        }
    )
)


# ------------------------------------------------------------
# NAVRONGO AIRPORT
# ------------------------------------------------------------

added.append(
    fill_next(
        "not_mining",
        "airport",
        {
            "site_group":
                "navrongo_airport_v2",

            "location_name":
                "Navrongo Airport Control",

            "lat":
                10.94282,

            "lng":
                -1.08611,

            "source_type":
                "aviation_authority_plus_open_geospatial_coordinate",

            "source_reference":
                "Ghana Civil Aviation Authority airport list "
                "ICAO DGLN; OpenStreetMap/GeoNames coordinate",

            "verification_date":
                TODAY,

            "date_start":
                "2025-01-01",

            "date_end":
                "2026-09-25",

            "radius_km":
                0.30,

            "evidence_notes":
                "GCAA identifies Navrongo Airport as DGLN. "
                "Included to strengthen northern-Ghana "
                "engineered/bare-surface hard negatives.",

            "confidence":
                "medium_high",

            "review_status":
                "source_corroborated_candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",

            "coordinate_verification_status":
                "entity_official_coordinate_secondary",

            "source_quality":
                "high_entity_medium_coordinate",
        }
    )
)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    p,
    index=False
)


batch = df[
    df["candidate_id"].isin(added)
].copy()


batch_file = (
    ROOT /
    "terraguard_ground_truth_v2_batch1_candidates.csv"
)

batch.to_csv(
    batch_file,
    index=False
)


# ============================================================
# VERIFY
# ============================================================

print()
print("====================================================")
print("TERRAGUARD V2 BATCH 1 POPULATED")
print("====================================================")

print()
print("Candidates added:", len(batch))

print()
print(
    batch[
        [
            "candidate_id",
            "proposed_label",
            "site_category",
            "site_group",
            "location_name",
            "lat",
            "lng",
            "confidence",
            "include_in_v2",
        ]
    ]
    .to_string(
        index=False
    )
)


print()
print("Batch class count:")

print(
    batch[
        "proposed_label"
    ]
    .value_counts()
    .to_string()
)


print()
print(
    "Unique site groups:",
    batch["site_group"].nunique()
)


if batch["site_group"].nunique() != len(batch):
    raise SystemExit(
        "ERROR: duplicate site_group found in Batch 1."
    )


if not (
    batch["include_in_v2"]
    .astype(str)
    .str.lower()
    .eq("no")
    .all()
):
    raise SystemExit(
        "ERROR: a candidate was prematurely enabled."
    )


print()
print("Independent Batch-1 groups: PASS")
print("Premature training inclusion: NO")
print("Ground Truth v1 modified: NO")

print()
print("Batch file:")
print(batch_file)

print()
print("V2 BATCH 1: PASS")
print()
print(
    "NEXT: satellite/high-resolution coordinate QA "
    "before any candidate can become a V2 reference."
)
