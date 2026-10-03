from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

MASTER = ROOT / "terraguard_ground_truth_v2_candidates.csv"

BATCH_OUT = (
    ROOT /
    "terraguard_ground_truth_v2_batch2_candidates.csv"
)

if not MASTER.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_v2_candidates.csv missing."
    )

if BATCH_OUT.exists():
    raise SystemExit(
        "ERROR: Batch-2 output already exists. "
        "Will not overwrite."
    )


df = pd.read_csv(MASTER)

if len(df) != 60:
    raise SystemExit(
        f"ERROR: expected 60 master rows, found {len(df)}."
    )


# ============================================================
# NORMALIZE COLUMN TYPES
# ============================================================

numeric_cols = {
    "lat",
    "lng",
    "radius_km",
}

for col in df.columns:

    if col not in numeric_cols:
        df[col] = df[col].astype("object")


# Add any tracking columns that might not yet exist.
defaults = {
    "coordinate_verification_status": "pending",
    "source_quality": "pending",
    "visual_review_status": "not_reviewed",
    "visual_review_notes": "",
    "v2_reference_status": "candidate",
    "training_eligibility": "no",
    "training_eligibility_reason": "V2 dataset not yet frozen",
    "v2_review_version": "",
    "v2_review_date": "",
}

for col, value in defaults.items():

    if col not in df.columns:
        df[col] = value

    df[col] = df[col].astype("object")


# ============================================================
# HELPERS
# ============================================================

def is_empty(series):

    return (
        series.isna()
        |
        series.astype(str).str.strip().eq("")
    )


def fill_next(label, category, values):

    mask = (
        df["proposed_label"]
        .astype(str)
        .eq(label)
        &
        df["site_category"]
        .astype(str)
        .eq(category)
        &
        is_empty(
            df["location_name"]
        )
    )

    available = df.index[
        mask
    ].tolist()

    if not available:
        raise RuntimeError(
            f"No empty slot for {label} / {category}"
        )

    idx = available[0]

    for key, value in values.items():

        if key not in df.columns:
            df[key] = ""

        df.at[
            idx,
            key
        ] = value

    return str(
        df.at[
            idx,
            "candidate_id"
        ]
    )


def base_values():

    return {
        "verification_date":
            "2026-09-25",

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

        "visual_review_status":
            "not_reviewed",

        "v2_reference_status":
            "candidate",

        "training_eligibility":
            "no",

        "training_eligibility_reason":
            "Batch-2 candidate; satellite and visual QA pending.",

        "v2_review_version":
            "BATCH2_CANDIDATE",
    }


added = []


# ============================================================
# 1. BOGOSO-PRESTEA
# ============================================================

v = base_values()

v.update({
    "site_group":
        "bogoso_prestea_complex_v2",

    "location_name":
        "Bogoso-Prestea Gold Mine Candidate",

    # Converted from published WGS84 UTM Zone 30N:
    # 605750 E, 610055 N.
    "lat":
        5.518421,

    "lng":
        -2.045300,

    "source_type":
        "technical_report_plus_current_operator_corroboration",

    "source_reference":
        "Bogoso-Prestea S-K 1300 Technical Report 2024; "
        "Trafigura/Heath Goldfields 2026 restart documentation",

    "date_start":
        "2026-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.50,

    "evidence_notes":
        "Published technical report provides project location "
        "in WGS84 UTM coordinates. Gold production restarted "
        "in 2026. Candidate coordinate requires Sentinel-2 "
        "surface confirmation.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "technical_report_coordinate_converted_to_wgs84",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "mining",
        "open_pit_mine",
        v
    )
)


# ============================================================
# 2. KONONGO-SOUTHERN CROSS
# ============================================================

v = base_values()

v.update({
    "site_group":
        "konongo_southern_cross_v2",

    "location_name":
        "Konongo-Southern Cross Gold Mine",

    "lat":
        6.62083,

    "lng":
        -1.21667,

    "source_type":
        "mine_locality_registry_plus_published_geology",

    "source_reference":
        "Mindat Konongo-Southern Cross Mine locality; "
        "published Konongo Gold Project geology",

    "date_start":
        "2023-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.30,

    "evidence_notes":
        "Documented historical gold mine. Included specifically "
        "to test persistent or revegetated mining-related "
        "surface signatures rather than current activity.",

    "coordinate_verification_status":
        "published_mine_coordinate",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "mining",
        "revegetated_mining_surface",
        v
    )
)


# ============================================================
# 3. KUBI
# ============================================================

v = base_values()

v.update({
    "site_group":
        "kubi_gold_project_v2",

    "location_name":
        "Kubi Gold Mine Historical Open-Pit Area",

    "lat":
        6.00480,

    "lng":
        -1.72860,

    "source_type":
        "technical_report_plus_mine_locality_registry",

    "source_reference":
        "Asante Gold Kubi project disclosure; "
        "Kubi NI 43-101; Mindat Kubi Gold Mine",

    "date_start":
        "2023-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.35,

    "evidence_notes":
        "Kubi has documented historical gold open pits. "
        "Included as a candidate for persistent/revegetated "
        "gold-mining surface disturbance. Current extraction "
        "status is not assumed.",

    "coordinate_verification_status":
        "published_mine_coordinate",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "mining",
        "revegetated_mining_surface",
        v
    )
)


# ============================================================
# 4. NAMDINI
# ============================================================

v = base_values()

v.update({
    "site_group":
        "namdini_gold_project_v2",

    "location_name":
        "Namdini Gold Project Candidate",

    "lat":
        10.630000,

    "lng":
        -0.660000,

    "source_type":
        "project_engineering_documentation",

    "source_reference":
        "Cardinal Namdini Mining project procurement and "
        "construction documentation",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.60,

    "evidence_notes":
        "Published Namdini project documents identify the "
        "project site at approximately latitude 10.63, "
        "longitude -0.66. Candidate requires satellite QA "
        "to ensure the point lies on project-related surface "
        "disturbance rather than undisturbed concession land.",

    "confidence":
        "medium_high",

    "coordinate_verification_status":
        "published_project_site_coordinate_needs_surface_confirmation",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "mining",
        "other_documented_mining_surface",
        v
    )
)


# ============================================================
# 5. NKROFUL SMALL-SCALE GOLD CONCESSION
# ============================================================

v = base_values()

v.update({
    "site_group":
        "nkroful_small_scale_gold_v2",

    "location_name":
        "Nkroful Small Scale Gold Mining Concession Candidate",

    # Centroid calculated from the four published concession
    # pillar coordinates.
    "lat":
        4.962014,

    "lng":
        -2.331944,

    "source_type":
        "documented_small_scale_gold_concession",

    "source_reference":
        "Nkroful Small Scale Mining Association geochemical "
        "survey report and published concession pillar coordinates",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.25,

    "evidence_notes":
        "Coordinate is the calculated centroid of four published "
        "concession boundary pillars. It is NOT assumed to be "
        "an active disturbed patch until imagery confirms it.",

    "confidence":
        "medium",

    "coordinate_verification_status":
        "concession_centroid_needs_surface_confirmation",

    "source_quality":
        "medium",
})

added.append(
    fill_next(
        "mining",
        "artisanal_surface_disturbance",
        v
    )
)


# ============================================================
# HARD NEGATIVE 1 - YONGWA LIMESTONE QUARRY
# ============================================================

v = base_values()

v.update({
    "site_group":
        "yongwa_limestone_quarry_v2",

    "location_name":
        "Yongwa Limestone Quarry Control",

    "lat":
        6.550000,

    "lng":
        -0.077778,

    "source_type":
        "peer_reviewed_quarry_coordinate",

    "source_reference":
        "Agricultural Science Digest Yongwa Quarry study; "
        "University of Ghana limestone production research",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.30,

    "evidence_notes":
        "Documented limestone quarry. Included as a deliberately "
        "difficult non-gold extractive hard negative.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "published_quarry_coordinate",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "not_mining",
        "non_gold_extractive_surface",
        v
    )
)


# ============================================================
# HARD NEGATIVE 2 - AWASO BAUXITE
# ============================================================

v = base_values()

v.update({
    "site_group":
        "awaso_bauxite_mine_v2",

    "location_name":
        "Awaso Bauxite Mine Control",

    "lat":
        6.223000,

    "lng":
        -2.261900,

    "source_type":
        "peer_reviewed_mine_corroboration_plus_geospatial_coordinate",

    "source_reference":
        "2025 Awaso bauxite environmental study; "
        "public geospatial mine locality",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.35,

    "evidence_notes":
        "Awaso is a documented bauxite mining surface. "
        "Included as a non-gold extractive hard negative. "
        "Exact candidate point still requires imagery review.",

    "coordinate_verification_status":
        "public_coordinate_needs_imagery_confirmation",

    "source_quality":
        "high_entity_medium_coordinate",
})

added.append(
    fill_next(
        "not_mining",
        "non_gold_extractive_surface",
        v
    )
)


# ============================================================
# HARD NEGATIVE 3 - TEMA PORT
# ============================================================

v = base_values()

v.update({
    "site_group":
        "tema_port_industrial_v2",

    "location_name":
        "Tema Port Industrial Control",

    # GPHA navigation information centres the port at
    # approximately 05°37'N, 000°00'.
    "lat":
        5.616667,

    "lng":
        0.000000,

    "source_type":
        "official_port_authority",

    "source_reference":
        "Ghana Ports and Harbours Authority navigation information",

    "date_start":
        "2025-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.40,

    "evidence_notes":
        "Large engineered industrial/port environment included "
        "as a hard negative for bright bare surfaces, paved areas "
        "and industrial infrastructure.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "official_port_centre_coordinate",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "not_mining",
        "urban_industrial",
        v
    )
)


# ============================================================
# HARD NEGATIVE 4 - KPONG IRRIGATION
# ============================================================

v = base_values()

v.update({
    "site_group":
        "kpong_irrigation_scheme_v2",

    "location_name":
        "Kpong Irrigation Scheme Agricultural Control",

    # Centre calculated from the World Bank published bounds:
    # Lat 6°05'37" - 6°02'21"N
    # Lon 0°07'25" - 0°18'05"E
    "lat":
        6.066389,

    "lng":
        0.212500,

    "source_type":
        "world_bank_government_project_bounds",

    "source_reference":
        "World Bank/MoFA Kpong Irrigation Scheme "
        "rehabilitation documentation",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.50,

    "evidence_notes":
        "Candidate is the calculated centre of the published "
        "Kpong Irrigation Scheme bounds. Scheme is predominantly "
        "rice and banana cultivation. Satellite review must confirm "
        "that the selected area is agricultural rather than a "
        "settlement or canal.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "derived_from_official_published_bounds",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "not_mining",
        "agriculture",
        v
    )
)


# ============================================================
# HARD NEGATIVE 5 - BUI DAM / RESERVOIR
# ============================================================

v = base_values()

v.update({
    "site_group":
        "bui_dam_reservoir_v2",

    "location_name":
        "Bui Dam Reservoir Water-Edge Control",

    "lat":
        8.278330,

    "lng":
        -2.235830,

    "source_type":
        "peer_reviewed_hydropower_coordinate",

    "source_reference":
        "Peer-reviewed Bui Dam environmental/health studies",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.45,

    "evidence_notes":
        "Documented Bui Dam coordinate on the Black Volta. "
        "Included as an engineered water-edge hard negative. "
        "Visual review must confirm sufficient water coverage "
        "inside the selected radius.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "peer_reviewed_coordinate",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "not_mining",
        "water",
        v
    )
)


# ============================================================
# VERIFY BATCH
# ============================================================

batch = df[
    df["candidate_id"]
    .astype(str)
    .isin(
        added
    )
].copy()


if len(batch) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-2 candidates, found {len(batch)}."
    )


if (
    batch["site_group"]
    .astype(str)
    .nunique()
    != 10
):
    raise SystemExit(
        "ERROR: Batch-2 site groups are not independent."
    )


counts = (
    batch[
        "proposed_label"
    ]
    .value_counts()
)


if int(
    counts.get(
        "mining",
        0
    )
) != 5:

    raise SystemExit(
        "ERROR: expected 5 mining candidates."
    )


if int(
    counts.get(
        "not_mining",
        0
    )
) != 5:

    raise SystemExit(
        "ERROR: expected 5 not_mining candidates."
    )


if (
    batch["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: candidate prematurely included in V2."
    )


if (
    batch["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: Batch-2 candidate became training eligible."
    )


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    MASTER,
    index=False
)

batch.to_csv(
    BATCH_OUT,
    index=False
)


print()
print("====================================================")
print("TERRAGUARD V2 BATCH 2 POPULATED")
print("====================================================")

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
    ].to_string(
        index=False
    )
)

print()
print("Batch class balance:")

print(
    batch[
        "proposed_label"
    ]
    .value_counts()
    .to_string()
)

print()
print(
    "Independent site groups:",
    batch["site_group"].nunique()
)

print()
print("Expected:")
print("Mining:       5")
print("Not mining:   5")
print("Site groups: 10")

print()
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Ground Truth v1 modified: NO")

print()
print("Batch file:")
print(BATCH_OUT)

print()
print("V2 BATCH 2: PASS")
print()
print(
    "NEXT: run technical Sentinel-2 coordinate QA "
    "before any visual or training decision."
)
