from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

MASTER = ROOT / "terraguard_ground_truth_v2_candidates.csv"

OUT = ROOT / "terraguard_ground_truth_v2_batch3_candidates.csv"

if not MASTER.exists():
    raise SystemExit(
        "ERROR: V2 master candidate file missing."
    )

if OUT.exists():
    raise SystemExit(
        "ERROR: Batch-3 file already exists. "
        "Will not overwrite it."
    )


df = pd.read_csv(MASTER)

if len(df) != 60:
    raise SystemExit(
        f"ERROR: expected 60 master rows, found {len(df)}."
    )


# ============================================================
# NORMALIZE EMPTY STRING COLUMNS
# ============================================================

numeric = {
    "lat",
    "lng",
    "radius_km",
}

for col in df.columns:

    if col not in numeric:
        df[col] = df[col].astype("object")


defaults = {
    "coordinate_verification_status": "pending",
    "source_quality": "pending",
    "visual_review_status": "not_reviewed",
    "visual_review_notes": "",
    "v2_reference_status": "candidate",
    "training_eligibility": "no",
    "training_eligibility_reason": "V2 dataset not frozen",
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

def empty(series):

    return (
        series.isna()
        |
        series.astype(str).str.strip().eq("")
    )


def base():

    return {
        "verification_date":
            "2026-09-25",

        "review_status":
            "source_corroborated_candidate",

        "expert_review_status":
            "pending",

        "field_verification_status":
            "pending",

        "include_in_v2":
            "no",

        "training_eligibility":
            "no",

        "training_eligibility_reason":
            "Batch-3 candidate; satellite and visual QA pending.",

        "visual_review_status":
            "not_reviewed",

        "v2_reference_status":
            "candidate",

        "v2_review_version":
            "BATCH3_CANDIDATE",
    }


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
        empty(
            df["location_name"]
        )
    )

    indexes = df.index[
        mask
    ].tolist()

    if not indexes:

        raise RuntimeError(
            f"No empty slot available: {label} / {category}"
        )

    idx = indexes[0]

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


added = []


# ============================================================
# POSITIVE 1
# AJAMESU - FIELD GPS DOCUMENTED ABANDONED GALAMSEY
#
# Source GPS:
# 6°32'24.5"N
# 1°39'39.6"W
#
# Decimal:
# 6.5401389, -1.6610000
# ============================================================

v = base()

v.update({
    "site_group":
        "ajamesu_abandoned_galamsey_v2",

    "location_name":
        "Ajamesu Abandoned Galamsey Site",

    "lat":
        6.540139,

    "lng":
        -1.661000,

    "source_type":
        "peer_reviewed_field_gps",

    "source_reference":
        "Peer-reviewed study of abandoned naturally "
        "revegetated galamsey site near Ajamesu",

    "date_start":
        "2023-01-01",

    "date_end":
        "2025-12-31",

    "radius_km":
        0.15,

    "evidence_notes":
        "Peer-reviewed field study reports exact GPS position "
        "for an abandoned gold-mining site with unreclaimed "
        "pits and subsequent natural revegetation.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "peer_reviewed_field_gps",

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
# POSITIVE 2
# AKIM WENCHI ABANDONED GALAMSEY
# ============================================================

v = base()

v.update({
    "site_group":
        "akim_wenchi_abandoned_galamsey_v2",

    "location_name":
        "Akim Wenchi Abandoned Galamsey Site",

    "lat":
        5.991389,

    "lng":
        -0.902500,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana Toxic Sites "
        "Identification Program",

    "date_start":
        "2018-01-01",

    "date_end":
        "2021-12-31",

    "radius_km":
        0.20,

    "evidence_notes":
        "Pure Earth/UNIDO inventory identifies this coordinate "
        "as an abandoned galamsey/mining and ore processing site. "
        "Satellite confirmation is required before V2 promotion.",

    "confidence":
        "medium_high",

    "coordinate_verification_status":
        "field_registry_coordinate_needs_imagery_confirmation",

    "source_quality":
        "high_source_medium_coordinate_precision",
})

added.append(
    fill_next(
        "mining",
        "revegetated_mining_surface",
        v
    )
)


# ============================================================
# POSITIVE 3
# FUMBISI / BUILSA
# ============================================================

v = base()

v.update({
    "site_group":
        "fumbisi_builsa_artisanal_v2",

    "location_name":
        "Fumbisi Builsa Artisanal Mining Site",

    "lat":
        10.433300,

    "lng":
        -1.333300,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana Toxic Sites "
        "Identification Program GH-2243",

    "date_start":
        "2018-01-01",

    "date_end":
        "2021-12-31",

    "radius_km":
        0.25,

    "evidence_notes":
        "Field registry identifies artisanal mining at this "
        "northern Ghana location. Useful for geographic "
        "diversity of visible surface mining disturbance.",

    "confidence":
        "medium",

    "coordinate_verification_status":
        "field_registry_coordinate_needs_imagery_confirmation",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "mining",
        "artisanal_surface_disturbance",
        v
    )
)


# ============================================================
# POSITIVE 4
# NANGODI - UPPER EAST
# ============================================================

v = base()

v.update({
    "site_group":
        "nangodi_artisanal_v2",

    "location_name":
        "Nangodi Artisanal Mining Site",

    "lat":
        10.857800,

    "lng":
        -0.671100,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana Toxic Sites "
        "Identification Program GH-2311",

    "date_start":
        "2018-01-01",

    "date_end":
        "2021-12-31",

    "radius_km":
        0.25,

    "evidence_notes":
        "Documented artisanal mining site in Upper East Ghana. "
        "Included to test mining-related surface disturbance "
        "outside the southern forest-zone mining belt.",

    "confidence":
        "medium_high",

    "coordinate_verification_status":
        "field_registry_coordinate_needs_imagery_confirmation",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "mining",
        "artisanal_surface_disturbance",
        v
    )
)


# ============================================================
# POSITIVE 5
# BOLE-KUI
# ============================================================

v = base()

v.update({
    "site_group":
        "bole_kui_artisanal_v2",

    "location_name":
        "Bole-Kui Artisanal Mining Site",

    "lat":
        9.033300,

    "lng":
        -2.483300,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana Toxic Sites "
        "Identification Program GH-2318",

    "date_start":
        "2018-01-01",

    "date_end":
        "2021-12-31",

    "radius_km":
        0.25,

    "evidence_notes":
        "Documented artisanal mining location in the "
        "Bole-Bamboi area. Candidate strengthens Savannah/"
        "northern geographic representation.",

    "confidence":
        "medium",

    "coordinate_verification_status":
        "field_registry_coordinate_needs_imagery_confirmation",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "mining",
        "artisanal_surface_disturbance",
        v
    )
)


# ============================================================
# POSITIVE 6
# NOYEM / BIRIM NORTH
# ============================================================

v = base()

v.update({
    "site_group":
        "noyem_birim_artisanal_v2",

    "location_name":
        "Noyem Birim North Abandoned Artisanal Mining Site",

    "lat":
        6.448755,

    "lng":
        -0.933230,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana Toxic Sites "
        "Identification Program GH-2427",

    "date_start":
        "2018-01-01",

    "date_end":
        "2021-12-31",

    "radius_km":
        0.20,

    "evidence_notes":
        "Inventory identifies an abandoned artisanal mining "
        "site at this Birim North coordinate. Candidate requires "
        "satellite confirmation of persistent surface disturbance.",

    "confidence":
        "medium_high",

    "coordinate_verification_status":
        "field_registry_coordinate_needs_imagery_confirmation",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "mining",
        "artisanal_surface_disturbance",
        v
    )
)


# ============================================================
# HARD NEGATIVE 1
# NUNGUA SCRAP YARD
# ============================================================

v = base()

v.update({
    "site_group":
        "nungua_scrap_yard_v2",

    "location_name":
        "Nungua Scrap Yard Industrial Control",

    "lat":
        5.592756,

    "lng":
        -0.091119,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana TSIP GH-3555",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.20,

    "evidence_notes":
        "Industrial scrap-yard surface included as a difficult "
        "non-mining control for disturbed/bare urban surfaces.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "field_registry_coordinate",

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
# HARD NEGATIVE 2
# OLD ABOABO DUMP, KUMASI
# ============================================================

v = base()

v.update({
    "site_group":
        "old_aboabo_dump_v2",

    "location_name":
        "Old Aboabo Municipal Dump Control",

    "lat":
        6.683300,

    "lng":
        -1.616700,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana TSIP GH-2650",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.20,

    "evidence_notes":
        "Municipal dump/industrial disturbance included as a "
        "hard negative because exposed heterogeneous surfaces "
        "may resemble mining disturbance spectrally.",

    "confidence":
        "medium_high",

    "coordinate_verification_status":
        "field_registry_coordinate",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "not_mining",
        "urban_industrial",
        v
    )
)


# ============================================================
# HARD NEGATIVE 3
# MADINA MECHANIC / TRANSPORT SURFACE
# ============================================================

v = base()

v.update({
    "site_group":
        "madina_mechanic_transport_v2",

    "location_name":
        "Madina Mechanic and Transport Surface Control",

    "lat":
        5.676640,

    "lng":
        -0.153620,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana TSIP GH-3564",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.15,

    "evidence_notes":
        "Transport/mechanic-yard environment included as a "
        "hard negative for exposed road, soil and engineered "
        "surface disturbance.",

    "confidence":
        "high",

    "coordinate_verification_status":
        "field_registry_coordinate",

    "source_quality":
        "high",
})

added.append(
    fill_next(
        "not_mining",
        "road_exposed_surface",
        v
    )
)


# ============================================================
# HARD NEGATIVE 4
# VEA IRRIGATION
# ============================================================

v = base()

v.update({
    "site_group":
        "vea_irrigation_v2",

    "location_name":
        "Vea Irrigation Agricultural Control",

    "lat":
        10.866700,

    "lng":
        -0.850000,

    "source_type":
        "pure_earth_unido_field_registry",

    "source_reference":
        "Pure Earth / UNIDO Ghana TSIP GH-2577",

    "date_start":
        "2024-01-01",

    "date_end":
        "2026-09-25",

    "radius_km":
        0.30,

    "evidence_notes":
        "Irrigation-project environment included as a northern "
        "agricultural hard negative. Satellite imagery must "
        "confirm the point represents agricultural land.",

    "confidence":
        "medium_high",

    "coordinate_verification_status":
        "field_registry_coordinate_needs_imagery_confirmation",

    "source_quality":
        "medium_high",
})

added.append(
    fill_next(
        "not_mining",
        "agriculture",
        v
    )
)


# ============================================================
# VERIFY
# ============================================================

batch = df[
    df["candidate_id"]
    .astype(str)
    .isin(added)
].copy()


if len(batch) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-3 rows, found {len(batch)}."
    )


mining = int(
    (
        batch["proposed_label"]
        ==
        "mining"
    ).sum()
)

not_mining = int(
    (
        batch["proposed_label"]
        ==
        "not_mining"
    ).sum()
)


if mining != 6:
    raise SystemExit(
        f"ERROR: expected 6 mining candidates, found {mining}."
    )

if not_mining != 4:
    raise SystemExit(
        f"ERROR: expected 4 controls, found {not_mining}."
    )


if (
    batch["site_group"]
    .astype(str)
    .nunique()
    != 10
):

    raise SystemExit(
        "ERROR: duplicate Batch-3 site group."
    )


if (
    batch["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: candidate prematurely included."
    )


if (
    batch["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: candidate became training eligible."
    )


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    MASTER,
    index=False
)

batch.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("TERRAGUARD V2 BATCH 3 POPULATED")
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
print("Class counts:")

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
print("Mining:       6")
print("Not mining:   4")
print("Site groups: 10")

print()
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Ground Truth v1 modified: NO")

print()
print("Batch file:")
print(OUT)

print()
print("V2 BATCH 3: PASS")
