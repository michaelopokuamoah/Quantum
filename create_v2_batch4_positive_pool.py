from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "terraguard_v2_batch4_positive_pool.csv"

if OUT.exists():
    raise SystemExit(
        "ERROR: Batch-4 pool already exists. "
        "Will not overwrite it."
    )


rows = [

    {
        "candidate_id": "B4P001",
        "location_name": "Kyebi-Asikam Mining Candidate",
        "lat": 6.201914,
        "lng": -0.533178,
        "site_group": "kyebi_asikam_mining_v2",
        "source_site_id": "GH-2190",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P002",
        "location_name": "Manso-Fawotrikye Mining Candidate",
        "lat": 6.400000,
        "lng": -1.866700,
        "site_group": "manso_fawotrikye_mining_v2",
        "source_site_id": "GH-2193",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P003",
        "location_name": "Asaaman-Juaso Mining Candidate",
        "lat": 6.383300,
        "lng": -0.383300,
        "site_group": "asaaman_juaso_mining_v2",
        "source_site_id": "GH-2195",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P004",
        "location_name": "Teleku Bokazo Mining Candidate",
        "lat": 4.972200,
        "lng": -2.320300,
        "site_group": "teleku_bokazo_mining_v2",
        "source_site_id": "GH-2196",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P005",
        "location_name": "Amansie Mining and Ore Processing Candidate",
        "lat": 6.716522,
        "lng": -1.622629,
        "site_group": "amansie_mining_processing_v2",
        "source_site_id": "GH-2226",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Mining and Ore Processing",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P006",
        "location_name": "Kadema-Builsa Mining Candidate",
        "lat": 10.583300,
        "lng": -1.233300,
        "site_group": "kadema_builsa_mining_v2",
        "source_site_id": "GH-2244",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P007",
        "location_name": "Ataaso Kotokuom Mining Candidate",
        "lat": 6.600000,
        "lng": -2.116700,
        "site_group": "ataaso_kotokuom_mining_v2",
        "source_site_id": "GH-2249",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P008",
        "location_name": "Dompoase Adansi North Mining Candidate",
        "lat": 6.300000,
        "lng": -1.533300,
        "site_group": "dompoase_adansi_mining_v2",
        "source_site_id": "GH-2293",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Artisanal Mining (hand mining)",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P009",
        "location_name": "Subinso-Tepa Mining and Ore Processing Candidate",
        "lat": 7.000000,
        "lng": -2.166700,
        "site_group": "subinso_tepa_mining_v2",
        "source_site_id": "GH-2467",
        "source_type": "Pure Earth UNIDO TSIP",
        "source_industry": "Mining and Ore Processing",
        "source_quality": "field_registry",
    },

    {
        "candidate_id": "B4P010",
        "location_name": "Gbane Gold Project Surface Facility Candidate",
        "lat": 10.680000,
        "lng": -0.670000,
        "site_group": "gbane_gold_project_v2",
        "source_site_id": "GBANE_GOLD_PROJECT",
        "source_type": "KNUST + mine operator documentation",
        "source_industry": "Gold mining and surface ore processing",
        "source_quality": "source_corroborated_location",
    },
]


df = pd.DataFrame(rows)


# ============================================================
# SCIENTIFIC SAFETY FIELDS
# ============================================================

df["proposed_label"] = "mining"

df["target_definition"] = (
    "gold_mining_related_surface_disturbance_candidate"
)

df["legal_status"] = "not_assessed"

df["legal_status_note"] = (
    "No inference of legal or illegal mining status is made "
    "from Sentinel-2 imagery."
)

df["gold_specific_corroboration_required"] = "yes"

# Gbane already has explicit gold-mine corroboration.
df.loc[
    df["candidate_id"].eq("B4P010"),
    "gold_specific_corroboration_required"
] = "no"

df["satellite_qa_status"] = "pending"

df["visual_review_status"] = "pending"

df["expert_review_status"] = "pending"

df["field_verification_status"] = "pending"

df["training_eligibility"] = "no"

df["include_in_v2"] = "no"

df["master_candidate_id"] = ""

df["date_start"] = "2019-01-01"

df["date_end"] = "2026-09-28"

df["radius_km"] = 0.25


# ============================================================
# CHECKS
# ============================================================

if len(df) != 10:
    raise SystemExit(
        "ERROR: expected 10 Batch-4 candidates."
    )

if df["candidate_id"].duplicated().any():
    raise SystemExit(
        "ERROR: duplicate candidate IDs."
    )

if df["site_group"].duplicated().any():
    raise SystemExit(
        "ERROR: duplicate site groups."
    )

if (
    df["training_eligibility"]
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: candidate became training eligible."
    )

if (
    df["include_in_v2"]
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: candidate entered V2 prematurely."
    )


df.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("TERRAGUARD V2 BATCH 4 POSITIVE POOL CREATED")
print("====================================================")
print()

print(
    df[
        [
            "candidate_id",
            "location_name",
            "lat",
            "lng",
            "source_industry",
            "gold_specific_corroboration_required",
            "training_eligibility",
            "include_in_v2",
        ]
    ].to_string(index=False)
)

print()
print("Candidates:", len(df))
print("Independent site groups:", df["site_group"].nunique())

print()
print("Master V2 modified: NO")
print("Ground Truth v1 modified: NO")
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")

print()
print("Output:")
print(OUT)

print()
print("V2 BATCH 4 POSITIVE POOL: PASS")
