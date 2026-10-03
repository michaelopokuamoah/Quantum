from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "terraguard_ground_truth_v2_candidates.csv"

if OUT.exists():
    raise SystemExit(
        "ERROR: v2 candidate file already exists. "
        "It will not be overwritten."
    )

columns = [
    "candidate_id",
    "site_group",
    "location_name",
    "lat",
    "lng",
    "proposed_label",
    "site_category",
    "source_type",
    "source_reference",
    "verification_date",
    "date_start",
    "date_end",
    "radius_km",
    "evidence_notes",
    "confidence",
    "review_status",
    "expert_review_status",
    "field_verification_status",
    "include_in_v2",
]

categories = [
    # -------------------------
    # MINING
    # -------------------------
    ("mining", "open_pit_mine", 8),
    ("mining", "tailings_storage", 5),
    ("mining", "processing_mine_surface", 4),
    ("mining", "artisanal_surface_disturbance", 5),
    ("mining", "revegetated_mining_surface", 4),
    ("mining", "other_documented_mining_surface", 4),

    # -------------------------
    # HARD NEGATIVES
    # -------------------------
    ("not_mining", "airport", 4),
    ("not_mining", "forest", 4),
    ("not_mining", "water", 4),
    ("not_mining", "agriculture", 4),
    ("not_mining", "construction_bare_soil", 4),
    ("not_mining", "urban_industrial", 4),
    ("not_mining", "road_exposed_surface", 3),
    ("not_mining", "quarry_non_gold_mining", 3),
]

rows = []

counter = 1

for label, category, count in categories:

    for i in range(1, count + 1):

        rows.append({
            "candidate_id":
                f"V2C{counter:03d}",

            "site_group":
                "",

            "location_name":
                "",

            "lat":
                "",

            "lng":
                "",

            "proposed_label":
                label,

            "site_category":
                category,

            "source_type":
                "",

            "source_reference":
                "",

            "verification_date":
                "",

            "date_start":
                "",

            "date_end":
                "",

            "radius_km":
                "",

            "evidence_notes":
                "",

            "confidence":
                "",

            "review_status":
                "candidate",

            "expert_review_status":
                "pending",

            "field_verification_status":
                "pending",

            "include_in_v2":
                "no",
        })

        counter += 1


df = pd.DataFrame(
    rows,
    columns=columns
)

df.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("GROUND TRUTH V2 CANDIDATE TEMPLATE CREATED")
print("====================================================")

print()
print("Candidate rows:", len(df))

print()
print("By proposed label:")
print(
    df["proposed_label"]
    .value_counts()
    .to_string()
)

print()
print("By category:")
print(
    df.groupby(
        [
            "proposed_label",
            "site_category"
        ]
    )
    .size()
    .to_string()
)

print()
print("Output:")
print(OUT)

print()
print(
    "IMPORTANT: These are collection slots only."
)

print(
    "No row becomes ground truth until coordinates, "
    "source evidence and verification information are supplied."
)

print()
print(
    "TerraGuard Ground Truth v1 remains frozen."
)
