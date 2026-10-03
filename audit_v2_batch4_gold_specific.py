from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

INPUT = ROOT / "terraguard_v2_batch4_visual_review_FINAL.csv"
OUT = ROOT / "terraguard_v2_batch4_gold_corroboration_audit.csv"

if not INPUT.exists():
    raise SystemExit(
        "ERROR: Batch-4 final visual-review file missing."
    )

df = pd.read_csv(INPUT)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-4 records, found {len(df)}."
    )


gold = {

    "B4P001": (
        "DIRECT_GOLD_CORROBORATED",
        "Peer-reviewed and historical sources identify Asikam "
        "as a gold-mining community and document gold-ore/"
        "alluvial-gold activity."
    ),

    "B4P002": (
        "CONTEXTUAL_ONLY",
        "Fawotrikye lies within a documented gold-mining district, "
        "but direct gold-specific evidence for this exact candidate "
        "site has not yet been established."
    ),

    "B4P003": (
        "INSUFFICIENT_SITE_SPECIFIC_GOLD",
        "Current evidence establishes a mining-site candidate but "
        "does not independently establish gold at the exact site."
    ),

    "B4P004": (
        "DIRECT_GOLD_CORROBORATED",
        "Ghana Minerals Commission records identify Teleku Bokazo "
        "as an operating/leased gold-mining location."
    ),

    "B4P005": (
        "CONTEXTUAL_ONLY",
        "Gold mining is extensively documented in the broader "
        "Amansie area, but site-specific gold corroboration for "
        "this exact TSIP coordinate remains insufficient."
    ),

    "B4P006": (
        "DIRECT_GOLD_CORROBORATED",
        "Government and mining-community sources explicitly "
        "document gold deposits and mining activity at Kadema."
    ),

    "B4P007": (
        "DIRECT_GOLD_CORROBORATED",
        "Independent reports document small-scale gold mining, "
        "gold nuggets and gold prospecting at Kotokuom."
    ),

    "B4P008": (
        "INSUFFICIENT_SITE_SPECIFIC_GOLD",
        "No sufficiently strong independent site-specific "
        "gold corroboration established."
    ),

    "B4P009": (
        "INSUFFICIENT_SITE_SPECIFIC_GOLD",
        "TSIP identifies Subinso-Tepa as mining and ore processing, "
        "but available independent evidence does not safely establish "
        "gold for this exact site."
    ),

    "B4P010": (
        "DIRECT_GOLD_CORROBORATED",
        "Operator documentation identifies the Gbane Gold Project "
        "as a producing gold mine with surface ore-processing "
        "infrastructure and a Ghanaian gold-mining lease."
    ),
}


df["gold_corroboration_status"] = ""
df["gold_corroboration_notes"] = ""
df["provisional_reference_ready"] = "no"

for idx, row in df.iterrows():

    cid = str(row["candidate_id"])

    if cid not in gold:
        raise SystemExit(
            f"ERROR: gold audit missing for {cid}"
        )

    status, notes = gold[cid]

    df.at[idx, "gold_corroboration_status"] = status
    df.at[idx, "gold_corroboration_notes"] = notes

    visual = str(
        row["manual_visual_status"]
    )

    if (
        visual == "VISUAL_PASS"
        and
        status == "DIRECT_GOLD_CORROBORATED"
    ):
        df.at[
            idx,
            "provisional_reference_ready"
        ] = "yes"


# Still NOT trainable.
df["training_eligibility"] = "no"
df["include_in_v2"] = "no"


ready = df[
    df["provisional_reference_ready"]
    .astype(str)
    .str.lower()
    .eq("yes")
]


expected = {
    "B4P001",
    "B4P006",
    "B4P007",
    "B4P010",
}

actual = set(
    ready["candidate_id"]
    .astype(str)
)


if actual != expected:

    raise SystemExit(
        "ERROR: unexpected provisional-ready set: "
        + str(sorted(actual))
    )


df.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("BATCH 4 GOLD-SPECIFIC CORROBORATION AUDIT")
print("====================================================")
print()

print(
    df[
        [
            "candidate_id",
            "location_name",
            "manual_visual_status",
            "gold_corroboration_status",
            "provisional_reference_ready",
            "training_eligibility",
            "include_in_v2",
        ]
    ].to_string(index=False)
)

print()
print("READY FOR PROVISIONAL V2 REFERENCE:")
print(
    ready[
        [
            "candidate_id",
            "location_name",
        ]
    ].to_string(index=False)
)

print()
print("Expected ready records: 4")
print("B4P001")
print("B4P006")
print("B4P007")
print("B4P010")

print()
print("Master V2 modified: NO")
print("Ground Truth v1 modified: NO")
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Legality inferred from satellite: NO")

print()
print("Output:")
print(OUT)

print()
print("V2 BATCH 4 GOLD AUDIT: PASS")
