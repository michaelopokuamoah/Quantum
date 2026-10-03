from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent

BATCHES_1_TO_3 = ROOT / "terraguard_v2_batches1_3_progress.csv"
BATCH_4 = ROOT / "terraguard_v2_batch4_visual_review_FINAL.csv"

KEY_OUT = ROOT / "terraguard_v2_expert_blind_key_INTERNAL.csv"
R1_OUT = ROOT / "terraguard_v2_expert_reviewer_1_BLINDED.csv"
R2_OUT = ROOT / "terraguard_v2_expert_reviewer_2_BLINDED.csv"
MANIFEST_OUT = ROOT / "terraguard_v2_expert_review_manifest.json"
README_OUT = ROOT / "TERRAGUARD_V2_EXPERT_REVIEW_INSTRUCTIONS.txt"

EXPECTED_BATCH_13_PASSES = 21
EXPECTED_BATCH_4_PASSES = 7
EXPECTED_TOTAL = 28


def require_file(path):
    if not path.exists():
        raise SystemExit(f"ERROR: missing input file: {path.name}")


def clean_text(series):
    return series.fillna("").astype(str).str.strip()


def common_frame(df, batch_name):
    out = pd.DataFrame()
    out["candidate_id"] = clean_text(df["candidate_id"])
    out["batch"] = batch_name
    out["site_group"] = clean_text(df["site_group"])
    out["location_name"] = clean_text(df["location_name"])
    out["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    out["lng"] = pd.to_numeric(df["lng"], errors="coerce")

    for col in [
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
        "manual_visual_status",
        "manual_visual_notes",
        "visual_review_status",
    ]:
        out[col] = clean_text(df[col]) if col in df.columns else ""

    # Visual review is a screening step only. It does not make a row trainable.
    out["training_eligibility"] = "no"
    out["include_in_v2"] = "no"
    return out


for source in [BATCHES_1_TO_3, BATCH_4]:
    require_file(source)

b13_raw = pd.read_csv(BATCHES_1_TO_3)
b4_raw = pd.read_csv(BATCH_4)

required_b13 = {
    "candidate_id",
    "site_group",
    "location_name",
    "lat",
    "lng",
    "visual_review_status",
}
required_b4 = {
    "candidate_id",
    "site_group",
    "location_name",
    "lat",
    "lng",
    "manual_visual_status",
}

if not required_b13.issubset(b13_raw.columns):
    missing = sorted(required_b13 - set(b13_raw.columns))
    raise SystemExit("ERROR: Batch 1-3 columns missing: " + ", ".join(missing))

if not required_b4.issubset(b4_raw.columns):
    missing = sorted(required_b4 - set(b4_raw.columns))
    raise SystemExit("ERROR: Batch 4 columns missing: " + ", ".join(missing))

b13_pass = b13_raw[
    clean_text(b13_raw["visual_review_status"]).str.upper().eq("VISUAL_PASS")
].copy()
b4_pass = b4_raw[
    clean_text(b4_raw["manual_visual_status"]).str.upper().eq("VISUAL_PASS")
].copy()

if len(b13_pass) != EXPECTED_BATCH_13_PASSES:
    raise SystemExit(
        f"ERROR: expected {EXPECTED_BATCH_13_PASSES} Batch 1-3 passes, "
        f"found {len(b13_pass)}."
    )

if len(b4_pass) != EXPECTED_BATCH_4_PASSES:
    raise SystemExit(
        f"ERROR: expected {EXPECTED_BATCH_4_PASSES} Batch 4 passes, "
        f"found {len(b4_pass)}."
    )

work = pd.concat(
    [
        common_frame(b13_pass, "BATCHES_1_TO_3"),
        common_frame(b4_pass, "BATCH_4"),
    ],
    ignore_index=True,
)

if len(work) != EXPECTED_TOTAL:
    raise SystemExit(f"ERROR: expected {EXPECTED_TOTAL} review rows, found {len(work)}.")

if work["candidate_id"].eq("").any() or work["candidate_id"].duplicated().any():
    raise SystemExit("ERROR: candidate IDs are blank or duplicated.")

if work["site_group"].eq("").any() or work["site_group"].duplicated().any():
    raise SystemExit("ERROR: site groups are blank or duplicated.")

if work[["lat", "lng"]].isna().any().any():
    raise SystemExit("ERROR: invalid reviewer coordinates detected.")

if not work["lat"].between(-90, 90).all() or not work["lng"].between(-180, 180).all():
    raise SystemExit("ERROR: reviewer coordinates are out of range.")

work = work.sort_values("candidate_id").reset_index(drop=True)
work["review_site_id"] = [f"TGV2-{i:03d}" for i in range(1, len(work) + 1)]


# Internal key: never distribute this file to reviewers.
key_columns = [
    "review_site_id",
    "candidate_id",
    "batch",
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
    "visual_review_status",
    "manual_visual_status",
    "manual_visual_notes",
    "training_eligibility",
    "include_in_v2",
]
work[key_columns].to_csv(KEY_OUT, index=False)


def reviewer_sheet(data, reviewer_number, seed):
    out = pd.DataFrame()
    out["review_site_id"] = data["review_site_id"]
    out["latitude"] = data["lat"]
    out["longitude"] = data["lng"]
    out["review_radius_km"] = data["radius_km"]
    out["reference_period_start"] = data["date_start"]
    out["reference_period_end"] = data["date_end"]
    out["reviewer_name"] = ""
    out["imagery_source"] = ""
    out["imagery_acquisition_date"] = ""
    out["imagery_reference_or_screenshot"] = ""
    out["interpreted_label"] = ""
    out["confidence"] = ""
    out["visible_land_cover"] = ""
    out["visual_evidence"] = ""
    out["review_notes"] = ""
    out["review_date"] = ""
    out["reviewer_number"] = reviewer_number
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


r1 = reviewer_sheet(work, 1, 135)
r2 = reviewer_sheet(work, 2, 273)

# Leakage/blinding guard: these columns must never enter reviewer files.
forbidden = {
    "candidate_id",
    "site_group",
    "location_name",
    "proposed_label",
    "site_category",
    "source_reference",
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
    "training_eligibility",
    "include_in_v2",
}

for reviewer_name, sheet in [("reviewer 1", r1), ("reviewer 2", r2)]:
    leaked = sorted(forbidden.intersection(sheet.columns))
    if leaked:
        raise SystemExit(f"ERROR: {reviewer_name} sheet leaked columns: {leaked}")
    if set(sheet["review_site_id"]) != set(work["review_site_id"]):
        raise SystemExit(f"ERROR: {reviewer_name} sheet has an ID mismatch.")

r1.to_csv(R1_OUT, index=False)
r2.to_csv(R2_OUT, index=False)

manifest = {
    "stage": "TERRAGUARD_GROUND_TRUTH_V2_BLINDED_EXPERT_REVIEW",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "records": int(len(work)),
    "batch_1_to_3_visual_pass": int(len(b13_pass)),
    "batch_4_visual_pass": int(len(b4_pass)),
    "reviewers": 2,
    "allowed_labels": ["mining", "not_mining", "uncertain"],
    "allowed_confidence": ["high", "medium", "low"],
    "training_eligibility_before_expert_agreement": "NO_FOR_ALL",
    "ground_truth_v1_modified": False,
    "locked_test_loaded": False,
}
MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

README_OUT.write_text(
    "\n".join(
        [
            "TERRAGUARD GROUND TRUTH V2 - BLINDED EXPERT REVIEW",
            "=" * 58,
            "",
            "Give each expert only their BLINDED CSV file.",
            "Never give reviewers the INTERNAL key.",
            "Reviewers must work independently.",
            "",
            "Allowed interpreted_label values:",
            "mining | not_mining | uncertain",
            "",
            "Allowed confidence values:",
            "high | medium | low",
            "",
            "Each completed row must include imagery source, acquisition date,",
            "visible land cover, visual evidence, notes and review date.",
            "",
            "Visual screening alone does not make any record training-eligible.",
            "Ground Truth v1 and its locked test set are not used or modified.",
        ]
    ),
    encoding="utf-8",
)

print("TERRAGUARD V2 BLINDED EXPERT REVIEW PACK: PASS")
print(f"Review records: {len(work)}")
print(f"Batch 1-3 visual passes: {len(b13_pass)}")
print(f"Batch 4 visual passes: {len(b4_pass)}")
print("Training-eligible before expert agreement: 0")
print("Locked test loaded: NO")
print("Reviewer 1:", R1_OUT)
print("Reviewer 2:", R2_OUT)
print("Internal key:", KEY_OUT)

