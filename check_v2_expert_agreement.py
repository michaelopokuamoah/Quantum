from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent

R1 = ROOT / "terraguard_v2_expert_reviewer_1_BLINDED.csv"
R2 = ROOT / "terraguard_v2_expert_reviewer_2_BLINDED.csv"
KEY = ROOT / "terraguard_v2_expert_blind_key_INTERNAL.csv"

OUT = ROOT / "terraguard_v2_expert_consensus_results.csv"
DISAGREEMENT_OUT = ROOT / "terraguard_v2_expert_adjudication_queue.csv"

ALLOWED_LABELS = {"mining", "not_mining", "uncertain"}
ALLOWED_CONFIDENCE = {"high", "medium", "low"}


def clean(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def require_columns(df, columns, name):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise SystemExit(f"ERROR: {name} missing columns: {', '.join(missing)}")


for path in [R1, R2, KEY]:
    if not path.exists():
        raise SystemExit(f"ERROR: missing file: {path.name}")

r1 = pd.read_csv(R1)
r2 = pd.read_csv(R2)
key = pd.read_csv(KEY)

review_columns = [
    "review_site_id",
    "reviewer_name",
    "imagery_source",
    "imagery_acquisition_date",
    "imagery_reference_or_screenshot",
    "interpreted_label",
    "confidence",
    "visible_land_cover",
    "visual_evidence",
    "review_notes",
    "review_date",
]

require_columns(r1, review_columns, "Reviewer 1")
require_columns(r2, review_columns, "Reviewer 2")
require_columns(key, ["review_site_id", "candidate_id", "proposed_label"], "Internal key")

for name, frame in [("Reviewer 1", r1), ("Reviewer 2", r2), ("Internal key", key)]:
    if frame["review_site_id"].duplicated().any():
        raise SystemExit(f"ERROR: duplicate review_site_id in {name}.")

expected_ids = set(key["review_site_id"].astype(str))
if set(r1["review_site_id"].astype(str)) != expected_ids:
    raise SystemExit("ERROR: Reviewer 1 IDs do not match the internal key.")
if set(r2["review_site_id"].astype(str)) != expected_ids:
    raise SystemExit("ERROR: Reviewer 2 IDs do not match the internal key.")


def prefixed(frame, prefix):
    selected = frame[review_columns].copy()
    return selected.rename(
        columns={
            column: f"{prefix}_{column}"
            for column in review_columns
            if column != "review_site_id"
        }
    )


merged = (
    key.merge(prefixed(r1, "r1"), on="review_site_id", how="left")
    .merge(prefixed(r2, "r2"), on="review_site_id", how="left")
)

statuses = []
agreements = []
final_labels = []
adjudication = []
training_eligibility = []

for _, row in merged.iterrows():
    l1 = clean(row["r1_interpreted_label"])
    l2 = clean(row["r2_interpreted_label"])
    c1 = clean(row["r1_confidence"])
    c2 = clean(row["r2_confidence"])

    if not l1 and not l2:
        status, agreement, final_label, adjudicate = (
            "NOT_REVIEWED",
            "PENDING",
            "",
            "NO",
        )
    elif not l1 or not l2:
        status, agreement, final_label, adjudicate = (
            "INCOMPLETE_REVIEW",
            "PENDING",
            "",
            "NO",
        )
    elif l1 not in ALLOWED_LABELS or l2 not in ALLOWED_LABELS:
        status, agreement, final_label, adjudicate = (
            "INVALID_LABEL",
            "INVALID",
            "",
            "YES",
        )
    elif l1 == "uncertain" or l2 == "uncertain":
        status, agreement, final_label, adjudicate = (
            "UNCERTAIN",
            "UNCERTAIN",
            "",
            "YES",
        )
    elif l1 != l2:
        status, agreement, final_label, adjudicate = (
            "DISAGREEMENT",
            "DISAGREEMENT",
            "",
            "YES",
        )
    elif c1 not in ALLOWED_CONFIDENCE or c2 not in ALLOWED_CONFIDENCE:
        status, agreement, final_label, adjudicate = (
            "AGREEMENT_CONFIDENCE_INCOMPLETE",
            "AGREEMENT",
            l1,
            "YES",
        )
    else:
        status, agreement, final_label, adjudicate = (
            "EXPERT_VALIDATED",
            "AGREEMENT",
            l1,
            "NO",
        )

    # Agreement is necessary but not sufficient. Promotion into V2 requires
    # an explicit later release step and any required field/GPS verification.
    eligible = "NO_PENDING_V2_RELEASE"
    if status != "EXPERT_VALIDATED":
        eligible = "NO"

    statuses.append(status)
    agreements.append(agreement)
    final_labels.append(final_label)
    adjudication.append(adjudicate)
    training_eligibility.append(eligible)

merged["reviewer_agreement"] = agreements
merged["expert_validation_status"] = statuses
merged["final_expert_label"] = final_labels
merged["adjudication_required"] = adjudication
merged["training_eligibility_after_review"] = training_eligibility
merged["locked_test_used"] = "NO"

merged.to_csv(OUT, index=False)

queue = merged[
    merged["expert_validation_status"].isin(
        [
            "INVALID_LABEL",
            "UNCERTAIN",
            "DISAGREEMENT",
            "AGREEMENT_CONFIDENCE_INCOMPLETE",
        ]
    )
].copy()
queue.to_csv(DISAGREEMENT_OUT, index=False)

print("TERRAGUARD V2 EXPERT AGREEMENT CHECK: PASS")
print("Records:", len(merged))
print("Status counts:")
print(merged["expert_validation_status"].value_counts().to_string())
print("Adjudication queue:", len(queue))
print("Immediately training-eligible: 0")
print("Locked test used: NO")
print("Consensus output:", OUT)
print("Adjudication output:", DISAGREEMENT_OUT)

