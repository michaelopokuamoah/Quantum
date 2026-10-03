from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

R1 = ROOT / "terraguard_expert_reviewer_1_BLINDED.csv"
R2 = ROOT / "terraguard_expert_reviewer_2_BLINDED.csv"
KEY = ROOT / "terraguard_expert_blind_key_INTERNAL.csv"

OUT = ROOT / "terraguard_expert_consensus_results.csv"
DISAGREE = ROOT / "terraguard_expert_disagreement_queue.csv"

for p in [R1, R2, KEY]:
    if not p.exists():
        raise SystemExit(
            f"ERROR: Missing file: {p.name}"
        )

r1 = pd.read_csv(R1)
r2 = pd.read_csv(R2)
key = pd.read_csv(KEY)

allowed_labels = {
    "mining",
    "not_mining",
    "uncertain",
}

allowed_confidence = {
    "high",
    "medium",
    "low",
}


def clean(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def prepare(df, prefix):

    keep = [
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

    x = df[keep].copy()

    x = x.rename(
        columns={
            c: f"{prefix}_{c}"
            for c in keep
            if c != "review_site_id"
        }
    )

    return x


a = prepare(r1, "r1")
b = prepare(r2, "r2")

merged = (
    key
    .merge(
        a,
        on="review_site_id",
        how="left"
    )
    .merge(
        b,
        on="review_site_id",
        how="left"
    )
)


statuses = []
agreements = []
final_labels = []
adjudication = []
training_status = []


for _, row in merged.iterrows():

    l1 = clean(
        row.get("r1_interpreted_label")
    )

    l2 = clean(
        row.get("r2_interpreted_label")
    )

    c1 = clean(
        row.get("r1_confidence")
    )

    c2 = clean(
        row.get("r2_confidence")
    )


    # --------------------------------------------
    # Not reviewed
    # --------------------------------------------

    if not l1 and not l2:

        status = "NOT_REVIEWED"
        agreement = "PENDING"
        final_label = ""
        adjudicate = "NO"


    # --------------------------------------------
    # Only one completed
    # --------------------------------------------

    elif not l1 or not l2:

        status = "INCOMPLETE_REVIEW"
        agreement = "PENDING"
        final_label = ""
        adjudicate = "NO"


    # --------------------------------------------
    # Invalid labels
    # --------------------------------------------

    elif (
        l1 not in allowed_labels
        or l2 not in allowed_labels
    ):

        status = "INVALID_LABEL"
        agreement = "INVALID"
        final_label = ""
        adjudicate = "YES"


    # --------------------------------------------
    # Uncertain
    # --------------------------------------------

    elif (
        l1 == "uncertain"
        or l2 == "uncertain"
    ):

        status = "UNCERTAIN"
        agreement = "UNCERTAIN"
        final_label = ""
        adjudicate = "YES"


    # --------------------------------------------
    # Agreement
    # --------------------------------------------

    elif l1 == l2:

        status = "EXPERT_VALIDATED"
        agreement = "AGREEMENT"
        final_label = l1
        adjudicate = "NO"


    # --------------------------------------------
    # Disagreement
    # --------------------------------------------

    else:

        status = "DISAGREEMENT"
        agreement = "DISAGREEMENT"
        final_label = ""
        adjudicate = "YES"


    # --------------------------------------------
    # Confidence validation
    # --------------------------------------------

    confidence_problem = False

    if l1 and c1 not in allowed_confidence:
        confidence_problem = True

    if l2 and c2 not in allowed_confidence:
        confidence_problem = True

    if (
        confidence_problem
        and status == "EXPERT_VALIDATED"
    ):
        status = "EXPERT_VALIDATED_CONFIDENCE_REVIEW"


    # --------------------------------------------
    # Preserve leakage-safe split
    # --------------------------------------------

    split = clean(
        row.get("split")
    )

    if status.startswith("EXPERT_VALIDATED"):

        if split == "train":
            train_use = "YES"

        elif split == "validation":
            train_use = "NO_RESERVED_VALIDATION"

        elif split == "test":
            train_use = "NO_LOCKED_TEST"

        else:
            train_use = "NO_SPLIT_REVIEW"

    else:
        train_use = "NO"


    statuses.append(status)
    agreements.append(agreement)
    final_labels.append(final_label)
    adjudication.append(adjudicate)
    training_status.append(train_use)


merged["reviewer_agreement"] = agreements

merged["expert_validation_status"] = statuses

merged["adjudication_required"] = adjudication

merged["final_expert_label"] = final_labels

merged["training_eligibility"] = training_status


# ====================================================
# SAVE
# ====================================================

merged.to_csv(
    OUT,
    index=False
)

queue = merged[
    merged["adjudication_required"]
    == "YES"
].copy()

queue.to_csv(
    DISAGREE,
    index=False
)


# ====================================================
# SUMMARY
# ====================================================

print()
print("====================================================")
print("TERRAGUARD EXPERT AGREEMENT CHECK")
print("====================================================")
print()

print(
    merged[
        "expert_validation_status"
    ]
    .value_counts(
        dropna=False
    )
    .to_string()
)

print()

validated = merged[
    merged[
        "expert_validation_status"
    ]
    .str.startswith(
        "EXPERT_VALIDATED",
        na=False
    )
]

print(
    "Expert-validated records:",
    len(validated)
)

print(
    "Adjudication queue:",
    len(queue)
)

print()

if len(validated):

    print("Expert-validated label balance:")

    print(
        validated[
            "final_expert_label"
        ]
        .value_counts()
        .to_string()
    )

print()
print("Saved:")
print(OUT)
print(DISAGREE)

print()
print(
    "NO ORIGINAL GROUND-TRUTH LABELS "
    "OR MODEL TRAINING FILES WERE CHANGED."
)
