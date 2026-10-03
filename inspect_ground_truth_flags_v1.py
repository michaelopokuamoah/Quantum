from pathlib import Path
import pandas as pd
import hashlib

ROOT = Path(__file__).resolve().parent

QUEUE = ROOT / "terraguard_ground_truth_dev_review_queue_v1.csv"
DEV = ROOT / "terraguard_ground_truth_features_trainval_v1.csv"
ALL = ROOT / "terraguard_ground_truth_features_v1.csv"
TEST = ROOT / "terraguard_ground_truth_features_test_LOCKED_v1.csv"

for p in [QUEUE, DEV, ALL, TEST]:
    if not p.exists():
        raise SystemExit(f"ERROR: Missing {p.name}")


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


queue = pd.read_csv(QUEUE)
dev = pd.read_csv(DEV)
allf = pd.read_csv(ALL)


print()
print("====================================================")
print("DEVELOPMENT REVIEW FLAGS")
print("====================================================")

if len(queue) == 0:

    print("No development review flags.")

else:

    cols = [
        "ground_truth_id",
        "site_group",
        "split",
        "ground_truth_label",
        "issue_type",
        "feature",
        "value",
        "explanation",
    ]

    cols = [
        c for c in cols
        if c in queue.columns
    ]

    print(
        queue[cols]
        .to_string(index=False)
    )


print()
print("Total review flags:", len(queue))


# ============================================================
# 2. SHOW THE COMPLETE FEATURE VALUES FOR FLAGGED SITES
# ============================================================

flag_ids = (
    queue["ground_truth_id"]
    .astype(str)
    .unique()
    .tolist()
    if len(queue)
    else []
)


if flag_ids:

    print()
    print("====================================================")
    print("FLAGGED RECORD FEATURE VALUES")
    print("====================================================")

    wanted = [
        "ground_truth_id",
        "review_site_id",
        "site_group",
        "ground_truth_label",
        "split",
        "lat",
        "lng",
        "satellite_date",
        "ndvi",
        "bsi",
        "mndwi",
        "iron_oxide",
        "deg_gap",
    ]

    wanted = [
        c for c in wanted
        if c in dev.columns
    ]

    flagged = dev[
        dev["ground_truth_id"]
        .astype(str)
        .isin(flag_ids)
    ]

    print(
        flagged[wanted]
        .to_string(index=False)
    )


# ============================================================
# 3. CHECK FOR PROVENANCE COLUMNS IN ALL FEATURE FILES
# ============================================================

print()
print("====================================================")
print("FEATURE FILE COLUMN INSPECTION")
print("====================================================")

interesting_terms = [
    "pixel",
    "scene",
    "cloud",
    "image",
    "satellite",
    "band",
    "date",
    "source",
]

interesting = []

for col in allf.columns:

    lower = col.lower()

    if any(
        term in lower
        for term in interesting_terms
    ):
        interesting.append(col)


print("Potential provenance columns:")

if interesting:

    for col in interesting:
        print(" -", col)

else:

    print(" NONE")


print()
print("ALL COLUMNS:")

for col in allf.columns:
    print(" -", col)


# ============================================================
# 4. TEST LOCK HASH - DO NOT ANALYZE CONTENT
# ============================================================

test_hash = sha256(TEST)

print()
print("====================================================")
print("LOCKED TEST INTEGRITY")
print("====================================================")

print(
    "Current locked-test feature SHA256:"
)

print(test_hash)

print(
    "No test feature distributions were inspected."
)


# ============================================================
# 5. SUMMARY
# ============================================================

print()
print("====================================================")
print("INSPECTION COMPLETE")
print("====================================================")

print(
    "Flagged development records:",
    len(flag_ids)
)

print(
    "Individual QA flags:",
    len(queue)
)

print()
print(
    "No rows deleted."
)

print(
    "No labels changed."
)

print(
    "No model retraining performed."
)
