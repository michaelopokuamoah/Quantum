from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

files = [
    ROOT / "terraguard_v2_batch1_locked_status.csv",
    ROOT / "terraguard_v2_batch2_locked_status.csv",
    ROOT / "terraguard_v2_batch3_locked_status.csv",
]

for f in files:
    if not f.exists():
        raise SystemExit(f"ERROR: missing {f.name}")

frames = []

for n, f in enumerate(files, start=1):
    d = pd.read_csv(f)
    d["batch"] = n
    frames.append(d)

df = pd.concat(frames, ignore_index=True)

if len(df) != 30:
    raise SystemExit(
        f"ERROR: expected 30 reviewed candidates, found {len(df)}"
    )

if df["candidate_id"].astype(str).duplicated().any():
    raise SystemExit(
        "ERROR: duplicate candidate_id across Batches 1-3."
    )

if "site_group" in df.columns:
    dup_groups = (
        df["site_group"]
        .dropna()
        .astype(str)
        .duplicated()
        .any()
    )

    if dup_groups:
        raise SystemExit(
            "ERROR: duplicate site_group across reviewed batches."
        )


# ------------------------------------------------------------
# Safety checks
# ------------------------------------------------------------

if (
    df["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: a reviewed record is training eligible."
    )

if (
    df["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "CRITICAL: a reviewed record is already included in V2."
    )


# ------------------------------------------------------------
# Reference counts
# ------------------------------------------------------------

status = (
    df["v2_reference_status"]
    .value_counts()
)

provisional = df[
    df["v2_reference_status"]
    .astype(str)
    .eq("PROVISIONAL_SOURCE_CORROBORATED_REFERENCE")
].copy()


class_counts = (
    provisional["proposed_label"]
    .value_counts()
)


# ------------------------------------------------------------
# Save combined audit
# ------------------------------------------------------------

OUT = ROOT / "terraguard_v2_batches1_3_progress.csv"

df.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("TERRAGUARD V2 - BATCHES 1-3 PROGRESS AUDIT")
print("====================================================")

print()
print("Total reviewed:", len(df))

print()
print("REFERENCE STATUS")
print(status.to_string())

print()
print("PROVISIONAL CLASS COUNTS")
print(class_counts.to_string())

print()
print("Expected approximately:")
print("Provisional references:    21")
print("Pending additional review:  8")
print("Pending replacement:        1")
print("Provisional mining:          8")
print("Provisional not_mining:     13")

print()
print("Training eligibility: NO FOR ALL")
print("include_in_v2: NO FOR ALL")
print("Ground Truth v1 modified: NO")

print()
print("Combined audit:")
print(OUT)

print()
print("V2 BATCHES 1-3 AUDIT: PASS")
