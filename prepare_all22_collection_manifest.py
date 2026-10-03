from pathlib import Path
import pandas as pd

reference = Path(
    "terraguard_ground_truth_reference_v1.csv"
)

manifest = Path(
    "terraguard_ground_truth_split_manifest.csv"
)

df = pd.read_csv(reference)

if len(df) != 22:
    raise SystemExit(
        f"ERROR: expected 22 locked references, found {len(df)}"
    )

required = [
    "ground_truth_id",
    "ground_truth_label",
    "split",
    "site_group",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise SystemExit(
        "ERROR: missing columns: "
        + ", ".join(missing)
    )

# Keep the REAL splits unchanged.
df["split"] = (
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

counts = (
    df["split"]
    .value_counts()
    .to_dict()
)

expected = {
    "train": 14,
    "validation": 4,
    "test": 4,
}

if counts != expected:
    raise SystemExit(
        f"ERROR: unexpected split counts: {counts}"
    )

# Collection eligibility only.
df["include_in_training"] = "yes"

# Make the temporary purpose explicit.
df["collection_eligibility_override"] = (
    "YES_FEATURE_EXTRACTION_ONLY"
)

df.to_csv(
    manifest,
    index=False
)

print()
print("TEMPORARY COLLECTION MANIFEST CREATED")
print("-------------------------------------")
print("Total:", len(df))
print()
print(df["split"].value_counts().to_string())

print()
print(
    "NOTE: validation/test remain validation/test."
)

print(
    "This override is ONLY so the collector extracts "
    "the predefined Sentinel-2 features."
)
