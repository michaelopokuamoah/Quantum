import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent

source = ROOT / "qgif_master_dataset.csv"

if not source.exists():
    source = ROOT / "cnn_tiles_dataset.csv"

df = pd.read_csv(source, low_memory=False)

columns = [
    c for c in [
        "location_name",
        "lat",
        "lng",
        "label",
        "source",
        "annotator",
        "satellite_date"
    ]
    if c in df.columns
]

review = df[columns].copy()

review["location_name"] = (
    review["location_name"]
    .fillna("")
    .astype(str)
    .str.strip()
)

group_cols = [
    c for c in [
        "location_name",
        "lat",
        "lng",
        "label"
    ]
    if c in review.columns
]

summary = (
    review
    .groupby(
        group_cols,
        dropna=False
    )
    .size()
    .reset_index(
        name="existing_rows"
    )
)

summary["approved"] = ""
summary["verification_method"] = ""
summary["verification_reference"] = ""
summary["label_confidence"] = ""
summary["notes"] = ""

summary.to_csv(
    ROOT / "qgif_site_provenance_review.csv",
    index=False
)

print("Created qgif_site_provenance_review.csv")
print("Sites:", len(summary))
print()
print("IMPORTANT:")
print("Mark approved = YES only when the label has defensible provenance.")
