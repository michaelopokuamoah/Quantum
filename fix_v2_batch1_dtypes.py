from pathlib import Path

p = Path("populate_ground_truth_v2_batch1.py")

if not p.exists():
    raise SystemExit(
        "ERROR: populate_ground_truth_v2_batch1.py not found."
    )

text = p.read_text(
    encoding="utf-8"
)

marker = '''if len(df) != 60:
    raise SystemExit(
        f"ERROR: expected 60 rows, found {len(df)}."
    )
'''

insertion = marker + '''

# ============================================================
# NORMALIZE EMPTY CSV COLUMN TYPES
#
# Pandas may infer completely empty text columns as float64.
# Convert text/metadata columns to object dtype before assigning
# strings such as site_group, source_reference, confidence, etc.
# ============================================================

numeric_columns = {
    "lat",
    "lng",
    "radius_km",
}

for col in df.columns:

    if col not in numeric_columns:

        df[col] = (
            df[col]
            .astype("object")
        )

'''

if "NORMALIZE EMPTY CSV COLUMN TYPES" in text:

    print(
        "Datatype patch already present."
    )

else:

    if marker not in text:

        raise SystemExit(
            "ERROR: patch insertion point not found."
        )

    text = text.replace(
        marker,
        insertion,
        1
    )

    p.write_text(
        text,
        encoding="utf-8"
    )

    print(
        "Datatype patch inserted."
    )


print()
print(
    "Checking Batch 1 script syntax..."
)
