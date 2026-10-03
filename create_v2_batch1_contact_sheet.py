from pathlib import Path
import math

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

QA_FILE = (
    ROOT /
    "terraguard_v2_batch1_coordinate_qa.csv"
)

CHIP_DIR = (
    ROOT /
    "terraguard_v2_batch1_chips"
)

OUTPUT = (
    ROOT /
    "terraguard_v2_batch1_contact_sheet.png"
)


if not QA_FILE.exists():
    raise SystemExit(
        "ERROR: terraguard_v2_batch1_coordinate_qa.csv missing."
    )

if not CHIP_DIR.exists():
    raise SystemExit(
        "ERROR: terraguard_v2_batch1_chips folder missing."
    )


df = pd.read_csv(QA_FILE)


if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 QA rows, found {len(df)}."
    )


# ============================================================
# LAYOUT
# ============================================================

columns = 2
rows = math.ceil(
    len(df) / columns
)

tile_size = 320
caption_height = 125

cell_width = 430
cell_height = tile_size + caption_height

margin = 25

sheet_width = (
    margin * 2
    +
    columns * cell_width
)

sheet_height = (
    margin * 2
    +
    rows * cell_height
)


sheet = Image.new(
    "RGB",
    (
        sheet_width,
        sheet_height
    ),
    "white"
)

draw = ImageDraw.Draw(
    sheet
)


try:

    font_title = ImageFont.truetype(
        "arialbd.ttf",
        22
    )

    font_text = ImageFont.truetype(
        "arial.ttf",
        17
    )

except Exception:

    font_title = ImageFont.load_default()
    font_text = ImageFont.load_default()


# ============================================================
# BUILD SHEET
# ============================================================

for i, row in df.iterrows():

    r = i // columns
    c = i % columns

    x = (
        margin
        +
        c * cell_width
    )

    y = (
        margin
        +
        r * cell_height
    )


    candidate_id = str(
        row["candidate_id"]
    )

    name = str(
        row["location_name"]
    )

    label = str(
        row["proposed_label"]
    )

    category = str(
        row["site_category"]
    )


    chip = (
        CHIP_DIR /
        f"{candidate_id}.png"
    )


    draw.rectangle(
        [
            x,
            y,
            x + tile_size,
            y + tile_size
        ],
        outline="black",
        width=2
    )


    if chip.exists():

        img = Image.open(
            chip
        ).convert("RGB")

        # Resize only for visual inspection.
        # No scientific values are changed.
        img = img.resize(
            (
                tile_size,
                tile_size
            ),
            Image.Resampling.NEAREST
        )

        sheet.paste(
            img,
            (
                x,
                y
            )
        )

    else:

        draw.text(
            (
                x + 20,
                y + 20
            ),
            "CHIP MISSING",
            fill="black",
            font=font_title
        )


    caption_y = (
        y
        +
        tile_size
        +
        8
    )


    draw.text(
        (
            x,
            caption_y
        ),
        candidate_id,
        fill="black",
        font=font_title
    )


    draw.text(
        (
            x,
            caption_y + 28
        ),
        name[:48],
        fill="black",
        font=font_text
    )


    draw.text(
        (
            x,
            caption_y + 52
        ),
        f"Expected: {label}",
        fill="black",
        font=font_text
    )


    draw.text(
        (
            x,
            caption_y + 76
        ),
        f"Category: {category}",
        fill="black",
        font=font_text
    )


    draw.text(
        (
            x,
            caption_y + 100
        ),
        f"Date: {row['satellite_date']}",
        fill="black",
        font=font_text
    )


sheet.save(
    OUTPUT,
    quality=100
)


print()
print("====================================================")
print("BATCH 1 VISUAL REVIEW SHEET CREATED")
print("====================================================")

print()
print("Candidates:", len(df))
print()

print("Output:")
print(OUTPUT)

print()
print(
    "Upload this PNG to ChatGPT for manual "
    "surface-type review."
)
