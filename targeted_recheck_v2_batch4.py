from pathlib import Path
import math
import time

import pandas as pd
import requests

from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

INPUT = ROOT / "terraguard_v2_batch4_positive_pool.csv"

OUT_CSV = ROOT / "terraguard_v2_batch4_targeted_recheck.csv"

CHIP_DIR = ROOT / "terraguard_v2_batch4_targeted_recheck_chips"

SHEET = ROOT / "terraguard_v2_batch4_targeted_recheck_sheet.png"

BACKEND = "http://127.0.0.1:5000"

CHIP_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# ONLY THE 7 AMBIGUOUS BATCH-4 CANDIDATES
# ============================================================

TARGETS = [
    "B4P002",
    "B4P003",
    "B4P004",
    "B4P006",
    "B4P007",
    "B4P008",
    "B4P009",
]


# Three separated years + one wider contextual view.
WINDOWS = [
    (
        "2019",
        "2019-01-01",
        "2019-12-31",
        False
    ),

    (
        "2022",
        "2022-01-01",
        "2022-12-31",
        False
    ),

    (
        "2025",
        "2025-01-01",
        "2025-12-31",
        False
    ),

    (
        "2025_WIDE",
        "2025-01-01",
        "2025-12-31",
        True
    ),
]


# ============================================================
# HELPERS
# ============================================================

def post_chip(payload):

    try:

        response = requests.post(
            BACKEND + "/research/image-chip",
            json=payload,
            timeout=180
        )

        try:
            body = response.json()

        except Exception:
            body = {
                "ok": False,
                "error": response.text[:500]
            }

        return (
            response.status_code,
            body
        )

    except Exception as exc:

        return (
            None,
            {
                "ok": False,
                "error": str(exc)
            }
        )


def download(url, path):

    if not url:
        return False

    try:

        response = requests.get(
            url,
            timeout=120
        )

        if (
            response.status_code == 200
            and
            len(response.content) > 100
        ):

            path.write_bytes(
                response.content
            )

            return True

    except Exception:
        pass

    return False


# ============================================================
# LOAD INPUT
# ============================================================

if not INPUT.exists():

    raise SystemExit(
        "ERROR: Batch-4 positive pool missing."
    )


source = pd.read_csv(
    INPUT
)


if len(source) != 10:

    raise SystemExit(
        f"ERROR: expected 10 Batch-4 pool rows, found {len(source)}."
    )


rows = []


# ============================================================
# RUN TARGETED RECHECK
# ============================================================

for cid in TARGETS:

    match = source[
        source["candidate_id"]
        .astype(str)
        .eq(cid)
    ]

    if len(match) != 1:

        raise SystemExit(
            f"ERROR: {cid} not uniquely found."
        )


    row = match.iloc[0]

    name = str(
        row["location_name"]
    )

    lat = float(
        row["lat"]
    )

    lng = float(
        row["lng"]
    )

    base_radius = float(
        row["radius_km"]
    )


    for tag, start, end, wide in WINDOWS:

        if wide:

            radius = max(
                0.45,
                base_radius * 1.8
            )

        else:

            radius = base_radius


        review_id = (
            cid + "_" + tag
        )


        print()
        print(
            "Recheck:",
            review_id
        )


        payload = {
            "lat":
                lat,

            "lng":
                lng,

            "name":
                name,

            "radius":
                radius,

            "radius_km":
                radius,

            "date_start":
                start,

            "date_end":
                end,
        }


        status, body = post_chip(
            payload
        )


        ok = (
            status == 200
            and
            isinstance(
                body,
                dict
            )
            and
            body.get("ok") is True
        )


        chip_file = ""
        downloaded = False


        if ok:

            path = (
                CHIP_DIR /
                f"{review_id}.png"
            )

            downloaded = download(
                body.get(
                    "thumbnail_url"
                ),
                path
            )

            if downloaded:

                chip_file = str(
                    path
                )

                print(
                    "  Chip: PASS"
                )

            else:

                print(
                    "  Chip download: FAIL"
                )

        else:

            print(
                "  Image endpoint: FAIL"
            )

            print(
                "  Error:",
                body.get(
                    "error",
                    "unknown"
                )
            )


        print(
            "  Satellite date:",
            body.get(
                "satellite_date"
            )
        )

        print(
            "  Cloud %:",
            body.get(
                "cloud_percentage"
            )
        )


        rows.append({

            "candidate_id":
                cid,

            "review_id":
                review_id,

            "location_name":
                name,

            "lat":
                lat,

            "lng":
                lng,

            "radius_km":
                radius,

            "date_start":
                start,

            "date_end":
                end,

            "satellite_date":
                body.get(
                    "satellite_date"
                ),

            "sentinel_image_id":
                body.get(
                    "sentinel_image_id"
                ),

            "cloud_percentage":
                body.get(
                    "cloud_percentage"
                ),

            "chip_ok":
                ok,

            "chip_download_ok":
                downloaded,

            "chip_file":
                chip_file,

            "source_industry":
                row[
                    "source_industry"
                ],

            "gold_specific_corroboration_required":
                row[
                    "gold_specific_corroboration_required"
                ],

            "visual_decision":
                "PENDING",

            "training_eligibility":
                "no",

            "include_in_v2":
                "no",
        })


        time.sleep(1)


# ============================================================
# SAVE CSV
# ============================================================

out = pd.DataFrame(
    rows
)


if len(out) != 28:

    raise SystemExit(
        f"ERROR: expected 28 recheck rows, found {len(out)}."
    )


if (
    out["candidate_id"]
    .nunique()
    != 7
):

    raise SystemExit(
        "ERROR: expected 7 independent candidates."
    )


if (
    out["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: recheck made record training eligible."
    )


if (
    out["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: recheck promoted record into V2."
    )


out.to_csv(
    OUT_CSV,
    index=False
)


# ============================================================
# CONTACT SHEET
# ============================================================

usable = out[
    out["chip_file"]
    .fillna("")
    .astype(str)
    .ne("")
].copy()


if len(usable) == 0:

    raise SystemExit(
        "ERROR: no recheck chips downloaded."
    )


cols = 4

rows_n = math.ceil(
    len(usable) / cols
)

tile = 250
caption = 112
cell_w = 310
cell_h = tile + caption
margin = 18


sheet = Image.new(
    "RGB",
    (
        margin * 2 + cols * cell_w,
        margin * 2 + rows_n * cell_h
    ),
    "white"
)

draw = ImageDraw.Draw(
    sheet
)


try:

    title_font = ImageFont.truetype(
        "arialbd.ttf",
        17
    )

    text_font = ImageFont.truetype(
        "arial.ttf",
        13
    )

except Exception:

    title_font = ImageFont.load_default()
    text_font = ImageFont.load_default()


for i, (_, row) in enumerate(
    usable.iterrows()
):

    r = i // cols
    c = i % cols

    x = margin + c * cell_w
    y = margin + r * cell_h


    image = Image.open(
        row["chip_file"]
    ).convert("RGB")


    image = image.resize(
        (
            tile,
            tile
        ),
        Image.Resampling.NEAREST
    )


    sheet.paste(
        image,
        (
            x,
            y
        )
    )


    cy = y + tile + 4


    draw.text(
        (
            x,
            cy
        ),
        str(
            row["review_id"]
        ),
        fill="black",
        font=title_font
    )


    draw.text(
        (
            x,
            cy + 22
        ),
        str(
            row["location_name"]
        )[:36],
        fill="black",
        font=text_font
    )


    draw.text(
        (
            x,
            cy + 42
        ),
        "Date: "
        + str(
            row["satellite_date"]
        ),
        fill="black",
        font=text_font
    )


    draw.text(
        (
            x,
            cy + 62
        ),
        "Radius: "
        + str(
            round(
                float(
                    row["radius_km"]
                ),
                3
            )
        )
        + " km",
        fill="black",
        font=text_font
    )


    draw.text(
        (
            x,
            cy + 82
        ),
        "Gold corroboration required: "
        + str(
            row[
                "gold_specific_corroboration_required"
            ]
        ),
        fill="black",
        font=text_font
    )


sheet.save(
    SHEET
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("====================================================")
print("BATCH 4 TARGETED RECHECK COMPLETE")
print("====================================================")
print()

print(
    out[
        [
            "candidate_id",
            "review_id",
            "satellite_date",
            "radius_km",
            "chip_ok",
            "chip_download_ok",
        ]
    ].to_string(
        index=False
    )
)

print()
print(
    "Candidates:",
    out["candidate_id"].nunique()
)

print(
    "Total chips:",
    len(out)
)

print()
print("CSV:")
print(OUT_CSV)

print()
print("CONTACT SHEET:")
print(SHEET)

print()
print("Master V2 modified: NO")
print("Ground Truth v1 modified: NO")
print("Training eligibility: NO")
print("include_in_v2: NO")
print("Gold inferred from satellite: NO")
print("Legal status inferred from satellite: NO")

print()
print("V2 BATCH 4 TARGETED RECHECK: PASS")
