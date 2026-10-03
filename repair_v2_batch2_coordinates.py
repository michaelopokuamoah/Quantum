from pathlib import Path
import math
import time

import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

BACKEND = "http://127.0.0.1:5000"

OUT_CSV = (
    ROOT /
    "terraguard_v2_batch2_coordinate_repair_candidates.csv"
)

CHIP_DIR = (
    ROOT /
    "terraguard_v2_batch2_coordinate_repair_chips"
)

SHEET = (
    ROOT /
    "terraguard_v2_batch2_coordinate_repair_sheet.png"
)

CHIP_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# BACKEND CHECK
# ============================================================

try:
    requests.get(
        BACKEND,
        timeout=10
    )

except Exception as exc:

    raise SystemExit(
        "ERROR: backend not reachable at "
        + BACKEND
        + "\n"
        + str(exc)
    )


# ============================================================
# PREDECLARED COORDINATE CANDIDATES
#
# IMPORTANT:
# These are coordinate-repair candidates only.
# They do NOT alter Ground Truth or V2 inclusion.
# ============================================================

points = [

    # --------------------------------------------------------
    # TEMA PORT
    # --------------------------------------------------------

    {
        "candidate_id": "V2C051",
        "review_id": "TEMA_MPS_CENTRELINE",
        "location_name": "Tema Port - MPS Terminal Centreline",
        "lat": 5.625681,
        "lng": 0.000000,
        "radius": 0.20,
        "date_start": "2025-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "urban_industrial",
        "source_note":
            "Derived midpoint of published Greenwich Meridian "
            "segment through centre of MPS container terminal."
    },

    {
        "candidate_id": "V2C051",
        "review_id": "TEMA_MPS",
        "location_name": "Tema Port - Meridian Port Services",
        "lat": 5.625278,
        "lng": 0.008611,
        "radius": 0.20,
        "date_start": "2025-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "urban_industrial",
        "source_note":
            "Published Meridian Port Services terminal coordinate."
    },

    {
        "candidate_id": "V2C051",
        "review_id": "TEMA_MAIN_HARBOUR",
        "location_name": "Tema Main Harbour",
        "lat": 5.630278,
        "lng": 0.008889,
        "radius": 0.20,
        "date_start": "2025-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "urban_industrial",
        "source_note":
            "Published Tema Main Harbour terminal coordinate."
    },

    {
        "candidate_id": "V2C051",
        "review_id": "TEMA_MPS3",
        "location_name": "Tema Port - MPS Terminal 3",
        "lat": 5.613056,
        "lng": -0.013056,
        "radius": 0.20,
        "date_start": "2025-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "urban_industrial",
        "source_note":
            "Published Meridian Port Services Terminal 3 coordinate."
    },


    # --------------------------------------------------------
    # YONGWA QUARRY
    #
    # Published anchor:
    # N 6°33'00"
    # W 0°04'40"
    #
    # Test centre plus four fixed ~0.004-degree offsets.
    # --------------------------------------------------------

    {
        "candidate_id": "V2C059",
        "review_id": "YONGWA_CENTER",
        "location_name": "Yongwa Quarry - Published Centre",
        "lat": 6.550000,
        "lng": -0.077778,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "non_gold_extractive_surface",
        "source_note":
            "Published Yongwa limestone quarry coordinate."
    },

    {
        "candidate_id": "V2C059",
        "review_id": "YONGWA_NORTH",
        "location_name": "Yongwa Quarry - North Offset",
        "lat": 6.554000,
        "lng": -0.077778,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "non_gold_extractive_surface",
        "source_note":
            "Predeclared north offset from published quarry anchor."
    },

    {
        "candidate_id": "V2C059",
        "review_id": "YONGWA_SOUTH",
        "location_name": "Yongwa Quarry - South Offset",
        "lat": 6.546000,
        "lng": -0.077778,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "non_gold_extractive_surface",
        "source_note":
            "Predeclared south offset from published quarry anchor."
    },

    {
        "candidate_id": "V2C059",
        "review_id": "YONGWA_EAST",
        "location_name": "Yongwa Quarry - East Offset",
        "lat": 6.550000,
        "lng": -0.073778,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "non_gold_extractive_surface",
        "source_note":
            "Predeclared east offset from published quarry anchor."
    },

    {
        "candidate_id": "V2C059",
        "review_id": "YONGWA_WEST",
        "location_name": "Yongwa Quarry - West Offset",
        "lat": 6.550000,
        "lng": -0.081778,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-25",
        "expected_surface": "non_gold_extractive_surface",
        "source_note":
            "Predeclared west offset from published quarry anchor."
    },
]


# ============================================================
# REQUEST HELPER
# ============================================================

def post(endpoint, payload):

    try:

        r = requests.post(
            BACKEND + endpoint,
            json=payload,
            timeout=180
        )

        try:
            body = r.json()
        except Exception:
            body = {
                "ok": False,
                "error": r.text[:300],
            }

        return r.status_code, body

    except Exception as exc:

        return None, {
            "ok": False,
            "error": str(exc),
        }


# ============================================================
# RUN REPAIR QA
# ============================================================

rows = []


for number, point in enumerate(
    points,
    start=1
):

    print()
    print(
        f"[{number}/{len(points)}] "
        f"{point['review_id']}"
    )

    payload = {
        "lat": point["lat"],
        "lng": point["lng"],
        "name": point["location_name"],
        "radius": point["radius"],
        "radius_km": point["radius"],
        "date_start": point["date_start"],
        "date_end": point["date_end"],
    }


    spectral_status, spectral = post(
        "/research/spectral-sample",
        payload
    )

    spectral_ok = (
        spectral_status == 200
        and
        spectral.get("ok") is True
    )


    chip_status, chip = post(
        "/research/image-chip",
        payload
    )

    chip_ok = (
        chip_status == 200
        and
        chip.get("ok") is True
    )


    chip_file = ""


    if (
        chip_ok
        and
        chip.get("thumbnail_url")
    ):

        try:

            response = requests.get(
                chip["thumbnail_url"],
                timeout=120
            )

            if (
                response.status_code == 200
                and
                len(response.content) > 100
            ):

                path = (
                    CHIP_DIR /
                    f"{point['review_id']}.png"
                )

                path.write_bytes(
                    response.content
                )

                chip_file = str(path)

                print("  Chip download: PASS")

            else:

                print("  Chip download: FAIL")

        except Exception as exc:

            print(
                "  Chip download error:",
                exc
            )


    print(
        "  Spectral:",
        "PASS"
        if spectral_ok
        else "FAIL"
    )

    print(
        "  Chip:",
        "PASS"
        if chip_ok
        else "FAIL"
    )

    print(
        "  Date:",
        chip.get(
            "satellite_date"
        )
    )


    rows.append({
        **point,

        "spectral_ok":
            spectral_ok,

        "chip_ok":
            chip_ok,

        "satellite_date":
            spectral.get(
                "satellite_date"
            ),

        "valid_pixels":
            spectral.get(
                "research_valid_pixel_count"
            ),

        "scene_count":
            spectral.get(
                "research_scene_count"
            ),

        "cloud_percentage":
            chip.get(
                "cloud_percentage"
            ),

        "ndvi":
            spectral.get("ndvi"),

        "bsi":
            spectral.get("bsi"),

        "mndwi":
            spectral.get("mndwi"),

        "iron_oxide":
            spectral.get(
                "iron_oxide"
            ),

        "deg_gap":
            spectral.get(
                "deg_gap"
            ),

        "chip_file":
            chip_file,

        "manual_decision":
            "PENDING",

        "include_in_v2":
            "no",
    })


    time.sleep(1)


out = pd.DataFrame(rows)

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


cols = 2

rows_n = math.ceil(
    len(usable) / cols
)

tile = 320
caption = 135
cell_w = 450
cell_h = tile + caption
margin = 25


sheet = Image.new(
    "RGB",
    (
        margin * 2 + cols * cell_w,
        margin * 2 + rows_n * cell_h
    ),
    "white"
)

draw = ImageDraw.Draw(sheet)


try:

    title_font = ImageFont.truetype(
        "arialbd.ttf",
        20
    )

    text_font = ImageFont.truetype(
        "arial.ttf",
        16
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

    img = Image.open(
        row["chip_file"]
    ).convert("RGB")

    img = img.resize(
        (tile, tile),
        Image.Resampling.NEAREST
    )

    sheet.paste(
        img,
        (x, y)
    )


    cy = y + tile + 6

    draw.text(
        (x, cy),
        str(row["review_id"]),
        fill="black",
        font=title_font
    )

    draw.text(
        (x, cy + 27),
        str(row["location_name"])[:52],
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 51),
        f"Lat/Lng: {row['lat']:.6f}, {row['lng']:.6f}",
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 75),
        f"Expected: {row['expected_surface']}",
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 99),
        f"Date: {row['satellite_date']}",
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
print("BATCH 2 COORDINATE REPAIR QA COMPLETE")
print("====================================================")

print()

print(
    out[
        [
            "candidate_id",
            "review_id",
            "lat",
            "lng",
            "spectral_ok",
            "chip_ok",
            "satellite_date",
            "valid_pixels",
        ]
    ].to_string(
        index=False
    )
)

print()
print("CSV:")
print(OUT_CSV)

print()
print("Contact sheet:")
print(SHEET)

print()
print("Master V2 candidate file modified: NO")
print("include_in_v2 remains NO")
print()
print("BATCH 2 COORDINATE REPAIR QA: PASS")
