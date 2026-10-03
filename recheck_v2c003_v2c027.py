from pathlib import Path
import math
import html
import time

import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

BATCH = ROOT / "terraguard_ground_truth_v2_batch1_candidates.csv"

OUT_CSV = ROOT / "terraguard_v2_targeted_recheck.csv"

CHIP_DIR = ROOT / "terraguard_v2_targeted_recheck_chips"

SHEET = ROOT / "terraguard_v2_targeted_recheck_contact_sheet.png"

BACKEND = "http://127.0.0.1:5000"

CHIP_DIR.mkdir(exist_ok=True)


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
# LOAD TARGETS
# ============================================================

if not BATCH.exists():
    raise SystemExit(
        "ERROR: Batch-1 candidate CSV missing."
    )


df = pd.read_csv(BATCH)

targets = {
    "V2C003",
    "V2C027",
}

subset = df[
    df["candidate_id"].astype(str).isin(targets)
].copy()


if len(subset) != 2:
    raise SystemExit(
        f"ERROR: expected 2 review candidates, found {len(subset)}."
    )


# ============================================================
# REVIEW CONFIGURATION
#
# Multiple dates/radii are for coordinate verification only.
# They do NOT create training samples.
# ============================================================

configs = {

    "V2C003": [
        {
            "review_id": "EDIKAN_A",
            "radius": 0.10,
            "date_start": "2016-01-01",
            "date_end": "2016-12-31",
        },
        {
            "review_id": "EDIKAN_B",
            "radius": 0.20,
            "date_start": "2016-01-01",
            "date_end": "2016-12-31",
        },
        {
            "review_id": "EDIKAN_C",
            "radius": 0.15,
            "date_start": "2017-01-01",
            "date_end": "2018-12-31",
        },
        {
            "review_id": "EDIKAN_D",
            "radius": 0.15,
            "date_start": "2019-01-01",
            "date_end": "2020-12-31",
        },
    ],

    "V2C027": [
        {
            "review_id": "KIBI_A",
            "radius": 0.10,
            "date_start": "2024-01-01",
            "date_end": "2024-12-31",
        },
        {
            "review_id": "KIBI_B",
            "radius": 0.20,
            "date_start": "2024-01-01",
            "date_end": "2024-12-31",
        },
        {
            "review_id": "KIBI_C",
            "radius": 0.15,
            "date_start": "2025-01-01",
            "date_end": "2025-12-31",
        },
        {
            "review_id": "KIBI_D",
            "radius": 0.15,
            "date_start": "2026-01-01",
            "date_end": "2026-09-25",
        },
    ],
}


# ============================================================
# HELPERS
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
                "error": r.text[:500],
            }

        return r.status_code, body

    except Exception as exc:

        return None, {
            "ok": False,
            "error": str(exc),
        }


rows = []


# ============================================================
# PROCESS
# ============================================================

for _, candidate in subset.iterrows():

    cid = str(candidate["candidate_id"])

    name = str(candidate["location_name"])

    lat = float(candidate["lat"])
    lng = float(candidate["lng"])

    print()
    print(
        "===================================================="
    )
    print(
        cid,
        "-",
        name
    )
    print(
        "===================================================="
    )


    for cfg in configs[cid]:

        review_id = cfg["review_id"]

        payload = {
            "lat": lat,
            "lng": lng,
            "name": name,
            "radius": cfg["radius"],
            "radius_km": cfg["radius"],
            "date_start": cfg["date_start"],
            "date_end": cfg["date_end"],
        }


        print()
        print(
            review_id,
            "| radius:",
            cfg["radius"],
            "| window:",
            cfg["date_start"],
            "->",
            cfg["date_end"]
        )


        # ----------------------------------------------------
        # SPECTRAL
        # ----------------------------------------------------

        spectral_status, spectral = post(
            "/research/spectral-sample",
            payload
        )


        spectral_ok = (
            spectral_status == 200
            and
            spectral.get("ok") is True
        )


        print(
            "  Spectral:",
            "PASS"
            if spectral_ok
            else "FAIL"
        )


        # ----------------------------------------------------
        # CHIP
        # ----------------------------------------------------

        chip_status, chip = post(
            "/research/image-chip",
            payload
        )


        chip_ok = (
            chip_status == 200
            and
            chip.get("ok") is True
        )


        print(
            "  Image chip:",
            "PASS"
            if chip_ok
            else "FAIL"
        )


        chip_path = None

        if chip_ok and chip.get("thumbnail_url"):

            try:

                img = requests.get(
                    chip["thumbnail_url"],
                    timeout=120
                )

                if (
                    img.status_code == 200
                    and
                    len(img.content) > 100
                ):

                    chip_path = (
                        CHIP_DIR /
                        f"{cid}_{review_id}.png"
                    )

                    chip_path.write_bytes(
                        img.content
                    )

                    print(
                        "  Download:",
                        "PASS"
                    )

                else:

                    print(
                        "  Download:",
                        "FAIL"
                    )

            except Exception as exc:

                print(
                    "  Download error:",
                    exc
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
                cfg["radius"],

            "requested_start":
                cfg["date_start"],

            "requested_end":
                cfg["date_end"],

            "spectral_ok":
                spectral_ok,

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

            "chip_ok":
                chip_ok,

            "chip_satellite_date":
                chip.get(
                    "satellite_date"
                ),

            "cloud_percentage":
                chip.get(
                    "cloud_percentage"
                ),

            "chip_file":
                (
                    str(chip_path)
                    if chip_path
                    else ""
                ),

            "manual_decision":
                "PENDING",

            "include_in_v2":
                "no",
        })


        time.sleep(1)


# ============================================================
# SAVE CSV
# ============================================================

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


columns = 2

rows_n = math.ceil(
    len(usable) / columns
)

tile = 320
caption = 130
cell_w = 430
cell_h = tile + caption
margin = 25

sheet = Image.new(
    "RGB",
    (
        margin * 2 + columns * cell_w,
        margin * 2 + rows_n * cell_h,
    ),
    "white"
)

draw = ImageDraw.Draw(sheet)


try:

    title_font = ImageFont.truetype(
        "arialbd.ttf",
        21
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

    r = i // columns
    c = i % columns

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
        f"{row['candidate_id']} - {row['review_id']}",
        fill="black",
        font=title_font
    )

    draw.text(
        (x, cy + 28),
        str(row["location_name"])[:48],
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 52),
        f"Radius: {row['radius_km']} km",
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 76),
        f"Date: {row['chip_satellite_date']}",
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 100),
        f"Cloud: {row['cloud_percentage']}",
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
print("TARGETED RECHECK COMPLETE")
print("====================================================")

print()

print(
    out[
        [
            "candidate_id",
            "review_id",
            "radius_km",
            "satellite_date",
            "valid_pixels",
            "scene_count",
            "cloud_percentage",
            "spectral_ok",
            "chip_ok",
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
print("include_in_v2 remains NO for every review.")
print()
print("TARGETED RECHECK: PASS")
