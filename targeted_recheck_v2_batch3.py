from pathlib import Path
import math
import time

import pandas as pd
import requests

from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

INPUT = ROOT / "terraguard_ground_truth_v2_batch3_candidates.csv"

BACKEND = "http://127.0.0.1:5000"

MINING_DIR = ROOT / "terraguard_v2_batch3_mining_recheck_chips"

MINING_CSV = ROOT / "terraguard_v2_batch3_mining_recheck.csv"

MINING_SHEET = ROOT / "terraguard_v2_batch3_mining_recheck_sheet.png"

VEA_DIR = ROOT / "terraguard_v2_batch3_vea_repair_chips"

VEA_CSV = ROOT / "terraguard_v2_batch3_vea_repair.csv"

VEA_SHEET = ROOT / "terraguard_v2_batch3_vea_repair_sheet.png"


MINING_DIR.mkdir(exist_ok=True)

VEA_DIR.mkdir(exist_ok=True)


if not INPUT.exists():
    raise SystemExit(
        "ERROR: Batch-3 candidate file missing."
    )


source = pd.read_csv(INPUT)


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

        return response.status_code, body

    except Exception as exc:

        return None, {
            "ok": False,
            "error": str(exc)
        }


def download_chip(url, path):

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


def make_sheet(df, output, title_field):

    usable = df[
        df["chip_file"]
        .fillna("")
        .astype(str)
        .ne("")
    ].copy()

    if len(usable) == 0:
        raise RuntimeError(
            "No chips available for contact sheet."
        )

    cols = 3

    rows_n = math.ceil(
        len(usable) / cols
    )

    tile = 270
    caption = 125
    cell_w = 375
    cell_h = tile + caption
    margin = 20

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

        bold = ImageFont.truetype(
            "arialbd.ttf",
            18
        )

        regular = ImageFont.truetype(
            "arial.ttf",
            14
        )

    except Exception:

        bold = ImageFont.load_default()
        regular = ImageFont.load_default()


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
            (tile, tile),
            Image.Resampling.NEAREST
        )

        sheet.paste(
            image,
            (x, y)
        )

        cy = y + tile + 5

        draw.text(
            (x, cy),
            str(row[title_field]),
            fill="black",
            font=bold
        )

        draw.text(
            (x, cy + 25),
            str(row["location_name"])[:43],
            fill="black",
            font=regular
        )

        draw.text(
            (x, cy + 47),
            "Date: " + str(row["satellite_date"]),
            fill="black",
            font=regular
        )

        draw.text(
            (x, cy + 69),
            "Radius: " + str(row["radius_km"]) + " km",
            fill="black",
            font=regular
        )

        draw.text(
            (x, cy + 91),
            "Lat/Lng: "
            + f"{row['lat']:.6f}, {row['lng']:.6f}",
            fill="black",
            font=regular
        )

    sheet.save(output)


# ============================================================
# PART A - SIX MINING CANDIDATES
#
# IMPORTANT:
# Multiple dates/radii are for visual QA only.
# They do not change the ground-truth label.
# ============================================================

mining_ids = [
    "V2C019",
    "V2C020",
    "V2C021",
    "V2C022",
    "V2C025",
    "V2C026",
]


year_sets = {

    "V2C019": [
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
    ],

    "V2C020": [
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
    ],

    "V2C021": [
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
    ],

    "V2C022": [
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
    ],

    "V2C026": [
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
    ],

    "V2C025": [
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
    ],
}


mining_rows = []


for cid in mining_ids:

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

    lat = float(row["lat"])
    lng = float(row["lng"])

    base_radius = float(
        row["radius_km"]
    )

    name = str(
        row["location_name"]
    )


    configurations = []

    for tag, start, end in year_sets[cid]:

        configurations.append(
            (
                tag,
                start,
                end,
                base_radius
            )
        )


    # Add one wider contextual view.
    last_tag, last_start, last_end = year_sets[cid][-1]

    wider_radius = max(
        0.35,
        base_radius * 1.75
    )

    configurations.append(
        (
            last_tag + "_WIDE",
            last_start,
            last_end,
            wider_radius
        )
    )


    for tag, start, end, radius in configurations:

        review_id = (
            cid + "_" + tag
        )

        print()
        print(
            "Mining recheck:",
            review_id
        )


        payload = {
            "lat": lat,
            "lng": lng,
            "name": name,
            "radius": radius,
            "radius_km": radius,
            "date_start": start,
            "date_end": end,
        }


        status, body = post_chip(
            payload
        )


        ok = (
            status == 200
            and
            body.get("ok") is True
        )


        chip_file = ""


        if ok:

            path = (
                MINING_DIR /
                f"{review_id}.png"
            )

            downloaded = download_chip(
                body.get(
                    "thumbnail_url"
                ),
                path
            )

            if downloaded:
                chip_file = str(path)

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
                "  ",
                body.get(
                    "error",
                    "unknown"
                )
            )


        mining_rows.append({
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

            "date_start":
                start,

            "date_end":
                end,

            "radius_km":
                radius,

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

            "chip_file":
                chip_file,

            "visual_decision":
                "PENDING",

            "include_in_v2":
                "no",
        })


        time.sleep(1)


mining_df = pd.DataFrame(
    mining_rows
)

mining_df.to_csv(
    MINING_CSV,
    index=False
)

make_sheet(
    mining_df,
    MINING_SHEET,
    "review_id"
)


# ============================================================
# PART B - VEA IRRIGATION COORDINATE REPAIR
#
# We test predefined offsets rather than searching until a
# desired-looking pixel is found.
# ============================================================

vea = source[
    source["candidate_id"]
    .astype(str)
    .eq("V2C044")
]

if len(vea) != 1:
    raise SystemExit(
        "ERROR: V2C044 not uniquely found."
    )


base_lat = float(
    vea.iloc[0]["lat"]
)

base_lng = float(
    vea.iloc[0]["lng"]
)


vea_points = [

    (
        "VEA_CENTER",
        base_lat,
        base_lng
    ),

    (
        "VEA_NORTH",
        base_lat + 0.010,
        base_lng
    ),

    (
        "VEA_SOUTH",
        base_lat - 0.010,
        base_lng
    ),

    (
        "VEA_EAST",
        base_lat,
        base_lng + 0.010
    ),

    (
        "VEA_WEST",
        base_lat,
        base_lng - 0.010
    ),

    (
        "VEA_NORTHEAST",
        base_lat + 0.010,
        base_lng + 0.010
    ),

    (
        "VEA_SOUTHEAST",
        base_lat - 0.010,
        base_lng + 0.010
    ),

    (
        "VEA_NORTHWEST",
        base_lat + 0.010,
        base_lng - 0.010
    ),

    (
        "VEA_SOUTHWEST",
        base_lat - 0.010,
        base_lng - 0.010
    ),
]


vea_rows = []


for review_id, lat, lng in vea_points:

    print()
    print(
        "Vea repair:",
        review_id
    )


    payload = {
        "lat":
            lat,

        "lng":
            lng,

        "name":
            "Vea Irrigation Coordinate Repair",

        "radius":
            0.25,

        "radius_km":
            0.25,

        "date_start":
            "2025-01-01",

        "date_end":
            "2025-12-31",
    }


    status, body = post_chip(
        payload
    )


    ok = (
        status == 200
        and
        body.get("ok") is True
    )


    chip_file = ""


    if ok:

        path = (
            VEA_DIR /
            f"{review_id}.png"
        )

        downloaded = download_chip(
            body.get(
                "thumbnail_url"
            ),
            path
        )

        if downloaded:

            chip_file = str(path)

            print(
                "  Chip: PASS"
            )

        else:

            print(
                "  Chip download: FAIL"
            )


    vea_rows.append({
        "candidate_id":
            "V2C044",

        "review_id":
            review_id,

        "location_name":
            "Vea Irrigation Agricultural Control",

        "lat":
            lat,

        "lng":
            lng,

        "radius_km":
            0.25,

        "satellite_date":
            body.get(
                "satellite_date"
            ),

        "cloud_percentage":
            body.get(
                "cloud_percentage"
            ),

        "chip_ok":
            ok,

        "chip_file":
            chip_file,

        "visual_decision":
            "PENDING",

        "include_in_v2":
            "no",
    })


    time.sleep(1)


vea_df = pd.DataFrame(
    vea_rows
)

vea_df.to_csv(
    VEA_CSV,
    index=False
)

make_sheet(
    vea_df,
    VEA_SHEET,
    "review_id"
)


# ============================================================
# SAFETY CHECK
# ============================================================

if (
    mining_df["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: mining recheck promoted data."
    )


if (
    vea_df["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: Vea repair promoted data."
    )


print()
print("====================================================")
print("BATCH 3 TARGETED RECHECK COMPLETE")
print("====================================================")

print()
print(
    "Mining chips:",
    len(mining_df)
)

print(
    "Vea coordinate chips:",
    len(vea_df)
)

print()
print("Mining sheet:")
print(MINING_SHEET)

print()
print("Vea sheet:")
print(VEA_SHEET)

print()
print("Master V2 file modified: NO")
print("Ground Truth v1 modified: NO")
print("Automatic promotion: DISABLED")
print("include_in_v2 remains NO")

print()
print("V2 BATCH 3 TARGETED RECHECK: PASS")
