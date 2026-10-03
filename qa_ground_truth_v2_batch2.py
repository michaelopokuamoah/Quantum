from pathlib import Path
import math
import time

import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

INPUT = ROOT / "terraguard_ground_truth_v2_batch2_candidates.csv"
OUTPUT = ROOT / "terraguard_v2_batch2_coordinate_qa.csv"
CHIP_DIR = ROOT / "terraguard_v2_batch2_chips"
CONTACT_SHEET = ROOT / "terraguard_v2_batch2_contact_sheet.png"

BACKEND = "http://127.0.0.1:5000"

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

CHIP_DIR.mkdir(exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def finite_number(value):
    try:
        v = float(value)
        return math.isfinite(v)
    except Exception:
        return False


def safe_float(value):
    try:
        v = float(value)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def post_json(endpoint, payload):
    try:
        r = requests.post(
            BACKEND + endpoint,
            json=payload,
            timeout=180,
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


def ghana_bounds_ok(lat, lng):
    if lat is None or lng is None:
        return False

    return (
        4.4 <= lat <= 11.3
        and
        -3.4 <= lng <= 1.3
    )


# ============================================================
# INPUT CHECK
# ============================================================

if not INPUT.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_v2_batch2_candidates.csv missing."
    )

df = pd.read_csv(INPUT)

if len(df) != 10:
    raise SystemExit(
        f"ERROR: expected 10 Batch-2 rows, found {len(df)}."
    )

if (
    df["include_in_v2"]
    .fillna("")
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):
    raise SystemExit(
        "ERROR: Batch-2 contains prematurely enabled candidates."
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
        + "\nStart node server.js first.\n"
        + str(exc)
    )


print()
print("Batch-2 candidates:", len(df))
print("Backend connection: PASS")
print("Automatic V2 inclusion: DISABLED")


# ============================================================
# QA
# ============================================================

rows = []


for number, (_, row) in enumerate(
    df.iterrows(),
    start=1
):

    cid = str(row["candidate_id"])
    name = str(row["location_name"])

    lat = safe_float(row["lat"])
    lng = safe_float(row["lng"])
    radius = safe_float(row["radius_km"])

    if radius is None:
        radius = 0.25

    date_start = str(row["date_start"])
    date_end = str(row["date_end"])

    print()
    print(f"[{number}/10] {cid} - {name}")


    # --------------------------------------------------------
    # COORDINATE CHECK
    # --------------------------------------------------------

    if not ghana_bounds_ok(lat, lng):

        print("  Coordinate check: REJECT")

        rows.append({
            "candidate_id": cid,
            "location_name": name,
            "proposed_label": row["proposed_label"],
            "site_category": row["site_category"],
            "site_group": row["site_group"],
            "lat": lat,
            "lng": lng,
            "qa_status": "REJECT_COORDINATE",
            "qa_reason": "Coordinate failed Ghana bounds/numeric check",
            "include_in_v2": "no",
        })

        continue


    print("  Coordinate check: PASS")


    payload = {
        "lat": lat,
        "lng": lng,
        "name": name,
        "radius": radius,
        "radius_km": radius,
        "date_start": date_start,
        "date_end": date_end,
    }


    # --------------------------------------------------------
    # SPECTRAL SAMPLE
    # --------------------------------------------------------

    spectral_status, spectral = post_json(
        "/research/spectral-sample",
        payload
    )

    spectral_ok = (
        spectral_status == 200
        and
        isinstance(spectral, dict)
        and
        spectral.get("ok") is True
    )


    feature_ok = False
    valid_pixel_ok = False
    scene_count_ok = False
    cloud_mask_ok = False


    if spectral_ok:

        bad_features = [
            f for f in FEATURES
            if not finite_number(
                spectral.get(f)
            )
        ]

        feature_ok = len(bad_features) == 0

        valid_pixels = safe_float(
            spectral.get(
                "research_valid_pixel_count"
            )
        )

        scenes = safe_float(
            spectral.get(
                "research_scene_count"
            )
        )

        valid_pixel_ok = (
            valid_pixels is not None
            and
            valid_pixels > 0
        )

        scene_count_ok = (
            scenes is not None
            and
            scenes > 0
        )

        cloud_mask_ok = bool(
            str(
                spectral.get(
                    "research_cloud_mask",
                    ""
                )
            ).strip()
        )

        print("  Spectral endpoint: PASS")
        print(
            "  Satellite date:",
            spectral.get("satellite_date")
        )
        print(
            "  Valid pixels:",
            spectral.get("research_valid_pixel_count")
        )
        print(
            "  Scene count:",
            spectral.get("research_scene_count")
        )

    else:

        print("  Spectral endpoint: FAIL")
        print(
            "  Reason:",
            spectral.get(
                "error",
                "unknown"
            )
        )


    # --------------------------------------------------------
    # IMAGE CHIP
    # --------------------------------------------------------

    chip_status, chip = post_json(
        "/research/image-chip",
        payload
    )

    chip_ok = (
        chip_status == 200
        and
        isinstance(chip, dict)
        and
        chip.get("ok") is True
    )

    thumbnail_url = None
    chip_file = ""
    chip_download_ok = False


    if chip_ok:

        thumbnail_url = chip.get(
            "thumbnail_url"
        )

        print("  Image-chip endpoint: PASS")
        print(
            "  Chip date:",
            chip.get("satellite_date")
        )
        print(
            "  Cloud %:",
            chip.get("cloud_percentage")
        )


        if thumbnail_url:

            try:

                response = requests.get(
                    thumbnail_url,
                    timeout=120
                )

                if (
                    response.status_code == 200
                    and
                    len(response.content) > 100
                ):

                    path = (
                        CHIP_DIR /
                        f"{cid}.png"
                    )

                    path.write_bytes(
                        response.content
                    )

                    chip_file = str(path)
                    chip_download_ok = True

                    print("  Chip download: PASS")

                else:

                    print("  Chip download: FAIL")

            except Exception as exc:

                print(
                    "  Chip download error:",
                    exc
                )

    else:

        print("  Image-chip endpoint: FAIL")
        print(
            "  Reason:",
            chip.get(
                "error",
                "unknown"
            )
        )


    # --------------------------------------------------------
    # TECHNICAL DECISION
    # --------------------------------------------------------

    reasons = []

    if not spectral_ok:
        reasons.append(
            "spectral_endpoint_failed"
        )

    if spectral_ok and not feature_ok:
        reasons.append(
            "invalid_model_feature"
        )

    if spectral_ok and not valid_pixel_ok:
        reasons.append(
            "invalid_valid_pixel_count"
        )

    if spectral_ok and not scene_count_ok:
        reasons.append(
            "invalid_scene_count"
        )

    if spectral_ok and not cloud_mask_ok:
        reasons.append(
            "missing_cloud_mask_provenance"
        )

    if not chip_ok:
        reasons.append(
            "image_chip_endpoint_failed"
        )

    if chip_ok and not thumbnail_url:
        reasons.append(
            "missing_thumbnail_url"
        )

    if (
        chip_ok
        and
        thumbnail_url
        and
        not chip_download_ok
    ):
        reasons.append(
            "thumbnail_download_failed"
        )


    if reasons:

        qa_status = "MANUAL_REVIEW"
        qa_reason = ";".join(reasons)

    else:

        qa_status = "PASS"

        qa_reason = (
            "Technical Sentinel-2 QA passed; "
            "visual land-cover review still required"
        )


    print(
        "  TECHNICAL QA:",
        qa_status
    )


    rows.append({
        "candidate_id": cid,
        "location_name": name,
        "proposed_label": row["proposed_label"],
        "site_category": row["site_category"],
        "site_group": row["site_group"],
        "lat": lat,
        "lng": lng,

        "coordinate_basic_check":
            "PASS",

        "spectral_http_status":
            spectral_status,

        "spectral_ok":
            spectral_ok,

        "satellite_date":
            spectral.get(
                "satellite_date"
            ),

        "sentinel_image_id":
            spectral.get(
                "sentinel_image_id"
            ),

        "research_valid_pixel_count":
            spectral.get(
                "research_valid_pixel_count"
            ),

        "research_scene_count":
            spectral.get(
                "research_scene_count"
            ),

        "research_cloud_mask":
            spectral.get(
                "research_cloud_mask"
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

        "image_chip_http_status":
            chip_status,

        "image_chip_ok":
            chip_ok,

        "chip_satellite_date":
            chip.get(
                "satellite_date"
            ),

        "cloud_percentage":
            chip.get(
                "cloud_percentage"
            ),

        "thumbnail_url":
            thumbnail_url,

        "chip_file":
            chip_file,

        "qa_status":
            qa_status,

        "qa_reason":
            qa_reason,

        "include_in_v2":
            "no",
    })


    time.sleep(1)


# ============================================================
# SAVE QA
# ============================================================

qa = pd.DataFrame(rows)

qa.to_csv(
    OUTPUT,
    index=False
)


if (
    qa["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL ERROR: QA promoted a candidate."
    )


# ============================================================
# CONTACT SHEET
# ============================================================

usable = qa[
    qa["chip_file"]
    .fillna("")
    .astype(str)
    .ne("")
].copy()


cols = 2
rows_n = math.ceil(
    len(usable) / cols
)

tile = 320
caption = 125

cell_w = 430
cell_h = tile + caption

margin = 25


sheet = Image.new(
    "RGB",
    (
        margin * 2 + cols * cell_w,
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
        str(row["candidate_id"]),
        fill="black",
        font=title_font
    )

    draw.text(
        (x, cy + 26),
        str(row["location_name"])[:48],
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 50),
        f"Expected: {row['proposed_label']}",
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 74),
        f"Category: {row['site_category']}",
        fill="black",
        font=text_font
    )

    draw.text(
        (x, cy + 98),
        f"Date: {row['satellite_date']}",
        fill="black",
        font=text_font
    )


sheet.save(
    CONTACT_SHEET
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("====================================================")
print("BATCH 2 SATELLITE QA COMPLETE")
print("====================================================")

print()

print(
    qa[
        [
            "candidate_id",
            "location_name",
            "proposed_label",
            "qa_status",
            "satellite_date",
            "research_valid_pixel_count",
            "research_scene_count",
            "cloud_percentage",
        ]
    ].to_string(
        index=False
    )
)

print()
print("QA STATUS COUNTS")

print(
    qa["qa_status"]
    .value_counts()
    .to_string()
)

print()
print("QA CSV:")
print(OUTPUT)

print()
print("Contact sheet:")
print(CONTACT_SHEET)

print()
print("Chip directory:")
print(CHIP_DIR)

print()
print("Automatic promotion: DISABLED")
print("include_in_v2 remains NO for all candidates.")

print()
print("V2 BATCH 2 SATELLITE QA: PASS")
