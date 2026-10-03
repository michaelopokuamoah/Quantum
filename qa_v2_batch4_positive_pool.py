from pathlib import Path
import math
import time

import pandas as pd
import requests

from PIL import Image, ImageDraw, ImageFont


ROOT = Path.cwd()

INPUT = (
    ROOT /
    "terraguard_v2_batch4_positive_pool.csv"
)

OUTPUT = (
    ROOT /
    "terraguard_v2_batch4_satellite_qa.csv"
)

CHIP_DIR = (
    ROOT /
    "terraguard_v2_batch4_chips"
)

SHEET = (
    ROOT /
    "terraguard_v2_batch4_contact_sheet.png"
)

BACKEND = "http://127.0.0.1:5000"

CHIP_DIR.mkdir(
    exist_ok=True
)


FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]


# ============================================================
# HELPERS
# ============================================================

def finite_number(value):

    try:
        value = float(value)
        return math.isfinite(value)

    except Exception:
        return False


def safe_float(value):

    try:

        value = float(value)

        if math.isfinite(value):
            return value

    except Exception:
        pass

    return None


def ghana_bounds_ok(lat, lng):

    if lat is None or lng is None:
        return False

    return (
        4.4 <= lat <= 11.3
        and
        -3.4 <= lng <= 1.3
    )


def post_json(endpoint, payload):

    try:

        response = requests.post(
            BACKEND + endpoint,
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


# ============================================================
# INPUT CHECK
# ============================================================

if not INPUT.exists():

    raise SystemExit(
        "ERROR: terraguard_v2_batch4_positive_pool.csv missing."
    )


df = pd.read_csv(
    INPUT
)


if len(df) != 10:

    raise SystemExit(
        f"ERROR: expected 10 Batch-4 candidates, found {len(df)}."
    )


if (
    df["candidate_id"]
    .astype(str)
    .duplicated()
    .any()
):

    raise SystemExit(
        "ERROR: duplicate Batch-4 candidate_id."
    )


if (
    df["site_group"]
    .astype(str)
    .duplicated()
    .any()
):

    raise SystemExit(
        "ERROR: duplicate Batch-4 site_group."
    )


if (
    df["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: Batch-4 candidate already training eligible."
    )


if (
    df["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: Batch-4 candidate already included in V2."
    )


print()
print("Batch-4 candidates:", len(df))
print("Master V2 modification: DISABLED")
print("Automatic V2 inclusion: DISABLED")


# ============================================================
# PROCESS
# ============================================================

rows = []


for number, (_, row) in enumerate(
    df.iterrows(),
    start=1
):

    cid = str(
        row["candidate_id"]
    )

    name = str(
        row["location_name"]
    )

    lat = safe_float(
        row["lat"]
    )

    lng = safe_float(
        row["lng"]
    )

    radius = safe_float(
        row["radius_km"]
    )

    if radius is None:
        radius = 0.25


    print()
    print(
        f"[{number}/10] {cid} - {name}"
    )


    # --------------------------------------------------------
    # COORDINATE BOUNDS
    # --------------------------------------------------------

    if not ghana_bounds_ok(
        lat,
        lng
    ):

        print(
            "  Coordinate: REJECT"
        )

        rows.append({
            "candidate_id": cid,
            "location_name": name,
            "site_group": row["site_group"],
            "lat": lat,
            "lng": lng,
            "source_site_id": row["source_site_id"],
            "source_type": row["source_type"],
            "source_industry": row["source_industry"],
            "gold_specific_corroboration_required":
                row["gold_specific_corroboration_required"],
            "qa_status": "REJECT_COORDINATE",
            "qa_reason": "Failed Ghana coordinate bounds check",
            "visual_review_status": "pending",
            "training_eligibility": "no",
            "include_in_v2": "no",
        })

        continue


    print(
        "  Coordinate: PASS"
    )


    payload = {
        "lat": lat,
        "lng": lng,
        "name": name,
        "radius": radius,
        "radius_km": radius,
        "date_start": str(
            row["date_start"]
        ),
        "date_end": str(
            row["date_end"]
        ),
    }


    # ========================================================
    # SPECTRAL SAMPLE
    # ========================================================

    spectral_status, spectral = post_json(
        "/research/spectral-sample",
        payload
    )


    spectral_ok = (
        spectral_status == 200
        and
        isinstance(
            spectral,
            dict
        )
        and
        spectral.get("ok") is True
    )


    feature_ok = False
    pixel_ok = False
    scenes_ok = False
    cloud_mask_ok = False


    if spectral_ok:

        invalid_features = [
            feature
            for feature in FEATURES
            if not finite_number(
                spectral.get(feature)
            )
        ]


        feature_ok = (
            len(invalid_features) == 0
        )


        valid_pixels = safe_float(
            spectral.get(
                "research_valid_pixel_count"
            )
        )

        scene_count = safe_float(
            spectral.get(
                "research_scene_count"
            )
        )


        pixel_ok = (
            valid_pixels is not None
            and
            valid_pixels > 0
        )

        scenes_ok = (
            scene_count is not None
            and
            scene_count > 0
        )

        cloud_mask_ok = bool(
            str(
                spectral.get(
                    "research_cloud_mask",
                    ""
                )
            ).strip()
        )


        print(
            "  Spectral endpoint: PASS"
        )

        print(
            "  Satellite date:",
            spectral.get(
                "satellite_date"
            )
        )

        print(
            "  Valid pixels:",
            valid_pixels
        )

        print(
            "  Scene count:",
            scene_count
        )

        print(
            "  Five features:",
            "PASS"
            if feature_ok
            else "FAIL"
        )


    else:

        print(
            "  Spectral endpoint: FAIL"
        )

        print(
            "  Reason:",
            spectral.get(
                "error",
                "unknown"
            )
        )


    # ========================================================
    # ACTUAL SENTINEL-2 IMAGE CHIP
    # ========================================================

    chip_status, chip = post_json(
        "/research/image-chip",
        payload
    )


    chip_ok = (
        chip_status == 200
        and
        isinstance(
            chip,
            dict
        )
        and
        chip.get("ok") is True
    )


    chip_file = ""
    chip_download_ok = False

    thumbnail_url = None


    if chip_ok:

        thumbnail_url = chip.get(
            "thumbnail_url"
        )

        print(
            "  Image chip endpoint: PASS"
        )

        print(
            "  Chip satellite date:",
            chip.get(
                "satellite_date"
            )
        )

        print(
            "  Cloud %:",
            chip.get(
                "cloud_percentage"
            )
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

                    chip_file = str(
                        path
                    )

                    chip_download_ok = True

                    print(
                        "  Chip download: PASS"
                    )

                else:

                    print(
                        "  Chip download: FAIL"
                    )

            except Exception as exc:

                print(
                    "  Chip download error:",
                    exc
                )


    else:

        print(
            "  Image chip endpoint: FAIL"
        )

        print(
            "  Reason:",
            chip.get(
                "error",
                "unknown"
            )
        )


    # ========================================================
    # TECHNICAL QA DECISION
    # ========================================================

    problems = []


    if not spectral_ok:
        problems.append(
            "spectral_endpoint_failed"
        )

    if spectral_ok and not feature_ok:
        problems.append(
            "invalid_model_feature"
        )

    if spectral_ok and not pixel_ok:
        problems.append(
            "invalid_valid_pixel_count"
        )

    if spectral_ok and not scenes_ok:
        problems.append(
            "invalid_scene_count"
        )

    if spectral_ok and not cloud_mask_ok:
        problems.append(
            "missing_cloud_mask_provenance"
        )

    if not chip_ok:
        problems.append(
            "image_chip_endpoint_failed"
        )

    if (
        chip_ok
        and
        thumbnail_url
        and
        not chip_download_ok
    ):

        problems.append(
            "thumbnail_download_failed"
        )


    if problems:

        qa_status = "MANUAL_REVIEW"

        qa_reason = ";".join(
            problems
        )

    else:

        qa_status = "PASS"

        qa_reason = (
            "Technical Sentinel-2 QA passed. "
            "This does not establish gold commodity, "
            "legality, or final ground-truth inclusion."
        )


    print(
        "  TECHNICAL QA:",
        qa_status
    )


    rows.append({

        "candidate_id":
            cid,

        "location_name":
            name,

        "site_group":
            row["site_group"],

        "lat":
            lat,

        "lng":
            lng,

        "source_site_id":
            row["source_site_id"],

        "source_type":
            row["source_type"],

        "source_industry":
            row["source_industry"],

        "gold_specific_corroboration_required":
            row[
                "gold_specific_corroboration_required"
            ],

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
            spectral.get(
                "ndvi"
            ),

        "bsi":
            spectral.get(
                "bsi"
            ),

        "mndwi":
            spectral.get(
                "mndwi"
            ),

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
            chip_file,

        "qa_status":
            qa_status,

        "qa_reason":
            qa_reason,

        "visual_review_status":
            "pending",

        "expert_review_status":
            "pending",

        "field_verification_status":
            "pending",

        "training_eligibility":
            "no",

        "include_in_v2":
            "no",
    })


    time.sleep(1)


# ============================================================
# SAVE QA
# ============================================================

qa = pd.DataFrame(
    rows
)


if len(qa) != 10:

    raise SystemExit(
        f"ERROR: expected 10 QA rows, found {len(qa)}."
    )


if (
    qa["training_eligibility"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: QA made a Batch-4 record training eligible."
    )


if (
    qa["include_in_v2"]
    .astype(str)
    .str.lower()
    .ne("no")
    .any()
):

    raise SystemExit(
        "CRITICAL: QA prematurely included a Batch-4 record."
    )


qa.to_csv(
    OUTPUT,
    index=False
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


if len(usable) == 0:

    raise SystemExit(
        "ERROR: no Batch-4 chips downloaded."
    )


cols = 2

rows_n = math.ceil(
    len(usable) / cols
)

tile = 320
caption = 145
cell_w = 455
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

draw = ImageDraw.Draw(
    sheet
)


try:

    title_font = ImageFont.truetype(
        "arialbd.ttf",
        21
    )

    text_font = ImageFont.truetype(
        "arial.ttf",
        15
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
        str(
            row["candidate_id"]
        ),
        fill="black",
        font=title_font
    )


    draw.text(
        (x, cy + 27),
        str(
            row["location_name"]
        )[:54],
        fill="black",
        font=text_font
    )


    draw.text(
        (x, cy + 50),
        "Expected: mining-related surface candidate",
        fill="black",
        font=text_font
    )


    draw.text(
        (x, cy + 73),
        "Source industry: "
        + str(
            row["source_industry"]
        )[:42],
        fill="black",
        font=text_font
    )


    draw.text(
        (x, cy + 96),
        "Date: "
        + str(
            row["chip_satellite_date"]
        ),
        fill="black",
        font=text_font
    )


    draw.text(
        (x, cy + 119),
        "Gold corroboration required: "
        + str(
            row["gold_specific_corroboration_required"]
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
print("BATCH 4 SATELLITE QA COMPLETE")
print("====================================================")
print()

print(
    qa[
        [
            "candidate_id",
            "location_name",
            "qa_status",
            "satellite_date",
            "research_valid_pixel_count",
            "research_scene_count",
            "cloud_percentage",
            "gold_specific_corroboration_required",
        ]
    ].to_string(
        index=False
    )
)

print()
print("QA STATUS COUNTS")

print(
    qa[
        "qa_status"
    ]
    .value_counts()
    .to_string()
)

print()
print("QA CSV:")
print(OUTPUT)

print()
print("CONTACT SHEET:")
print(SHEET)

print()
print("Master V2 modified: NO")
print("Ground Truth v1 modified: NO")
print("Automatic promotion: DISABLED")
print("Training eligibility remains NO")
print("include_in_v2 remains NO")
print("Gold status inferred from satellite: NO")
print("Legal status inferred from satellite: NO")

print()
print("V2 BATCH 4 SATELLITE QA: PASS")
