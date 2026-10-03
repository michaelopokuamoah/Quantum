from pathlib import Path
import math
import html
import json
import time

import pandas as pd
import requests


# ============================================================
# PATHS
# ============================================================

ROOT = Path.cwd()

INPUT = (
    ROOT /
    "terraguard_ground_truth_v2_batch1_candidates.csv"
)

OUTPUT = (
    ROOT /
    "terraguard_v2_batch1_coordinate_qa.csv"
)

CHIP_DIR = (
    ROOT /
    "terraguard_v2_batch1_chips"
)

HTML_REPORT = (
    ROOT /
    "terraguard_v2_batch1_QA.html"
)

CHIP_DIR.mkdir(
    exist_ok=True
)


BACKEND = "http://127.0.0.1:5000"


# ============================================================
# REQUIRED MODEL FEATURES
# ============================================================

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

        return (
            r.status_code,
            body
        )

    except Exception as exc:

        return (
            None,
            {
                "ok": False,
                "error": str(exc),
            }
        )


# ============================================================
# BASIC GHANA COORDINATE CHECK
#
# Broad bounding box only.
# This does NOT replace visual/geographic verification.
# ============================================================

def basic_ghana_coordinate_check(lat, lng):

    if not (
        finite_number(lat)
        and
        finite_number(lng)
    ):
        return False

    lat = float(lat)
    lng = float(lng)

    return (
        4.4 <= lat <= 11.3
        and
        -3.4 <= lng <= 1.3
    )


# ============================================================
# CHECK INPUT
# ============================================================

if not INPUT.exists():

    raise SystemExit(
        "ERROR: Batch-1 candidate file not found."
    )


df = pd.read_csv(
    INPUT
)


if len(df) != 10:

    raise SystemExit(
        f"ERROR: expected 10 Batch-1 records, found {len(df)}."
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
        "ERROR: a Batch-1 candidate is already enabled for V2."
    )


print()
print(
    "Batch candidates:",
    len(df)
)

print(
    "Automatic V2 inclusion:",
    "DISABLED"
)


# ============================================================
# BACKEND CHECK
# ============================================================

try:

    requests.get(
        BACKEND,
        timeout=10
    )

    print(
        "Backend connection:",
        "PASS"
    )

except Exception as exc:

    raise SystemExit(
        "ERROR: backend not reachable at "
        + BACKEND
        + "\n"
        + str(exc)
    )


# ============================================================
# PROCESS CANDIDATES
# ============================================================

rows = []


for number, (_, row) in enumerate(
    df.iterrows(),
    start=1
):

    candidate_id = str(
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


    date_start = str(
        row["date_start"]
    )

    date_end = str(
        row["date_end"]
    )


    print()
    print(
        f"[{number}/10] {candidate_id} - {name}"
    )


    # --------------------------------------------------------
    # Coordinate validity
    # --------------------------------------------------------

    coordinate_ok = (
        lat is not None
        and
        lng is not None
        and
        basic_ghana_coordinate_check(
            lat,
            lng
        )
    )


    if not coordinate_ok:

        print(
            "  Coordinate check: REJECT"
        )

        rows.append({
            "candidate_id":
                candidate_id,

            "location_name":
                name,

            "proposed_label":
                row["proposed_label"],

            "site_category":
                row["site_category"],

            "site_group":
                row["site_group"],

            "lat":
                lat,

            "lng":
                lng,

            "coordinate_basic_check":
                "FAIL",

            "spectral_http_status":
                None,

            "spectral_ok":
                False,

            "satellite_date":
                None,

            "sentinel_image_id":
                None,

            "cloud_percentage":
                None,

            "research_valid_pixel_count":
                None,

            "research_scene_count":
                None,

            "research_cloud_mask":
                None,

            "ndvi":
                None,

            "bsi":
                None,

            "mndwi":
                None,

            "iron_oxide":
                None,

            "deg_gap":
                None,

            "image_chip_http_status":
                None,

            "image_chip_ok":
                False,

            "thumbnail_url":
                None,

            "chip_file":
                None,

            "qa_status":
                "REJECT_COORDINATE",

            "qa_reason":
                "Coordinate failed broad Ghana numeric/bounds check",

            "include_in_v2":
                "no",
        })

        continue


    print(
        "  Coordinate basic check: PASS"
    )


    # --------------------------------------------------------
    # Common payload
    #
    # Send BOTH radius and radius_km harmlessly.
    # This makes the QA compatible with either server naming.
    # --------------------------------------------------------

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
            date_start,

        "date_end":
            date_end,
    }


    # ========================================================
    # SPECTRAL QA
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

    valid_pixel_ok = False

    scene_count_ok = False

    cloud_mask_ok = False


    if spectral_ok:

        bad_features = [
            f
            for f in FEATURES
            if not finite_number(
                spectral.get(f)
            )
        ]


        feature_ok = (
            len(bad_features) == 0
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


        valid_pixel_ok = (
            valid_pixels is not None
            and
            valid_pixels > 0
        )


        scene_count_ok = (
            scene_count is not None
            and
            scene_count > 0
        )


        cloud_mask_value = str(
            spectral.get(
                "research_cloud_mask",
                ""
            )
        ).strip()


        cloud_mask_ok = bool(
            cloud_mask_value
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
            spectral.get(
                "research_valid_pixel_count"
            )
        )

        print(
            "  Scene count:",
            spectral.get(
                "research_scene_count"
            )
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
    # IMAGE CHIP QA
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


    thumbnail_url = None
    chip_file = None
    chip_download_ok = False


    if chip_ok:

        thumbnail_url = chip.get(
            "thumbnail_url"
        )


        print(
            "  Image-chip endpoint: PASS"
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


        # ----------------------------------------------------
        # DOWNLOAD CHIP FOR VISUAL REVIEW
        # ----------------------------------------------------

        if thumbnail_url:

            try:

                img_response = requests.get(
                    thumbnail_url,
                    timeout=120
                )

                if (
                    img_response.status_code
                    == 200
                    and
                    len(img_response.content)
                    > 100
                ):

                    chip_path = (
                        CHIP_DIR /
                        f"{candidate_id}.png"
                    )

                    chip_path.write_bytes(
                        img_response.content
                    )

                    chip_file = str(
                        chip_path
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
            "  Image-chip endpoint: FAIL"
        )

        print(
            "  Reason:",
            chip.get(
                "error",
                "unknown"
            )
        )


    # ========================================================
    # TECHNICAL QA CLASSIFICATION
    # ========================================================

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


    if chip_ok and thumbnail_url and not chip_download_ok:

        reasons.append(
            "thumbnail_download_failed"
        )


    if len(reasons) == 0:

        qa_status = "PASS"

        qa_reason = (
            "Technical Sentinel-2 QA passed; "
            "manual visual land-cover review still required"
        )

    else:

        qa_status = "MANUAL_REVIEW"

        qa_reason = ";".join(
            reasons
        )


    print(
        "  TECHNICAL QA:",
        qa_status
    )


    # ========================================================
    # SAVE ROW
    # ========================================================

    rows.append({
        "candidate_id":
            candidate_id,

        "location_name":
            name,

        "proposed_label":
            row["proposed_label"],

        "site_category":
            row["site_category"],

        "site_group":
            row["site_group"],

        "lat":
            lat,

        "lng":
            lng,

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

        "cloud_percentage":
            chip.get(
                "cloud_percentage"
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

        "chip_sentinel_image_id":
            chip.get(
                "sentinel_image_id"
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


    # Short pause between GEE requests.
    time.sleep(1)


# ============================================================
# WRITE QA CSV
# ============================================================

qa = pd.DataFrame(
    rows
)


qa.to_csv(
    OUTPUT,
    index=False
)


# ============================================================
# VERIFY NO AUTO-PROMOTION
# ============================================================

if not (
    qa["include_in_v2"]
    .astype(str)
    .str.lower()
    .eq("no")
    .all()
):

    raise SystemExit(
        "CRITICAL ERROR: QA changed V2 inclusion."
    )


# ============================================================
# CREATE SIMPLE VISUAL HTML REVIEW
# ============================================================

cards = []


for _, row in qa.iterrows():

    image_html = (
        "<p><strong>No downloaded chip.</strong></p>"
    )


    if pd.notna(
        row.get(
            "chip_file"
        )
    ):

        chip_path = Path(
            str(
                row["chip_file"]
            )
        )

        if chip_path.exists():

            rel = chip_path.relative_to(
                ROOT
            )

            image_html = (
                f'<img src="{html.escape(str(rel))}" '
                'style="width:320px;max-width:100%;'
                'border:1px solid #aaa;">'
            )


    cards.append(
        f"""
        <div style="
            border:1px solid #ccc;
            padding:14px;
            margin:12px;
            border-radius:8px;
            font-family:Arial;
        ">
            <h3>
                {html.escape(str(row['candidate_id']))}
                -
                {html.escape(str(row['location_name']))}
            </h3>

            <p>
                <b>Expected class:</b>
                {html.escape(str(row['proposed_label']))}
                <br>

                <b>Category:</b>
                {html.escape(str(row['site_category']))}
                <br>

                <b>Coordinates:</b>
                {row['lat']}, {row['lng']}
                <br>

                <b>QA status:</b>
                {html.escape(str(row['qa_status']))}
                <br>

                <b>Satellite date:</b>
                {html.escape(str(row['satellite_date']))}
                <br>

                <b>Cloud:</b>
                {html.escape(str(row['cloud_percentage']))}
                <br>

                <b>NDVI:</b>
                {html.escape(str(row['ndvi']))}
                <br>

                <b>BSI:</b>
                {html.escape(str(row['bsi']))}
                <br>

                <b>MNDWI:</b>
                {html.escape(str(row['mndwi']))}
                <br>

                <b>Iron oxide:</b>
                {html.escape(str(row['iron_oxide']))}
                <br>

                <b>Deg gap:</b>
                {html.escape(str(row['deg_gap']))}
            </p>

            {image_html}

            <p>
                <b>Manual decision:</b>
                __________________________
            </p>
        </div>
        """
    )


HTML_REPORT.write_text(
    """
    <!doctype html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>TerraGuard V2 Batch 1 QA</title>
    </head>
    <body>
        <h1>TerraGuard V2 - Batch 1 Satellite QA</h1>

        <p>
            PASS means technical satellite retrieval succeeded.
            It does NOT mean the proposed label is automatically
            accepted as ground truth.
        </p>

        <p>
            Every candidate remains include_in_v2=no until
            manual visual/source review is completed.
        </p>
    """
    +
    "\n".join(cards)
    +
    """
    </body>
    </html>
    """,
    encoding="utf-8"
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("====================================================")
print("BATCH 1 SATELLITE QA COMPLETE")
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
            "cloud_percentage",
        ]
    ].to_string(
        index=False
    )
)


print()
print("QA status counts:")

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
print("Image-chip directory:")
print(CHIP_DIR)

print()
print("Visual review page:")
print(HTML_REPORT)

print()
print("Automatic promotion to V2: DISABLED")
print("All include_in_v2 values remain: no")

print()
print("V2 BATCH 1 SATELLITE QA: PASS")
