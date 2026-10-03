from __future__ import annotations

import base64
import hashlib
import io
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from PIL import Image


ROOT = Path(__file__).resolve().parent

RESULT_DIR = ROOT / "stage_b_results"
INPUT = RESULT_DIR / "stage_b_clean_dataset.csv"

OUT = RESULT_DIR / "stage_b_image_dataset.csv"
FAIL = RESULT_DIR / "stage_b_image_collection_failures.csv"

IMAGE_DIR = RESULT_DIR / "image_chips"
IMAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BACKEND = "http://localhost:5000"

session = requests.Session()


# ============================================================
# LOAD STAGE-B DATA
# ============================================================

if not INPUT.exists():
    raise SystemExit(
        f"Missing: {INPUT}"
    )

df = pd.read_csv(
    INPUT,
    low_memory=False
)

required = [
    "site_id",
    "location_name",
    "lat",
    "lng",
    "satellite_date",
    "label",
    "sentinel_image_id",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise SystemExit(
        "Missing columns: "
        + ", ".join(missing)
    )


print()
print("Stage-B observations:", len(df))


# ============================================================
# HELPERS
# ============================================================

def safe_name(text):
    return (
        str(text)
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("(", "")
        .replace(")", "")
    )


def next_day(date_string):

    dt = datetime.strptime(
        str(date_string),
        "%Y-%m-%d"
    )

    return (
        dt
        + timedelta(days=1)
    ).strftime("%Y-%m-%d")


def make_id(row):

    text = "|".join(
        [
            str(row["site_id"]),
            str(row["satellite_date"]),
            str(row["sentinel_image_id"]),
            str(row["lat"]),
            str(row["lng"]),
        ]
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:16]


# ============================================================
# COLLECT
# ============================================================

records = []
failures = []

for idx, row in df.iterrows():

    site = str(
        row["site_id"]
    )

    expected_date = str(
        row["satellite_date"]
    )

    expected_image = str(
        row["sentinel_image_id"]
    )

    start_date = expected_date
    end_date = next_day(
        expected_date
    )

    payload = {
        "lat": float(
            row["lat"]
        ),

        "lng": float(
            row["lng"]
        ),

        "name": str(
            row["location_name"]
        ),

        "radius": 1,

        "date_start":
            start_date,

        "date_end":
            end_date,
    }

    print()
    print(
        f"[{idx+1}/{len(df)}] "
        f"{site} "
        f"{expected_date}"
    )

    try:

        response = session.post(
            BACKEND
            + "/research/image-chip",

            json=payload,

            timeout=180,
        )

        result = response.json()

        if not result.get("ok"):

            raise RuntimeError(
                result.get(
                    "error",
                    "image endpoint failed"
                )
            )


        returned_date = str(
            result.get(
                "satellite_date",
                ""
            )
        )

        returned_image = str(
            result.get(
                "sentinel_image_id",
                ""
            )
        )


        # ====================================================
        # STRICT DATE MATCH
        # ====================================================

        if returned_date != expected_date:

            raise RuntimeError(
                "DATE_MISMATCH "
                f"expected={expected_date} "
                f"returned={returned_date}"
            )


        # ====================================================
        # STRICT SENTINEL IMAGE MATCH
        # ====================================================

        if (
            expected_image
            and
            expected_image.lower()
            != "nan"
            and
            returned_image
            and
            returned_image
            != expected_image
        ):

            raise RuntimeError(
                "IMAGE_ID_MISMATCH "
                f"expected={expected_image} "
                f"returned={returned_image}"
            )


        thumb_url = result.get(
            "thumbnail_url"
        )

        if not thumb_url:

            raise RuntimeError(
                "No thumbnail_url returned"
            )


        # ====================================================
        # DOWNLOAD ACTUAL GEE PNG
        # ====================================================

        img_response = session.get(
            thumb_url,
            timeout=180,
        )

        img_response.raise_for_status()

        png_bytes = (
            img_response.content
        )

        if len(png_bytes) < 100:

            raise RuntimeError(
                "Downloaded image is too small"
            )


        # ====================================================
        # VALIDATE PNG / DIMENSIONS
        # ====================================================

        with Image.open(
            io.BytesIO(
                png_bytes
            )
        ) as img:

            img.load()

            width, height = img.size

            mode = img.mode

            if (
                width != 64
                or
                height != 64
            ):

                raise RuntimeError(
                    "IMAGE_SIZE_MISMATCH "
                    f"expected=64x64 "
                    f"returned={width}x{height}"
                )


        # ====================================================
        # SAVE LOCAL PNG
        # ====================================================

        rid = make_id(
            row
        )

        filename = (
            f"{safe_name(site)}_"
            f"{expected_date}_"
            f"{rid}.png"
        )

        image_path = (
            IMAGE_DIR
            / filename
        )

        image_path.write_bytes(
            png_bytes
        )


        # ====================================================
        # SHA256
        # ====================================================

        sha256 = hashlib.sha256(
            png_bytes
        ).hexdigest()


        # ====================================================
        # BASE64 DATA URL
        # ====================================================

        tile_image = (
            "data:image/png;base64,"
            +
            base64.b64encode(
                png_bytes
            ).decode("ascii")
        )


        # ====================================================
        # COPY ORIGINAL SPECTRAL RECORD
        # ====================================================

        record = row.to_dict()

        record.update({

            "tile_image":
                tile_image,

            "tile_image_path":
                str(
                    image_path
                    .relative_to(ROOT)
                ),

            "tile_image_sha256":
                sha256,

            "tile_width":
                width,

            "tile_height":
                height,

            "tile_mode":
                mode,

            "tile_channels":
                "B11_SWIR1,B8_NIR,B4_RED",

            "image_data_source":
                result.get(
                    "data_source"
                ),

            "image_satellite_date":
                returned_date,

            "image_sentinel_image_id":
                returned_image,

            "image_cloud_percentage":
                result.get(
                    "cloud_percentage"
                ),

            "image_match_status":
                "EXACT_MATCH",

        })

        records.append(
            record
        )

        print(
            "  OK",
            returned_date,
            returned_image,
            f"{width}x{height}",
            f"{len(png_bytes)} bytes"
        )


    except Exception as exc:

        print(
            "  FAILED:",
            exc
        )

        failures.append({

            "site_id":
                site,

            "location_name":
                row["location_name"],

            "lat":
                row["lat"],

            "lng":
                row["lng"],

            "label":
                row["label"],

            "expected_date":
                expected_date,

            "expected_image_id":
                expected_image,

            "error":
                str(exc),
        })


    time.sleep(
        0.25
    )


# ============================================================
# SAVE DATASET
# ============================================================

image_df = pd.DataFrame(
    records
)

failure_df = pd.DataFrame(
    failures
)

image_df.to_csv(
    OUT,
    index=False
)

failure_df.to_csv(
    FAIL,
    index=False
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print()
print("=" * 74)
print(
    "QGIF STAGE-B IMAGE COLLECTION COMPLETE"
)
print("=" * 74)

print(
    "Requested observations:",
    len(df)
)

print(
    "Exact matched images:",
    len(image_df)
)

print(
    "Failed:",
    len(failure_df)
)


if len(image_df):

    print(
        "Mining images:",
        int(
            (
                image_df["label"]
                == "mining"
            ).sum()
        )
    )

    print(
        "Not-mining images:",
        int(
            (
                image_df["label"]
                == "not_mining"
            ).sum()
        )
    )

    print(
        "Unique sites:",
        image_df[
            "site_id"
        ].nunique()
    )

    print(
        "Unique image hashes:",
        image_df[
            "tile_image_sha256"
        ].nunique()
    )

    print(
        "Exact-match status:",
        image_df[
            "image_match_status"
        ].value_counts().to_dict()
    )


print()
print(
    "Dataset:",
    OUT
)

print(
    "Images:",
    IMAGE_DIR
)

print(
    "Failures:",
    FAIL
)

print()


# ============================================================
# RESEARCH SAFETY CHECK
# ============================================================

if len(image_df) == len(df):

    print(
        "STATUS: COMPLETE — all Stage-B observations "
        "have exact date/image matched chips."
    )

else:

    print(
        "STATUS: INCOMPLETE — do NOT silently replace failed images."
    )

    print(
        "Review stage_b_image_collection_failures.csv."
    )
