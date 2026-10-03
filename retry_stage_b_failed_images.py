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
R = ROOT / "stage_b_results"

FAIL_FILE = R / "stage_b_image_collection_failures.csv"
DATA_FILE = R / "stage_b_image_dataset.csv"
SPECTRAL_FILE = R / "stage_b_clean_dataset.csv"
IMAGE_DIR = R / "image_chips"

BACKEND = "http://localhost:5000"

failures = pd.read_csv(FAIL_FILE)
existing = pd.read_csv(DATA_FILE, low_memory=False)
spectral = pd.read_csv(SPECTRAL_FILE, low_memory=False)

session = requests.Session()

recovered = []
still_failed = []

print("=" * 70)
print("QGIF FAILED IMAGE RECOVERY")
print("=" * 70)
print("Failures to recover:", len(failures))


def next_day(d):
    return (
        datetime.strptime(str(d), "%Y-%m-%d")
        + timedelta(days=1)
    ).strftime("%Y-%m-%d")


for _, f in failures.iterrows():

    site = str(f["site_id"])
    date = str(f["expected_date"])
    expected_id = str(f["expected_image_id"])

    print()
    print(f"Recovering: {site} {date}")

    source_rows = spectral[
        (spectral["site_id"].astype(str) == site) &
        (spectral["satellite_date"].astype(str) == date)
    ]

    if expected_id and expected_id.lower() != "nan":
        exact = source_rows[
            source_rows["sentinel_image_id"].astype(str)
            == expected_id
        ]

        if len(exact):
            source_rows = exact

    if source_rows.empty:
        print("  FAILED: original spectral record not found")
        still_failed.append(f.to_dict())
        continue

    row = source_rows.iloc[0]

    payload = {
        "lat": float(row["lat"]),
        "lng": float(row["lng"]),
        "name": str(row["location_name"]),
        "radius": 1,
        "date_start": date,
        "date_end": next_day(date),
    }

    success = False
    last_error = None

    for attempt in range(1, 6):

        try:
            print(f"  Attempt {attempt}/5...")

            resp = session.post(
                BACKEND + "/research/image-chip",
                json=payload,
                timeout=180,
            )

            result = resp.json()

            if not result.get("ok"):
                raise RuntimeError(
                    result.get("error", "endpoint failed")
                )

            returned_date = str(
                result.get("satellite_date", "")
            )

            returned_id = str(
                result.get("sentinel_image_id", "")
            )

            if returned_date != date:
                raise RuntimeError(
                    f"DATE_MISMATCH expected={date} returned={returned_date}"
                )

            if (
                expected_id
                and expected_id.lower() != "nan"
                and returned_id != expected_id
            ):
                raise RuntimeError(
                    f"IMAGE_ID_MISMATCH expected={expected_id} returned={returned_id}"
                )

            url = result.get("thumbnail_url")

            if not url:
                raise RuntimeError("thumbnail_url missing")

            img_resp = session.get(
                url,
                timeout=180,
            )

            img_resp.raise_for_status()

            png = img_resp.content

            with Image.open(io.BytesIO(png)) as im:
                im.load()

                if im.size != (64, 64):
                    raise RuntimeError(
                        f"IMAGE_SIZE_MISMATCH {im.size}"
                    )

                width, height = im.size
                mode = im.mode

            sha = hashlib.sha256(
                png
            ).hexdigest()

            filename = (
                f"{site}_{date}_"
                f"{sha[:16]}.png"
            )

            path = IMAGE_DIR / filename
            path.write_bytes(png)

            rec = row.to_dict()

            rec.update({
                "tile_image":
                    "data:image/png;base64,"
                    + base64.b64encode(png).decode("ascii"),

                "tile_image_path":
                    str(path.relative_to(ROOT)),

                "tile_image_sha256":
                    sha,

                "tile_width":
                    width,

                "tile_height":
                    height,

                "tile_mode":
                    mode,

                "tile_channels":
                    "B11_SWIR1,B8_NIR,B4_RED",

                "image_data_source":
                    result.get("data_source"),

                "image_satellite_date":
                    returned_date,

                "image_sentinel_image_id":
                    returned_id,

                "image_cloud_percentage":
                    result.get("cloud_percentage"),

                "image_match_status":
                    "EXACT_MATCH",
            })

            recovered.append(rec)

            print(
                "  RECOVERED:",
                returned_date,
                returned_id,
                f"{width}x{height}",
                f"{len(png)} bytes"
            )

            success = True
            break

        except Exception as e:

            last_error = str(e)
            print("  Retry error:", last_error)

            time.sleep(
                2 * attempt
            )

    if not success:

        x = f.to_dict()
        x["retry_error"] = last_error
        still_failed.append(x)


# ------------------------------------------------------------
# APPEND SAFELY
# ------------------------------------------------------------

if recovered:

    combined = pd.concat(
        [
            existing,
            pd.DataFrame(recovered)
        ],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset=[
            "site_id",
            "satellite_date",
            "sentinel_image_id"
        ],
        keep="last"
    ).reset_index(drop=True)

else:

    combined = existing.copy()


combined.to_csv(
    DATA_FILE,
    index=False
)

pd.DataFrame(
    still_failed
).to_csv(
    FAIL_FILE,
    index=False
)


print()
print("=" * 70)
print("FINAL STAGE-B IMAGE STATUS")
print("=" * 70)

print("Total exact images:", len(combined))
print(
    "Mining:",
    int((combined["label"] == "mining").sum())
)
print(
    "Not mining:",
    int((combined["label"] == "not_mining").sum())
)
print(
    "Unique sites:",
    combined["site_id"].nunique()
)
print(
    "Unique image hashes:",
    combined["tile_image_sha256"].nunique()
)
print(
    "Remaining failures:",
    len(still_failed)
)

if len(combined) == 37 and len(still_failed) == 0:
    print()
    print("STATUS: COMPLETE — 37/37 exact image matches.")
else:
    print()
    print("STATUS: recovery still incomplete.")
