from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent

SITE_FILE = ROOT / "qgif_verified_sites.csv"
OUT_FILE = ROOT / "qgif_research_expansion_candidates.csv"

BACKEND = "http://localhost:5000"

REQUIRED = [
    "site_id",
    "location_name",
    "lat",
    "lng",
    "label",
    "verification_method",
    "verification_reference",
    "label_confidence",
    "date_start",
    "date_end",
]


def stable_id(row, observation):
    text = "|".join(
        [
            str(row["site_id"]),
            str(row["lat"]),
            str(row["lng"]),
            str(row["label"]),
            str(observation.get("satellite_date", "")),
            str(observation.get("sentinel_image_id", "")),
        ]
    )

    return "qgif_" + hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()[:20]


if not SITE_FILE.exists():
    raise SystemExit(
        "qgif_verified_sites.csv not found"
    )


sites = pd.read_csv(
    SITE_FILE
)

missing = [
    c
    for c in REQUIRED
    if c not in sites.columns
]

if missing:
    raise SystemExit(
        "Missing columns: " +
        ", ".join(missing)
    )


existing = pd.DataFrame()

if OUT_FILE.exists():
    existing = pd.read_csv(
        OUT_FILE,
        low_memory=False
    )


records = []

for i, row in sites.iterrows():

    label = str(
        row["label"]
    ).strip()

    if label not in {
        "mining",
        "not_mining"
    }:
        print(
            f"SKIP {i+1}: invalid label"
        )
        continue

    verification = str(
        row["verification_method"]
    ).strip()

    reference = str(
        row["verification_reference"]
    ).strip()

    if not verification or not reference:
        print(
            f"SKIP {i+1}: missing verification/provenance"
        )
        continue

    payload = {
        "lat": float(row["lat"]),
        "lng": float(row["lng"]),
        "name": str(
            row["location_name"]
        ),
        "radius": float(
            row.get(
                "radius_km",
                1
            )
            or 1
        ),
        "date_start": str(
            row["date_start"]
        ),
        "date_end": str(
            row["date_end"]
        ),
    }

    print()
    print(
        f"[{i+1}/{len(sites)}] "
        f"{payload['name']} "
        f"{payload['date_start']} → "
        f"{payload['date_end']}"
    )

    try:

        response = requests.post(
            BACKEND +
            "/research/spectral-sample",
            json=payload,
            timeout=180
        )

        result = response.json()

        if not result.get("ok"):
            print(
                "  ERROR:",
                result.get(
                    "error",
                    "unknown error"
                )
            )
            continue

        rid = stable_id(
            row,
            result
        )

        record = {
            "id": rid,

            "site_id":
                row["site_id"],

            "location_name":
                row["location_name"],

            "lat":
                row["lat"],

            "lng":
                row["lng"],

            "satellite_date":
                result.get(
                    "satellite_date"
                ),

            "label":
                label,

            "verification_method":
                verification,

            "verification_reference":
                reference,

            "label_confidence":
                row["label_confidence"],

            "source":
                result.get(
                    "data_source"
                ),

            "annotator":
                row.get(
                    "annotator",
                    "QGIF research team"
                ),

            "B2_blue":
                result.get(
                    "B2_blue"
                ),

            "B3_green":
                result.get(
                    "B3_green"
                ),

            "B4_red":
                result.get(
                    "B4_red"
                ),

            "B8_nir":
                result.get(
                    "B8_nir"
                ),

            "B11_swir1":
                result.get(
                    "B11_swir1"
                ),

            "B12_swir2":
                result.get(
                    "B12_swir2"
                ),

            "ndvi":
                result.get(
                    "ndvi"
                ),

            "bsi":
                result.get(
                    "bsi"
                ),

            "mndwi":
                result.get(
                    "mndwi"
                ),

            "iron_oxide":
                result.get(
                    "iron_oxide"
                ),

            "deg_gap":
                result.get(
                    "deg_gap"
                ),

            "sentinel_image_id":
                result.get(
                    "sentinel_image_id"
                ),

            "cloud_percentage":
                result.get(
                    "cloud_percentage"
                ),

            "requested_date_start":
                row["date_start"],

            "requested_date_end":
                row["date_end"],

            "radius_km":
                payload["radius"],

            "created_at":
                pd.Timestamp.utcnow().isoformat(),

            "notes":
                row.get(
                    "notes",
                    ""
                )
        }

        records.append(
            record
        )

        print(
            "  OK:",
            record["satellite_date"],
            "NDVI=",
            round(
                float(
                    record["ndvi"]
                ),
                4
            )
        )

        time.sleep(
            0.3
        )

    except Exception as exc:

        print(
            "  FAILED:",
            exc
        )


new = pd.DataFrame(
    records
)

if len(existing):
    combined = pd.concat(
        [
            existing,
            new
        ],
        ignore_index=True
    )
else:
    combined = new


if len(combined):

    combined = (
        combined
        .drop_duplicates(
            subset=[
                "site_id",
                "lat",
                "lng",
                "label",
                "satellite_date",
                "sentinel_image_id"
            ],
            keep="last"
        )
        .reset_index(
            drop=True
        )
    )


combined.to_csv(
    OUT_FILE,
    index=False
)


print()
print("=" * 60)
print("QGIF RESEARCH COLLECTION COMPLETE")
print("=" * 60)

print(
    "New observations:",
    len(new)
)

print(
    "Candidate dataset:",
    len(combined)
)

if len(combined):

    print(
        "Mining:",
        int(
            (
                combined["label"]
                == "mining"
            ).sum()
        )
    )

    print(
        "Not mining:",
        int(
            (
                combined["label"]
                == "not_mining"
            ).sum()
        )
    )

print(
    "Saved:",
    OUT_FILE
)

print()
print(
    "These remain CANDIDATES until provenance review is completed."
)
