from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent

MANIFEST = ROOT / "terraguard_ground_truth_split_manifest.csv"

OUTPUT = ROOT / "terraguard_ground_truth_features.csv"

BACKEND = "http://localhost:5000"

FEATURES = [
    "ndvi",
    "bsi",
    "mndwi",
    "iron_oxide",
    "deg_gap",
]

BANDS = [
    "B2_blue",
    "B3_green",
    "B4_red",
    "B8_nir",
    "B11_swir1",
    "B12_swir2",
]


def stable_sample_id(row, result):
    text = "|".join([
        str(row["ground_truth_id"]),
        str(row["site_group"]),
        str(row["lat"]),
        str(row["lng"]),
        str(row["ground_truth_label"]),
        str(row["split"]),
        str(result.get("satellite_date", "")),
        str(result.get("sentinel_image_id", "")),
    ])

    return (
        "tg2_" +
        hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()[:24]
    )


def valid_number(value):
    try:
        number = float(value)
        return pd.notna(number)
    except Exception:
        return False


if not MANIFEST.exists():
    raise SystemExit(
        "Missing terraguard_ground_truth_split_manifest.csv"
    )


data = pd.read_csv(MANIFEST)

required = [
    "ground_truth_id",
    "site_group",
    "location_name",
    "lat",
    "lng",
    "ground_truth_label",
    "review_status",
    "confidence",
    "date_start",
    "date_end",
    "radius_km",
    "include_in_training",
    "split",
]

missing = [
    c for c in required
    if c not in data.columns
]

if missing:
    raise SystemExit(
        "Missing required columns: " +
        ", ".join(missing)
    )


# Only independently verified records may be collected.
eligible = data[
    (data["include_in_training"].astype(str).str.lower() == "yes")
    &
    (data["review_status"].astype(str).str.lower() == "verified")
    &
    (data["ground_truth_label"].isin([
        "mining",
        "not_mining"
    ]))
    &
    (data["split"].isin([
        "train",
        "validation",
        "test"
    ]))
].copy()


print()
print("====================================================")
print("TERRAGUARD GROUND TRUTH V2 FEATURE COLLECTION")
print("====================================================")
print("Eligible ground-truth records:", len(eligible))

print()
print(
    eligible.groupby(
        ["split", "ground_truth_label"]
    ).size()
)


existing = pd.DataFrame()

if OUTPUT.exists():
    try:
        existing = pd.read_csv(
            OUTPUT,
            low_memory=False
        )
    except Exception:
        existing = pd.DataFrame()


records = []


for number, (_, row) in enumerate(
    eligible.iterrows(),
    start=1
):

    print()
    print(
        f"[{number}/{len(eligible)}] "
        f"{row['location_name']}"
    )

    print(
        f"  label={row['ground_truth_label']} "
        f"split={row['split']} "
        f"group={row['site_group']}"
    )

    print(
        f"  requested window: "
        f"{row['date_start']} -> {row['date_end']}"
    )

    payload = {
        "lat": float(row["lat"]),
        "lng": float(row["lng"]),
        "name": str(row["location_name"]),
        "radius": float(
            row["radius_km"]
            if pd.notna(row["radius_km"])
            else 0.25
        ),
        "date_start": str(row["date_start"]),
        "date_end": str(row["date_end"]),
    }

    try:

        response = requests.post(
            BACKEND + "/research/spectral-sample",
            json=payload,
            timeout=180,
        )

        if response.status_code != 200:
            print(
                "  HTTP ERROR:",
                response.status_code,
                response.text[:300]
            )
            continue

        result = response.json()

        if not result.get("ok"):
            print(
                "  BACKEND ERROR:",
                result.get(
                    "error",
                    "unknown error"
                )
            )
            continue


        # -----------------------------------------
        # Validate all five required model features
        # -----------------------------------------

        bad_features = [
            f for f in FEATURES
            if not valid_number(
                result.get(f)
            )
        ]

        if bad_features:
            print(
                "  SKIP: missing/invalid features:",
                ", ".join(bad_features)
            )
            continue


        # -----------------------------------------
        # Check satellite date belongs to requested
        # ground-truth validity window
        # -----------------------------------------

        satellite_date = result.get(
            "satellite_date"
        )

        if not satellite_date:
            print(
                "  SKIP: no satellite_date returned"
            )
            continue


        sat_dt = pd.to_datetime(
            satellite_date,
            errors="coerce"
        )

        start_dt = pd.to_datetime(
            row["date_start"],
            errors="coerce"
        )

        end_dt = pd.to_datetime(
            row["date_end"],
            errors="coerce"
        )

        if pd.isna(sat_dt):
            print(
                "  SKIP: invalid satellite date:",
                satellite_date
            )
            continue


        if (
            pd.notna(start_dt)
            and sat_dt < start_dt
        ):
            print(
                "  SKIP: satellite image is before "
                "ground-truth window"
            )
            continue


        if (
            pd.notna(end_dt)
            and sat_dt > end_dt
        ):
            print(
                "  SKIP: satellite image is after "
                "ground-truth window"
            )
            continue


        sample_id = stable_sample_id(
            row,
            result
        )


        record = {
            "sample_id": sample_id,

            "ground_truth_id":
                row["ground_truth_id"],

            "site_group":
                row["site_group"],

            "location_name":
                row["location_name"],

            "lat":
                row["lat"],

            "lng":
                row["lng"],

            "label":
                row["ground_truth_label"],

            "split":
                row["split"],

            "confidence":
                row["confidence"],

            "satellite_date":
                satellite_date,

            "sentinel_image_id":
                result.get(
                    "sentinel_image_id"
                ),

            "cloud_percentage":
                result.get(
                    "cloud_percentage"
                ),

            "research_valid_pixel_count":
                result.get(
                    "research_valid_pixel_count"
                ),

            "research_scene_count":
                result.get(
                    "research_scene_count"
                ),

            "research_cloud_mask":
                result.get(
                    "research_cloud_mask"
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
                float(
                    result["ndvi"]
                ),

            "bsi":
                float(
                    result["bsi"]
                ),

            "mndwi":
                float(
                    result["mndwi"]
                ),

            "iron_oxide":
                float(
                    result["iron_oxide"]
                ),

            "deg_gap":
                float(
                    result["deg_gap"]
                ),

            "requested_date_start":
                row["date_start"],

            "requested_date_end":
                row["date_end"],

            "radius_km":
                row["radius_km"],

            "source_type":
                row.get(
                    "source_type",
                    ""
                ),

            "source_reference":
                row.get(
                    "source_reference",
                    ""
                ),
        }


        records.append(record)


        print(
            "  OK:",
            satellite_date,
            "| NDVI=",
            round(record["ndvi"], 4),
            "| BSI=",
            round(record["bsi"], 4),
            "| MNDWI=",
            round(record["mndwi"], 4),
            "| Iron=",
            round(record["iron_oxide"], 4),
            "| Gap=",
            round(record["deg_gap"], 4),
        )


        time.sleep(0.4)


    except Exception as exc:

        print(
            "  FAILED:",
            str(exc)
        )


new = pd.DataFrame(records)


if len(existing):
    combined = pd.concat(
        [existing, new],
        ignore_index=True
    )
else:
    combined = new


if len(combined):

    combined = (
        combined
        .drop_duplicates(
            subset=[
                "ground_truth_id",
                "site_group",
                "satellite_date",
                "sentinel_image_id",
            ],
            keep="last",
        )
        .reset_index(drop=True)
    )


combined.to_csv(
    OUTPUT,
    index=False
)


print()
print("====================================================")
print("COLLECTION COMPLETE")
print("====================================================")

print(
    "New valid samples:",
    len(new)
)

print(
    "Total stored samples:",
    len(combined)
)


if len(combined):

    print()
    print("=== SAMPLE BALANCE ===")

    print(
        combined.groupby(
            ["split", "label"]
        ).size()
    )


    print()
    print("=== SITE GROUP LEAKAGE CHECK ===")

    leakage = (
        combined
        .groupby("site_group")["split"]
        .nunique()
    )

    leaked = leakage[
        leakage > 1
    ]

    if len(leaked) == 0:
        print(
            "PASS - no site_group occurs "
            "in multiple splits."
        )
    else:
        print(
            "FAIL - leakage detected:"
        )
        print(leaked)


print()
print(
    "Output:",
    OUTPUT
)

print()
print(
    "IMPORTANT: Do not train yet. "
    "First inspect feature quality and "
    "increase the number of independent "
    "satellite samples."
)
