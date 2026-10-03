import requests
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "terraguard_replacement_coordinate_diagnostics.csv"

BACKEND = "http://localhost:5000"

tests = [
    {
        "candidate": "damang_modern_official_location",
        "type": "mining",
        "lat": 5.5226083,
        "lng": -1.850475,
        "radius": 0.40,
        "date_start": "2017-01-01",
        "date_end": "2018-12-31",
    },

    {
        "candidate": "volta_geonames_100m",
        "type": "water_control",
        "lat": 7.40057,
        "lng": 0.19472,
        "radius": 0.10,
        "date_start": "2024-01-01",
        "date_end": "2026-09-12",
    },

    {
        "candidate": "volta_geonames_200m",
        "type": "water_control",
        "lat": 7.40057,
        "lng": 0.19472,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-12",
    },

    {
        "candidate": "volta_ecmwf_100m",
        "type": "water_control",
        "lat": 6.5597,
        "lng": 0.0292,
        "radius": 0.10,
        "date_start": "2024-01-01",
        "date_end": "2026-09-12",
    },

    {
        "candidate": "volta_ecmwf_200m",
        "type": "water_control",
        "lat": 6.5597,
        "lng": 0.0292,
        "radius": 0.20,
        "date_start": "2024-01-01",
        "date_end": "2026-09-12",
    },
]


rows = []

print()
print("====================================================")
print("TERRAGUARD REPLACEMENT COORDINATE TEST")
print("====================================================")


for test in tests:

    print()
    print("--------------------------------------------")
    print(test["candidate"])
    print(
        f"{test['lat']}, {test['lng']} "
        f"radius={test['radius']} km"
    )
    print("--------------------------------------------")

    payload = {
        "lat": test["lat"],
        "lng": test["lng"],
        "name": test["candidate"],
        "radius": test["radius"],
        "date_start": test["date_start"],
        "date_end": test["date_end"],
    }

    try:

        r = requests.post(
            BACKEND + "/research/spectral-sample",
            json=payload,
            timeout=180,
        )

        if r.status_code != 200:

            print(
                "HTTP ERROR:",
                r.status_code,
                r.text[:500]
            )

            continue


        result = r.json()

        if not result.get("ok"):

            print(
                "BACKEND ERROR:",
                result.get("error")
            )

            continue


        ndvi = result.get("ndvi")
        mndwi = result.get("mndwi")
        bsi = result.get("bsi")
        iron = result.get("iron_oxide")
        b2 = result.get("B2_blue")
        valid = result.get(
            "research_valid_pixel_count"
        )


        # Simple diagnostic only.
        # These are NOT training labels.
        if test["type"] == "water_control":

            if (
                mndwi is not None
                and mndwi > 0.10
                and ndvi is not None
                and ndvi < 0.15
            ):
                status = "STRONG_WATER_CANDIDATE"

            elif (
                mndwi is not None
                and mndwi > 0
            ):
                status = "POSSIBLE_WATER_CANDIDATE"

            else:
                status = "REJECT_AS_OPEN_WATER"

        else:

            if (
                iron is not None
                and b2 is not None
                and abs(float(b2)) > 1e-6
            ):
                status = "VALID_MINING_SPECTRAL_SAMPLE"
            else:
                status = "REVIEW_MINING_SAMPLE"


        row = {
            "candidate":
                test["candidate"],

            "type":
                test["type"],

            "lat":
                test["lat"],

            "lng":
                test["lng"],

            "radius_km":
                test["radius"],

            "satellite_date":
                result.get(
                    "satellite_date"
                ),

            "sentinel_image_id":
                result.get(
                    "sentinel_image_id"
                ),

            "cloud_percentage":
                result.get(
                    "cloud_percentage"
                ),

            "valid_pixels":
                valid,

            "B2_blue":
                b2,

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

            "ndvi":
                ndvi,

            "bsi":
                bsi,

            "mndwi":
                mndwi,

            "iron_oxide":
                iron,

            "deg_gap":
                result.get(
                    "deg_gap"
                ),

            "diagnostic_status":
                status,
        }


        rows.append(row)


        print(
            "date=",
            row["satellite_date"]
        )

        print(
            "valid_pixels=",
            valid
        )

        print(
            "NDVI=",
            round(float(ndvi), 4)
            if ndvi is not None
            else None
        )

        print(
            "MNDWI=",
            round(float(mndwi), 4)
            if mndwi is not None
            else None
        )

        print(
            "BSI=",
            round(float(bsi), 4)
            if bsi is not None
            else None
        )

        print(
            "IRON=",
            round(float(iron), 4)
            if iron is not None
            else None
        )

        print(
            "STATUS=",
            status
        )


    except Exception as exc:

        print(
            "FAILED:",
            exc
        )


df = pd.DataFrame(rows)

df.to_csv(
    OUT,
    index=False
)


print()
print("====================================================")
print("CANDIDATE TEST COMPLETE")
print("====================================================")

if len(df):

    print(
        df[[
            "candidate",
            "radius_km",
            "satellite_date",
            "valid_pixels",
            "ndvi",
            "mndwi",
            "iron_oxide",
            "diagnostic_status",
        ]]
        .to_string(
            index=False
        )
    )


print()
print("Saved:", OUT)
print()
print("NO GROUND-TRUTH FILES WERE MODIFIED.")
