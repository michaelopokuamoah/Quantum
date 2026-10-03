from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent

FILE = ROOT / "terraguard_ground_truth_features.csv"

OUTPUT = ROOT / "terraguard_flagged_radius_diagnostics.csv"

BACKEND = "http://localhost:5000"

FLAGGED_IDS = [
    "tarkwa_mine_complex",
    "damang_mine_complex",
    "volta_lake_water_control",
]


def num(value):
    try:
        x = float(value)
        if np.isfinite(x):
            return x
    except Exception:
        pass
    return np.nan


def safe_ratio(a, b):
    a = num(a)
    b = num(b)

    if (
        not np.isfinite(a)
        or not np.isfinite(b)
        or abs(b) < 1e-9
    ):
        return np.nan

    return a / b


def diagnostic_indices(result):

    b2 = num(result.get("B2_blue"))
    b3 = num(result.get("B3_green"))
    b4 = num(result.get("B4_red"))
    b8 = num(result.get("B8_nir"))
    b11 = num(result.get("B11_swir1"))

    iron_ratio_of_means = safe_ratio(
        b4,
        b2
    )

    ndvi_from_means = safe_ratio(
        b8 - b4,
        b8 + b4
    )

    mndwi_from_means = safe_ratio(
        b3 - b11,
        b3 + b11
    )

    bsi_from_means = safe_ratio(
        (b4 + b11) - (b8 + b2),
        (b4 + b11) + (b8 + b2)
    )

    return {
        "iron_ratio_of_means":
            iron_ratio_of_means,

        "ndvi_from_mean_bands":
            ndvi_from_means,

        "mndwi_from_mean_bands":
            mndwi_from_means,

        "bsi_from_mean_bands":
            bsi_from_means,
    }


if not FILE.exists():
    raise SystemExit(
        "terraguard_ground_truth_features.csv not found"
    )


df = pd.read_csv(FILE)


print()
print("====================================================")
print("TERRAGUARD FLAGGED-SAMPLE DIAGNOSTIC")
print("====================================================")


# ----------------------------------------------------
# FIRST: COMPARE CURRENT IRON FEATURE WITH
# B4_mean / B2_mean FOR ALL 22 OBSERVATIONS
# ----------------------------------------------------

print()
print("=== ALL-SAMPLE IRON RATIO COMPARISON ===")


comparison = []

for _, row in df.iterrows():

    b2 = num(row.get("B2_blue"))
    b4 = num(row.get("B4_red"))

    stable = safe_ratio(
        b4,
        b2
    )

    current = num(
        row.get("iron_oxide")
    )

    difference = (
        current - stable
        if np.isfinite(current)
        and np.isfinite(stable)
        else np.nan
    )

    comparison.append({
        "location_name":
            row["location_name"],

        "label":
            row["label"],

        "split":
            row["split"],

        "B2_mean":
            b2,

        "B4_mean":
            b4,

        "current_mean_pixel_ratio":
            current,

        "ratio_of_mean_bands":
            stable,

        "difference":
            difference,

        "abs_difference":
            abs(difference)
            if np.isfinite(difference)
            else np.nan,
    })


comparison_df = pd.DataFrame(
    comparison
)


print(
    comparison_df
    .sort_values(
        "abs_difference",
        ascending=False
    )
    .head(10)
    .to_string(
        index=False
    )
)


# ----------------------------------------------------
# NOW TEST THE THREE FLAGGED LOCATIONS AT
# MULTIPLE SPATIAL RADII
# ----------------------------------------------------

results = []


flagged = df[
    df["ground_truth_id"].isin(
        FLAGGED_IDS
    )
].copy()


print()
print(
    "Flagged records found:",
    len(flagged)
)


for _, row in flagged.iterrows():

    original_radius = num(
        row.get("radius_km")
    )

    radii = [
        0.05,
        0.10,
        0.20,
    ]

    if (
        np.isfinite(original_radius)
        and original_radius > 0
    ):
        radii.append(
            original_radius
        )

    radii = sorted(
        set(radii)
    )


    print()
    print("----------------------------------------------------")
    print(row["location_name"])
    print(
        "Original radius:",
        original_radius
    )
    print("----------------------------------------------------")


    for radius in radii:

        payload = {
            "lat":
                float(row["lat"]),

            "lng":
                float(row["lng"]),

            "name":
                str(row["location_name"]),

            "radius":
                float(radius),

            "date_start":
                str(
                    row[
                        "requested_date_start"
                    ]
                ),

            "date_end":
                str(
                    row[
                        "requested_date_end"
                    ]
                ),
        }


        try:

            response = requests.post(
                BACKEND +
                "/research/spectral-sample",
                json=payload,
                timeout=180,
            )


            if response.status_code != 200:

                print(
                    f"radius={radius:.2f} km "
                    f"HTTP {response.status_code}"
                )

                continue


            result = response.json()


            if not result.get("ok"):

                print(
                    f"radius={radius:.2f} km "
                    "BACKEND ERROR:",
                    result.get("error")
                )

                continue


            diagnostics = (
                diagnostic_indices(
                    result
                )
            )


            current_iron = num(
                result.get(
                    "iron_oxide"
                )
            )


            stable_iron = diagnostics[
                "iron_ratio_of_means"
            ]


            iron_gap = (
                current_iron -
                stable_iron
                if np.isfinite(
                    current_iron
                )
                and np.isfinite(
                    stable_iron
                )
                else np.nan
            )


            record = {

                "ground_truth_id":
                    row[
                        "ground_truth_id"
                    ],

                "location_name":
                    row[
                        "location_name"
                    ],

                "label":
                    row[
                        "label"
                    ],

                "split":
                    row[
                        "split"
                    ],

                "radius_km":
                    radius,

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
                    current_iron,

                "deg_gap":
                    result.get(
                        "deg_gap"
                    ),

                **diagnostics,

                "iron_ratio_difference":
                    iron_gap,
            }


            results.append(
                record
            )


            print(
                f"radius={radius:.2f} km"
                f" | date={record['satellite_date']}"
                f" | cloud={record['cloud_percentage']}"
                f" | MNDWI={num(record['mndwi']):.4f}"
                f" | iron(pixel mean)={current_iron:.4f}"
                f" | B4mean/B2mean={stable_iron:.4f}"
                f" | gap={iron_gap:.4f}"
            )


        except Exception as exc:

            print(
                f"radius={radius:.2f} km "
                f"FAILED: {exc}"
            )


out = pd.DataFrame(
    results
)

out.to_csv(
    OUTPUT,
    index=False
)


print()
print("====================================================")
print("DIAGNOSTIC COMPLETE")
print("====================================================")


if len(out):

    print()
    print(
        out[[
            "location_name",
            "radius_km",
            "satellite_date",
            "cloud_percentage",
            "mndwi",
            "mndwi_from_mean_bands",
            "iron_oxide",
            "iron_ratio_of_means",
            "iron_ratio_difference",
        ]]
        .to_string(
            index=False
        )
    )


print()
print(
    "Saved:",
    OUTPUT
)

print()
print(
    "NO TRAINING DATA OR LABELS WERE CHANGED."
)
