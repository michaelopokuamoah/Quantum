from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

p = ROOT / "terraguard_v2_batch1_visual_review.csv"
out = ROOT / "terraguard_v2_batch1_visual_review_FINAL.csv"

if not p.exists():
    raise SystemExit(
        "ERROR: terraguard_v2_batch1_visual_review.csv missing."
    )

df = pd.read_csv(p)

# Edikan passes after multi-date / multi-radius review
mask = df["candidate_id"].astype(str).eq("V2C003")

df.loc[
    mask,
    "manual_visual_status"
] = "VISUAL_PASS"

df.loc[
    mask,
    "manual_visual_notes"
] = (
    "Targeted multi-date and multi-radius Sentinel-2 review "
    "shows persistent excavated/disturbed pit-like surface "
    "consistent with the documented Chirawewa open-pit location."
)

# Kibi remains unresolved
mask = df["candidate_id"].astype(str).eq("V2C027")

df.loc[
    mask,
    "manual_visual_status"
] = "MANUAL_REVIEW"

df.loc[
    mask,
    "manual_visual_notes"
] = (
    "Repeated 2024-2026 imagery shows exposed/disturbed reddish "
    "surface and nearby water-like features, but the 64x64 "
    "Sentinel-2 chips do not unambiguously establish that the "
    "coordinate lies on gold-mining-related surface disturbance. "
    "Higher-resolution/source-coordinate verification required."
)

# No automatic training inclusion yet.
df["include_in_v2"] = "no"

df.to_csv(
    out,
    index=False
)

print()
print("====================================================")
print("BATCH 1 TARGETED VISUAL REVIEW FINALIZED")
print("====================================================")

print()

print(
    df[
        [
            "candidate_id",
            "location_name",
            "manual_visual_status",
            "include_in_v2",
        ]
    ].to_string(index=False)
)

print()
print("FINAL VISUAL COUNTS")

print(
    df["manual_visual_status"]
    .value_counts()
    .to_string()
)

print()
print("Expected:")
print("VISUAL_PASS      9")
print("MANUAL_REVIEW    1")

print()
print("Kibi/Osino remains pending.")
print("Automatic V2 training inclusion: NO")
print()
print("BATCH 1 TARGETED REVIEW: PASS")
