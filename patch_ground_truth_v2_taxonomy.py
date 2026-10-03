from pathlib import Path
import pandas as pd

p = Path("terraguard_ground_truth_v2_candidates.csv")

if not p.exists():
    raise SystemExit(
        "ERROR: terraguard_ground_truth_v2_candidates.csv not found."
    )

df = pd.read_csv(p)

if len(df) != 60:
    raise SystemExit(
        f"ERROR: expected 60 candidate rows, found {len(df)}."
    )


# ------------------------------------------------------------
# Refine hard-negative terminology
# ------------------------------------------------------------

df["site_category"] = (
    df["site_category"]
    .replace({
        "quarry_non_gold_mining":
            "non_gold_extractive_surface"
    })
)


# ------------------------------------------------------------
# Explicit scientific target definition
# ------------------------------------------------------------

df["target_class_definition"] = ""

df.loc[
    df["proposed_label"] == "mining",
    "target_class_definition"
] = (
    "gold_mining_related_surface_disturbance"
)

df.loc[
    df["proposed_label"] == "not_mining",
    "target_class_definition"
] = (
    "non_target_surface"
)


# ------------------------------------------------------------
# Never infer legality from the reference label
# ------------------------------------------------------------

df["legal_status"] = "not_assessed"

df["legality_note"] = (
    "Reference label describes surface land-use/disturbance "
    "only; it does not establish whether mining is legal or illegal."
)


# ------------------------------------------------------------
# Track evidence quality separately
# ------------------------------------------------------------

df["coordinate_verification_status"] = "pending"
df["source_quality"] = "pending"


df.to_csv(
    p,
    index=False
)


print()
print("====================================================")
print("TERRAGUARD V2 TAXONOMY CORRECTION COMPLETE")
print("====================================================")

print()
print("Rows:", len(df))

print()
print("Target definitions:")
print(
    df.groupby(
        [
            "proposed_label",
            "target_class_definition"
        ]
    )
    .size()
    .to_string()
)

print()
print("Updated hard-negative category:")
print(
    "non_gold_extractive_surface:",
    int(
        (
            df["site_category"]
            == "non_gold_extractive_surface"
        ).sum()
    )
)

print()
print("Legal status inference: DISABLED")
print("Ground Truth v1 modified: NO")

print()
print("V2 TAXONOMY: PASS")
