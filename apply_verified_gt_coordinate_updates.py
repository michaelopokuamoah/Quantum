from pathlib import Path
from datetime import datetime
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parent

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_dir = ROOT / f"terraguard_gt_backup_{stamp}"
backup_dir.mkdir(parents=True, exist_ok=True)

FILES = [
    ROOT / "terraguard_ground_truth_v2.csv",
    ROOT / "terraguard_ground_truth_split_manifest.csv",
    ROOT / "terraguard_ground_truth_train.csv",
    ROOT / "terraguard_ground_truth_validation.csv",
    ROOT / "terraguard_ground_truth_test.csv",
]

UPDATES = [
    {
        "location_name": "Damang Gold Mine",
        "site_group": "damang_mine_complex",
        "lat": 5.5226083,
        "lng": -1.850475,
        "radius_km": 0.40,
        "note":
            "Coordinate refined to documented Damang mine location; "
            "Sentinel-2 spectral QA confirmed valid clear-pixel coverage."
    },
    {
        "location_name": "Volta Lake Water Control",
        "site_group": "volta_lake",
        "lat": 7.40057,
        "lng": 0.19472,
        "radius_km": 0.20,
        "note":
            "Coordinate refined to documented Lake Volta open-water location; "
            "Sentinel-2 spectral QA confirmed open-water coverage."
    },
]


print()
print("====================================================")
print("TERRAGUARD GROUND-TRUTH COORDINATE UPDATE")
print("====================================================")


master_counts = {
    "Damang Gold Mine": 0,
    "Volta Lake Water Control": 0,
}


for file in FILES:

    if not file.exists():
        print("SKIP missing:", file.name)
        continue

    shutil.copy2(
        file,
        backup_dir / file.name
    )

    df = pd.read_csv(file)

    changed = 0

    for upd in UPDATES:

        mask = pd.Series(
            False,
            index=df.index
        )

        if "location_name" in df.columns:
            mask = mask | (
                df["location_name"]
                .astype(str)
                .str.strip()
                .eq(upd["location_name"])
            )

        if "site_group" in df.columns:
            mask = mask | (
                df["site_group"]
                .astype(str)
                .str.strip()
                .eq(upd["site_group"])
            )

        matches = int(mask.sum())

        if matches == 0:
            continue

        if matches > 1:
            raise SystemExit(
                f"STOP: {file.name} has {matches} matches "
                f"for {upd['location_name']}."
            )

        idx = df.index[mask][0]

        if "lat" in df.columns:
            df.at[idx, "lat"] = upd["lat"]

        if "lng" in df.columns:
            df.at[idx, "lng"] = upd["lng"]

        if "radius_km" in df.columns:
            df.at[idx, "radius_km"] = upd["radius_km"]

        if "evidence_notes" in df.columns:

            old_note = str(
                df.at[idx, "evidence_notes"]
            )

            if old_note.lower() == "nan":
                old_note = ""

            new_note = upd["note"]

            if new_note not in old_note:

                if old_note.strip():
                    final_note = (
                        old_note.strip()
                        + " | "
                        + new_note
                    )
                else:
                    final_note = new_note

                df.at[
                    idx,
                    "evidence_notes"
                ] = final_note

        changed += 1

        if file.name in [
            "terraguard_ground_truth_v2.csv",
            "terraguard_ground_truth_split_manifest.csv",
        ]:
            master_counts[
                upd["location_name"]
            ] += 1

        print(
            f"{file.name}: "
            f"updated {upd['location_name']} "
            f"-> {upd['lat']}, {upd['lng']} "
            f"radius={upd['radius_km']}"
        )

    if changed:
        df.to_csv(
            file,
            index=False
        )


# ----------------------------------------------------
# VERIFY MASTER RECORDS
# ----------------------------------------------------

print()
print("=== MASTER UPDATE VERIFICATION ===")

manifest = (
    ROOT /
    "terraguard_ground_truth_split_manifest.csv"
)

mdf = pd.read_csv(manifest)

for upd in UPDATES:

    mask = (
        mdf["location_name"]
        .astype(str)
        .str.strip()
        .eq(upd["location_name"])
    )

    if int(mask.sum()) != 1:
        raise SystemExit(
            "STOP: manifest verification failed for "
            + upd["location_name"]
        )

    row = mdf.loc[mask].iloc[0]

    print()
    print(upd["location_name"])
    print("  split:", row.get("split"))
    print("  label:", row.get(
        "ground_truth_label",
        row.get("label")
    ))
    print("  site_group:", row.get("site_group"))
    print("  lat:", row.get("lat"))
    print("  lng:", row.get("lng"))
    print("  radius_km:", row.get("radius_km"))


# ----------------------------------------------------
# VERIFY SPLIT LEAKAGE STILL ABSENT
# ----------------------------------------------------

print()
print("=== SITE GROUP LEAKAGE CHECK ===")

leakage = (
    mdf
    .groupby("site_group")["split"]
    .nunique()
)

bad = leakage[
    leakage > 1
]

if len(bad):
    print("FAIL")
    print(bad)
    raise SystemExit(
        "STOP: split leakage detected."
    )

print(
    "PASS - no site_group occurs "
    "in multiple splits."
)


# ----------------------------------------------------
# ARCHIVE EXISTING FEATURE OUTPUT
# ----------------------------------------------------

features = (
    ROOT /
    "terraguard_ground_truth_features.csv"
)

if features.exists():

    archived = (
        backup_dir /
        "terraguard_ground_truth_features_before_recollection.csv"
    )

    shutil.move(
        str(features),
        str(archived)
    )

    print()
    print(
        "Archived old feature dataset:",
        archived
    )


print()
print("====================================================")
print("UPDATE COMPLETE")
print("====================================================")
print("Backups:", backup_dir)
print()
print(
    "Ground-truth labels and split assignments "
    "were preserved."
)
