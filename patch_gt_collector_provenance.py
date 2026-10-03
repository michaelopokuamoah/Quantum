from pathlib import Path
from datetime import datetime
import shutil

path = Path("collect_ground_truth_v2_features.py")

if not path.exists():
    raise SystemExit(
        "ERROR: collect_ground_truth_v2_features.py not found."
    )

text = path.read_text(
    encoding="utf-8-sig"
)


wanted = [
    '"research_valid_pixel_count"',
    '"research_scene_count"',
    '"research_cloud_mask"',
]


if all(x in text for x in wanted):

    print(
        "Collector already contains provenance fields."
    )

else:

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = Path(
        f"collect_ground_truth_v2_features_PRE_PROVENANCE_{stamp}.py"
    )

    shutil.copy2(
        path,
        backup
    )

    lines = text.splitlines(
        keepends=True
    )

    # Find record dictionary first
    record_start = None

    for i, line in enumerate(lines):

        if "record = {" in line:
            record_start = i
            break


    if record_start is None:
        raise SystemExit(
            "ERROR: Could not locate 'record = {' "
            "inside collector."
        )


    # Find B2_blue inside that record dictionary.
    insert_at = None

    for i in range(
        record_start,
        len(lines)
    ):

        if '"B2_blue"' in lines[i]:
            insert_at = i
            break


    if insert_at is None:
        raise SystemExit(
            "ERROR: Could not locate B2_blue "
            "inside feature record."
        )


    indent = (
        lines[insert_at][
            :len(lines[insert_at])
            - len(lines[insert_at].lstrip())
        ]
    )


    insertion = [

        f'{indent}"research_valid_pixel_count":\n',
        f'{indent}    result.get(\n',
        f'{indent}        "research_valid_pixel_count"\n',
        f'{indent}    ),\n',
        '\n',

        f'{indent}"research_scene_count":\n',
        f'{indent}    result.get(\n',
        f'{indent}        "research_scene_count"\n',
        f'{indent}    ),\n',
        '\n',

        f'{indent}"research_cloud_mask":\n',
        f'{indent}    result.get(\n',
        f'{indent}        "research_cloud_mask"\n',
        f'{indent}    ),\n',
        '\n',
    ]


    lines[
        insert_at:insert_at
    ] = insertion


    path.write_text(
        "".join(lines),
        encoding="utf-8"
    )


    print(
        "Collector provenance patch applied."
    )

    print(
        "Backup:",
        backup
    )


# Confirm
patched = path.read_text(
    encoding="utf-8"
)

for field in wanted:

    if field not in patched:
        raise SystemExit(
            f"ERROR: Patch failed for {field}"
        )

print(
    "PROVENANCE PATCH CHECK: PASS"
)
