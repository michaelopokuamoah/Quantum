from pathlib import Path
from datetime import datetime
import re
import shutil

path = Path("server.js")

if not path.exists():
    raise SystemExit("ERROR: server.js not found.")

text = path.read_text(
    encoding="utf-8",
    errors="replace"
)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = Path(
    f"server_PRE_RESEARCH_MASK_FIX_{stamp}.js"
)

shutil.copy2(
    path,
    backup
)

print("Backup:", backup)


# ------------------------------------------------------------
# Locate maskResearchS2()
# ------------------------------------------------------------

start = text.find(
    "function maskResearchS2"
)

if start == -1:
    raise SystemExit(
        "ERROR: maskResearchS2 function not found."
    )

# Limit modification to the local function area.
end = text.find(
    "\n  }",
    start
)

if end == -1:
    end = start + 4000

section = text[
    start:end + 4
]

print()
print("Found maskResearchS2()")


# ------------------------------------------------------------
# Replace the masked-image declaration.
#
# Problem:
# copyProperties can leave Earth Engine treating the result
# as a generic Element, so masked.select() fails.
#
# Fix:
# explicitly cast the completed object back to ee.Image.
# ------------------------------------------------------------

pattern = re.compile(
    r"""
    const\s+masked\s*=\s*
    (?:
        ee\.Image\(\s*
    )?
    img
    (?:
        \s*\)
    )?
    \s*
    \.updateMask\(\s*clearMask\s*\)
    (?:
        \s*
        \.copyProperties\(
            .*?
        \)
    )?
    \s*;
    """,
    re.VERBOSE | re.DOTALL
)

replacement = """const masked = ee.Image(
          ee.Image(img)
            .updateMask(clearMask)
            .copyProperties(
              img,
              img.propertyNames()
            )
        );"""


new_section, count = pattern.subn(
    replacement,
    section,
    count=1
)


if count == 0:

    # Second safe strategy:
    # If "const masked =" exists but formatting differs,
    # replace only that assignment up to the next semicolon.
    fallback = re.compile(
        r"const\s+masked\s*=\s*.*?;",
        re.DOTALL
    )

    new_section, count = fallback.subn(
        replacement,
        section,
        count=1
    )


if count != 1:
    raise SystemExit(
        "ERROR: Could not safely patch "
        "the masked assignment."
    )


new_text = (
    text[:start]
    + new_section
    + text[end + 4:]
)

path.write_text(
    new_text,
    encoding="utf-8"
)

print()
print("Research mask patched.")


# ------------------------------------------------------------
# Verify important code
# ------------------------------------------------------------

check = path.read_text(
    encoding="utf-8"
)

if "const masked = ee.Image(" not in check:
    raise SystemExit(
        "ERROR: ee.Image cast verification failed."
    )

if "research_valid_pixel_count" not in check:
    raise SystemExit(
        "ERROR: research_valid_pixel_count disappeared."
    )

if "research_scene_count" not in check:
    raise SystemExit(
        "ERROR: research_scene_count disappeared."
    )

if "research_cloud_mask" not in check:
    raise SystemExit(
        "ERROR: research_cloud_mask disappeared."
    )

print("SERVER.JS RESEARCH MASK FIX: PASS")
