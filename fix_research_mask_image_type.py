from pathlib import Path

path = Path("server.js")
text = path.read_text(encoding="utf-8")

old = """        const masked =
          img
            .updateMask(clearMask)
            .copyProperties(
              img,
              [
                'system:time_start',
                'system:index',
                'CLOUDY_PIXEL_PERCENTAGE'
              ]
            );
"""

new = """        // Keep this explicitly typed as an ee.Image.
        // updateMask preserves the image metadata needed below.
        const masked =
          ee.Image(img)
            .updateMask(clearMask);
"""

if old not in text:
    raise SystemExit(
        "STOP: masked image block was not found exactly. No changes made."
    )

text = text.replace(
    old,
    new,
    1
)

path.write_text(
    text,
    encoding="utf-8"
)

print("Masked-image type fix applied.")
