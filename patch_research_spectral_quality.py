from pathlib import Path

path = Path("server.js")
text = path.read_text(encoding="utf-8")

old_collection = """      const collection =
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(area)
          .filterDate(dateStart, dateEnd)
          .filter(
            ee.Filter.lt(
              'CLOUDY_PIXEL_PERCENTAGE',
              20
            )
          );

      collection.size().evaluate((count, countError) => {
"""

new_collection = """      const sourceCollection =
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(area)
          .filterDate(dateStart, dateEnd)
          .filter(
            ee.Filter.lt(
              'CLOUDY_PIXEL_PERCENTAGE',
              20
            )
          );

      // Pixel-level Sentinel-2 Scene Classification masking.
      // Excludes:
      // 0 = no data
      // 1 = saturated / defective
      // 3 = cloud shadow
      // 8 = medium-probability cloud
      // 9 = high-probability cloud
      // 10 = cirrus
      // 11 = snow / ice
      const maskResearchS2 = (img) => {

        const scl = img.select('SCL');

        const clearMask =
          scl.neq(0)
            .and(scl.neq(1))
            .and(scl.neq(3))
            .and(scl.neq(8))
            .and(scl.neq(9))
            .and(scl.neq(10))
            .and(scl.neq(11));

        const masked =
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

        const validB2 =
          masked
            .select('B2')
            .reduceRegion({
              reducer: ee.Reducer.count(),
              geometry: area,
              scale: 30,
              maxPixels: 1e9
            })
            .get('B2');

        return masked.set(
          'research_valid_pixel_count',
          ee.Number(
            ee.Algorithms.If(
              validB2,
              validB2,
              0
            )
          )
        );
      };

      const collection =
        sourceCollection
          .map(maskResearchS2)
          .filter(
            ee.Filter.gt(
              'research_valid_pixel_count',
              0
            )
          );

      collection.size().evaluate((count, countError) => {
"""

if old_collection not in text:
    raise SystemExit(
        "STOP: collection block was not found exactly. server.js was not modified."
    )

text = text.replace(
    old_collection,
    new_collection,
    1
)

old_iron = """        const iron =
          image
            .select('B4')
            .divide(
              image.select('B2')
            )
            .rename('iron_oxide');

"""

if old_iron not in text:
    raise SystemExit(
        "STOP: old iron-ratio block was not found exactly."
    )

text = text.replace(
    old_iron,
    "",
    1
)

old_iron_mean = """        const ironMean =
          iron.reduceRegion({
            reducer: ee.Reducer.mean(),
            ...opts
          });
"""

new_iron_mean = """        // Stable iron-oxide ratio:
        // ratio of spatial mean reflectances rather than
        // the mean of pixel-wise B4/B2 ratios.
        //
        // This avoids extreme values when individual
        // B2 pixels approach zero.
        const b2Mean =
          ee.Number(
            bandMean.get('B2')
          );

        const b4Mean =
          ee.Number(
            bandMean.get('B4')
          );

        const ironMean =
          ee.Algorithms.If(
            b2Mean.abs().gt(1e-6),
            b4Mean.divide(b2Mean),
            null
          );
"""

if old_iron_mean not in text:
    raise SystemExit(
        "STOP: ironMean block was not found exactly."
    )

text = text.replace(
    old_iron_mean,
    new_iron_mean,
    1
)

old_output = """          iron_oxide: ironMean.get('iron_oxide'),

          deg_gap:
"""

new_output = """          iron_oxide: ironMean,

          research_valid_pixel_count:
            image.get(
              'research_valid_pixel_count'
            ),

          research_scene_count:
            count,

          research_cloud_mask:
            'Sentinel-2 SCL clear-pixel mask',

          deg_gap:
"""

if old_output not in text:
    raise SystemExit(
        "STOP: output iron field was not found exactly."
    )

text = text.replace(
    old_output,
    new_output,
    1
)

path.write_text(
    text,
    encoding="utf-8"
)

print("Research spectral endpoint patched successfully.")
