# TrailGuard draft snow masks

This package contains nine masks from nine unique Sentinel-2 location-date pairs across two footprints. The two January 5 export pairs were byte-identical, so they share one mask. `manifest.csv` maps each folder to its source filenames, coordinates and pixel counts.

## Inside each tile folder

- `snow_mask.tif` is the training label. It is a single-band 8-bit GeoTIFF, 150 × 128 pixels in WGS 84 (EPSG:4326). It preserves the exact grid of the uploaded True Color and NDSI GeoTIFFs.
- `snow_mask_preview.png` shows True Color beside the draft overlay. Blue marks snow, amber marks pixels to review or ignore, and untinted pixels are labeled no snow.

| Pixel value | Label |
| --- | --- |
| 0 | No visible snow |
| 1 | Visible snow |
| 255 | Ignore, including low visibility, uncertain boundaries and missing imagery |

`255` is also set as the GeoTIFF's NoData value.

## Review and correct

1. Open `snow_mask_preview.png` and look at the amber areas, snow edges and any bright patches without blue. For fall conditions, the October 7 image is a largely snow-free example and November 4 has patchy snow.
2. Extract the ZIP. Open the matching uploaded True Color TIFF and the mask TIFF in QGIS, with the mask above True Color. Adjust the mask's layer opacity or set its `0` class transparent using paletted symbology. If True Color loads in grayscale, use Multiband Color with bands 1, 2 and 3 as red, green and blue.
3. In QGIS 3.x, install [Serval](https://plugins.qgis.org/plugins/Serval/) to correct cells in a copy of the mask TIFF. Use the pencil for individual cells or select a polygon and apply a constant `1` or `0` to fix a patch. Apply NoData to leave a region uncertain. Keep the raster dimensions and georeferencing unchanged. [Serval manual](https://github.com/lutraconsulting/serval/blob/master/Serval/docs/user_manual.md)

## Use in training

These are draft labels. They combine visible color, the [NDSI visualization](https://custom-scripts.sentinel-hub.com/custom-scripts/sentinel-2/ndsi/) and same-location imagery from a mostly snow-free date. The October lake was labeled water even where NDSI highlighted it. Thin snow, deep shadow and snow versus ice remain the main sources of error. For an independent comparison with NDSI, use manually reviewed test labels and keep repeated imagery of a footprint in the same split.

Pair each reviewed mask with the corresponding raw B02, B03, B04, B08 and B11 stack. Use matching acquisition dates, dimensions, CRS and pixel transforms. This upload provided the two display layers for each tile. Ignore pixels with value `255` in the loss and evaluation.
