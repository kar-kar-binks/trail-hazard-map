# TrailGuard

![Upload a photo, watch the overlay appear, then walk the trail in 3D](assets/demo.gif)

**What am I looking at, and what is the trail like?** Give TrailGuard a hiking photo from the western Swiss Alps. It works out which way the camera pointed by matching the mountain skyline to a 3D terrain model, draws trails and summit names on the photo, marks things on the path, and lets you walk the trail in 3D.

CSCI 1430 final project: Mingxin (Bowen) Liu, Kartik Shrivastava, Noah Kaufman.

Difficulty colours and hazard boxes are experimental estimates, not safety advice.

## What it does

| Step | How | Code |
|---|---|---|
| Horizon from terrain | Ray marching over the Copernicus 30 m elevation model, with curvature and refraction | `registration/horizon.py` |
| Sky segmentation | Our logistic regression on DINOv2 patch features, trained without hand labels | `registration/learned_sky.py` |
| Camera orientation | Search over heading, tilt, roll and focal length, then robust Levenberg-Marquardt | `registration/align.py` |
| Carry along a hike | Our corner matching, essential matrix, bundle adjustment and rotation averaging | `registration/fuse.py`, `geometry/` |
| Trails and summits | Projection with occlusion tests | `registration/overlay.py` |
| Trail difficulty | Slope and side slope along every trail, raised where photos show hazards | `difficulty/` |
| Hazards in photos | Path region from DINOv2 similarity; rocks, shade, snow, plants and narrow path | `difficulty/surface.py` |
| 3D view | Our WebGL renderer: terrain, trails, photo, hazard boxes, walk-through | `viz/web/view3d.js` |

Third-party: NumPy, SciPy, Pillow, Matplotlib, PyTorch and Transformers (frozen DINOv2-small only), Leaflet for the 2D map.

## Run

```bash
uv sync --extra dev
.venv/bin/trail-hazard-map fetch
.venv/bin/trail-hazard-map all
.venv/bin/trail-hazard-map serve
.venv/bin/python -m pytest -q tests
```

`fetch` needs a free Mapillary token in a file named `.env` (ignored by git) as `MAPILLARY_TOKEN='MLY|...'`. Settings are in `config.yaml`. Open the address that `serve` prints. Add `--lan` to open it from a phone on the same network; anyone on that network can then upload to it.

Uploading uses the location and compass heading stored in the photo. Without a location, the app asks for one.

For European and U.S. uploads, point `trails.regional_maps` in `config.yaml` at the saved trail GeoPackages. The app looks up nearby trails by GPS and downloads only the Copernicus elevation tiles it needs. It reuses tiles in `data/dem/` on later uploads. [Copernicus elevation data](https://registry.opendata.aws/copernicus-dem/)

## Colours

| Colour | Difficulty estimate |
|---|---|
| Green | easy |
| Yellow | moderate |
| Orange | hard |
| Red | severe |

The estimate comes from a 30 m terrain model, so it cannot see features smaller than that, and photo hazards only exist where there is a photo. Neither has been checked against hand labels. The app can also show the official swisstopo categories.

## Evaluation

Photo sequences are split into development and test walks; settings were chosen on development walks only. `trail-hazard-map evaluate --split test` compares the relative rotation between photos of one walk, measured from image features, with the rotation implied by each method. This measures consistency, not absolute accuracy. The app's Label tab collects hand-marked summits and skylines for an absolute check.

## Documents

`progressreport.tex` is current. The files in `report/` describe an earlier version of the project and are being replaced.

## No comments

Code carries no comments or docstrings, checked by `tools/check_no_comments.py`.

## Attribution

Photos and renderings derived from them: Mapillary contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Trails, map and aerial imagery: Federal Office of Topography swisstopo. Terrain: Copernicus DEM, © DLR e.V. and Airbus Defence and Space GmbH, provided under COPERNICUS by the European Union and ESA. Summit names: © OpenStreetMap contributors.

The code in this repository was written by Claude (Anthropic), an AI coding assistant, under the team's direction.
