# trail-hazard-map

![Input photos beside their reconstructed depth, viewed from moving viewpoints](assets/demo.gif)

**Seeing the trail, or seeing the place?** We reconstruct Swiss trails (mainly in the Mattertal region) from Mapillary photos with our own computer-vision code, measure the shape of the ground, and test whether shape or appearance can tell *easy hiking* from *mountain hiking* on photo sequences the classifier has not seen.

CSCI 1430 final project: Mingxin (Bowen) Liu, Kartik Shrivastava, Noah Kaufman.

The labels are route categories, not measured danger. Nothing here is safety advice.

## What is implemented here

| Stage | Code |
|---|---|
| Harris multi-scale corners, gradient descriptors, matching | `features/` |
| Eight-point essential matrix, RANSAC, pose recovery, triangulation, PnP | `geometry/` |
| Levenberg-Marquardt bundle adjustment with Schur complement | `geometry/bundle.py` |
| Incremental structure-from-motion | `geometry/sfm.py` |
| Plane-sweep stereo, ground plane, shape features | `geometry/planesweep.py`, `geometry/ground.py` |
| 3D-guided pooling of DINOv2 patches, logistic regression, grouped evaluation | `learning/` |
| Matching photos to official trails | `data/match.py`, `data/trails.py` |
| Slope, width, roughness and drop-off from point clouds | `measure/` |
| COLMAP and position checks, point renderer, interactive map, report tables | `eval/`, `viz/` |

Third-party: NumPy and SciPy (linear algebra, filtering), Pillow and Matplotlib (images, figures), PyTorch and Transformers (frozen DINOv2-small only). COLMAP is used only for comparison.

## Run

```bash
uv sync --extra dev
.venv/bin/trail-hazard-map fetch
.venv/bin/trail-hazard-map all
.venv/bin/python -m pytest -q
```

`fetch` downloads the photos and needs a free Mapillary token with read permission, in a file named `.env` (ignored by git) as `MAPILLARY_TOKEN='MLY|...'`. `all` runs `audit`, `sfm`, `colmap`, `geometry`, `appearance`, `train`, `demo`, `measure` and `app`, then writes the report tables. Each stage can be run on its own. Settings live in `config.yaml`. The `colmap` stage needs the `colmap` binary on the path.

Open `out/app/index.html` for the interactive map: photos on the Swiss national map, per-photo measurements, a walk-through and a rotatable point cloud.

On an Apple M3 with 8 GB of memory a full run takes about 70 minutes.

## Data

`data/photos.csv` is the original table of 1069 photos. **Its latitudes are wrong** (median error 761 m against Mapillary's positions), so its trail labels are wrong too. Do not use it for labels. `trail-hazard-map match` rebuilds `data/matched.csv` from Mapillary's positions (`data/orientation.json`) and the official swisstopo hiking-trail data (downloaded on first use, about 390 MB unpacked). It keeps 907 photos within 10 m of one trail type.

## Results

907 photos, 28 sequences, 5-fold cross-validation that never splits a sequence.

| Method | Balanced accuracy [95% CI] | Training photos within 500 m removed |
|---|---|---|
| Majority class | 0.50 | |
| Texture (LBP, colour, gradients) | 0.73 [0.57, 0.87] | 0.63 |
| DINOv2, whole image | 0.91 [0.79, 0.98] | 0.83 |
| **Altitude only, no image** | **0.84 [0.61, 0.97]** | **0.86** |
| Map position only, no image | 0.85 [0.66, 0.99] | 0.77 |

On the 776 photos with ground geometry, our 3D shape features alone reach 0.59 [0.53, 0.64] and add nothing to DINOv2.

Every sequence has a single category and mountain trails are much higher up, so **a high score does not show that any method judges the walking surface**.

Slope from our reconstructions (656 photos) has a median error of 11.9 degrees, worse than always answering "flat" (9.7).

## Known limitations

- Category and place are confounded; there are only 8 mountain-class sequences.
- On four of five compared sequences our translation directions differ from COLMAP by 30 to 79 degrees.
- The fitted "ground" is the dominant lower-half surface, which can include banks next to the path.
- Width, roughness and drop-offs are not validated against any reference.
- Positions used as checks are Mapillary's estimates, not surveyed ground truth.
- `measure/odometry.py`, `measure/vertical.py` and `measure/learned.py` hold the other slope experiments described in the report. They are not part of `all`.
- VGGT was not run; it does not fit the development machine.

## Documents

- `report/report.tex`: final report draft (`pdflatex`, `bibtex`, `pdflatex` twice, from inside `report/`)
- `report/poster.pptx`: poster draft
- `progressreport.tex`: progress report

## No comments

Code in this repository carries no comments or docstrings, checked by `tools/check_no_comments.py` (also a pre-commit hook).

## Attribution

Photos and renderings derived from them: Mapillary contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Trail and elevation data: Federal Office of Topography swisstopo.

The code in this repository was written by Claude (Anthropic), an AI coding assistant, under the team's direction. The methods follow the publications cited in the report.
