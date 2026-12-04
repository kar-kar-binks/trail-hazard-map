# trail-hazard-map

![Input photos beside their reconstructed depth, viewed from moving viewpoints](assets/demo.gif)

**Does 3D help judge how difficult a hiking trail is?** We reconstruct Swiss (Mattertal) trails from Mapillary photos with our own computer-vision code, measure the shape of the ground, and compare that with appearance features for telling *easy hiking* from *mountain hiking* on photo sequences the classifier has not seen.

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
| COLMAP and GPS checks, point renderer, 3D viewer, report tables | `eval/`, `viz/` |

Third-party: NumPy and SciPy (linear algebra, filtering), Pillow and Matplotlib (images, figures), PyTorch and Transformers (frozen DINOv2-small only). COLMAP is used only for comparison.

## Run

```bash
uv sync --extra dev
.venv/bin/trail-hazard-map all
.venv/bin/python -m pytest -q
```

`all` runs `audit`, `sfm`, `colmap`, `geometry`, `appearance`, `train`, `demo` and then writes the report tables. Each can be run on its own. Settings live in `config.yaml`. The `colmap` stage needs the `colmap` binary on the path. The first run downloads DINOv2-small. Results go to `out/`; open `out/viewer.html` for the 3D camera and point viewer.

On an Apple M3 with 8 GB of memory a full run takes roughly ten minutes.

## Results so far

56 photos with ground geometry, 19 sequences, 5-fold cross-validation that never splits a sequence.

| Method | Balanced accuracy [95% CI] |
|---|---|
| Majority class | 0.50 |
| Texture (LBP, colour, gradients) | 0.60 [0.43, 0.81] |
| DINOv2, whole image | 0.61 [0.38, 0.89] |
| DINOv2, pooled on reconstructed ground | 0.59 [0.36, 0.84] |
| **3D geometry only** | **0.68 [0.51, 0.81]** |
| DINOv2 ground + geometry | 0.63 [0.44, 0.84] |

The intervals overlap, so this does **not** show that geometry is better. It is a signal worth testing on more data.

## Data

`data/photos.csv` has 1069 photos matched to mapped trails. `data/images/` holds only the 123 for which a real image was obtained. To fetch the rest at higher resolution, create a free Mapillary token and run:

Put it in a file named `.env` (ignored by git) as `MAPILLARY_TOKEN='MLY|...'`, with read permission enabled for the application.

```bash
.venv/bin/trail-hazard-map fetch
.venv/bin/trail-hazard-map all
```

The download path has not been run against the live service yet. Camera parameters returned by Mapillary are saved but not yet used.

## Known limitations

- Focal length is guessed (0.85 × width) and lens distortion is ignored.
- Many sequences register only two cameras. One that registers nine disagrees with GPS and should not be trusted.
- The fitted "ground" is the dominant lower-half surface, which can include banks next to the path.
- Nearly every sequence has a single label, so capture conditions are a possible confound.
- VGGT was not run; it does not fit the development machine.

## Documents

- `report/report.tex`: final report draft (`pdflatex`, `bibtex`, `pdflatex` twice, from inside `report/`)
- `report/poster.pptx`: poster draft
- `progressreport.tex`: progress report

## No comments

Code in this repository carries no comments or docstrings, checked by `tools/check_no_comments.py` (also a pre-commit hook).

## Attribution

Photos and renderings derived from them: Mapillary contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The code in this repository was written by Claude (Anthropic), an AI coding assistant, under the team's direction. The methods follow the publications cited in the report.
