# Data locations

Large binaries stay on Oscar (not in git):

- Camptocamp MI photos: `data/raw/camptocamp/photos/MI/` (~10 GB)
- OSM AOI raw + segments: `data/raw/osm/`, `data/interim/osm_aois/`, `data/processed/osm_segments_europe.*`

On this cluster the repo root is typically:

`/oscar/data/rsingh47/mliu237/CSCI1430/trail-hazard-map`

Collaborators with Oscar access should use that path (or a symlink). Rebuild / rematch via `tools/sbatch_*.sh` if needed.

Git tracks code plus smaller tables (outings, photo catalogs with URLs/`photo_path`, matches, training samples, AOI list).
