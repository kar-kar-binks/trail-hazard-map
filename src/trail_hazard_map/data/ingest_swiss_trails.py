import zipfile
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import box

from trail_hazard_map.data.config_swiss import (
    AOI_NAME,
    AOI_WGS84,
    CRS_SWISS,
    CRS_WGS84,
    INTERIM,
    RAW,
    SWISS_CLASS_MAP,
    SWISS_ZIP_URL,
)
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def _download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        tmp.rename(dest)
    return dest


def _find_gpkg(root: Path) -> Path:
    hits = sorted(root.rglob("*.gpkg"))
    if not hits:
        raise FileNotFoundError(f"no gpkg under {root}")
    return hits[0]


def _pick_class_col(cols):
    preferred = (
        "wanderwege",
        "WANDERWEGE",
        "objektart",
        "OBJEKTART",
        "KLASSE",
        "klasse",
        "art",
        "ART",
    )
    lower = {c.lower(): c for c in cols}
    for p in preferred:
        if p.lower() in lower:
            return lower[p.lower()]
    for c in cols:
        cl = c.lower()
        if "wander" in cl or "class" in cl:
            return c
    raise KeyError(f"no class column in {list(cols)}")


def ingest_swiss_trails(force=False):
    ensure_dirs()
    raw_dir = RAW / "swiss"
    zip_path = raw_dir / "swisstlm3d-wanderwege_2056_5728.gpkg.zip"
    out_gpkg = INTERIM / f"swiss_trails_{AOI_NAME}.gpkg"
    if out_gpkg.exists() and not force:
        return out_gpkg

    _download(SWISS_ZIP_URL, zip_path)
    extract_dir = raw_dir / "extract"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if not any(extract_dir.rglob("*.gpkg")):
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

    gpkg = _find_gpkg(extract_dir)
    layers = gpd.list_layers(gpkg)
    layer = None
    for name in layers["name"].tolist():
        nl = name.lower()
        if "wander" in nl or "hiking" in nl or "tlm" in nl:
            layer = name
            break
    if layer is None:
        layer = layers["name"].iloc[0]

    west, south, east, north = AOI_WGS84
    bbox_wgs = gpd.GeoDataFrame(geometry=[box(west, south, east, north)], crs=CRS_WGS84)
    bbox = bbox_wgs.to_crs(CRS_SWISS).geometry.iloc[0]
    gdf = gpd.read_file(gpkg, layer=layer, bbox=tuple(bbox.bounds))
    if gdf.crs is None:
        gdf = gdf.set_crs(CRS_SWISS)
    else:
        gdf = gdf.to_crs(CRS_SWISS)

    class_col = _pick_class_col(gdf.columns)
    clipped = gdf[gdf.intersects(bbox)].copy()
    clipped = clipped[clipped[class_col].notna()].copy()
    clipped["label_swiss"] = clipped[class_col].map(SWISS_CLASS_MAP)
    clipped = clipped[clipped["label_swiss"].notna()].copy()
    clipped["swiss_class"] = clipped[class_col].astype(str)
    clipped["geometry"] = clipped.geometry.force_2d()
    clipped = clipped[["swiss_class", "label_swiss", "geometry"]].reset_index(drop=True)
    clipped.to_file(out_gpkg, driver="GPKG")

    (raw_dir / "LICENSE.txt").write_text(
        "swissTLM3D Wanderwege — swisstopo open data; source attribution required.\n"
        f"source_url={SWISS_ZIP_URL}\n"
    )
    write_manifest(
        "swiss_wanderwege",
        source="swisstopo swissTLM3D Wanderwege",
        license="opendata.swiss / swisstopo open use with attribution",
        url=SWISS_ZIP_URL,
        aoi=AOI_NAME,
        layer=layer,
        class_col=class_col,
        n_features=len(clipped),
        out=str(out_gpkg),
    )
    return out_gpkg
