import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

from trail_hazard_map.data.config_swiss import (
    ENVIDAT_D_QC_CITATION,
    ENVIDAT_D_QC_URLS,
    PROCESSED,
    RAW,
    SLF_WARNINGREGION_API,
    SLF_WARNREGION_DEF_ID,
)
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (SLF/EnviDat CC-BY; attribution required)"


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return s


def _download(session, url, dest: Path, force=False):
    if dest.exists() and not force and dest.stat().st_size > 10:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = session.get(url, timeout=180)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def _normalize_legacy(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["validDate"], errors="coerce"),
            "sector_id": pd.to_numeric(df["sectorId"], errors="coerce").astype("Int64"),
            "danger_level": pd.to_numeric(df["dangerLevel"], errors="coerce"),
            "elevation_m": pd.to_numeric(df.get("elev"), errors="coerce"),
            "aspect_n": pd.to_numeric(df.get("north"), errors="coerce"),
            "aspect_e": pd.to_numeric(df.get("east"), errors="coerce"),
            "aspect_s": pd.to_numeric(df.get("south"), errors="coerce"),
            "aspect_w": pd.to_numeric(df.get("west"), errors="coerce"),
            "dry_wet": df.get("dryWet"),
            "source_file": "data_2001-2002_2019-2020.csv",
        }
    )
    return out


def _normalize_modern(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["date"], errors="coerce"),
            "sector_id": pd.to_numeric(df["sector_id"], errors="coerce").astype("Int64"),
            "danger_level": pd.to_numeric(df["dangerlevel_tidy"], errors="coerce"),
            "elevation_m": pd.to_numeric(df.get("altitude_tidy"), errors="coerce"),
            "aspect_n": pd.to_numeric(df.get("north_tidy"), errors="coerce"),
            "aspect_e": pd.to_numeric(df.get("east_tidy"), errors="coerce"),
            "aspect_s": pd.to_numeric(df.get("south_tidy"), errors="coerce"),
            "aspect_w": pd.to_numeric(df.get("west_tidy"), errors="coerce"),
            "dry_wet": "dry",
            "decisive_info": df.get("dangerlevel_decisiveInformation"),
            "source_file": source_file,
        }
    )
    return out


def download_warnregions(session, force=False):
    raw_dir = RAW / "slf"
    raw_dir.mkdir(parents=True, exist_ok=True)
    geo_path = raw_dir / f"warnregions_def{SLF_WARNREGION_DEF_ID}.geojson"
    meta_path = raw_dir / f"warnregions_def{SLF_WARNREGION_DEF_ID}.json"
    if force or not geo_path.exists():
        r = session.get(
            f"{SLF_WARNINGREGION_API}/warnregionDefinition/{SLF_WARNREGION_DEF_ID}/geojson",
            timeout=120,
        )
        r.raise_for_status()
        geo_path.write_text(r.text)
    if force or not meta_path.exists():
        r = session.get(
            f"{SLF_WARNINGREGION_API}/warnregionDefinition/{SLF_WARNREGION_DEF_ID}",
            timeout=60,
        )
        r.raise_for_status()
        meta_path.write_text(r.text)
    gdf = gpd.read_file(geo_path)
    if "sector_id" in gdf.columns:
        gdf["sector_id"] = pd.to_numeric(gdf["sector_id"], errors="coerce").astype("Int64")
    out_gpkg = PROCESSED / "slf_warnregions.gpkg"
    gdf.to_file(out_gpkg, driver="GPKG")
    return geo_path, out_gpkg, gdf


def lookup_sector(session, lat, lon, date_str):
    r = session.get(
        f"{SLF_WARNINGREGION_API}/sector/findByLocWGS84",
        params={"lat": float(lat), "lon": float(lon), "date": date_str},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def ingest_slf_danger(force=False):
    ensure_dirs()
    raw_dir = RAW / "slf" / "d_qc"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED / "slf_danger_levels.parquet"
    out_csv = PROCESSED / "slf_danger_levels.csv"
    if out_parquet.exists() and not force:
        geo_path = RAW / "slf" / f"warnregions_def{SLF_WARNREGION_DEF_ID}.geojson"
        if geo_path.exists():
            return out_parquet

    session = _session()
    frames = []
    for name, url in ENVIDAT_D_QC_URLS:
        dest = raw_dir / name
        print(f"SLF/EnviDat download {name}")
        _download(session, url, dest, force=force)
        df = pd.read_csv(dest)
        if "validDate" in df.columns:
            frames.append(_normalize_legacy(df))
        else:
            frames.append(_normalize_modern(df, name))

    danger = pd.concat(frames, ignore_index=True)
    danger = danger.dropna(subset=["date", "sector_id", "danger_level"])
    danger["sector_id"] = danger["sector_id"].astype(int)
    danger["date"] = pd.to_datetime(danger["date"]).dt.normalize()
    danger = danger.sort_values(["date", "sector_id"]).drop_duplicates(
        ["date", "sector_id", "source_file"], keep="last"
    )

    geo_path, gpkg_path, regions = download_warnregions(session, force=force)
    write_table(danger, out_parquet)
    danger.to_csv(out_csv, index=False)
    write_manifest(
        "slf_danger_levels",
        out=str(out_parquet),
        warnregions=str(gpkg_path),
        n_rows=len(danger),
        n_sectors=int(danger["sector_id"].nunique()),
        date_min=str(danger["date"].min().date()),
        date_max=str(danger["date"].max().date()),
        citation=ENVIDAT_D_QC_CITATION,
        license="CC-BY-SA (EnviDat D_QC); warning regions CC BY 4.0 SLF",
        n_warnregion_polygons=len(regions),
    )
    print(
        f"SLF D_QC wrote {len(danger)} rows, "
        f"{danger['sector_id'].nunique()} sectors, "
        f"{danger['date'].min().date()} .. {danger['date'].max().date()}"
    )
    return out_parquet
