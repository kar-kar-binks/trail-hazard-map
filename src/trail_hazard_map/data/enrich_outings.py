from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from trail_hazard_map.data.config_swiss import PROCESSED
from trail_hazard_map.data.ingest_open_meteo import fetch_daily_weather
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def enrich_camptocamp_outings(
    c2c_path=None,
    danger_path=None,
    regions_path=None,
    force=False,
):
    ensure_dirs()
    if c2c_path is None:
        if (PROCESSED / "camptocamp_outings.parquet").exists():
            c2c_path = PROCESSED / "camptocamp_outings.parquet"
        else:
            c2c_path = PROCESSED / "camptocamp_outings_valais.parquet"
    c2c_path = Path(c2c_path)
    danger_path = Path(danger_path or (PROCESSED / "slf_danger_levels.parquet"))
    regions_path = Path(regions_path or (PROCESSED / "slf_warnregions.gpkg"))
    out_parquet = PROCESSED / "camptocamp_outings_conditions.parquet"
    out_csv = PROCESSED / "camptocamp_outings_conditions.csv"
    if out_parquet.exists() and not force:
        return out_parquet

    c2c = read_table(c2c_path).copy()
    c2c["date_start"] = pd.to_datetime(c2c["date_start"], errors="coerce")
    c2c["outing_date"] = c2c["date_start"].dt.normalize()

    c2c["slf_sector_id"] = pd.NA
    c2c["slf_sector_name"] = pd.NA
    if regions_path.exists() and c2c["lon"].notna().any():
        regions = gpd.read_file(regions_path)
        if regions.crs is None:
            regions = regions.set_crs(4326)
        else:
            regions = regions.to_crs(4326)
        regions["sector_id"] = pd.to_numeric(regions["sector_id"], errors="coerce").astype("Int64")
        valid = c2c["lon"].notna() & c2c["lat"].notna()
        pts = gpd.GeoDataFrame(
            c2c.loc[valid].reset_index(drop=False),
            geometry=[Point(xy) for xy in zip(c2c.loc[valid, "lon"], c2c.loc[valid, "lat"])],
            crs=4326,
        )
        joined = gpd.sjoin(
            pts,
            regions[["sector_id", "sector_name", "geometry"]],
            how="left",
            predicate="within",
        )
        joined = joined[~joined.index.duplicated(keep="first")]
        c2c.loc[joined["index"], "slf_sector_id"] = joined["sector_id"].values
        c2c.loc[joined["index"], "slf_sector_name"] = joined["sector_name"].values

    if danger_path.exists():
        danger = read_table(danger_path)
        danger["date"] = pd.to_datetime(danger["date"]).dt.normalize()
        danger["sector_id"] = pd.to_numeric(danger["sector_id"], errors="coerce").astype("Int64")
        keep = danger.sort_values("danger_level", ascending=False).drop_duplicates(
            ["date", "sector_id"], keep="first"
        )
        c2c = c2c.merge(
            keep[["date", "sector_id", "danger_level", "elevation_m"]].rename(
                columns={
                    "date": "outing_date",
                    "sector_id": "slf_sector_id",
                    "danger_level": "slf_danger_level",
                    "elevation_m": "slf_danger_elevation_m",
                }
            ),
            on=["outing_date", "slf_sector_id"],
            how="left",
        )
    else:
        c2c["slf_danger_level"] = np.nan
        c2c["slf_danger_elevation_m"] = np.nan

    # Prefer Mattertal / rated outings for weather pull to stay within Open-Meteo limits.
    wx_mask = c2c["lat"].notna() & c2c["lon"].notna() & c2c["outing_date"].notna()
    if "in_mattertal_bbox" in c2c.columns:
        wx_mask = wx_mask & (
            c2c["in_mattertal_bbox"].fillna(False)
            | c2c["condition_rating"].notna()
        )
    wx_input = c2c.loc[wx_mask, ["lat", "lon", "outing_date"]].rename(columns={"outing_date": "date"})
    weather_path = fetch_daily_weather(wx_input, force=False, precision=0.25)
    weather = read_table(weather_path)
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    from trail_hazard_map.data.ingest_open_meteo import _cell

    cells = [_cell(r.lat, r.lon, precision=0.25) if pd.notna(r.lat) and pd.notna(r.lon) else (None, None) for r in c2c.itertuples()]
    c2c["lat_cell"] = [c[0] for c in cells]
    c2c["lon_cell"] = [c[1] for c in cells]
    c2c = c2c.merge(
        weather.rename(columns={"date": "outing_date"}),
        on=["outing_date", "lat_cell", "lon_cell"],
        how="left",
    )
    c2c = c2c.rename(
        columns={
            "temperature_2m_mean": "wx_temp_c",
            "precipitation_sum": "wx_precip_mm",
            "rain_sum": "wx_rain_mm",
            "snowfall_sum": "wx_snowfall_cm",
            "weathercode": "wx_weathercode",
        }
    ).drop(columns=["lat_cell", "lon_cell"], errors="ignore")

    c2c["weather_varying_risk"] = np.where(
        c2c["slf_danger_level"].notna(),
        c2c["slf_danger_level"],
        c2c["condition_rating_ord"],
    )
    c2c["risk_label_source"] = np.where(
        c2c["slf_danger_level"].notna(),
        "slf_danger",
        np.where(c2c["condition_rating"].notna(), "camptocamp_condition", "none"),
    )

    write_table(c2c, out_parquet)
    c2c.to_csv(out_csv, index=False)
    report = {
        "out": str(out_parquet),
        "n_outings": len(c2c),
        "n_with_condition_rating": int(c2c["condition_rating"].notna().sum()),
        "n_with_weather_text": int(c2c["weather"].fillna("").astype(str).str.len().gt(0).sum()),
        "n_with_conditions_text": int(c2c["conditions"].fillna("").astype(str).str.len().gt(0).sum()),
        "n_with_slf_danger": int(c2c["slf_danger_level"].notna().sum()),
        "n_with_open_meteo": int(c2c["wx_temp_c"].notna().sum()) if "wx_temp_c" in c2c.columns else 0,
    }
    write_manifest("camptocamp_outings_conditions", **report)
    print("Camptocamp outing enrichment complete")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return out_parquet
