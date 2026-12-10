"""End-to-end Continental U.S. dataset builder (Mattertal + pan-European format)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trail_hazard_map.data.assemble_training import assemble_training_samples
from trail_hazard_map.data.config_us import PROCESSED, US_PHOTO_DOWNLOAD_MAX
from trail_hazard_map.data.ingest_open_meteo import _cell, fetch_daily_weather
from trail_hazard_map.data.ingest_us_conditions import ingest_us_conditions
from trail_hazard_map.data.ingest_us_photos import (
    download_us_photos,
    match_us_photos_to_segments,
)
from trail_hazard_map.data.ingest_us_trails import ingest_us_trails
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def _attach_weather(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    if df.empty or date_col not in df.columns:
        return df
    out = df.copy()
    out["_wx_date"] = pd.to_datetime(out[date_col], errors="coerce").dt.normalize()
    wx_in = out.dropna(subset=["lat", "lon", "_wx_date"])[["lat", "lon", "_wx_date"]].rename(
        columns={"_wx_date": "date"}
    )
    if wx_in.empty:
        return out.drop(columns=["_wx_date"])
    fetch_daily_weather(wx_in, force=False)
    wx = read_table(PROCESSED / "open_meteo_daily.parquet")
    wx["date"] = pd.to_datetime(wx["date"], errors="coerce").dt.normalize()
    cells = [
        _cell(r.lat, r.lon) if pd.notna(r.lat) and pd.notna(r.lon) else (None, None)
        for r in out.itertuples()
    ]
    out["lat_cell"] = [c[0] for c in cells]
    out["lon_cell"] = [c[1] for c in cells]
    out = out.merge(
        wx.rename(
            columns={
                "date": "_wx_date",
                "temperature_2m_mean": "wx_temp_c",
                "precipitation_sum": "wx_precip_mm",
                "snowfall_sum": "wx_snowfall_cm",
            }
        )[["_wx_date", "lat_cell", "lon_cell", "wx_temp_c", "wx_precip_mm", "wx_snowfall_cm"]],
        on=["_wx_date", "lat_cell", "lon_cell"],
        how="left",
    )
    return out.drop(columns=["_wx_date", "lat_cell", "lon_cell"], errors="ignore")


def build_us_dataset(
    aoi_ids=None,
    force=False,
    skip_download=False,
    max_download=US_PHOTO_DOWNLOAD_MAX,
    download_workers=6,
    caic_pages=40,
    assemble=True,
):
    ensure_dirs()
    trails_rep = ingest_us_trails(aoi_ids=aoi_ids, force=force)
    cond_rep = ingest_us_conditions(force=force, caic_pages=caic_pages)
    photos_df = match_us_photos_to_segments(aoi_ids=aoi_ids, force=force)

    dl_rep = {"downloaded": 0, "exists": 0, "failed": 0}
    if not skip_download and len(photos_df):
        dl_rep = download_us_photos(photos_df, max_download=max_download, workers=download_workers)

    # Mark which photos exist locally & attach Open-Meteo daily weather
    if len(photos_df):
        photos_df = photos_df.copy()
        photos_df["downloaded"] = photos_df["photo_path"].apply(
            lambda p: bool(p) and Path(str(p)).exists() and Path(str(p)).stat().st_size > 1000
        )
        photos_df = _attach_weather(photos_df, "capture_date")
        write_table(photos_df, PROCESSED / "us_matched_ground_truth_qc_pass.parquet")
        photos_df.to_csv(PROCESSED / "us_matched_ground_truth_qc_pass.csv", index=False)

    cond_path = PROCESSED / "us_conditions.parquet"
    if cond_path.exists():
        cdf = read_table(cond_path)
        if len(cdf):
            cdf = _attach_weather(cdf, "date")
            write_table(cdf, cond_path)
            cdf.to_csv(PROCESSED / "us_conditions.csv", index=False)

    train_rep = None
    if assemble:
        train_rep = assemble_training_samples(force=True)

    summary = {
        "n_segments": trails_rep.get("n_segments", 0),
        "n_segments_labeled": trails_rep.get("n_labeled", 0),
        "n_conditions": cond_rep.get("n_conditions", 0),
        "n_photos_qc_pass": len(photos_df),
        "n_photos_downloaded": int(photos_df["downloaded"].sum()) if len(photos_df) else 0,
        "download_stats": str(dl_rep),
        "training_samples_total": train_rep.get("n_samples") if train_rep else None,
    }
    write_manifest("us_build_dataset", **summary)
    print("Continental U.S. dataset build complete:", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)
    return summary


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="build-us-dataset")
    ap.add_argument("--aois", nargs="*", default=None, help="Optional subset of US AOI IDs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--max-download", type=int, default=US_PHOTO_DOWNLOAD_MAX)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--caic-pages", type=int, default=40)
    ap.add_argument("--no-assemble", action="store_true")
    args = ap.parse_args(argv)
    build_us_dataset(
        aoi_ids=args.aois,
        force=args.force,
        skip_download=args.skip_download,
        max_download=args.max_download,
        download_workers=args.workers,
        caic_pages=args.caic_pages,
        assemble=not args.no_assemble,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
