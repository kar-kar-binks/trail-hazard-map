from pathlib import Path

import geopandas as gpd
import pandas as pd


def _as_plain_frame(df):
    if isinstance(df, gpd.GeoDataFrame):
        out = pd.DataFrame(df.drop(columns=["geometry"], errors="ignore"))
    else:
        out = pd.DataFrame(df).drop(columns=["geometry"], errors="ignore")
    return out


def write_table(df, parquet_path: Path, gpkg_path: Path | None = None):
    parquet_path = Path(parquet_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if gpkg_path is not None and isinstance(df, gpd.GeoDataFrame):
        df.to_file(gpkg_path, driver="GPKG")
    flat = _as_plain_frame(df)
    try:
        flat.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception:
        csv_path = parquet_path.with_suffix(".csv")
        flat.to_csv(csv_path, index=False)
        return csv_path


def read_table(path: Path):
    path = Path(path)
    if path.suffix == ".parquet" and path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            csv_path = path.with_suffix(".csv")
            if csv_path.exists():
                return pd.read_csv(csv_path)
            raise
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".gpkg":
        return gpd.read_file(path)
    return pd.read_parquet(path)
