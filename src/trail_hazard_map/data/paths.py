from datetime import datetime, timezone
from pathlib import Path

from trail_hazard_map.data.config_swiss import DATA, INTERIM, MANIFESTS, PROCESSED, RAW


def ensure_dirs():
    for p in (
        DATA,
        RAW / "swiss",
        RAW / "osm",
        RAW / "osm" / "aois",
        INTERIM / "osm_aois",
        RAW / "mapillary",
        RAW / "camptocamp" / "details",
        RAW / "camptocamp" / "photos",
        RAW / "netc",
        RAW / "slf" / "d_qc",
        RAW / "open_meteo",
        RAW / "us" / "usfs",
        RAW / "us" / "nps",
        RAW / "us" / "osm",
        RAW / "us" / "mapillary",
        RAW / "us" / "wikimedia",
        RAW / "us" / "avalanche",
        RAW / "us" / "caic",
        INTERIM / "us",
        INTERIM,
        PROCESSED,
        MANIFESTS,
    ):
        p.mkdir(parents=True, exist_ok=True)


def write_manifest(name, **fields):
    ensure_dirs()
    path = MANIFESTS / f"{name}.txt"
    lines = [f"retrieved_at={datetime.now(timezone.utc).isoformat()}"]
    for k, v in fields.items():
        lines.append(f"{k}={v}")
    path.write_text("\n".join(lines) + "\n")
    return path


def repo_path(*parts) -> Path:
    from trail_hazard_map.data.config_swiss import ROOT

    return ROOT.joinpath(*parts)
