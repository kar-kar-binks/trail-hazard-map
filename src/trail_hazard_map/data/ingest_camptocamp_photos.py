"""Download Camptocamp outing photos and link them to condition-labeled trips."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests
from pyproj import Transformer

from trail_hazard_map.data.config_swiss import C2C_API, C2C_DETAIL_SLEEP_S, PROCESSED, RAW
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (Camptocamp images; respect per-image license)"
C2C_MEDIA = "https://media.camptocamp.org/c2corg-active"
DEFAULT_SIZE = "MI"  # 400px box; use BI for larger training crops


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return s


def _to_wgs84(geom_obj):
    if not geom_obj:
        return None, None
    raw = geom_obj.get("geom") if isinstance(geom_obj, dict) else None
    if not raw:
        return None, None
    try:
        gj = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return None, None
    coords = gj.get("coordinates")
    if not coords or len(coords) < 2:
        return None, None
    x, y = float(coords[0]), float(coords[1])
    if abs(x) <= 180 and abs(y) <= 90:
        return x, y
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(x, y)
    return float(lon), float(lat)


def _thumb_filename(filename: str, size: str) -> str:
    if not size:
        return filename
    if "." not in filename:
        return filename + size
    stem, ext = filename.rsplit(".", 1)
    if ext.lower() == "svg":
        return f"{stem}{size}.jpg"
    return f"{stem}{size}.{ext}"


def image_url(filename: str, size: str = DEFAULT_SIZE) -> str:
    return f"{C2C_MEDIA}/{_thumb_filename(filename, size)}"


def proxy_url(document_id: int, size: str = DEFAULT_SIZE) -> str:
    if size:
        return f"{C2C_API}/images/proxy/{document_id}?size={size}"
    return f"{C2C_API}/images/proxy/{document_id}"


def _license_id(lic):
    if isinstance(lic, dict):
        return lic.get("id") or ""
    return str(lic or "")


def _title(locales):
    if not locales:
        return ""
    for lang in ("en", "fr", "de", "it", "es"):
        for loc in locales:
            if loc.get("lang") == lang and loc.get("title"):
                return loc["title"]
    return locales[0].get("title") or ""


def _images_from_detail(detail: dict) -> list[dict]:
    imgs = ((detail.get("associations") or {}).get("images")) or []
    rows = []
    for im in imgs:
        filename = im.get("filename")
        if not filename:
            continue
        lon, lat = _to_wgs84(im.get("geometry"))
        rows.append(
            {
                "image_id": int(im["document_id"]),
                "filename": filename,
                "width": im.get("width"),
                "height": im.get("height"),
                "date_time": im.get("date_time"),
                "image_type": im.get("image_type"),
                "title": _title(im.get("locales")),
                "lon": lon,
                "lat": lat,
                "license": _license_id(im.get("license")),
            }
        )
    return rows


def _load_outing_priority(outings_path: Path) -> pd.DataFrame:
    df = read_table(outings_path).copy()
    if "img_count" not in df.columns:
        df["img_count"] = 0
    df["img_count"] = pd.to_numeric(df["img_count"], errors="coerce").fillna(0).astype(int)
    df = df[df["img_count"] > 0].copy()
    # Prefer CH, then rated trips, then more images.
    country = df.get("country", pd.Series([""] * len(df))).fillna("").astype(str)
    df["_prio_country"] = country.map(
        lambda c: 0 if c == "Switzerland" else 1 if c in {"France", "Italy", "Austria", "Spain", "Slovenia"} else 2
    )
    df["_prio_rated"] = (~df.get("condition_rating", pd.Series(dtype=object)).notna()).astype(int)
    df["_prio_imgs"] = -df["img_count"]
    return df.sort_values(["_prio_country", "_prio_rated", "_prio_imgs", "document_id"])


def _download_image(session, image_id: int, filename: str, dest: Path, size: str) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    urls = [image_url(filename, size), proxy_url(image_id, size)]
    tmp = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        try:
            r = session.get(url, timeout=120, allow_redirects=True)
            if r.status_code != 200 or not r.content or "image" not in (r.headers.get("content-type") or ""):
                continue
            tmp.write_bytes(r.content)
            tmp.rename(dest)
            return True
        except Exception:
            continue
    return False


def _finalize_photo_table(
    rows_by_id: dict,
    out_parquet: Path,
    out_csv: Path,
    outings_path: Path,
    photo_dir: Path,
    size: str,
    n_download_fail: int,
    quiet=False,
):
    if not rows_by_id:
        raise RuntimeError("no Camptocamp photos collected")
    df = pd.DataFrame(list(rows_by_id.values()))
    df["outing_date"] = pd.to_datetime(df["outing_date"], errors="coerce")
    df = df.sort_values(["outing_id", "rank_on_outing", "image_id"]).reset_index(drop=True)
    write_table(df, out_parquet)
    df.to_csv(out_csv, index=False)

    outing_ids = set(df.loc[df["downloaded"], "outing_id"].astype(int))
    outings_all = read_table(outings_path)
    outings_all["has_c2c_photo"] = outings_all["document_id"].astype(int).isin(outing_ids)
    write_table(outings_all, outings_path)

    report = {
        "out": str(out_parquet),
        "photo_dir": str(photo_dir),
        "n_photo_rows": len(df),
        "n_downloaded": int(df["downloaded"].sum()),
        "n_download_fail": n_download_fail,
        "n_outings_with_photo": len(outing_ids),
        "size": size,
        "attribution": "Camptocamp.org images; respect each row license field",
    }
    write_manifest("camptocamp_outing_photos", **report)
    if not quiet:
        print("Camptocamp photo ingest complete")
        for k, v in report.items():
            print(f"  {k}: {v}")
    return out_parquet


def ingest_camptocamp_photos(
    force=False,
    size=DEFAULT_SIZE,
    max_outings=None,
    max_photos_per_outing=3,
    max_photos=8000,
    countries=None,
    resume=True,
    checkpoint_every=200,
):
    """
    Build a photo catalog for Camptocamp outings and download thumbnails.

    Uses cached outing detail JSON when available; fetches detail pages otherwise.
    max_photos / max_photos_per_outing: use 0 or None for unlimited.
    resume=True keeps prior catalog rows and skips image_ids already downloaded.
    """
    ensure_dirs()
    outings_path = PROCESSED / "camptocamp_outings_conditions.parquet"
    if not outings_path.exists():
        outings_path = PROCESSED / "camptocamp_outings.parquet"
    if not outings_path.exists():
        raise FileNotFoundError("missing camptocamp outings table; run build-conditions first")

    photo_dir = RAW / "camptocamp" / "photos" / size
    detail_dir = RAW / "camptocamp" / "details"
    photo_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED / "camptocamp_outing_photos.parquet"
    out_csv = PROCESSED / "camptocamp_outing_photos.csv"

    per_outing_cap = None if not max_photos_per_outing else int(max_photos_per_outing)
    photo_cap = None if not max_photos else int(max_photos)

    rows_by_id = {}
    if resume and out_parquet.exists() and not force:
        prior = read_table(out_parquet)
        for row in prior.to_dict(orient="records"):
            rows_by_id[int(row["image_id"])] = row
        print(f"Camptocamp photos: resuming with {len(rows_by_id)} catalog rows")
    elif out_parquet.exists() and not force and not resume:
        return out_parquet

    outings = _load_outing_priority(outings_path)
    if countries:
        want = {c.lower() for c in countries}
        outings = outings[outings["country"].fillna("").str.lower().isin(want)]
    if max_outings is not None:
        outings = outings.head(int(max_outings))

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    n_download = int(sum(1 for r in rows_by_id.values() if r.get("downloaded")))
    n_download_fail = 0
    n_new = 0
    done_ids = {iid for iid, r in rows_by_id.items() if r.get("downloaded") and (photo_dir / f"{iid}.jpg").exists()}

    print(
        f"Camptocamp photos: scanning {len(outings)} outings "
        f"(max_photos={photo_cap or 'all'}, per_outing={per_outing_cap or 'all'}, size={size})"
    )
    for i, outing in enumerate(outings.itertuples(index=False)):
        if photo_cap is not None and n_download >= photo_cap:
            print(f"  hit max_photos={photo_cap}")
            break
        outing_id = int(outing.document_id)
        detail_path = detail_dir / f"{outing_id}.json"
        detail = None
        if detail_path.exists() and detail_path.stat().st_size > 2:
            try:
                detail = json.loads(detail_path.read_text())
            except json.JSONDecodeError:
                detail = None
        if detail is None:
            try:
                r = session.get(f"{C2C_API}/outings/{outing_id}", timeout=120)
                r.raise_for_status()
                detail = r.json()
                detail_path.write_text(json.dumps(detail, ensure_ascii=False))
                time.sleep(C2C_DETAIL_SLEEP_S)
            except Exception as exc:
                print(f"  detail fail {outing_id}: {exc}")
                continue

        images = _images_from_detail(detail)
        if per_outing_cap is not None:
            images = images[:per_outing_cap]
        outing_lon = getattr(outing, "lon", None)
        outing_lat = getattr(outing, "lat", None)
        for rank, im in enumerate(images):
            if photo_cap is not None and n_download >= photo_cap:
                break
            image_id = im["image_id"]
            rel = f"camptocamp/photos/{size}/{image_id}.jpg"
            dest = photo_dir / f"{image_id}.jpg"
            already = image_id in done_ids
            if already:
                ok = True
            else:
                ok = _download_image(session, image_id, im["filename"], dest, size=size)
                if ok:
                    n_download += 1
                    n_new += 1
                    done_ids.add(image_id)
                    time.sleep(0.05)
                else:
                    n_download_fail += 1
            lon = im["lon"] if im["lon"] is not None else outing_lon
            lat = im["lat"] if im["lat"] is not None else outing_lat
            rows_by_id[image_id] = {
                "photo_id": f"c2c_{image_id}",
                "image_id": image_id,
                "outing_id": outing_id,
                "rank_on_outing": rank,
                "filename": im["filename"],
                "title": im["title"],
                "date_time": im["date_time"],
                "captured_at": pd.to_datetime(im["date_time"], errors="coerce", utc=True),
                "lon": lon,
                "lat": lat,
                "width": im["width"],
                "height": im["height"],
                "image_type": im["image_type"],
                "license": im["license"],
                "media_url": image_url(im["filename"], size),
                "proxy_url": proxy_url(image_id, size),
                "photo_path": rel if ok else None,
                "downloaded": ok,
                "size": size,
                "source": "camptocamp",
                "country": getattr(outing, "country", None),
                "condition_rating": getattr(outing, "condition_rating", None),
                "condition_rating_ord": getattr(outing, "condition_rating_ord", None),
                "outing_date": getattr(outing, "date_start", None) or getattr(outing, "outing_date", None),
                "weather_text": getattr(outing, "weather", None),
                "conditions_text": getattr(outing, "conditions", None),
            }
        if i and i % 200 == 0:
            print(f"  outings {i}/{len(outings)}; catalog={len(rows_by_id)}; downloaded={n_download}; new={n_new}")
        if checkpoint_every and i and i % int(checkpoint_every) == 0 and rows_by_id:
            _finalize_photo_table(
                rows_by_id,
                out_parquet,
                out_csv,
                outings_path,
                photo_dir,
                size,
                n_download_fail,
                quiet=True,
            )
            print(f"  checkpoint wrote {len(rows_by_id)} rows")

    return _finalize_photo_table(
        rows_by_id, out_parquet, out_csv, outings_path, photo_dir, size, n_download_fail
    )
