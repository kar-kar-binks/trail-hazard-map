import json
import time
from pathlib import Path

import pandas as pd
import requests
from pyproj import Transformer

from trail_hazard_map.data.config_regions import (
    C2C_DETAIL_ACTIVITIES,
    C2C_LIST_EXTRA_ACTIVITIES,
    C2C_REGION_AREAS,
)
from trail_hazard_map.data.config_swiss import (
    C2C_API,
    C2C_DETAIL_SLEEP_S,
    C2C_PAGE_LIMIT,
    CONDITION_RATING_ORDINAL,
    PILOT_WGS84,
    PROCESSED,
    RAW,
)
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (Camptocamp open API; attribution required)"


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return s


def _to_wgs84_point(geom_obj):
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


def _locale_fields(locales):
    if not locales:
        return "", "", "", "", ""
    preferred = None
    for lang in ("en", "fr", "de", "it", "es", "ca"):
        for loc in locales:
            if loc.get("lang") == lang:
                preferred = loc
                break
        if preferred is not None:
            break
    preferred = preferred or locales[0]
    return (
        preferred.get("lang") or "",
        preferred.get("title") or "",
        preferred.get("weather") or "",
        preferred.get("conditions") or "",
        preferred.get("summary") or "",
    )


def _area_titles(areas):
    titles = []
    for a in areas or []:
        locs = a.get("locales") or []
        title = ""
        for lang in ("en", "fr", "de", "it", "es"):
            for loc in locs:
                if loc.get("lang") == lang and loc.get("title"):
                    title = loc["title"]
                    break
            if title:
                break
        if not title and locs:
            title = locs[0].get("title") or ""
        if title:
            titles.append(title)
    return "|".join(titles)


def _country_from_areas(areas):
    for a in areas or []:
        if a.get("area_type") == "country":
            locs = a.get("locales") or []
            for lang in ("en", "fr", "de", "it"):
                for loc in locs:
                    if loc.get("lang") == lang and loc.get("title"):
                        return loc["title"]
            if locs:
                return locs[0].get("title")
    return None


def _list_outings_once(session, activity, area_id=None, bbox_3857=None, date_range=None, label=""):
    docs = []
    offset = 0
    total = None
    max_offset = 9900  # API rejects offset >= 10000
    while True:
        params = {
            "act": activity,
            "limit": C2C_PAGE_LIMIT,
            "offset": offset,
            "pl": "en",
        }
        if area_id is not None:
            params["a"] = area_id
        if bbox_3857 is not None:
            params["bbox"] = ",".join(str(int(v)) for v in bbox_3857)
        if date_range is not None:
            params["date"] = date_range
        r = session.get(f"{C2C_API}/outings", params=params, timeout=120)
        r.raise_for_status()
        body = r.json()
        batch = body.get("documents") or []
        if total is None:
            total = int(body.get("total") or 0)
            print(f"Camptocamp list {label}{activity}: total={total}")
        docs.extend(batch)
        offset += len(batch)
        if not batch or offset >= total:
            break
        if offset >= max_offset:
            print(f"  warning: hit offset cap at {offset}/{total}; use date windows")
            break
        time.sleep(0.05)
    return docs, total if total is not None else len(docs)


def _date_windows():
    # Chunk large countries so each window stays under the API offset cap.
    windows = []
    for year in range(1985, 2028):
        windows.append(f"{year}-01-01,{year}-12-31")
    return windows


def _list_outings(session, activity, area_id=None, bbox_3857=None, label=""):
    docs, total = _list_outings_once(
        session, activity, area_id=area_id, bbox_3857=bbox_3857, label=label
    )
    if total <= 9900:
        return docs
    print(f"Camptocamp {label}{activity}: splitting by year ({total} > offset cap)")
    by_id = {d["document_id"]: d for d in docs}
    for window in _date_windows():
        part, part_total = _list_outings_once(
            session,
            activity,
            area_id=area_id,
            bbox_3857=bbox_3857,
            date_range=window,
            label=f"{label}{window}/",
        )
        for d in part:
            by_id[d["document_id"]] = d
        if part_total == 0:
            continue
    return list(by_id.values())


def _fetch_detail(session, document_id, cache_dir: Path, force=False):
    path = cache_dir / f"{document_id}.json"
    if path.exists() and not force and path.stat().st_size > 2:
        return json.loads(path.read_text())
    r = session.get(f"{C2C_API}/outings/{document_id}", timeout=120)
    r.raise_for_status()
    detail = r.json()
    path.write_text(json.dumps(detail, ensure_ascii=False))
    time.sleep(C2C_DETAIL_SLEEP_S)
    return detail


def _row_from_list_doc(doc, activity, region_name=None):
    lon, lat = _to_wgs84_point(doc.get("geometry"))
    lang, title, weather, conditions, summary = _locale_fields(doc.get("locales"))
    rating = doc.get("condition_rating")
    return {
        "document_id": int(doc["document_id"]),
        "activity": activity,
        "activities": "|".join(doc.get("activities") or []),
        "date_start": doc.get("date_start"),
        "date_end": doc.get("date_end"),
        "condition_rating": rating,
        "condition_rating_ord": CONDITION_RATING_ORDINAL.get(rating) if rating else None,
        "hiking_rating": doc.get("hiking_rating"),
        "elevation_max": doc.get("elevation_max"),
        "height_diff_up": doc.get("height_diff_up"),
        "lon": lon,
        "lat": lat,
        "area_titles": _area_titles(doc.get("areas")),
        "country": _country_from_areas(doc.get("areas")),
        "c2c_region_query": region_name,
        "title": title,
        "lang": lang,
        "weather": weather,
        "conditions": conditions,
        "summary": summary,
        "img_count": doc.get("img_count"),
        "quality": doc.get("quality"),
        "license": doc.get("license"),
        "detail_fetched": False,
        "source": "camptocamp",
    }


def _merge_detail(row, detail):
    lon, lat = _to_wgs84_point(detail.get("geometry"))
    lang, title, weather, conditions, summary = _locale_fields(detail.get("locales"))
    rating = detail.get("condition_rating") or row.get("condition_rating")
    row.update(
        {
            "condition_rating": rating,
            "condition_rating_ord": CONDITION_RATING_ORDINAL.get(rating) if rating else None,
            "hiking_rating": detail.get("hiking_rating") or row.get("hiking_rating"),
            "elevation_max": detail.get("elevation_max")
            if detail.get("elevation_max") is not None
            else row.get("elevation_max"),
            "elevation_min": detail.get("elevation_min"),
            "elevation_access": detail.get("elevation_access"),
            "height_diff_up": detail.get("height_diff_up")
            if detail.get("height_diff_up") is not None
            else row.get("height_diff_up"),
            "height_diff_down": detail.get("height_diff_down"),
            "frequentation": detail.get("frequentation"),
            "access_condition": detail.get("access_condition"),
            "lon": lon if lon is not None else row.get("lon"),
            "lat": lat if lat is not None else row.get("lat"),
            "area_titles": _area_titles(detail.get("areas")) or row.get("area_titles"),
            "country": _country_from_areas(detail.get("areas")) or row.get("country"),
            "title": title or row.get("title"),
            "lang": lang or row.get("lang"),
            "weather": weather,
            "conditions": conditions,
            "summary": summary,
            "detail_fetched": True,
        }
    )
    return row


def _merge_row(by_id, row):
    prev = by_id.get(row["document_id"])
    if prev is None:
        by_id[row["document_id"]] = row
        return
    acts = set((prev.get("activities") or "").split("|")) | set((row.get("activities") or "").split("|"))
    acts.discard("")
    prev["activities"] = "|".join(sorted(acts))
    if row.get("in_mattertal_bbox"):
        prev["in_mattertal_bbox"] = True
    if row.get("c2c_region_query"):
        regions = set(filter(None, (prev.get("c2c_region_query") or "").split("|")))
        regions.add(row["c2c_region_query"])
        prev["c2c_region_query"] = "|".join(sorted(regions))
    for key in ("country", "lon", "lat", "condition_rating", "title"):
        if not prev.get(key) and row.get(key):
            prev[key] = row[key]
            if key == "condition_rating":
                prev["condition_rating_ord"] = row.get("condition_rating_ord")


def _bbox_3857(wgs84):
    west, south, east, north = wgs84
    t = Transformer.from_crs(4326, 3857, always_xy=True)
    minx, miny = t.transform(west, south)
    maxx, maxy = t.transform(east, north)
    return (minx, miny, maxx, maxy)


def ingest_camptocamp(force=False, fetch_details=True, regions=None):
    ensure_dirs()
    raw_dir = RAW / "camptocamp"
    detail_dir = raw_dir / "details"
    raw_dir.mkdir(parents=True, exist_ok=True)
    detail_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED / "camptocamp_outings.parquet"
    out_csv = PROCESSED / "camptocamp_outings.csv"
    legacy = PROCESSED / "camptocamp_outings_valais.parquet"
    if out_parquet.exists() and not force:
        return out_parquet

    session = _session()
    by_id = {}
    region_list = regions or C2C_REGION_AREAS

    for region in region_list:
        rid = region["id"]
        rname = region["name"]
        for activity in C2C_DETAIL_ACTIVITIES:
            for doc in _list_outings(session, activity, area_id=rid, label=f"{rname}/"):
                row = _row_from_list_doc(doc, activity, region_name=rname)
                _merge_row(by_id, row)

    # Mattertal pilot bbox only for extra ski context (avoid duplicating full Valais).
    bbox3857 = _bbox_3857(PILOT_WGS84)
    for activity in C2C_LIST_EXTRA_ACTIVITIES:
        # List-only ski (no detail fetch); stay under API offset cap.
        docs, total = _list_outings_once(
            session, activity, bbox_3857=bbox3857, label="mattertal-bbox/"
        )
        if total > 9900:
            print(f"Camptocamp mattertal-bbox/{activity}: using first {len(docs)} of {total} (offset cap)")
        for doc in docs:
            row = _row_from_list_doc(doc, activity, region_name="mattertal")
            row["in_mattertal_bbox"] = True
            row["in_valais_bbox"] = True
            _merge_row(by_id, row)

    list_path = raw_dir / "outings_multi_region_list.json"
    list_path.write_text(json.dumps(list(by_id.values()), ensure_ascii=False))

    detail_ids = []
    for doc_id, row in by_id.items():
        acts = set((row.get("activities") or "").split("|"))
        is_foot = bool(acts & set(C2C_DETAIL_ACTIVITIES))
        has_rating = bool(row.get("condition_rating"))
        # Details for foot activities; prefer rated ones first by sorting later.
        if fetch_details and is_foot:
            detail_ids.append((0 if has_rating else 1, doc_id))
    detail_ids = [doc_id for _, doc_id in sorted(set(detail_ids))]

    print(f"Camptocamp: {len(by_id)} unique outings; fetching details for {len(detail_ids)}")
    for i, doc_id in enumerate(detail_ids):
        if i and i % 200 == 0:
            print(f"  details {i}/{len(detail_ids)}")
        try:
            detail = _fetch_detail(session, doc_id, detail_dir, force=False)
            by_id[doc_id] = _merge_detail(by_id[doc_id], detail)
        except Exception as exc:
            by_id[doc_id]["detail_error"] = str(exc)

    df = pd.DataFrame(by_id.values())
    if "date_start" in df.columns:
        df["date_start"] = pd.to_datetime(df["date_start"], errors="coerce")
        df["date_end"] = pd.to_datetime(df["date_end"], errors="coerce")
    df["has_written_weather"] = df["weather"].fillna("").astype(str).str.len() > 0
    df["has_written_conditions"] = df["conditions"].fillna("").astype(str).str.len() > 0
    df["has_condition_rating"] = df["condition_rating"].notna() & (df["condition_rating"].astype(str).str.len() > 0)

    write_table(df, out_parquet)
    df.to_csv(out_csv, index=False)
    # Keep legacy filename as a copy for older join paths.
    write_table(df, legacy)
    df.to_csv(PROCESSED / "camptocamp_outings_valais.csv", index=False)
    write_manifest(
        "camptocamp_outings",
        out=str(out_parquet),
        n_outings=len(df),
        n_with_condition_rating=int(df["has_condition_rating"].sum()),
        n_with_weather_text=int(df["has_written_weather"].sum()),
        n_with_conditions_text=int(df["has_written_conditions"].sum()),
        n_details_fetched=int(df["detail_fetched"].fillna(False).sum()),
        regions=",".join(r["name"] for r in region_list),
        attribution="Camptocamp.org; respect license field on each outing",
    )
    print(
        f"Camptocamp wrote {len(df)} outings "
        f"({int(df['has_condition_rating'].sum())} rated, "
        f"{int(df['has_written_weather'].sum())} with weather text)"
    )
    return out_parquet
