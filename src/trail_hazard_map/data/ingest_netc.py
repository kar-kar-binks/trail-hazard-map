import re
import time
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

from trail_hazard_map.data.config_regions import (
    NE_PEAK_COORDS,
    NETC_INDEX_URL,
    NETC_MAX_PAGES,
    NETC_PAGE_SIZE,
    NETC_SLEEP_S,
    NETC_STATES,
    NETC_SURFACE_RISK,
)
from trail_hazard_map.data.config_swiss import PROCESSED, RAW
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (NewEnglandTrailConditions public reports)"


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html"})
    return s


def _parse_date(text, default_year=None):
    if not text:
        return None
    text = re.sub(r"\s+", " ", text).strip()
    # Strip trailing reporter name after year or after day number.
    m = re.match(
        r"^(?P<header>(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+"
        r"(?P<mon>[A-Za-z]{3,9})\.? (?P<day>\d{1,2})(?:,? (?P<year>20\d{2}))?)",
        text,
    )
    if not m:
        return None
    mon = m.group("mon")[:3].title()
    day = int(m.group("day"))
    year = int(m.group("year")) if m.group("year") else (default_year or datetime.utcnow().year)
    for fmt in ("%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(f"{mon} {day} {year}", fmt.replace("%B", "%b") if len(mon) == 3 else fmt)
        except ValueError:
            continue
    try:
        return datetime.strptime(f"{mon} {day} {year}", "%b %d %Y")
    except ValueError:
        return None


def _surface_risk(surface_text):
    if not surface_text:
        return None, []
    # Expand truncated ellipsis tokens lightly
    text = surface_text.replace("…", "").replace("...", "")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    matched = []
    scores = []
    for p in parts:
        if p in NETC_SURFACE_RISK:
            matched.append(p)
            scores.append(NETC_SURFACE_RISK[p])
            continue
        for key, val in NETC_SURFACE_RISK.items():
            if p.lower() in key.lower() or key.lower().startswith(p.lower().rstrip(" -")):
                matched.append(key)
                scores.append(val)
                break
    if not scores:
        for key, val in NETC_SURFACE_RISK.items():
            if key.lower() in text.lower():
                matched.append(key)
                scores.append(val)
    if not scores:
        return None, parts
    return int(max(scores)), matched


def _geocode_peaks(peaks_text):
    if not peaks_text:
        return None, None, None
    low = peaks_text.lower()
    # Prefer longer name matches.
    for name, (lat, lon) in sorted(NE_PEAK_COORDS.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(name)}\b", low):
            return lat, lon, name
    return None, None, None


def _parse_index_page(html, default_year=None):
    soup = BeautifulSoup(html, "lxml")
    by_id = {}
    for tr in soup.find_all("tr"):
        link = tr.select_one("a[href*='viewreport.php?entryid=']")
        if link is None:
            continue
        href = link.get("href") or ""
        m = re.search(r"entryid=(\d+)", href)
        if not m:
            continue
        entry_id = int(m.group(1))
        if entry_id in by_id:
            continue
        cells = [c.get_text(" ", strip=True) for c in tr.find_all("td")]
        if len(cells) < 4:
            continue
        peaks = cells[1]
        date_text = cells[2]
        surface = cells[3]
        risk, parts = _surface_risk(surface)
        lat, lon, peak_key = _geocode_peaks(peaks)
        state_m = re.search(r"(?:^|/)([a-z]{2})/viewreport", href)
        by_id[entry_id] = {
            "entry_id": entry_id,
            "peaks_trails": peaks,
            "date_text": date_text,
            "report_date": _parse_date(date_text, default_year=default_year),
            "surface_conditions": surface,
            "surface_parts": "|".join(parts),
            "condition_rating_ord": risk,
            "lat": lat,
            "lon": lon,
            "peak_key": peak_key,
            "state": state_m.group(1) if state_m else "nh",
            "report_url": href
            if href.startswith("http")
            else f"https://www.newenglandtrailconditions.com/{href.lstrip('/')}",
            "source": "newenglandtrailconditions",
            "has_gps": lat is not None,
        }
    return list(by_id.values())


def _enrich_from_detail(session, row, raw_dir, force=False):
    """Fill year / full surface from the report page when index data is thin."""
    entry_id = row["entry_id"]
    state = row.get("state") or "nh"
    cache = raw_dir / "details" / f"{state}_{entry_id}.html"
    cache.parent.mkdir(parents=True, exist_ok=True)
    html = None
    if cache.exists() and not force and cache.stat().st_size > 100:
        html = cache.read_text(errors="replace")
    else:
        states = [state] + [s for s in NETC_STATES if s != state]
        for st in states:
            url = f"https://www.newenglandtrailconditions.com/{st}/viewreport.php?entryid={entry_id}"
            r = session.get(url, timeout=60)
            if r.status_code == 200 and "Surface Conditions" in r.text:
                html = r.text
                cache.write_text(html)
                row["state"] = st
                row["report_url"] = url
                time.sleep(NETC_SLEEP_S)
                break
            time.sleep(0.1)
    if not html:
        return row
    soup = BeautifulSoup(html, "lxml")
    fields = {}
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) >= 2 and cells[0].endswith(":"):
            fields[cells[0].rstrip(":").strip().lower()] = cells[1].strip()
        elif len(cells) >= 2 and cells[0].lower() in {"peaks", "trails:", "trails"}:
            key = cells[0].rstrip(":").strip().lower()
            fields[key] = cells[1].strip()
    if fields.get("date of hike"):
        row["date_text"] = fields["date of hike"]
        row["report_date"] = _parse_date(fields["date of hike"], default_year=datetime.utcnow().year)
    if fields.get("surface conditions"):
        row["surface_conditions"] = fields["surface conditions"]
        risk, parts = _surface_risk(row["surface_conditions"])
        row["condition_rating_ord"] = risk
        row["surface_parts"] = "|".join(parts)
    peaks = fields.get("peaks")
    if peaks and "latest trail conditions" not in peaks.lower():
        trails = fields.get("trails") or fields.get("trails:")
        row["peaks_trails"] = f"{peaks} via {trails}" if trails else peaks
        lat, lon, peak_key = _geocode_peaks(row["peaks_trails"])
        row["lat"], row["lon"], row["peak_key"] = lat, lon, peak_key
        row["has_gps"] = lat is not None
    elif row.get("peaks_trails"):
        lat, lon, peak_key = _geocode_peaks(row["peaks_trails"])
        if lat is not None:
            row["lat"], row["lon"], row["peak_key"] = lat, lon, peak_key
            row["has_gps"] = True
    return row


def ingest_netc(force=False, max_pages=None, fetch_details=True, detail_limit=None):
    ensure_dirs()
    raw_dir = RAW / "netc"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED / "netc_reports.parquet"
    out_csv = PROCESSED / "netc_reports.csv"
    if out_parquet.exists() and not force:
        return out_parquet

    session = _session()
    pages = max_pages if max_pages is not None else NETC_MAX_PAGES
    all_rows = []
    default_year = datetime.utcnow().year
    # State indexes paginate correctly; the root index does not.
    for state in NETC_STATES:
        empty_pages = 0
        for page in range(pages):
            limit1 = page * NETC_PAGE_SIZE
            limit2 = limit1 + NETC_PAGE_SIZE
            url = f"https://www.newenglandtrailconditions.com/{state}/index.php?limit1={limit1}&limit2={limit2}"
            cache = raw_dir / f"index_{state}_{limit1}_{limit2}.html"
            if cache.exists() and not force and cache.stat().st_size > 100:
                html = cache.read_text(errors="replace")
            else:
                r = session.get(url, timeout=60)
                if r.status_code >= 400:
                    print(f"NETC {state} stop at page {page}: HTTP {r.status_code}")
                    break
                html = r.text
                cache.write_text(html)
                time.sleep(NETC_SLEEP_S)
            batch = _parse_index_page(html, default_year=default_year)
            if not batch:
                empty_pages += 1
                if empty_pages >= 2:
                    print(f"NETC {state}: empty pages; moving on")
                    break
                continue
            empty_pages = 0
            for row in batch:
                row["state"] = state
            all_rows.extend(batch)
            if page % 20 == 0:
                print(f"NETC {state} pages {page + 1}/{pages}; rows so far {len(all_rows)}")

    if not all_rows:
        raise RuntimeError("NETC ingest returned no rows")

    # Deduplicate preserving order
    by_id = {}
    for r in all_rows:
        by_id.setdefault(r["entry_id"], r)
    rows = list(by_id.values())

    if fetch_details:
        need = []
        for i, row in enumerate(rows):
            surface = row.get("surface_conditions") or ""
            needs = (
                ("..." in surface)
                or (row.get("report_date") is None)
                or (not row.get("peaks_trails"))
                or (not row.get("has_gps"))
            )
            if needs:
                need.append(i)
        if detail_limit is not None:
            need = need[:detail_limit]
        print(f"NETC fetching details for {len(need)}/{len(rows)} reports")
        for n, i in enumerate(need):
            if n and n % 100 == 0:
                print(f"  netc details {n}/{len(need)}")
            try:
                rows[i] = _enrich_from_detail(session, rows[i], raw_dir, force=False)
            except Exception as exc:
                rows[i]["detail_error"] = str(exc)

    df = pd.DataFrame(rows).drop_duplicates("entry_id")
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    lats, lons, keys = [], [], []
    for peaks, lat0, lon0, key0 in zip(
        df["peaks_trails"].fillna(""),
        df["lat"],
        df["lon"],
        df.get("peak_key", pd.Series([None] * len(df))),
    ):
        if pd.notna(lat0) and pd.notna(lon0):
            lats.append(lat0)
            lons.append(lon0)
            keys.append(key0)
        else:
            lat, lon, key = _geocode_peaks(peaks)
            lats.append(lat)
            lons.append(lon)
            keys.append(key)
    df["lat"] = lats
    df["lon"] = lons
    df["peak_key"] = keys
    df["has_gps"] = df["lat"].notna() & df["lon"].notna()
    df["has_condition_rating"] = df["condition_rating_ord"].notna()
    write_table(df, out_parquet)
    df.to_csv(out_csv, index=False)
    write_manifest(
        "netc_reports",
        out=str(out_parquet),
        n_reports=len(df),
        n_with_surface=int(df["surface_conditions"].fillna("").astype(str).str.len().gt(0).sum()),
        n_with_gps=int(df["has_gps"].sum()),
        n_with_risk=int(df["has_condition_rating"].sum()),
        attribution="NewEnglandTrailConditions.com public trip reports",
    )
    print(
        f"NETC wrote {len(df)} reports "
        f"({int(df['has_gps'].sum())} with GPS peak match, "
        f"{int(df['has_condition_rating'].sum())} with surface risk)"
    )
    return out_parquet
