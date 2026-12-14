import base64
import json
from pathlib import Path

import numpy as np

from trail_hazard_map.data.trails import densify
from trail_hazard_map.registration.overlay import KINDS

METRES_PER_DEGREE = 111320.0


def centres(positions, reach):
    found = []
    for lat, lon in positions:
        if not any(abs(lat - a) * METRES_PER_DEGREE < reach and abs(lon - o) * METRES_PER_DEGREE * np.cos(np.radians(a)) < reach for a, o in found):
            near = [(b, p) for b, p in positions if abs(b - lat) * METRES_PER_DEGREE < reach and abs(p - lon) * METRES_PER_DEGREE * np.cos(np.radians(lat)) < reach]
            found.append(tuple(np.median(np.array(near), 0).tolist()))
    return found


def region(dem, trails, peaks, scorer, lat, lon, cfg):
    c = cfg["terrain3d"]
    half, size = c["half_m"], c["grid"]
    per_lon = METRES_PER_DEGREE * np.cos(np.radians(lat))
    offsets = np.linspace(-half, half, size)
    lons = lon + offsets / per_lon
    lats = lat + offsets[::-1] / METRES_PER_DEGREE
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    heights = dem.sample(grid_lon, grid_lat)
    heights = np.nan_to_num(heights)
    base = min(0, int(np.floor(heights.min())))
    packed = np.clip((heights - base) * 10, 0, 65535).astype("<u2")
    east0, north0 = trails.project(lon, lat)
    lines = []
    for kind, line in trails.within(float(east0), float(north0), half * 1.42):
        points = densify(line, cfg["difficulty"]["spacing_m"])
        if len(points) < 2:
            continue
        point_lon, point_lat = trails.unproject(points[:, 0], points[:, 1])
        x = (point_lon - lon) * per_lon
        y = (point_lat - lat) * METRES_PER_DEGREE
        inside = (np.abs(x) < half) & (np.abs(y) < half)
        if not inside.any():
            continue
        terrain = scorer.terrain(points)
        seen = scorer.seen(points)
        z = dem.sample(point_lon, point_lat)
        start = 0
        for end in range(1, len(points) + 1):
            if end == len(points) or inside[end] != inside[start]:
                if inside[start] and end - start > 1:
                    part = slice(start, end)
                    lines.append(
                        {
                            "k": KINDS.index(kind) if kind in KINDS else 0,
                            "p": np.round(np.column_stack([x[part], y[part], z[part]])).astype(int).ravel().tolist(),
                            "t": np.round(terrain[part] * 100).astype(int).tolist(),
                            "s": np.round(seen[part] * 100).astype(int).tolist(),
                        }
                    )
                start = end
    named = []
    for peak in peaks:
        x = (peak["lon"] - lon) * per_lon
        y = (peak["lat"] - lat) * METRES_PER_DEGREE
        if abs(x) < half and abs(y) < half:
            z = float(dem.sample(peak["lon"], peak["lat"]))
            named.append([peak["name"], int(round(float(x))), int(round(float(y))), int(round(z))])
    named.sort(key=lambda n: -n[3])
    return {"lat": lat, "lon": lon, "half": half, "size": size, "base": base, "heights": base64.b64encode(packed.tobytes()).decode(), "trails": lines, "peaks": named[: c["peaks"]]}


def write_regions(out, dem, trails, peaks, scorer, photos, cfg, log=print):
    folder = Path(out) / "terrain"
    folder.mkdir(parents=True, exist_ok=True)
    found = centres([(p.lat, p.lon) for p in photos], cfg["terrain3d"]["half_m"] * 0.7)
    listing = []
    for n, (lat, lon) in enumerate(found):
        data = region(dem, trails, peaks, scorer, lat, lon, cfg)
        (folder / f"{n}.js").write_text(f"TG.region({n},{json.dumps(data, separators=(',', ':'))});")
        listing.append([round(lat, 6), round(lon, 6), cfg["terrain3d"]["half_m"]])
        log(f"app: terrain region {n + 1}/{len(found)} with {len(data['trails'])} trail pieces")
    (Path(out) / "data" / "regions.js").write_text("window.REGIONS=" + json.dumps(listing) + ";")
