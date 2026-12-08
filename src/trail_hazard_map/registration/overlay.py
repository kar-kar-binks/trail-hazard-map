import numpy as np

from trail_hazard_map.data.dem import local
from trail_hazard_map.data.projection import lv95_to_wgs84, wgs84_to_lv95
from trail_hazard_map.data.trails import densify

from .horizon import drop, visible

KINDS = ("Wanderweg", "Bergwanderweg", "Alpinwanderweg")


def angles_of(east, north, height, eye, refraction):
    distance = np.hypot(east, north)
    return np.arctan2(east, north), np.arctan2(height - eye - drop(distance, refraction), np.maximum(distance, 1.0))


def trail_paths(dem, trails, lon, lat, eye, cfg, scorer=None, *, include_gps=False):
    c = cfg["overlay"]
    east0, north0 = wgs84_to_lv95(lon, lat)
    pieces, scores = [], []
    for kind, line in trails.within(east0, north0, c["trail_radius_m"]):
        points = densify(line, c["trail_spacing_m"])
        pieces.append((KINDS.index(kind) if kind in KINDS else 0, points))
        if scorer is not None:
            scores.append(scorer(points))
    if not pieces:
        return []
    every = np.concatenate([p for _, p in pieces])
    lons, lats = lv95_to_wgs84(every[:, 0], every[:, 1])
    east, north = local(lon, lat, lons, lats)
    height = dem.sample(lons, lats) + c["trail_lift_m"]
    distance = np.hypot(east, north)
    near = (distance > c["trail_min_m"]) & (distance < c["trail_radius_m"])
    seen = np.zeros(len(every), bool)
    seen[near] = visible(dem, lon, lat, eye, east[near], north[near], height[near], cfg)
    azimuth, elevation = angles_of(east, north, height, eye, cfg["horizon"]["refraction"])
    paths, start = [], 0
    level = np.concatenate(scores) if scorer is not None else np.zeros(len(every))
    for kind, points in pieces:
        run = []
        for i in range(start, start + len(points)):
            if seen[i]:
                point = (azimuth[i], elevation[i], distance[i], level[i])
                if include_gps:
                    point += (lons[i], lats[i])
                run.append(point)
            else:
                if len(run) > 1:
                    paths.append((kind, np.array(run)))
                run = []
        if len(run) > 1:
            paths.append((kind, np.array(run)))
        start += len(points)
    return paths


def summits(dem, peaks, lon, lat, eye, cfg):
    c = cfg["overlay"]
    lons = np.array([p["lon"] for p in peaks])
    lats = np.array([p["lat"] for p in peaks])
    east, north = local(lon, lat, lons, lats)
    distance = np.hypot(east, north)
    chosen = np.nonzero((distance > c["peak_min_m"]) & (distance < cfg["horizon"]["far_m"]))[0]
    if len(chosen) == 0:
        return []
    height = dem.sample(lons[chosen], lats[chosen])
    seen = visible(dem, lon, lat, eye, east[chosen], north[chosen], height + c["peak_lift_m"], cfg)
    azimuth, elevation = angles_of(east[chosen], north[chosen], height, eye, cfg["horizon"]["refraction"])
    found = [(peaks[k]["name"], azimuth[n], elevation[n], distance[k], float(height[n])) for n, k in enumerate(chosen) if seen[n]]
    return sorted(found, key=lambda f: -f[4] + f[3] * 0.02)[: c["peak_limit"]]
