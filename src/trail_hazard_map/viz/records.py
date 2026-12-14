import json
from pathlib import Path

import numpy as np

from trail_hazard_map.data.dem import local
from trail_hazard_map.difficulty.ground import on_ground
from trail_hazard_map.registration.horizon import render
from trail_hazard_map.registration.overlay import summits, trail_paths


def milli(values):
    return np.round(np.degrees(values) * 1000).astype(int).tolist()


def snow_data_dir(cfg):
    public = Path(cfg["app"]["folder"]).resolve()
    return public.with_name(public.name + "-snow-private")


def photo_record(cfg, dem, trails, peaks, scorer, lon, lat, camera, width, height, pose, compass, points, surface,
                 *, horizon=None, trail_gps=None):
    eye = float(dem.sample(lon, lat)) + cfg["horizon"]["eye_m"]
    if horizon is None:
        horizon = render(dem, lon, lat, cfg, eye)

    lines = []
    for kind, run in trail_paths(dem, trails, lon, lat, eye, cfg, scorer, include_gps=trail_gps is not None):
        flat = np.empty(2 * len(run))
        flat[0::2], flat[1::2] = run[:, 0], run[:, 1]
        lines.append([kind, milli(flat), np.round(run[:, 3] * 100).astype(int).tolist()])
        if trail_gps is not None:
            trail_gps.append(run[:, 4:6].tolist())
    names = [[name, int(round(np.degrees(az) * 1000)), int(round(np.degrees(el) * 1000)), int(distance), int(round(h))] for name, az, el, distance, h in summits(dem, peaks, lon, lat, eye, cfg)]
    return {
        "camera": {"f": camera.f, "cx": camera.cx, "cy": camera.cy, "k1": camera.k1, "k2": camera.k2, "w": width, "h": height},
        "compass": compass,
        "best": pose,
        "horizon": milli(horizon.elevation[::2]),
        "trails": lines,
        "peaks": names,
        "points": [[int(x), int(y)] for x, y in points],
        "surface": surface,
        "ground": on_ground(surface, camera, pose, cfg),
    }


def script(name, key, record):
    return f"{name}({json.dumps(key)},{json.dumps(record, separators=(',', ':'))});"
