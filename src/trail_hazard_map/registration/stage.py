import json
import zlib
from pathlib import Path

import numpy as np

from trail_hazard_map.data.dem import Dem

from .align import align, evidence, refine
from .horizon import render


def split_of(photo):
    return "dev" if zlib.crc32(photo.sequence.encode()) % 2 == 0 else "test"


def register_photo(ctx, dem, photo, compass, horizon=None, sky=None):
    rgb, _ = ctx.image(photo)
    rgb = rgb / 255.0 if rgb.max() > 1.01 else rgb
    camera = ctx.camera(photo, rgb.shape[1], rgb.shape[0])
    if horizon is None:
        horizon = render(dem, photo.lon, photo.lat, ctx.cfg)
    evidence_map = evidence(rgb, ctx.cfg, sky)
    result = align(evidence_map, camera, horizon, compass, ctx.cfg)
    if result is None:
        return None
    return refine(evidence_map, camera, horizon, result, ctx.cfg)


def record(result, compass):
    if result is None:
        return None
    out = {k: result[k] for k in ("score", "margin", "coverage", "scale", "residual_deg", "inliers", "points")}
    out["yaw"], out["pitch"], out["roll"] = [float(np.degrees(v)) for v in result["pose"]]
    out["compass"] = None if compass is None else float(np.degrees(compass))
    return out


def part_name(stem, index, count):
    return f"{stem}.json" if count == 1 else f"{stem}.part{index}.json"


def merge(cfg, log=print):
    folder = Path(cfg["register"]["folder"])
    stems = sorted({p.name.split(".part")[0] for p in folder.glob("*.part*.json")})
    for stem in stems:
        parts = sorted(folder.glob(f"{stem}.part*.json"))
        out = {}
        for part in parts:
            out.update(json.loads(part.read_text()))
        (folder / f"{stem}.json").write_text(json.dumps(out))
        for part in parts:
            part.unlink()
        log(f"merged {stem}: {len(out)} entries from {len(parts)} parts")


def register(ctx, split, name="aligned", use_compass=True, log=print, sky_maps=None):
    cfg = ctx.cfg
    orientation = json.loads(Path(cfg["orientation"]).read_text())
    dem = Dem.load(cfg)
    folder = Path(cfg["register"]["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    index, count = cfg.get("shard", (0, 1))
    path = folder / part_name(f"{name}_{split}", index, count)
    photos = [p for p in ctx.photos if split_of(p) == split][index::count]
    out = {}
    for n, photo in enumerate(photos):
        value = orientation.get(photo.photo_id, {}).get("compass_angle")
        compass = np.radians(value) if use_compass and value is not None else None
        sky = None if sky_maps is None else sky_maps(photo)
        out[photo.photo_id] = record(register_photo(ctx, dem, photo, compass, sky=sky), compass)
        if n % 50 == 49:
            path.write_text(json.dumps(out))
            log(f"{name} {split}: {n + 1}/{len(photos)}")
    path.write_text(json.dumps(out))
    good = [v for v in out.values() if v and v["score"] >= cfg["register"]["min_score"]]
    log(f"{name} {split}: {len(good)}/{len(photos)} photos pass the confidence threshold")
    return out
