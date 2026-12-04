import json
from pathlib import Path

import numpy as np

from trail_hazard_map.data.dem import Dem
from trail_hazard_map.geometry.camera import Camera

from .align import align, evidence, predicted_rows, refine
from .horizon import render
from .pose import rotation
from .stage import split_of

CONDITIONS = (("Clean skyline", 0.0, 0, True), ("Noisy sky map", 0.35, 0, True), ("Noise and foreground occluders", 0.35, 6, True), ("Noise, occluders, no compass", 0.35, 6, False))


def picture(rows, width, height, noise, occluders, rng):
    sky = (np.arange(height)[:, None] < rows[None, :]).astype(float)
    for _ in range(occluders):
        centre = rng.integers(0, width)
        half = rng.integers(width // 60, width // 16)
        top = rows[centre] - rng.uniform(0.04, 0.2) * height
        columns = np.arange(max(centre - half, 0), min(centre + half, width))
        edge = top + np.abs(columns - centre) / half * 0.2 * height
        sky[:, columns] *= (np.arange(height)[:, None] < edge[None, :]).astype(float)
    colour = np.where(sky[..., None] > 0.5, np.array([0.55, 0.72, 0.95]), np.array([0.32, 0.3, 0.25]))
    colour = np.clip(colour + rng.normal(0, 0.02 + 0.1 * noise, colour.shape), 0, 1)
    coarse = rng.normal(0, noise, (height // 16 + 1, width // 16 + 1))
    blobs = np.kron(coarse, np.ones((16, 16)))[:height, :width]
    return colour.astype(np.float32), np.clip(sky + blobs, 0, 1).astype(np.float32)


def pose_error(a, b):
    R = rotation(*a) @ rotation(*b).T
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def cases(ctx, dem, count, rng):
    c = ctx.cfg["synthetic"]
    width, height = c["size"]
    photos = [p for p in ctx.photos if split_of(p) == "test"]
    order = rng.permutation(len(photos))
    made = 0
    for k in order:
        if made == count:
            return
        photo = photos[k]
        camera = ctx.camera(photo, width, height)
        horizon = render(dem, photo.lon, photo.lat, ctx.cfg)
        for _ in range(20):
            pose = np.radians([rng.uniform(0, 360), np.clip(rng.normal(0, 6), -12, 12), np.clip(rng.normal(0, 2.5), -5, 5)])
            scale = float(np.clip(rng.normal(1.0, 0.015), 0.97, 1.03))
            true_camera = Camera(camera.f * scale, camera.cx, camera.cy, camera.k1, camera.k2)
            rows = predicted_rows(horizon, true_camera, pose, 1.0, width)
            if np.isfinite(rows).all() and np.mean((rows > 0.12 * height) & (rows < 0.85 * height)) > 0.8:
                compass = pose[0] + np.radians(rng.normal(0, c["compass_noise_deg"]))
                made += 1
                yield camera, horizon, pose, compass, rows
                break


def synthetic(ctx, rng_for, log=print):
    cfg = ctx.cfg
    c = cfg["synthetic"]
    width, height = c["size"]
    dem = Dem.load(cfg)
    errors = {name: [] for name, *_ in CONDITIONS}
    for n, (camera, horizon, pose, compass, rows) in enumerate(cases(ctx, dem, c["cases"], rng_for(cfg, "synthetic"))):
        for name, noise, occluders, use_compass in CONDITIONS:
            rgb, sky = picture(rows, width, height, noise, occluders, rng_for(cfg, "synthetic", name, n))
            evidence_map = evidence(rgb, cfg, sky)
            result = align(evidence_map, camera, horizon, compass if use_compass else None, cfg)
            if result is not None:
                result = refine(evidence_map, camera, horizon, result, cfg)
            errors[name].append(180.0 if result is None else pose_error(result["pose"], pose))
        if n % 10 == 9:
            log(f"synthetic: {n + 1}/{c['cases']}")
    summary = []
    for name, *_ in CONDITIONS:
        values = np.array(errors[name])
        summary.append({"condition": name, "n": len(values), "median": float(np.median(values)), "within1": float(np.mean(values < 1.0)), "within5": float(np.mean(values < 5.0)), "errors": [round(float(v), 3) for v in values]})
        log(f"{name:34s} median {np.median(values):.3f} deg, within 1 deg {np.mean(values < 1.0):.2f}")
    folder = Path(cfg["register"]["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "synthetic.json").write_text(json.dumps(summary))
    return summary
