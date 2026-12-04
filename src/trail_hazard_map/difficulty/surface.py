import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from trail_hazard_map.learning.dino import Dino
from trail_hazard_map.registration.stage import part_name


def resize(values, shape, order=1):
    out = ndimage.zoom(values, (shape[0] / values.shape[0], shape[1] / values.shape[1]), order=order)
    return out[: shape[0], : shape[1]]


def path_mask(patches, shape, cfg):
    c = cfg["surface"]
    rows, cols, _ = patches.shape
    unit = patches / (np.linalg.norm(patches, axis=-1, keepdims=True) + 1e-6)
    seed = unit[int(rows * 0.84) :, int(cols * 0.38) : int(cols * 0.62)].reshape(-1, unit.shape[-1])
    prototype = np.median(seed, 0)
    for _ in range(2):
        prototype = prototype / (np.linalg.norm(prototype) + 1e-6)
        similarity = seed @ prototype
        prototype = seed[similarity >= np.percentile(similarity, 40)].mean(0)
    similarity = unit @ (prototype / (np.linalg.norm(prototype) + 1e-6))
    inside = similarity > c["similarity"]
    inside[: int(rows * c["top"])] = False
    depth = np.clip((np.arange(rows) / rows - c["top"]) / (1.0 - c["top"]), 0, 1)
    top_half, bottom_half = c["half_width"]
    half = top_half + (bottom_half - top_half) * depth
    across = (np.arange(cols) + 0.5) / cols - 0.5
    inside &= np.abs(across[None, :]) < half[:, None]
    labels, _ = ndimage.label(inside)
    touching = np.unique(labels[int(rows * 0.84) :, int(cols * 0.3) : int(cols * 0.7)])
    mask = np.isin(labels, touching[touching > 0])
    return resize(mask.astype(float), shape) > 0.5


def envelope(mask):
    out = np.zeros_like(mask)
    for y in range(mask.shape[0]):
        columns = np.nonzero(mask[y])[0]
        if len(columns) > 4:
            low, high = np.percentile(columns, [2, 98]).astype(int)
            out[y, low : high + 1] = True
    return ndimage.binary_closing(out, iterations=2)


def boxes(mask, minimum, limit):
    labels, count = ndimage.label(mask)
    if count == 0:
        return []
    found = []
    for index, window in enumerate(ndimage.find_objects(labels), 1):
        area = int(np.sum(labels[window] == index))
        if area >= minimum:
            ys, xs = window
            found.append((area, [int(xs.start), int(ys.start), int(xs.stop), int(ys.stop)]))
    found.sort(key=lambda f: -f[0])
    return [box for _, box in found[:limit]]


def analyse(rgb, patches, cfg):
    c = cfg["surface"]
    height, width = rgb.shape[:2]
    mask = path_mask(patches, (height, width), cfg)
    area = envelope(mask)
    if area.sum() < c["min_path"] * height * width:
        return {"found": False, "rocks": [], "shade": [], "snow": [], "plants": [], "rough": 0.0, "blocked": 0.0, "shaded": 0.0, "snowy": 0.0, "overgrown": 0.0, "width": 0.0, "narrow": False, "score": 0.0, "outline": []}
    gray = rgb.mean(-1)
    fine = ndimage.gaussian_filter(gray, 0.8)
    edges = np.hypot(ndimage.sobel(fine, 0), ndimage.sobel(fine, 1))
    texture = ndimage.uniform_filter(edges, c["window"])
    smooth = float(np.percentile(texture[area], 20))
    rock = area & (texture > max(c["rock_ratio"] * float(np.median(texture[area])), c["rock_floor"]))
    rock = ndimage.binary_opening(rock, iterations=2)
    light = ndimage.uniform_filter(gray, 5)
    bright = float(np.percentile(light[area], 85))
    dark = area & (light < min(c["shade_ratio"] * bright, c["shade_ceiling"]))
    dark = ndimage.binary_opening(dark, iterations=2)
    value = rgb.max(-1)
    saturation = (value - rgb.min(-1)) / np.maximum(value, 1e-3)
    snow = area & (value > c["snow_value"]) & (saturation < c["snow_saturation"]) & (rgb[..., 2] >= rgb[..., 0])
    snow = ndimage.binary_opening(snow, iterations=3)
    green = (rgb[..., 1] > rgb[..., 0] * 1.04) & (rgb[..., 1] > rgb[..., 2] * 1.08) & (saturation > 0.25)
    plants = ndimage.binary_opening(area & green, iterations=2)
    lower = area[int(height * 0.75) : int(height * 0.95)]
    across = float(np.median(lower.sum(1)) / width) if len(lower) else 0.0
    narrow = bool(0 < across < c["narrow_width"])
    minimum = int(c["min_box"] * height * width)
    rough = float(np.clip((np.median(texture[area]) - c["rough_low"]) / (c["rough_high"] - c["rough_low"]), 0, 1))
    blocked = float(rock.sum() / area.sum())
    shaded = float(dark.sum() / area.sum())
    snowy = float(snow.sum() / area.sum())
    overgrown = float(plants.sum() / area.sum())
    parts = (rough, min(blocked / 0.2, 1), min(shaded / 0.4, 1), min(snowy / 0.2, 1), min(overgrown / 0.4, 1), float(narrow))
    score = float(np.clip(np.dot(c["weights"], parts), 0, 1))
    outline = []
    for y in range(0, height, 8):
        columns = np.nonzero(area[y])[0]
        if len(columns):
            outline.append([y, int(columns[0]), int(columns[-1])])
    return {"found": True, "rocks": boxes(rock, minimum, c["max_boxes"]), "shade": boxes(dark, minimum * 2, 3), "snow": boxes(snow, minimum * 2, 3), "plants": boxes(plants, minimum * 3, 3), "snowy": snowy, "overgrown": overgrown, "width": across, "narrow": narrow, "rough": rough, "smooth": smooth, "blocked": blocked, "shaded": shaded, "score": score, "outline": outline}


class Surface:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dino = Dino({**cfg, "dino": {**cfg["dino"], "size": cfg["surface"]["size"]}})

    def __call__(self, rgb):
        _, patches = self.dino(np.asarray(rgb, np.float32))
        return analyse(rgb, patches, self.cfg)


def run(ctx, log=print):
    cfg = ctx.cfg
    surface = Surface(cfg)
    index, count = cfg.get("shard", (0, 1))
    path = Path(cfg["register"]["folder"]) / part_name("surface", index, count)
    path.parent.mkdir(parents=True, exist_ok=True)
    photos = ctx.photos[index::count]
    out = {}
    for n, photo in enumerate(photos):
        rgb, _ = ctx.image(photo)
        out[photo.photo_id] = surface(rgb / 255.0 if rgb.max() > 1.01 else rgb)
        if n % 100 == 99:
            path.write_text(json.dumps(out))
            log(f"surface: {n + 1}/{len(photos)}")
    path.write_text(json.dumps(out))
    log(f"surface: path found in {sum(v['found'] for v in out.values())}/{len(out)} photos")
