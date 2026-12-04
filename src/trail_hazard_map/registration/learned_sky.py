import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from trail_hazard_map.data.dem import Dem
from trail_hazard_map.geometry.camera import Camera
from trail_hazard_map.learning.classifier import Logistic
from trail_hazard_map.learning.dino import Dino

from .align import predicted_rows
from .horizon import render
from .skyline import sky_likelihood
from .stage import split_of


def rgb_of(ctx, photo):
    rgb, _ = ctx.image(photo)
    return rgb / 255.0 if rgb.max() > 1.01 else rgb


def cell_features(model, rgb):
    _, patches = model(rgb.astype(np.float32))
    rows, cols = model.grid
    colour = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((cols, rows), Image.BOX), np.float32) / 255.0
    heuristic = np.asarray(Image.fromarray((sky_likelihood(rgb) * 255).astype(np.uint8)).resize((cols, rows), Image.BOX), np.float32)[..., None] / 255.0
    height = np.broadcast_to(np.linspace(0, 1, rows, dtype=np.float32)[:, None, None], (rows, cols, 1))
    norm = patches / (np.linalg.norm(patches, axis=-1, keepdims=True) + 1e-6)
    return np.concatenate([norm * 4.0, colour, heuristic, height], -1)


def cell_labels(rows_of_horizon, shape, grid, margin):
    height, width = shape
    centres_y = (np.arange(grid[0]) + 0.5) * height / grid[0]
    centres_x = ((np.arange(grid[1]) + 0.5) * width / grid[1]).astype(int)
    boundary = rows_of_horizon[centres_x]
    labels = np.full(grid, -1, int)
    known = np.isfinite(boundary)
    labels[(centres_y[:, None] < boundary[None, :] - margin) & known[None, :]] = 1
    labels[(centres_y[:, None] > boundary[None, :] + margin) & known[None, :]] = 0
    return labels


def training_set(ctx, model, aligned, dem, rng, log):
    c = ctx.cfg["sky"]
    byid = {p.photo_id: p for p in ctx.photos}
    chosen = sorted(i for i, v in aligned.items() if v and v["score"] >= c["train_score"] and abs(np.angle(np.exp(1j * np.radians(v["yaw"] - v["compass"])))) < np.radians(c["train_max_turn_deg"]))
    others = sorted(i for i, v in aligned.items() if v and v["score"] < c["negative_score"])
    others = [others[k] for k in rng.permutation(len(others))[: max(len(chosen) // 3, 1)]]
    X, y, groups = [], [], []
    for photo_id in chosen + others:
        photo = byid[photo_id]
        assert split_of(photo) == "dev"
        rgb = rgb_of(ctx, photo)
        height, width = rgb.shape[:2]
        features = cell_features(model, rgb)
        if photo_id in others:
            labels = np.full(model.grid, -1, int)
            labels[int(model.grid[0] * 0.6) :] = 0
        else:
            entry = aligned[photo_id]
            camera = ctx.camera(photo, width, height)
            camera = Camera(camera.f * entry["scale"], camera.cx, camera.cy, camera.k1, camera.k2)
            rows = predicted_rows(render(dem, photo.lon, photo.lat, ctx.cfg), camera, np.radians([entry["yaw"], entry["pitch"], entry["roll"]]), 1.0, width)
            labels = cell_labels(rows, (height, width), model.grid, c["margin_px"])
        known = np.argwhere(labels >= 0)
        take = known[rng.permutation(len(known))[: c["cells_per_photo"]]]
        X.append(features[take[:, 0], take[:, 1]])
        y.append(labels[take[:, 0], take[:, 1]])
        groups += [photo.sequence] * len(take)
    log(f"sky model: {len(chosen)} photos with trusted horizons, {len(others)} ground-only photos")
    return np.concatenate(X).astype(np.float64), np.concatenate(y), groups, len(chosen)


class SkyModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dino = Dino({**cfg, "dino": {**cfg["dino"], "size": cfg["sky"]["size"]}})
        self.path = Path(cfg["register"]["folder"]) / "sky_model.npz"

    def fit(self, ctx, aligned, rng, log):
        X, y, _, count = training_set(ctx, self.dino, aligned, Dem.load(ctx.cfg), rng, log)
        model = Logistic(self.cfg["sky"]["l2"], iters=30)
        model.block = np.full(X.shape[1], 1.0 / np.sqrt(16.0))
        model.fit(X, y)
        np.savez(self.path, w=model.w, mu=model.mu, sd=model.sd, block=model.block, photos=count)
        accuracy = float(np.mean((model.proba(X) >= 0.5) == y))
        log(f"sky model: {len(y)} patches, {accuracy:.3f} training accuracy")
        return self

    def load(self):
        z = np.load(self.path)
        self.model = Logistic()
        self.model.w, self.model.mu, self.model.sd, self.model.block = z["w"], z["mu"], z["sd"], z["block"]
        return self

    def __call__(self, rgb):
        features = cell_features(self.dino, rgb)
        rows, cols, size = features.shape
        probability = self.model.proba(features.reshape(-1, size).astype(np.float64)).reshape(rows, cols)
        height, width = rgb.shape[:2]
        full = ndimage.zoom(probability, (height / rows, width / cols), order=1)[:height, :width]
        colour = sky_likelihood(rgb)
        mix = self.cfg["sky"]["colour_mix"]
        return (1.0 - mix) * full + mix * np.minimum(colour, full + 0.5)
