import json
import time
import zlib
from pathlib import Path

import numpy as np

from .data.manifest import load
from .data.orientation import fetch_orientation
from .features.image import load_rgb, to_gray
from .features.sift import extract
from .geometry.camera import mapillary_camera
from .geometry.sfm import View


def log(message, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {message}", flush=True)


def rng_for(cfg, *keys):
    return np.random.default_rng([cfg["seed"]] + [zlib.crc32(str(k).encode()) for k in keys])


class Context:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = Path(cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.photos = load(cfg)
        self.cache = {}

    def image(self, p):
        rgb = load_rgb(p.path, self.cfg["max_side"])
        return rgb, to_gray(rgb)

    def camera(self, p, width, height):
        meta_file = p.path.with_suffix(".json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        return mapillary_camera(width, height, meta, self.cfg["focal_ratio"])

    def view(self, p):
        if p.photo_id not in self.cache:
            _, gray = self.image(p)
            h, w = gray.shape
            f = self.cfg["features"]
            kp, desc = extract(gray, f["max_keypoints"], f["levels"])
            self.cache[p.photo_id] = View(p.photo_id, kp, desc, self.camera(p, w, h), p.enu)
        return self.cache[p.photo_id]


def register_stage(ctx, split, name="aligned"):
    from .registration.stage import register

    fetch_orientation(ctx.cfg)
    sky_maps = None
    if name == "traced":
        from .registration.learned_sky import rgb_of
        from .registration.skyline import traced_sky

        def sky_maps(photo):
            return traced_sky(rgb_of(ctx, photo), ctx.cfg)

    elif name != "classic":
        from .registration.learned_sky import SkyModel, rgb_of

        model = SkyModel(ctx.cfg).load()

        def sky_maps(photo):
            return model(rgb_of(ctx, photo))

    register(ctx, split, name, name != "blind", log, sky_maps)


def sky_stage(ctx):
    from .registration.learned_sky import SkyModel

    path = Path(ctx.cfg["register"]["folder"]) / "classic_dev.json"
    SkyModel(ctx.cfg).fit(ctx, json.loads(path.read_text()), rng_for(ctx.cfg, "sky"), log)


def fuse_stage(ctx, split):
    from .registration.fuse import fuse

    fuse(ctx, split, rng_for, log=log)


def evaluate_stage(ctx, split):
    from .registration.evaluate import evaluate

    evaluate(ctx, split, rng_for, log)


def relative_stage(ctx):
    from .registration.fuse import relative_rotations

    relative_rotations(ctx, rng_for, log)


def app_stage(ctx):
    from .viz.app import write_app

    write_app(ctx, log)


def synthetic_stage(ctx):
    from .registration.synthetic import synthetic

    synthetic(ctx, rng_for, log)


def report_stage(ctx):
    from .viz.report import write_report

    write_report(ctx, rng_for, log)


def surface_stage(ctx):
    from .difficulty.surface import run

    run(ctx, log)


def run_all(ctx):
    register_stage(ctx, "dev", "classic")
    sky_stage(ctx)
    for split in ("dev", "test"):
        if split == "test":
            register_stage(ctx, split, "classic")
        register_stage(ctx, split, "traced")
        register_stage(ctx, split, "aligned")
        register_stage(ctx, split, "blind")
        fuse_stage(ctx, split)
        evaluate_stage(ctx, split)
    surface_stage(ctx)
    synthetic_stage(ctx)
    report_stage(ctx)
    app_stage(ctx)
