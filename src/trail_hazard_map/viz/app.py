import json
import shutil
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from trail_hazard_map.data.dem import Dem
from trail_hazard_map.data.peaks import load_peaks
from trail_hazard_map.data.trails import Trails, download
from trail_hazard_map.registration.horizon import render
from trail_hazard_map.registration.overlay import summits, trail_paths
from trail_hazard_map.registration.stage import split_of

WEB = Path(__file__).parent / "web"


def icon(path, size):
    im = Image.new("RGB", (size, size), (16, 36, 28))
    draw = ImageDraw.Draw(im)
    s = size / 100.0
    draw.polygon([(12 * s, 72 * s), (40 * s, 30 * s), (52 * s, 47 * s), (64 * s, 24 * s), (90 * s, 72 * s)], fill=(238, 244, 240))
    draw.line([(24 * s, 84 * s), (46 * s, 68 * s), (58 * s, 78 * s), (80 * s, 62 * s)], fill=(255, 214, 10), width=max(int(5 * s), 2), joint="curve")
    im.save(path)


def milli(values):
    return np.round(np.degrees(values) * 1000).astype(int).tolist()


def pose_list(entry):
    return None if entry is None else [round(entry["yaw"], 3), round(entry["pitch"], 3), round(entry["roll"], 3), round(entry["scale"], 4)]


def compass_pose(value):
    return None if value is None else [round(value, 3), 0.0, 0.0, 1.0]


def photo_record(ctx, dem, trails, peaks, photo, pose, compass, image):
    cfg = ctx.cfg
    eye = float(dem.sample(photo.lon, photo.lat)) + cfg["horizon"]["eye_m"]
    horizon = render(dem, photo.lon, photo.lat, cfg, eye)
    rgb, gray = ctx.image(photo)
    height, width = gray.shape
    camera = ctx.camera(photo, width, height)
    paths = trail_paths(dem, trails, photo.lon, photo.lat, eye, cfg)
    lines = []
    for kind, run in paths:
        flat = np.empty(2 * len(run))
        flat[0::2], flat[1::2] = run[:, 0], run[:, 1]
        lines.append([kind, milli(flat)])
    names = [[name, int(round(np.degrees(az) * 1000)), int(round(np.degrees(el) * 1000)), int(distance), int(round(h))] for name, az, el, distance, h in summits(dem, peaks, photo.lon, photo.lat, eye, cfg)]
    return {
        "camera": {"f": camera.f, "cx": camera.cx, "cy": camera.cy, "k1": camera.k1, "k2": camera.k2, "w": width, "h": height},
        "compass": compass_pose(compass),
        "best": pose,
        "horizon": milli(horizon.elevation[::2]),
        "trails": lines,
        "peaks": names,
        "points": [] if image is None else [[int(x), int(y)] for x, y in image.get("points", [])],
    }


def choose(cfg, photo_id, aligned, fused):
    own = aligned.get(photo_id)
    if own and own["score"] >= cfg["register"]["min_score"]:
        entry = (fused or {}).get(photo_id)
        return pose_list({**own, **entry} if entry else own), "skyline"
    entry = (fused or {}).get(photo_id)
    if entry:
        return pose_list({"scale": 1.0, **entry}), "walk"
    return pose_list(own), "none"


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write_app(ctx, log=print):
    cfg = ctx.cfg
    out = Path(cfg["app"]["folder"])
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "photos").mkdir(exist_ok=True)
    for source in WEB.iterdir():
        shutil.copy(source, out / source.name)
    icon(out / "icon-192.png", 192)
    icon(out / "icon-512.png", 512)
    folder = Path(cfg["register"]["folder"])
    aligned, fused = {}, {}
    for split in ("dev", "test"):
        aligned.update(read(folder / f"aligned_{split}.json"))
        fused.update(read(folder / f"fused_{split}.json"))
    orientation = json.loads(Path(cfg["orientation"]).read_text())
    dem = Dem.load(cfg)
    trails = Trails(download(cfg["trails"]["url"], cfg["trails"]["path"]))
    peaks = load_peaks(cfg)
    photos = sorted((p for p in ctx.photos if p.photo_id in aligned), key=lambda p: (p.sequence, orientation.get(p.photo_id, {}).get("captured_at", 0)))
    index = []
    for n, photo in enumerate(photos):
        compass = orientation.get(photo.photo_id, {}).get("compass_angle")
        pose, source = choose(cfg, photo.photo_id, aligned, fused)
        record = photo_record(ctx, dem, trails, peaks, photo, pose, compass, aligned.get(photo.photo_id))
        (out / "data" / f"{photo.photo_id}.js").write_text(f"TG.add({json.dumps(photo.photo_id)},{json.dumps(record, separators=(',', ':'))});")
        target = out / "photos" / f"{photo.photo_id}.jpg"
        if not target.exists():
            with Image.open(photo.path) as im:
                im = im.convert("RGB")
                im.thumbnail((cfg["app"]["image_width"], cfg["app"]["image_width"]))
                im.save(target, quality=82)
        entry = aligned.get(photo.photo_id)
        order = zlib.crc32(photo.photo_id.encode()) % 100000 if split_of(photo) == "test" else None
        index.append({"id": photo.photo_id, "seq": photo.sequence, "lat": round(photo.lat, 6), "lon": round(photo.lon, 6), "source": source, "good": source == "skyline" and entry["score"] > 0.35, "label": order})
        if n % 100 == 99:
            log(f"app: {n + 1}/{len(photos)}")
    (out / "data" / "index.js").write_text("window.PHOTOS=" + json.dumps(index, separators=(",", ":")) + ";")
    log(f"app: {len(index)} photos written to {out / 'index.html'}")
