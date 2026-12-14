import json
import shutil
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from trail_hazard_map.data.dem import Dem
from trail_hazard_map.data.peaks import load_peaks
from trail_hazard_map.data.trails import Trails, download
from trail_hazard_map.difficulty.trails import TrailScorer
from trail_hazard_map.registration.stage import split_of

from .records import photo_record, script, snow_data_dir
from .terrain3d import write_regions

WEB = Path(__file__).parent / "web"


def icon(path, size):
    im = Image.new("RGB", (size, size), (16, 36, 28))
    draw = ImageDraw.Draw(im)
    s = size / 100.0
    draw.polygon([(12 * s, 72 * s), (40 * s, 30 * s), (52 * s, 47 * s), (64 * s, 24 * s), (90 * s, 72 * s)], fill=(238, 244, 240))
    draw.line([(24 * s, 84 * s), (46 * s, 68 * s), (58 * s, 78 * s), (80 * s, 62 * s)], fill=(255, 214, 10), width=max(int(5 * s), 2), joint="curve")
    im.save(path)


def pose_list(entry):
    return None if entry is None else [round(entry["yaw"], 3), round(entry["pitch"], 3), round(entry["roll"], 3), round(entry["scale"], 4)]


def compass_pose(value):
    return None if value is None else [round(value, 3), 0.0, 0.0, 1.0]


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


WORKER = {}


def prepare(ctx):
    cfg = ctx.cfg
    folder = Path(cfg["register"]["folder"])
    aligned, fused = {}, {}
    for split in ("dev", "test"):
        aligned.update(read(folder / f"aligned_{split}.json"))
        fused.update(read(folder / f"fused_{split}.json"))
    dem = Dem.load(cfg)
    surfaces = read(folder / "surface.json")
    WORKER.update(
        ctx=ctx,
        aligned=aligned,
        fused=fused,
        surfaces=surfaces,
        orientation=json.loads(Path(cfg["orientation"]).read_text()),
        dem=dem,
        trails=Trails(download(cfg["trails"]["url"], cfg["trails"]["path"])),
        peaks=load_peaks(cfg),
        scorer=TrailScorer(dem, cfg, ctx.photos, surfaces),
        byid={p.photo_id: p for p in ctx.photos},
    )


def start(cfg):
    from trail_hazard_map.pipeline import Context

    prepare(Context(cfg))


def one(photo_id):
    w = WORKER
    ctx = w["ctx"]
    cfg = ctx.cfg
    photo = w["byid"][photo_id]
    out = Path(cfg["app"]["folder"])
    compass = w["orientation"].get(photo_id, {}).get("compass_angle")
    pose, source = choose(cfg, photo_id, w["aligned"], w["fused"])
    rgb, gray = ctx.image(photo)
    height, width = gray.shape
    camera = ctx.camera(photo, width, height)
    surface = w["surfaces"].get(photo_id)
    found = w["aligned"].get(photo_id) or {}
    trail_gps = []
    record = photo_record(cfg, w["dem"], w["trails"], w["peaks"], w["scorer"], photo.lon, photo.lat, camera, width, height, pose, compass_pose(compass), found.get("points", []), surface, trail_gps=trail_gps)
    private = {
        "lon": photo.lon,
        "lat": photo.lat,
        "captured_at": w["orientation"].get(photo_id, {}).get("captured_at"),
        "trail_gps": trail_gps,
    }
    (snow_data_dir(cfg) / f"{photo_id}.json").write_text(json.dumps(private, separators=(",", ":")))
    (out / "data" / f"{photo_id}.js").write_text(script("TG.add", photo_id, record))
    target = out / "photos" / f"{photo_id}.jpg"
    if not target.exists():
        with Image.open(photo.path) as im:
            im = im.convert("RGB")
            im.thumbnail((cfg["app"]["image_width"], cfg["app"]["image_width"]))
            im.save(target, quality=82)
    entry = w["aligned"].get(photo_id)
    order = zlib.crc32(photo_id.encode()) % 100000 if split_of(photo) == "test" else None
    level = None if not surface or not surface.get("found") else round(surface["score"], 2)
    return {"id": photo_id, "seq": photo.sequence, "lat": round(photo.lat, 6), "lon": round(photo.lon, 6), "source": source, "good": source == "skyline" and entry["score"] > 0.35, "label": order, "level": level, "ground": record["ground"]}


def write_app(ctx, log=print):
    cfg = ctx.cfg
    out = Path(cfg["app"]["folder"])
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "photos").mkdir(exist_ok=True)
    snow_data_dir(cfg).mkdir(parents=True, exist_ok=True)
    for source in WEB.iterdir():
        shutil.copy(source, out / source.name)
    icon(out / "icon-192.png", 192)
    icon(out / "icon-512.png", 512)
    prepare(ctx)
    photos = sorted((p for p in ctx.photos if p.photo_id in WORKER["aligned"]), key=lambda p: (p.sequence, WORKER["orientation"].get(p.photo_id, {}).get("captured_at", 0)))
    ids = [p.photo_id for p in photos]
    write_regions(out, WORKER["dem"], WORKER["trails"], WORKER["peaks"], WORKER["scorer"], photos, cfg, log)
    index = []
    with ProcessPoolExecutor(cfg["app"]["workers"], initializer=start, initargs=(cfg,)) as pool:
        for n, entry in enumerate(pool.map(one, ids, chunksize=8)):
            index.append(entry)
            if n % 100 == 99:
                log(f"app: {n + 1}/{len(ids)}")
    (out / "data" / "index.js").write_text("window.PHOTOS=" + json.dumps(index, separators=(",", ":")) + ";")
    log(f"app: {len(index)} photos written to {out / 'index.html'}")
