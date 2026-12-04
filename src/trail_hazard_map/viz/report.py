import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trail_hazard_map.data.dem import Dem
from trail_hazard_map.data.peaks import load_peaks
from trail_hazard_map.data.trails import Trails, download
from trail_hazard_map.geometry.camera import Camera
from trail_hazard_map.registration.align import predicted_rows
from trail_hazard_map.registration.evaluate import compass_rotation, entry_rotation, pair_errors
from trail_hazard_map.registration.horizon import render
from trail_hazard_map.registration.learned_sky import SkyModel, rgb_of
from trail_hazard_map.registration.overlay import summits, trail_paths
from trail_hazard_map.registration.pose import rotation
from trail_hazard_map.registration.skyline import sky_likelihood
from trail_hazard_map.registration.stage import split_of

TRAIL_COLOURS = ((255, 214, 10), (255, 59, 48), (59, 130, 246))
OURS = (255, 79, 216)
COMPASS = (255, 140, 0)
FOUND = (57, 255, 136)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def font(size):
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


class Scene:
    def __init__(self, ctx):
        cfg = ctx.cfg
        self.ctx = ctx
        self.cfg = cfg
        self.folder = Path(cfg["register"]["folder"])
        self.dem = Dem.load(cfg)
        self.trails = Trails(download(cfg["trails"]["url"], cfg["trails"]["path"]))
        self.peaks = load_peaks(cfg)
        self.byid = {p.photo_id: p for p in ctx.photos}
        self.aligned = read(self.folder / "aligned_test.json")
        self.classic = read(self.folder / "classic_test.json")
        self.orientation = json.loads(Path(cfg["orientation"]).read_text())

    def load(self, photo_id):
        photo = self.byid[photo_id]
        rgb = rgb_of(self.ctx, photo)
        height, width = rgb.shape[:2]
        return photo, rgb, self.ctx.camera(photo, width, height)

    def eye(self, photo):
        return float(self.dem.sample(photo.lon, photo.lat)) + self.cfg["horizon"]["eye_m"]

    def horizon(self, photo):
        return render(self.dem, photo.lon, photo.lat, self.cfg)

    def compass(self, photo_id):
        value = self.orientation.get(photo_id, {}).get("compass_angle")
        return None if value is None else np.radians([value, 0.0, 0.0])


def canvas(rgb):
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def scaled(camera, scale):
    return Camera(camera.f * scale, camera.cx, camera.cy, camera.k1, camera.k2)


def polyline(draw, points, colour, width):
    run = []
    for point in list(points) + [None]:
        if point is None:
            if len(run) > 1:
                draw.line(run, fill=(0, 0, 0), width=width + 3, joint="curve")
                draw.line(run, fill=colour, width=width, joint="curve")
            run = []
        else:
            run.append(point)


def ridge(draw, horizon, camera, pose, width, colour, thickness=3):
    rows = predicted_rows(horizon, camera, pose, 1.0, width)
    polyline(draw, [(x, float(rows[x])) if np.isfinite(rows[x]) else None for x in range(0, width, 2)], colour, thickness)


def projected(camera, pose, azimuth, elevation):
    d = np.column_stack([np.sin(azimuth) * np.cos(elevation), np.cos(azimuth) * np.cos(elevation), np.sin(elevation)])
    X = d @ rotation(*pose).T
    out = []
    for x, y, z in X:
        if z < 0.25 or (x * x + y * y) / (z * z) > 1.5:
            out.append(None)
            continue
        u, v = camera.pixel(np.array([[x / z, y / z]]))[0]
        out.append((float(u), float(v)))
    return out


def overlay_image(scene, photo_id, pose, scale, size=18, limit=5):
    photo, rgb, camera = scene.load(photo_id)
    camera = scaled(camera, scale)
    image = canvas(rgb)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    eye = scene.eye(photo)
    ridge(draw, scene.horizon(photo), camera, pose, width, OURS, 2)
    for kind, run in trail_paths(scene.dem, scene.trails, photo.lon, photo.lat, eye, scene.cfg):
        polyline(draw, projected(camera, pose, run[:, 0], run[:, 1]), TRAIL_COLOURS[kind], 4)
    used = []
    for name, azimuth, elevation, _, summit in summits(scene.dem, scene.peaks, photo.lon, photo.lat, eye, scene.cfg):
        point = projected(camera, pose, np.array([azimuth]), np.array([elevation]))[0]
        if point is None or not (0 <= point[0] < width and 0 <= point[1] < height):
            continue
        text = f"{name} {summit:.0f} m"
        w = draw.textlength(text, font=font(size)) + 10
        x = min(max(point[0] - w / 2, 2), width - w - 2)
        y = max(point[1] - 2.6 * size, 4)
        while any(x < a + c and x + w > a and abs(y - b) < size * 1.4 for a, b, c in used) and y > size * 1.4:
            y -= size * 1.4
        if any(x < a + c and x + w > a and abs(y - b) < size * 1.4 for a, b, c in used):
            continue
        used.append((x, y, w))
        draw.line([point, (point[0], y + size)], fill=(255, 255, 255), width=1)
        draw.rectangle([x, y, x + w, y + size * 1.3], fill=(0, 0, 0))
        draw.text((x + 5, y + 1), text, fill=(255, 255, 255), font=font(size))
        draw.ellipse([point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3], fill=(255, 255, 255))
        if len(used) == limit:
            break
    return image


def sheet(tiles, columns, path, gap=6):
    width = max(t.width for t in tiles)
    height = max(t.height for t in tiles)
    rows = (len(tiles) + columns - 1) // columns
    out = Image.new("RGB", (columns * width + (columns - 1) * gap, rows * height + (rows - 1) * gap), (255, 255, 255))
    for i, tile in enumerate(tiles):
        out.paste(tile, ((i % columns) * (width + gap), (i // columns) * (height + gap)))
    out.save(path, quality=90)


def caption(image, text, size=20):
    draw = ImageDraw.Draw(image)
    w = draw.textlength(text, font=font(size)) + 12
    draw.rectangle([0, 0, w, size * 1.4], fill=(0, 0, 0))
    draw.text((6, 2), text, fill=(255, 255, 255), font=font(size))
    return image


def best_per_walk(scene, count):
    best = {}
    for photo_id, entry in scene.aligned.items():
        if not entry or entry["score"] < scene.cfg["register"]["min_score"]:
            continue
        sequence = scene.byid[photo_id].sequence
        if sequence not in best or entry["score"] > best[sequence][1]["score"]:
            best[sequence] = (photo_id, entry)
    ordered = sorted(best.values(), key=lambda v: -v[1]["score"])
    return ordered[:count]


def pose_of(entry):
    return np.radians([entry["yaw"], entry["pitch"], entry["roll"]])


def figure_overlays(scene, out):
    tiles = [overlay_image(scene, photo_id, pose_of(entry), entry["scale"]) for photo_id, entry in best_per_walk(scene, 4)]
    sheet(tiles, 2, out / "overlays.jpg")


def figure_hero(scene, out):
    photo_id, entry = best_per_walk(scene, 1)[0]
    overlay_image(scene, photo_id, pose_of(entry), entry["scale"], size=22, limit=7).save(out / "hero.jpg", quality=92)


def figure_compare(scene, rng, out):
    ids = sorted(i for i, v in scene.aligned.items() if v and v["score"] >= scene.cfg["register"]["min_score"] and v["compass"] is not None)
    tiles, seen = [], set()
    for k in rng.permutation(len(ids)):
        photo_id = ids[k]
        photo, rgb, camera = scene.load(photo_id)
        if photo.sequence in seen:
            continue
        seen.add(photo.sequence)
        entry = scene.aligned[photo_id]
        image = canvas(rgb)
        draw = ImageDraw.Draw(image)
        horizon = scene.horizon(photo)
        ridge(draw, horizon, camera, scene.compass(photo_id), image.width, COMPASS)
        ridge(draw, horizon, scaled(camera, entry["scale"]), pose_of(entry), image.width, OURS)
        turn = abs((entry["yaw"] - entry["compass"] + 180) % 360 - 180)
        tiles.append(caption(image, f"heading moved {turn:.1f} deg"))
        if len(tiles) == 4:
            break
    sheet(tiles, 2, out / "compare.jpg")


def panorama(horizon, centre, width, height):
    columns = np.linspace(-90, 90, width)
    elevation = np.degrees(horizon.at(np.radians(centre + columns)))
    top, bottom = elevation.max() + 4, elevation.min() - 3
    rows = (top - elevation) / (top - bottom) * height
    image = Image.new("RGB", (width, height), (127, 178, 229))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, height)] + [(x, float(r)) for x, r in enumerate(rows)] + [(width - 1, height)], fill=(51, 69, 59))
    return image


def figure_pipeline(scene, model, out):
    photo_id, entry = best_per_walk(scene, 2)[-1]
    photo, rgb, camera = scene.load(photo_id)
    horizon = scene.horizon(photo)
    first = canvas(rgb)
    probability = model(rgb)
    second = canvas(np.repeat(probability[..., None], 3, -1))
    third = panorama(horizon, entry["yaw"], first.width, first.height)
    fourth = canvas(rgb)
    draw = ImageDraw.Draw(fourth)
    ridge(draw, horizon, scaled(camera, entry["scale"]), pose_of(entry), fourth.width, OURS)
    for x, y in entry["points"]:
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=FOUND)
    tiles = [caption(first, "1. photo"), caption(second, "2. learned sky probability"), caption(third, "3. horizon rendered from terrain"), caption(fourth, "4. pose fitted")]
    sheet(tiles, 4, out / "pipeline.jpg")


def figure_sky(scene, model, rng, out):
    ids = sorted(scene.aligned)
    gain = {i: (scene.aligned[i]["score"] if scene.aligned[i] else -1) - (scene.classic[i]["score"] if scene.classic.get(i) else -1) for i in ids}
    chosen, seen = [], set()
    for photo_id in sorted(ids, key=lambda i: -gain[i]):
        sequence = scene.byid[photo_id].sequence
        if sequence not in seen and scene.aligned[photo_id] and scene.aligned[photo_id]["score"] >= scene.cfg["register"]["min_score"]:
            seen.add(sequence)
            chosen.append(photo_id)
        if len(chosen) == 3:
            break
    tiles = []
    for photo_id in chosen:
        _, rgb, _ = scene.load(photo_id)
        tiles.append(caption(canvas(rgb), "photo"))
        tiles.append(caption(canvas(np.repeat(sky_likelihood(rgb)[..., None], 3, -1)), "colour rule"))
        tiles.append(caption(canvas(np.repeat(model(rgb)[..., None], 3, -1)), "learned (ours)"))
    sheet(tiles, 3, out / "sky.jpg")


def figure_curves(scene, evaluation, out):
    folder = scene.folder
    relative = json.loads((folder / "relative.json").read_text())
    ids = {p.photo_id for p in scene.ctx.photos if split_of(p) == "test"}
    pairs = [(name, a, b, np.array(R)) for name, found in relative.items() for a, b, R, _ in found if a in ids and b in ids]
    threshold = scene.cfg["register"]["min_score"]
    ours = {i: entry_rotation(e) for i, e in scene.aligned.items() if e and e["score"] >= threshold}
    compass = {i: compass_rotation(scene.orientation[i]["compass_angle"]) for i in ours if scene.orientation.get(i, {}).get("compass_angle") is not None}
    classic = {i: entry_rotation(e) for i, e in scene.classic.items() if e and e["score"] >= threshold}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for label, rotations, colour in (("Learned sky (ours)", ours, "#c0269b"), ("Colour rule", classic, "#2b6cb0"), ("Phone compass", compass, "#dd6b20")):
        errors = np.sort([e for _, e in pair_errors(pairs, rotations)])
        if len(errors):
            axes[0].plot(errors, np.arange(1, len(errors) + 1) / len(errors), label=label, color=colour)
    axes[0].set_xscale("log")
    axes[0].set_xlim(0.1, 60)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("photo-to-photo rotation error (deg)")
    axes[0].set_ylabel("fraction of pairs below")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.3)
    curve = [c for c in evaluation["curve"] if c["median"] is not None]
    axes[1].plot([c["coverage"] for c in curve], [c["median"] for c in curve], marker="o", color="#c0269b")
    chosen = min(curve, key=lambda c: abs(c["threshold"] - threshold))
    axes[1].scatter([chosen["coverage"]], [chosen["median"]], s=90, facecolors="none", edgecolors="black", zorder=3, label="threshold used")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("fraction of photos accepted")
    axes[1].set_ylabel("median error (deg)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves.pdf")
    fig.savefig(out / "curves.png", dpi=220)
    plt.close(fig)


def figure_synthetic(summary, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for item, colour in zip(summary, ("#2f855a", "#2b6cb0", "#c0269b", "#dd6b20")):
        errors = np.sort(np.maximum(item["errors"], 1e-2))
        ax.plot(errors, np.arange(1, len(errors) + 1) / len(errors), label=item["condition"], color=colour)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 200)
    ax.set_ylim(0, 1)
    ax.set_xlabel("error against the known pose (deg)")
    ax.set_ylabel("fraction of cases below")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "synthetic.pdf")
    fig.savefig(out / "synthetic.png", dpi=220)
    plt.close(fig)


def number(value, digits=2):
    return "--" if value is None else f"{value:.{digits}f}"


def results_table(evaluation, out):
    peaks = any(row.get("peaks") for row in evaluation["methods"])
    head = ["Method", "Photos", "Median [95\\% CI]", "$<2^\\circ$", "Compass, same photos"] + (["Summit error"] if peaks else [])
    lines = ["\\begin{tabular}{l" + "r" * (len(head) - 1) + "}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for row in evaluation["methods"]:
        c = row.get("consistency")
        same = row.get("compass_same_photos")
        cells = [row["method"], str(row["covered"])]
        cells.append("--" if not c else f"{c['median']:.2f}$^\\circ$ [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]")
        cells.append("--" if not c else f"{100 * c['within2']:.0f}\\%")
        cells.append("--" if not same else f"{same['median']:.2f}$^\\circ$")
        if peaks:
            cells.append("--" if not row.get("peaks") else f"{row['peaks']['median']:.2f}$^\\circ$")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "results.tex").write_text("\n".join(lines) + "\n")


def synthetic_table(summary, out):
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Condition & Median error & $<1^\\circ$ & $<5^\\circ$ \\\\", "\\midrule"]
    for item in summary:
        lines.append(f"{item['condition']} & {item['median']:.2f}$^\\circ$ & {100 * item['within1']:.0f}\\% & {100 * item['within5']:.0f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "synthetic.tex").write_text("\n".join(lines) + "\n")


def macros(scene, evaluation, summary, out):
    rows = {row["method"]: row for row in evaluation["methods"]}
    ours = rows["Skyline alignment, learned sky (ours)"]
    classic = rows["Skyline alignment, colour sky rule"]
    fused = rows.get("Alignment fused along the walk (ours)")
    z = np.load(scene.folder / "sky_model.npz")
    relative = json.loads((scene.folder / "relative.json").read_text())
    values = {
        "NPhotos": str(len(scene.ctx.photos)),
        "NTest": str(evaluation["photos"]),
        "NTestWalks": str(evaluation["walks"]),
        "NDev": str(len(scene.ctx.photos) - evaluation["photos"]),
        "NPairs": str(sum(len(v) for v in relative.values())),
        "NPeaks": f"{len(scene.peaks):,}".replace(",", "{,}"),
        "NSkyPhotos": str(int(z["photos"])),
        "OursMedian": number(ours["consistency"]["median"]),
        "OursWithinTwo": number(100 * ours["consistency"]["within2"], 0),
        "OursCovered": str(ours["covered"]),
        "ClassicMedian": number(classic["consistency"]["median"]),
        "ClassicCovered": str(classic["covered"]),
        "CompassMedian": number(ours["compass_same_photos"]["median"]),
        "CompassCorrection": number(evaluation["compass_correction_median_deg"], 1),
        "FusedCovered": str(fused["covered"]) if fused else "--",
        "Improvement": number(ours["compass_same_photos"]["median"] / ours["consistency"]["median"], 0),
        "SynthClean": number(summary[0]["median"]),
        "SynthHard": number(summary[2]["median"]),
        "SynthHardWithinOne": number(100 * summary[2]["within1"], 0),
    }
    (out / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))


def write_report(ctx, rng_for, log=print):
    cfg = ctx.cfg
    out = Path(cfg["report"]["folder"])
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(ctx)
    evaluation = json.loads((scene.folder / "evaluation_test.json").read_text())
    summary = json.loads((scene.folder / "synthetic.json").read_text())
    model = SkyModel(cfg).load()
    results_table(evaluation, out)
    synthetic_table(summary, out)
    macros(scene, evaluation, summary, out)
    figure_curves(scene, evaluation, out)
    figure_synthetic(summary, out)
    log("report: tables and plots written")
    figure_hero(scene, out)
    figure_overlays(scene, out)
    figure_compare(scene, rng_for(cfg, "report compare"), out)
    figure_pipeline(scene, model, out)
    figure_sky(scene, model, rng_for(cfg, "report sky"), out)
    log(f"report: figures written to {out}")
