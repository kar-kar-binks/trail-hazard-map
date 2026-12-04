import collections
import csv
import json
from pathlib import Path

from .projection import wgs84_to_lv95
from .trails import Trails, download

EASY = "Wanderweg"


def classify(found, max_m, margin_m):
    if not found or found[0][0] > max_m:
        return None
    distance, kind, segment = found[0]
    if any((k == EASY) != (kind == EASY) for d, k, _ in found if d <= distance + margin_m):
        return None
    return distance, kind, segment


def match(cfg):
    with open(cfg["source_manifest"]) as f:
        rows = list(csv.DictReader(f))
    orientation = json.loads(Path(cfg["orientation"]).read_text())
    trails = Trails(download(cfg["trails"]["url"], cfg["trails"]["path"]))
    max_m, margin_m = cfg["trails"]["match_max_m"], cfg["trails"]["match_margin_m"]
    kept, counts = [], collections.Counter()
    for r in rows:
        position = orientation.get(r["photo_id"], {}).get("computed_geometry")
        if not position:
            counts["no_position"] += 1
            continue
        lon, lat = position["coordinates"]
        east, north = wgs84_to_lv95(lon, lat)
        hit = classify(trails.near(east, north, max_m + margin_m), max_m, margin_m)
        if hit is None:
            counts["unmatched_or_ambiguous"] += 1
            continue
        distance, kind, segment = hit
        counts[kind] += 1
        kept.append({"photo_id": r["photo_id"], "lon": f"{lon:.8f}", "lat": f"{lat:.8f}", "sequence_id": r["sequence_id"], "segment_id": segment, "match_dist_m": f"{distance:.2f}", "label_swiss": int(kind != EASY), "trail_class": kind, "license": r["license"]})
    with open(cfg["manifest"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    print(dict(counts))
    return kept
