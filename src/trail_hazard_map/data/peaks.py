import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path


def load_peaks(cfg):
    path = Path(cfg["peaks"]["path"])
    if not path.exists():
        south, west, north, east = cfg["peaks"]["bbox"]
        query = f'[out:json][timeout:90];node["natural"="peak"]["name"]({south},{west},{north},{east});out;'
        request = urllib.request.Request(cfg["peaks"]["url"], data=urllib.parse.urlencode({"data": query}).encode(), headers={"User-Agent": "trail-hazard-map/0.2"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            nodes = json.loads(reply.read())["elements"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "lon", "lat", "height"])
            for node in nodes:
                writer.writerow([node["tags"]["name"], node["lon"], node["lat"], node["tags"].get("ele", "")])
    with open(path) as f:
        return [{"name": r["name"], "lon": float(r["lon"]), "lat": float(r["lat"]), "height": r["height"]} for r in csv.DictReader(f)]
