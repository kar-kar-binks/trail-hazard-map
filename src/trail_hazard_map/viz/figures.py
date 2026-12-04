import json

import numpy as np
from matplotlib import pyplot as plt


def matches(path, img1, img2, p1, p2, limit=80):
    h = max(img1.shape[0], img2.shape[0])
    canvas = np.zeros((h, img1.shape[1] + img2.shape[1], 3))
    canvas[: img1.shape[0], : img1.shape[1]] = img1
    canvas[: img2.shape[0], img1.shape[1] :] = img2
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(canvas)
    step = max(1, len(p1) // limit)
    for a, b in zip(p1[::step], p2[::step]):
        ax.plot([a[0], b[0] + img1.shape[1]], [a[1], b[1]], lw=0.6)
        ax.plot([a[0], b[0] + img1.shape[1]], [a[1], b[1]], "o", ms=1.5, color="yellow", ls="none")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def depth_panel(path, rgb, depth, mask, ground, height):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    axes[0].imshow(rgb)
    lo, hi = np.percentile(depth[mask], [2, 95]) if mask.any() else (0, 1)
    axes[1].imshow(np.where(mask, depth, np.nan), cmap="turbo", vmin=lo, vmax=hi)
    over = rgb.copy()
    over[ground] = 0.4 * over[ground] + 0.6 * np.array([0.1, 0.9, 0.2])
    axes[2].imshow(over)
    axes[3].imshow(np.where(mask, height, np.nan), cmap="coolwarm", vmin=-0.5, vmax=0.5)
    for ax, title in zip(axes, ["image", "plane-sweep depth", "ground plane inliers", "height above ground"]):
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def results_chart(path, rows):
    names = [r["method"] for r in rows]
    vals = [r["balanced_accuracy"] for r in rows]
    lo = [v - r["ci95"][0] for v, r in zip(vals, rows)]
    hi = [r["ci95"][1] - v for v, r in zip(vals, rows)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(names, vals, xerr=np.maximum([lo, hi], 0), color="#3b7dd8", capsize=3)
    ax.axvline(0.5, color="black", ls=":", lw=1)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("balanced accuracy, held-out sequences (95% bootstrap interval)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_ply(path, X, C):
    rows = [f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}" for p, c in zip(X, C)]
    header = ["ply", "format ascii 1.0", f"element vertex {len(rows)}"] + [f"property float {a}" for a in "xyz"] + [f"property uchar {c}" for c in ("red", "green", "blue")] + ["end_header"]
    path.write_text("\n".join(header + rows) + "\n")


VIEWER = """<!doctype html>
<html><head><meta charset="utf-8"><title>Trail reconstructions</title>
<style>html,body{margin:0;height:100%;background:#0e1114;color:#eee;font:13px system-ui}#p{position:absolute;inset:0}#u{position:absolute;left:10px;top:10px;z-index:2;background:#171b20;padding:10px;border-radius:8px;max-width:300px}</style></head>
<body><div id="u"><select id="s"></select> color <select id="m"><option value="label">true label</option><option value="pred">prediction</option></select><div id="i"></div></div><div id="p"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>
<script>
const D = __DATA__;
const s = document.getElementById("s"), m = document.getElementById("m");
D.forEach((d, i) => s.add(new Option(d.name, i)));
const col = v => v === null ? "#888" : (v === 1 ? "#e4572e" : "#2ca25f");
function draw() {
  const d = D[s.value];
  Plotly.react("p", [
    {type: "scatter3d", mode: "markers", name: "points", x: d.points.map(p => p[0]), y: d.points.map(p => p[2]), z: d.points.map(p => -p[1]), marker: {size: 1.5, color: d.colors.map(c => `rgb(${c})`)}, hoverinfo: "skip"},
    {type: "scatter3d", mode: "markers+lines", name: "cameras", x: d.cameras.map(c => c.C[0]), y: d.cameras.map(c => c.C[2]), z: d.cameras.map(c => -c.C[1]), text: d.cameras.map(c => c.id), marker: {size: 7, color: d.cameras.map(c => col(c[m.value]))}, line: {color: "#fff"}}
  ], {paper_bgcolor: "#0e1114", font: {color: "#eee"}, margin: {l: 0, r: 0, t: 0, b: 0}, scene: {aspectmode: "data"}, showlegend: false}, {responsive: true});
  document.getElementById("i").innerHTML = d.info + "<br>green: easy hiking, red: mountain hiking, grey: no prediction";
}
s.onchange = draw; m.onchange = draw; draw();
</script></body></html>
"""


def write_viewer(path, scenes):
    path.write_text(VIEWER.replace("__DATA__", json.dumps(scenes)))
