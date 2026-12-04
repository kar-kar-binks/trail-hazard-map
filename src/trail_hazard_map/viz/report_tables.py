import json
import shutil
from pathlib import Path

import numpy as np

from trail_hazard_map.data.manifest import load


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def table(path, columns, header, rows):
    body = [" & ".join(header) + r" \\", r"\midrule"] + [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    path.write_text("\n".join([r"\begin{tabular}{" + columns + "}", r"\toprule"] + body + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def gps_text(g):
    return f"{g['rmse_m']:.1f} / {g['spread_m']:.1f}" if g else "--"


def macro(name, value):
    return "\\newcommand{\\" + name + "}{" + str(value) + "}"


def write_tables(cfg):
    out, dest = Path(cfg["out_dir"]), Path(cfg["report_dir"])
    dest.mkdir(parents=True, exist_ok=True)
    macros = []
    audit = read(out / "audit.json")
    macros += [macro("labelledRows", audit["labelled_rows"]), macro("usableImages", audit["usable_images"]), macro("usableSequences", audit["sequences_with_images"]), macro("longSequences", audit["sequences_with_3_or_more"])]
    sfm = read(out / "sfm.json")
    done = [s for s in sfm if s.get("registered", 0) >= 2]
    macros += [
        macro("sfmTried", len(sfm)),
        macro("sfmStarted", len(done)),
        macro("sfmCameras", sum(s["registered"] for s in done)),
        macro("sfmViews", sum(s["views"] for s in sfm)),
        macro("sfmThreePlus", sum(s["registered"] >= 3 for s in done)),
        macro("sfmReproj", f"{np.median([s['median_reproj_px'] for s in done]):.2f}"),
    ]
    table(dest / "sfm.tex", "lrrrrr", ["Sequence", "Photos", "Reg.", "Points", "Reproj.\\ (px)", "GPS err./spread (m)"], [[s["sequence"][:6], s["views"], s["registered"], s["points"], f"{s['median_reproj_px']:.2f}", gps_text(s.get("gps_check"))] for s in done])
    pairs = read(out / "pairs.json")
    good = [p for p in pairs if p.get("ground_found")]
    two = [p for p in pairs if p["two_view"]]
    macros += [
        macro("pairPhotos", len(two)),
        macro("geometryPhotos", len(good)),
        macro("depthCoverage", f"{100 * np.median([p['depth_coverage'] for p in good]):.0f}"),
        macro("consistentCoverage", f"{100 * np.median([p['consistent_coverage'] for p in good]):.0f}"),
        macro("medianParallax", f"{np.median([p['parallax_deg'] for p in good]):.1f}"),
    ]
    colmap = read(out / "colmap.json")
    rows = []
    for c in colmap:
        if "error" in c:
            rows.append([c["sequence"][:6], "--", "--", "failed", "--", "--", "--", "--"])
        else:
            rot = f"{c['median_rotation_deg']:.1f}" if "median_rotation_deg" in c else "--"
            tra = f"{c['median_translation_dir_deg']:.1f}" if "median_translation_dir_deg" in c else "--"
            rows.append([c["sequence"][:6], c["views"], c["ours_registered"], c["colmap_registered"], rot, tra, gps_text(c.get("ours_gps")), gps_text(c.get("colmap_gps"))])
    table(dest / "colmap.tex", "lrrrrrrr", ["Sequence", "Photos", "Ours", "COLMAP", "Rot.\\ ($^\\circ$)", "Tr.\\ ($^\\circ$)", "Ours GPS", "COLMAP GPS"], rows)
    results = read(out / "results.json")
    for key, name in [("photos_with_geometry", "results_geometry.tex"), ("all_photos", "results_all.tex")]:
        r = results[key]
        table(dest / name, "lrrrrr", ["Method", "Bal.\\ acc.\\ [95\\% CI]", "20 splits", "Prec.", "Recall", "F1"], [[x["method"].replace("%", "\\%"), f"{x['balanced_accuracy']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]", f"{x['split_mean']:.2f} $\\pm$ {x['split_std']:.2f}", f"{x['precision']:.2f}", f"{x['recall']:.2f}", f"{x['f1']:.2f}"] for x in r["rows"]])
    g = results["photos_with_geometry"]
    macros += [macro("evalPhotos", g["n"]), macro("evalPositives", g["positives"]), macro("evalSequences", g["sequences"])]
    far = read(out / "far_field.json")
    macros += [macro("farMatches", far["matches"]), macro("farDistance", f"{far['distance_m']:.0f}")]
    label = {p.photo_id: p.label for p in load(cfg)}
    z = np.load(out / "geometry.npz", allow_pickle=True)
    y = np.array([label[str(i)] for i in z["ids"]])
    F = z["features"].astype(float)
    table(dest / "features.tex", "lrr", ["Feature (median)", "Easy", "Mountain"], [[str(n).replace("_", " "), f"{np.median(F[y == 0, k]):.2f}", f"{np.median(F[y == 1, k]):.2f}"] for k, n in enumerate(z["names"])])
    (dest / "numbers.tex").write_text("\n".join(macros) + "\n")
    figures = dest / "figures"
    figures.mkdir(exist_ok=True)
    for p in (out / "figures").glob("*.png"):
        shutil.copy(p, figures / p.name)
