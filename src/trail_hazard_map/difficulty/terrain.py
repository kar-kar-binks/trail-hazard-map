import numpy as np
from scipy import ndimage

from trail_hazard_map.data.trails import densify

LEVELS = ("easy", "moderate", "hard", "severe")


def terrain_score(steep, cross, cfg):
    c = cfg["difficulty"]
    low, high = c["steep_deg"]
    a = np.clip((steep - low) / (high - low), 0, 1)
    low, high = c["cross_deg"]
    b = np.clip((cross - low) / (high - low), 0, 1)
    score = c["steep_weight"] * a + (1 - c["steep_weight"]) * b
    return ndimage.uniform_filter1d(score, c["smooth"], mode="nearest")


def level(score, cfg):
    return np.searchsorted(np.array(cfg["difficulty"]["levels"]), score, side="right")


def by_category(scorer, trails, kinds, cfg):
    spacing = cfg["difficulty"]["spacing_m"]
    scores = {kind: [] for kind in kinds}
    for kind, line in trails:
        if kind in scores:
            points = densify(line, spacing)
            if len(points) > 1:
                scores[kind].append(scorer.terrain(points))
    summary = []
    for kind in kinds:
        if scores[kind]:
            score = np.concatenate(scores[kind])
            summary.append({"category": kind, "kilometres": float(len(score) * spacing / 1000.0), "mean_score": float(score.mean()), "hard_fraction": float(np.mean(level(score, cfg) >= 2))})
    return summary
