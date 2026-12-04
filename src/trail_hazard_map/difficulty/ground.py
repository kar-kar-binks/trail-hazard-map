import numpy as np

from trail_hazard_map.registration.pose import rotation

KINDS = ("rocks", "shade", "snow", "plants")


def on_ground(surface, camera, pose, cfg):
    if pose is None or not surface or not surface.get("found"):
        return []
    c = cfg["ground"]
    R = rotation(*np.radians(pose[:3]))
    focal = camera.f * pose[3]
    found = []
    for kind, name in enumerate(KINDS):
        for x0, y0, x1, y1 in surface[name]:
            normal = camera.normalize(np.array([[(x0 + x1) / 2.0, y1]], float))[0] / pose[3]
            ray = np.array([normal[0], normal[1], 1.0]) @ R
            if ray[2] > -0.05:
                continue
            reach = min(c["eye_m"] / -ray[2], c["max_m"] / np.hypot(ray[0], ray[1]))
            east, north = ray[0] * reach, ray[1] * reach
            size = max((x1 - x0) / focal * np.hypot(east, north), 0.3)
            found.append([kind, round(float(east), 2), round(float(north), 2), round(float(min(size, 8.0)), 2)])
    return found
