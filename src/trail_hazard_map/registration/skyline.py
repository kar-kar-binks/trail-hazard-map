import numpy as np
from scipy import ndimage


def sky_likelihood(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    value = rgb.max(-1)
    saturation = (value - rgb.min(-1)) / np.maximum(value, 1e-3)
    gray = rgb.mean(-1)
    texture = ndimage.uniform_filter(ndimage.gaussian_gradient_magnitude(gray, 1.0), 7)
    smooth = 1.0 / (1.0 + np.exp((texture - 0.022) / 0.006))
    blue = np.clip((b - r - 0.04) / 0.14, 0, 1) * np.clip((b - g + 0.02) / 0.06, 0, 1) * np.clip((value - 0.3) / 0.2, 0, 1)
    cloud = np.clip((value - 0.72) / 0.15, 0, 1) * np.clip((0.22 - saturation) / 0.12, 0, 1)
    return np.maximum(blue * (0.35 + 0.65 * smooth), cloud * smooth)


def boundary_cost(sky, gray, window, edge_weight):
    height, width = sky.shape
    above = np.vstack([np.zeros((1, width)), np.cumsum(1.0 - sky, 0)])[:height]
    cumulative = np.vstack([np.zeros((1, width)), np.cumsum(sky, 0)])
    rows = np.arange(height)
    stop = np.minimum(rows + window, height)
    below = (cumulative[stop] - cumulative[rows]) / np.maximum(stop - rows, 1)[:, None]
    mean_above = above / np.maximum(rows, 1)[:, None]
    wrong_above = mean_above + above / height
    vertical = ndimage.sobel(ndimage.gaussian_filter(gray, 1.0), 0)
    edge = np.abs(vertical) / (np.percentile(np.abs(vertical), 99) + 1e-6)
    return wrong_above + below - edge_weight * np.clip(edge, 0, 1)


def shortest_path(cost, penalty, reach):
    height, width = cost.shape
    total = cost[:, 0].copy()
    back = np.zeros((height, width), np.int16)
    shifts = np.arange(-reach, reach + 1)
    for column in range(1, width):
        padded = np.pad(total, reach, constant_values=np.inf)
        options = np.stack([padded[reach + s : reach + s + height] + penalty * abs(s) for s in shifts])
        jump = int(np.argmin(total))
        choice = np.argmin(options, 0)
        best = options[choice, np.arange(height)]
        far = total[jump] + penalty * reach * 1.5
        source = np.where(far < best, jump, np.arange(height) + shifts[choice])
        total = np.minimum(best, far) + cost[:, column]
        back[:, column] = source
    path = np.zeros(width, int)
    path[-1] = int(np.argmin(total))
    for column in range(width - 1, 0, -1):
        path[column - 1] = back[path[column], column]
    return path


def detect(rgb, cfg, sky=None):
    c = cfg["skyline"]
    if sky is None:
        sky = sky_likelihood(rgb)
    gray = rgb.mean(-1)
    cost = boundary_cost(sky, gray, c["window"], c["edge_weight"])
    path = shortest_path(cost, c["smoothness"], c["reach"])
    height, width = gray.shape
    cumulative = np.vstack([np.zeros((1, width)), np.cumsum(sky, 0)])
    columns = np.arange(width)
    support = cumulative[path, columns] / np.maximum(path, 1)
    stop = np.minimum(path + c["window"], height)
    beneath = (cumulative[stop, columns] - cumulative[path, columns]) / np.maximum(stop - path, 1)
    weight = np.clip(support - beneath, 0, 1) * ((path > 3) & (path < height - 4))
    return path.astype(float), weight


def traced_sky(rgb, cfg):
    path, _ = detect(rgb, cfg)
    return (np.arange(rgb.shape[0])[:, None] < path[None, :]).astype(np.float32)
