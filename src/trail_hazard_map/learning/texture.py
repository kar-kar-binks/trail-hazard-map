import numpy as np


def lbp_histogram(gray):
    c = gray[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx] >= c for dy, dx in offsets])
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(axis=0)
    codes = np.where(transitions <= 2, ones, 9)
    hist = np.bincount(codes.ravel(), minlength=10).astype(float)
    return hist / hist.sum()


def texture_features(rgb, gray):
    h = gray.shape[0] // 2
    low_rgb, low = rgb[h:], gray[h:]
    gy, gx = np.gradient(low)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) % np.pi
    ohist = np.histogram(ang, bins=8, range=(0, np.pi), weights=mag)[0]
    ohist = ohist / (ohist.sum() + 1e-9)
    return np.concatenate([lbp_histogram(low), lbp_histogram(low[::2, ::2]), low_rgb.reshape(-1, 3).mean(0), low_rgb.reshape(-1, 3).std(0), ohist, [mag.mean(), mag.std()]])
