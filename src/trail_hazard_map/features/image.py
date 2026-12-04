import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def load_rgb(path, max_side=None):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0


def to_gray(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def gaussian(img, sigma):
    r = max(1, int(round(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x**2) / (2.0 * sigma**2))
    k /= k.sum()
    return ndimage.correlate1d(ndimage.correlate1d(img, k, axis=0, mode="reflect"), k, axis=1, mode="reflect")


def gradients(img):
    d = np.array([-0.5, 0.0, 0.5])
    return ndimage.correlate1d(img, d, axis=1, mode="reflect"), ndimage.correlate1d(img, d, axis=0, mode="reflect")


def pyramid(gray, levels, step=np.sqrt(2.0), min_side=64):
    out = [(gray, 1.0)]
    scale = 1.0
    for _ in range(1, levels):
        scale *= step
        h, w = int(round(gray.shape[0] / scale)), int(round(gray.shape[1] / scale))
        if min(h, w) < min_side:
            break
        smooth = gaussian(gray, 0.5 * np.sqrt(scale**2 - 1.0))
        yy, xx = np.meshgrid(np.arange(h) * scale, np.arange(w) * scale, indexing="ij")
        out.append((ndimage.map_coordinates(smooth, [yy, xx], order=1, mode="reflect"), scale))
    return out


def blur_score(gray):
    return float(ndimage.laplace(gray * 255.0, mode="reflect").var())
