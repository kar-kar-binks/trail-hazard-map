import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PATCH = 14


class Dino:
    def __init__(self, cfg):
        self.size = tuple(cfg["dino"]["size"])
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(cfg["dino"]["model"]).to(self.device).eval()
        self.grid = (self.size[1] // PATCH, self.size[0] // PATCH)

    @torch.no_grad()
    def __call__(self, rgb):
        im = Image.fromarray((rgb * 255).astype(np.uint8)).resize(self.size, Image.BICUBIC)
        x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.device)
        tokens = self.model(pixel_values=x).last_hidden_state[0].cpu().numpy()
        return tokens[0], tokens[1:].reshape(self.grid[0], self.grid[1], -1)


def global_descriptor(cls, patches):
    return np.concatenate([cls, patches.reshape(-1, patches.shape[-1]).mean(0)])


def patch_weights(mask, grid):
    im = Image.fromarray((mask * 255).astype(np.uint8)).resize((grid[1], grid[0]), Image.BOX)
    return np.asarray(im, float) / 255.0


def masked_pool(patches, weights):
    flat = patches.reshape(-1, patches.shape[-1])
    w = weights.ravel()
    ground = (flat * w[:, None]).sum(0) / max(w.sum(), 1e-6)
    rest = (flat * (1 - w)[:, None]).sum(0) / max((1 - w).sum(), 1e-6)
    return np.concatenate([ground, rest])
