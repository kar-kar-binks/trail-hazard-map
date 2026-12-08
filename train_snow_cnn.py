import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


BANDS = ("B02", "B03", "B04", "B08", "B11")
INPUT_LAYERS = (*BANDS, "NDSI", "True_color")
BAND_COUNTS = {"NDSI": (1, 3), "True_color": (3,)}
LABEL_NAMES = ("snow_mask_reviewed.tif", "snow_mask.tif")
IGNORE = 255


# ========================================================================
#  Part A: Load the TIFF layers and pixel labels
# ========================================================================
@dataclass
class Tile:
    path: Path
    image: np.ndarray
    valid: np.ndarray
    profile: dict
    bounds: tuple
    channels: tuple
    labels: np.ndarray | None = None


def grid(raster):
    return raster.crs, raster.transform, raster.width, raster.height


def find_layer(folder, layer):
    """Match a short TIFF name or the corresponding Copernicus Browser export."""
    pattern = re.compile(
        rf"(?:^|_){layer}(?:_\(Raw\))?(?:\(\d+\))?\.tiff?$", re.IGNORECASE
    )
    matches = [path for path in folder.iterdir() if path.is_file() and pattern.search(path.name)]
    if len(matches) != 1:
        raise ValueError(f"{folder}: expected one {layer} TIFF, found {len(matches)}")
    return matches[0]


def load_tile(folder, *, labels_required=False, mask_name=None, layers=INPUT_LAYERS):
    images = []
    channels = []
    valid = None
    for layer in layers:
        path = find_layer(folder, layer)
        # Each folder already contains exports for the same acquisition.
        with rasterio.open(path) as source:
            if valid is None:
                reference_grid = grid(source)
                profile = source.profile.copy()
                bounds = transform_bounds(source.crs, "EPSG:4326", *source.bounds)
                valid = np.ones((source.height, source.width), dtype=bool)
            if grid(source) != reference_grid:
                raise ValueError(f"{source.name}: all inputs must share the exact TIFF grid")

            # Numeric NDSI has one band. Browser visualizations use three RGB
            # bands. A declared alpha band only marks which pixels are usable.
            indexes = []
            for index, color in enumerate(source.colorinterp, start=1):
                if color == rasterio.enums.ColorInterp.alpha:
                    valid &= source.read(index) > 0
                else:
                    indexes.append(index)
            expected_counts = BAND_COUNTS.get(layer, (1,))
            if len(indexes) not in expected_counts:
                raise ValueError(f"{source.name}: expected {expected_counts} data bands, got {len(indexes)}")
            values = source.read(indexes, masked=True, out_dtype="float32").filled(np.nan)
            images.append(values)
            channels.extend(f"{layer}:{i}" for i in range(1, len(indexes) + 1))
            valid &= np.isfinite(values).all(axis=0)

    labels = None
    if labels_required:
        if mask_name is None:
            reviewed, draft = LABEL_NAMES
            mask_name = reviewed if (folder / reviewed).is_file() else draft
        mask_path = folder / mask_name
        with rasterio.open(mask_path) as mask:
            if mask.count != 1 or grid(mask) != reference_grid:
                raise ValueError(f"{mask.name}: mask must share the exact grid of the input TIFFs")
            labels = mask.read(1)
        if mask_name == LABEL_NAMES[1]:
            print(f"{folder.name}: using snow_mask.tif as labels. Review it before evaluating.")
        if not np.isin(labels, [0, 1, IGNORE]).all():
            raise ValueError(f"{mask_path}: expected only 0, 1, and {IGNORE}")
        labels = np.where(valid, labels, IGNORE).astype(np.int64)
    return Tile(folder, np.concatenate(images, axis=0), valid, profile, bounds, tuple(channels), labels)


def tile_folders(directory):
    return sorted(path for path in directory.iterdir() if path.is_dir() and not path.name.startswith("."))


def split_folders(root, val_location, test_location):
    """Accept the flat screenshot layout or an existing explicit split."""
    if (root / "train").is_dir():
        if val_location or test_location:
            raise ValueError("Use location flags only with the flat date-and-location layout")
        splits = {name: tile_folders(root / name) for name in ("train", "val")}
        if (root / "test").is_dir():
            splits["test"] = tile_folders(root / "test")
        for name, folders in splits.items():
            if not folders:
                raise ValueError(f"Put at least one tile folder under {root / name}")
        return splits

    locations = {}
    for folder in tile_folders(root):
        match = re.fullmatch(r"\d{4}-\d{2}-\d{2}_(.+)", folder.name)
        if match:
            locations.setdefault(match[1], []).append(folder)

    available = sorted(set(locations) - {test_location})
    val_location = val_location or (available[-1] if available else None)
    unknown_test = test_location is not None and test_location not in locations
    if len(available) < 2 or val_location not in available or unknown_test:
        raise ValueError(
            "Choose separate locations for training, validation, and optional testing. "
            f"Found: {', '.join(sorted(locations)) or 'none'}"
        )

    training = [folder for location in available if location != val_location for folder in locations[location]]
    splits = {"train": training, "val": locations[val_location]}
    if test_location is not None:
        splits["test"] = locations[test_location]
    print(f"Validation location: {val_location}")
    if test_location is not None:
        print(f"Test location: {test_location}")
    return splits


def check_split_overlap(splits):
    names = list(splits)
    for index, name in enumerate(names):
        for other in names[index + 1:]:
            for tile in splits[name]:
                west, south, east, north = tile.bounds
                for target in splits[other]:
                    tw, ts, te, tn = target.bounds
                    if min(east, te) > max(west, tw) and min(north, tn) > max(south, ts):
                        raise ValueError(f"Overlapping tiles across splits: {tile.path} and {target.path}")


def normalize(image, valid, mean, scale):
    normalized = (image - mean[:, None, None]) / scale[:, None, None]
    normalized[:, ~valid] = 0
    return torch.from_numpy(normalized)


class SnowDataset(Dataset):
    """Return a C × H × W image and an H × W class mask for one tile."""

    def __init__(self, tiles, mean, scale, augment=False):
        self.tiles, self.mean, self.scale, self.augment = tiles, mean, scale, augment

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        tile = self.tiles[index]
        image = normalize(tile.image, tile.valid, self.mean, self.scale)
        labels = torch.from_numpy(tile.labels)
        if self.augment and torch.rand(()).item() < .5:
            image, labels = image.flip(-1), labels.flip(-1)
        return image, labels


# ========================================================================
#  Part B: A convolutional encoder and decoder for pixel classification
# ========================================================================
def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(inplace=True),
    )


class SnowUNet(nn.Module):
    """Return two logits per pixel at the input height and width."""

    def __init__(self, in_channels):
        super().__init__()
        self.encoder1 = conv_block(in_channels, 16)
        self.encoder2 = conv_block(16, 32)
        self.center = conv_block(32, 64)
        self.decoder2 = conv_block(64 + 32, 32)
        self.decoder1 = conv_block(32 + 16, 16)
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        # The encoder learns local details and then wider spatial context.
        fine = self.encoder1(x)
        coarse = self.encoder2(F.max_pool2d(fine, 2))
        center = self.center(F.max_pool2d(coarse, 2))

        # Skip connections restore detail as we return to the input grid.
        up = F.interpolate(center, size=coarse.shape[-2:], mode="bilinear", align_corners=False)
        up = self.decoder2(torch.cat((up, coarse), dim=1))
        up = F.interpolate(up, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decoder1(torch.cat((up, fine), dim=1)))


# ========================================================================
#  Part C: Train and evaluate
# ========================================================================
def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Run one pass through a split and return loss and snow-class IoU."""
    model.train(optimizer is not None)
    total_loss = 0.
    pixels = intersection = union = 0
    with torch.set_grad_enabled(optimizer is not None):
        for image, labels in loader:
            valid = labels != IGNORE
            count = int(valid.sum())
            if count == 0:
                continue
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(image.to(device))
            loss = loss_fn(logits, labels.to(device))
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            prediction = logits.detach().argmax(1).cpu()
            predicted_snow = prediction[valid] == 1
            actual_snow = labels[valid] == 1
            intersection += int((predicted_snow & actual_snow).sum())
            union += int((predicted_snow | actual_snow).sum())
            pixels += count
            total_loss += loss.item() * count
    if not pixels:
        raise ValueError("Split has no usable labeled pixels")
    return total_loss / pixels, intersection / union if union else float("nan")


def train_loop(model, loaders, optimizer, loss_fn, epochs, device):
    best_iou, best_state = -1., None
    for epoch in range(1, epochs + 1):
        train_loss, _ = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
        val_loss, val_iou = run_epoch(model, loaders["val"], loss_fn, device)
        print(f"Epoch {epoch:3}/{epochs} | train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val snow IoU {val_iou:.3f}", flush=True)
        if val_iou > best_iou:
            best_iou = val_iou
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if "test" in loaders:
        model.load_state_dict(best_state)
        _, test_iou = run_epoch(model, loaders["test"], loss_fn, device)
        print(f"Held-out test snow IoU {test_iou:.3f}")
    return best_state, best_iou


def train(args, device):
    folders = split_folders(args.data, args.val_location, args.test_location)
    layers = BANDS if args.raw_only else INPUT_LAYERS
    splits = {}
    for name, paths in folders.items():
        splits[name] = [load_tile(path, labels_required=True, mask_name=args.mask_name, layers=layers)
                        for path in paths]
        print(f"{name}: {len(paths)} tiles")
    training_tiles = splits["train"]
    channels = training_tiles[0].channels
    for tiles in splits.values():
        for tile in tiles:
            if tile.channels != channels:
                raise ValueError(f"{tile.path}: channel layout must match training. "
                                 "Use either numeric or RGB NDSI consistently.")
    print(f"Input channels ({len(channels)}): {', '.join(channels)}")
    classes = {int(value) for tile in training_tiles for value in np.unique(tile.labels)}
    if not {0, 1}.issubset(classes):
        raise ValueError("Training needs labeled examples of both snow and no snow")
    if not any((tile.labels == 1).any() for tile in splits["val"]):
        raise ValueError("Validation needs labeled snow pixels. Try a different --val-location.")

    # Learn normalization from the training images only.
    samples = np.concatenate([tile.image[:, tile.valid] for tile in training_tiles], axis=1)
    mean = samples.mean(axis=1, dtype=np.float64).astype(np.float32)
    scale = samples.std(axis=1, dtype=np.float64).clip(1e-6).astype(np.float32)
    loaders = {}
    for name, tiles in splits.items():
        is_training = name == "train"
        dataset = SnowDataset(tiles, mean, scale, augment=is_training)
        loaders[name] = DataLoader(dataset, batch_size=1, shuffle=is_training)

    model = SnowUNet(in_channels=len(channels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
    best_state, best_iou = train_loop(model, loaders, optimizer, loss_fn, args.epochs, device)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("xb") as output:
        torch.save({"weights": best_state, "mean": mean.tolist(), "scale": scale.tolist(),
                    "layers": list(layers), "channels": list(channels)}, output)
    print(f"Saved {args.checkpoint} (best validation snow IoU {best_iou:.3f})")


@torch.no_grad()
def predict(args, device):
    if args.output.exists():
        raise ValueError(f"Choose a new output path: {args.output} already exists")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    # Older checkpoints used only the five raw bands.
    layers = checkpoint.get("layers", BANDS)
    tile = load_tile(args.tile, layers=layers)
    if "channels" in checkpoint and tuple(checkpoint["channels"]) != tile.channels:
        raise ValueError("This tile's channel layout does not match the trained checkpoint")
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["scale"], dtype=np.float32)
    model = SnowUNet(in_channels=len(tile.channels)).to(device)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    image = normalize(tile.image, tile.valid, mean, scale)
    probabilities = model(image[None].to(device)).softmax(1)[0, 1].cpu().numpy()
    probabilities[~tile.valid] = -9999.
    profile = dict(tile.profile, driver="GTiff", count=1, dtype="float32", nodata=-9999.)
    with rasterio.open(args.output, "w", **profile) as output:
        output.write(probabilities, 1)
        output.set_band_description(1, "Snow probability")
    print(f"Wrote {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Fit a U-Net from labeled Sentinel-2 tile folders")
    training.add_argument("data", type=Path)
    training.add_argument("--epochs", type=int, default=25)
    training.add_argument("--mask-name", help="override the automatic reviewed-mask selection")
    training.add_argument("--val-location", help="location suffix from a flat tile folder name")
    training.add_argument("--test-location", help="hold out an additional location for testing")
    training.add_argument("--raw-only", action="store_true", help="train the original five-band baseline")
    inference = commands.add_parser("predict", help="Write a snow-probability GeoTIFF for one tile")
    inference.add_argument("tile", type=Path)
    inference.add_argument("--output", type=Path, required=True)
    for command in (training, inference):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    try:
        (train if args.command == "train" else predict)(args, torch.device(args.device))
    except (OSError, ValueError, rasterio.errors.RasterioError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
