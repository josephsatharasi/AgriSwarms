"""WeedMap tile dataset loader for AgriSwarms.

Label encoding (verified against the files, see docs/data_sources.md):
  iMap value 0     -> background (label 0)
  iMap value 10000 -> crop       (label 1)   # README says 1, files store 10000
  iMap value 2     -> weed       (label 2)
  mask != 0        -> invalid    (label 255, ignored)  # mask 0 = valid field
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE = 255

# Channel name -> folder name under tile/. RGB is a 3-band image, the rest are single band.
RGB_CHANNEL = "RGB"
SINGLE_CHANNELS = {"B", "CIR", "G", "NDVI", "NIR", "R", "RE"}
REDEDGE_FLIGHTS = ["000", "001", "002", "003", "004"]
SEQUOIA_FLIGHTS = ["005", "006", "007"]


def load_label(flight: Path, stem: str) -> np.ndarray:
    """Build the training label map for one frame (uint8, 0/1/2/255)."""
    g = np.array(Image.open(flight / "groundtruth" / f"{flight.name}_{stem}_GroundTruth_iMap.png"))
    m = np.array(Image.open(flight / "mask" / f"{stem}.png"))
    label = np.full(g.shape, IGNORE, dtype=np.uint8)
    label[g == 0] = 0        # background
    label[g == 10000] = 1    # crop (stored as 10000 in these files)
    label[g == 2] = 2        # weed
    label[m != 0] = IGNORE   # mask 255 = invalid
    return label


def load_channels(flight: Path, stem: str, channels: list[str]) -> np.ndarray:
    """Stack the requested channels into an array of shape (C, H, W), float32 in [0, 1].

    RGB contributes 3 channels; every other name contributes 1.
    """
    layers = []
    for ch in channels:
        img = np.array(Image.open(flight / "tile" / ch / f"{stem}.png"))
        if img.ndim == 2:
            img = img[..., None]
        layers.append(img.astype(np.float32) / 255.0)
    # Each layer is (H, W, k); concatenate on the channel axis, then move to (C, H, W).
    x = np.concatenate(layers, axis=-1)
    return np.transpose(x, (2, 0, 1))


def list_frames(root: Path, flights: list[str], sensor: str,
                skip_empty: bool = True) -> list[tuple[Path, str]]:
    """Return (flight_dir, frame_stem) pairs.

    skip_empty=True drops frames whose mask has no valid pixels at all.
    """
    items = []
    for fl in flights:
        flight = root / sensor / fl
        for p in sorted((flight / "mask").glob("*.png")):
            if skip_empty:
                m = np.array(Image.open(p))
                if not (m == 0).any():
                    continue
            items.append((flight, p.stem))
    return items


class WeedMapDataset(Dataset):
    """Returns (image, label) with image float32 (C, H, W) and label int64 (H, W)."""

    def __init__(self, items: list[tuple[Path, str]], channels: list[str]):
        self.items = items
        self.channels = channels

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        flight, stem = self.items[idx]
        x = load_channels(flight, stem, self.channels)
        y = load_label(flight, stem)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))