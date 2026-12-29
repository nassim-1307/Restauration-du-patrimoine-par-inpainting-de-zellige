from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_project_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "configs" / "project1.json").exists():
            return candidate
    raise FileNotFoundError("Cannot find project root containing configs/project1.json")


def load_config() -> dict:
    root = find_project_root()
    with (root / "configs" / "project1.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def create_mask(
    shape: str,
    ratio: float,
    height: int,
    width: int,
    *,
    seed: int = 0,
    position_x: float = 0.5,
    position_y: float = 0.5,
) -> np.ndarray:
    if height < 7 or width < 7:
        raise ValueError("Image must be at least 7x7")
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1")
    if shape not in {"central", "square", "irregular"}:
        raise ValueError(f"Unknown shape: {shape}")

    mask = np.zeros((height, width), dtype=np.uint8)
    side = max(1, round(math.sqrt(ratio * height * width)))
    side = min(side, height, width)
    if shape in {"central", "square"}:
        if shape == "central":
            left = (width - side) // 2
            top = (height - side) // 2
        else:
            left = round(position_x * (width - side))
            top = round(position_y * (height - side))
        mask[top:top + side, left:left + side] = 1
        return mask.astype(bool)

    rng = np.random.default_rng(seed)
    target = round(ratio * height * width)
    for _ in range(512):
        if int(mask.sum()) >= target:
            break
        start = (int(rng.integers(width)), int(rng.integers(height)))
        angle = rng.uniform(0, 2 * math.pi)
        length = int(rng.integers(max(2, min(height, width) // 12),
                                   max(3, min(height, width) // 3)))
        end = (
            int(np.clip(start[0] + math.cos(angle) * length, 0, width - 1)),
            int(np.clip(start[1] + math.sin(angle) * length, 0, height - 1)),
        )
        thickness = int(rng.integers(max(2, min(height, width) // 32),
                                     max(3, min(height, width) // 10)))
        cv2.line(mask, start, end, 1, thickness)
        cv2.circle(mask, start, max(1, thickness // 2), 1, thickness=-1)
    return mask.astype(bool)


def phash(image: np.ndarray, hash_size: int = 8) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(gray.astype(np.float32))
    low = dct[:hash_size, :hash_size]
    median = np.median(low)
    bits = low > median
    return "".join("1" if bit else "0" for bit in bits.flat)


def hamming_distance(first: str, second: str) -> int:
    return sum(a != b for a, b in zip(first, second))


def feather_mask(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), radius)
