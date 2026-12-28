"""Image I/O helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageOps


SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_image_rgb(path: str | Path, max_side: int | None = 1600) -> np.ndarray:
    """Load image as HxWx3 uint8 RGB. Optionally cap the long side."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side is not None:
        w, h = img.size
        m = max(w, h)
        if m > max_side:
            scale = max_side / m
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.array(img)


def list_images(directory: str | Path) -> list[Path]:
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in SUPPORTED_EXT)


def iter_images(
    directory: str | Path, max_side: int | None = 1600
) -> Iterator[tuple[Path, np.ndarray]]:
    for p in list_images(directory):
        yield p, load_image_rgb(p, max_side=max_side)
