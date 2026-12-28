"""Per-mask dominant color extraction in CIE LAB space.

Climbing holds are glossy and often dusted with chalk; a naive RGB
mean gives unstable colors. We:
  1. convert mask pixels to LAB
  2. drop highlights, deep shadows, and chalk-white pixels
  3. compute the dominant color via KMeans (or median fallback)

The output is a single LAB triple per mask, plus a confidence score
based on how many pixels survived filtering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from skimage.color import rgb2lab


@dataclass
class ColorConfig:
    # Pixel-level filtering before clustering.
    min_lightness: float = 18.0    # drop deep shadows (L < 18)
    max_lightness: float = 92.0    # drop strong highlights (L > 92)
    chalk_chroma_thresh: float = 8.0   # |a*|+|b*| smaller than this and L>70 -> chalk/white
    chalk_lightness_thresh: float = 70.0

    # Dominant color: KMeans on (a*, b*) only, then median L of that cluster.
    n_clusters: int = 2
    kmeans_max_pixels: int = 4000   # subsample for speed
    min_valid_pixels: int = 30      # below this, mask is marked unreliable
    random_state: int = 0


@dataclass
class HoldColor:
    lab: np.ndarray              # (3,) float, L*a*b*
    confidence: float            # fraction of mask pixels surviving filter
    n_pixels: int                # total mask pixels
    n_valid: int                 # pixels used for color estimate
    secondary_lab: Optional[np.ndarray] = None  # second cluster center (multi-color holds)


def _filter_pixels(lab_pixels: np.ndarray, cfg: ColorConfig) -> np.ndarray:
    L = lab_pixels[:, 0]
    a = lab_pixels[:, 1]
    b = lab_pixels[:, 2]

    keep = (L > cfg.min_lightness) & (L < cfg.max_lightness)
    chalk = (np.abs(a) + np.abs(b) < cfg.chalk_chroma_thresh) & (L > cfg.chalk_lightness_thresh)
    keep &= ~chalk
    return lab_pixels[keep]


def extract_hold_color(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    config: ColorConfig | None = None,
) -> HoldColor:
    """Extract the dominant LAB color of a single mask.

    Parameters
    ----------
    image_rgb : np.ndarray
        HxWx3 uint8 RGB image.
    mask : np.ndarray
        HxW boolean mask.
    """
    cfg = config or ColorConfig()
    n_pixels = int(mask.sum())
    if n_pixels == 0:
        return HoldColor(
            lab=np.array([0.0, 0.0, 0.0]),
            confidence=0.0,
            n_pixels=0,
            n_valid=0,
        )

    pixels_rgb = image_rgb[mask].astype(np.float32) / 255.0
    pixels_lab = rgb2lab(pixels_rgb.reshape(-1, 1, 3)).reshape(-1, 3)

    valid = _filter_pixels(pixels_lab, cfg)
    n_valid = len(valid)

    if n_valid < cfg.min_valid_pixels:
        # Fall back to median of all pixels; mark as low confidence.
        lab = np.median(pixels_lab, axis=0)
        return HoldColor(
            lab=lab,
            confidence=n_valid / max(n_pixels, 1),
            n_pixels=n_pixels,
            n_valid=n_valid,
        )

    if n_valid > cfg.kmeans_max_pixels:
        idx = np.random.RandomState(cfg.random_state).choice(
            n_valid, cfg.kmeans_max_pixels, replace=False
        )
        sample = valid[idx]
    else:
        sample = valid

    if cfg.n_clusters <= 1:
        lab = np.median(sample, axis=0)
        return HoldColor(
            lab=lab,
            confidence=n_valid / n_pixels,
            n_pixels=n_pixels,
            n_valid=n_valid,
        )

    from sklearn.cluster import KMeans

    km = KMeans(
        n_clusters=cfg.n_clusters,
        n_init="auto",
        random_state=cfg.random_state,
    )
    # Cluster on (a*, b*) only; lightness is too entangled with shading.
    km.fit(sample[:, 1:3])
    counts = np.bincount(km.labels_, minlength=cfg.n_clusters)
    order = np.argsort(-counts)

    primary_label = order[0]
    primary_mask = km.labels_ == primary_label
    primary_lab = np.array(
        [
            np.median(sample[primary_mask, 0]),
            km.cluster_centers_[primary_label, 0],
            km.cluster_centers_[primary_label, 1],
        ]
    )

    secondary_lab = None
    if len(order) > 1 and counts[order[1]] >= 0.25 * counts[primary_label]:
        sec = order[1]
        sec_mask = km.labels_ == sec
        secondary_lab = np.array(
            [
                np.median(sample[sec_mask, 0]),
                km.cluster_centers_[sec, 0],
                km.cluster_centers_[sec, 1],
            ]
        )

    return HoldColor(
        lab=primary_lab,
        confidence=n_valid / n_pixels,
        n_pixels=n_pixels,
        n_valid=n_valid,
        secondary_lab=secondary_lab,
    )


def extract_all_colors(
    image_rgb: np.ndarray,
    masks: list[dict[str, Any]],
    config: ColorConfig | None = None,
) -> list[HoldColor]:
    """Extract LAB color for every mask. Returns list aligned with ``masks``."""
    return [extract_hold_color(image_rgb, m["segmentation"], config) for m in masks]
