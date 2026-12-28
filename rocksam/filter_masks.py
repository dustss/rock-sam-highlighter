"""Mask filtering utilities.

SAM's auto-mask generator returns many masks per image, including:
- background regions (wall panels, floor mats, ceiling)
- duplicates / nested variants of the same hold
- thin slivers along wall seams

We filter on simple geometric and SAM-confidence criteria. Background
color matching is handled separately in ``color.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class FilterConfig:
    min_area_frac: float = 0.0005   # >= 0.05% of image area
    max_area_frac: float = 0.05     # <= 5% of image area
    # short/long aspect ratio in [0, 1]; smaller value = more elongated.
    # 0.18 means we accept up to ~5.5:1 elongation (covers most holds).
    min_short_long_ratio: float = 0.15
    min_stability_score: float = 0.85
    min_predicted_iou: float = 0.85
    iou_dedup_threshold: float = 0.7  # if two masks overlap > this, keep larger


def _bbox_short_long_ratio(bbox_xywh: Sequence[float]) -> float:
    _, _, w, h = bbox_xywh
    if w <= 0 or h <= 0:
        return 0.0
    return min(w, h) / max(w, h)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union)


def filter_geometric(
    masks: list[dict[str, Any]],
    image_shape: tuple[int, int],
    config: FilterConfig | None = None,
) -> list[dict[str, Any]]:
    """Drop masks that fail geometric / confidence checks."""
    cfg = config or FilterConfig()
    H, W = image_shape[:2]
    img_area = H * W

    kept: list[dict[str, Any]] = []
    for m in masks:
        area = m.get("area", int(m["segmentation"].sum()))
        area_frac = area / img_area
        if area_frac < cfg.min_area_frac or area_frac > cfg.max_area_frac:
            continue

        ar = _bbox_short_long_ratio(m["bbox"])
        if ar < cfg.min_short_long_ratio:
            continue

        if m.get("stability_score", 1.0) < cfg.min_stability_score:
            continue
        if m.get("predicted_iou", 1.0) < cfg.min_predicted_iou:
            continue

        kept.append(m)
    return kept


def deduplicate(
    masks: list[dict[str, Any]],
    iou_threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Greedy NMS-style dedup: keep larger mask when two heavily overlap."""
    by_area = sorted(masks, key=lambda m: -m["area"])
    kept: list[dict[str, Any]] = []
    for m in by_area:
        seg = m["segmentation"]
        if any(_mask_iou(seg, k["segmentation"]) > iou_threshold for k in kept):
            continue
        kept.append(m)
    return kept


def filter_masks(
    masks: list[dict[str, Any]],
    image_shape: tuple[int, int],
    config: FilterConfig | None = None,
) -> list[dict[str, Any]]:
    """Run geometric filter + dedup."""
    cfg = config or FilterConfig()
    geo = filter_geometric(masks, image_shape, cfg)
    return deduplicate(geo, cfg.iou_dedup_threshold)
