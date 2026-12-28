"""End-to-end PoC pipeline orchestrating segmentation, filtering,
color extraction, and matching.

Typical use:

    pipe = RockSamPipeline()
    state = pipe.prepare(image_rgb, image_id="img01.jpg")
    result = pipe.click(state, point_xy=(640, 480))

``state`` caches expensive per-image computations so repeated clicks
on the same image are instant.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .color import ColorConfig, HoldColor, extract_all_colors
from .filter_masks import FilterConfig, filter_masks
from .match import (
    ClusterConfig,
    MatchConfig,
    cluster_by_color,
    find_mask_at_point,
    match_by_delta_e,
)
from .segment import SamConfig, SamSegmenter


@dataclass
class PipelineConfig:
    sam: SamConfig = field(default_factory=SamConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    match: MatchConfig = field(default_factory=MatchConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)


@dataclass
class ImageState:
    """Per-image cached artifacts."""

    image_rgb: np.ndarray
    image_id: str
    raw_masks: list[dict[str, Any]]
    filtered_masks: list[dict[str, Any]]
    hold_colors: list[HoldColor]
    cluster_labels: Optional[np.ndarray] = None


@dataclass
class ClickResult:
    clicked_index: Optional[int]
    matched_indices: list[int]                    # threshold-based matches
    matched_distances: list[float]
    cluster_indices: list[int]                    # cluster-based matches (alternative)
    cluster_id: Optional[int]


class RockSamPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.segmenter = SamSegmenter(self.config.sam)

    def prepare(
        self,
        image_rgb: np.ndarray,
        image_id: str = "image",
        use_cache: bool = True,
    ) -> ImageState:
        """Run SAM, filter, and per-mask color extraction.

        Heavy step. Cached on disk by image hash via ``SamSegmenter``.
        """
        # Always let SamSegmenter derive cache identity from image content
        # (+ SAM config signature). This avoids stale-cache reuse when a
        # filename stays the same but the image content changes.
        raw_masks = self.segmenter.generate(image_rgb, use_cache=use_cache)
        filtered = filter_masks(raw_masks, image_rgb.shape[:2], self.config.filter)
        colors = extract_all_colors(image_rgb, filtered, self.config.color)

        try:
            cluster_labels = cluster_by_color(colors, self.config.cluster)
        except Exception:
            cluster_labels = None

        return ImageState(
            image_rgb=image_rgb,
            image_id=image_id,
            raw_masks=raw_masks,
            filtered_masks=filtered,
            hold_colors=colors,
            cluster_labels=cluster_labels,
        )

    def click(self, state: ImageState, point_xy: tuple[int, int]) -> ClickResult:
        """Return holds that match the clicked one's color."""
        idx = find_mask_at_point(state.filtered_masks, point_xy)
        if idx is None:
            return ClickResult(
                clicked_index=None,
                matched_indices=[],
                matched_distances=[],
                cluster_indices=[],
                cluster_id=None,
            )

        ref = state.hold_colors[idx]
        matches = match_by_delta_e(ref, state.hold_colors, self.config.match)
        matched_indices = [i for i, _ in matches]
        matched_distances = [d for _, d in matches]

        cluster_indices: list[int] = []
        cluster_id: Optional[int] = None
        if state.cluster_labels is not None:
            cid = int(state.cluster_labels[idx])
            cluster_id = cid
            if cid != -1:
                cluster_indices = [
                    int(i) for i, l in enumerate(state.cluster_labels) if int(l) == cid
                ]

        return ClickResult(
            clicked_index=idx,
            matched_indices=matched_indices,
            matched_distances=matched_distances,
            cluster_indices=cluster_indices,
            cluster_id=cluster_id,
        )
