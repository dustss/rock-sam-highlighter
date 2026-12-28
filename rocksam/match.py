"""Color-based hold matching.

Two strategies are exposed:

1. ``match_by_delta_e``: pick a reference hold (clicked by the user)
   and return all holds whose LAB distance is below a threshold.
2. ``cluster_by_color``: DBSCAN on all hold colors; the user click
   then resolves to the cluster containing that hold.

Empirically, the cluster-based strategy is more robust on photos
where colors form clean groups (typical bouldering routes), while
threshold matching is more flexible during early debugging.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from skimage.color import deltaE_ciede2000

from .color import HoldColor


@dataclass
class MatchConfig:
    delta_e_threshold: float = 14.0
    use_secondary: bool = True       # match if either primary or secondary is close
    confidence_floor: float = 0.15   # ignore holds with very few valid pixels


@dataclass
class ClusterConfig:
    eps: float = 10.0     # DBSCAN eps in LAB space
    min_samples: int = 2  # min holds to form a cluster
    metric: str = "ciede2000"


def _delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    return float(deltaE_ciede2000(lab_a.reshape(1, 1, 3), lab_b.reshape(1, 1, 3))[0, 0])


def hold_distance(a: HoldColor, b: HoldColor, use_secondary: bool = True) -> float:
    """Return the smaller of (primary-primary, primary-secondary, secondary-primary)."""
    d = _delta_e(a.lab, b.lab)
    if not use_secondary:
        return d
    if a.secondary_lab is not None:
        d = min(d, _delta_e(a.secondary_lab, b.lab))
    if b.secondary_lab is not None:
        d = min(d, _delta_e(a.lab, b.secondary_lab))
    return d


def match_by_delta_e(
    reference: HoldColor,
    candidates: Sequence[HoldColor],
    config: MatchConfig | None = None,
) -> list[tuple[int, float]]:
    """Return list of ``(index, delta_e)`` for candidates within threshold.

    The reference hold itself, if present in ``candidates``, is included
    (delta_e ~0) so the caller can detect the click target as a match.
    """
    cfg = config or MatchConfig()
    out: list[tuple[int, float]] = []
    for i, c in enumerate(candidates):
        if c.confidence < cfg.confidence_floor:
            continue
        d = hold_distance(reference, c, cfg.use_secondary)
        if d <= cfg.delta_e_threshold:
            out.append((i, d))
    out.sort(key=lambda t: t[1])
    return out


def _pairwise_delta_e(labs: np.ndarray) -> np.ndarray:
    """Pairwise CIEDE2000 distance matrix for ``labs`` of shape (N, 3)."""
    n = labs.shape[0]
    D = np.zeros((n, n), dtype=np.float32)
    if n == 0:
        return D
    a = labs.reshape(n, 1, 3).repeat(n, axis=1)
    b = labs.reshape(1, n, 3).repeat(n, axis=0)
    D = deltaE_ciede2000(a, b).astype(np.float32)
    return D


def cluster_by_color(
    holds: Sequence[HoldColor],
    config: ClusterConfig | None = None,
) -> np.ndarray:
    """Cluster holds by LAB color using DBSCAN with CIEDE2000 distance.

    Returns
    -------
    labels : np.ndarray of shape (len(holds),)
        Cluster id per hold; ``-1`` is DBSCAN's "noise" label.
    """
    cfg = config or ClusterConfig()
    from sklearn.cluster import DBSCAN

    if len(holds) == 0:
        return np.zeros((0,), dtype=int)

    labs = np.stack([h.lab for h in holds], axis=0)
    D = _pairwise_delta_e(labs)
    db = DBSCAN(eps=cfg.eps, min_samples=cfg.min_samples, metric="precomputed")
    return db.fit_predict(D)


def find_mask_at_point(
    masks: list[dict],
    point_xy: tuple[int, int],
) -> Optional[int]:
    """Return the index of the mask containing ``point_xy``, preferring
    the smallest mask in case of overlap (more specific = the actual hold,
    not a containing volume)."""
    x, y = point_xy
    candidates: list[tuple[int, int]] = []  # (area, idx)
    for i, m in enumerate(masks):
        seg = m["segmentation"]
        if 0 <= y < seg.shape[0] and 0 <= x < seg.shape[1] and bool(seg[y, x]):
            candidates.append((m.get("area", int(seg.sum())), i))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]
