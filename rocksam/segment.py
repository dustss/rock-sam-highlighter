"""SAM segmentation wrapper with on-disk caching.

We use ``segment_anything`` (Meta) and the ``SamAutomaticMaskGenerator``
to enumerate all candidate masks in a wall photo. SAM is by far the
slowest step, so results are cached to disk per image hash to make
notebook iteration fast.
"""
from __future__ import annotations

import hashlib
import pickle
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np


SAM_CHECKPOINTS = {
    "vit_t": "mobile_sam.pt",
    "vit_h": "sam_vit_h_4b8939.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_b": "sam_vit_b_01ec64.pth",
}

SAM_CHECKPOINT_URLS = {
    "vit_t": "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
    "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
    "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
    "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
}


def _is_mobile_sam(model_type: str) -> bool:
    return model_type == "vit_t"


@dataclass
class SamConfig:
    """Configuration for the SAM auto-mask generator.

    Defaults are tuned for climbing wall photos: a denser point grid
    (more recall on small holds) and slightly relaxed score thresholds.
    """

    model_type: str = "vit_h"
    checkpoint_dir: Path = field(default_factory=lambda: Path("models"))
    device: Optional[str] = None  # auto-detect when None: cuda > mps > cpu

    # Auto-mask generator parameters
    points_per_side: int = 48
    pred_iou_thresh: float = 0.86
    stability_score_thresh: float = 0.88
    crop_n_layers: int = 0
    min_mask_region_area: int = 100  # post-processing: drop tiny disconnected regions

    cache_dir: Path = field(default_factory=lambda: Path("outputs/masks_cache"))


def _auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


_MPS_PATCH_APPLIED = False


def _apply_mps_float32_patch() -> None:
    """Patch ``ResizeLongestSide.apply_coords/apply_boxes`` to return float32.

    MPS (Apple Silicon) does not support float64 tensors. ``segment_anything``
    upcasts coords to float64 inside ``apply_coords``, which crashes when the
    result is moved to MPS. Casting back to float32 is numerically harmless
    and is the standard workaround.
    """
    global _MPS_PATCH_APPLIED
    if _MPS_PATCH_APPLIED:
        return

    import numpy as np

    target_classes: list = []
    try:
        from segment_anything.utils.transforms import (
            ResizeLongestSide as _ResizeLongestSideSam,
        )
        target_classes.append(_ResizeLongestSideSam)
    except ImportError:
        pass
    try:
        from mobile_sam.utils.transforms import (
            ResizeLongestSide as _ResizeLongestSideMobile,
        )
        target_classes.append(_ResizeLongestSideMobile)
    except ImportError:
        pass

    for cls in target_classes:
        _orig_coords = cls.apply_coords
        _orig_boxes = cls.apply_boxes

        def _patched_coords(self, coords, original_size, _orig=_orig_coords):
            out = _orig(self, coords, original_size)
            if isinstance(out, np.ndarray) and out.dtype == np.float64:
                return out.astype(np.float32)
            return out

        def _patched_boxes(self, boxes, original_size, _orig=_orig_boxes):
            out = _orig(self, boxes, original_size)
            if isinstance(out, np.ndarray) and out.dtype == np.float64:
                return out.astype(np.float32)
            return out

        cls.apply_coords = _patched_coords
        cls.apply_boxes = _patched_boxes

    _MPS_PATCH_APPLIED = True


def _image_hash(image: np.ndarray, extra: str = "") -> str:
    h = hashlib.sha1()
    h.update(image.tobytes())
    h.update(str(image.shape).encode())
    h.update(extra.encode())
    return h.hexdigest()[:16]


def _sam_cache_signature(cfg: SamConfig) -> str:
    """Serialize SAM parameters that affect generated masks."""
    return (
        f"model={cfg.model_type}|pps={cfg.points_per_side}|"
        f"pred_iou={cfg.pred_iou_thresh}|stab={cfg.stability_score_thresh}|"
        f"crop={cfg.crop_n_layers}|min_region={cfg.min_mask_region_area}"
    )


def _cache_key_from_image(
    image_rgb: np.ndarray,
    cfg: SamConfig,
    user_cache_key: Optional[str],
) -> str:
    """Build a cache key from content+config, preserving user key as prefix."""
    content_sig = _image_hash(image_rgb, extra=_sam_cache_signature(cfg))
    if user_cache_key:
        return f"{user_cache_key}_{content_sig}"
    return content_sig


def _cache_matches_image_shape(
    cached_masks: Any,
    expected_shape: tuple[int, int],
) -> bool:
    """Best-effort guard against stale/corrupt cache entries."""
    if not isinstance(cached_masks, list):
        return False
    if len(cached_masks) == 0:
        return True
    first = cached_masks[0]
    if not isinstance(first, dict):
        return False
    seg = first.get("segmentation")
    if not isinstance(seg, np.ndarray):
        return False
    return tuple(seg.shape) == tuple(expected_shape)


def _load_sam_model(cfg: SamConfig, device: str):
    """Load SAM backbone from checkpoint and move to target device."""
    if _is_mobile_sam(cfg.model_type):
        from mobile_sam import sam_model_registry
    else:
        from segment_anything import sam_model_registry

    ckpt_name = SAM_CHECKPOINTS[cfg.model_type]
    ckpt_path = cfg.checkpoint_dir / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"SAM checkpoint not found at {ckpt_path}. Download with:\n"
            f"  mkdir -p {cfg.checkpoint_dir}\n"
            f"  curl -L {SAM_CHECKPOINT_URLS[cfg.model_type]} -o {ckpt_path}"
        )

    sam = sam_model_registry[cfg.model_type](checkpoint=str(ckpt_path))
    sam.to(device=device)
    return sam


def _resolve_predictor_cls(model_type: str):
    if _is_mobile_sam(model_type):
        from mobile_sam import SamPredictor
    else:
        from segment_anything import SamPredictor
    return SamPredictor


class SamSegmenter:
    """Lazy-loading SAM auto-mask wrapper.

    Example
    -------
    >>> seg = SamSegmenter(SamConfig())
    >>> masks = seg.generate(image_rgb)  # list of dicts
    """

    def __init__(self, config: Optional[SamConfig] = None):
        self.config = config or SamConfig()
        self._mask_generator = None
        self._device = self.config.device or _auto_device()

    @property
    def device(self) -> str:
        return self._device

    def _load(self) -> None:
        if self._mask_generator is not None:
            return

        if self._device == "mps":
            _apply_mps_float32_patch()

        from segment_anything import SamAutomaticMaskGenerator

        sam = _load_sam_model(self.config, self._device)

        self._mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=self.config.points_per_side,
            pred_iou_thresh=self.config.pred_iou_thresh,
            stability_score_thresh=self.config.stability_score_thresh,
            crop_n_layers=self.config.crop_n_layers,
            min_mask_region_area=self.config.min_mask_region_area,
        )

    def generate(
        self,
        image_rgb: np.ndarray,
        cache_key: Optional[str] = None,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Run SAM auto-mask, with optional disk caching.

        Parameters
        ----------
        image_rgb : np.ndarray
            HxWx3 RGB image (uint8).
        cache_key : str, optional
            Key used for the cache file. If None, hashed from image content
            and config.
        use_cache : bool
            If True (default), reuse on-disk results when available.

        Returns
        -------
        list of dict
            Native SAM mask dicts. Each contains at least:
            ``segmentation`` (bool HxW), ``area``, ``bbox``,
            ``predicted_iou``, ``stability_score``.
        """
        cfg = self.config
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = _cache_key_from_image(image_rgb, cfg, cache_key)
        cache_path = cfg.cache_dir / f"{cache_key}.pkl"

        if use_cache and cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    cached_masks = pickle.load(f)
                if _cache_matches_image_shape(cached_masks, image_rgb.shape[:2]):
                    return cached_masks
            except Exception:
                # Corrupt cache should not block pipeline; we will recompute.
                pass

        self._load()
        masks = self._mask_generator.generate(image_rgb)

        with open(cache_path, "wb") as f:
            pickle.dump(masks, f)

        return masks


class SamInteractiveSegmenter:
    """Single-point interactive segmentation using ``SamPredictor``.

    This segmenter is designed for real-time UX:
    user clicks one point, we return one highlighted object mask.
    """

    def __init__(
        self,
        config: Optional[SamConfig] = None,
        min_area_px: int = 120,
        max_area_frac: float = 0.22,
        max_cached_predictors: int = 3,
    ):
        self.config = config or SamConfig()
        self.min_area_px = int(min_area_px)
        self.max_area_frac = float(max_area_frac)
        self.max_cached_predictors = max(1, int(max_cached_predictors))

        self._sam_model = None
        self._predictor_cls = None
        self._predictors: OrderedDict[str, Any] = OrderedDict()
        self._device = self.config.device or _auto_device()
        self._active_image_key: Optional[str] = None

    @property
    def device(self) -> str:
        return self._device

    def warm_model(self) -> None:
        """Eager-load SAM weights to hide first-request latency."""
        self._load()

    def _load(self) -> None:
        if self._sam_model is not None:
            return

        if self._device == "mps":
            _apply_mps_float32_patch()

        self._sam_model = _load_sam_model(self.config, self._device)
        self._predictor_cls = _resolve_predictor_cls(self.config.model_type)

    def _ensure_image(self, image_rgb: np.ndarray, image_key: str):
        self._load()
        predictor = self._predictors.get(image_key)
        if predictor is not None:
            self._predictors.move_to_end(image_key)
            self._active_image_key = image_key
            return predictor

        predictor = self._predictor_cls(self._sam_model)
        predictor.set_image(image_rgb)
        self._predictors[image_key] = predictor
        while len(self._predictors) > self.max_cached_predictors:
            self._predictors.popitem(last=False)
        self._active_image_key = image_key
        return predictor

    def warm_image(self, image_rgb: np.ndarray, image_key: str) -> None:
        """Pre-compute image embedding for faster first click."""
        self._ensure_image(image_rgb, image_key)

    def _pick_mask(
        self,
        masks: np.ndarray,
        scores: np.ndarray,
        image_hw: tuple[int, int],
    ) -> tuple[np.ndarray, float]:
        """Pick one best candidate from SAM's 3 click proposals."""
        h, w = image_hw
        image_area = float(h * w)

        best_i = int(np.argmax(scores))
        best_adj = -1e9

        for i in range(masks.shape[0]):
            seg = masks[i]
            area = float(seg.sum())
            area_frac = area / image_area if image_area > 0 else 1.0
            if area < self.min_area_px or area_frac > self.max_area_frac:
                continue

            # Prefer high SAM score while slightly penalizing oversized masks.
            adj = float(scores[i]) - 0.18 * area_frac
            if adj > best_adj:
                best_adj = adj
                best_i = i

        return masks[best_i].astype(bool), float(scores[best_i])

    def predict_from_point(
        self,
        image_rgb: np.ndarray,
        point_xy: tuple[int, int],
        image_key: str,
    ) -> dict[str, Any]:
        """Predict a single mask from one positive point click."""
        x, y = int(point_xy[0]), int(point_xy[1])
        h, w = image_rgb.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            raise ValueError(f"point {(x, y)} outside image bounds {(w, h)}")

        predictor = self._ensure_image(image_rgb, image_key=image_key)
        points = np.array([[x, y]], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)
        masks, scores, _ = predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True,
            return_logits=False,
        )

        mask, score = self._pick_mask(masks, scores, image_rgb.shape[:2])
        area = int(mask.sum())
        area_frac = float(area) / float(h * w)
        accepted = area >= self.min_area_px and area_frac <= self.max_area_frac

        return {
            "mask": mask,
            "score": float(score),
            "area": area,
            "area_fraction": area_frac,
            "accepted": bool(accepted),
        }
