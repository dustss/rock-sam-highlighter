"""Visualization helpers for notebook iteration."""
from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ImportError:  # pragma: no cover
    plt = None


def _random_colors(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.uniform(0.2, 1.0, size=(n, 3))


def overlay_masks(
    image_rgb: np.ndarray,
    masks: Sequence[dict[str, Any]],
    indices: Optional[Iterable[int]] = None,
    alpha: float = 0.55,
    color: Optional[tuple[float, float, float]] = None,
) -> np.ndarray:
    """Overlay a subset of masks on the image. Returns float HxWx3 in [0,1]."""
    img = image_rgb.astype(np.float32) / 255.0
    out = img.copy()

    sel = list(indices) if indices is not None else list(range(len(masks)))
    if not sel:
        return out

    palette = _random_colors(len(masks)) if color is None else None
    for i in sel:
        seg = masks[i]["segmentation"]
        c = np.array(color) if color is not None else palette[i]
        out[seg] = (1 - alpha) * out[seg] + alpha * c
    return np.clip(out, 0, 1)


def highlight_on_gray(
    image_rgb: np.ndarray,
    masks: Sequence[dict[str, Any]],
    indices: Optional[Iterable[int]] = None,
    darken: float = 0.45,
    desat: float = 1.0,
    feather_px: int = 2,
    glow_px: int = 3,
    glow_alpha: float = 0.34,
    glow_color: tuple[float, float, float] = (0.96, 0.98, 1.0),
    glow_luma_threshold: float = 0.24,
    white_shadow_px: int = 2,
    white_shadow_alpha: float = 0.28,
    white_shadow_color: tuple[float, float, float] = (0.06, 0.07, 0.09),
    white_luma_threshold: float = 0.78,
    local_dim_px: int = 14,
    local_dim_strength: float = 0.08,
    local_blur_px: int = 1,
    local_blur_strength: float = 0.08,
) -> np.ndarray:
    """Keep matched holds in original color; desaturate + darken everything else.

    Args:
        image_rgb: HxWx3 uint8.
        masks: list of mask dicts (each has ``segmentation`` HxW bool).
        indices: which masks to keep colored; ``None`` keeps all.
        darken: 0 = no darkening, 1 = black background.
        desat: 0 = keep original colors in background, 1 = full grayscale.
        feather_px: gaussian blur sigma applied to the mask alpha for soft edges.
        glow_px: small outer glow radius for dark selected holds.
        glow_alpha: blend strength of glow.
        glow_color: RGB glow color in [0, 1].
        glow_luma_threshold: only masks with mean luma <= this value get glow.
        white_shadow_px: small outer shadow radius for bright selected holds.
        white_shadow_alpha: blend strength of shadow.
        white_shadow_color: RGB shadow color in [0, 1].
        white_luma_threshold: only masks with mean luma >= this value get shadow.
        local_dim_px: radius of local edge-band suppression around selected area.
        local_dim_strength: darkening strength of local suppression.
        local_blur_px: blur sigma for local edge-band denoise.
        local_blur_strength: blend strength for local blur.

    Returns:
        HxWx3 float32 in [0, 1].
    """
    img = image_rgb.astype(np.float32) / 255.0
    luma = 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]
    gray3 = np.repeat(luma[..., None], 3, axis=-1)
    bg = (1.0 - desat) * img + desat * gray3
    bg = bg * (1.0 - darken)

    sel = list(indices) if indices is not None else list(range(len(masks)))
    if not sel:
        return np.clip(bg, 0, 1)

    union = np.zeros(image_rgb.shape[:2], dtype=bool)
    for i in sel:
        union |= masks[i]["segmentation"]

    alpha = union.astype(np.float32)
    if feather_px and feather_px > 0:
        try:
            import cv2  # type: ignore
            k = max(3, int(feather_px) * 2 + 1)
            alpha = cv2.GaussianBlur(alpha, (k, k), float(feather_px))
        except ImportError:
            pass
    alpha = alpha[..., None]
    out = alpha * img + (1.0 - alpha) * bg

    # Lift selected target while suppressing nearby background noise.
    if sel:
        try:
            import cv2  # type: ignore

            dark_union = np.zeros(image_rgb.shape[:2], dtype=bool)
            bright_union = np.zeros(image_rgb.shape[:2], dtype=bool)
            for i in sel:
                seg = masks[i]["segmentation"].astype(bool)
                if not np.any(seg):
                    continue
                mean_luma = float(luma[seg].mean())
                if mean_luma <= glow_luma_threshold:
                    dark_union |= seg
                elif mean_luma >= white_luma_threshold:
                    bright_union |= seg

            # Subtle glow for dark selected holds only.
            if glow_px > 0 and np.any(dark_union):
                k = max(3, int(glow_px) * 2 + 1)
                kernel = np.ones((k, k), dtype=np.uint8)
                dilated = cv2.dilate(dark_union.astype(np.uint8), kernel, iterations=1) > 0
                ring = np.logical_and(dilated, np.logical_not(dark_union)).astype(np.float32)
                glow = cv2.GaussianBlur(ring, (k, k), max(0.8, float(glow_px) * 0.6))
                if float(glow.max()) > 1e-6:
                    glow = glow / float(glow.max())
                    glow[dark_union] = 0.0
                    g = (np.clip(glow, 0.0, 1.0) * float(glow_alpha))[..., None]
                    c = np.array(glow_color, dtype=np.float32).reshape(1, 1, 3)
                    out = out + g * (c - out)

            # Subtle shadow for bright (white-like) selected holds only.
            if white_shadow_px > 0 and np.any(bright_union):
                k = max(3, int(white_shadow_px) * 2 + 1)
                kernel = np.ones((k, k), dtype=np.uint8)
                dilated = cv2.dilate(bright_union.astype(np.uint8), kernel, iterations=1) > 0
                ring = np.logical_and(dilated, np.logical_not(bright_union)).astype(np.float32)
                sh = cv2.GaussianBlur(ring, (k, k), max(0.8, float(white_shadow_px) * 0.6))
                if float(sh.max()) > 1e-6:
                    sh = sh / float(sh.max())
                    sh[bright_union] = 0.0
                    s = (np.clip(sh, 0.0, 1.0) * float(white_shadow_alpha))[..., None]
                    c = np.array(white_shadow_color, dtype=np.float32).reshape(1, 1, 3)
                    out = out + s * (c - out)

            # Local dim + slight blur around dark/white targets only,
            # keeping other colors unchanged.
            if (local_dim_px > 0 and local_dim_strength > 0) or (
                local_blur_px > 0 and local_blur_strength > 0
            ):
                focus_union = np.logical_or(dark_union, bright_union)
                if not np.any(focus_union):
                    return np.clip(out, 0, 1)
                k = max(3, int(local_dim_px) * 2 + 1)
                kernel = np.ones((k, k), dtype=np.uint8)
                outer = cv2.dilate(focus_union.astype(np.uint8), kernel, iterations=1) > 0
                ring = np.logical_and(outer, np.logical_not(focus_union)).astype(np.float32)
                ring_map = cv2.GaussianBlur(ring, (0, 0), max(0.8, float(local_dim_px) * 0.45))
                if float(ring_map.max()) > 1e-6:
                    ring_map = ring_map / float(ring_map.max())
                ring_map[focus_union] = 0.0

                if local_dim_px > 0 and local_dim_strength > 0:
                    dim = (ring_map * float(local_dim_strength))[..., None]
                    out = out * (1.0 - dim)

                if local_blur_px > 0 and local_blur_strength > 0:
                    blurred = cv2.GaussianBlur(out, (0, 0), max(0.8, float(local_blur_px)))
                    bm = (ring_map * float(local_blur_strength))[..., None]
                    out = (1.0 - bm) * out + bm * blurred
        except ImportError:
            pass

    return np.clip(out, 0, 1)


def show_masks(
    image_rgb: np.ndarray,
    masks: Sequence[dict[str, Any]],
    indices: Optional[Iterable[int]] = None,
    title: str = "",
    figsize: tuple[int, int] = (12, 8),
    color: Optional[tuple[float, float, float]] = None,
    show_bbox: bool = False,
):
    if plt is None:
        raise ImportError("matplotlib is required for show_masks")

    overlay = overlay_masks(image_rgb, masks, indices, color=color)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(overlay)
    ax.set_title(title)
    ax.axis("off")

    if show_bbox and indices is not None:
        for i in indices:
            x, y, w, h = masks[i]["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="white", lw=1.5))
    return fig, ax


def lab_swatch_grid(holds, max_cols: int = 12, swatch_px: int = 40):
    """Render a grid of LAB swatches (converted back to RGB) for inspection."""
    from skimage.color import lab2rgb

    n = len(holds)
    if n == 0:
        return np.zeros((swatch_px, swatch_px, 3))
    cols = min(n, max_cols)
    rows = (n + cols - 1) // cols
    grid = np.ones((rows * swatch_px, cols * swatch_px, 3))
    for i, h in enumerate(holds):
        r, c = divmod(i, cols)
        rgb = lab2rgb(h.lab.reshape(1, 1, 3)).reshape(3)
        rgb = np.clip(rgb, 0, 1)
        grid[
            r * swatch_px : (r + 1) * swatch_px,
            c * swatch_px : (c + 1) * swatch_px,
        ] = rgb
    return grid
