"""CLIP zero-shot 「是否为岩壁」评分器（线程安全单例）。

只用于 `/api/v1/vision/climbing-wall-score` 端点；与既有 SAM
Interactive Segmenter 完全解耦。模型在首次调用时懒加载（典型 5–15 秒），
之后常驻进程；text features 启动时一并 encode + 缓存。

设计取舍：
- 用 open_clip ViT-B/32（约 350MB），CPU 单张 ~250ms，与 SAM 的内存压力
  叠加后总占用约 1.2GB，e2-standard-2 4GB 还有充足余量。
- 阈值 / prompts 写死在代码里，迭代时改源码 + 发版即可；不暴露成
  环境变量，避免线上误调到全放行。
- 失败兜底：模型加载失败时 `score()` 抛 RuntimeError，路由层捕获后
  返回 500 + `model_load_failed`，由消费方按熔断 + warn 模式处理。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger("rocksam.vision_clip")


# 正例：覆盖室内抱石、运动攀岩、岩点、户外岩壁四类典型场景。
_POS_PROMPTS = (
    "a photo of an indoor climbing wall with colorful holds",
    "a photo of a bouldering route in a climbing gym",
    "a photo of climbing holds bolted on a vertical wall",
    "a photo of an outdoor rock climbing route on natural rock",
)

# 反例：人脸自拍、截图、表情包、食物、空房间——把"明显不是岩壁"的
# 高频干扰显式列出，让 softmax 有合理的对比项。
_NEG_PROMPTS = (
    "a selfie portrait of a person",
    "a screenshot of a chat or webpage with text",
    "a meme image with overlaid text",
    "a photo of food on a plate",
    "an indoor room without any climbing wall",
    "a landscape photo without any climbing wall",
)

# softmax 后正例累加 ≥ 此值视为 "approved"；< 此值由消费方决定 "pending"。
# 两侧均依赖此默认值，调阈值需要双边对齐。
_DEFAULT_THRESHOLD = 0.55

# OpenCLIP 模型与预训练权重；官方 laion2b 版本对自然图像泛化最稳。
_MODEL_NAME = os.getenv("ROCKSAM_VISION_MODEL_NAME", "ViT-B-32")
_MODEL_PRETRAINED = os.getenv(
    "ROCKSAM_VISION_PRETRAINED", "laion2b_s34b_b79k"
)
_MODEL_VERSION = f"open_clip_{_MODEL_NAME}_{_MODEL_PRETRAINED}".lower()


@dataclass(frozen=True)
class ScoreResult:
    score: float
    model_version: str
    elapsed_ms: int
    is_climbing_wall: bool
    threshold_hint: float


class ClimbingWallClassifier:
    """单例。第一次 `score()` 时懒加载模型；其后线程安全可复用。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error: Optional[str] = None
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._text_features = None  # torch.Tensor, shape [n_prompts, dim]
        self._device = "cpu"

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------
    @property
    def model_version(self) -> str:
        return _MODEL_VERSION

    @property
    def threshold(self) -> float:
        return _DEFAULT_THRESHOLD

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def warm(self) -> None:
        """主动预热：用 1×1 灰图触发模型 + tokenizer 加载，避免首请求等数秒。"""
        try:
            self._ensure_loaded()
            dummy = Image.new("RGB", (16, 16), color=(128, 128, 128))
            self._score_pil(dummy)
        except Exception as exc:  # noqa: BLE001
            log.warning("vision_clip warm failed: %r", exc)

    def score(self, image_bytes: bytes) -> ScoreResult:
        """对一张图返回 0–1 分；失败抛 RuntimeError。

        消费方传 720px JPEG ~150KB 即可，无需在调用方再缩放。
        """
        t0 = time.monotonic()
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
            score = self._score_pil(img)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return ScoreResult(
            score=float(score),
            model_version=_MODEL_VERSION,
            elapsed_ms=elapsed_ms,
            is_climbing_wall=score >= _DEFAULT_THRESHOLD,
            threshold_hint=_DEFAULT_THRESHOLD,
        )

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            try:
                self._load_locked()
                self._loaded = True
                self._load_error = None
            except Exception as exc:  # noqa: BLE001
                self._load_error = repr(exc)
                log.exception("vision_clip load failed")
                raise RuntimeError(f"clip load failed: {exc!r}") from exc

    def _load_locked(self) -> None:
        # 延迟 import：避免没启用视觉端点的部署也因为 import 失败而崩。
        import open_clip
        import torch

        # 选设备：MPS（Apple Silicon）→ CUDA → CPU；线上 e2-standard-2 走 CPU。
        if torch.cuda.is_available():
            self._device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"

        log.info(
            "vision_clip loading model=%s pretrained=%s device=%s",
            _MODEL_NAME,
            _MODEL_PRETRAINED,
            self._device,
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            _MODEL_NAME,
            pretrained=_MODEL_PRETRAINED,
        )
        model.eval()
        model.to(self._device)
        tokenizer = open_clip.get_tokenizer(_MODEL_NAME)

        prompts = list(_POS_PROMPTS) + list(_NEG_PROMPTS)
        with torch.no_grad():
            tokens = tokenizer(prompts).to(self._device)
            text_features = model.encode_text(tokens)
            text_features = text_features / text_features.norm(
                dim=-1, keepdim=True
            )

        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._text_features = text_features
        log.info("vision_clip loaded model=%s", _MODEL_VERSION)

    def _score_pil(self, img: Image.Image) -> float:
        self._ensure_loaded()
        import torch

        if img.mode != "RGB":
            img = img.convert("RGB")
        tensor = self._preprocess(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            image_features = self._model.encode_image(tensor)
            image_features = image_features / image_features.norm(
                dim=-1, keepdim=True
            )
            # cos sim → 100x → softmax；100x 是 OpenAI CLIP 的惯用 logit scale，
            # 使 softmax 区分度不被压平。
            logits = (100.0 * image_features @ self._text_features.T).softmax(
                dim=-1
            )

        probs = logits.cpu().numpy().reshape(-1)
        n_pos = len(_POS_PROMPTS)
        score = float(np.sum(probs[:n_pos]))
        # 数值稳定性：clip 到 [0,1]，浮点累加偶尔会冒到 1.0+1e-7 之类。
        if score < 0.0:
            score = 0.0
        elif score > 1.0:
            score = 1.0
        return score


# 进程内单例。导入时不加载模型；服务端在 startup 钩子里调用 .warm() 异步预热。
classifier = ClimbingWallClassifier()


__all__ = ["ClimbingWallClassifier", "ScoreResult", "classifier"]
