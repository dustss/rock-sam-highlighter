"""FastAPI web app for interactive single-hold segmentation.

Run from the repo root:

    uvicorn app.server:app --reload --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000 in your browser.
"""
from __future__ import annotations

import io
import ipaddress
import json
import os
import re
import secrets
import sys
import threading
import traceback
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

import bcrypt
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from PIL import Image, ImageOps
from pydantic import BaseModel

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rocksam.io import list_images, load_image_rgb  # noqa: E402
from rocksam.segment import SAM_CHECKPOINTS, SamConfig, SamInteractiveSegmenter  # noqa: E402
from rocksam.vision_clip import classifier as _vision_clip  # noqa: E402


IMAGES_DIR = REPO / "data" / "images"
STATIC_DIR = Path(__file__).parent / "static"
DEMO_DIR = Path(os.getenv("ROCKSAM_REFERENCE_DEMO_DIR", str(IMAGES_DIR)))
# Build-time pre-generated WebP copies of demo images. See
# scripts/build_demo_images.py. Served zero-copy via FileResponse so the
# tutorial loop avoids per-request PIL/PNG re-encoding.
DERIVED_DEMO_DIR = Path(
    os.getenv("ROCKSAM_DERIVED_DEMO_DIR", str(DEMO_DIR / "derived"))
)
_ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_DEMO_MEDIA_TYPES = {
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
}
DEMO_CACHE_CONTROL = "public, max-age=2592000, immutable"
INDEX_CACHE_CONTROL = "public, max-age=300, must-revalidate"
# 默认长边像素：过低会导致高亮预览与裁剪主图发糊（常见手机墙图远大于 960）；
# 过高会线性增加 SAM 内存与单次推理耗时。Docker Compose 里也覆写默认值以与本地一致。
MAX_SIDE = int(os.getenv("ROCKSAM_MAX_SIDE", "1536"))
PRELOAD_MODEL = os.getenv("ROCKSAM_PRELOAD_MODEL", "1").strip() != "0"
CLICK_PREPARE_WAIT_MS = max(0, int(os.getenv("ROCKSAM_CLICK_PREPARE_WAIT_MS", "6000")))
UPLOAD_RATE_LIMIT_SEC = 10.0
UPLOAD_IMAGE_TTL_SEC = max(0, int(os.getenv("ROCKSAM_UPLOAD_IMAGE_TTL_SEC", str(6 * 60 * 60))))
MASK_CACHE_TTL_SEC = max(0, int(os.getenv("ROCKSAM_MASK_CACHE_TTL_SEC", str(24 * 60 * 60))))
CLEANUP_INTERVAL_SEC = max(60, int(os.getenv("ROCKSAM_CLEANUP_INTERVAL_SEC", "1800")))
MAX_CACHED_IMAGES = max(1, int(os.getenv("ROCKSAM_MAX_CACHED_IMAGES", "3")))
# 视觉评分接口 /api/v1/vision/climbing-wall-score
# - 默认 1 = 启动时后台预热模型；置 0 可跳过（首请求会等 5–15s 加载）
# - MAX_BYTES：单图上限 ≤4MB；消费方应传 720px JPEG 缩略图，正常 ~150KB
VISION_PRELOAD = os.getenv("ROCKSAM_VISION_PRELOAD", "1").strip() != "0"
VISION_MAX_BYTES = max(
    256 * 1024, int(os.getenv("ROCKSAM_VISION_MAX_BYTES", str(4 * 1024 * 1024)))
)
VISION_RATE_LIMIT_SEC = max(0.0, float(os.getenv("ROCKSAM_VISION_RATE_LIMIT_SEC", "0.5")))
# Comma-separated origins, or "*" for any origin (credentials disabled). Empty = no CORS middleware.
ROCKSAM_CORS_ORIGINS = (os.getenv("ROCKSAM_CORS_ORIGINS") or "").strip()
# 设为 0/false/off：关闭首页与 /static、浏览器演示用旧版 /api/*，仅保留 /api/health、/api/v1/*、管理端。
_ROCKSAM_PUBLIC_UI_RAW = (os.getenv("ROCKSAM_PUBLIC_UI") or "1").strip().lower()
ROCKSAM_PUBLIC_UI = _ROCKSAM_PUBLIC_UI_RAW not in {"0", "false", "no", "off"}
# Legacy single key; 仅当 data/partner_registry.json 不存在时并入内存（见下方加载逻辑）。
_ROCKSAM_API_KEY_LEGACY = (os.getenv("ROCKSAM_API_KEY") or "").strip()
_PARTNER_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
PARTNER_REGISTRY_PATH = REPO / "data" / "partner_registry.json"
ADMIN_AUTH_PATH = REPO / "data" / "admin_auth.json"
ADMIN_SESSION_COOKIE = "rocksam_admin"
ADMIN_SESSION_TTL_SEC = int(os.getenv("ROCKSAM_ADMIN_SESSION_TTL_SEC", str(7 * 24 * 3600)))
ADMIN_LOGIN_WINDOW_SEC = int(os.getenv("ROCKSAM_ADMIN_LOGIN_WINDOW_SEC", "900"))
ADMIN_LOGIN_MAX_ATTEMPTS = int(os.getenv("ROCKSAM_ADMIN_LOGIN_MAX_ATTEMPTS", "12"))
ADMIN_SESSION_SECRET_PATH = REPO / "data" / ".admin_session_secret"
ADMIN_USERNAME = "admin"
_DEMO_IMAGE_RE = re.compile(
    r"^demo\d+_(?:before|after)(?:_process)?(?:_[^.]+)?\.(?:jpe?g|png|webp|bmp)$",
    re.IGNORECASE,
)

_registry_lock = threading.RLock()
_partner_records: list[dict[str, Any]] = []
PARTNER_BY_SECRET: dict[str, dict[str, Any]] = {}

_admin_login_limit_lock = threading.Lock()
_admin_login_fail_times: dict[str, list[float]] = {}
_admin_signer_lock = threading.Lock()
_admin_cookie_signer: URLSafeTimedSerializer | None = None


def _parse_partner_dict(item: Any, index: int | str) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise RuntimeError(f"partner registry item [{index}] must be a JSON object")
    key = str(item.get("key") or "").strip()
    partner_id = str(item.get("partner_id") or "").strip().lower()
    name = str(item.get("name") or "").strip()
    if not key:
        raise RuntimeError(f"partner registry item [{index}].key is required")
    if not partner_id or not _PARTNER_ID_RE.match(partner_id):
        raise RuntimeError(
            f"partner registry item [{index}].partner_id must be a lowercase slug [a-z0-9-]"
        )
    if not name:
        raise RuntimeError(f"partner registry item [{index}].name is required")
    note = str(item.get("note") or "").strip()
    origins_raw = item.get("allowed_origins")
    allowed_origins: list[str] = []
    if origins_raw is not None:
        if not isinstance(origins_raw, list):
            raise RuntimeError(
                f"partner registry item [{index}].allowed_origins must be an array of strings"
            )
        allowed_origins = [
            str(o).strip().rstrip("/") for o in origins_raw if str(o).strip()
        ]
    return {
        "key": key,
        "partner_id": partner_id,
        "name": name,
        "note": note,
        "allowed_origins": allowed_origins,
    }


def _records_from_env() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    raw = (os.getenv("ROCKSAM_PARTNER_KEYS_JSON") or "").strip()
    if raw:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"ROCKSAM_PARTNER_KEYS_JSON is not valid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise RuntimeError("ROCKSAM_PARTNER_KEYS_JSON must be a JSON array; see docs/API.md")
        for i, item in enumerate(data):
            rec = _parse_partner_dict(item, i)
            rec["id"] = str(uuid.uuid4())
            out.append(rec)
    if _ROCKSAM_API_KEY_LEGACY:
        if any(r["key"] == _ROCKSAM_API_KEY_LEGACY for r in out):
            raise RuntimeError(
                "ROCKSAM_API_KEY duplicates a secret already listed in ROCKSAM_PARTNER_KEYS_JSON"
            )
        out.append(
            {
                "id": str(uuid.uuid4()),
                "key": _ROCKSAM_API_KEY_LEGACY,
                "partner_id": "default",
                "name": "legacy ROCKSAM_API_KEY",
                "note": "",
                "allowed_origins": [],
            }
        )
    return out


def _records_from_disk(raw: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        rec = _parse_partner_dict(item, i)
        rid = item.get("id") if isinstance(item, dict) else None
        rid = str(rid).strip() if rid is not None else ""
        rec["id"] = rid or str(uuid.uuid4())
        out.append(rec)
    return out


def _validate_unique_keys(records: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for r in records:
        k = r["key"]
        if k in seen:
            raise RuntimeError("duplicate API key in partner registry")
        seen.add(k)


def _build_secret_map(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    m: dict[str, dict[str, Any]] = {}
    for r in records:
        m[r["key"]] = {
            "partner_id": r["partner_id"],
            "name": r["name"],
            "note": r.get("note") or "",
            "allowed_origins": r.get("allowed_origins") or [],
        }
    return m


def _load_partner_registry_at_import() -> None:
    global _partner_records, PARTNER_BY_SECRET
    (REPO / "data").mkdir(parents=True, exist_ok=True)
    if PARTNER_REGISTRY_PATH.exists():
        try:
            data = json.loads(PARTNER_REGISTRY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"partner_registry.json is not valid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise RuntimeError("partner_registry.json must be a JSON array")
        _partner_records = _records_from_disk(data)
    else:
        _partner_records = _records_from_env()
    _validate_unique_keys(_partner_records)
    PARTNER_BY_SECRET = _build_secret_map(_partner_records)


def _persist_partner_registry(records: list[dict[str, Any]]) -> None:
    global _partner_records, PARTNER_BY_SECRET
    _validate_unique_keys(records)
    snapshot = [dict(r) for r in records]
    tmp_path = PARTNER_REGISTRY_PATH.with_suffix(PARTNER_REGISTRY_PATH.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(PARTNER_REGISTRY_PATH)
    try:
        PARTNER_REGISTRY_PATH.chmod(0o600)
    except OSError:
        pass
    with _registry_lock:
        _partner_records = snapshot
        PARTNER_BY_SECRET = _build_secret_map(snapshot)


def _partner_public_summaries() -> list[dict[str, str]]:
    seen: dict[str, str] = {}
    for meta in PARTNER_BY_SECRET.values():
        pid = meta["partner_id"]
        if pid not in seen:
            seen[pid] = meta["name"]
    return [{"partner_id": k, "name": v} for k, v in sorted(seen.items())]


def _ensure_admin_auth_file() -> None:
    """Admin login remains disabled until the operator opts in."""
    if ADMIN_AUTH_PATH.exists():
        return
    password = os.environ.get("ROCKSAM_INIT_ADMIN_PASSWORD", "").encode()
    if not password:
        return
    if not 16 <= len(password) <= 72:
        raise RuntimeError("ROCKSAM_INIT_ADMIN_PASSWORD must be 16 to 72 UTF-8 bytes")
    ADMIN_AUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"password_bcrypt": bcrypt.hashpw(password, bcrypt.gensalt()).decode()}
    with open(ADMIN_AUTH_PATH, "x", encoding="utf-8",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as f:
        json.dump(payload, f)


def _admin_network_allowed(request: Request) -> bool:
    raw = (os.getenv("ROCKSAM_ADMIN_ALLOW_CIDRS") or "").strip()
    if not raw:
        return True
    ip_text = _client_identity(request)
    try:
        addr = ipaddress.ip_address(ip_text)
    except ValueError:
        return False
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            net = ipaddress.ip_network(part, strict=False)
            if addr in net:
                return True
        except ValueError:
            continue
    return False


def _admin_network_restricted() -> bool:
    return bool((os.getenv("ROCKSAM_ADMIN_ALLOW_CIDRS") or "").strip())


def _load_admin_session_secret_bytes() -> bytes:
    env = (os.getenv("ROCKSAM_ADMIN_SECRET") or "").strip()
    if env:
        return env.encode("utf-8")
    (REPO / "data").mkdir(parents=True, exist_ok=True)
    if ADMIN_SESSION_SECRET_PATH.exists():
        t = ADMIN_SESSION_SECRET_PATH.read_text(encoding="utf-8").strip()
        if t:
            return t.encode("utf-8")
    token = secrets.token_hex(48)
    ADMIN_SESSION_SECRET_PATH.write_text(token + "\n", encoding="utf-8")
    try:
        ADMIN_SESSION_SECRET_PATH.chmod(0o600)
    except OSError:
        pass
    return token.encode("utf-8")


def _admin_signer() -> URLSafeTimedSerializer:
    global _admin_cookie_signer
    with _admin_signer_lock:
        if _admin_cookie_signer is None:
            _admin_cookie_signer = URLSafeTimedSerializer(
                _load_admin_session_secret_bytes(),
                salt=b"rocksam-admin-v1",
            )
        return _admin_cookie_signer


def _issue_admin_session() -> str:
    return _admin_signer().dumps({"sub": ADMIN_USERNAME})


def _admin_session_valid(token: str | None) -> bool:
    if not token:
        return False
    try:
        data = _admin_signer().loads(token, max_age=ADMIN_SESSION_TTL_SEC)
        return isinstance(data, dict) and data.get("sub") == ADMIN_USERNAME
    except (BadSignature, SignatureExpired):
        return False


def _admin_login_failures_snapshot(request: Request) -> list[float]:
    ip = _client_identity(request)
    now = time.monotonic()
    with _admin_login_limit_lock:
        attempts = [t for t in _admin_login_fail_times.get(ip, []) if now - t < ADMIN_LOGIN_WINDOW_SEC]
        _admin_login_fail_times[ip] = attempts
        return list(attempts)


def _admin_login_check_or_raise(request: Request) -> None:
    attempts = _admin_login_failures_snapshot(request)
    if len(attempts) >= ADMIN_LOGIN_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=429,
            detail="too many failed login attempts, try later",
        )


def _admin_login_record_failure(request: Request) -> None:
    ip = _client_identity(request)
    now = time.monotonic()
    with _admin_login_limit_lock:
        attempts = [
            t for t in _admin_login_fail_times.get(ip, []) if now - t < ADMIN_LOGIN_WINDOW_SEC
        ]
        attempts.append(now)
        _admin_login_fail_times[ip] = attempts


def _admin_login_clear_failures(request: Request) -> None:
    ip = _client_identity(request)
    with _admin_login_limit_lock:
        _admin_login_fail_times.pop(ip, None)


def _mask_api_key(k: str) -> str:
    if len(k) <= 12:
        return "****"
    return f"{k[:6]}…{k[-4:]}"


_load_partner_registry_at_import()


def _path_allowed_when_public_ui_disabled(path: str, method: str) -> bool:
    """关闭公开演示页时的 URL 白名单（线上 API-only 模式）。"""
    if path == "/api/health":
        return True
    if path.startswith("/api/v1/"):
        return True
    if path.startswith("/api/admin/"):
        return True
    if path == "/admin" or path.startswith("/admin/"):
        return True
    # CORS 预检：仅放行合作方 API 前缀（浏览器跨域调用 /api/v1）
    if method == "OPTIONS" and path.startswith("/api/v1"):
        return True
    return False


def _resolve_model_type() -> str:
    requested = (os.getenv("ROCKSAM_MODEL_TYPE") or "").strip()
    if requested:
        return requested
    for candidate in ("vit_t", "vit_b", "vit_l", "vit_h"):
        ckpt = REPO / "models" / SAM_CHECKPOINTS[candidate]
        if ckpt.exists():
            return candidate
    return "vit_t"


# ---------------------------------------------------------------------------
# Interactive segmenter singleton (heavy: loads SAM weights once)
# ---------------------------------------------------------------------------

_sam_config = SamConfig(
    model_type=_resolve_model_type(),
    checkpoint_dir=REPO / "models",
    cache_dir=REPO / "outputs" / "masks_cache",
)
_segmenter = SamInteractiveSegmenter(
    _sam_config,
    min_area_px=120,
    max_area_frac=0.22,
    max_cached_predictors=MAX_CACHED_IMAGES,
)
_lock = threading.Lock()  # SAM predictor is not thread-safe; serialize calls
_state_lock = threading.Lock()
_model_ready = threading.Event()
_model_error: str | None = None

# In-memory cache: keep the most recent N images to support quick switching.
_image_cache: "dict[str, np.ndarray]" = {}
_prepared: set[str] = set()
_prepare_events: "dict[str, threading.Event]" = {}
_prepare_errors: "dict[str, str]" = {}
_selected_masks: "dict[str, list[np.ndarray]]" = {}
_upload_limit_lock = threading.Lock()
_last_upload_ts_by_client: dict[str, float] = {}
_vision_limit_lock = threading.Lock()
_last_vision_ts_by_partner: dict[str, float] = {}


def _client_identity(request: Request) -> str:
    forwarded = (request.headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _enforce_vision_rate_limit(request: Request) -> None:
    """视觉评分接口的轻量限流：按 `partner_id` + 客户端 IP 复合维度。

    - 单进程进程内字典；多 worker 部署时各自独立计数（这是上层 `--workers 2`
      可接受的近似），如需全局可改 Redis。
    - VISION_RATE_LIMIT_SEC=0 即关闭（用于本地联调）。
    """
    if VISION_RATE_LIMIT_SEC <= 0:
        return
    partner = getattr(request.state, "partner_id", "anon")
    client = _client_identity(request)
    bucket = f"{partner}:{client}"
    now = time.monotonic()
    with _vision_limit_lock:
        cutoff = now - 300.0
        expired = [
            k for k, ts in _last_vision_ts_by_partner.items() if ts < cutoff
        ]
        for k in expired:
            _last_vision_ts_by_partner.pop(k, None)
        last = _last_vision_ts_by_partner.get(bucket)
        if last is not None and now - last < VISION_RATE_LIMIT_SEC:
            retry_after = VISION_RATE_LIMIT_SEC - (now - last)
            raise HTTPException(
                429, f"vision request too frequent, retry after {retry_after:.2f}s"
            )
        _last_vision_ts_by_partner[bucket] = now


def _enforce_upload_rate_limit(request: Request) -> None:
    client = _client_identity(request)
    now = time.monotonic()
    with _upload_limit_lock:
        # Opportunistic cleanup to avoid unbounded growth.
        cutoff = now - 300.0
        expired = [k for k, ts in _last_upload_ts_by_client.items() if ts < cutoff]
        for key in expired:
            _last_upload_ts_by_client.pop(key, None)

        last = _last_upload_ts_by_client.get(client)
        if last is not None and now - last < UPLOAD_RATE_LIMIT_SEC:
            retry_after = UPLOAD_RATE_LIMIT_SEC - (now - last)
            raise HTTPException(429, f"upload too frequent, retry after {retry_after:.1f}s")
        _last_upload_ts_by_client[client] = now


def _is_demo_image_name(name: str) -> bool:
    return bool(_DEMO_IMAGE_RE.match(name))


def _drop_image_state(name: str) -> None:
    with _state_lock:
        _image_cache.pop(name, None)
        _prepared.discard(name)
        _prepare_events.pop(name, None)
        _prepare_errors.pop(name, None)
        _selected_masks.pop(name, None)


def _expired(path: Path, now: float, ttl_sec: int) -> bool:
    if ttl_sec <= 0:
        return False
    try:
        return now - path.stat().st_mtime > ttl_sec
    except OSError:
        return False


def _cleanup_runtime_files_once() -> dict[str, int]:
    now = time.time()
    removed_images = 0
    removed_caches = 0

    for path in list_images(IMAGES_DIR):
        if _is_demo_image_name(path.name) or not _expired(path, now, UPLOAD_IMAGE_TTL_SEC):
            continue
        try:
            path.unlink()
            _drop_image_state(path.name)
            removed_images += 1
        except OSError:
            pass

    cache_dir = _sam_config.cache_dir
    if cache_dir.exists():
        for path in cache_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in {".pkl", ".npz"}:
                continue
            if not _expired(path, now, MASK_CACHE_TTL_SEC):
                continue
            try:
                path.unlink()
                removed_caches += 1
            except OSError:
                pass

    return {"images": removed_images, "mask_caches": removed_caches}


def _cleanup_runtime_files_worker() -> None:
    while True:
        try:
            _cleanup_runtime_files_once()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        time.sleep(CLEANUP_INTERVAL_SEC)


def _put_image(name: str, image: np.ndarray) -> None:
    with _state_lock:
        if name in _image_cache:
            del _image_cache[name]
        _image_cache[name] = image
        while len(_image_cache) > MAX_CACHED_IMAGES:
            oldest = next(iter(_image_cache))
            del _image_cache[oldest]
            _prepared.discard(oldest)
            _prepare_events.pop(oldest, None)
            _prepare_errors.pop(oldest, None)
            _selected_masks.pop(oldest, None)


def _get_cached_image(name: str) -> np.ndarray | None:
    with _state_lock:
        return _image_cache.get(name)


def _to_image_rgb(img: Image.Image, max_side: int | None) -> np.ndarray:
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max_side is not None:
        w, h = img.size
        m = max(w, h)
        if m > max_side:
            scale = max_side / m
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _prepare_status(name: str) -> tuple[bool, bool, str | None]:
    with _state_lock:
        prepared = name in _prepared
        evt = _prepare_events.get(name)
        preparing = bool(evt is not None and not evt.is_set() and not prepared)
        err = _prepare_errors.get(name)
    return prepared, preparing, err


def _prepare_worker(name: str, image: np.ndarray, evt: threading.Event) -> None:
    try:
        with _lock:
            _segmenter.warm_image(image, image_key=name)
        with _state_lock:
            if name in _image_cache:
                _prepared.add(name)
                _prepare_errors.pop(name, None)
            else:
                _prepared.discard(name)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        with _state_lock:
            _prepared.discard(name)
            _prepare_errors[name] = repr(exc)
    finally:
        evt.set()


def _start_prepare(name: str, image: np.ndarray) -> threading.Event:
    with _state_lock:
        if name in _prepared:
            done_evt = _prepare_events.get(name)
            if done_evt is None:
                done_evt = threading.Event()
                done_evt.set()
                _prepare_events[name] = done_evt
            return done_evt

        evt = _prepare_events.get(name)
        if evt is not None and not evt.is_set():
            return evt

        evt = threading.Event()
        _prepare_events[name] = evt
        _prepare_errors.pop(name, None)

    worker = threading.Thread(target=_prepare_worker, args=(name, image, evt), daemon=True)
    worker.start()
    return evt


def _preload_model_worker() -> None:
    global _model_error
    try:
        _segmenter.warm_model()
        _model_error = None
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        _model_error = repr(exc)
    finally:
        _model_ready.set()


def _allocate_upload_name(stem: str, suffix: str) -> str:
    safe_stem = re.sub(r"[^0-9A-Za-z_-]+", "_", stem).strip("_") or "upload"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"upload_{safe_stem}_{stamp}"
    candidate = f"{base}{suffix}"
    i = 1
    while (IMAGES_DIR / candidate).exists():
        candidate = f"{base}_{i}{suffix}"
        i += 1
    return candidate


def _local_demo_groups() -> list[dict]:
    rule = re.compile(
        r"^demo(?P<group>\d+)_(?P<phase>before|after)(?:_process)?(?:_(?P<label>[^.]+))?$",
        re.IGNORECASE,
    )
    color_names = {
        "black": "黑色路线",
        "pink": "粉色路线",
        "red": "红色路线",
        "green": "绿色路线",
        "white": "白色路线",
        "blue": "蓝色路线",
        "orange": "橙色路线",
    }

    grouped: dict[int, dict] = {}
    iter_paths = list_images(DEMO_DIR)

    for p in iter_paths:
        if not p.is_file() or p.suffix.lower() not in _ALLOWED_IMAGE_SUFFIXES:
            continue

        m = rule.match(p.stem)
        if not m:
            continue

        group_id = int(m.group("group"))
        phase = m.group("phase").lower()
        label_token = (m.group("label") or "").strip().lower()
        g = grouped.setdefault(group_id, {"before": None, "steps": []})

        derived = DERIVED_DEMO_DIR / f"{p.stem}.webp"
        served_name = derived.name if derived.exists() else p.name

        payload = {
            "name": served_name,
            "url": f"/api/demo_image/{quote(served_name)}",
            "label": color_names.get(label_token) or label_token or "处理结果",
        }
        if phase == "before":
            payload["label"] = "处理前"
            g["before"] = payload
        else:
            g["steps"].append(payload)

    out: list[dict] = []
    for group_id in sorted(grouped):
        g = grouped[group_id]
        if not g["before"] or not g["steps"]:
            continue
        steps = sorted(g["steps"], key=lambda item: item["name"])
        out.append(
            {
                "id": f"demo{group_id}",
                "title": f"教学示例 {group_id}",
                "before": g["before"],
                "steps": steps,
            }
        )
    if out:
        return out

    return []


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union)


def _encode_mask_rle(mask: np.ndarray) -> dict | None:
    """Encode a bool mask as cropped row-major RLE for browser-side rendering."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = mask[y0 : y1 + 1, x0 : x1 + 1].astype(bool).ravel(order="C")

    counts: list[int] = []
    current = False
    run = 0
    for value in crop:
        bit = bool(value)
        if bit == current:
            run += 1
        else:
            counts.append(run)
            current = bit
            run = 1
    counts.append(run)

    return {
        "width": int(mask.shape[1]),
        "height": int(mask.shape[0]),
        "bbox": [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
        "counts": counts,
    }


def _selected_union_rle(selected_masks: list[np.ndarray]) -> dict | None:
    if not selected_masks:
        return None

    union = np.zeros(selected_masks[0].shape, dtype=bool)
    for selected in selected_masks:
        union |= selected
    return _encode_mask_rle(union)


def _decode_cropped_rle(rle: dict) -> np.ndarray | None:
    """Decode browser/API mask RLE to full HxW bool (matches app/static/index.html)."""
    try:
        width = int(rle["width"])
        height = int(rle["height"])
        bbox = rle["bbox"]
        x0, y0, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        counts = rle["counts"]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if width <= 0 or height <= 0 or bw <= 0 or bh <= 0:
        return None
    mask = np.zeros((height, width), dtype=bool)
    bit = False
    crop_index = 0
    for raw_run in counts:
        run = int(raw_run)
        if bit:
            for j in range(run):
                p = crop_index + j
                x = x0 + (p % bw)
                y = y0 + (p // bw)
                if 0 <= x < width and 0 <= y < height:
                    mask[y, x] = True
        crop_index += run
        bit = not bit
    return mask


def _compose_highlight_png(image: np.ndarray, rle: dict | None) -> np.ndarray:
    """Non-selected area darkened; same visual intent as the web preview."""
    img_u8 = np.asarray(image, dtype=np.uint8)
    if rle is None:
        return img_u8.copy()
    mask = _decode_cropped_rle(rle)
    if mask is None or not np.any(mask):
        return img_u8.copy()

    h, w = img_u8.shape[:2]
    feather_px = max(1, int(round(max(w, h) / 480)))
    alpha = mask.astype(np.float32)
    k = max(3, int(feather_px) * 2 + 1)
    sigma = float(feather_px)
    try:
        import cv2

        alpha = cv2.GaussianBlur(alpha, (k, k), sigma)
    except Exception:
        from scipy.ndimage import gaussian_filter

        alpha = gaussian_filter(alpha, sigma=sigma, mode="nearest")
    alpha = np.clip(alpha[..., None], 0.0, 1.0)

    img = img_u8.astype(np.float32)
    luma = 0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]
    darken = 0.55
    bg = np.repeat((luma * (1.0 - darken))[..., None], 3, axis=-1)
    out = alpha * img + (1.0 - alpha) * bg
    return np.clip(out, 0, 255).astype(np.uint8)


def _media_urls(name: str, url_base: str) -> dict[str, str]:
    q = quote(name)
    return {
        "url": f"{url_base}/image/{q}",
        "highlight_url": f"{url_base}/highlight/{q}",
    }


def _highlight_png_response(name: str) -> Response:
    path = IMAGES_DIR / name
    if not path.exists():
        raise HTTPException(404, f"image {name!r} not found")
    image = _get_cached_image(name)
    if image is None:
        image = load_image_rgb(path, max_side=MAX_SIDE)
        _put_image(name, image)
    selected = _selected_masks.get(name) or []
    rle = _selected_union_rle(selected)
    return _png_response(_compose_highlight_png(image, rle))


def verify_partner_key(request: Request) -> None:
    provided = (request.headers.get("x-rocksam-api-key") or "").strip()
    if not provided:
        auth = (request.headers.get("authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    with _registry_lock:
        secret_map = PARTNER_BY_SECRET
    if not secret_map:
        return
    if not provided:
        raise HTTPException(status_code=401, detail="missing API key")
    with _registry_lock:
        meta = PARTNER_BY_SECRET.get(provided)
    if meta is None:
        raise HTTPException(status_code=401, detail="invalid API key")
    allowed = meta.get("allowed_origins") or []
    if allowed:
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        if origin and origin not in allowed:
            raise HTTPException(
                status_code=403,
                detail="origin not allowed for this API key",
            )
    request.state.partner_id = meta["partner_id"]
    request.state.partner_name = meta["name"]


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

_ENABLE_OPENAPI = os.getenv("ROCKSAM_ENABLE_DOCS", "1").strip() == "1"

app = FastAPI(
    title="Rock-SAM 攀石线路高亮",
    version="1.0.0",
    description=(
        "交互式岩点点选分割与线路累计高亮。"
        " 对外集成请使用 `/api/v1/*`（见仓库 `docs/API.md`）；"
        " 合作方密钥：`data/partner_registry.json`（管理页维护）或首次启动自环境变量导入；"
        " 见 `docs/API.md`。"
        " 浏览器演示仍可使用原有 `/api/*` 路径。"
    ),
    docs_url="/docs" if _ENABLE_OPENAPI else None,
    redoc_url="/redoc" if _ENABLE_OPENAPI else None,
    openapi_url="/openapi.json" if _ENABLE_OPENAPI else None,
)

@app.middleware("http")
async def _security_headers_and_admin_gate(request: Request, call_next):
    path = request.url.path or ""
    method = (request.method or "GET").upper()
    if not ROCKSAM_PUBLIC_UI and not _path_allowed_when_public_ui_disabled(path, method):
        return JSONResponse(
            {
                "detail": (
                    "public web UI is disabled on this host; "
                    "integrate via /api/v1/* with partner credentials (see docs/API.md)"
                )
            },
            status_code=403,
            headers={"Cache-Control": "no-store"},
        )
    if (
        path == "/admin"
        or path.startswith("/admin/")
        or path.startswith("/api/admin")
    ):
        if not _admin_network_allowed(request):
            return JSONResponse(
                {"detail": "admin access denied from this network"},
                status_code=403,
                headers={"Cache-Control": "no-store"},
            )
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy",
        "geolocation=(), microphone=(), camera=(), payment=(), usb=()",
    )
    if (
        path == "/admin"
        or path.startswith("/admin/")
        or path.startswith("/api/admin")
    ):
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
    return response

if ROCKSAM_CORS_ORIGINS:
    _cors_list = (
        ["*"]
        if ROCKSAM_CORS_ORIGINS == "*"
        else [o.strip() for o in ROCKSAM_CORS_ORIGINS.split(",") if o.strip()]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_list,
        allow_credentials=False if "*" in _cors_list else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

partner_router = APIRouter(
    prefix="/api/v1",
    tags=["partner-api"],
    dependencies=[Depends(verify_partner_key)],
)


@app.on_event("startup")
def _startup_preload_model() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_admin_auth_file()
    if PRELOAD_MODEL:
        threading.Thread(target=_preload_model_worker, daemon=True).start()
    if VISION_PRELOAD:
        threading.Thread(
            target=_vision_clip.warm,
            name="vision-clip-warm",
            daemon=True,
        ).start()
    threading.Thread(target=_cleanup_runtime_files_worker, daemon=True).start()


class PrepareRequest(BaseModel):
    name: str


class ClickRequest(BaseModel):
    name: str
    x: int
    y: int
    mode: str = "positive"  # positive / negative


class ResetSelectionRequest(BaseModel):
    name: str


class AdminLoginRequest(BaseModel):
    username: str
    password: str


class PartnerRegistryCreateRequest(BaseModel):
    partner_id: str
    name: str
    note: str = ""
    allowed_origins: str | list[str] = ""
    key: str | None = None


def require_admin_session(request: Request) -> None:
    if not _admin_session_valid(request.cookies.get(ADMIN_SESSION_COOKIE)):
        raise HTTPException(status_code=401, detail="admin authentication required")


AdminSessionDep = Annotated[None, Depends(require_admin_session)]


def _normalize_origins_input(value: str | list[str]) -> list[str]:
    if isinstance(value, list):
        return [str(o).strip().rstrip("/") for o in value if str(o).strip()]
    s = str(value or "").strip()
    if not s:
        return []
    return [p.strip().rstrip("/") for p in re.split(r"[\s,]+", s) if p.strip()]


def _partner_record_public(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": rec["id"],
        "partner_id": rec["partner_id"],
        "name": rec["name"],
        "note": rec.get("note") or "",
        "allowed_origins": rec.get("allowed_origins") or [],
        "key_masked": _mask_api_key(rec["key"]),
    }


def _png_response(rgb: np.ndarray) -> Response:
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/")
def root():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": INDEX_CACHE_CONTROL},
    )


@app.get("/admin")
def admin_ui():
    return FileResponse(
        STATIC_DIR / "admin.html",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/admin/login")
def admin_login(payload: AdminLoginRequest, response: Response, request: Request):
    if not ADMIN_AUTH_PATH.is_file():
        raise HTTPException(status_code=403, detail="Admin login is disabled")
    _ensure_admin_auth_file()
    _admin_login_check_or_raise(request)
    try:
        auth_obj = json.loads(ADMIN_AUTH_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="admin auth file corrupt") from None
    ph = auth_obj.get("password_bcrypt")
    if not isinstance(ph, str):
        raise HTTPException(status_code=500, detail="admin auth file corrupt")
    if payload.username != ADMIN_USERNAME:
        _admin_login_record_failure(request)
        raise HTTPException(status_code=401, detail="invalid credentials")
    try:
        ok = bcrypt.checkpw(payload.password.encode("utf-8"), ph.encode("utf-8"))
    except ValueError:
        ok = False
    if not ok:
        _admin_login_record_failure(request)
        raise HTTPException(status_code=401, detail="invalid credentials")
    _admin_login_clear_failures(request)
    token = _issue_admin_session()
    secure = (request.url.scheme or "").lower() == "https" or os.getenv(
        "ROCKSAM_SECURE_COOKIES", ""
    ).strip() == "1"
    response.set_cookie(
        key=ADMIN_SESSION_COOKIE,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=ADMIN_SESSION_TTL_SEC,
        path="/",
        secure=secure,
    )
    return {"ok": True}


@app.post("/api/admin/logout")
def admin_logout(response: Response):
    response.delete_cookie(ADMIN_SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/admin/partners")
def admin_list_partners(_: AdminSessionDep):
    with _registry_lock:
        rows = [_partner_record_public(dict(r)) for r in _partner_records]
    return {
        "partners": rows,
        "registry_path": str(PARTNER_REGISTRY_PATH),
        "persisted_to_disk": PARTNER_REGISTRY_PATH.exists(),
    }


@app.post("/api/admin/partners")
def admin_add_partner(body: PartnerRegistryCreateRequest, _: AdminSessionDep):
    key = (body.key or "").strip() or f"rsam_live_{secrets.token_hex(32)}"
    item = {
        "key": key,
        "partner_id": body.partner_id.strip().lower(),
        "name": body.name.strip(),
        "note": body.note.strip(),
        "allowed_origins": _normalize_origins_input(body.allowed_origins),
    }
    try:
        rec = _parse_partner_dict(item, "new")
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    rec["id"] = str(uuid.uuid4())
    with _registry_lock:
        current = [dict(r) for r in _partner_records]
    if any(r["key"] == key for r in current):
        raise HTTPException(status_code=400, detail="this API key already exists")
    current.append(rec)
    try:
        _persist_partner_registry(current)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "key": key,
        "entry": _partner_record_public(rec),
    }


@app.delete("/api/admin/partners/{entry_id}")
def admin_delete_partner(entry_id: str, _: AdminSessionDep):
    with _registry_lock:
        current = [dict(r) for r in _partner_records]
    new_list = [r for r in current if r["id"] != entry_id]
    if len(new_list) == len(current):
        raise HTTPException(status_code=404, detail="entry not found")
    _persist_partner_registry(new_list)
    return {"ok": True}


@app.get("/api/health")
def health():
    with _state_lock:
        prepared_n = len(_prepared)
        preparing_n = sum(1 for e in _prepare_events.values() if not e.is_set())
    return {
        "ok": True,
        "mode": "interactive_single_mask",
        "model_type": _sam_config.model_type,
        "device": _segmenter.device,
        "max_side": MAX_SIDE,
        "model_preload_enabled": PRELOAD_MODEL,
        "model_ready": _model_ready.is_set() and _model_error is None,
        "model_error": _model_error,
        "prepared_images": prepared_n,
        "preparing_images": preparing_n,
        "max_cached_images": MAX_CACHED_IMAGES,
        "upload_image_ttl_sec": UPLOAD_IMAGE_TTL_SEC,
        "mask_cache_ttl_sec": MASK_CACHE_TTL_SEC,
        "cleanup_interval_sec": CLEANUP_INTERVAL_SEC,
        "partner_api_key_required": bool(PARTNER_BY_SECRET),
        "partner_key_slots": len(PARTNER_BY_SECRET),
        "partners": _partner_public_summaries(),
        "partner_registry_persisted": PARTNER_REGISTRY_PATH.exists(),
        "openapi_enabled": _ENABLE_OPENAPI,
        "admin_network_restricted": _admin_network_restricted(),
        "cors_enabled": bool(ROCKSAM_CORS_ORIGINS),
        "public_ui": ROCKSAM_PUBLIC_UI,
        "vision": {
            "loaded": _vision_clip.loaded,
            "model_version": _vision_clip.model_version,
            "preload_enabled": VISION_PRELOAD,
            "load_error": _vision_clip.load_error,
            "threshold_hint": _vision_clip.threshold,
        },
    }


@app.get("/api/images")
def images_list():
    paths = list_images(IMAGES_DIR)
    with _state_lock:
        prepared_snapshot = set(_prepared)
    return [
        {"name": p.name, "prepared": p.name in prepared_snapshot}
        for p in paths
    ]


@app.get("/api/demo_images")
def demo_images_list():
    tutorial_groups = _local_demo_groups()
    if tutorial_groups:
        items = []
        for group in tutorial_groups:
            items.append({"name": group["before"]["name"], "url": group["before"]["url"]})
            items.extend({"name": step["name"], "url": step["url"]} for step in group["steps"])
        return items

    paths = list_images(IMAGES_DIR)
    return [{"name": p.name, "url": f"/api/image/{quote(p.name)}"} for p in paths]


@app.get("/api/tutorial_groups")
def tutorial_groups():
    return {
        "groups": _local_demo_groups(),
        "source_dir": str(DEMO_DIR),
    }


@app.get("/api/demo_image/{name}")
def get_demo_image(name: str):
    if not _is_demo_image_name(name):
        raise HTTPException(404, f"demo image {name!r} not found")

    derived = DERIVED_DEMO_DIR / name
    candidate = derived if derived.exists() else DEMO_DIR / name
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(404, f"demo image {name!r} not found")

    media_type = _DEMO_MEDIA_TYPES.get(
        candidate.suffix.lower(), "application/octet-stream"
    )
    return FileResponse(
        candidate,
        media_type=media_type,
        headers={"Cache-Control": DEMO_CACHE_CONTROL},
    )


@app.get("/api/image/{name}")
def get_image(name: str):
    path = IMAGES_DIR / name
    if not path.exists():
        raise HTTPException(404, f"image {name!r} not found")
    image = _get_cached_image(name)
    if image is None:
        image = load_image_rgb(path, max_side=MAX_SIDE)
        _put_image(name, image)
    return _png_response(image)


@app.get("/api/highlight/{name}")
def get_highlight(name: str):
    """PNG：当前会话内累计选中的岩点高亮（与首页预览一致）。"""
    return _highlight_png_response(name)


@app.post("/api/prepare")
def prepare(req: PrepareRequest):
    path = IMAGES_DIR / req.name
    if not path.exists():
        raise HTTPException(404, f"image {req.name!r} not found")

    try:
        image = _get_cached_image(req.name)
        if image is None:
            image = load_image_rgb(path, max_side=MAX_SIDE)
            _put_image(req.name, image)
        _start_prepare(req.name, image)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(500, f"prepare failed: {exc!r}") from exc

    prepared, preparing, err = _prepare_status(req.name)
    if err:
        raise HTTPException(500, f"prepare failed: {err}")
    return {
        "name": req.name,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "prepared": prepared,
        "preparing": preparing,
        "cached": prepared,
    }


@app.get("/api/prepare_status/{name}")
def prepare_status(name: str):
    path = IMAGES_DIR / name
    if not path.exists():
        raise HTTPException(404, f"image {name!r} not found")

    prepared, preparing, err = _prepare_status(name)
    if not prepared and not preparing:
        image = _get_cached_image(name)
        if image is None:
            image = load_image_rgb(path, max_side=MAX_SIDE)
            _put_image(name, image)
        _start_prepare(name, image)
        prepared, preparing, err = _prepare_status(name)

    return {
        "name": name,
        "prepared": prepared,
        "preparing": preparing,
        "error": err,
    }


async def _handle_upload(request: Request, file: UploadFile, url_base: str) -> dict:
    _enforce_upload_rate_limit(request)

    if not file.filename:
        raise HTTPException(400, "missing filename")

    payload = await file.read()
    if not payload:
        raise HTTPException(400, "empty file")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        suffix = ".png"
    name = _allocate_upload_name(Path(file.filename).stem, suffix)
    path = IMAGES_DIR / name
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(payload))).convert("RGB")
        image = _to_image_rgb(img, max_side=MAX_SIDE)
        if suffix in {".jpg", ".jpeg"}:
            img.save(path, format="JPEG", quality=95)
        elif suffix == ".webp":
            img.save(path, format="WEBP", quality=95)
        elif suffix == ".bmp":
            img.save(path, format="BMP")
        else:
            img.save(path, format="PNG")

        _put_image(name, image)
        _start_prepare(name, image)
        _selected_masks.pop(name, None)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        if path.exists():
            path.unlink(missing_ok=True)
        raise HTTPException(400, f"invalid image: {exc!r}") from exc

    prepared, preparing, err = _prepare_status(name)
    return {
        "name": name,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "prepared": prepared,
        "preparing": preparing,
        "prepare_error": err,
        **_media_urls(name, url_base),
    }


@app.post("/api/upload")
async def upload_image(request: Request, file: UploadFile = File(...)):
    return await _handle_upload(request, file, "/api")


def _click_handler(req: ClickRequest) -> dict:
    path = IMAGES_DIR / req.name
    if not path.exists():
        raise HTTPException(404, f"image {req.name!r} not found")

    image = _get_cached_image(req.name)
    if image is None:
        image = load_image_rgb(path, max_side=MAX_SIDE)
        _put_image(req.name, image)

    prepared, _, err = _prepare_status(req.name)
    if err:
        raise HTTPException(500, f"prepare failed: {err}")
    if not prepared:
        evt = _start_prepare(req.name, image)
        if CLICK_PREPARE_WAIT_MS > 0:
            evt.wait(CLICK_PREPARE_WAIT_MS / 1000.0)
        prepared, _, err = _prepare_status(req.name)
        if err:
            raise HTTPException(500, f"prepare failed: {err}")
        if not prepared:
            raise HTTPException(425, "image is still preparing, please retry in a moment")

    try:
        with _lock:
            result = _segmenter.predict_from_point(
                image,
                (int(req.x), int(req.y)),
                image_key=req.name,
            )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(500, f"interactive segmentation failed: {exc!r}") from exc

    selected = _selected_masks.setdefault(req.name, [])
    x, y = int(req.x), int(req.y)
    mode = (req.mode or "positive").strip().lower()
    if mode not in {"positive", "negative"}:
        raise HTTPException(400, "invalid mode, expected 'positive' or 'negative'")

    action = "none"
    mask = result["mask"]
    removed_iou = None
    if mode == "positive":
        # Fast toggle path: second click directly on selected hold removes it.
        hit_selected_idx = None
        hit_selected_area = None
        for i, m in enumerate(selected):
            if bool(m[y, x]):
                area = int(m.sum())
                if hit_selected_idx is None or area < hit_selected_area:
                    hit_selected_idx = i
                    hit_selected_area = area

        if hit_selected_idx is not None:
            selected.pop(hit_selected_idx)
            action = "removed"
        elif bool(result["accepted"]):
            # Robust toggle path: if the new prediction highly overlaps an existing
            # selected hold, treat it as the same hold and remove it.
            best_i = None
            best_iou = 0.0
            for i, m in enumerate(selected):
                iou = _mask_iou(mask, m)
                if iou > best_iou:
                    best_iou = iou
                    best_i = i
            if best_i is not None and best_iou >= 0.65:
                selected.pop(best_i)
                action = "removed"
                removed_iou = float(best_iou)
            else:
                selected.append(mask)
                action = "added"
    else:
        # Negative click: erase overlapped region from all selected masks.
        if bool(result["accepted"]) and selected:
            next_selected: list[np.ndarray] = []
            removed_area = 0
            for m in selected:
                kept = np.logical_and(m, np.logical_not(mask))
                removed_area += int(m.sum()) - int(kept.sum())
                if int(kept.sum()) >= max(32, int(_segmenter.min_area_px * 0.25)):
                    next_selected.append(kept)
            selected[:] = next_selected
            if removed_area > 0:
                action = "erased"

    ys, xs = np.where(mask)
    clicked_bbox_xywh = None
    if ys.size > 0:
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        clicked_bbox_xywh = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]

    return {
        "action": action,  # added / removed / erased / none
        "mode": mode,
        "selected_count": len(selected),
        "accepted": bool(result["accepted"]),
        "score": float(result["score"]),
        "area": int(result["area"]),
        "area_fraction": float(result["area_fraction"]),
        "clicked_bbox_xywh": clicked_bbox_xywh,
        "removed_iou": removed_iou,
        "selected_mask_rle": _selected_union_rle(selected),
    }


@app.post("/api/click")
def click(req: ClickRequest):
    return _click_handler(req)


@app.post("/api/reset_selection")
def reset_selection(req: ResetSelectionRequest):
    _selected_masks.pop(req.name, None)
    return {"ok": True, "name": req.name, "selected_count": 0}


@partner_router.post("/upload")
async def partner_upload(request: Request, file: UploadFile = File(...)):
    return await _handle_upload(request, file, "/api/v1")


@partner_router.get("/prepare_status/{name}")
def partner_prepare_status(name: str):
    return prepare_status(name)


@partner_router.post("/prepare")
def partner_prepare(req: PrepareRequest):
    return prepare(req)


@partner_router.post("/click")
def partner_click(req: ClickRequest):
    return _click_handler(req)


@partner_router.post("/reset_selection")
def partner_reset_selection(req: ResetSelectionRequest):
    return reset_selection(req)


@partner_router.get("/image/{name}")
def partner_get_image(name: str):
    return get_image(name)


@partner_router.get("/highlight/{name}")
def partner_get_highlight(name: str):
    return get_highlight(name)


# ---------------------------------------------------------------------------
# Vision: zero-shot 「是否岩壁」评分。
# 与上面 SAM 交互式分割完全独立——共享同一进程是为了运维便利（一份 partner key、
# 一套 Caddy 反代、一台 GCE VM）。CPU 推理 ~250ms，权重不与 SAM predictor 共享内存。
# ---------------------------------------------------------------------------


@partner_router.post("/vision/climbing-wall-score")
async def partner_vision_climbing_wall_score(
    request: Request,
    file: UploadFile = File(...),
):
    _enforce_vision_rate_limit(request)
    if not file.filename:
        raise HTTPException(400, "missing filename")
    payload = await file.read(VISION_MAX_BYTES + 1)
    if not payload:
        raise HTTPException(400, "empty file")
    if len(payload) > VISION_MAX_BYTES:
        raise HTTPException(
            413,
            f"file exceeds {VISION_MAX_BYTES // 1024} KiB; please send a thumbnail (<=4MB)",
        )

    try:
        # CPU-bound（preprocess + 1 次 forward）；用 anyio 把它丢线程池避免阻塞
        # 事件循环，让上层 uvicorn worker 还能继续接其他请求。
        from anyio import to_thread  # FastAPI 已通过 starlette 提供

        result = await to_thread.run_sync(_vision_clip.score, payload)
    except RuntimeError as exc:
        # 模型加载失败（例如权重下载超时）：500 + model_load_failed
        raise HTTPException(
            500, f"vision model unavailable: {exc!s}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        # 其余多为图像无法解码（损坏 / 不支持格式）
        raise HTTPException(400, f"image decode failed: {exc!s}") from exc

    return {
        "score": result.score,
        "model_version": result.model_version,
        "elapsed_ms": result.elapsed_ms,
        "is_climbing_wall": result.is_climbing_wall,
        "threshold_hint": result.threshold_hint,
    }


app.include_router(partner_router)

# Serve static frontend files (CSS, JS) under /static if we ever split them out.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
