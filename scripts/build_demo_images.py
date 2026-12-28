"""Pre-generate compact WebP versions of tutorial demo images.

Run from the repo root::

    python scripts/build_demo_images.py

The script scans ``data/images/`` for files matching the ``demo*`` naming
convention used by the tutorial pipeline and writes ``≤MAX_SIDE`` WebP copies
into ``data/images/derived/``. The output is consumed at request time by
``app.server.get_demo_image`` via a zero-copy ``FileResponse``, replacing the
old "PIL re-encode to PNG on every request" path.

The conversion is idempotent: a target file is rebuilt only when it is missing
or older than its source. This keeps Docker layer caching effective.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIR = REPO_ROOT / "data" / "images"
DEFAULT_OUTPUT_DIR = DEFAULT_SOURCE_DIR / "derived"
DEFAULT_MAX_SIDE = 960
DEFAULT_QUALITY = 82

# Same prefix rule as ``app.server._DEMO_IMAGE_RE`` so the generated files
# remain reachable through ``/api/demo_image/{name}``.
_DEMO_PREFIX_RE = re.compile(
    r"^demo\d+_(?:before|after)(?:_process)?(?:_[^.]+)?$",
    re.IGNORECASE,
)
_SOURCE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _is_demo_source(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in _SOURCE_SUFFIXES
        and bool(_DEMO_PREFIX_RE.match(path.stem))
    )


def _needs_rebuild(source: Path, target: Path) -> bool:
    if not target.exists():
        return True
    try:
        return source.stat().st_mtime > target.stat().st_mtime
    except OSError:
        return True


def _convert_one(source: Path, target: Path, max_side: int, quality: int) -> None:
    with Image.open(source) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / longest
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.LANCZOS,
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        img.save(target, format="WEBP", quality=quality, method=6)


def build(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    force: bool = False,
) -> dict[str, int]:
    if not source_dir.exists():
        print(f"[build_demo_images] source dir missing: {source_dir}", file=sys.stderr)
        return {"converted": 0, "skipped": 0, "failed": 0}

    converted = 0
    skipped = 0
    failed = 0
    for src in sorted(source_dir.iterdir()):
        if not _is_demo_source(src):
            continue
        target = output_dir / f"{src.stem}.webp"
        if not force and not _needs_rebuild(src, target):
            skipped += 1
            continue
        try:
            _convert_one(src, target, max_side=max_side, quality=quality)
            converted += 1
            src_kb = src.stat().st_size / 1024
            tgt_kb = target.stat().st_size / 1024
            print(
                f"[build_demo_images] {src.name} -> {target.name} "
                f"({src_kb:.1f} KB -> {tgt_kb:.1f} KB)"
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(
                f"[build_demo_images] FAILED {src.name}: {exc!r}",
                file=sys.stderr,
            )

    print(
        f"[build_demo_images] done: converted={converted}, "
        f"skipped={skipped}, failed={failed}"
    )
    return {"converted": converted, "skipped": skipped, "failed": failed}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE)
    parser.add_argument("--quality", type=int, default=DEFAULT_QUALITY)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if the target is newer than the source.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    stats = build(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        max_side=args.max_side,
        quality=args.quality,
        force=args.force,
    )
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
