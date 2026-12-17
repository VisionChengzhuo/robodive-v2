"""Pure-RGB image encoding and same-frame full + `target_detail` zoom composite builder.

Strict coordinate invariant:
- Coordinates ALWAYS refer to the original full camera image (`coord_frame="original_image"`).
- The `target_detail` crop is strictly a visual magnifier attached alongside the full frame
  for pre-action batch corroboration (never used to redefine pixel coordinates).
- Enforces TypeSafe AI `/v1/systemone` minimum side length (`>= 320px`) via aspect-preserving
  rescaling so upstream never rejects small frames with HTTP 400.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any, Mapping, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

MIN_JEV_IMAGE_SIDE_PX = 320


@dataclass(frozen=True)
class TargetDetailComposite:
    """Same-frame full image + zoomed `target_detail` panel(s) for batch corroboration."""

    full_jpeg: bytes
    target_detail_jpeg: bytes
    orig_size_wh: Tuple[int, int]
    coord_frame: str = "original_image"
    crops_meta: Tuple[Mapping[str, Any], ...] = ()


def _to_rgb_uint8(rgb_or_jpeg: Any) -> np.ndarray | None:
    if rgb_or_jpeg is None:
        return None
    if isinstance(rgb_or_jpeg, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(rgb_or_jpeg)) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            return None
    arr = np.asarray(rgb_or_jpeg)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return None
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def encode_rgb_jpeg_safe(
    rgb_or_jpeg: Any,
    *,
    min_side: int = MIN_JEV_IMAGE_SIDE_PX,
    max_side: int = 640,
    quality: int = 84,
) -> bytes:
    """Encode RGB array or JPEG bytes to aspect-preserving JPEG with `min(w, h) >= min_side`."""
    arr = _to_rgb_uint8(rgb_or_jpeg)
    if arr is None:
        return b""
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if max(h, w) > int(max_side):
        sc = float(max_side) / float(max(h, w))
        w = max(1, int(round(w * sc)))
        h = max(1, int(round(h * sc)))
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
    if min(h, w) < int(min_side):
        sc = float(min_side) / float(max(1, min(h, w)))
        w = max(int(min_side), int(round(w * sc)))
        h = max(int(min_side), int(round(h * sc)))
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return bytes(buf) if ok else b""


def build_target_detail_composite(
    rgb: Any,
    targets_uv: Sequence[Tuple[str, Tuple[float, float]]],
    *,
    zoom_factor: float = 2.6,
    tile_size: int = 320,
    quality: int = 84,
) -> TargetDetailComposite | None:
    """Build same-frame full JPEG + zoomed `target_detail` composite for all targets in a batch.

    `targets_uv` is a list of `(target_id, (u_px, v_px))` in ORIGINAL image coordinates.
    Returns both the untouched full frame (canonical coordinate reference) and a clean
    horizontal strip of zoomed `target_detail` tiles with crosshair markers.
    """
    arr = _to_rgb_uint8(rgb)
    if arr is None or not targets_uv:
        return None
    h, w = int(arr.shape[0]), int(arr.shape[1])
    full_jpg = encode_rgb_jpeg_safe(arr, min_side=MIN_JEV_IMAGE_SIDE_PX, quality=quality)

    z = max(1.3, min(4.5, float(zoom_factor)))
    crop_w = max(40, int(round(w / z)))
    crop_h = max(40, int(round(h / z)))
    t_sz = max(MIN_JEV_IMAGE_SIDE_PX, int(tile_size))

    tiles: list[Image.Image] = []
    meta_list: list[dict[str, Any]] = []
    base_im = Image.fromarray(arr)

    for tid, (u_raw, v_raw) in targets_uv[:4]:
        u = float(max(0.0, min(float(w - 1), float(u_raw))))
        v = float(max(0.0, min(float(h - 1), float(v_raw))))
        x1 = max(0, min(w - crop_w, int(round(u)) - crop_w // 2))
        y1 = max(0, min(h - crop_h, int(round(v)) - crop_h // 2))
        x2 = min(w, x1 + crop_w)
        y2 = min(h, y1 + crop_h)
        patch = base_im.crop((x1, y1, x2, y2)).resize((t_sz, t_sz), Image.Resampling.BILINEAR)

        # Draw crisp crosshair at exact target location inside the magnified tile
        rx = (u - x1) / max(1.0, float(x2 - x1)) * float(t_sz)
        ry = (v - y1) / max(1.0, float(y2 - y1)) * float(t_sz)
        draw = ImageDraw.Draw(patch)
        r = 10
        draw.ellipse((rx - r, ry - r, rx + r, ry + r), outline=(255, 60, 60), width=2)
        draw.line((rx - 14, ry, rx + 14, ry), fill=(255, 230, 0), width=2)
        draw.line((rx, ry - 14, rx, ry + 14), fill=(255, 230, 0), width=2)
        draw.rectangle((4, 4, min(t_sz - 4, 140), 24), fill=(0, 0, 0))
        draw.text((8, 7), f"{tid} ({int(round(u))},{int(round(v))})", fill=(255, 255, 255))

        tiles.append(patch)
        meta_list.append(
            {
                "target_id": str(tid),
                "orig_uv": [round(u, 1), round(v, 1)],
                "orig_wh": [w, h],
                "crop_xyxy_orig": [x1, y1, x2, y2],
                "coord_frame": "original_image",
            }
        )

    if not tiles:
        return None
    strip = Image.new("RGB", (t_sz * len(tiles), t_sz))
    for i, t_im in enumerate(tiles):
        strip.paste(t_im, (i * t_sz, 0))
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=int(quality))
    return TargetDetailComposite(
        full_jpeg=full_jpg,
        target_detail_jpeg=buf.getvalue(),
        orig_size_wh=(w, h),
        coord_frame="original_image",
        crops_meta=tuple(meta_list),
    )


def render_contact_zoom_rgb(
    rgb: Any,
    uv: Tuple[float, float],
    *,
    zoom_factor: float = 2.5,
    out_size: int = 320,
) -> np.ndarray | None:
    """On-demand pure-RGB contact macro crop around projected FK TCP `(u, v)` with ZERO overlays (<1ms CPU).

    Intended exclusively for recovery turns after empty-grasp / stall / blocked / `NotExecuted`
    failures (0ms latency tax on healthy turns). Returns raw `(out_size, out_size, 3)` uint8 RGB.
    """
    arr = _to_rgb_uint8(rgb)
    if arr is None or uv is None or len(uv) < 2:
        return None
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < 16 or w < 16:
        return None
    u = float(uv[0])
    v = float(uv[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    u = max(0.0, min(float(w - 1), u))
    v = max(0.0, min(float(h - 1), v))
    z = max(1.2, min(5.0, float(zoom_factor)))
    side = max(32, min(h, w, int(round(float(min(h, w)) / z))))
    half = side // 2
    x0 = max(0, min(w - side, int(round(u)) - half))
    y0 = max(0, min(h - side, int(round(v)) - half))
    crop = arr[y0 : y0 + side, x0 : x0 + side]
    if crop.size == 0:
        return None
    sz = max(64, int(out_size))
    out = cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(out, dtype=np.uint8)
