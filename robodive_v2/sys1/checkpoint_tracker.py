"""Pure-RGB Checkpoint Mask Tracker Client for RoboDive v2 System-1 (Apache-2.0 clean-room).

Provides a strictly modular, default-OFF interface (`CheckpointTrackerBackend`) and a
low-latency local HTTP client (`Sam3TrackerHTTPClient`) that talks to an optional
out-of-process SAM3 stateful video tracker sidecar (`Sam3TrackerBase.track_step()`).

Design invariants:
- 100% Apache-2.0 clean-room: zero third-party model source copied; communicates over
  loopback JSON/HTTP only (`127.0.0.1` / `localhost`, zero credentials, zero egress).
- Zero simulator depth, zero simulator GT, zero cross-episode persistence: `reset_track(None)`
  clears all server-side memory banks at episode reset.
- Strict fail-open contract: if the optional sidecar is offline, overloaded, or times out,
  every call degrades cleanly to `ok=False, backend="unavailable"` within milliseconds so
  CPU ZNCC tracking continues unaffected.
- Pure-RGB FK `RobotPixels` filtering: removes own-arm overlap before computing median mask
  centroid `(u, v)` and rejects arm-contaminated masks.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import http.client
import json
import math
import socket
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

DEFAULT_TRACKER_SIDECAR_URL = "http://127.0.0.1:18771"
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class MaskTrackObservation:
    """Single checkpoint observation returned by a stateful pure-RGB mask tracker."""

    track_id: str
    frame_idx: int
    ok: bool
    centroid_uv: Optional[Tuple[float, float]] = None
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    mask_area_px: int = 0
    object_score: float = 0.0
    iou_score: float = 0.0
    occluded: bool = False
    robot_overlap_frac: float = 0.0
    latency_ms: float = 0.0
    encode_ms: float = 0.0
    track_step_ms: float = 0.0
    backend: str = "unavailable"
    reason: str = "ok"


class CheckpointTrackerBackend(Protocol):
    """Protocol implemented by both loopback HTTP and local in-process checkpoint trackers."""

    def init_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        init_uv: Optional[Tuple[float, float]] = None,
        init_bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
        init_mask: Optional[np.ndarray] = None,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
    ) -> MaskTrackObservation:
        ...

    def step_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
    ) -> MaskTrackObservation:
        ...

    def reset_track(self, track_id: Optional[str] = None) -> bool:
        ...

    def health(self) -> Dict[str, Any]:
        ...


# ---------------------------------------------------------------------------
# Fast Vectorized Binary Mask RLE Codec (<0.2ms for 512x512)
# ---------------------------------------------------------------------------


def mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    """Encode a 2D boolean mask into compact row-major run-length encoding (starting with 0-run)."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    flat = arr.reshape(-1)
    n = flat.size
    if n == 0:
        return {"h": h, "w": w, "counts": []}
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))
    lengths = (ends - starts).tolist()
    if bool(flat[0]):
        lengths.insert(0, 0)
    return {"h": h, "w": w, "counts": lengths}


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Invalid RLE {name}: expected int, got {type(val).__name__}")
    return int(val)


def rle_to_mask(rle: Mapping[str, Any]) -> np.ndarray:
    """Decode compact row-major run-length encoding back to a `(h, w)` boolean NumPy array.

    Strictly rejects malformed RLE payloads (non-int/bool dims or runs, non-positive dims,
    missing/non-list counts, negative runs, underflow or overflow coverage != h * w).
    """
    if not isinstance(rle, Mapping):
        raise ValueError(f"Expected RLE mapping, got {type(rle).__name__}")
    if "h" not in rle or "w" not in rle or "counts" not in rle:
        raise ValueError("RLE payload missing required keys ('h', 'w', 'counts')")
    h = _require_strict_int(rle["h"], "h")
    w = _require_strict_int(rle["w"], "w")
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid RLE dimensions: h={h}, w={w}")
    counts = rle["counts"]
    if not isinstance(counts, (list, tuple)):
        raise ValueError(f"Invalid RLE counts: expected list/tuple, got {type(counts).__name__}")
    total = h * w
    out = np.zeros(total, dtype=bool)
    pos = 0
    val = False
    for run in counts:
        c = _require_strict_int(run, "run")
        if c < 0:
            raise ValueError(f"Invalid negative RLE run length: {c}")
        if pos + c > total:
            raise ValueError(f"RLE overflow: pos={pos} + run={c} > total={total}")
        if val and c > 0:
            out[pos:pos + c] = True
        pos += c
        val = not val
    if pos != total:
        raise ValueError(f"RLE coverage mismatch: decoded {pos} pixels != expected {total}")
    return out.reshape(h, w)


# ---------------------------------------------------------------------------
# Pure-RGB FK RobotPixels Exclusion & Centroid Extraction
# ---------------------------------------------------------------------------


def extract_non_robot_centroid(
    mask: Optional[np.ndarray],
    robot_mask: Optional[np.ndarray] = None,
    *,
    min_area_px: int = 25,
    max_area_frac: float = 0.35,
    max_robot_overlap: float = 0.35,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[int, int, int, int]], int, float, str]:
    """Subtract own-arm FK `RobotPixels` from a tracked mask and return median centroid + bbox.

    Returns `(centroid_uv, bbox_xyxy, clean_area_px, robot_overlap_frac, reason)`.
    """
    if mask is None:
        return None, None, 0, 0.0, "empty_mask"
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.size == 0:
        return None, None, 0, 0.0, "invalid_mask_shape"
    h, w = m.shape
    raw_area = int(np.count_nonzero(m))
    if raw_area < max(1, int(min_area_px)):
        return None, None, 0, 0.0, "mask_too_small"
    if raw_area > int(float(max_area_frac) * h * w):
        return None, None, raw_area, 0.0, "mask_too_large"

    clean = m
    rob_overlap = 0.0
    if robot_mask is not None:
        rm = np.asarray(robot_mask, dtype=bool)
        if rm.ndim != 2 or rm.shape != (h, w):
            return None, None, 0, 1.0, "invalid_robot_mask_shape"
        rob_overlap = float(np.count_nonzero(m & rm)) / float(max(1, raw_area))
        if rob_overlap > float(max_robot_overlap):
            return None, None, 0, rob_overlap, "robot_occluded"
        clean = m & ~rm

    ys, xs = np.nonzero(clean)
    clean_area = int(xs.size)
    if clean_area < max(1, int(min_area_px)):
        return None, None, clean_area, rob_overlap, "clean_area_too_small"

    cu = float(np.median(xs))
    cv = float(np.median(ys))
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return (cu, cv), bbox, clean_area, rob_overlap, "ok"


def _encode_rgb_b64(rgb: np.ndarray, *, jpeg_quality: int = 92) -> str:
    arr = np.asarray(rgb, dtype=np.uint8)[:, :, :3]
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ValueError("Failed to JPEG-encode RGB frame for checkpoint tracker")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def validate_loopback_tracker_url(url: str) -> Tuple[str, int]:
    """Validate that the tracker sidecar URL strictly points to local loopback HTTP."""
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme != "http":
        raise ValueError(f"Checkpoint tracker URL must use http:// loopback, got scheme={parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"Checkpoint tracker URL must bind loopback only, got host={host!r}")
    port = int(parsed.port or 80)
    if port <= 0 or port > 65535:
        raise ValueError(f"Invalid checkpoint tracker port: {port}")
    return host, port


# ---------------------------------------------------------------------------
# Persistent Loopback HTTP Client (`TCP_NODELAY`, Circuit Breaker, Fail-Open)
# ---------------------------------------------------------------------------


class Sam3TrackerHTTPClient:
    """Clean-room loopback HTTP client for an external SAM3 `track_step()` sidecar service.

    Uses a persistent `http.client.HTTPConnection` with `TCP_NODELAY` (eliminating 40ms Nagle
    delays) and an automatic fail-open circuit breaker so offline sidecars cost <0.1ms.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_TRACKER_SIDECAR_URL,
        *,
        timeout_s: float = 1.50,
        occlusion_score_thresh: float = 0.50,
        min_area_px: int = 25,
        max_area_frac: float = 0.35,
        max_robot_overlap: float = 0.35,
        jpeg_quality: int = 92,
        max_consecutive_errors: int = 3,
        circuit_cooldown_s: float = 10.0,
    ) -> None:
        self._host, self._port = validate_loopback_tracker_url(base_url)
        self.base_url = f"http://{self._host}:{self._port}"
        self.timeout_s = max(0.02, float(timeout_s))
        self.occlusion_score_thresh = float(occlusion_score_thresh)
        self.min_area_px = max(1, int(min_area_px))
        self.max_area_frac = float(max_area_frac)
        self.max_robot_overlap = float(max_robot_overlap)
        self.jpeg_quality = max(60, min(100, int(jpeg_quality)))
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.circuit_cooldown_s = max(0.5, float(circuit_cooldown_s))

        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._consecutive_errors: int = 0
        self._circuit_open_until: float = 0.0

    def close(self) -> None:
        with self._lock:
            self._close_conn_locked()

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _ensure_conn_locked(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            self._conn = conn
        return self._conn

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        bypass_circuit: bool = False,
        allow_retry: Optional[bool] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        now = time.monotonic()
        # Codex P1-3: NEVER blindly replay stateful POST mutations (`/track/init`, `/track/step`)
        # after an ambiguous transport disconnect; allow keep-alive retry only for idempotent calls.
        eff_allow_retry = (
            bool(allow_retry)
            if allow_retry is not None
            else (str(method).upper() == "GET" or str(path) == "/track/reset")
        )
        max_attempts = 2 if eff_allow_retry else 1
        with self._lock:
            if not bypass_circuit and now < self._circuit_open_until:
                raise ConnectionError("tracker_circuit_open")
            body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else b""
            headers = {"Connection": "keep-alive"}
            if payload is not None:
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(len(body_bytes))

            last_exc: Optional[Exception] = None
            for attempt in range(max_attempts):
                try:
                    conn = self._ensure_conn_locked()
                    conn.request(method, path, body=body_bytes if payload is not None else None, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    status = int(resp.status)
                    data = json.loads(raw.decode("utf-8")) if raw else {}
                    if status >= 500:
                        if not bypass_circuit:
                            self._consecutive_errors += 1
                            if self._consecutive_errors >= self.max_consecutive_errors:
                                self._circuit_open_until = time.monotonic() + self.circuit_cooldown_s
                    elif not bypass_circuit:
                        # Only non-bypass healthy (<500) responses reset the circuit breaker.
                        self._consecutive_errors = 0
                        self._circuit_open_until = 0.0
                    return status, data if isinstance(data, dict) else {}
                except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError) as exc:
                    last_exc = exc
                    self._close_conn_locked()
                    if attempt + 1 < max_attempts:
                        continue
                except Exception as exc:
                    last_exc = exc
                    self._close_conn_locked()
                    break

            if not bypass_circuit:
                self._consecutive_errors += 1
                if self._consecutive_errors >= self.max_consecutive_errors:
                    self._circuit_open_until = time.monotonic() + self.circuit_cooldown_s
            raise ConnectionError(f"tracker_rpc_failed: {type(last_exc).__name__}: {last_exc}")

    def _parse_track_response(
        self,
        track_id: str,
        data: Mapping[str, Any],
        *,
        robot_mask: Optional[np.ndarray],
        latency_ms: float,
        expected_hw: Optional[Tuple[int, int]] = None,
    ) -> MaskTrackObservation:
        if not bool(data.get("ok", False)):
            return MaskTrackObservation(
                track_id=track_id,
                frame_idx=int(data.get("frame_idx", -1) or -1),
                ok=False,
                latency_ms=round(latency_ms, 2),
                backend="sam3_tracker_http",
                reason=str(data.get("error") or data.get("reason") or "server_not_ok"),
            )

        frame_idx = int(data.get("frame_idx", 0) or 0)
        obj_score = float(data.get("object_score", 0.0) or 0.0)
        iou_score = float(data.get("iou_score", 0.0) or 0.0)
        encode_ms = float(data.get("encode_ms", 0.0) or 0.0)
        step_ms = float(data.get("track_step_ms", 0.0) or 0.0)

        if obj_score < self.occlusion_score_thresh:
            return MaskTrackObservation(
                track_id=track_id,
                frame_idx=frame_idx,
                ok=True,
                centroid_uv=None,
                bbox_xyxy=None,
                mask_area_px=0,
                object_score=round(obj_score, 4),
                iou_score=round(iou_score, 4),
                occluded=True,
                robot_overlap_frac=0.0,
                latency_ms=round(latency_ms, 2),
                encode_ms=round(encode_ms, 2),
                track_step_ms=round(step_ms, 2),
                backend="sam3_tracker_http",
                reason="low_object_score_occluded",
            )

        mask_rle = data.get("mask_rle")
        if mask_rle is not None:
            try:
                mask = rle_to_mask(mask_rle)
            except Exception:
                return MaskTrackObservation(
                    track_id=track_id,
                    frame_idx=frame_idx,
                    ok=False,
                    latency_ms=round(latency_ms, 2),
                    encode_ms=round(encode_ms, 2),
                    track_step_ms=round(step_ms, 2),
                    backend="sam3_tracker_http",
                    reason="malformed_mask_rle",
                )
            if expected_hw is not None and mask.shape != expected_hw:
                return MaskTrackObservation(
                    track_id=track_id,
                    frame_idx=frame_idx,
                    ok=False,
                    latency_ms=round(latency_ms, 2),
                    encode_ms=round(encode_ms, 2),
                    track_step_ms=round(step_ms, 2),
                    backend="sam3_tracker_http",
                    reason="mask_shape_mismatch",
                )
            centroid_uv, bbox_xyxy, area_px, rob_ov, reason = extract_non_robot_centroid(
                mask,
                robot_mask,
                min_area_px=self.min_area_px,
                max_area_frac=self.max_area_frac,
                max_robot_overlap=self.max_robot_overlap,
            )
            occluded = centroid_uv is None
            return MaskTrackObservation(
                track_id=track_id,
                frame_idx=frame_idx,
                ok=True,
                centroid_uv=centroid_uv,
                bbox_xyxy=bbox_xyxy,
                mask_area_px=area_px,
                object_score=round(obj_score, 4),
                iou_score=round(iou_score, 4),
                occluded=occluded,
                robot_overlap_frac=round(rob_ov, 4),
                latency_ms=round(latency_ms, 2),
                encode_ms=round(encode_ms, 2),
                track_step_ms=round(step_ms, 2),
                backend="sam3_tracker_http",
                reason=reason,
            )

        # Fail closed when robot_mask check was requested but server omitted mask_rle.
        if robot_mask is not None:
            return MaskTrackObservation(
                track_id=track_id,
                frame_idx=frame_idx,
                ok=False,
                latency_ms=round(latency_ms, 2),
                encode_ms=round(encode_ms, 2),
                track_step_ms=round(step_ms, 2),
                backend="sam3_tracker_http",
                reason="missing_mask_rle_for_robot_check",
            )

        # Fallback when server returns summary centroid without RLE (only safe if no robot_mask needed)
        c_raw = data.get("centroid_uv")
        centroid_uv = (float(c_raw[0]), float(c_raw[1])) if isinstance(c_raw, (list, tuple)) and len(c_raw) >= 2 else None
        b_raw = data.get("bbox_xyxy")
        bbox_xyxy = (
            (int(b_raw[0]), int(b_raw[1]), int(b_raw[2]), int(b_raw[3]))
            if isinstance(b_raw, (list, tuple)) and len(b_raw) >= 4
            else None
        )
        area_px = int(data.get("mask_area_px", 0) or 0)
        occluded = centroid_uv is None or area_px < self.min_area_px
        return MaskTrackObservation(
            track_id=track_id,
            frame_idx=frame_idx,
            ok=True,
            centroid_uv=centroid_uv,
            bbox_xyxy=bbox_xyxy,
            mask_area_px=area_px,
            object_score=round(obj_score, 4),
            iou_score=round(iou_score, 4),
            occluded=occluded,
            robot_overlap_frac=0.0,
            latency_ms=round(latency_ms, 2),
            encode_ms=round(encode_ms, 2),
            track_step_ms=round(step_ms, 2),
            backend="sam3_tracker_http",
            reason="ok" if not occluded else "empty_centroid",
        )

    def init_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        init_uv: Optional[Tuple[float, float]] = None,
        init_bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
        init_mask: Optional[np.ndarray] = None,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
    ) -> MaskTrackObservation:
        t0 = time.perf_counter()
        try:
            rgb_hw = (int(rgb.shape[0]), int(rgb.shape[1])) if getattr(rgb, "ndim", 0) >= 2 else None
            payload: Dict[str, Any] = {
                "track_id": str(track_id),
                "image_b64": _encode_rgb_b64(rgb, jpeg_quality=self.jpeg_quality),
                "return_mask": True,
            }
            if robot_mask is not None:
                # Send compact FK RobotPixels RLE so server gates conditioning memory writes
                # BEFORE committing arm-occluded init masks (Codex #2/#4 P0-E).
                payload["robot_mask_rle"] = mask_to_rle(robot_mask)
            if image_id:
                payload["image_id"] = str(image_id)
            if frame_id is not None:
                payload["frame_id"] = int(frame_id)
            if sim_step is not None:
                payload["sim_step"] = int(sim_step)
            if init_mask is not None:
                payload["mask_rle"] = mask_to_rle(init_mask)
            if init_uv is not None:
                payload["point_uv"] = [float(init_uv[0]), float(init_uv[1])]
            if init_bbox_xyxy is not None:
                payload["bbox_xyxy"] = [int(v) for v in init_bbox_xyxy[:4]]
            status, data = self._request_json("POST", "/track/init", payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200:
                return MaskTrackObservation(
                    track_id=str(track_id),
                    frame_idx=0,
                    ok=False,
                    latency_ms=round(dt_ms, 2),
                    backend="sam3_tracker_http",
                    reason=f"http_{status}:{data.get('error', '')}",
                )
            return self._parse_track_response(
                str(track_id), data, robot_mask=robot_mask, latency_ms=dt_ms, expected_hw=rgb_hw
            )
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return MaskTrackObservation(
                track_id=str(track_id),
                frame_idx=0,
                ok=False,
                latency_ms=round(dt_ms, 2),
                backend="unavailable",
                reason=str(exc)[:120],
            )

    def step_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
    ) -> MaskTrackObservation:
        t0 = time.perf_counter()
        try:
            rgb_hw = (int(rgb.shape[0]), int(rgb.shape[1])) if getattr(rgb, "ndim", 0) >= 2 else None
            payload: Dict[str, Any] = {
                "track_id": str(track_id),
                "image_b64": _encode_rgb_b64(rgb, jpeg_quality=self.jpeg_quality),
                "return_mask": robot_mask is not None,
            }
            if robot_mask is not None:
                # Send compact FK RobotPixels RLE so server gates memory-bank writes BEFORE
                # committing arm-occluded masks into `non_cond_frame_outputs` (Codex P0-E).
                payload["robot_mask_rle"] = mask_to_rle(robot_mask)
            if image_id:
                payload["image_id"] = str(image_id)
            if frame_id is not None:
                payload["frame_id"] = int(frame_id)
            if sim_step is not None:
                payload["sim_step"] = int(sim_step)
            status, data = self._request_json("POST", "/track/step", payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200:
                return MaskTrackObservation(
                    track_id=str(track_id),
                    frame_idx=-1,
                    ok=False,
                    latency_ms=round(dt_ms, 2),
                    backend="sam3_tracker_http",
                    reason=f"http_{status}:{data.get('error', '')}",
                )
            return self._parse_track_response(
                str(track_id), data, robot_mask=robot_mask, latency_ms=dt_ms, expected_hw=rgb_hw
            )
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return MaskTrackObservation(
                track_id=str(track_id),
                frame_idx=-1,
                ok=False,
                latency_ms=round(dt_ms, 2),
                backend="unavailable",
                reason=str(exc)[:120],
            )

    def reset_track(self, track_id: Optional[str] = None, *, prefix: Optional[str] = None) -> bool:
        try:
            if prefix:
                payload: Dict[str, Any] = {"prefix": str(prefix)}
            elif track_id is not None:
                payload = {"track_id": str(track_id)}
            else:
                payload = {"all": True}
            # Bypass circuit breaker on reset so episode cleanup NEVER leaks remote tracks,
            # and verify HTTP 200 + `ok: True` acknowledgment (Codex P1-3).
            status, data = self._request_json("POST", "/track/reset", payload, bypass_circuit=True)
            return bool(status == 200 and bool(data.get("ok", False)))
        except Exception:
            return False

    def health(self) -> Dict[str, Any]:
        try:
            status, data = self._request_json("GET", "/health")
            return {"ok": status == 200 and bool(data.get("ok", False)), **data}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:120]}


class LocalCallableCheckpointTracker:
    """In-process pure-RGB adapter for deterministic unit testing and offline replay evaluation.

    Wraps user-supplied `(init_fn, step_fn, reset_fn)` returning `(mask_bool, object_score, iou_score)`
    and runs the exact same FK `RobotPixels` exclusion + occlusion gating as `Sam3TrackerHTTPClient`.
    """

    def __init__(
        self,
        init_fn: Callable[..., Tuple[Optional[np.ndarray], float, float]],
        step_fn: Callable[..., Tuple[Optional[np.ndarray], float, float]],
        reset_fn: Optional[Callable[[Optional[str]], None]] = None,
        *,
        occlusion_score_thresh: float = 0.50,
        min_area_px: int = 25,
        max_area_frac: float = 0.35,
        max_robot_overlap: float = 0.35,
    ) -> None:
        self._init_fn = init_fn
        self._step_fn = step_fn
        self._reset_fn = reset_fn
        self.occlusion_score_thresh = float(occlusion_score_thresh)
        self.min_area_px = max(1, int(min_area_px))
        self.max_area_frac = float(max_area_frac)
        self.max_robot_overlap = float(max_robot_overlap)
        self._frame_counts: Dict[str, int] = {}

    def _build_obs(
        self,
        track_id: str,
        frame_idx: int,
        mask: Optional[np.ndarray],
        obj_score: float,
        iou_score: float,
        robot_mask: Optional[np.ndarray],
        latency_ms: float,
    ) -> MaskTrackObservation:
        if obj_score < self.occlusion_score_thresh:
            return MaskTrackObservation(
                track_id=track_id,
                frame_idx=frame_idx,
                ok=True,
                object_score=round(float(obj_score), 4),
                iou_score=round(float(iou_score), 4),
                occluded=True,
                latency_ms=round(latency_ms, 2),
                backend="local_callable",
                reason="low_object_score_occluded",
            )
        c_uv, bbox, area_px, rob_ov, reason = extract_non_robot_centroid(
            mask,
            robot_mask,
            min_area_px=self.min_area_px,
            max_area_frac=self.max_area_frac,
            max_robot_overlap=self.max_robot_overlap,
        )
        return MaskTrackObservation(
            track_id=track_id,
            frame_idx=frame_idx,
            ok=True,
            centroid_uv=c_uv,
            bbox_xyxy=bbox,
            mask_area_px=area_px,
            object_score=round(float(obj_score), 4),
            iou_score=round(float(iou_score), 4),
            occluded=(c_uv is None),
            robot_overlap_frac=round(rob_ov, 4),
            latency_ms=round(latency_ms, 2),
            backend="local_callable",
            reason=reason,
        )

    def init_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        init_uv: Optional[Tuple[float, float]] = None,
        init_bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
        init_mask: Optional[np.ndarray] = None,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
    ) -> MaskTrackObservation:
        t0 = time.perf_counter()
        _ = frame_id, sim_step
        mask, obj_score, iou_score = self._init_fn(
            track_id, rgb, init_uv=init_uv, init_bbox_xyxy=init_bbox_xyxy, init_mask=init_mask, image_id=image_id
        )
        self._frame_counts[str(track_id)] = 0
        return self._build_obs(
            str(track_id), 0, mask, obj_score, iou_score, robot_mask, (time.perf_counter() - t0) * 1000.0
        )

    def step_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
    ) -> MaskTrackObservation:
        t0 = time.perf_counter()
        _ = frame_id, sim_step
        tid = str(track_id)
        fidx = self._frame_counts.get(tid, 0) + 1
        self._frame_counts[tid] = fidx
        mask, obj_score, iou_score = self._step_fn(tid, rgb, frame_idx=fidx, image_id=image_id)
        return self._build_obs(
            tid, fidx, mask, obj_score, iou_score, robot_mask, (time.perf_counter() - t0) * 1000.0
        )

    def reset_track(self, track_id: Optional[str] = None) -> bool:
        if track_id is None:
            self._frame_counts.clear()
        else:
            self._frame_counts.pop(str(track_id), None)
        if self._reset_fn is not None:
            self._reset_fn(track_id)
        return True

    def health(self) -> Dict[str, Any]:
        return {"ok": True, "backend": "local_callable", "active_tracks": len(self._frame_counts)}


def sigmoid_safe(x: float) -> float:
    """Numerically stable scalar sigmoid for `object_score_logits`."""
    v = float(x)
    if v >= 0.0:
        z = math.exp(-min(v, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(v, -60.0))
    return z / (1.0 + z)
