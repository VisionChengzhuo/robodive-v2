#!/usr/bin/env python3
"""Optional Loopback SAM3 Checkpoint Tracker Sidecar & GPU Profiler (Apache-2.0 clean-room).

Wraps an externally installed `sam3` package and `sam3.pt` checkpoint (which already contains
the 309 `tracker.*` weights via `build_sam3_image_model(..., enable_inst_interactivity=True)`)
to expose stateful `Sam3TrackerBase.track_step()` over local loopback HTTP (`127.0.0.1`).

Design guarantees:
- Zero modifications to upstream `hexashell/` or `services/sam3_server.py`.
- Zero third-party code copied; invokes installed `sam3` runtime APIs lazily only when started.
- Single-episode memory hygiene: bounded sliding-window memory bank per `track_id`, occlusion-
  safe memory gating via `object_score_logits`, and full reset on `POST /track/reset`.
- Optional pinned-CPU `TrunkTap` LRU cache so querying multiple tracks on the same `image_id`
  skips redundant ViT-L image encoding (`track_step` alone runs in ~5-8 ms on A800/L20X).

Usage:
  # Run loopback sidecar server (127.0.0.1 only):
  python -m robodive_v2.sys1.sam3_tracker_sidecar --port 18771 --checkpoint /path/to/sam3.pt

  # Run offline GPU micro-benchmark on synthetic moving/occluded sequence:
  python -m robodive_v2.sys1.sam3_tracker_sidecar --benchmark-synthetic --checkpoint /path/to/sam3.pt
"""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .checkpoint_tracker import (
    DEFAULT_TRACKER_SIDECAR_URL,
    mask_to_rle,
    rle_to_mask,
    sigmoid_safe,
)

DEFAULT_PORT = 18771
DEFAULT_CHECKPOINT = "/m2v_intern/_public_models/facebook/sam3/sam3.pt"
MAX_BODY_BYTES = 32 * 1024 * 1024


def _decode_image_b64(image_b64: str) -> np.ndarray:
    raw = base64.b64decode(image_b64)
    if not raw:
        raise ValueError("Empty image_b64 payload")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode image_b64 payload")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _is_frame_blackout_or_low_var(rgb: np.ndarray, *, min_std: float = 4.0, min_mean: float = 5.0, max_mean: float = 250.0) -> bool:
    """Fast pure-RGB blackout/saturation guard rejecting corrupted frames before memory writes."""
    if rgb is None or rgb.ndim != 3 or rgb.size == 0:
        return True
    sub = rgb[::4, ::4, :3]
    mean_v = float(sub.mean())
    std_v = float(sub.std())
    return bool(std_v < float(min_std) or mean_v < float(min_mean) or mean_v > float(max_mean))


def _summarize_mask(mask: np.ndarray) -> Tuple[Optional[List[float]], Optional[List[int]], int]:
    ys, xs = np.nonzero(mask)
    area = int(xs.size)
    if area == 0:
        return None, None, 0
    return (
        [round(float(np.median(xs)), 2), round(float(np.median(ys)), 2)],
        [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        area,
    )


def _resolve_repo_git_sha() -> Tuple[str, str]:
    """Resolve current repository root and short git SHA for `/health` provenance pinning."""
    repo_root = str(Path(__file__).resolve().parents[2])
    try:
        sha = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", errors="replace").strip()
        if sha:
            return sha, repo_root
    except Exception:
        pass
    return "unknown", repo_root


def _validate_strict_stamp(val: Any, name: str, *, allow_zero: bool = True) -> Tuple[Optional[int], str]:
    """Validate required integer stamp (`frame_id` / `sim_step`), rejecting None, bool, or out-of-range."""
    if val is None:
        return None, f"missing_{name}"
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        return None, f"invalid_{name}"
    iv = int(val)
    if (allow_zero and iv < 0) or (not allow_zero and iv <= 0):
        return None, f"invalid_{name}"
    return iv, "ok"


def validate_tracker_mask_for_memory(
    mask_bool: Optional[np.ndarray],
    *,
    h: int,
    w: int,
    obj_logit: float,
    robot_mask: Optional[np.ndarray],
    min_area_px: int = 25,
    max_area_frac: float = 0.35,
    max_robot_overlap: float = 0.35,
    occlusion_logit_thresh: float = 0.0,
    require_robot_mask: bool = True,
) -> Tuple[bool, str]:
    """Unified pre-memory-write mask/area/score/robot-overlap validator (Codex #4/#5 P0-E).

    Applied identically before BOTH `cond_frame_outputs[0]` (`init_track`) and
    `non_cond_frame_outputs[fidx]` (`step_track`). Strictly fail-closed when `obj_logit` is
    non-finite (`NaN`/`Inf`), or when `robot_mask` is missing or wrong-shaped.
    """
    if mask_bool is None:
        return False, "empty_mask"
    m = np.asarray(mask_bool, dtype=bool)
    if m.ndim != 2 or m.shape != (int(h), int(w)):
        return False, "invalid_mask_shape"
    raw_area = int(np.count_nonzero(m))
    if raw_area < max(1, int(min_area_px)):
        return False, "mask_too_small"
    if raw_area > int(float(max_area_frac) * int(h) * int(w)):
        return False, "mask_too_large"
    logit_f = float(obj_logit)
    if not math.isfinite(logit_f):
        return False, "non_finite_object_score"
    if logit_f < float(occlusion_logit_thresh):
        return False, "low_object_score"
    if robot_mask is None:
        if require_robot_mask:
            return False, "missing_robot_mask"
        return True, "ok"
    rm = np.asarray(robot_mask, dtype=bool)
    if rm.ndim != 2 or rm.shape != (int(h), int(w)):
        return False, "invalid_robot_mask_shape"
    rob_ov = float(np.count_nonzero(m & rm)) / float(max(1, raw_area))
    if rob_ov > float(max_robot_overlap):
        return False, "robot_occluded"
    clean_area = int(np.count_nonzero(m & ~rm))
    if clean_area < max(1, int(min_area_px)):
        return False, "clean_area_too_small"
    return True, "ok"


@dataclass
class _TrackMemoryState:
    track_id: str
    next_frame_idx: int = 0
    last_frame_id: Optional[int] = None
    last_sim_step: Optional[int] = None
    output_dict: Dict[str, Dict[int, Dict[str, Any]]] = field(
        default_factory=lambda: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
    )
    created_ts: float = field(default_factory=time.monotonic)
    last_ts: float = field(default_factory=time.monotonic)


class Sam3TrackerEngine:
    """GPU inference engine invoking `Sam3TrackerBase.track_step()` from `sam3.pt`."""

    def __init__(
        self,
        checkpoint: str,
        *,
        fp32_weights: bool = False,
        cache_images: int = 32,
        max_non_cond_mem: int = 6,
        max_obj_ptrs_keep: int = 16,
        occlusion_logit_thresh: float = 0.0,
        max_robot_overlap_for_mem: float = 0.35,
        stale_track_ttl_s: float = 600.0,
        max_active_tracks: int = 128,
    ) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for Sam3TrackerEngine")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self._torch = torch
        self._F = F
        self.checkpoint = str(checkpoint)
        self.max_non_cond_mem = max(1, int(max_non_cond_mem))
        self.max_obj_ptrs_keep = max(self.max_non_cond_mem, int(max_obj_ptrs_keep))
        self.occlusion_logit_thresh = float(occlusion_logit_thresh)
        self.max_robot_overlap_for_mem = float(max_robot_overlap_for_mem)
        self.stale_track_ttl_s = max(30.0, float(stale_track_ttl_s))
        self.max_active_tracks = max(4, int(max_active_tracks))
        self.cache_cap = max(0, int(cache_images))

        model = build_sam3_image_model(
            device="cpu",
            checkpoint_path=self.checkpoint,
            load_from_HF=False,
            enable_inst_interactivity=True,
        )
        if not fp32_weights:
            for mod in model.backbone.vision_backbone.modules():
                if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
                    for pname in ("weight", "bias"):
                        p = getattr(mod, pname, None)
                        if p is not None and p.dtype == torch.float32:
                            p.data = p.data.to(torch.bfloat16)
                elif isinstance(mod, nn.MultiheadAttention):
                    for pname in ("in_proj_weight", "in_proj_bias"):
                        p = getattr(mod, pname, None)
                        if p is not None and p.dtype == torch.float32:
                            p.data = p.data.to(torch.bfloat16)

        # Keep text/detector-only heads on CPU; move ONLY vision_backbone + tracker onto CUDA
        # to save ~1.0 GB VRAM when co-located with gpuw2 + SAM3 server.
        model.backbone.vision_backbone.to("cuda")
        model.inst_interactive_predictor.model.to("cuda")
        model.eval()

        # Lightweight trunk tap so identical `image_id` frames reuse ViT-L features (<1ms replay).
        class _TrunkTap(nn.Module):
            def __init__(self, trunk: nn.Module) -> None:
                super().__init__()
                self.trunk = trunk
                self.record = False
                self.recorded: Optional[List[Any]] = None
                self.replay: Optional[List[Any]] = None

            def forward(self, x: Any) -> Any:
                if self.replay is not None:
                    return self.replay
                out = self.trunk(x)
                if self.record:
                    self.recorded = out
                return out

        neck = model.backbone.vision_backbone
        self._tap = _TrunkTap(neck.trunk)
        neck.trunk = self._tap

        self.model = model
        self.proc = Sam3Processor(model, device="cuda", confidence_threshold=0.0)
        self.tracker = model.inst_interactive_predictor.model
        self.tracker.eval()
        self.image_size = int(getattr(self.tracker, "image_size", 1008))
        self.gpu_name = str(torch.cuda.get_device_name(0))
        self.git_sha, self.repo_root = _resolve_repo_git_sha()
        self.min_area_px = 25
        self.max_area_frac = 0.35

        self._lock = threading.Lock()
        self._trunk_cache: OrderedDict[str, Tuple[List[Any], int, int]] = OrderedDict()
        self._blank_tensors: Dict[Tuple[int, int], Any] = {}
        self._tracks: Dict[str, _TrackMemoryState] = {}
        # Monotonic high-water `(last_frame_id, last_sim_step)` per `track_id` (Codex #5 P0-E)
        # prevents stale same-ID re-initialization `(1, 1)` from overwriting newer memory `(30, 30)`.
        self._track_high_water: Dict[str, Tuple[int, int]] = {}

    def _autocast(self) -> Any:
        return self._torch.autocast("cuda", dtype=self._torch.bfloat16, cache_enabled=False)

    def _encode_backbone_features(
        self, rgb: np.ndarray, *, image_id: Optional[str] = None
    ) -> Tuple[List[Any], List[Any], List[Tuple[int, int]], int, int, float]:
        torch = self._torch
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        t0 = time.perf_counter()

        cached = self._trunk_cache.get(image_id) if (image_id and self.cache_cap > 0) else None
        if cached is not None:
            self._trunk_cache.move_to_end(image_id)  # type: ignore[arg-type]
            trunk_cpu, ch, cw = cached
            key = (ch, cw)
            if key not in self._blank_tensors:
                self._blank_tensors[key] = torch.zeros((3, ch, cw), dtype=torch.uint8, device="cuda")
            self._tap.replay = [t.to("cuda", non_blocking=True) for t in trunk_cpu]
            try:
                state = self.proc.set_image(self._blank_tensors[key])
            finally:
                self._tap.replay = None
            h, w = ch, cw
        else:
            self._tap.record = bool(image_id and self.cache_cap > 0)
            try:
                rgb_chw = torch.from_numpy(np.ascontiguousarray(rgb[:, :, :3])).permute(2, 0, 1)
                state = self.proc.set_image(rgb_chw)
                if image_id and self.cache_cap > 0 and self._tap.recorded is not None:
                    pinned = []
                    for t in self._tap.recorded:
                        tb = t.to(torch.bfloat16)
                        buf = torch.empty_strided(tb.size(), tb.stride(), dtype=tb.dtype, pin_memory=True)
                        buf.copy_(tb)
                        pinned.append(buf)
                    self._trunk_cache[image_id] = (pinned, h, w)
                    while len(self._trunk_cache) > self.cache_cap:
                        self._trunk_cache.popitem(last=False)
            finally:
                self._tap.record = False
                self._tap.recorded = None

        sam2_bb = state["backbone_out"]["sam2_backbone_out"]
        _, vision_feats, vision_pos_embeds, feat_sizes = self.tracker._prepare_backbone_features(sam2_bb)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        return vision_feats, vision_pos_embeds, feat_sizes, h, w, encode_ms

    @staticmethod
    def _compact_mem_entry(out: Mapping[str, Any], *, keep_spatial_mem: bool = True) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "pred_masks": out["pred_masks"],
            "obj_ptr": out["obj_ptr"],
            "object_score_logits": out["object_score_logits"],
        }
        if keep_spatial_mem:
            rec["maskmem_features"] = out.get("maskmem_features")
            rec["maskmem_pos_enc"] = out.get("maskmem_pos_enc")
        return rec

    def _prune_track_memory(self, st: _TrackMemoryState, current_idx: int) -> None:
        nc = st.output_dict["non_cond_frame_outputs"]
        if not nc:
            return
        spatial_cutoff = current_idx - self.max_non_cond_mem
        ptr_cutoff = current_idx - self.max_obj_ptrs_keep
        for fidx in list(nc.keys()):
            if fidx < ptr_cutoff:
                nc.pop(fidx, None)
            elif fidx <= spatial_cutoff and "maskmem_features" in nc[fidx]:
                nc[fidx] = self._compact_mem_entry(nc[fidx], keep_spatial_mem=False)

    def _decode_pred_mask(self, low_res_logits: Any, orig_h: int, orig_w: int) -> np.ndarray:
        up = self._F.interpolate(
            low_res_logits.float(),
            size=(int(orig_h), int(orig_w)),
            mode="bilinear",
            align_corners=False,
        )
        return (up[0, 0] > 0.0).cpu().numpy()

    def _evict_stale_tracks_locked(self, now_ts: float) -> None:
        cutoff = now_ts - self.stale_track_ttl_s
        for tid in [k for k, st in self._tracks.items() if st.last_ts < cutoff]:
            self._tracks.pop(tid, None)
        while len(self._tracks) > self.max_active_tracks:
            oldest = min(self._tracks.items(), key=lambda kv: kv[1].last_ts)[0]
            self._tracks.pop(oldest, None)

    def init_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        point_uv: Optional[Sequence[float]] = None,
        bbox_xyxy: Optional[Sequence[float]] = None,
        init_mask: Optional[np.ndarray] = None,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
        return_mask: bool = True,
    ) -> Dict[str, Any]:
        torch = self._torch
        tid = str(track_id)
        if _is_frame_blackout_or_low_var(rgb):
            return {"ok": False, "track_id": tid, "frame_idx": 0, "error": "invalid_blackout_frame"}
        fid_in, fid_err = _validate_strict_stamp(frame_id, "frame_id", allow_zero=True)
        if fid_in is None:
            return {"ok": False, "track_id": tid, "frame_idx": 0, "error": fid_err}
        step_in, step_err = _validate_strict_stamp(sim_step, "sim_step", allow_zero=True)
        if step_in is None:
            return {"ok": False, "track_id": tid, "frame_idx": 0, "error": step_err}
        h_in, w_in = int(rgb.shape[0]), int(rgb.shape[1])
        if robot_mask is None:
            return {"ok": False, "track_id": tid, "frame_idx": 0, "error": "missing_robot_mask"}
        rm_in = np.asarray(robot_mask, dtype=bool)
        if rm_in.ndim != 2 or rm_in.shape != (h_in, w_in):
            return {"ok": False, "track_id": tid, "frame_idx": 0, "error": "invalid_robot_mask_shape"}
        with self._lock, torch.inference_mode(), self._autocast():
            # Codex #5 P0-E: reject stale same-ID re-initialization with non-increasing (frame_id, sim_step)
            # BEFORE overwriting newer track memory!
            existing = self._tracks.get(tid)
            hw_map = getattr(self, "_track_high_water", None)
            prev_hw = hw_map.get(tid) if isinstance(hw_map, dict) else None
            if existing is not None:
                if (existing.last_frame_id is not None and fid_in <= existing.last_frame_id) or (
                    existing.last_sim_step is not None and step_in <= existing.last_sim_step
                ):
                    return {"ok": False, "track_id": tid, "frame_idx": 0, "error": "stale_reinit_non_monotonic"}
            if prev_hw is not None and (fid_in <= prev_hw[0] or step_in <= prev_hw[1]):
                return {"ok": False, "track_id": tid, "frame_idx": 0, "error": "stale_reinit_non_monotonic"}

            vision_feats, vision_pos_embeds, feat_sizes, h, w, encode_ms = self._encode_backbone_features(
                rgb, image_id=image_id
            )
            st = _TrackMemoryState(
                track_id=tid,
                next_frame_idx=0,
                last_frame_id=fid_in,
                last_sim_step=step_in,
            )
            point_inputs = None
            mask_inputs = None

            if init_mask is not None:
                m_t = torch.from_numpy(np.asarray(init_mask, dtype=np.float32))[None, None].to("cuda")
                if m_t.shape[-2:] != (self.image_size, self.image_size):
                    m_t = self._F.interpolate(
                        m_t,
                        size=(self.image_size, self.image_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                mask_inputs = (m_t > 0.5).float()
            elif bbox_xyxy is not None and len(bbox_xyxy) >= 4:
                sx = float(self.image_size) / float(max(1, w))
                sy = float(self.image_size) / float(max(1, h))
                coords = torch.tensor(
                    [[[float(bbox_xyxy[0]) * sx, float(bbox_xyxy[1]) * sy],
                      [float(bbox_xyxy[2]) * sx, float(bbox_xyxy[3]) * sy]]],
                    dtype=torch.float32,
                    device="cuda",
                )
                labels = torch.tensor([[2, 3]], dtype=torch.int32, device="cuda")
                point_inputs = {"point_coords": coords, "point_labels": labels}
            elif point_uv is not None and len(point_uv) >= 2:
                sx = float(self.image_size) / float(max(1, w))
                sy = float(self.image_size) / float(max(1, h))
                coords = torch.tensor(
                    [[[float(point_uv[0]) * sx, float(point_uv[1]) * sy]]],
                    dtype=torch.float32,
                    device="cuda",
                )
                labels = torch.tensor([[1]], dtype=torch.int32, device="cuda")
                point_inputs = {"point_coords": coords, "point_labels": labels}
            else:
                raise ValueError("init_track requires one of mask_rle, bbox_xyxy, or point_uv")

            t_step0 = time.perf_counter()
            out = self.tracker.track_step(
                frame_idx=0,
                is_init_cond_frame=True,
                current_vision_feats=vision_feats,
                current_vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                image=None,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                output_dict=st.output_dict,
                num_frames=1,
                run_mem_encoder=True,
            )
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step0) * 1000.0

            mask_bool = self._decode_pred_mask(out["pred_masks"], h, w)
            obj_logit = float(out["object_score_logits"].reshape(-1)[0].item())
            obj_score = sigmoid_safe(obj_logit) if math.isfinite(obj_logit) else 0.0
            raw_iou = float(out["iou_score"].reshape(-1)[0].item()) if "iou_score" in out else 1.0
            iou_score = raw_iou if math.isfinite(raw_iou) else 0.0

            # Unified pre-conditioning-memory mask/area/score/robot-overlap validation (Codex #4/#5 P0-E):
            # strictly fail-closed BEFORE committing `cond_frame_outputs[0]` to `self._tracks`.
            ok_mem, mem_reason = validate_tracker_mask_for_memory(
                mask_bool,
                h=h,
                w=w,
                obj_logit=obj_logit,
                robot_mask=rm_in,
                min_area_px=self.min_area_px,
                max_area_frac=self.max_area_frac,
                max_robot_overlap=self.max_robot_overlap_for_mem,
                occlusion_logit_thresh=self.occlusion_logit_thresh,
                require_robot_mask=True,
            )
            if not ok_mem:
                return {"ok": False, "track_id": tid, "frame_idx": 0, "error": f"init_rejected:{mem_reason}"}

            st.output_dict["cond_frame_outputs"][0] = self._compact_mem_entry(out, keep_spatial_mem=True)
            st.next_frame_idx = 1
            now_ts = time.monotonic()
            st.last_ts = now_ts
            self._tracks[tid] = st
            if isinstance(hw_map, dict):
                hw_map[tid] = (fid_in, step_in)
            self._evict_stale_tracks_locked(now_ts)

            centroid_uv, bbox, area = _summarize_mask(mask_bool)

            resp: Dict[str, Any] = {
                "ok": True,
                "track_id": tid,
                "frame_idx": 0,
                "object_score": round(obj_score, 4),
                "object_score_logit": round(obj_logit, 4),
                "iou_score": round(iou_score, 4),
                "centroid_uv": centroid_uv,
                "bbox_xyxy": bbox,
                "mask_area_px": area,
                "mem_admitted": True,
                "mem_reason": "ok",
                "encode_ms": round(encode_ms, 2),
                "track_step_ms": round(step_ms, 2),
                "total_ms": round(encode_ms + step_ms, 2),
            }
            if return_mask:
                resp["mask_rle"] = mask_to_rle(mask_bool)
            return resp

    def step_track(
        self,
        track_id: str,
        rgb: np.ndarray,
        *,
        robot_mask: Optional[np.ndarray] = None,
        image_id: Optional[str] = None,
        frame_id: Optional[int] = None,
        sim_step: Optional[int] = None,
        return_mask: bool = True,
    ) -> Dict[str, Any]:
        torch = self._torch
        tid = str(track_id)
        if _is_frame_blackout_or_low_var(rgb):
            return {"ok": False, "track_id": tid, "frame_idx": -1, "error": "invalid_blackout_frame"}
        fid_in, fid_err = _validate_strict_stamp(frame_id, "frame_id", allow_zero=True)
        if fid_in is None:
            return {"ok": False, "track_id": tid, "frame_idx": -1, "error": fid_err}
        step_in, step_err = _validate_strict_stamp(sim_step, "sim_step", allow_zero=False)
        if step_in is None:
            return {"ok": False, "track_id": tid, "frame_idx": -1, "error": step_err}
        h_in, w_in = int(rgb.shape[0]), int(rgb.shape[1])
        rm_in: Optional[np.ndarray] = None
        if robot_mask is not None:
            rm_in = np.asarray(robot_mask, dtype=bool)
            if rm_in.ndim != 2 or rm_in.shape != (h_in, w_in):
                return {"ok": False, "track_id": tid, "frame_idx": -1, "error": "invalid_robot_mask_shape"}
        with self._lock, torch.inference_mode(), self._autocast():
            now_ts = time.monotonic()
            self._evict_stale_tracks_locked(now_ts)
            st = self._tracks.get(tid)
            if st is None:
                return {"ok": False, "track_id": tid, "error": "unknown_track_id"}
            # Strictly enforce required, monotonically increasing frame_id & sim_step
            # BEFORE running track_step / memory write (Codex #5 P0-E).
            if st.last_frame_id is not None and fid_in <= st.last_frame_id:
                return {"ok": False, "track_id": tid, "frame_idx": -1, "error": "non_monotonic_frame_id"}
            if st.last_sim_step is not None and step_in <= st.last_sim_step:
                return {"ok": False, "track_id": tid, "frame_idx": -1, "error": "non_monotonic_sim_step"}

            vision_feats, vision_pos_embeds, feat_sizes, h, w, encode_ms = self._encode_backbone_features(
                rgb, image_id=image_id
            )
            fidx = st.next_frame_idx
            t_step0 = time.perf_counter()
            out = self.tracker.track_step(
                frame_idx=fidx,
                is_init_cond_frame=False,
                current_vision_feats=vision_feats,
                current_vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                image=None,
                point_inputs=None,
                mask_inputs=None,
                output_dict=st.output_dict,
                num_frames=fidx + 1,
                run_mem_encoder=True,
            )
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t_step0) * 1000.0

            obj_logit = float(out["object_score_logits"].reshape(-1)[0].item())
            logit_finite = math.isfinite(obj_logit)
            obj_score = sigmoid_safe(obj_logit) if logit_finite else 0.0
            raw_iou = float(out["iou_score"].reshape(-1)[0].item()) if "iou_score" in out else obj_score
            iou_score = raw_iou if math.isfinite(raw_iou) else 0.0
            mask_bool = self._decode_pred_mask(out["pred_masks"], h, w)
            # Unified pre-memory-write validation (Codex #4/#5 P0-E): rejects NaN/Inf logits,
            # missing/wrong-shaped robot masks, and out-of-range areas before memory admission.
            ok_mem, mem_reason = validate_tracker_mask_for_memory(
                mask_bool,
                h=h,
                w=w,
                obj_logit=obj_logit,
                robot_mask=rm_in,
                min_area_px=self.min_area_px,
                max_area_frac=self.max_area_frac,
                max_robot_overlap=self.max_robot_overlap_for_mem,
                occlusion_logit_thresh=self.occlusion_logit_thresh,
                require_robot_mask=True,
            )
            if ok_mem:
                st.output_dict["non_cond_frame_outputs"][fidx] = self._compact_mem_entry(out, keep_spatial_mem=True)
                self._prune_track_memory(st, fidx)
            st.next_frame_idx = fidx + 1
            st.last_frame_id = fid_in
            st.last_sim_step = step_in
            hw_map = getattr(self, "_track_high_water", None)
            if isinstance(hw_map, dict):
                hw_map[tid] = (fid_in, step_in)
            st.last_ts = time.monotonic()

            centroid_uv, bbox, area = _summarize_mask(mask_bool)
            resp: Dict[str, Any] = {
                "ok": True,
                "track_id": tid,
                "frame_idx": fidx,
                "object_score": round(obj_score, 4),
                "object_score_logit": round(obj_logit, 4) if logit_finite else None,
                "iou_score": round(iou_score, 4),
                "centroid_uv": centroid_uv,
                "bbox_xyxy": bbox,
                "mask_area_px": area,
                "mem_admitted": ok_mem,
                "mem_reason": mem_reason,
                "encode_ms": round(encode_ms, 2),
                "track_step_ms": round(step_ms, 2),
                "total_ms": round(encode_ms + step_ms, 2),
            }
            if return_mask:
                resp["mask_rle"] = mask_to_rle(mask_bool)
            return resp

    def reset_track(self, track_id: Optional[str] = None, *, prefix: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            hw_map = getattr(self, "_track_high_water", None)
            if prefix:
                pfx = str(prefix)
                matched = [k for k in self._tracks if k.startswith(pfx)]
                for k in matched:
                    self._tracks.pop(k, None)
                if isinstance(hw_map, dict):
                    for k in [hk for hk in hw_map if hk.startswith(pfx)]:
                        hw_map.pop(k, None)
                return {"ok": True, "cleared": len(matched)}
            if track_id is None:
                n = len(self._tracks)
                self._tracks.clear()
                self._trunk_cache.clear()
                if isinstance(hw_map, dict):
                    hw_map.clear()
                return {"ok": True, "cleared": n}
            existed = self._tracks.pop(str(track_id), None) is not None
            if isinstance(hw_map, dict):
                hw_map.pop(str(track_id), None)
            return {"ok": True, "cleared": 1 if existed else 0}

    def warm_up(self, *, size: int = 512) -> float:
        """Run one dummy init + step + reset before serving HTTP to eliminate cold CUDA compile spikes."""
        t0 = time.perf_counter()
        dummy = np.full((size, size, 3), 128, dtype=np.uint8)
        cv2.circle(dummy, (size // 2, size // 2), 24, (210, 60, 40), -1)
        zero_rm = np.zeros((size, size), dtype=bool)
        self.init_track(
            "__warmup__",
            dummy,
            point_uv=[float(size // 2), float(size // 2)],
            robot_mask=zero_rm,
            frame_id=0,
            sim_step=0,
            return_mask=False,
        )
        self.step_track("__warmup__", dummy, robot_mask=zero_rm, frame_id=1, sim_step=1, return_mask=False)
        self.reset_track("__warmup__")
        return round((time.perf_counter() - t0) * 1000.0, 1)

    def health(self) -> Dict[str, Any]:
        torch = self._torch
        with self._lock:
            self._evict_stale_tracks_locked(time.monotonic())
            return {
                "ok": True,
                "git_sha": self.git_sha,
                "repo_root": self.repo_root,
                "gpu_name": self.gpu_name,
                "active_tracks": len(self._tracks),
                "max_active_tracks": self.max_active_tracks,
                "cached_images": len(self._trunk_cache),
                "torch_alloc_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                "torch_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
            }


def create_tracker_http_server(
    engine: Any,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Create a loopback `ThreadingHTTPServer` serving `/track/{init,step,reset}` and `/health`."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 120

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            cl = int(self.headers.get("Content-Length", "0") or "0")
            if cl <= 0:
                return {}
            if cl > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            raw = self.rfile.read(cl)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                payload = dict(engine.health())
                if "git_sha" not in payload:
                    sha, repo_root = _resolve_repo_git_sha()
                    payload["git_sha"] = sha
                    payload.setdefault("repo_root", repo_root)
                self._send_json(HTTPStatus.OK, payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown GET {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                if path == "/track/init":
                    rgb = _decode_image_b64(str(body["image_b64"]))
                    init_mask = rle_to_mask(body["mask_rle"]) if body.get("mask_rle") is not None else None
                    rmask = rle_to_mask(body["robot_mask_rle"]) if body.get("robot_mask_rle") is not None else None
                    init_kw: Dict[str, Any] = {
                        "track_id": str(body["track_id"]),
                        "rgb": rgb,
                        "point_uv": body.get("point_uv"),
                        "bbox_xyxy": body.get("bbox_xyxy"),
                        "init_mask": init_mask,
                        "image_id": body.get("image_id"),
                        "return_mask": bool(body.get("return_mask", True)),
                    }
                    if rmask is not None:
                        init_kw["robot_mask"] = rmask
                    if body.get("frame_id") is not None:
                        if isinstance(body["frame_id"], bool):
                            raise ValueError("frame_id must be int")
                        init_kw["frame_id"] = int(body["frame_id"])
                    if body.get("sim_step") is not None:
                        if isinstance(body["sim_step"], bool):
                            raise ValueError("sim_step must be int")
                        init_kw["sim_step"] = int(body["sim_step"])
                    resp = engine.init_track(**init_kw)
                    self._send_json(HTTPStatus.OK, resp)
                    return
                if path == "/track/step":
                    rgb = _decode_image_b64(str(body["image_b64"]))
                    rmask = rle_to_mask(body["robot_mask_rle"]) if body.get("robot_mask_rle") is not None else None
                    step_kw: Dict[str, Any] = {
                        "track_id": str(body["track_id"]),
                        "rgb": rgb,
                        "image_id": body.get("image_id"),
                        "return_mask": bool(body.get("return_mask", True)),
                    }
                    if rmask is not None:
                        step_kw["robot_mask"] = rmask
                    if body.get("frame_id") is not None:
                        if isinstance(body["frame_id"], bool):
                            raise ValueError("frame_id must be int")
                        step_kw["frame_id"] = int(body["frame_id"])
                    if body.get("sim_step") is not None:
                        if isinstance(body["sim_step"], bool):
                            raise ValueError("sim_step must be int")
                        step_kw["sim_step"] = int(body["sim_step"])
                    resp = engine.step_track(**step_kw)
                    self._send_json(HTTPStatus.OK, resp)
                    return
                if path == "/track/reset":
                    if body.get("prefix"):
                        resp = engine.reset_track(prefix=str(body["prefix"]))
                    elif body.get("track_id"):
                        resp = engine.reset_track(str(body["track_id"]))
                    elif body.get("all") is True:
                        resp = engine.reset_track(None)
                    else:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "reset requires explicit track_id, prefix, or all=true"},
                        )
                        return
                    self._send_json(HTTPStatus.OK, resp)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown POST {path}"})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": f"bad_request:{type(exc).__name__}: {exc}"},
                )
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-400:]},
                )

    class _Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return _Server((host, int(port)), _Handler)


def run_synthetic_gpu_benchmark(engine: Sam3TrackerEngine, *, n_frames: int = 20, size: int = 512) -> Dict[str, Any]:
    """Measure end-to-end `encode_ms`, `track_step_ms`, IoU, centroid error, and occlusion recovery."""
    rng = np.random.default_rng(7)
    bg = rng.integers(150, 175, size=(size, size, 3), dtype=np.uint8)
    # Textured tabletop grid lines so features are realistic
    bg[::32, :, :] = 120
    bg[:, ::32, :] = 120

    def _render_frame(cx: int, cy: int, occluded: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        img = bg.copy()
        gt = np.zeros((size, size), dtype=bool)
        if not occluded:
            cv2.circle(img, (cx, cy), 28, (210, 45, 40), -1)
            cv2.rectangle(img, (cx - 12, cy - 10), (cx + 12, cy + 10), (245, 225, 190), -1)
            yy, xx = np.ogrid[:size, :size]
            gt = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (28 ** 2)
        else:
            # Simulate opaque robot arm sweeping directly across target
            cv2.rectangle(img, (max(0, cx - 70), max(0, cy - 70)), (min(size - 1, cx + 70), min(size - 1, cy + 70)), (60, 65, 72), -1)
        return img, gt

    # Warm-up
    zero_rm = np.zeros((size, size), dtype=bool)
    w_img, w_gt = _render_frame(160, 260)
    engine.init_track("warmup", w_img, init_mask=w_gt, robot_mask=zero_rm, frame_id=0, sim_step=0, return_mask=False)
    engine.step_track("warmup", w_img, robot_mask=zero_rm, frame_id=1, sim_step=1, return_mask=False)
    engine.reset_track("warmup")

    f0, gt0 = _render_frame(140, 260)
    init_res = engine.init_track("bench", f0, init_mask=gt0, robot_mask=zero_rm, image_id="f0", frame_id=0, sim_step=0, return_mask=True)

    enc_ms_list: List[float] = []
    step_ms_list: List[float] = []
    tot_ms_list: List[float] = []
    ious: List[float] = []
    err_px_list: List[float] = []
    occ_scores: List[float] = []
    reacq_iou: Optional[float] = None

    for i in range(1, n_frames):
        # Include an abrupt 120px teleport at frame 6 and full occlusion at frames 10-12
        cx = 140 + i * 10 + (80 if i >= 6 else 0)
        cx = min(size - 50, cx)
        cy = 260 + int(30 * np.sin(i * 0.4))
        is_occ = 10 <= i <= 12
        img, gt = _render_frame(cx, cy, occluded=is_occ)
        res = engine.step_track("bench", img, robot_mask=zero_rm, image_id=f"f{i}", frame_id=i, sim_step=i, return_mask=True)
        enc_ms_list.append(float(res["encode_ms"]))
        step_ms_list.append(float(res["track_step_ms"]))
        tot_ms_list.append(float(res["total_ms"]))
        if is_occ:
            occ_scores.append(float(res["object_score"]))
        else:
            pred = rle_to_mask(res["mask_rle"])
            inter = int(np.count_nonzero(pred & gt))
            union = int(np.count_nonzero(pred | gt))
            iou = float(inter) / float(max(1, union))
            ious.append(iou)
            if i == 13:
                reacq_iou = iou
            c_uv = res.get("centroid_uv")
            if c_uv is not None:
                err_px_list.append(float(np.hypot(c_uv[0] - cx, c_uv[1] - cy)))

    # Also test TrunkTap cached replay latency on same image_id
    replay_res = engine.step_track("bench", f0, robot_mask=zero_rm, image_id="f0", frame_id=n_frames, sim_step=n_frames, return_mask=False)
    engine.reset_track("bench")

    return {
        "gpu_name": engine.gpu_name,
        "init_ms": init_res["total_ms"],
        "encode_ms_p50": round(float(np.median(enc_ms_list)), 2),
        "track_step_ms_p50": round(float(np.median(step_ms_list)), 2),
        "total_ms_p50": round(float(np.median(tot_ms_list)), 2),
        "total_ms_p90": round(float(np.percentile(tot_ms_list, 90)), 2),
        "cached_replay_total_ms": replay_res["total_ms"],
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "mean_centroid_err_px": round(float(np.mean(err_px_list)), 2) if err_px_list else -1.0,
        "occluded_object_scores": [round(s, 3) for s in occ_scores],
        "post_occlusion_reacq_iou": round(reacq_iou, 4) if reacq_iou is not None else None,
        "health": engine.health(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RoboDive v2 SAM3 Checkpoint Tracker Sidecar (127.0.0.1).")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--checkpoint", default=os.environ.get("SAM3_CHECKPOINT_PATH") or DEFAULT_CHECKPOINT)
    ap.add_argument("--cache-images", type=int, default=32)
    ap.add_argument("--fp32-weights", action="store_true")
    ap.add_argument("--benchmark-synthetic", action="store_true", help="Run GPU latency & tracking accuracy benchmark and exit.")
    args = ap.parse_args(argv)

    ckpt = str(Path(args.checkpoint).expanduser())
    if not Path(ckpt).is_file():
        print(f"[sam3_tracker_sidecar] checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    engine = Sam3TrackerEngine(ckpt, fp32_weights=args.fp32_weights, cache_images=args.cache_images)
    if args.benchmark_synthetic:
        report = run_synthetic_gpu_benchmark(engine)
        print(json.dumps(report, indent=2))
        return 0

    warm_ms = engine.warm_up()
    srv = create_tracker_http_server(engine, host="127.0.0.1", port=args.port)
    print(
        f"[sam3_tracker_sidecar] ready (warmup={warm_ms}ms) on http://127.0.0.1:{args.port} ({engine.gpu_name})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
