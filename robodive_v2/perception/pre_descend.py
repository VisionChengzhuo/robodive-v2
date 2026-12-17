"""1-Shot Pre-Descend Wrist Top-Down Refinement (~20ms CPU, Pure RGB, Zero Sim Depth).

Strictly implements the verified **1-Shot Pre-Descend Refinement** architecture:
- Invoked AT MOST ONCE per grasp attempt (`grasp_id`), immediately above the pre-grasp pose
  prior to final vertical descent into `commit_lock`.
- Explicitly FORBIDS continuous 20Hz far-field IBVS loops (raises/refuses duplicate shots on
  the same `grasp_id`!).
- Operates strictly on ONE calibrated wrist RGB snapshot + `RobotPixels` blind mask + analytic
  ray-plane intersection at the known/cached object top height `z = target_z_top`:
  1. Projects the planned 3D target `(x, y, z_top)` into the wrist camera.
  2. Extracts the object mask (via optional fast SAM3 callback or pure-RGB LAB color-seed
     segmentation around the projected ROI, excluding `RobotPixels` blind pixels!).
  3. Recovers the border-safe 2D center ray pixel `(u_c, v_c)` via T3j's
     `extract_projective_mask_center_uv` (Projective Horizontal-Circle safe!).
  4. Intersects the wrist ray `(u_c, v_c)` with the horizontal plane `z = target_z_top` to
     obtain refined `(x', y')` and bounded XY correction `(dx, dy)` (clamped to `<= 35mm`).
  5. Safe no-op fallback if occluded, out-of-frame, low-confidence, or residual `< 3mm`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry_t3j import (
    CalibratedRGBView,
    extract_projective_mask_center_uv,
    hexashell_camera_to_cv,
    intersect_ray_with_plane_z,
    project_point_cv,
)


@dataclass(frozen=True)
class PreDescendResult:
    """Output of a single 1-Shot Pre-Descend wrist refinement (~20ms CPU)."""

    applied: bool
    grasp_id: str
    original_xy: Tuple[float, float]
    refined_xy: Tuple[float, float]
    delta_xy_m: Tuple[float, float]
    correction_norm_mm: float
    center_uv: Optional[Tuple[float, float]]
    center_mode: str
    latency_ms: float
    confidence: float
    provenance: str = "pure_rgb_triangulation"
    reason: str = "ok"


def _segment_local_lab_blob(
    rgb: np.ndarray,
    expected_uv: Tuple[float, float],
    *,
    robot_mask: Optional[np.ndarray] = None,
    ref_lab_color: Optional[Sequence[float]] = None,
    roi_radius_px: int = 72,
    lab_dist_thresh: float = 28.0,
) -> Optional[np.ndarray]:
    """Fast (<3ms CPU) pure-RGB LAB foreground mask around `expected_uv`, excluding robot pixels."""
    h, w = rgb.shape[:2]
    u0, v0 = int(round(expected_uv[0])), int(round(expected_uv[1]))
    if not (0 <= u0 < w and 0 <= v0 < h):
        return None
    x0, x1 = max(0, u0 - roi_radius_px), min(w, u0 + roi_radius_px + 1)
    y0, y1 = max(0, v0 - roi_radius_px), min(h, v0 + roi_radius_px + 1)
    if (x1 - x0) < 16 or (y1 - y0) < 16:
        return None

    roi_rgb = rgb[y0:y1, x0:x1]
    roi_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    if ref_lab_color is not None and len(ref_lab_color) == 3:
        seed = np.asarray(ref_lab_color, dtype=np.float32)
    else:
        # Sample small 7x7 interior seed around projected target center (off robot)
        lu, lv = u0 - x0, v0 - y0
        p = roi_lab[max(0, lv - 3) : lv + 4, max(0, lu - 3) : lu + 4]
        if p.size == 0:
            return None
        seed = np.median(p.reshape(-1, 3), axis=0)

    # Weight chroma (a, b) higher than L for illumination resilience
    diff = roi_lab - seed[None, None, :]
    dist = np.sqrt((diff[:, :, 0] / 2.5) ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
    local_mask = dist <= float(lab_dist_thresh)
    if robot_mask is not None and robot_mask.shape == (h, w):
        local_mask &= ~np.asarray(robot_mask, dtype=bool)[y0:y1, x0:x1]

    # Pick connected component nearest to (u0 - x0, v0 - y0)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(local_mask.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None
    lu, lv = float(u0 - x0), float(v0 - y0)
    best_lbl = -1
    best_dist = float("inf")
    for lbl in range(1, n_cc):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 24 or area > int(0.65 * local_mask.size):
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        d = math.hypot(cx - lu, cy - lv)
        if d < best_dist:
            best_dist = d
            best_lbl = lbl
    if best_lbl < 0:
        return None

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[y0:y1, x0:x1] = labels == best_lbl
    return full_mask


class PreDescendRefiner:
    """Single-shot pre-descend wrist top-down XY refiner (strictly 1 shot per grasp!)."""

    def __init__(
        self,
        *,
        max_correction_m: float = 0.035,
        min_correction_m: float = 0.003,
        min_mask_px: int = 24,
        max_robot_overlap: float = 0.35,
        min_topdown_cos: float = 0.50,
    ) -> None:
        self.max_correction_m = float(max_correction_m)
        self.min_correction_m = float(min_correction_m)
        self.min_mask_px = int(min_mask_px)
        self.max_robot_overlap = float(max_robot_overlap)
        self.min_topdown_cos = float(min_topdown_cos)
        self._consumed_grasp_ids: set[str] = set()

    def reset_episode(self) -> None:
        self._consumed_grasp_ids.clear()

    def refine_once(
        self,
        *,
        grasp_id: str,
        wrist_rgb: np.ndarray,
        wrist_camera: Any,
        planned_xyz: Sequence[float],
        target_z_top: float,
        robot_mask: Optional[np.ndarray] = None,
        mask_override: Optional[np.ndarray] = None,
        mask_provider_fn: Optional[Callable[[np.ndarray, Tuple[float, float]], Optional[np.ndarray]]] = None,
        ref_lab_color: Optional[Sequence[float]] = None,
        commit_locked: bool = False,
    ) -> PreDescendResult:
        """Execute ONE pre-descend wrist refinement shot (~20ms CPU).

        Refuses duplicate invocations on the same `grasp_id` (prevents accidental IBVS loop!)
        and refuses execution once `commit_locked=True`.
        """
        t0 = time.perf_counter()
        orig_xy = (round(float(planned_xyz[0]), 4), round(float(planned_xyz[1]), 4))

        def _noop(reason: str, uv: Optional[Tuple[float, float]] = None, mode: str = "") -> PreDescendResult:
            return PreDescendResult(
                applied=False,
                grasp_id=grasp_id,
                original_xy=orig_xy,
                refined_xy=orig_xy,
                delta_xy_m=(0.0, 0.0),
                correction_norm_mm=0.0,
                center_uv=uv,
                center_mode=mode,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                confidence=0.0,
                reason=reason,
            )

        if commit_locked:
            return _noop("commit_lock_active")
        if grasp_id in self._consumed_grasp_ids:
            return _noop("one_shot_already_consumed_for_grasp_id")
        self._consumed_grasp_ids.add(grasp_id)

        if hasattr(wrist_camera, "matrix") and hasattr(wrist_camera, "pose"):
            K, T_cv, w, h = hexashell_camera_to_cv(wrist_camera)
        elif isinstance(wrist_camera, dict) and wrist_camera.get("K") is not None and wrist_camera.get("T_frame_cam") is not None:
            K = np.asarray(wrist_camera["K"], dtype=np.float64).reshape(3, 3)
            T_cv = np.asarray(wrist_camera["T_frame_cam"], dtype=np.float64).reshape(4, 4)
            h, w = wrist_rgb.shape[:2]
        else:
            return _noop("invalid_wrist_camera")

        # Verify wrist camera is looking generally downward (top-down pre-descend geometry)
        cam_z_world = T_cv[:3, 2]
        if float(-cam_z_world[2]) < self.min_topdown_cos:
            return _noop(f"wrist_not_topdown(cos={float(-cam_z_world[2]):.2f})")

        view = CalibratedRGBView(
            view_id="wrist",
            rgb=np.asarray(wrist_rgb, dtype=np.uint8),
            K=K,
            T_world_cam_cv=T_cv,
            robot_mask=np.asarray(robot_mask, dtype=bool) if robot_mask is not None else None,
        )
        pt_prior = np.array([float(planned_xyz[0]), float(planned_xyz[1]), float(target_z_top)], dtype=np.float64)
        u_exp, v_exp, z_cam = project_point_cv(pt_prior, view.K, view.T_cam_world_cv)
        if not (math.isfinite(u_exp) and math.isfinite(v_exp) and z_cam > 0.05):
            return _noop("target_behind_wrist_camera")
        if not (0.0 <= u_exp < w and 0.0 <= v_exp < h):
            return _noop("target_outside_wrist_fov")

        # Obtain object mask in wrist view (pre-supplied mask, fast callback, or <3ms LAB blob)
        mask: Optional[np.ndarray] = None
        if mask_override is not None:
            mask = np.asarray(mask_override, dtype=bool)
        elif mask_provider_fn is not None:
            mask = mask_provider_fn(view.rgb, (u_exp, v_exp))
            if mask is not None:
                mask = np.asarray(mask, dtype=bool)
        if mask is None:
            mask = _segment_local_lab_blob(view.rgb, (u_exp, v_exp), robot_mask=view.robot_mask, ref_lab_color=ref_lab_color)
        if mask is None or mask.shape != (h, w):
            return _noop("mask_not_found")

        raw_area = int(np.count_nonzero(mask))
        if raw_area < self.min_mask_px:
            return _noop(f"mask_too_small({raw_area}px)")
        if view.robot_mask is not None and view.robot_mask.shape == (h, w):
            overlap = float(np.count_nonzero(mask & view.robot_mask)) / float(max(1, raw_area))
            if overlap > self.max_robot_overlap:
                return _noop(f"occluded_by_robot({overlap:.2f})")

        uv_c, mode = extract_projective_mask_center_uv(view, mask, ref_z_world=float(target_z_top))
        if uv_c is None:
            return _noop(f"center_recovery_failed({mode})", mode=mode)

        pt_ref = intersect_ray_with_plane_z(view.K, view.T_world_cam_cv, uv_c[0], uv_c[1], float(target_z_top))
        if pt_ref is None or not np.all(np.isfinite(pt_ref)):
            return _noop("ray_plane_intersection_failed", uv=uv_c, mode=mode)

        dx = float(pt_ref[0]) - float(planned_xyz[0])
        dy = float(pt_ref[1]) - float(planned_xyz[1])
        norm = math.hypot(dx, dy)
        if norm > self.max_correction_m:
            # Reject wild outliers rather than jumping to a distractor object!
            return _noop(f"correction_exceeds_bound({norm * 1000.0:.1f}mm>{self.max_correction_m * 1000.0:.0f}mm)", uv=uv_c, mode=mode)
        if norm < self.min_correction_m:
            return PreDescendResult(
                applied=False,
                grasp_id=grasp_id,
                original_xy=orig_xy,
                refined_xy=orig_xy,
                delta_xy_m=(round(dx, 4), round(dy, 4)),
                correction_norm_mm=round(norm * 1000.0, 2),
                center_uv=(round(uv_c[0], 1), round(uv_c[1], 1)),
                center_mode=mode,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                confidence=0.90,
                reason="already_aligned_within_deadband",
            )

        refined_xy = (round(float(pt_ref[0]), 4), round(float(pt_ref[1]), 4))
        conf = max(0.5, min(0.98, 1.0 - norm / max(self.max_correction_m * 1.5, 1e-3)))
        return PreDescendResult(
            applied=True,
            grasp_id=grasp_id,
            original_xy=orig_xy,
            refined_xy=refined_xy,
            delta_xy_m=(round(dx, 4), round(dy, 4)),
            correction_norm_mm=round(norm * 1000.0, 2),
            center_uv=(round(uv_c[0], 1), round(uv_c[1], 1)),
            center_mode=mode,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            confidence=round(conf, 3),
            reason="ok",
        )
