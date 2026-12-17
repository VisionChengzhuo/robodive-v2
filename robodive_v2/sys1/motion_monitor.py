"""Pure-RGB Mid-Motion Disturbance Monitor + 4-Item Frame-Validity Gate (LIBERO-Pro 2.0 Dynamic).

Runs strictly on pure RGB + calibrated Camera + FK RobotPixels (ZERO sim depth, ZERO sim GT).
Before emitting any `PreemptSignal` to System-0 (`@sys0-control`), every incoming frame MUST
pass the 4-Item Frame-Validity Gate (aligned with `@scout` Wave-0 analysis #15):
  1. D08 Blackout / Low-Variance Gate: rejects blank/black/washed-out frames (`std < 4.0`).
  2. D09 Global Exposure Jump Gate: detects global luminance/exposure jump where edge structure
     is preserved, preventing lighting perturbations from masquerading as target motion.
  3. D10/D11 Frozen-Frame Gate: detects identical perceptual frame hash across non-heartbeat
     steps while robot joints moved (`frozen_frame=True`), preventing stale-frame phantom triggers.
  4. D07 Viewpoint / Calibration Shift Gate: detects large global background structural shift or
     FK RobotPixels vs observed silhouette mismatch -> sets `needs_recalibration=True` instead of
     spurious `target_moved` preemption.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Deque, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .types import ArmName, FrameEnvelope, PreemptSignal


@dataclass(frozen=True)
class FrameValidityReport:
    """Result of the 4-Item Frame-Validity Gate before disturbance monitoring or caching."""

    valid: bool
    blackout_or_low_var: bool = False  # D08
    exposure_jump: bool = False  # D09
    frozen_frame: bool = False  # D10 / D11
    viewpoint_shift: bool = False  # D07
    needs_recalibration: bool = False
    reason: str = "ok"


@dataclass
class TrackedTargetSpec:
    """Pure-RGB appearance & 3D prior of the currently approached target (single-episode only)."""

    anchor_id: str
    cam: str
    target_xyz: Tuple[float, float, float]
    plane_z: float
    ref_uv: Tuple[float, float]
    ref_lab_patch: np.ndarray  # (P, P, 3) float32
    arm: ArmName = "single"


def _frame_thumb_gray_and_hash(rgb: np.ndarray, side: int = 64) -> Tuple[np.ndarray, str]:
    arr = np.asarray(rgb, dtype=np.uint8)[:, :, :3]
    small = cv2.resize(arr, (side, side), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    digest = hashlib.blake2b(small.tobytes(), digest_size=8).hexdigest()
    return gray, digest


def restore_degraded_rgb_zero_tax(
    rgb: np.ndarray,
    *,
    dark_luma_thresh: float = 45.0,
    bright_luma_thresh: float = 210.0,
    min_std_not_blackout: float = 4.0,
    high_noise_lap_std: float = 12.0,
) -> Tuple[np.ndarray, str]:
    """Zero-copy pass-through on clean RGB frames; restores extreme D09/S19 exposure or high Gaussian noise (<0.5ms CPU).

    Uses robust MAD of Laplacian (`median(|Laplacian|)`) so sharp clean object edges never trigger
    false denoising while genuine sensor Gaussian noise is detected cleanly.
    """
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return arr, "invalid"
    sub = arr[::2, ::2, :3]
    g_sub = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    mean_luma = float(g_sub.mean())
    std_luma = float(g_sub.std())
    lap_mad = float(np.median(np.abs(cv2.Laplacian(g_sub, cv2.CV_32F)))) if high_noise_lap_std > 0.0 else 0.0

    needs_gamma = std_luma >= min_std_not_blackout and (mean_luma < dark_luma_thresh or mean_luma > bright_luma_thresh)
    needs_denoise = high_noise_lap_std > 0.0 and lap_mad >= high_noise_lap_std
    if not needs_gamma and not needs_denoise:
        return arr, "clean_passthrough"

    out = arr[:, :, :3]
    tags: list[str] = []
    if needs_denoise:
        out = cv2.GaussianBlur(out, (3, 3), 0.8)
        tags.append(f"denoise(mad={lap_mad:.1f})")
    if needs_gamma:
        m_clamped = max(6.0, min(249.0, mean_luma)) / 255.0
        gamma = max(0.35, min(2.8, math.log(0.5) / math.log(m_clamped)))
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
        tags.append(f"gamma({gamma:.2f},luma={mean_luma:.1f})")
    return out, "+".join(tags)


def compute_residual_lag_flow(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    *,
    robot_mask: Optional[np.ndarray] = None,
) -> float:
    """Estimate normalized [0, 1] residual pixel flow between consecutive settled frames (D12 lag check)."""
    if prev_rgb is None or curr_rgb is None:
        return 0.0
    a = np.asarray(prev_rgb, dtype=np.uint8)[:, :, :3]
    b = np.asarray(curr_rgb, dtype=np.uint8)[:, :, :3]
    if a.shape != b.shape or a.size == 0:
        return 0.0
    sa = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    sb = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = np.abs(sa - sb).mean(axis=2) / 255.0
    if robot_mask is not None and np.asarray(robot_mask).shape == a.shape[:2]:
        rm = cv2.resize(np.asarray(robot_mask, dtype=np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0
        if int(np.count_nonzero(rm)) >= 16:
            return float(diff[rm].mean())
    return float(diff.mean())


def _edge_map(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    n = float(np.linalg.norm(mag))
    return mag / max(n, 1e-6)


class FrameValidityGate:
    """4-Item Pure-RGB Frame-Validity Gate protecting against D07/D08/D09/D10-D11 perturbations."""

    def __init__(
        self,
        *,
        min_std: float = 4.0,
        min_mean: float = 5.0,
        max_mean: float = 250.0,
        exposure_luma_jump: float = 22.0,
        exposure_edge_cos_min: float = 0.72,
        viewpoint_bg_l1_thresh: float = 0.025,
        viewpoint_edge_cos_max: float = 0.52,
        viewpoint_norm_l1_min: float = 0.48,
        frozen_tcp_move_m: float = 0.010,
    ) -> None:
        self.min_std = float(min_std)
        self.min_mean = float(min_mean)
        self.max_mean = float(max_mean)
        self.exposure_luma_jump = float(exposure_luma_jump)
        self.exposure_edge_cos_min = float(exposure_edge_cos_min)
        self.viewpoint_bg_l1_thresh = float(viewpoint_bg_l1_thresh)
        self.viewpoint_edge_cos_max = float(viewpoint_edge_cos_max)
        self.viewpoint_norm_l1_min = float(viewpoint_norm_l1_min)
        self.frozen_tcp_move_m = float(frozen_tcp_move_m)
        self._prev_gray: dict[str, np.ndarray] = {}
        self._prev_edges: dict[str, np.ndarray] = {}
        self._prev_hash: dict[str, str] = {}
        self._same_hash_streak: dict[str, int] = {}
        self._prev_tcp: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray.clear()
        self._prev_edges.clear()
        self._prev_hash.clear()
        self._same_hash_streak.clear()
        self._prev_tcp = None

    def check(
        self,
        cam: str,
        rgb: np.ndarray,
        *,
        robot_mask: Optional[np.ndarray] = None,
        tcp_xyz: Optional[Sequence[float]] = None,
        is_heartbeat: bool = False,
        action_dispatched: bool = False,
    ) -> FrameValidityReport:
        if rgb is None or np.asarray(rgb).ndim != 3:
            return FrameValidityReport(valid=False, blackout_or_low_var=True, reason="d08_missing_rgb")
        gray, digest = _frame_thumb_gray_and_hash(rgb)
        mean_val = float(gray.mean())
        std_val = float(gray.std())

        # Gate 1 (D08): Blackout / saturated / ultra-low variance
        if std_val < self.min_std or mean_val < self.min_mean or mean_val > self.max_mean:
            return FrameValidityReport(
                valid=False,
                blackout_or_low_var=True,
                reason=f"d08_blackout_or_low_var(mean={mean_val:.1f},std={std_val:.1f})",
            )

        edges = _edge_map(gray)
        tcp_arr = np.asarray(tcp_xyz, dtype=np.float64).reshape(3) if (tcp_xyz is not None and len(tcp_xyz) >= 3) else None
        prev_gray = self._prev_gray.get(cam)
        prev_edges = self._prev_edges.get(cam)
        prev_hash = self._prev_hash.get(cam)

        # Gate 3 (D10/D11): Frozen frame — either identical hash while TCP moved (D10, immediate),
        # OR >=2 consecutive real dispatched motion actions with identical raw RGB hash even when
        # TCP is identically frozen (D11 freeze_modalities="all", zero false positives on static checks).
        if not is_heartbeat and prev_hash is not None and digest == prev_hash:
            tcp_moved = (
                tcp_arr is not None
                and self._prev_tcp is not None
                and float(np.linalg.norm(tcp_arr - self._prev_tcp)) >= self.frozen_tcp_move_m
            )
            if tcp_moved:
                return FrameValidityReport(
                    valid=False,
                    frozen_frame=True,
                    reason="d10_d11_frozen_frame_while_moving",
                )
            if action_dispatched:
                streak = self._same_hash_streak.get(cam, 0) + 1
                self._same_hash_streak[cam] = streak
                if streak >= 2:
                    return FrameValidityReport(
                        valid=False,
                        frozen_frame=True,
                        reason=f"d11_frozen_all_modalities(streak={streak})",
                    )
        elif not is_heartbeat:
            self._same_hash_streak[cam] = 0

        report = FrameValidityReport(valid=True, reason="ok")
        if prev_gray is not None and prev_edges is not None:
            valid_px = np.ones(gray.shape, dtype=bool)
            if robot_mask is not None and np.asarray(robot_mask).ndim == 2:
                rm_s = cv2.resize(np.asarray(robot_mask, dtype=np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                if int(np.count_nonzero(~rm_s)) >= 128:
                    valid_px = ~rm_s

            luma_diff = abs(float(gray[valid_px].mean()) - float(prev_gray[valid_px].mean()))
            # Mean-centered normalized L1 difference to isolate structural vs exposure change
            g_norm = (gray - gray[valid_px].mean()) / max(float(gray[valid_px].std()), 1.0)
            p_norm = (prev_gray - prev_gray[valid_px].mean()) / max(float(prev_gray[valid_px].std()), 1.0)
            edge_cos = float(np.sum(edges * prev_edges))
            raw_l1 = float(np.abs(gray[valid_px] - prev_gray[valid_px]).mean()) / 255.0

            # Gate 2 (D09): Global exposure / lighting jump (large mean brightness jump, preserved edge structure)
            if luma_diff >= self.exposure_luma_jump and edge_cos >= self.exposure_edge_cos_min:
                report = FrameValidityReport(
                    valid=False,
                    exposure_jump=True,
                    reason=f"d09_exposure_jump(dluma={luma_diff:.1f},edge_cos={edge_cos:.2f})",
                )
            # Gate 4 (D07): Global camera viewpoint / calibration shift (background structure broke globally)
            elif (
                raw_l1 >= self.viewpoint_bg_l1_thresh
                and edge_cos <= self.viewpoint_edge_cos_max
                and float(np.abs(g_norm[valid_px] - p_norm[valid_px]).mean()) >= self.viewpoint_norm_l1_min
            ):
                report = FrameValidityReport(
                    valid=False,
                    viewpoint_shift=True,
                    needs_recalibration=True,
                    reason=f"d07_viewpoint_shift(raw_l1={raw_l1:.3f},edge_cos={edge_cos:.2f})",
                )

        if report.valid and not is_heartbeat:
            self._prev_gray[cam] = gray
            self._prev_edges[cam] = edges
            self._prev_hash[cam] = digest
            if tcp_arr is not None:
                self._prev_tcp = tcp_arr
        return report


def _ray_plane_world(camera: Any, u: float, v: float, plane_z: float) -> Optional[np.ndarray]:
    """Intersect HexaShell `Camera` (or OpenCV dict `{K, T_frame_cam}`) ray with `z = plane_z`."""
    if hasattr(camera, "on_plane"):
        pt = camera.on_plane([(float(u), float(v))], float(plane_z))[0]
        return pt if np.all(np.isfinite(pt)) else None
    if isinstance(camera, Mapping) and camera.get("K") is not None and camera.get("T_frame_cam") is not None:
        K = np.asarray(camera["K"], dtype=np.float64).reshape(3, 3)
        T = np.asarray(camera["T_frame_cam"], dtype=np.float64).reshape(4, 4)
        d_c = np.array([(float(u) - K[0, 2]) / K[0, 0], (float(v) - K[1, 2]) / K[1, 1], 1.0], dtype=np.float64)
        d_w = T[:3, :3] @ d_c
        d_w /= max(1e-12, float(np.linalg.norm(d_w)))
        o = T[:3, 3]
        if abs(float(d_w[2])) < 0.05:
            return None
        t = (float(plane_z) - float(o[2])) / float(d_w[2])
        if t <= 0.05 or t > 6.0:
            return None
        return o + t * d_w
    return None


def _distinct_peak(score_map: np.ndarray, half_r: int) -> Tuple[float, Tuple[int, int], float]:
    """Return `(best_val, best_loc_xy, second_best_val)` after suppressing `2 * half_r` around the peak."""
    _, max_val, _, max_loc = cv2.minMaxLoc(score_map)
    suppressed = score_map.copy()
    rad = max(2, int(2 * half_r))
    lx, ly = int(max_loc[0]), int(max_loc[1])
    y0 = max(0, ly - rad)
    y1 = min(suppressed.shape[0], ly + rad + 1)
    x0 = max(0, lx - rad)
    x1 = min(suppressed.shape[1], lx + rad + 1)
    suppressed[y0:y1, x0:x1] = -1.0
    _, second_val, _, _ = cv2.minMaxLoc(suppressed)
    return float(max_val), (lx, ly), float(second_val)


def _eval_zncc_map(lab_roi: np.ndarray, tpl: np.ndarray, active: Sequence[Tuple[int, float]]) -> np.ndarray:
    res_sum = np.zeros((lab_roi.shape[0] - tpl.shape[0] + 1, lab_roi.shape[1] - tpl.shape[1] + 1), dtype=np.float32)
    w_tot = sum(w_i for _, w_i in active)
    for ch_i, wt in active:
        m_ch = cv2.matchTemplate(lab_roi[:, :, ch_i], tpl[:, :, ch_i], cv2.TM_CCOEFF_NORMED)
        res_sum += float(wt / w_tot) * np.nan_to_num(m_ch, nan=0.0, posinf=0.0, neginf=0.0)
    return res_sum


class PureRGBMotionMonitor:
    """Non-blocking pure-RGB target displacement & obstacle monitor emitting `PreemptSignal`."""

    def __init__(
        self,
        *,
        move_thresh_m: float = 0.025,
        search_radius_px: int = 64,
        patch_half_px: int = 10,
        min_zncc: float = 0.45,
        origin_still_zncc_max: float = 0.50,
        min_zncc_margin: float = 0.25,
        min_spot_change_l1: float = 15.0,
        max_origin_robot_frac: float = 0.15,
        obstacle_diff_thresh: float = 38.0,
        obstacle_min_area_frac: float = 0.015,
        min_anchor_texture_ptp: int = 2,
        enable_global_fallback: bool = True,
        global_min_zncc: float = 0.85,
        min_second_peak_margin: float = 0.10,
        min_disp_px: float = 6.0,
        vel_fit_window_s: float = 1.0,
        vel_min_points: int = 4,
        vel_min_speed_mps: float = 0.008,
        vel_lead_s: float = 0.15,
        vel_max_lead_m: float = 0.06,
        occlusion_coast_max_s: float = 1.5,
        max_frame_age_s: float = 0.65,
        confirm_frames: int = 1,
        high_noise_lap_std: float = 12.0,
        sim_dt_s: float = 0.05,
    ) -> None:
        self.move_thresh_m = float(move_thresh_m)
        self.search_radius_px = int(search_radius_px)
        self.patch_half_px = int(patch_half_px)
        self.min_zncc = float(min_zncc)
        self.origin_still_zncc_max = float(origin_still_zncc_max)
        self.min_zncc_margin = float(min_zncc_margin)
        self.min_spot_change_l1 = float(min_spot_change_l1)
        self.max_origin_robot_frac = float(max_origin_robot_frac)
        self.obstacle_diff_thresh = float(obstacle_diff_thresh)
        self.obstacle_min_area_frac = float(obstacle_min_area_frac)
        self.min_anchor_texture_ptp = int(min_anchor_texture_ptp)
        self.enable_global_fallback = bool(enable_global_fallback)
        self.global_min_zncc = float(global_min_zncc)
        self.min_second_peak_margin = float(min_second_peak_margin)
        self.min_disp_px = float(min_disp_px)
        self.vel_fit_window_s = float(vel_fit_window_s)
        self.vel_min_points = max(2, int(vel_min_points))
        self.vel_min_speed_mps = float(vel_min_speed_mps)
        self.vel_lead_s = float(vel_lead_s)
        self.vel_max_lead_m = float(vel_max_lead_m)
        self.occlusion_coast_max_s = float(occlusion_coast_max_s)
        self.max_frame_age_s = float(max_frame_age_s)
        self.confirm_frames = max(1, int(confirm_frames))
        self.high_noise_lap_std = float(high_noise_lap_std)
        self.sim_dt_s = max(1e-3, float(sim_dt_s))
        self.validity_gate = FrameValidityGate()
        self._target: Optional[TrackedTargetSpec] = None
        self._baseline_rgb: Optional[np.ndarray] = None
        self._event_seq: int = 0
        self._vel_hist: Deque[Tuple[float, float, float]] = deque(maxlen=10)
        self._last_vel: Optional[Tuple[float, float]] = None
        self._preempt_state: str = "normal"  # "normal" | "suspect" | "confirmed"
        self._suspect_count: int = 0
        self._last_confirm_frame_key: Optional[Tuple[int, str]] = None
        self._scene_nonstationary: bool = False

    def _obs_time_s(self, envelope: FrameEnvelope) -> float:
        """Prefer simulation time (`sim_step * sim_dt_s`) for velocity/coasting so cloud waits never distort physics."""
        if int(envelope.sim_step) > 0:
            return float(envelope.sim_step) * self.sim_dt_s
        return float(envelope.mono_ts)

    @property
    def preempt_state(self) -> str:
        return self._preempt_state

    @property
    def is_preempt_suspect(self) -> bool:
        return self._preempt_state == "suspect"

    @property
    def scene_nonstationary(self) -> bool:
        return self._scene_nonstationary

    def reset(self) -> None:
        self.validity_gate.reset()
        self._target = None
        self._baseline_rgb = None
        self._event_seq = 0
        self._vel_hist.clear()
        self._last_vel = None
        self._preempt_state = "normal"
        self._suspect_count = 0
        self._last_confirm_frame_key = None
        self._scene_nonstationary = False

    def _fit_velocity(self, now_ts: float) -> Optional[Tuple[float, float]]:
        """Least-squares 2D world-plane velocity fit `(vx, vy)` over recent `vel_fit_window_s`."""
        pts = [(t, x, y) for (t, x, y) in self._vel_hist if (now_ts - t) <= self.vel_fit_window_s]
        if len(pts) < self.vel_min_points:
            return None
        ts = np.asarray([p[0] - pts[0][0] for p in pts], dtype=np.float64)
        span = float(ts[-1] - ts[0])
        if span < 0.05:
            return None
        xs = np.asarray([p[1] for p in pts], dtype=np.float64)
        ys = np.asarray([p[2] for p in pts], dtype=np.float64)
        t_mean = float(ts.mean())
        denom = float(np.sum((ts - t_mean) ** 2))
        if denom < 1e-8:
            return None
        vx = float(np.sum((ts - t_mean) * (xs - float(xs.mean()))) / denom)
        vy = float(np.sum((ts - t_mean) * (ys - float(ys.mean()))) / denom)
        if not (math.isfinite(vx) and math.isfinite(vy)):
            return None
        return (vx, vy)

    def start_tracking(
        self,
        *,
        anchor_id: str,
        cam: str,
        rgb: np.ndarray,
        target_xyz: Sequence[float],
        ref_uv: Tuple[float, float],
        plane_z: Optional[float] = None,
        arm: ArmName = "single",
        tcp_xyz: Optional[Sequence[float]] = None,
        robot_mask: Optional[np.ndarray] = None,
    ) -> bool:
        """Bind a pure-RGB appearance reference patch around `ref_uv` at motion start."""
        arr = np.asarray(rgb, dtype=np.uint8)[:, :, :3]
        h, w = arr.shape[:2]
        u, v = int(round(ref_uv[0])), int(round(ref_uv[1]))
        r = self.patch_half_px
        if u - r < 0 or u + r >= w or v - r < 0 or v + r >= h:
            return False
        if robot_mask is not None and np.asarray(robot_mask).ndim == 2:
            rm_patch = np.asarray(robot_mask, dtype=bool)[v - r : v + r + 1, u - r : u + r + 1]
            if rm_patch.size > 0 and float(np.mean(rm_patch)) > 0.35:
                return False
        val_rep = self.validity_gate.check(cam, arr, robot_mask=robot_mask, tcp_xyz=tcp_xyz, is_heartbeat=False)
        if not val_rep.valid:
            return False
        # Anchor spatial texture gate: reject flat uniform surfaces (e.g., blank table/wall)
        if self.min_anchor_texture_ptp > 0:
            raw_patch = arr[v - r : v + r + 1, u - r : u + r + 1]
            gray_patch = cv2.cvtColor(raw_patch, cv2.COLOR_RGB2GRAY)
            blurred = cv2.medianBlur(gray_patch, 3)
            if int(np.ptp(blurred)) < self.min_anchor_texture_ptp:
                return False
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
        patch = lab[v - r : v + r + 1, u - r : u + r + 1].copy()
        self._baseline_rgb = arr.copy()
        # Preserve fitted velocity history across consecutive gotos to the SAME target anchor
        # so multi-stage approach -> descend keeps continuous physical velocity tracking.
        same_anchor = self._target is not None and self._target.anchor_id == str(anchor_id)
        if not same_anchor:
            self._vel_hist.clear()
            self._last_vel = None
        self._preempt_state = "normal"
        self._suspect_count = 0
        self._last_confirm_frame_key = None
        self._target = TrackedTargetSpec(
            anchor_id=str(anchor_id),
            cam=str(cam),
            target_xyz=(float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])),
            plane_z=float(target_xyz[2] if plane_z is None else plane_z),
            ref_uv=(float(ref_uv[0]), float(ref_uv[1])),
            ref_lab_patch=patch,
            arm=arm,
        )
        return True

    def process_frame(
        self,
        envelope: FrameEnvelope,
        *,
        commit_locked: bool = False,
        corridor_uv_roi: Optional[Tuple[int, int, int, int]] = None,
        action_dispatched: bool = False,
        now_mono_ts: Optional[float] = None,
    ) -> Tuple[FrameValidityReport, Optional[PreemptSignal]]:
        """Evaluate an incoming pure-RGB frame; returns `(validity_report, optional PreemptSignal)`."""
        if not envelope.rgb_by_cam:
            return FrameValidityReport(valid=True, reason="no_rgb_frame"), None

        cam = self._target.cam if (self._target is not None and self._target.cam in envelope.rgb_by_cam) else next(iter(envelope.rgb_by_cam.keys()))
        rgb = np.asarray(envelope.rgb_by_cam[cam], dtype=np.uint8)[:, :, :3]
        robot_mask = envelope.robot_masks_by_cam.get(cam)
        tcp_xyz = envelope.fk_state.get("tcp_xyz")

        # 0.65s frame-age fence: reject stale frames before updating gate/tracker state
        if now_mono_ts is not None and self.max_frame_age_s > 0.0:
            if (float(now_mono_ts) - float(envelope.mono_ts)) > self.max_frame_age_s:
                return FrameValidityReport(valid=True, reason="stale_frame_ignored"), None

        # Mandatory 4-Item Frame-Validity Gate ALWAYS runs (even when no track is armed yet)!
        val_rep = self.validity_gate.check(
            cam,
            rgb,
            robot_mask=robot_mask,
            tcp_xyz=tcp_xyz,
            is_heartbeat=envelope.is_heartbeat,
            action_dispatched=action_dispatched,
        )
        if not val_rep.valid:
            return val_rep, None
        if self._target is None or self._target.cam != cam:
            return val_rep, None
        # Never preempt an active commit_lock contact phase from visual tracking
        if commit_locked:
            return val_rep, None

        h, w = rgb.shape[:2]
        r = self.patch_half_px
        sr = self.search_radius_px
        u0, v0 = int(round(self._target.ref_uv[0])), int(round(self._target.ref_uv[1]))
        x0 = max(0, u0 - sr - r)
        y0 = max(0, v0 - sr - r)
        x1 = min(w, u0 + sr + r + 1)
        y1 = min(h, v0 + sr + r + 1)
        if (x1 - x0) < (2 * r + 3) or (y1 - y0) < (2 * r + 3):
            return val_rep, None

        # Guard A (Origin Occlusion): If the robot arm/gripper now overlaps the original target
        # spot (u0, v0), never mistake self-occlusion for target teleportation!
        orig_in_bounds = (u0 - r >= 0 and u0 + r < w and v0 - r >= 0 and v0 + r < h)
        if not orig_in_bounds:
            return val_rep, None
        rm_bool = None
        if robot_mask is not None and np.asarray(robot_mask).shape == (h, w):
            # Dilate FK RobotPixels slightly (radius 5px) to shield arm edges & close cast shadows
            rm_raw = np.asarray(robot_mask, dtype=np.uint8)
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            rm_bool = cv2.dilate(rm_raw, k_dil) > 0
        if rm_bool is not None:
            orig_rm = rm_bool[v0 - r : v0 + r + 1, u0 - r : u0 + r + 1]
            if float(np.mean(orig_rm)) > self.max_origin_robot_frac:
                # Short occlusion coasting ONLY if we already fitted a real moving target velocity
                if self._last_vel is not None and len(self._vel_hist) >= self.vel_min_points:
                    last_t, last_x, last_y = self._vel_hist[-1]
                    obs_t = self._obs_time_s(envelope)
                    dt_coast = obs_t - last_t
                    vx, vy = self._last_vel
                    spd = math.hypot(vx, vy)
                    if 0.0 <= dt_coast <= self.occlusion_coast_max_s and spd >= self.vel_min_speed_mps:
                        lead_dt = min(dt_coast + self.vel_lead_s, self.occlusion_coast_max_s)
                        dx_c = vx * lead_dt
                        dy_c = vy * lead_dt
                        shift_norm = math.hypot(dx_c, dy_c)
                        if shift_norm > self.vel_max_lead_m:
                            sc = self.vel_max_lead_m / shift_norm
                            dx_c *= sc
                            dy_c *= sc
                        coast_pt = np.array([last_x + dx_c, last_y + dy_c, self._target.plane_z], dtype=np.float64)
                        old_pt = np.asarray(self._target.target_xyz, dtype=np.float64)
                        delta_c = coast_pt - old_pt
                        disp_c = float(np.linalg.norm(delta_c))
                        if disp_c >= self.move_thresh_m:
                            self._event_seq += 1
                            return val_rep, PreemptSignal(
                                event_id=f"preempt_{envelope.generation}_{envelope.frame_id}_{self._event_seq}",
                                kind="target_moved",
                                arm=self._target.arm,
                                frame_id=envelope.frame_id,
                                mono_ts=envelope.mono_ts,
                                generation=envelope.generation,
                                anchor_id=self._target.anchor_id,
                                new_target_xyz=(round(float(coast_pt[0]), 4), round(float(coast_pt[1]), 4), round(float(coast_pt[2]), 4)),
                                delta_xyz_m=(round(float(delta_c[0]), 4), round(float(delta_c[1]), 4), round(float(delta_c[2]), 4)),
                                displacement_m=round(disp_c, 4),
                                occluded=True,
                                obstacle_provenance="pure_rgb_triangulation",
                                confidence=0.72,
                            )
                return val_rep, None

        # Guard B (Origin Must Have Visually Changed): if the object truly moved away from
        # (u0, v0), the original patch MUST differ visually from `_baseline_rgb`.
        if self._baseline_rgb is not None and self._baseline_rgb.shape == rgb.shape:
            orig_diff = np.abs(
                rgb[v0 - r : v0 + r + 1, u0 - r : u0 + r + 1].astype(np.float32)
                - self._baseline_rgb[v0 - r : v0 + r + 1, u0 - r : u0 + r + 1].astype(np.float32)
            ).mean(axis=2)
            if rm_bool is not None:
                vis = ~rm_bool[v0 - r : v0 + r + 1, u0 - r : u0 + r + 1]
                orig_l1 = float(orig_diff[vis].mean()) if int(np.count_nonzero(vis)) >= 16 else 0.0
            else:
                orig_l1 = float(orig_diff.mean())
            if orig_l1 < self.min_spot_change_l1:
                return val_rep, None

        # Zero-static-tax quality-gated denoise / gamma restoration (clean frames = 0-copy passthrough)
        rgb_match, _ = restore_degraded_rgb_zero_tax(rgb, high_noise_lap_std=self.high_noise_lap_std)

        lab = cv2.cvtColor(rgb_match, cv2.COLOR_RGB2LAB).astype(np.float32)
        roi = lab[y0:y1, x0:x1]
        # Template match on active-variance L/a/b channels via normalized cross-correlation (<1ms CPU).
        # Redistribute weights off flat monochrome channels (e.g., white mug / black bowl where a/b std ~ 0).
        tpl = self._target.ref_lab_patch
        base_weights = (0.30, 0.35, 0.35)
        active = [(i, w_i) for i, w_i in enumerate(base_weights) if float(np.std(tpl[:, :, i])) >= 1.5]
        if not active:
            active = [(0, 1.0)]
        res_sum = _eval_zncc_map(roi, tpl, active)

        # Guard C (Origin Still Present): check ZNCC within +-3px of original (u0, v0);
        # if target is still sitting at origin, never jump to a lookalike distractor!
        ox_c = max(0, min(res_sum.shape[1] - 1, (u0 - r) - x0))
        oy_c = max(0, min(res_sum.shape[0] - 1, (v0 - r) - y0))
        origin_patch_scores = res_sum[
            max(0, oy_c - 3) : min(res_sum.shape[0], oy_c + 4),
            max(0, ox_c - 3) : min(res_sum.shape[1], ox_c + 4),
        ]
        origin_zncc = float(np.max(origin_patch_scores)) if origin_patch_scores.size > 0 else 0.0
        if origin_zncc >= self.origin_still_zncc_max:
            self._preempt_state = "normal"
            self._suspect_count = 0
            self._last_confirm_frame_key = None
            return val_rep, None

        # Guard E (Change-Masked Search): BEFORE finding the peak, mask out EVERY candidate
        # location that did NOT visually change vs `_baseline_rgb` (or overlaps robot_mask).
        # This mathematically prevents jumping to an identical static distractor (e.g., Bowl #2
        # already sitting on the table in frame 0) while allowing real perspective-rotated moves!
        res_search = res_sum.copy()
        if self._baseline_rgb is not None and self._baseline_rgb.shape == rgb.shape:
            diff_roi = np.abs(
                rgb[y0:y1, x0:x1].astype(np.float32) - self._baseline_rgb[y0:y1, x0:x1].astype(np.float32)
            ).mean(axis=2)
            box_diff = cv2.blur(diff_roi, (2 * r + 1, 2 * r + 1))[r : roi.shape[0] - r, r : roi.shape[1] - r]
            if box_diff.shape == res_search.shape:
                res_search = np.where(box_diff >= self.min_spot_change_l1, res_search, -1.0)
        if rm_bool is not None:
            rm_roi = rm_bool[y0:y1, x0:x1].astype(np.float32)
            box_rm = cv2.blur(rm_roi, (2 * r + 1, 2 * r + 1))[r : roi.shape[0] - r, r : roi.shape[1] - r]
            if box_rm.shape == res_search.shape:
                res_search = np.where(box_rm <= self.max_origin_robot_frac, res_search, -1.0)

        max_val, max_loc, second_val = _distinct_peak(res_search, r)
        best_u = float(x0 + max_loc[0] + r)
        best_v = float(y0 + max_loc[1] + r)
        local_ok = (
            max_val >= self.min_zncc
            and (max_val - origin_zncc) >= self.min_zncc_margin
            and (second_val < 0.0 or (max_val - second_val) >= self.min_second_peak_margin)
        )

        # Guard F (Full-Frame Change-Masked Fallback): if local window lost the target after
        # Guard A/B/C confirmed it left origin (e.g. large D01/D02 teleport > search_radius_px),
        # fall back to full-frame change-masked ZNCC with stricter threshold + second-peak margin.
        if not local_ok and self.enable_global_fallback and h >= (2 * r + 3) and w >= (2 * r + 3):
            g_res = _eval_zncc_map(lab, tpl, active)
            if self._baseline_rgb is not None and self._baseline_rgb.shape == rgb.shape:
                g_diff = np.abs(rgb.astype(np.float32) - self._baseline_rgb.astype(np.float32)).mean(axis=2)
                g_box_diff = cv2.blur(g_diff, (2 * r + 1, 2 * r + 1))[r : h - r, r : w - r]
                if g_box_diff.shape == g_res.shape:
                    g_res = np.where(g_box_diff >= self.min_spot_change_l1, g_res, -1.0)
            if rm_bool is not None:
                g_box_rm = cv2.blur(rm_bool.astype(np.float32), (2 * r + 1, 2 * r + 1))[r : h - r, r : w - r]
                if g_box_rm.shape == g_res.shape:
                    g_res = np.where(g_box_rm <= self.max_origin_robot_frac, g_res, -1.0)
            g_max, g_loc, g_second = _distinct_peak(g_res, r)
            if (
                g_max >= self.global_min_zncc
                and (g_max - origin_zncc) >= self.min_zncc_margin
                and (g_second < 0.0 or (g_max - g_second) >= self.min_second_peak_margin)
            ):
                max_val = g_max
                best_u = float(g_loc[0] + r)
                best_v = float(g_loc[1] + r)
                local_ok = True

        # Guard D (Peak Dominance): require accepted local or global distinct peak
        if not local_ok:
            return val_rep, None

        # Reject matches falling on the robot's own pixels (check full patch overlap)
        bi, bj = max(0, min(w - 1, int(round(best_u)))), max(0, min(h - 1, int(round(best_v))))
        if rm_bool is not None:
            if rm_bool[bj, bi]:
                return val_rep, None
            nx0, nx1 = max(0, bi - r), min(w, bi + r + 1)
            ny0, ny1 = max(0, bj - r), min(h, bj + r + 1)
            if float(np.mean(rm_bool[ny0:ny1, nx0:nx1])) > self.max_origin_robot_frac:
                return val_rep, None

        disp_px = math.hypot(best_u - self._target.ref_uv[0], best_v - self._target.ref_uv[1])
        cam_model = envelope.camera_calib.get(cam)
        if cam_model is not None:
            new_pt = _ray_plane_world(cam_model, best_u, best_v, self._target.plane_z)
            if new_pt is not None:
                # Track recent pure-RGB world observations in simulation time (immune to cloud waits!)
                obs_t = self._obs_time_s(envelope)
                if not self._vel_hist or obs_t > self._vel_hist[-1][0] + 1e-6:
                    self._vel_hist.append((obs_t, float(new_pt[0]), float(new_pt[1])))
                vel = self._fit_velocity(obs_t)
                pred_pt = new_pt.copy()
                if vel is not None:
                    vx, vy = vel
                    spd = math.hypot(vx, vy)
                    if spd >= self.vel_min_speed_mps:
                        self._last_vel = (vx, vy)
                        dx_l = vx * self.vel_lead_s
                        dy_l = vy * self.vel_lead_s
                        lead_norm = math.hypot(dx_l, dy_l)
                        if lead_norm > self.vel_max_lead_m:
                            sc = self.vel_max_lead_m / lead_norm
                            dx_l *= sc
                            dy_l *= sc
                        pred_pt[0] += dx_l
                        pred_pt[1] += dy_l
                old_pt = np.asarray(self._target.target_xyz, dtype=np.float64)
                delta = pred_pt - old_pt
                disp = float(np.linalg.norm(delta))
                if disp >= self.move_thresh_m and disp_px >= self.min_disp_px:
                    # Never let the same static frame / identical sim_step form multiple confirmations!
                    _, cur_digest = _frame_thumb_gray_and_hash(rgb)
                    cur_key = (int(envelope.sim_step), cur_digest)
                    is_dup_frame = (
                        self._last_confirm_frame_key is not None
                        and (
                            cur_key[1] == self._last_confirm_frame_key[1]
                            or (cur_key[0] > 0 and cur_key[0] == self._last_confirm_frame_key[0])
                        )
                    )
                    if not is_dup_frame:
                        self._suspect_count += 1
                        self._last_confirm_frame_key = cur_key
                    if self._suspect_count < self.confirm_frames:
                        self._preempt_state = "suspect"
                        return val_rep, None
                    self._preempt_state = "confirmed"
                    self._scene_nonstationary = True
                    self._event_seq += 1
                    sig = PreemptSignal(
                        event_id=f"preempt_{envelope.generation}_{envelope.frame_id}_{self._event_seq}",
                        kind="target_moved",
                        arm=self._target.arm,
                        frame_id=envelope.frame_id,
                        mono_ts=envelope.mono_ts,
                        generation=envelope.generation,
                        anchor_id=self._target.anchor_id,
                        new_target_xyz=(round(float(pred_pt[0]), 4), round(float(pred_pt[1]), 4), round(float(pred_pt[2]), 4)),
                        delta_xyz_m=(round(float(delta[0]), 4), round(float(delta[1]), 4), round(float(delta[2]), 4)),
                        displacement_m=round(disp, 4),
                        occluded=False,
                        obstacle_provenance="pure_rgb_triangulation",
                        confidence=round(min(1.0, max(0.0, float(max_val))), 4),
                        obs_step=int(envelope.sim_step),
                    )
                    return val_rep, sig

        # Secondary check: sudden non-robot foreground intrusion in approach corridor ROI
        if corridor_uv_roi is not None and self._baseline_rgb is not None:
            cx0, cy0, cx1, cy1 = [int(v) for v in corridor_uv_roi]
            cx0, cy0 = max(0, cx0), max(0, cy0)
            cx1, cy1 = min(w, cx1), min(h, cy1)
            if cx1 > cx0 + 8 and cy1 > cy0 + 8:
                diff = np.abs(rgb[cy0:cy1, cx0:cx1].astype(np.float32) - self._baseline_rgb[cy0:cy1, cx0:cx1].astype(np.float32)).mean(axis=2)
                fg = diff >= self.obstacle_diff_thresh
                if robot_mask is not None:
                    fg &= ~np.asarray(robot_mask, dtype=bool)[cy0:cy1, cx0:cx1]
                area_frac = float(np.count_nonzero(fg)) / float(max(1, h * w))
                if area_frac >= self.obstacle_min_area_frac:
                    ys, xs = np.nonzero(fg)
                    obs_u = float(cx0 + np.median(xs))
                    obs_v = float(cy0 + np.median(ys))
                    obs_pt = _ray_plane_world(cam_model, obs_u, obs_v, self._target.plane_z + 0.04) if cam_model is not None else None
                    aabb = None
                    if obs_pt is not None:
                        half = 0.04
                        aabb = (
                            (round(float(obs_pt[0] - half), 4), round(float(obs_pt[1] - half), 4), round(float(obs_pt[2] - half), 4)),
                            (round(float(obs_pt[0] + half), 4), round(float(obs_pt[1] + half), 4), round(float(obs_pt[2] + half), 4)),
                        )
                    self._event_seq += 1
                    sig = PreemptSignal(
                        event_id=f"preempt_{envelope.generation}_{envelope.frame_id}_{self._event_seq}",
                        kind="sudden_obstacle",
                        arm=self._target.arm,
                        frame_id=envelope.frame_id,
                        mono_ts=envelope.mono_ts,
                        generation=envelope.generation,
                        anchor_id=self._target.anchor_id,
                        occluded=True,
                        obstacle_aabb_world=aabb,
                        obstacle_provenance="pure_rgb_triangulation",
                        confidence=round(min(0.95, 0.5 + 4.0 * area_frac), 4),
                        obs_step=int(envelope.sim_step),
                    )
                    return val_rep, sig

        return val_rep, None
