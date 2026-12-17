"""Object-agnostic zero-progress deadlock hard interceptor (System-1).

Detects repeating zero-progress cycles strictly from generic physical & visual signals:
- Masked RGB L1 change between consecutive real post-action frames (robot pixels excluded
  when available, heartbeat frames ignored),
- Net TCP displacement and gripper opening change,
- Repeated identical subgoal/action signatures.

Zero task-specific or object-specific logic; resets cleanly every episode.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Mapping, Optional, Sequence

import cv2
import numpy as np

from .types import FrameEnvelope, StallVerdict


def compute_rgb_delta_l1(
    rgb_a: Any,
    rgb_b: Any,
    *,
    exclude_mask: Any = None,
    thumb_side: int = 96,
) -> float:
    """Compute normalized [0, 1] mean L1 pixel difference between two RGB frames (off-robot)."""
    if rgb_a is None or rgb_b is None:
        return 1.0
    a = np.asarray(rgb_a)
    b = np.asarray(rgb_b)
    if a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2] or a.size == 0:
        return 1.0
    a_s = cv2.resize(a[:, :, :3], (thumb_side, thumb_side), interpolation=cv2.INTER_AREA).astype(np.float32)
    b_s = cv2.resize(b[:, :, :3], (thumb_side, thumb_side), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = np.abs(a_s - b_s).mean(axis=2) / 255.0
    if exclude_mask is not None:
        m = np.asarray(exclude_mask, dtype=bool)
        if m.shape == a.shape[:2]:
            m_s = cv2.resize(m.astype(np.uint8), (thumb_side, thumb_side), interpolation=cv2.INTER_NEAREST) > 0
            valid = ~m_s
            if int(np.count_nonzero(valid)) >= 64:
                return float(diff[valid].mean())
    return float(diff.mean())


def _extract_primary_tcp_and_grip(fk_state: Mapping[str, Any]) -> tuple[Optional[np.ndarray], Optional[float]]:
    if not isinstance(fk_state, Mapping):
        return None, None
    tcp = fk_state.get("tcp_xyz") or fk_state.get("tcp_pose")
    grip = fk_state.get("gripper")
    if tcp is None and isinstance(fk_state.get("arms"), Mapping):
        # Average/concat multi-arm TCPs deterministically
        pts = []
        grips = []
        for arm_name in sorted(fk_state["arms"].keys()):
            arm_st = fk_state["arms"][arm_name]
            if isinstance(arm_st, Mapping):
                at = arm_st.get("at") or arm_st.get("tcp_xyz")
                if at is not None and len(at) >= 3:
                    pts.extend([float(at[0]), float(at[1]), float(at[2])])
                if arm_st.get("gripper") is not None:
                    grips.append(float(arm_st["gripper"]))
        if pts:
            tcp = pts
        if grips:
            grip = sum(grips) / len(grips)
    tcp_arr = np.asarray(tcp, dtype=np.float64).reshape(-1) if tcp is not None else None
    grip_f = float(grip) if grip is not None and math.isfinite(float(grip)) else None
    return tcp_arr, grip_f


class ObjectAgnosticStallGuard:
    """Hard-intercepts true zero-progress deadlocks without any object/task heuristics."""

    def __init__(
        self,
        *,
        max_streak: int = 3,
        visual_l1_eps: float = 0.012,
        tcp_delta_eps_m: float = 0.008,
        gripper_delta_eps: float = 0.03,
        primary_cams: Sequence[str] = ("head", "agentview", "third_person"),
    ) -> None:
        self.max_streak = max(2, int(max_streak))
        self.visual_l1_eps = float(visual_l1_eps)
        self.tcp_delta_eps_m = float(tcp_delta_eps_m)
        self.gripper_delta_eps = float(gripper_delta_eps)
        self.primary_cams = tuple(primary_cams)
        self._last_frame: Optional[FrameEnvelope] = None
        self._recent_sigs: Deque[str] = deque(maxlen=6)
        self._streak: int = 0

    def reset(self) -> None:
        self._last_frame = None
        self._recent_sigs.clear()
        self._streak = 0

    def _pick_cam(self, env_a: FrameEnvelope, env_b: FrameEnvelope) -> Optional[str]:
        for c in self.primary_cams:
            if c in env_a.rgb_by_cam and c in env_b.rgb_by_cam:
                return c
        common = [c for c in env_b.rgb_by_cam.keys() if c in env_a.rgb_by_cam]
        return common[0] if common else None

    def observe(self, envelope: FrameEnvelope, *, subgoal_signature: str = "") -> StallVerdict:
        """Evaluate whether consecutive real post-action frames show zero physical progress."""
        if envelope.is_heartbeat:
            return StallVerdict(
                stalled=False,
                streak=self._streak,
                reason="heartbeat_ignored",
                frame_id=envelope.frame_id,
                mono_ts=envelope.mono_ts,
            )

        sig = str(subgoal_signature or "").strip()
        if self._last_frame is None:
            self._last_frame = envelope
            if sig:
                self._recent_sigs.append(sig)
            return StallVerdict(
                stalled=False,
                streak=0,
                reason="baseline_frame",
                frame_id=envelope.frame_id,
                mono_ts=envelope.mono_ts,
            )

        cam = self._pick_cam(self._last_frame, envelope)
        vis_delta = 1.0
        if cam is not None:
            m_prev = self._last_frame.robot_masks_by_cam.get(cam)
            m_curr = envelope.robot_masks_by_cam.get(cam)
            excl = None
            if m_prev is not None and m_curr is not None:
                excl = np.asarray(m_prev, dtype=bool) | np.asarray(m_curr, dtype=bool)
            elif m_curr is not None:
                excl = np.asarray(m_curr, dtype=bool)
            vis_delta = compute_rgb_delta_l1(
                self._last_frame.rgb_by_cam[cam],
                envelope.rgb_by_cam[cam],
                exclude_mask=excl,
            )

        tcp_prev, g_prev = _extract_primary_tcp_and_grip(self._last_frame.fk_state)
        tcp_curr, g_curr = _extract_primary_tcp_and_grip(envelope.fk_state)
        tcp_delta = 0.0
        if tcp_prev is not None and tcp_curr is not None and tcp_prev.shape == tcp_curr.shape:
            tcp_delta = float(np.linalg.norm(tcp_curr - tcp_prev))
        grip_delta = abs(g_curr - g_prev) if (g_prev is not None and g_curr is not None) else 0.0

        sig_repeating = bool(sig and len(self._recent_sigs) >= 1 and self._recent_sigs[-1] == sig)
        no_visual_change = vis_delta <= self.visual_l1_eps
        no_proprio_change = tcp_delta <= self.tcp_delta_eps_m and grip_delta <= self.gripper_delta_eps

        if no_visual_change and (no_proprio_change or sig_repeating):
            self._streak += 1
        else:
            self._streak = 0

        self._last_frame = envelope
        if sig:
            self._recent_sigs.append(sig)

        stalled = self._streak >= self.max_streak
        reason = (
            f"zero_progress_deadlock(streak={self._streak},vis_l1={vis_delta:.4f},"
            f"tcp_d={tcp_delta:.4f}m,grip_d={grip_delta:.3f})"
            if stalled
            else "progress_ok"
        )
        return StallVerdict(
            stalled=stalled,
            streak=self._streak,
            reason=reason,
            visual_delta_l1=round(vis_delta, 5),
            tcp_delta_m=round(tcp_delta, 5),
            gripper_delta=round(grip_delta, 4),
            frame_id=envelope.frame_id,
            mono_ts=envelope.mono_ts,
        )
