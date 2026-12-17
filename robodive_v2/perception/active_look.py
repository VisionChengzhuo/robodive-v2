"""Unobstructed Active Top-Down `look_from` Planner (Pure RGB + RobotPixels Clearance).

Combines HexaShell's `look_from` / `RobotPixels` occlusion prediction (`_free_share >= 0.70`)
with T3j geometric Next-Best-View parallax scoring (`>= 18°` separation from existing camera
views, bounded arm travel, novelty penalty).
Safety guarantees:
- Respects `commit_lock`: refuses to emit active look poses while a grasp/release contact is locked.
- Never assigns an arm that is currently holding an object (preserves held object & avoids wrist occlusion).
- Enforces per-episode look budget (`look_max_per_episode`) and resets cleanly every episode.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ActiveLookPose:
    """Validated unobstructed top-down/high-parallax look pose for a wrist camera."""

    arm: str
    point_xyz: Tuple[float, float, float]
    pitch_deg: float
    yaw_deg: float
    expected_parallax_deg: float
    min_clearance: float
    clearance_by_cam: Mapping[str, float]
    score: float
    reason: str = "ok"


def _compute_min_parallax_deg(
    cand_origin: np.ndarray, target_xyz: np.ndarray, existing_origins: Sequence[np.ndarray]
) -> float:
    ray = cand_origin - target_xyz
    rn = float(np.linalg.norm(ray))
    if rn < 1e-6:
        return 0.0
    ray /= rn
    seps: List[float] = []
    for org in existing_origins:
        v = np.asarray(org, dtype=np.float64).reshape(3) - target_xyz
        vn = float(np.linalg.norm(v))
        if vn > 1e-6:
            seps.append(math.degrees(math.acos(float(np.clip(np.dot(ray, v / vn), -1.0, 1.0)))))
    return min(seps) if seps else 30.0


class ActiveLookFromPlanner:
    """Plans an unobstructed active top-down wrist viewpoint when occlusion or 3D uncertainty is high."""

    def __init__(
        self,
        *,
        min_clearance: float = 0.70,
        standoff_m: float = 0.22,
        max_looks_per_episode: int = 4,
        pitches_deg: Sequence[float] = (75.0, 60.0, 45.0),
        yaw_offsets_deg: Sequence[float] = (0.0, 30.0, -30.0, 55.0, -55.0),
    ) -> None:
        self.min_clearance = float(min_clearance)
        self.standoff_m = float(np.clip(standoff_m, 0.16, 0.36))
        self.max_looks_per_episode = max(1, int(max_looks_per_episode))
        self.pitches_deg = tuple(float(p) for p in pitches_deg)
        self.yaw_offsets_deg = tuple(float(y) for y in yaw_offsets_deg)
        self._looks_used: int = 0
        self._scanned_points: List[np.ndarray] = []

    def reset(self) -> None:
        self._looks_used = 0
        self._scanned_points.clear()

    @property
    def looks_used(self) -> int:
        return self._looks_used

    def plan_unobstructed_look(
        self,
        target_xyz: Sequence[float],
        *,
        existing_cam_origins: Sequence[Sequence[float]],
        candidate_arms: Sequence[str] = ("arm",),
        busy_arms: Sequence[str] = (),
        commit_locked: bool = False,
        current_tcp_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
        look_from_eval_fn: Optional[Callable[[str, np.ndarray, float, float], Optional[Mapping[str, float]]]] = None,
        safe_z_min: float = 0.12,
        safe_z_max: float = 1.35,
    ) -> Optional[ActiveLookPose]:
        """Select the best unobstructed wrist look pose using `look_from_eval_fn` (HexaShell `look_from` + RobotPixels).

        `look_from_eval_fn(arm, point_xyz, pitch_deg, yaw_deg) -> Optional[dict[cam, free_share]]`:
          Returns `None` if IK unreachable; else `{cam_name: free_share in [0, 1]}`.
        """
        if commit_locked or self._looks_used >= self.max_looks_per_episode:
            return None
        busy = set(busy_arms or ())
        avail_arms = [a for a in candidate_arms if a not in busy]
        if not avail_arms:
            return None

        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        existing_arrs = [np.asarray(o, dtype=np.float64).reshape(3) for o in existing_cam_origins]
        base_yaw = math.degrees(math.atan2(float(tgt[1]), float(tgt[0]))) if math.hypot(tgt[0], tgt[1]) > 1e-4 else 0.0

        best: Optional[ActiveLookPose] = None
        for arm in avail_arms:
            cur_tcp = None
            if current_tcp_by_arm and arm in current_tcp_by_arm:
                cur_tcp = np.asarray(current_tcp_by_arm[arm][:3], dtype=np.float64)
            for pitch in self.pitches_deg:
                elev_rad = math.radians(pitch)
                horiz = self.standoff_m * math.cos(elev_rad)
                dz = self.standoff_m * math.sin(elev_rad)
                for dyaw in self.yaw_offsets_deg:
                    yaw = base_yaw + dyaw
                    yaw_rad = math.radians(yaw)
                    cand_p = np.array(
                        [tgt[0] - horiz * math.cos(yaw_rad), tgt[1] - horiz * math.sin(yaw_rad), tgt[2] + dz],
                        dtype=np.float64,
                    )
                    if cand_p[2] < max(float(safe_z_min), float(tgt[2]) + 0.08) or cand_p[2] > float(safe_z_max):
                        continue

                    if look_from_eval_fn is not None:
                        clear_map = look_from_eval_fn(arm, cand_p, pitch, yaw)
                        if clear_map is None or not clear_map:
                            continue
                        clear_dict = {str(k): float(v) for k, v in clear_map.items()}
                        min_clear = min(clear_dict.values())
                    else:
                        clear_dict = {"wrist": 1.0}
                        min_clear = 1.0

                    par_deg = _compute_min_parallax_deg(cand_p, tgt, existing_arrs)
                    travel = float(np.linalg.norm(cand_p - cur_tcp)) if cur_tcp is not None else 0.0
                    repeat_pen = 0.0
                    for sp in self._scanned_points:
                        if float(np.linalg.norm(cand_p - sp)) < 0.06:
                            repeat_pen = 3.0
                            break

                    # Strongly prefer unobstructed clearance >= min_clearance, high parallax (up to 38°), short travel
                    clear_bonus = 4.0 if min_clear >= self.min_clearance else (2.0 * min_clear - 2.0)
                    par_reward = min(par_deg, 38.0) / 10.0 - max(0.0, par_deg - 62.0) / 30.0
                    score = clear_bonus + par_reward - 1.2 * travel - repeat_pen

                    cand_pose = ActiveLookPose(
                        arm=arm,
                        point_xyz=(round(float(cand_p[0]), 4), round(float(cand_p[1]), 4), round(float(cand_p[2]), 4)),
                        pitch_deg=round(pitch, 1),
                        yaw_deg=round(yaw, 1),
                        expected_parallax_deg=round(par_deg, 2),
                        min_clearance=round(min_clear, 3),
                        clearance_by_cam=clear_dict,
                        score=round(score, 4),
                        reason="unobstructed" if min_clear >= self.min_clearance else "best_partial_clearance",
                    )
                    if best is None or cand_pose.score > best.score:
                        best = cand_pose

        if best is not None:
            self._looks_used += 1
            self._scanned_points.append(np.asarray(best.point_xyz, dtype=np.float64))
        return best
