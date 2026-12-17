"""Collision-Free Whole-Trajectory Joint Spline Planner, CPU LM Handover & K=4 Bimanual Alignment.

Design invariants:
- Long-range (`>= 0.05m`, non-contact): plans collision-free joint-space splines over pure robot
  URDF kinematics + pure-RGB/FK calibrated tabletop & verified pure-RGB obstacle AABBs ONLY.
  Hard-rejects any simulator GT object box or depth point cloud via `assert_pure_rgb_collision_scene`.
- Short-range (`< 0.05m` or `contact=True` or `gentle=True`): seamless handover to millisecond
  CPU Levenberg-Marquardt IK for fine compliant contact control.
- Dual-arm `K=4` time-aligned (`steps = max(len_L, len_R)`) collision-free pair selection ported
  from RoboDive T5p (`a095cd3`), 100% object-agnostic.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from .contracts import (
    DryRunReport,
    MotionOp,
    PathMode,
    PureRGBCollisionScene,
    SceneObstacleBox,
    assert_pure_rgb_collision_scene,
)
from .otg import euler_xyz_to_mat, mat_to_euler_xyz, rotmat_to_rotvec, slerp_rotmat

LONG_RANGE_THRESHOLD_M: float = 0.05
DEFAULT_INTER_ARM_CLEARANCE_M: float = 0.08
DEFAULT_TABLE_TIP_CLEARANCE_M: float = 0.002
DEFAULT_TABLE_JOINT_CLEARANCE_M: float = 0.015
DEFAULT_OBSTACLE_MARGIN_M: float = 0.030
DEFAULT_SWING_OFF_M: float = 0.030


class ArmKinematicsBackend(Protocol):
    """Minimal pure-URDF kinematics interface satisfied by HexaShell `ArmChain` adapters or mocks."""

    dof: int
    q_min: np.ndarray
    q_max: np.ndarray

    def fk_tcp(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(pos_3, rot_3x3)` of the grasp point in world frame."""
        ...

    def link_points(self, q: Sequence[float]) -> np.ndarray:
        """Return `(N, 3)` world positions along the arm's links (shoulder -> elbow -> wrist -> tip)."""
        ...

    def solve_lm_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: Sequence[float],
        *,
        max_iters: int = 80,
    ) -> Tuple[bool, np.ndarray, float, float]:
        """Millisecond CPU Levenberg-Marquardt IK returning `(ok, q_sol, pos_err_m, rot_err_rad)`."""
        ...


class HexaShellArmChainAdapter:
    """Zero-copy adapter wrapping `hexashell.motion.chain.ArmChain` + `hexashell.motion.ik`."""

    def __init__(self, arm_chain: Any, ik_module: Any) -> None:
        self._chain = arm_chain
        self._ik = ik_module
        self.dof = len(arm_chain.rig.joint_ranges)
        self.q_min = np.array([float(lo) for lo, _ in arm_chain.rig.joint_ranges], dtype=np.float64)
        self.q_max = np.array([float(hi) for _, hi in arm_chain.rig.joint_ranges], dtype=np.float64)

    def fk_tcp(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        T = self._chain.grasp_pose(np.asarray(q, dtype=np.float64))
        return T[:3, 3].copy(), T[:3, :3].copy()

    def link_points(self, q: Sequence[float]) -> np.ndarray:
        frames = self._chain.frames(np.asarray(q, dtype=np.float64))
        pts = [f[:3, 3].copy() for f in frames]
        pts.append(self._chain.grasp_pose(np.asarray(q, dtype=np.float64))[:3, 3].copy())
        return np.asarray(pts, dtype=np.float64)

    def solve_lm_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: Sequence[float],
        *,
        max_iters: int = 80,
    ) -> Tuple[bool, np.ndarray, float, float]:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(target_rot, dtype=np.float64)
        T[:3, 3] = np.asarray(target_pos, dtype=np.float64)
        sol = self._ik.refine(self._chain, T, np.asarray(q_seed, dtype=np.float64), iterations=max_iters)
        return bool(sol.reached and sol.clear), np.asarray(sol.q, dtype=np.float64), float(sol.pos_err), float(sol.rot_err)


class AnalyticCartesianArmKinematics:
    """Fast pure-NumPy 6-DoF kinematic backend (for CPU testing & workspace-only fallback).

    Maps `q = [x_off, y_off, z_off, roll, pitch, yaw]` with a realistic 3-link shoulder->elbow->TCP
    skeleton anchored at `base_pos` so segment-segment clearance, joint limits, and damped LM IK
    exercise real geometric computations without requiring MuJoCo or Isaac Sim.
    """

    def __init__(
        self,
        base_pos: Sequence[float] = (0.0, 0.0, 0.765),
        max_reach_m: float = 0.78,
        q_min: Optional[Sequence[float]] = None,
        q_max: Optional[Sequence[float]] = None,
    ) -> None:
        self.base_pos = np.asarray(base_pos, dtype=np.float64).reshape(3)
        self.max_reach_m = float(max_reach_m)
        self.dof = 6
        self.q_min = (
            np.asarray(q_min, dtype=np.float64)
            if q_min is not None
            else np.array([-0.80, -0.80, -0.25, -math.pi, -math.pi, -math.pi], dtype=np.float64)
        )
        self.q_max = (
            np.asarray(q_max, dtype=np.float64)
            if q_max is not None
            else np.array([0.80, 0.80, 0.85, math.pi, math.pi, math.pi], dtype=np.float64)
        )

    def fk_tcp(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        qa = np.asarray(q, dtype=np.float64).reshape(6)
        pos = self.base_pos + qa[:3]
        rot = euler_xyz_to_mat(qa[3:6])
        return pos, rot

    def link_points(self, q: Sequence[float]) -> np.ndarray:
        tcp, _ = self.fk_tcp(q)
        shoulder = self.base_pos + np.array([0.0, 0.0, 0.18], dtype=np.float64)
        mid = 0.5 * (shoulder + tcp)
        elbow = mid + np.array([0.0, 0.0, 0.14], dtype=np.float64)
        wrist = tcp + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        return np.vstack([self.base_pos, shoulder, elbow, wrist, tcp])

    def solve_lm_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: Sequence[float],
        *,
        max_iters: int = 40,
    ) -> Tuple[bool, np.ndarray, float, float]:
        tgt_p = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tgt_R = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
        rel = tgt_p - self.base_pos
        dist = float(np.linalg.norm(rel))
        if dist > self.max_reach_m + 1e-6:
            # Clamp to sphere boundary and return unreachable
            clamped = rel * (self.max_reach_m / max(dist, 1e-9))
            q_best = np.clip(np.concatenate([clamped, mat_to_euler_xyz(tgt_R)]), self.q_min, self.q_max)
            p_b, R_b = self.fk_tcp(q_best)
            return (
                False,
                q_best,
                float(np.linalg.norm(tgt_p - p_b)),
                float(np.linalg.norm(rotmat_to_rotvec(tgt_R @ R_b.T))),
            )
        # Damped LM refinement from seed
        q = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(6).copy(), self.q_min, self.q_max)
        tgt_rpy = mat_to_euler_xyz(tgt_R)
        q_goal = np.clip(np.concatenate([rel, tgt_rpy]), self.q_min, self.q_max)
        damp = 1e-3
        for _ in range(max_iters):
            diff = q_goal - q
            if float(np.linalg.norm(diff[:3])) < 1e-5 and float(np.linalg.norm(diff[3:6])) < 1e-4:
                break
            q = np.clip(q + diff / (1.0 + damp), self.q_min, self.q_max)
            damp = max(1e-6, damp * 0.5)
        p_out, R_out = self.fk_tcp(q)
        pos_err = float(np.linalg.norm(tgt_p - p_out))
        rot_err = float(np.linalg.norm(rotmat_to_rotvec(tgt_R @ R_out.T)))
        ok = pos_err <= 0.002 and rot_err <= math.radians(1.5)
        return ok, q, pos_err, rot_err


# ---------------------------------------------------------------------------
# Exact 3D Segment-Segment & Point-AABB Geometry (Pure NumPy)
# ---------------------------------------------------------------------------
def segment_segment_distance_m(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Exact minimum Euclidean distance between 3D line segments `[p1, q1]` and `[p2, q2]`."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = max(0.0, min(1.0, (b * f - c * e) / denom)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))
    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return float(np.linalg.norm(c1 - c2))


def compute_bimanual_clearance_m(pts_left: np.ndarray, pts_right: np.ndarray) -> float:
    """Minimum link-segment distance between two arm skeletons `(N_L, 3)` and `(N_R, 3)`."""
    min_d = float("inf")
    for i in range(len(pts_left) - 1):
        for j in range(len(pts_right) - 1):
            d = segment_segment_distance_m(pts_left[i], pts_left[i + 1], pts_right[j], pts_right[j + 1])
            if d < min_d:
                min_d = d
    return min_d


def _point_hits_aabb(pt: np.ndarray, box: SceneObstacleBox, margin_m: float = DEFAULT_OBSTACLE_MARGIN_M) -> bool:
    return (
        box.min_xyz[0] - margin_m <= float(pt[0]) <= box.max_xyz[0] + margin_m
        and box.min_xyz[1] - margin_m <= float(pt[1]) <= box.max_xyz[1] + margin_m
        and box.min_xyz[2] - margin_m <= float(pt[2]) <= box.max_xyz[2] + margin_m
    )


def _segment_hits_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    box: SceneObstacleBox,
    margin_m: float = DEFAULT_OBSTACLE_MARGIN_M,
) -> bool:
    lo = np.asarray(box.min_xyz, dtype=np.float64) - float(margin_m)
    hi = np.asarray(box.max_xyz, dtype=np.float64) + float(margin_m)
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        if abs(float(d[i])) < 1e-12:
            if p0[i] < lo[i] or p0[i] > hi[i]:
                return False
        else:
            inv = 1.0 / float(d[i])
            t1 = (lo[i] - p0[i]) * inv
            t2 = (hi[i] - p0[i]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def resample_joint_path_time_aligned(
    q_start: np.ndarray,
    waypoints: Sequence[np.ndarray],
    target_steps: int,
) -> List[np.ndarray]:
    """Uniformly time-align joint-space path `[q_start, *waypoints]` onto `target_steps` knots."""
    seq = [np.asarray(q_start, dtype=np.float64).copy()] + [
        np.asarray(q, dtype=np.float64).copy() for q in waypoints
    ]
    n_out = max(2, int(target_steps))
    if len(seq) == 1:
        return [seq[0].copy() for _ in range(n_out)]
    if len(seq) == n_out:
        return [q.copy() for q in seq]
    seg_lens = [float(np.linalg.norm(seq[i + 1] - seq[i])) for i in range(len(seq) - 1)]
    total_len = sum(seg_lens)
    if total_len <= 1e-9:
        return [seq[-1].copy() for _ in range(n_out)]
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl)
    out: List[np.ndarray] = []
    for k in range(n_out):
        s_tgt = total_len * (float(k) / float(n_out - 1))
        lo = 0
        while lo + 1 < len(cum) - 1 and cum[lo + 1] < s_tgt:
            lo += 1
        d_seg = cum[lo + 1] - cum[lo]
        alpha = 0.0 if d_seg <= 1e-12 else float(np.clip((s_tgt - cum[lo]) / d_seg, 0.0, 1.0))
        out.append(((1.0 - alpha) * seq[lo] + alpha * seq[lo + 1]).copy())
    return out


# ---------------------------------------------------------------------------
# Whole-Trajectory Joint Spline Planner & K=4 Bimanual Time-Aligned Selection
# ---------------------------------------------------------------------------
@dataclass
class SplinePlan:
    ok: bool
    arm: str
    joint_waypoints: List[np.ndarray] = field(default_factory=list)
    backend: str = ""  # "cpu_lm_contact" | "line_spline" | "curobo_pure_rgb" | "homotopy_arch" | "swing"
    path_kind: str = "line"
    used_lm_contact_handover: bool = False
    est_duration_s: float = 0.0
    solve_ms: float = 0.0
    reason: str = ""


@dataclass
class BimanualK4Plan:
    ok: bool
    left_plan: Optional[SplinePlan]
    right_plan: Optional[SplinePlan]
    aligned_steps: int = 0
    min_clearance_m: float = 0.0
    candidates_evaluated: int = 0
    solve_ms: float = 0.0
    reason: str = ""


class WholeTrajectorySplinePlanner:
    """Plans >=5cm collision-free joint splines and <5cm CPU LM contact segments.

    Strict compliance:
    - Calls `assert_pure_rgb_collision_scene(scene)` on EVERY planning / dry_run entry point.
    - Never injects simulator ground-truth boxes or simulator depth clouds.
    """

    def __init__(
        self,
        kin_by_arm: Mapping[str, ArmKinematicsBackend],
        *,
        curobo_hook: Optional[Callable[[str, np.ndarray, np.ndarray, Dict[str, Any]], Optional[List[np.ndarray]]]] = None,
        step_dt_s: float = 0.04,
        nominal_speed_mps: float = 0.28,
        min_arm_clearance_m: float = DEFAULT_INTER_ARM_CLEARANCE_M,
    ) -> None:
        self.kin_by_arm: Dict[str, ArmKinematicsBackend] = dict(kin_by_arm)
        self._curobo_hook = curobo_hook
        self.step_dt_s = float(step_dt_s)
        self.nominal_speed_mps = float(nominal_speed_mps)
        self.min_arm_clearance_m = float(min_arm_clearance_m)

    def _validate_knot(
        self,
        kin: ArmKinematicsBackend,
        q: np.ndarray,
        scene: Optional[PureRGBCollisionScene],
        *,
        check_obstacles: bool = True,
    ) -> Tuple[bool, str]:
        if not np.all(np.isfinite(q)):
            return False, "non_finite_q"
        if np.any(q < kin.q_min - 1e-4) or np.any(q > kin.q_max + 1e-4):
            return False, "joint_limit_exceeded"
        if scene is None:
            return True, ""
        pts = kin.link_points(q)
        if scene.table_z_m is not None:
            tz = float(scene.table_z_m)
            x0, x1 = scene.table_x_bounds
            y0, y1 = scene.table_y_bounds
            # Check intermediate links + tip against pure-RGB/FK tabletop plane
            for idx in range(1, len(pts)):
                p = pts[idx]
                if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                    clr = DEFAULT_TABLE_TIP_CLEARANCE_M if idx == len(pts) - 1 else DEFAULT_TABLE_JOINT_CLEARANCE_M
                    if p[2] < tz + clr:
                        return False, f"table_clearance_violation(link={idx},z={p[2]:.4f}<{tz+clr:.4f})"
        if check_obstacles and scene.obstacles:
            # Check wrist + TCP segment and intermediate links against pure-RGB estimated obstacles
            for obs in scene.obstacles:
                if _point_hits_aabb(pts[-1], obs):
                    return False, f"rgb_obstacle_hit:{obs.box_id}"
                for idx in range(1, len(pts) - 1):
                    if _segment_hits_aabb(pts[idx], pts[idx + 1], obs):
                        return False, f"rgb_obstacle_link_hit:{obs.box_id}"
        return True, ""

    def _validate_trajectory(
        self,
        kin: ArmKinematicsBackend,
        waypoints: Sequence[np.ndarray],
        scene: Optional[PureRGBCollisionScene],
        *,
        other_arm_pts: Optional[np.ndarray] = None,
        check_obstacles: bool = True,
    ) -> Tuple[bool, str]:
        if not waypoints:
            return False, "empty_waypoints"
        for q in waypoints:
            ok, why = self._validate_knot(kin, q, scene, check_obstacles=check_obstacles)
            if not ok:
                return False, why
            if other_arm_pts is not None:
                clr = compute_bimanual_clearance_m(kin.link_points(q), other_arm_pts)
                if clr < self.min_arm_clearance_m:
                    return False, f"inter_arm_collision(gap={clr:.3f}m<{self.min_arm_clearance_m:.3f}m)"
        return True, ""

    def _plan_cartesian_via_chain(
        self,
        kin: ArmKinematicsBackend,
        q_start: np.ndarray,
        via_points: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        step_m: float = 0.02,
        step_rad: float = math.radians(8.0),
        max_iters: int = 35,
    ) -> Tuple[bool, List[np.ndarray], str]:
        p_cur, R_cur = kin.fk_tcp(q_start)
        q_prev = q_start.copy()
        waypoints: List[np.ndarray] = []
        for p_tgt, R_tgt in via_points:
            dist = float(np.linalg.norm(p_tgt - p_cur))
            ang = float(np.linalg.norm(rotmat_to_rotvec(R_tgt @ R_cur.T)))
            n_seg = max(1, int(math.ceil(max(dist / max(1e-4, step_m), ang / max(1e-4, step_rad)))))
            for k in range(1, n_seg + 1):
                s = float(k) / float(n_seg)
                pk = (1.0 - s) * p_cur + s * p_tgt
                Rk = slerp_rotmat(R_cur, R_tgt, s)
                ok, qk, _, _ = kin.solve_lm_ik(pk, Rk, q_prev, max_iters=max_iters)
                if not ok:
                    return False, [], f"ik_failed_seg_knot_{k}/{n_seg}"
                waypoints.append(qk)
                q_prev = qk
            p_cur, R_cur = p_tgt, R_tgt
        return True, waypoints, ""

    def plan_motion(
        self,
        arm: str,
        q_start: Sequence[float],
        target_pos: Sequence[float],
        target_rot: np.ndarray,
        *,
        scene: Any = None,
        path: PathMode = "auto",
        contact: bool = False,
        gentle: bool = False,
        other_arm_q: Optional[Tuple[str, Sequence[float]]] = None,
    ) -> SplinePlan:
        """Plan either <5cm CPU LM contact trajectory or >=5cm pure-RGB collision-free spline."""
        t0 = time.perf_counter()
        # Hard anti-leak check BEFORE any planning!
        assert_pure_rgb_collision_scene(scene)
        rgb_scene = scene if isinstance(scene, PureRGBCollisionScene) else None

        if arm not in self.kin_by_arm:
            return SplinePlan(ok=False, arm=arm, reason=f"unknown_arm:{arm}", solve_ms=(time.perf_counter() - t0) * 1000.0)
        kin = self.kin_by_arm[arm]
        qs = np.asarray(q_start, dtype=np.float64).copy()
        p_start, R_start = kin.fk_tcp(qs)
        p_goal = np.asarray(target_pos, dtype=np.float64).reshape(3)
        R_goal = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)

        other_pts: Optional[np.ndarray] = None
        if other_arm_q is not None and other_arm_q[0] in self.kin_by_arm:
            other_pts = self.kin_by_arm[other_arm_q[0]].link_points(other_arm_q[1])

        dist_m = float(np.linalg.norm(p_goal - p_start))
        is_short_or_contact = contact or gentle or (dist_m < LONG_RANGE_THRESHOLD_M)

        # ------------------------------------------------------------------
        # Regime A (<5cm or contact=True or gentle=True): Millisecond CPU LM handover
        # ------------------------------------------------------------------
        if is_short_or_contact:
            step_m = 0.008 if (contact or gentle) else 0.015
            ok_c, wps, why = self._plan_cartesian_via_chain(kin, qs, [(p_goal, R_goal)], step_m=step_m)
            if ok_c:
                # Contact moves intentionally touch surfaces; still forbid hard obstacle penetration if non-contact
                ok_v, why_v = self._validate_trajectory(
                    kin, wps, rgb_scene, other_arm_pts=other_pts, check_obstacles=not contact
                )
                if ok_v:
                    est_s = max(self.step_dt_s, len(wps) * self.step_dt_s)
                    return SplinePlan(
                        ok=True,
                        arm=arm,
                        joint_waypoints=wps,
                        backend="cpu_lm_contact",
                        path_kind="line",
                        used_lm_contact_handover=True,
                        est_duration_s=est_s,
                        solve_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                why = why_v
            return SplinePlan(
                ok=False,
                arm=arm,
                backend="cpu_lm_contact",
                used_lm_contact_handover=True,
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                reason=why or "lm_contact_ik_failed",
            )

        # ------------------------------------------------------------------
        # Regime B (>=5cm, non-contact): Pure-RGB collision-free whole-trajectory spline
        # ------------------------------------------------------------------
        # Candidate 1: Straight-line Cartesian spline
        last_why = ""
        if path in ("auto", "line"):
            ok_l, wps_l, why_l = self._plan_cartesian_via_chain(kin, qs, [(p_goal, R_goal)], step_m=0.02)
            if ok_l:
                ok_v, why_v = self._validate_trajectory(kin, wps_l, rgb_scene, other_arm_pts=other_pts)
                if ok_v:
                    return SplinePlan(
                        ok=True,
                        arm=arm,
                        joint_waypoints=wps_l,
                        backend="line_spline",
                        path_kind="line",
                        est_duration_s=max(self.step_dt_s, dist_m / max(0.05, self.nominal_speed_mps)),
                        solve_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                last_why = why_v
            else:
                last_why = why_l

        # Candidate 2: Optional robot-only + pure-RGB cuRobo hook (already scene-audited above!)
        if self._curobo_hook is not None and path in ("auto", "swing"):
            ok_g, q_goal, _, _ = kin.solve_lm_ik(p_goal, R_goal, qs)
            if ok_g:
                cb_scene = rgb_scene.to_curobo_scene_model() if rgb_scene is not None else {}
                assert_pure_rgb_collision_scene(cb_scene)
                cb_wps = self._curobo_hook(arm, qs, q_goal, cb_scene)
                if cb_wps:
                    ok_v, why_v = self._validate_trajectory(kin, cb_wps, rgb_scene, other_arm_pts=other_pts)
                    if ok_v:
                        return SplinePlan(
                            ok=True,
                            arm=arm,
                            joint_waypoints=[np.asarray(q, dtype=np.float64) for q in cb_wps],
                            backend="curobo_pure_rgb",
                            path_kind="spline",
                            est_duration_s=max(self.step_dt_s, len(cb_wps) * self.step_dt_s),
                            solve_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    last_why = why_v

        # Candidate 3: Geometric homotopy collision-free bypasses (trapezoidal lift-over & lateral box-bypass)
        if path in ("auto", "swing"):
            mid_p = 0.5 * (p_start + p_goal)
            mid_R = slerp_rotmat(R_start, R_goal, 0.5)
            horiz = p_goal - p_start
            horiz[2] = 0.0
            hn = float(np.linalg.norm(horiz))
            lat = np.array([-horiz[1] / hn, horiz[0] / hn, 0.0], dtype=np.float64) if hn > 1e-6 else np.array([0.0, 1.0, 0.0])
            top_z = max(float(p_start[2]), float(p_goal[2]))
            via_candidates: List[Tuple[str, List[Tuple[np.ndarray, np.ndarray]]]] = [
                # Trapezoidal lift-traverse-descend arches (clears obstacle corners cleanly!)
                (
                    "homotopy_trap_z_12",
                    [
                        (np.array([p_start[0], p_start[1], top_z + 0.12]), R_start),
                        (np.array([p_goal[0], p_goal[1], top_z + 0.12]), R_goal),
                        (p_goal, R_goal),
                    ],
                ),
                (
                    "homotopy_trap_z_22",
                    [
                        (np.array([p_start[0], p_start[1], top_z + 0.22]), R_start),
                        (np.array([p_goal[0], p_goal[1], top_z + 0.22]), R_goal),
                        (p_goal, R_goal),
                    ],
                ),
                # Lateral box-bypass (slides clear around tall pillars in +/- lateral axis)
                (
                    "homotopy_lat_box_pos",
                    [
                        (p_start + lat * 0.14, R_start),
                        (p_goal + lat * 0.14, R_goal),
                        (p_goal, R_goal),
                    ],
                ),
                (
                    "homotopy_lat_box_neg",
                    [
                        (p_start - lat * 0.14, R_start),
                        (p_goal - lat * 0.14, R_goal),
                        (p_goal, R_goal),
                    ],
                ),
                # Single-via smooth arches
                ("homotopy_arch_z", [(mid_p + np.array([0.0, 0.0, 0.12]), mid_R), (p_goal, R_goal)]),
                ("homotopy_lat_pos", [(mid_p + lat * 0.14 + np.array([0.0, 0.0, 0.06]), mid_R), (p_goal, R_goal)]),
                ("homotopy_lat_neg", [(mid_p - lat * 0.14 + np.array([0.0, 0.0, 0.06]), mid_R), (p_goal, R_goal)]),
            ]
            for tag, via_seq in via_candidates:
                ok_a, wps_a, _ = self._plan_cartesian_via_chain(kin, qs, via_seq, step_m=0.03)
                if ok_a:
                    ok_v, why_v = self._validate_trajectory(kin, wps_a, rgb_scene, other_arm_pts=other_pts)
                    if ok_v:
                        return SplinePlan(
                            ok=True,
                            arm=arm,
                            joint_waypoints=wps_a,
                            backend=tag,
                            path_kind="spline",
                            est_duration_s=max(self.step_dt_s, len(wps_a) * self.step_dt_s),
                            solve_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    last_why = why_v

        # Candidate 4: Joint-space swing (with excursion guard on path="auto")
        if path in ("auto", "swing"):
            ok_g, q_goal, _, _ = kin.solve_lm_ik(p_goal, R_goal, qs)
            if ok_g:
                n_steps = max(4, int(math.ceil(float(np.max(np.abs(q_goal - qs))) / 0.15)))
                wps_s = [((1.0 - float(k) / n_steps) * qs + (float(k) / n_steps) * q_goal) for k in range(1, n_steps + 1)]
                ok_v, why_v = self._validate_trajectory(kin, wps_s, rgb_scene, other_arm_pts=other_pts)
                if ok_v:
                    # Excursion guard on `path="auto"`
                    max_off = 0.0
                    seg = p_goal - p_start
                    seg_len2 = max(1e-12, float(np.dot(seg, seg)))
                    for qk in wps_s:
                        pk, _ = kin.fk_tcp(qk)
                        proj = p_start + np.clip(float(np.dot(pk - p_start, seg)) / seg_len2, 0.0, 1.0) * seg
                        max_off = max(max_off, float(np.linalg.norm(pk - proj)))
                    if path == "swing" or max_off <= DEFAULT_SWING_OFF_M:
                        return SplinePlan(
                            ok=True,
                            arm=arm,
                            joint_waypoints=wps_s,
                            backend="swing",
                            path_kind="swing",
                            est_duration_s=max(self.step_dt_s, len(wps_s) * self.step_dt_s),
                            solve_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    last_why = f"swing_excursion_exceeded({max_off*100:.1f}cm>{DEFAULT_SWING_OFF_M*100:.1f}cm)"
                else:
                    last_why = why_v

        return SplinePlan(
            ok=False,
            arm=arm,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            reason=last_why or "no_collision_free_spline",
        )

    def _generate_arm_candidates_k(
        self,
        arm: str,
        q_start: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        *,
        scene: Optional[PureRGBCollisionScene] = None,
        max_candidates: int = 4,
    ) -> List[SplinePlan]:
        """Generate up to K=4 diverse, individually valid single-arm joint-space spline candidates."""
        kin = self.kin_by_arm[arm]
        p_s, R_s = kin.fk_tcp(q_start)
        mid_p = 0.5 * (p_s + target_pos)
        mid_R = slerp_rotmat(R_s, target_rot, 0.5)
        sign_y = 1.0 if arm == "left" else -1.0

        cands: List[SplinePlan] = []
        seen_mids: List[np.ndarray] = []

        def _add_unique(plan: SplinePlan) -> None:
            if not plan.ok or not plan.joint_waypoints:
                return
            mq = plan.joint_waypoints[len(plan.joint_waypoints) // 2]
            for pm in seen_mids:
                if float(np.linalg.norm(mq - pm)) < 0.04:
                    return
            seen_mids.append(mq.copy())
            cands.append(plan)

        # Candidate 0: Nominal collision-free plan
        _add_unique(self.plan_motion(arm, q_start, target_pos, target_rot, scene=scene, path="auto"))

        # Candidates 1..3: Diverse homotopy arcs (high-Z arch, +Y forward bypass, -Y near bypass, high+lateral)
        homotopies = [
            ("k4_high_arch", np.array([0.0, 0.0, 0.16])),
            ("k4_forward_y", np.array([0.0, 0.14, 0.04])),
            ("k4_near_y", np.array([0.0, -0.14, 0.04])),
            ("k4_high_outward", np.array([0.0, sign_y * 0.12, 0.22])),
        ]
        for tag, off in homotopies:
            if len(cands) >= max_candidates:
                break
            ok_c, wps, _ = self._plan_cartesian_via_chain(
                kin, q_start, [(mid_p + off, mid_R), (target_pos, target_rot)], step_m=0.04, max_iters=25
            )
            if ok_c:
                ok_v, _ = self._validate_trajectory(kin, wps, scene)
                if ok_v:
                    _add_unique(
                        SplinePlan(
                            ok=True,
                            arm=arm,
                            joint_waypoints=wps,
                            backend=tag,
                            path_kind="spline",
                            est_duration_s=max(self.step_dt_s, len(wps) * self.step_dt_s),
                        )
                    )
        return cands[:max_candidates]

    def plan_bimanual_k4_aligned(
        self,
        q_start_left: Sequence[float],
        target_pos_left: Sequence[float],
        target_rot_left: np.ndarray,
        q_start_right: Sequence[float],
        target_pos_right: Sequence[float],
        target_rot_right: np.ndarray,
        *,
        scene: Any = None,
        max_candidates: int = 4,
    ) -> BimanualK4Plan:
        """T5p K=4 collision-free time-aligned (`steps = max(L, R)`) dual-arm planner."""
        t0 = time.perf_counter()
        assert_pure_rgb_collision_scene(scene)
        rgb_scene = scene if isinstance(scene, PureRGBCollisionScene) else None

        if "left" not in self.kin_by_arm or "right" not in self.kin_by_arm:
            return BimanualK4Plan(ok=False, left_plan=None, right_plan=None, reason="missing_dual_arm_kinematics")

        ql0 = np.asarray(q_start_left, dtype=np.float64).copy()
        qr0 = np.asarray(q_start_right, dtype=np.float64).copy()
        pl_tgt = np.asarray(target_pos_left, dtype=np.float64).reshape(3)
        pr_tgt = np.asarray(target_pos_right, dtype=np.float64).reshape(3)

        left_cands = self._generate_arm_candidates_k(
            "left", ql0, pl_tgt, target_rot_left, scene=rgb_scene, max_candidates=max_candidates
        )
        right_cands = self._generate_arm_candidates_k(
            "right", qr0, pr_tgt, target_rot_right, scene=rgb_scene, max_candidates=max_candidates
        )
        if not left_cands or not right_cands:
            return BimanualK4Plan(
                ok=False,
                left_plan=left_cands[0] if left_cands else None,
                right_plan=right_cands[0] if right_cands else None,
                solve_ms=(time.perf_counter() - t0) * 1000.0,
                reason="single_arm_candidate_unavailable",
            )

        kin_l, kin_r = self.kin_by_arm["left"], self.kin_by_arm["right"]
        start_clr = compute_bimanual_clearance_m(kin_l.link_points(ql0), kin_r.link_points(qr0))
        escape_mode = start_clr < self.min_arm_clearance_m
        best_score = -1e18
        best_pair: Optional[Tuple[SplinePlan, SplinePlan, int, float]] = None
        evaluated = 0

        for lp in left_cands:
            for rp in right_cands:
                evaluated += 1
                aligned_n = max(len(lp.joint_waypoints), len(rp.joint_waypoints), 2)
                al_l = resample_joint_path_time_aligned(ql0, lp.joint_waypoints, aligned_n)
                al_r = resample_joint_path_time_aligned(qr0, rp.joint_waypoints, aligned_n)
                min_clr = float("inf")
                end_clr = start_clr
                collision = False
                for step_i, (q_l, q_r) in enumerate(zip(al_l, al_r)):
                    clr = compute_bimanual_clearance_m(kin_l.link_points(q_l), kin_r.link_points(q_r))
                    end_clr = clr
                    if clr < min_clr:
                        min_clr = clr
                    if escape_mode:
                        # Non-worsening escape pass-through when starting already close (<8cm):
                        # forbid getting closer than start_clr - 5mm (or <2cm hard floor).
                        if step_i > 0 and clr < max(0.02, start_clr - 0.005):
                            collision = True
                            break
                    elif clr < self.min_arm_clearance_m:
                        collision = True
                        break
                if escape_mode and not collision:
                    # Must genuinely separate (non-worsening escape) rather than staying stuck close.
                    if end_clr < min(self.min_arm_clearance_m, start_clr + 0.005):
                        collision = True
                if collision:
                    continue
                # Score: maximize safety clearance (capped at 0.25m) while minimizing joint travel
                travel_l = sum(float(np.linalg.norm(al_l[i + 1] - al_l[i])) for i in range(len(al_l) - 1))
                travel_r = sum(float(np.linalg.norm(al_r[i + 1] - al_r[i])) for i in range(len(al_r) - 1))
                score = 2.0 * min(min_clr, 0.25) - 0.15 * (travel_l + travel_r)
                if score > best_score:
                    best_score = score
                    lp_al = SplinePlan(
                        ok=True,
                        arm="left",
                        joint_waypoints=al_l[1:],
                        backend=lp.backend,
                        path_kind=lp.path_kind,
                        est_duration_s=aligned_n * self.step_dt_s,
                    )
                    rp_al = SplinePlan(
                        ok=True,
                        arm="right",
                        joint_waypoints=al_r[1:],
                        backend=rp.backend,
                        path_kind=rp.path_kind,
                        est_duration_s=aligned_n * self.step_dt_s,
                    )
                    best_pair = (lp_al, rp_al, aligned_n, min_clr)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if best_pair is None:
            return BimanualK4Plan(
                ok=False,
                left_plan=None,
                right_plan=None,
                candidates_evaluated=evaluated,
                solve_ms=dt_ms,
                reason="all_k4_pairs_inter_arm_collision",
            )
        lp_best, rp_best, steps_n, min_c = best_pair
        return BimanualK4Plan(
            ok=True,
            left_plan=lp_best,
            right_plan=rp_best,
            aligned_steps=steps_n,
            min_clearance_m=min_c,
            candidates_evaluated=evaluated,
            solve_ms=dt_ms,
            reason="ok",
        )

    def dry_run_cell(
        self,
        cell_ops: Sequence[MotionOp],
        predicted_start_q_by_arm: Mapping[str, Sequence[float]],
        rgb_scene_geom: Any = None,
    ) -> DryRunReport:
        """Fast CPU kinematic + pure-RGB scene pre-check for `@duplex-core` K=2 speculative lookahead."""
        assert_pure_rgb_collision_scene(rgb_scene_geom)
        q_cur: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float64).copy() for k, v in predicted_start_q_by_arm.items()
        }
        total_s = 0.0
        total_steps = 0
        last_kind = "line"
        notes: List[str] = []
        min_clr_seen: Optional[float] = None

        for idx, op in enumerate(cell_ops):
            arm = op.arm
            if op.op_kind == "wait":
                total_steps += max(0, int(op.wait_steps))
                total_s += max(0, int(op.wait_steps)) * self.step_dt_s
                continue
            if op.op_kind == "gripper":
                total_steps += 6
                total_s += 6 * self.step_dt_s
                continue
            if op.op_kind == "goto":
                if arm not in self.kin_by_arm or arm not in q_cur:
                    return DryRunReport(
                        ok=False,
                        failed_op_idx=idx,
                        reason_code="unknown_arm",
                        reason=f"arm {arm!r} missing from kinematics/start state",
                    )
                kin = self.kin_by_arm[arm]
                p_now, R_now = kin.fk_tcp(q_cur[arm])
                p_tgt = p_now.copy() if op.xyz is None else np.asarray(op.xyz, dtype=np.float64).reshape(3)
                if op.by is not None:
                    p_tgt = p_tgt + np.asarray(op.by, dtype=np.float64).reshape(3)
                R_tgt = euler_xyz_to_mat(op.rpy_rad) if op.rpy_rad is not None else R_now
                other_q = None
                for ok_arm, oq in q_cur.items():
                    if ok_arm != arm:
                        other_q = (ok_arm, oq)
                        break
                plan = self.plan_motion(
                    arm,
                    q_cur[arm],
                    p_tgt,
                    R_tgt,
                    scene=rgb_scene_geom,
                    path=op.path,
                    contact=op.contact,
                    gentle=op.gentle,
                    other_arm_q=other_q,
                )
                if not plan.ok:
                    return DryRunReport(
                        ok=False,
                        failed_op_idx=idx,
                        reason_code="kinematic_or_collision_rejected",
                        reason=plan.reason,
                        est_duration_s=total_s,
                        est_steps=total_steps,
                    )
                q_cur[arm] = plan.joint_waypoints[-1].copy()
                total_s += plan.est_duration_s
                total_steps += len(plan.joint_waypoints)
                last_kind = plan.path_kind
                if other_q is not None and other_q[0] in self.kin_by_arm:
                    c_m = compute_bimanual_clearance_m(
                        kin.link_points(q_cur[arm]), self.kin_by_arm[other_q[0]].link_points(other_q[1])
                    )
                    min_clr_seen = c_m if min_clr_seen is None else min(min_clr_seen, c_m)

        # Report terminal FK of primary arm
        primary_arm = cell_ops[-1].arm if cell_ops else next(iter(q_cur.keys()), "single")
        end_fk: Optional[Tuple[float, ...]] = None
        if primary_arm in self.kin_by_arm and primary_arm in q_cur:
            p_e, R_e = self.kin_by_arm[primary_arm].fk_tcp(q_cur[primary_arm])
            rpy_e = mat_to_euler_xyz(R_e)
            end_fk = (
                float(p_e[0]),
                float(p_e[1]),
                float(p_e[2]),
                float(rpy_e[0]),
                float(rpy_e[1]),
                float(rpy_e[2]),
            )

        return DryRunReport(
            ok=True,
            est_duration_s=total_s,
            est_steps=total_steps,
            predicted_end_fk=end_fk,
            path_kind=last_kind,
            min_arm_clearance_m=min_clr_seen,
            notes=tuple(notes),
        )
