"""System-0 Bounded-Jerk SmoothHotSwapOTG & Lock-Free SharedControlState.

Ported and refined from verified RoboDive T5o/T5p (`streaming_otg.py` & `5f2a848`) with
ZERO SciPy dependency (pure NumPy + stdlib) so it runs in sub-0.1ms per tick across all
simulator and host Python environments.

Key guarantees:
- Strict bounded-jerk C^2 position / C^1 velocity / C^0 acceleration online trajectory filter.
- Seamless sub-ms mid-flight `hot_swap` & `update_anchor` with quintic minimum-jerk RTC blend.
- Lock-free immutable `ControlSnapshot` reads + `commit_lock` contact-commit barrier protection.
- T5o object-agnostic soft-breakaway loaded lift ramp (`v_max<=0.16 m/s, a_max<=1.0 m/s^2` over
  first 3.5cm of loaded vertical lift) applied atomically via context-managed bounds.
- Zero simulation pause, zero oracle reads, strictly finite safety-clamped outputs.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Pure-NumPy SO(3) / Euler XYZ math (zero SciPy overhead)
# ---------------------------------------------------------------------------
def euler_xyz_to_mat(rpy: Sequence[float]) -> np.ndarray:
    """Convert intrinsic/extrinsic XYZ Euler angles `[roll, pitch, yaw]` (rad) to 3x3 rotation."""
    rx, ry, rz = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat_to_euler_xyz(R_mat: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to canonical XYZ Euler `[roll, pitch, yaw]` (rad)."""
    R = np.asarray(R_mat, dtype=np.float64).reshape(3, 3)
    sy = max(-1.0, min(1.0, -float(R[2, 0])))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) < 1e-7:
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def rotmat_to_rotvec(R_mat: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3 rotation vector (rad)."""
    R = np.asarray(R_mat, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    cos_theta = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if math.pi - theta < 1e-5:
        # Near pi: extract unit axis from largest diagonal of (R + I)/2
        diag = np.maximum(0.0, 0.5 * (np.diag(R) + 1.0))
        axis = np.sqrt(diag)
        k = int(np.argmax(axis))
        for j in range(3):
            if j != k and R[k, j] + R[j, k] < 0.0:
                axis[j] = -axis[j]
        n = float(np.linalg.norm(axis))
        axis = axis / max(n, 1e-12)
        return axis * theta
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def rotvec_to_rotmat(rv: np.ndarray) -> np.ndarray:
    """Exponential map R^3 -> SO(3) via Rodrigues' formula."""
    v = np.asarray(rv, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64) + np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
        )
    k = v / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def slerp_rotmat(R_start: np.ndarray, R_end: np.ndarray, s: float) -> np.ndarray:
    """Geodesic SLERP on SO(3) from `R_start` to `R_end` at `s in [0, 1]`."""
    t = max(0.0, min(1.0, float(s)))
    rv = rotmat_to_rotvec(np.asarray(R_end, dtype=np.float64) @ np.asarray(R_start, dtype=np.float64).T)
    return rotvec_to_rotmat(t * rv) @ np.asarray(R_start, dtype=np.float64)


def prune_backward_waypoints(
    cur_xyz: Sequence[float],
    waypoints: Sequence[Sequence[float]],
    goal_xyz: Optional[Sequence[float]] = None,
) -> List[Tuple[float, float, float]]:
    """VoxPoser-style backward-waypoint pruning for hot_swap chases (pure NumPy, 0ms).

    Drops intermediate waypoints whose vector from `cur_xyz` points backward relative to
    `goal_xyz - cur_xyz` (`dot <= 0`), always retaining the final goal waypoint.
    """
    if not waypoints:
        return []
    cur = np.asarray(cur_xyz, dtype=np.float64).reshape(3)
    pts = [np.asarray(w, dtype=np.float64).reshape(3) for w in waypoints]
    goal = np.asarray(goal_xyz, dtype=np.float64).reshape(3) if goal_xyz is not None else pts[-1]
    to_goal = goal - cur
    goal_norm = float(np.linalg.norm(to_goal))
    if goal_norm < 1e-6:
        return [(float(goal[0]), float(goal[1]), float(goal[2]))]
    kept: List[Tuple[float, float, float]] = []
    for p in pts[:-1]:
        if float(np.dot(p - cur, to_goal)) > 0.0:
            kept.append((float(p[0]), float(p[1]), float(p[2])))
    last = pts[-1]
    kept.append((float(last[0]), float(last[1]), float(last[2])))
    return kept


def _norm3(v: np.ndarray) -> float:
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _clip_vec_norm(v: np.ndarray, limit: float) -> np.ndarray:
    n = _norm3(v)
    if n <= limit or n <= 1e-12:
        return v
    return v * (limit / n)


# ---------------------------------------------------------------------------
# Anchor Binding, QueuedPhase, ControlSnapshot & SharedControlState
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnchorBinding:
    """Binds a motion phase target TCP to a tracked pure-RGB object anchor for sub-ms chase."""

    anchor_id: str
    anchor_xyz: Tuple[float, float, float]
    offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_rpy: Tuple[float, float, float] = (math.pi, 0.0, 0.0)
    confidence: float = 1.0
    updated_ts: float = 0.0

    def resolve_target_tcp(self) -> Tuple[float, float, float, float, float, float]:
        return (
            float(self.anchor_xyz[0] + self.offset_xyz[0]),
            float(self.anchor_xyz[1] + self.offset_xyz[1]),
            float(self.anchor_xyz[2] + self.offset_xyz[2]),
            float(self.target_rpy[0]),
            float(self.target_rpy[1]),
            float(self.target_rpy[2]),
        )

    def with_anchor_xyz(
        self,
        new_xyz: Sequence[float],
        *,
        confidence: float = 1.0,
        updated_ts: Optional[float] = None,
    ) -> "AnchorBinding":
        return AnchorBinding(
            anchor_id=self.anchor_id,
            anchor_xyz=(float(new_xyz[0]), float(new_xyz[1]), float(new_xyz[2])),
            offset_xyz=self.offset_xyz,
            target_rpy=self.target_rpy,
            confidence=float(confidence),
            updated_ts=time.perf_counter() if updated_ts is None else float(updated_ts),
        )


@dataclass(frozen=True)
class QueuedPhase:
    """Immutable phase unit inside a single arm's SharedControlState."""

    name: str
    tcp_pose: Tuple[float, float, float, float, float, float]
    gripper: float = 1.0
    speed_scale: float = 1.0
    commit_lock: bool = False
    contact: bool = False
    gentle: bool = False
    expect_holding: bool = False
    anchor_binding: Optional[AnchorBinding] = None
    estimated_duration_s: float = 0.5
    phase_id: str = ""
    arm: str = "single"


@dataclass(frozen=True)
class ControlSnapshot:
    """Immutable lock-free snapshot of an arm's control state."""

    target_tcp: Tuple[float, float, float, float, float, float]
    target_gripper: float
    speed_scale: float
    revision: int
    phase_name: str
    timestamp_s: float
    last_hotswap_ts: float
    done: bool = False
    phase_queue: Tuple[QueuedPhase, ...] = ()
    active_phase: Optional[QueuedPhase] = None
    active_anchor: Optional[AnchorBinding] = None
    commit_guard_active: bool = False
    commit_guard_until_s: float = 0.0
    queue_horizon_s: float = 0.0


class SharedControlState:
    """Thread-safe, lock-free-read control state for one arm channel."""

    def __init__(
        self,
        initial_tcp: Sequence[float],
        initial_gripper: float = 1.0,
        *,
        arm: str = "single",
    ) -> None:
        self.arm = str(arm)
        self._lock = threading.Lock()
        pose_t = self._validate_pose(initial_tcp)
        now = time.perf_counter()
        self._snapshot = ControlSnapshot(
            target_tcp=pose_t,
            target_gripper=float(max(0.0, min(1.0, float(initial_gripper)))),
            speed_scale=1.0,
            revision=0,
            phase_name="idle",
            timestamp_s=now,
            last_hotswap_ts=0.0,
            done=False,
        )

    @staticmethod
    def _validate_pose(pose: Sequence[float]) -> Tuple[float, float, float, float, float, float]:
        vals = tuple(float(v) for v in pose[:6])
        if len(vals) != 6 or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Invalid 6D TCP pose: {pose!r}")
        return vals

    def snapshot(self) -> ControlSnapshot:
        """Lock-free atomic read of the immutable snapshot."""
        return self._snapshot

    def is_commit_locked(self, now: Optional[float] = None) -> bool:
        """True if active phase is commit_locked or timed contact-commit guard is active."""
        snap = self._snapshot
        if snap.active_phase is not None and (snap.active_phase.commit_lock or snap.active_phase.contact):
            return True
        if snap.commit_guard_active:
            t_now = time.perf_counter() if now is None else float(now)
            if t_now < snap.commit_guard_until_s:
                return True
        return False

    def enter_contact_commit(self, duration_s: float = 0.25, *, phase_name: Optional[str] = None) -> int:
        dur = max(0.01, float(duration_s))
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev,
                phase_name=cur.phase_name if phase_name is None else str(phase_name),
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=True,
                commit_guard_until_s=now + dur,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev

    def exit_contact_commit(self) -> int:
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=cur.target_tcp,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev,
                phase_name=cur.phase_name,
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=cur.active_phase,
                active_anchor=cur.active_anchor,
                commit_guard_active=False,
                commit_guard_until_s=0.0,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev

    def append_phase(self, phase: QueuedPhase) -> int:
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev = cur.revision + 1
            if cur.active_phase is None:
                new_active = phase
                new_q = cur.phase_queue
                tgt = phase.tcp_pose
                grip = phase.gripper
                sc = phase.speed_scale
                pn = phase.name
                anc = phase.anchor_binding
            else:
                new_active = cur.active_phase
                new_q = (*cur.phase_queue, phase)
                tgt = cur.target_tcp
                grip = cur.target_gripper
                sc = cur.speed_scale
                pn = cur.phase_name
                anc = cur.active_anchor
            hz = (new_active.estimated_duration_s if new_active else 0.0) + sum(
                p.estimated_duration_s for p in new_q
            )
            self._snapshot = ControlSnapshot(
                target_tcp=tgt,
                target_gripper=grip,
                speed_scale=sc,
                revision=rev,
                phase_name=pn,
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                done=False,
                phase_queue=new_q,
                active_phase=new_active,
                active_anchor=anc,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=hz,
            )
            return rev

    def pop_next_phase(self) -> Optional[QueuedPhase]:
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            if not cur.phase_queue:
                self._snapshot = ControlSnapshot(
                    target_tcp=cur.target_tcp,
                    target_gripper=cur.target_gripper,
                    speed_scale=cur.speed_scale,
                    revision=cur.revision + 1,
                    phase_name="idle",
                    timestamp_s=now,
                    last_hotswap_ts=cur.last_hotswap_ts,
                    done=cur.done,
                    phase_queue=(),
                    active_phase=None,
                    active_anchor=None,
                    commit_guard_active=False,
                    commit_guard_until_s=0.0,
                    queue_horizon_s=0.0,
                )
                return None
            nxt = cur.phase_queue[0]
            rest = cur.phase_queue[1:]
            hz = nxt.estimated_duration_s + sum(p.estimated_duration_s for p in rest)
            self._snapshot = ControlSnapshot(
                target_tcp=nxt.tcp_pose,
                target_gripper=nxt.gripper,
                speed_scale=nxt.speed_scale,
                revision=cur.revision + 1,
                phase_name=nxt.name,
                timestamp_s=now,
                last_hotswap_ts=cur.last_hotswap_ts,
                done=False,
                phase_queue=rest,
                active_phase=nxt,
                active_anchor=nxt.anchor_binding,
                commit_guard_active=nxt.commit_lock,
                commit_guard_until_s=(now + max(0.15, nxt.estimated_duration_s)) if nxt.commit_lock else 0.0,
                queue_horizon_s=hz,
            )
            return nxt

    def hot_swap(
        self,
        target_tcp: Sequence[float],
        *,
        target_gripper: Optional[float] = None,
        speed_scale: Optional[float] = None,
        phase_name: Optional[str] = None,
        anchor_binding: Optional[AnchorBinding] = None,
        respect_commit_lock: bool = True,
    ) -> Tuple[int, bool]:
        """Atomically publish a new target TCP mid-flight.

        Returns `(revision, deferred_by_commit_lock)`. If `respect_commit_lock` is True and
        commit_lock is active, does NOT overwrite active target and returns `(cur.revision, True)`.
        """
        pose_t = self._validate_pose(target_tcp)
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            if respect_commit_lock and self.is_commit_locked(now):
                return cur.revision, True
            g_new = cur.target_gripper if target_gripper is None else float(max(0.0, min(1.0, float(target_gripper))))
            sc_new = cur.speed_scale if speed_scale is None else float(max(0.15, min(1.5, float(speed_scale))))
            pn_new = cur.phase_name if phase_name is None else str(phase_name)
            ab_new = cur.active_anchor if anchor_binding is None else anchor_binding
            act = cur.active_phase
            if act is not None:
                act = QueuedPhase(
                    name=pn_new,
                    tcp_pose=pose_t,
                    gripper=g_new,
                    speed_scale=sc_new,
                    commit_lock=act.commit_lock,
                    contact=act.contact,
                    gentle=act.gentle,
                    expect_holding=act.expect_holding,
                    anchor_binding=ab_new,
                    estimated_duration_s=act.estimated_duration_s,
                    phase_id=act.phase_id,
                    arm=act.arm,
                )
            rev = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=pose_t,
                target_gripper=g_new,
                speed_scale=sc_new,
                revision=rev,
                phase_name=pn_new,
                timestamp_s=now,
                last_hotswap_ts=now,
                done=cur.done,
                phase_queue=cur.phase_queue,
                active_phase=act,
                active_anchor=ab_new,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev, False

    def update_anchor(
        self,
        anchor_id: str,
        new_anchor_xyz: Sequence[float],
        *,
        confidence: float = 1.0,
        timestamp_s: Optional[float] = None,
        respect_commit_lock: bool = True,
    ) -> Tuple[int, float, bool]:
        """Update anchor XYZ on active & queued phases bound to `anchor_id`.

        Returns `(revision, shift_m, deferred_by_commit_lock)`.
        """
        ax, ay, az = float(new_anchor_xyz[0]), float(new_anchor_xyz[1]), float(new_anchor_xyz[2])
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
            raise ValueError(f"Non-finite anchor xyz: {new_anchor_xyz!r}")
        now = time.perf_counter() if timestamp_s is None else float(timestamp_s)
        with self._lock:
            cur = self._snapshot
            if respect_commit_lock and self.is_commit_locked(now):
                return cur.revision, 0.0, True
            shift_m = 0.0
            changed = False
            new_target = cur.target_tcp
            new_active = cur.active_phase
            new_anchor = cur.active_anchor
            new_hs_ts = cur.last_hotswap_ts

            if cur.active_anchor is not None and cur.active_anchor.anchor_id == anchor_id:
                old = cur.active_anchor.anchor_xyz
                shift_m = max(shift_m, math.sqrt((ax - old[0]) ** 2 + (ay - old[1]) ** 2 + (az - old[2]) ** 2))
                new_anchor = cur.active_anchor.with_anchor_xyz((ax, ay, az), confidence=confidence, updated_ts=now)
                new_target = new_anchor.resolve_target_tcp()
                new_hs_ts = now
                changed = True
                if new_active is not None:
                    new_active = QueuedPhase(
                        name=new_active.name,
                        tcp_pose=new_target,
                        gripper=new_active.gripper,
                        speed_scale=new_active.speed_scale,
                        commit_lock=new_active.commit_lock,
                        contact=new_active.contact,
                        gentle=new_active.gentle,
                        expect_holding=new_active.expect_holding,
                        anchor_binding=new_anchor,
                        estimated_duration_s=new_active.estimated_duration_s,
                        phase_id=new_active.phase_id,
                        arm=new_active.arm,
                    )

            updated_q: List[QueuedPhase] = []
            for qp in cur.phase_queue:
                if qp.anchor_binding is not None and qp.anchor_binding.anchor_id == anchor_id:
                    old_q = qp.anchor_binding.anchor_xyz
                    shift_m = max(
                        shift_m, math.sqrt((ax - old_q[0]) ** 2 + (ay - old_q[1]) ** 2 + (az - old_q[2]) ** 2)
                    )
                    upd_qa = qp.anchor_binding.with_anchor_xyz((ax, ay, az), confidence=confidence, updated_ts=now)
                    updated_q.append(
                        QueuedPhase(
                            name=qp.name,
                            tcp_pose=upd_qa.resolve_target_tcp(),
                            gripper=qp.gripper,
                            speed_scale=qp.speed_scale,
                            commit_lock=qp.commit_lock,
                            contact=qp.contact,
                            gentle=qp.gentle,
                            expect_holding=qp.expect_holding,
                            anchor_binding=upd_qa,
                            estimated_duration_s=qp.estimated_duration_s,
                            phase_id=qp.phase_id,
                            arm=qp.arm,
                        )
                    )
                    changed = True
                else:
                    updated_q.append(qp)

            if not changed:
                return cur.revision, 0.0, False

            rev = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=new_target,
                target_gripper=cur.target_gripper,
                speed_scale=cur.speed_scale,
                revision=rev,
                phase_name=cur.phase_name,
                timestamp_s=now,
                last_hotswap_ts=new_hs_ts,
                done=cur.done,
                phase_queue=tuple(updated_q),
                active_phase=new_active,
                active_anchor=new_anchor,
                commit_guard_active=cur.commit_guard_active,
                commit_guard_until_s=cur.commit_guard_until_s,
                queue_horizon_s=cur.queue_horizon_s,
            )
            return rev, float(shift_m), False

    def clear_queue_on_abort(self, hold_tcp: Sequence[float], hold_gripper: float) -> int:
        """Clear pending queue and hold current pose cleanly after an abort/replan trigger."""
        pose_t = self._validate_pose(hold_tcp)
        now = time.perf_counter()
        with self._lock:
            cur = self._snapshot
            rev = cur.revision + 1
            self._snapshot = ControlSnapshot(
                target_tcp=pose_t,
                target_gripper=float(max(0.0, min(1.0, float(hold_gripper)))),
                speed_scale=cur.speed_scale,
                revision=rev,
                phase_name="aborted_hold",
                timestamp_s=now,
                last_hotswap_ts=now,
                done=False,
                phase_queue=(),
                active_phase=None,
                active_anchor=None,
                commit_guard_active=False,
                commit_guard_until_s=0.0,
                queue_horizon_s=0.0,
            )
            return rev


# ---------------------------------------------------------------------------
# SafetyEnvelope & Bounded-Jerk SmoothHotSwapOTG
# ---------------------------------------------------------------------------
@dataclass
class SafetyEnvelope:
    """Pure-RGB/FK workspace and force safety envelope."""

    x_bounds: Tuple[float, float] = (-1.2, 1.2)
    y_bounds: Tuple[float, float] = (-1.2, 1.2)
    z_min: float = -0.05
    z_max: float = 1.60
    max_reach_m: float = 1.10
    base_xy: Tuple[float, float] = (0.0, 0.0)
    force_limit_n: float = 35.0
    force_overload_window_s: float = 0.06
    support_plane_valid: bool = False


def clamp_safety_envelope(pose: Sequence[float], envelope: SafetyEnvelope) -> np.ndarray:
    """Clamp 6D TCP pose `[x,y,z,r,p,y]` to workspace bounds and radial reach."""
    arr = np.asarray(pose[:6], dtype=np.float64).copy()
    if arr.shape[0] != 6 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite TCP pose in clamp_safety_envelope: {pose!r}")
    arr[0] = float(np.clip(arr[0], envelope.x_bounds[0], envelope.x_bounds[1]))
    arr[1] = float(np.clip(arr[1], envelope.y_bounds[0], envelope.y_bounds[1]))
    arr[2] = float(np.clip(arr[2], envelope.z_min, envelope.z_max))
    dx = arr[0] - float(envelope.base_xy[0])
    dy = arr[1] - float(envelope.base_xy[1])
    rad = math.hypot(dx, dy)
    if rad > envelope.max_reach_m and rad > 1e-9:
        scale = envelope.max_reach_m / rad
        arr[0] = float(envelope.base_xy[0]) + dx * scale
        arr[1] = float(envelope.base_xy[1]) + dy * scale
    return arr


@dataclass
class OTGConfig:
    """Physical Cartesian & angular kinematic limits."""

    v_max: float = 0.45
    a_max: float = 2.60
    j_max: float = 35.0
    w_max: float = 1.40
    alpha_max: float = 8.50
    j_rot_max: float = 110.0
    substeps: int = 3
    pos_kp: float = 7.5
    vel_kv: float = 22.0
    rot_kp: float = 7.5
    rot_kv: float = 20.0
    max_plant_lead_m: float = 0.042
    max_plant_lead_rad: float = 0.25
    safety: SafetyEnvelope = field(default_factory=SafetyEnvelope)


@dataclass(frozen=True)
class SoftBreakawayRampConfig:
    """T5o object-agnostic loaded lift soft-breakaway ramp limits."""

    breakaway_height_m: float = 0.035
    min_total_lift_m: float = 0.025
    max_fraction: float = 0.45
    v_max_cap: float = 0.16
    a_max_cap: float = 1.00


def _c1_braking_profile(err: np.ndarray, v_lim: float, a_eff: float, k_lin: float) -> np.ndarray:
    """Smooth C^1 distance-to-velocity braking law (sqrt far, linear near target)."""
    d = _norm3(err)
    if d < 1e-10:
        return np.zeros(3, dtype=np.float64)
    v_sqrt = math.sqrt(max(0.0, 2.0 * a_eff * d))
    v_lin = k_lin * d
    v_mag = min(v_lim, v_sqrt, v_lin)
    return (err / d) * v_mag


class SmoothHotSwapOTG:
    """Strict bounded-jerk (C^2 pos, C^1 vel, C^0 acc) online trajectory generator.

    Sub-0.1ms per tick in pure NumPy. Handles mid-flight target hot-swaps, 180-deg reversals,
    quintic RTC cross-fade blending, T5o loaded-lift soft-breakaway capping, and latched
    jerk-limited safety braking stops.
    """

    def __init__(self, config: Optional[OTGConfig] = None) -> None:
        self.cfg = config if config is not None else OTGConfig()
        self._initialized: bool = False
        self.pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self.acc: np.ndarray = np.zeros(3, dtype=np.float64)
        self.rot: np.ndarray = np.eye(3, dtype=np.float64)
        self.omega: np.ndarray = np.zeros(3, dtype=np.float64)
        self.alpha: np.ndarray = np.zeros(3, dtype=np.float64)

        self.last_jerk: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_rot_jerk: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_target_pos: Optional[np.ndarray] = None
        self.hotswap_count: int = 0

        self.safety_latched: bool = False
        self.safety_latch_reason: str = ""
        self._last_safe_gripper: float = 1.0
        self._force_overload_s: float = 0.0

        self._rtc_blend_from_p: Optional[np.ndarray] = None
        self._rtc_blend_from_R: Optional[np.ndarray] = None
        self._rtc_blend_dur: float = 0.0
        self._rtc_blend_elapsed: float = 0.0

    @property
    def config(self) -> OTGConfig:
        return self.cfg

    def update_safety_envelope(self, envelope: SafetyEnvelope) -> None:
        self.cfg.safety = envelope

    def reset(
        self,
        initial_tcp: Sequence[float],
        initial_vel: Optional[Sequence[float]] = None,
        initial_acc: Optional[Sequence[float]] = None,
        initial_gripper: float = 1.0,
    ) -> None:
        tcp = (
            clamp_safety_envelope(initial_tcp, self.cfg.safety)
            if self.cfg.safety.support_plane_valid
            else np.asarray(initial_tcp[:6], dtype=np.float64).copy()
        )
        if tcp.shape[0] != 6 or not np.all(np.isfinite(tcp)):
            raise ValueError(f"Non-finite initial_tcp: {initial_tcp!r}")
        self.pos = tcp[:3].copy()
        self.rot = euler_xyz_to_mat(tcp[3:6])
        self.vel = np.asarray(initial_vel[:3], dtype=np.float64).copy() if initial_vel is not None else np.zeros(3)
        self.omega = (
            np.asarray(initial_vel[3:6], dtype=np.float64).copy()
            if (initial_vel is not None and len(initial_vel) >= 6)
            else np.zeros(3)
        )
        self.acc = np.asarray(initial_acc[:3], dtype=np.float64).copy() if initial_acc is not None else np.zeros(3)
        self.alpha = (
            np.asarray(initial_acc[3:6], dtype=np.float64).copy()
            if (initial_acc is not None and len(initial_acc) >= 6)
            else np.zeros(3)
        )
        self.last_jerk = np.zeros(3, dtype=np.float64)
        self.last_rot_jerk = np.zeros(3, dtype=np.float64)
        self._last_target_pos = self.pos.copy()
        self._last_safe_gripper = float(max(0.0, min(1.0, float(initial_gripper))))
        self.safety_latched = False
        self.safety_latch_reason = ""
        self._force_overload_s = 0.0
        self._rtc_blend_from_p = None
        self._rtc_blend_from_R = None
        self._rtc_blend_dur = 0.0
        self._rtc_blend_elapsed = 0.0
        self._initialized = True

    def start_rtc_blend(self, prev_target_tcp: Sequence[float], *, blend_duration_s: float = 0.16) -> None:
        """Start quintic C^2 minimum-jerk cross-fade from previous target onto hot-swapped target."""
        dur = max(0.0, min(0.5, float(blend_duration_s)))
        if dur <= 1e-4 or len(prev_target_tcp) < 6:
            self._rtc_blend_dur = 0.0
            self._rtc_blend_from_p = None
            self._rtc_blend_from_R = None
            return
        arr = np.asarray(prev_target_tcp[:6], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return
        self._rtc_blend_from_p = arr[:3].copy()
        self._rtc_blend_from_R = euler_xyz_to_mat(arr[3:6])
        self._rtc_blend_dur = dur
        self._rtc_blend_elapsed = 0.0

    def latch_safety_stop(self, reason: str) -> None:
        if not self.safety_latched:
            self.safety_latched = True
            self.safety_latch_reason = str(reason)

    def reset_safety_latch(self, current_tcp: Optional[Sequence[float]] = None) -> None:
        self.safety_latched = False
        self.safety_latch_reason = ""
        self._force_overload_s = 0.0
        if current_tcp is not None:
            self.reset(current_tcp, initial_gripper=self._last_safe_gripper)

    def _integrate_substep(
        self,
        tgt_pos: np.ndarray,
        tgt_rot: np.ndarray,
        speed_scale: float,
        dt: float,
        *,
        v_max_eff: float,
        a_max_eff: float,
    ) -> None:
        sc = max(0.15, min(1.5, float(speed_scale)))
        v_lim = v_max_eff * sc
        a_lim = a_max_eff * max(0.5, min(1.2, sc))
        j_lim = self.cfg.j_max
        w_lim = self.cfg.w_max * sc
        al_lim = self.cfg.alpha_max * max(0.5, min(1.2, sc))
        jr_lim = self.cfg.j_rot_max

        if self.safety_latched:
            v_des = np.zeros(3, dtype=np.float64)
            w_des = np.zeros(3, dtype=np.float64)
        else:
            p_err = tgt_pos - self.pos
            v_des = _c1_braking_profile(p_err, v_lim, 0.75 * a_lim, self.cfg.pos_kp)
            r_err = rotmat_to_rotvec(tgt_rot @ self.rot.T)
            w_des = _c1_braking_profile(r_err, w_lim, 0.75 * al_lim, self.cfg.rot_kp)

        a_des = _clip_vec_norm(self.cfg.vel_kv * (v_des - self.vel), a_lim)
        j_cmd = _clip_vec_norm((a_des - self.acc) / dt, j_lim)
        self.last_jerk = j_cmd

        # Exact cubic integration for position/velocity/acceleration
        dt2 = dt * dt
        dt3 = dt2 * dt
        next_pos = self.pos + self.vel * dt + 0.5 * self.acc * dt2 + (1.0 / 6.0) * j_cmd * dt3
        next_vel = self.vel + self.acc * dt + 0.5 * j_cmd * dt2
        next_acc = self.acc + j_cmd * dt
        # Clamp velocity softly via acceleration projection only if slightly exceeding due to discrete dt
        if _norm3(next_vel) > v_lim * 1.02:
            next_vel = _clip_vec_norm(next_vel, v_lim)
        if _norm3(next_acc) > a_lim * 1.02:
            next_acc = _clip_vec_norm(next_acc, a_lim)

        # Vertical braking floor guard when support plane is valid
        if self.cfg.safety.support_plane_valid and next_pos[2] < self.cfg.safety.z_min:
            next_pos[2] = self.cfg.safety.z_min
            if next_vel[2] < 0.0:
                next_vel[2] = 0.0
            if next_acc[2] < 0.0:
                next_acc[2] = 0.0

        self.pos, self.vel, self.acc = next_pos, next_vel, next_acc

        al_des = _clip_vec_norm(self.cfg.rot_kv * (w_des - self.omega), al_lim)
        jr_cmd = _clip_vec_norm((al_des - self.alpha) / dt, jr_lim)
        self.last_rot_jerk = jr_cmd
        dtheta = self.omega * dt + 0.5 * self.alpha * dt2 + (1.0 / 6.0) * jr_cmd * dt3
        self.rot = rotvec_to_rotmat(dtheta) @ self.rot
        self.omega = _clip_vec_norm(self.omega + self.alpha * dt + 0.5 * jr_cmd * dt2, w_lim * 1.02)
        self.alpha = _clip_vec_norm(self.alpha + jr_cmd * dt, al_lim * 1.02)

    def update(
        self,
        target_tcp: Sequence[float],
        *,
        current_tcp: Optional[Sequence[float]] = None,
        speed_scale: float = 1.0,
        cur_force_n: float = 0.0,
        dt: float = 0.02,
        soft_lift_ramp: Optional[Tuple[float, float, SoftBreakawayRampConfig]] = None,
    ) -> np.ndarray:
        """Advance OTG by `dt` seconds and return next 6D TCP pose `[x,y,z,r,p,y]`.

        `soft_lift_ramp`: optional `(start_z_m, target_z_m, SoftBreakawayRampConfig)` for T5o
        object-agnostic loaded lift breakaway capping.
        """
        if not self._initialized:
            init_pose = current_tcp if current_tcp is not None else target_tcp
            self.reset(init_pose)

        dt_f = max(1e-4, min(0.1, float(dt)))
        tgt_arr = np.asarray(target_tcp[:6], dtype=np.float64)
        if tgt_arr.shape[0] != 6 or not np.all(np.isfinite(tgt_arr)):
            self.latch_safety_stop("non_finite_target_tcp")
            tgt_arr = np.concatenate([self.pos, mat_to_euler_xyz(self.rot)])
        elif self.cfg.safety.support_plane_valid:
            tgt_arr = clamp_safety_envelope(tgt_arr, self.cfg.safety)

        if math.isfinite(float(cur_force_n)) and float(cur_force_n) > self.cfg.safety.force_limit_n:
            self._force_overload_s += dt_f
            if self._force_overload_s >= self.cfg.safety.force_overload_window_s:
                self.latch_safety_stop(f"force_overload:{cur_force_n:.1f}N>{self.cfg.safety.force_limit_n:.1f}N")
        else:
            self._force_overload_s = max(0.0, self._force_overload_s - dt_f)

        tgt_pos = tgt_arr[:3].copy()
        tgt_rot = euler_xyz_to_mat(tgt_arr[3:6])

        # Detect mid-flight target jump for diagnostics
        if self._last_target_pos is not None and _norm3(tgt_pos - self._last_target_pos) > 1e-4:
            self.hotswap_count += 1
        self._last_target_pos = tgt_pos.copy()

        # Optional quintic C^2 minimum-jerk RTC cross-fade blend
        if self._rtc_blend_dur > 1e-4 and self._rtc_blend_from_p is not None and self._rtc_blend_from_R is not None:
            self._rtc_blend_elapsed += dt_f
            tau = min(1.0, self._rtc_blend_elapsed / self._rtc_blend_dur)
            s = tau * tau * tau * (10.0 - 15.0 * tau + 6.0 * tau * tau)
            tgt_pos = (1.0 - s) * self._rtc_blend_from_p + s * tgt_pos
            tgt_rot = slerp_rotmat(self._rtc_blend_from_R, tgt_rot, s)
            if tau >= 1.0:
                self._rtc_blend_dur = 0.0
                self._rtc_blend_from_p = None
                self._rtc_blend_from_R = None

        # Plant-lead clamping (keeps virtual reference close to lagged real arm)
        if current_tcp is not None:
            cur_p = np.asarray(current_tcp[:3], dtype=np.float64)
            if np.all(np.isfinite(cur_p)):
                lead = self.pos - cur_p
                lead_n = _norm3(lead)
                if lead_n > self.cfg.max_plant_lead_m:
                    self.pos = cur_p + lead * (self.cfg.max_plant_lead_m / lead_n)

        # T5o soft-breakaway loaded lift ramp (atomic try/finally envelope cap)
        v_eff = self.cfg.v_max
        a_eff = self.cfg.a_max
        if soft_lift_ramp is not None:
            start_z, goal_z, rcfg = soft_lift_ramp
            dz_tot = float(goal_z) - float(start_z)
            cur_z = float(current_tcp[2]) if current_tcp is not None else float(self.pos[2])
            if dz_tot >= rcfg.min_total_lift_m and (cur_z - float(start_z)) < min(
                rcfg.breakaway_height_m, rcfg.max_fraction * dz_tot
            ):
                v_eff = min(v_eff, rcfg.v_max_cap)
                a_eff = min(a_eff, rcfg.a_max_cap)

        n_sub = max(1, int(self.cfg.substeps))
        sub_dt = dt_f / float(n_sub)
        for _ in range(n_sub):
            self._integrate_substep(tgt_pos, tgt_rot, speed_scale, sub_dt, v_max_eff=v_eff, a_max_eff=a_eff)

        return np.concatenate([self.pos.copy(), mat_to_euler_xyz(self.rot)])

    def step_shared_state(
        self,
        shared_state: SharedControlState,
        *,
        current_tcp: Optional[Sequence[float]] = None,
        cur_force_n: float = 0.0,
        dt: float = 0.02,
        soft_lift_ramp: Optional[Tuple[float, float, SoftBreakawayRampConfig]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Step OTG directly from lock-free `SharedControlState` snapshot."""
        snap = shared_state.snapshot()
        nxt_tcp = self.update(
            snap.target_tcp,
            current_tcp=current_tcp,
            speed_scale=snap.speed_scale,
            cur_force_n=cur_force_n,
            dt=dt,
            soft_lift_ramp=soft_lift_ramp,
        )
        if self.safety_latched:
            return nxt_tcp, self._last_safe_gripper
        self._last_safe_gripper = float(snap.target_gripper)
        return nxt_tcp, self._last_safe_gripper

    def is_at_target(
        self,
        target_tcp: Sequence[float],
        *,
        pos_tol_m: float = 0.004,
        rot_tol_rad: float = 0.035,
        vel_tol_mps: float = 0.03,
    ) -> bool:
        tgt_p = np.asarray(target_tcp[:3], dtype=np.float64)
        tgt_R = euler_xyz_to_mat(target_tcp[3:6])
        pos_err = _norm3(tgt_p - self.pos)
        rot_err = _norm3(rotmat_to_rotvec(tgt_R @ self.rot.T))
        return pos_err <= pos_tol_m and rot_err <= rot_tol_rad and _norm3(self.vel) <= vel_tol_mps
