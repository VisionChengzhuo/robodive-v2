"""True Dual-Arm Asynchronous Decoupling, Per-Arm FIFO Isolation & Atomic Gripper Rollback.

Solves RoboDojo's core bimanual bottleneck in HexaShell (where `two_hands=False` serializes both
arms and `Pair.halted` cross-kills healthy arm B whenever arm A stalls/slips/preempts):
1. Independent `PerArmChannel` per arm (`left` / `right`, or `single` on LIBERO-Pro 2.0):
   - Own thread-safe FIFO queue (`deque[QueuedOpEntry]`), `SharedControlState`, `SmoothHotSwapOTG`,
     and `commit_lock`.
   - Strict fault & preemption isolation: an exception, stall, drop, or mid-motion preemption on
     arm A NEVER cancels, freezes, or mutates arm B's active motion or FIFO queue!
2. Atomic gripper rollback on truncation (`rollback_latched_gripper_on_truncation`):
   - Whenever arm A's active motion is truncated/preempted/faulted mid-flight, ONLY arm A's
     pre-latched gripper goal is atomically rolled back to `last_executed_gripper[arm]`.
3. Coordinated `K=4` bimanual execution (`submit_bimanual_pair`):
   - Uses `WholeTrajectorySplinePlanner.plan_bimanual_k4_aligned` (`steps = max(L, R)`) with
     exact link-segment inter-arm clearance before dispatching synchronized splines to both arms.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .compliant_contact import rollback_latched_gripper_on_truncation
from .contracts import (
    ArmStateLabel,
    ArmStatus,
    MotionOp,
    PureRGBCollisionScene,
    SafetyTier,
)
from .otg import AnchorBinding, OTGConfig, QueuedPhase, SharedControlState, SmoothHotSwapOTG, euler_xyz_to_mat
from .spline_planner import BimanualK4Plan, SplinePlan, WholeTrajectorySplinePlanner


@dataclass
class QueuedOpEntry:
    """Internal per-arm FIFO entry binding a `MotionOp` to its resolved pose/spline."""

    op: MotionOp
    target_tcp: Tuple[float, float, float, float, float, float]
    safety_tier: SafetyTier
    spline_waypoints: Optional[List[np.ndarray]] = None
    spline_idx: int = 0
    started_ts: float = 0.0
    total_steps: int = 1
    executed_steps: int = 0
    is_post_grasp_lift: bool = False
    start_z_m: float = 0.0


class PerArmChannel:
    """Isolated execution channel for one arm (own FIFO, OTG, SharedControlState, commit_lock)."""

    def __init__(
        self,
        arm: str,
        initial_tcp: Sequence[float],
        initial_gripper: float = 1.0,
        *,
        otg_config: Optional[OTGConfig] = None,
    ) -> None:
        self.arm = str(arm)
        self._lock = threading.Lock()
        self.shared_state = SharedControlState(initial_tcp, initial_gripper=initial_gripper, arm=self.arm)
        self.otg = SmoothHotSwapOTG(otg_config)
        self.otg.reset(initial_tcp, initial_gripper=initial_gripper)
        self.fifo: Deque[QueuedOpEntry] = deque()
        self.active: Optional[QueuedOpEntry] = None
        self.state: ArmStateLabel = "idle"
        self.last_error: str = ""
        self.last_executed_gripper: float = float(initial_gripper)
        self.pending_gripper_goal: float = float(initial_gripper)
        self.rolled_back_gripper: Optional[float] = None
        self.is_holding: bool = False
        self.actual_tcp: Tuple[float, ...] = tuple(float(v) for v in initial_tcp[:6])
        self.completed_ops: List[str] = []

    def is_commit_locked(self) -> bool:
        with self._lock:
            if self.active is not None and (
                self.active.safety_tier == "commit_lock"
                or self.active.op.op_kind == "gripper"
                or self.active.op.contact
            ):
                return True
        return self.shared_state.is_commit_locked()

    def enqueue(self, entry: QueuedOpEntry) -> int:
        with self._lock:
            self.fifo.append(entry)
            if self.active is None:
                self._activate_next_locked()
            return len(self.fifo) + (1 if self.active is not None else 0)

    def _activate_next_locked(self) -> Optional[QueuedOpEntry]:
        if not self.fifo:
            self.active = None
            if self.state not in ("faulted", "preempted"):
                self.state = "idle"
            return None
        nxt = self.fifo.popleft()
        nxt.started_ts = time.perf_counter()
        self.active = nxt
        is_lock = nxt.safety_tier == "commit_lock" or nxt.op.op_kind == "gripper" or nxt.op.contact
        self.state = "commit_locked" if is_lock else "running"
        self.last_error = ""
        self.rolled_back_gripper = None
        if nxt.op.grip is not None:
            self.pending_gripper_goal = float(max(0.0, min(1.0, nxt.op.grip)))
        anc = (
            AnchorBinding(
                anchor_id=nxt.op.anchor_id,
                anchor_xyz=nxt.target_tcp[:3],
                offset_xyz=(0.0, 0.0, 0.0),
                target_rpy=nxt.target_tcp[3:6],
            )
            if nxt.op.anchor_id
            else None
        )
        ph = QueuedPhase(
            name=nxt.op.op_id or nxt.op.op_kind,
            tcp_pose=nxt.target_tcp,
            gripper=self.pending_gripper_goal,
            speed_scale=nxt.op.speed_scale,
            commit_lock=is_lock,
            contact=nxt.op.contact,
            gentle=nxt.op.gentle,
            expect_holding=nxt.op.expect_holding,
            anchor_binding=anc,
            estimated_duration_s=max(0.04, nxt.total_steps * 0.04),
            phase_id=nxt.op.op_id,
            arm=self.arm,
        )
        self.shared_state.append_phase(ph)
        if is_lock:
            self.shared_state.enter_contact_commit(duration_s=max(0.20, ph.estimated_duration_s), phase_name=ph.name)
        return nxt

    def complete_active(self, *, executed_gripper: Optional[float] = None) -> Optional[QueuedOpEntry]:
        with self._lock:
            if executed_gripper is not None:
                self.last_executed_gripper = float(executed_gripper)
                self.pending_gripper_goal = float(executed_gripper)
            if self.active is not None:
                self.completed_ops.append(self.active.op.op_id or self.active.op.op_kind)
            self.shared_state.exit_contact_commit()
            self.shared_state.pop_next_phase()
            return self._activate_next_locked()

    def fault_or_truncate(self, reason: str, *, state_label: ArmStateLabel = "faulted") -> float:
        """Isolate fault/truncation strictly to THIS arm and atomically roll back its latched gripper."""
        with self._lock:
            pending_map = {self.arm: self.pending_gripper_goal}
            last_map = {self.arm: self.last_executed_gripper}
            rolled = rollback_latched_gripper_on_truncation(pending_map, last_map, arms=[self.arm])
            rb_val = float(rolled.get(self.arm, self.last_executed_gripper))
            self.pending_gripper_goal = rb_val
            self.rolled_back_gripper = rb_val
            self.fifo.clear()
            self.active = None
            self.state = state_label
            self.last_error = str(reason)
            self.shared_state.clear_queue_on_abort(self.actual_tcp, rb_val)
            return rb_val

    def status(self) -> ArmStatus:
        with self._lock:
            q_depth = len(self.fifo) + (1 if self.active is not None else 0)
            act_id = (self.active.op.op_id or self.active.op.op_kind) if self.active is not None else ""
            prog = 0.0
            rem_s = 0.0
            if self.active is not None:
                tot = max(1, self.active.total_steps)
                prog = min(1.0, float(self.active.executed_steps) / float(tot))
                rem_s = max(0.0, (tot - self.active.executed_steps) * 0.04)
            for item in self.fifo:
                rem_s += max(0.04, item.total_steps * 0.04)
            return ArmStatus(
                arm=self.arm,
                state=self.state,
                queue_depth=q_depth,
                commit_locked=self.shared_state.is_commit_locked()
                or (self.active is not None and self.active.safety_tier == "commit_lock"),
                active_op_id=act_id,
                last_error=self.last_error,
                last_executed_gripper=self.last_executed_gripper,
                rolled_back_gripper=self.rolled_back_gripper,
                remaining_est_s=rem_s,
                progress_frac=prog,
                actual_tcp=self.actual_tcp,
            )


class DualArmControlManager:
    """Manages independent per-arm channels + K=4 collision-free bimanual planning."""

    def __init__(
        self,
        arm_names: Sequence[str],
        initial_tcp_by_arm: Mapping[str, Sequence[float]],
        initial_gripper_by_arm: Optional[Mapping[str, float]] = None,
        *,
        spline_planner: Optional[WholeTrajectorySplinePlanner] = None,
        otg_config_by_arm: Optional[Mapping[str, OTGConfig]] = None,
    ) -> None:
        self.channels: Dict[str, PerArmChannel] = {}
        for arm in arm_names:
            g0 = 1.0 if initial_gripper_by_arm is None else float(initial_gripper_by_arm.get(arm, 1.0))
            cfg = None if otg_config_by_arm is None else otg_config_by_arm.get(arm)
            self.channels[arm] = PerArmChannel(arm, initial_tcp_by_arm[arm], initial_gripper=g0, otg_config=cfg)
        self.spline_planner = spline_planner

    def get_channel(self, arm: str) -> PerArmChannel:
        if arm not in self.channels:
            raise KeyError(f"Unknown arm channel {arm!r}; available={list(self.channels)}")
        return self.channels[arm]

    def enqueue_arm_op(
        self,
        arm: str,
        op: MotionOp,
        target_tcp: Sequence[float],
        *,
        safety_tier: SafetyTier = "async_cruise",
        spline_waypoints: Optional[List[np.ndarray]] = None,
        total_steps: int = 10,
        is_post_grasp_lift: bool = False,
    ) -> int:
        """Push an op onto ONLY `arm`'s independent FIFO without disturbing any other arm."""
        ch = self.get_channel(arm)
        t6 = tuple(float(v) for v in target_tcp[:6])
        entry = QueuedOpEntry(
            op=op,
            target_tcp=t6,
            safety_tier=safety_tier,
            spline_waypoints=spline_waypoints,
            total_steps=max(1, len(spline_waypoints) if spline_waypoints else int(total_steps)),
            is_post_grasp_lift=is_post_grasp_lift,
            start_z_m=float(ch.actual_tcp[2]),
        )
        return ch.enqueue(entry)

    def isolate_arm_fault(self, arm: str, reason: str, *, state_label: ArmStateLabel = "faulted") -> float:
        """Fault/truncate ONLY `arm` with atomic gripper rollback; opposite arm continues untouched."""
        ch = self.get_channel(arm)
        return ch.fault_or_truncate(reason, state_label=state_label)

    def submit_bimanual_k4_pair(
        self,
        left_op: MotionOp,
        q_start_left: Sequence[float],
        left_target_tcp: Sequence[float],
        right_op: MotionOp,
        q_start_right: Sequence[float],
        right_target_tcp: Sequence[float],
        *,
        scene: Any = None,
        safety_tier: SafetyTier = "async_cruise",
    ) -> BimanualK4Plan:
        """Plan K=4 collision-free time-aligned (`steps = max(L, R)`) pair and enqueue onto both arms."""
        if self.spline_planner is None:
            raise RuntimeError("DualArmControlManager requires spline_planner for K=4 bimanual planning")
        lt = tuple(float(v) for v in left_target_tcp[:6])
        rt = tuple(float(v) for v in right_target_tcp[:6])
        plan = self.spline_planner.plan_bimanual_k4_aligned(
            q_start_left,
            lt[:3],
            euler_xyz_to_mat(lt[3:6]),
            q_start_right,
            rt[:3],
            euler_xyz_to_mat(rt[3:6]),
            scene=scene,
            max_candidates=4,
        )
        if not plan.ok or plan.left_plan is None or plan.right_plan is None:
            return plan
        self.enqueue_arm_op(
            "left",
            left_op,
            lt,
            safety_tier=safety_tier,
            spline_waypoints=plan.left_plan.joint_waypoints,
            total_steps=plan.aligned_steps,
        )
        self.enqueue_arm_op(
            "right",
            right_op,
            rt,
            safety_tier=safety_tier,
            spline_waypoints=plan.right_plan.joint_waypoints,
            total_steps=plan.aligned_steps,
        )
        return plan

    def all_statuses(self) -> Dict[str, ArmStatus]:
        return {arm: ch.status() for arm, ch in self.channels.items()}

    def all_rolled_back_grippers(self) -> Dict[str, float]:
        return {
            arm: float(ch.rolled_back_gripper)
            for arm, ch in self.channels.items()
            if ch.rolled_back_gripper is not None
        }
