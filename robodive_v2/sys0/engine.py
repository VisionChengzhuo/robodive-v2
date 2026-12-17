"""Unified RoboDive v2 System-0 Streaming Motion Control & Dynamic Preemption Engine.

Bridges HexaShell's clean motion API (`goto`, `gripper`, `both`, `dry_run`, `path="auto"|"line"|"swing"`,
`contact=True`, `gentle=True`) with:
1. Sub-ms mid-motion dynamic preemption (`MidMotionPreemptEngine` + `SmoothHotSwapOTG`), never
   pausing simulation to wait for cloud inference and strictly protecting `commit_lock` ops.
2. >=5cm collision-free joint splines over pure URDF + pure-RGB/FK tabletop & verified RGB scene
   geometry (hard-rejecting any simulator GT or depth leak) + <5cm CPU LM compliant contact handover.
3. True dual-arm asynchronous decoupling (independent per-arm FIFO, fault isolation, atomic
   per-arm gripper rollback, K=4 collision-free time-aligned bimanual selection).
4. Smith-predictor-compatible lag / transient glitch residual re-anchoring (preserving HexaShell's
   `liberopro2/timing.py`) and optional isolated 20 Hz real-time `hold_still` stress mode hook.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .compliant_contact import (
    PhysicalExecutionMonitor,
    PhysicalTelemetryAlert,
    PrecisionLiftProfile,
    classify_contact_force_decoupled,
)
from .contracts import (
    ArmStatus,
    DryRunReport,
    MotionCell,
    MotionExecutionHandle,
    MotionOp,
    PathMode,
    PreemptReceipt,
    PreemptReplanRequest,
    PreemptSignal,
    PureRGBCollisionScene,
    SafetyTier,
    assert_pure_rgb_collision_scene,
)
from .dual_arm_queue import DualArmControlManager, PerArmChannel
from .otg import OTGConfig, SafetyEnvelope, SoftBreakawayRampConfig, euler_xyz_to_mat, mat_to_euler_xyz
from .preempt import MidMotionPreemptEngine, PreemptConfig
from .spline_planner import (
    LONG_RANGE_THRESHOLD_M,
    ArmKinematicsBackend,
    BimanualK4Plan,
    SplinePlan,
    WholeTrajectorySplinePlanner,
)


@dataclass
class Sys0EngineConfig:
    """Configuration for `Sys0ControlEngine` (all flags independent for clean A/B ablation)."""

    enable_midmotion_preempt: bool = True
    enable_commit_lock_barrier: bool = True
    enable_soft_breakaway_lift: bool = True
    enable_bimanual_k4_alignment: bool = True
    enable_dual_arm_fault_isolation: bool = True
    enable_d17_grasp_backoff: bool = True
    enable_d20_jump_reanchor: bool = True
    step_dt_s: float = 0.04  # 25 Hz RoboDojo (0.05 = 20 Hz LIBERO-Pro 2.0)
    # Strictly isolated real-time streaming clock stress mode (rev 426):
    # `None` = official discrete-step protocol (default; NEVER mixed with stress mode!).
    realtime_hold_still_hz: Optional[float] = None
    preempt_config: PreemptConfig = field(default_factory=PreemptConfig)
    soft_breakaway_config: SoftBreakawayRampConfig = field(default_factory=SoftBreakawayRampConfig)


@dataclass
class TickReport:
    """Per-control-tick telemetry across all arms."""

    commands_by_arm: Dict[str, Dict[str, Any]]
    preempt_receipts: Dict[str, PreemptReceipt]
    replan_requests: List[PreemptReplanRequest]
    alerts_by_arm: Dict[str, PhysicalTelemetryAlert]
    completed_arms: List[str]
    faulted_arms: List[str]
    sim_stepped: bool


class Sys0ControlEngine:
    """Unified RoboDive v2 System-0 engine for LIBERO-Pro 2.0 (single-arm) & RoboDojo (dual-arm)."""

    def __init__(
        self,
        kin_by_arm: Mapping[str, ArmKinematicsBackend],
        initial_q_by_arm: Mapping[str, Sequence[float]],
        *,
        initial_gripper_by_arm: Optional[Mapping[str, float]] = None,
        config: Optional[Sys0EngineConfig] = None,
        curobo_hook: Optional[Callable[[str, np.ndarray, np.ndarray, Dict[str, Any]], Optional[List[np.ndarray]]]] = None,
        on_replan_request: Optional[Callable[[PreemptReplanRequest], None]] = None,
        otg_config_by_arm: Optional[Mapping[str, OTGConfig]] = None,
    ) -> None:
        self.cfg = config if config is not None else Sys0EngineConfig()
        self.kin_by_arm: Dict[str, ArmKinematicsBackend] = dict(kin_by_arm)
        self.q_by_arm: Dict[str, np.ndarray] = {
            arm: np.asarray(q, dtype=np.float64).copy() for arm, q in initial_q_by_arm.items()
        }
        init_tcp_by_arm: Dict[str, Tuple[float, ...]] = {}
        for arm, q in self.q_by_arm.items():
            p, R = self.kin_by_arm[arm].fk_tcp(q)
            rpy = mat_to_euler_xyz(R)
            init_tcp_by_arm[arm] = (
                float(p[0]),
                float(p[1]),
                float(p[2]),
                float(rpy[0]),
                float(rpy[1]),
                float(rpy[2]),
            )

        self.planner = WholeTrajectorySplinePlanner(
            self.kin_by_arm,
            curobo_hook=curobo_hook,
            step_dt_s=self.cfg.step_dt_s,
        )
        self.dual_arm = DualArmControlManager(
            list(self.kin_by_arm.keys()),
            init_tcp_by_arm,
            initial_gripper_by_arm=initial_gripper_by_arm,
            spline_planner=self.planner,
            otg_config_by_arm=otg_config_by_arm,
        )
        self.preempt_engine = MidMotionPreemptEngine(
            self.cfg.preempt_config,
            on_replan_request=on_replan_request,
            reachability_fn=self._check_pose_reachable,
        )
        self.monitor = PhysicalExecutionMonitor()
        self._scene: Optional[PureRGBCollisionScene] = None
        self._hold_still_steps: int = 0

    # -----------------------------------------------------------------------
    # Pure-RGB Scene Management & Reachability
    # -----------------------------------------------------------------------
    def update_pure_rgb_scene(self, scene: Any) -> None:
        """Install verified pure-RGB/FK collision scene (fail-closed on any sim GT / depth leak)."""
        assert_pure_rgb_collision_scene(scene)
        self._scene = scene if isinstance(scene, PureRGBCollisionScene) else None
        if self._scene is not None and self._scene.table_z_m is not None:
            for ch in self.dual_arm.channels.values():
                env = SafetyEnvelope(
                    x_bounds=self._scene.table_x_bounds,
                    y_bounds=self._scene.table_y_bounds,
                    z_min=float(self._scene.table_z_m) + 0.002,
                    support_plane_valid=True,
                )
                ch.otg.update_safety_envelope(env)

    def _check_pose_reachable(self, arm: str, target_tcp: Sequence[float]) -> bool:
        if arm not in self.kin_by_arm:
            return False
        kin = self.kin_by_arm[arm]
        q_seed = self.q_by_arm[arm]
        tgt_p = np.asarray(target_tcp[:3], dtype=np.float64)
        tgt_R = euler_xyz_to_mat(target_tcp[3:6])
        ok, _, _, _ = kin.solve_lm_ik(tgt_p, tgt_R, q_seed)
        return bool(ok)

    # -----------------------------------------------------------------------
    # Safety Tier Classification (D01-aware commit_lock precision)
    # -----------------------------------------------------------------------
    def classify_safety_tier(self, op: MotionOp, current_tcp: Sequence[float], target_tcp: Sequence[float]) -> SafetyTier:
        """Assign SafetyTier respecting D01 rule: pre-grasp approach stays `async_cruise`."""
        if op.safety_tier is not None:
            return op.safety_tier
        if op.op_kind == "gripper":
            return "commit_lock"
        if op.contact:
            return "commit_lock"
        dist_m = float(np.linalg.norm(np.asarray(target_tcp[:3]) - np.asarray(current_tcp[:3])))
        if dist_m <= self.cfg.preempt_config.commit_lock_touchdown_m and op.gentle:
            return "commit_lock"
        return "async_cruise"

    # -----------------------------------------------------------------------
    # HexaShell-Aligned Motion API (`goto`, `gripper`, `both`, `dry_run`)
    # -----------------------------------------------------------------------
    def goto(
        self,
        arm: str,
        xyz: Optional[Sequence[float]] = None,
        *,
        by: Optional[Sequence[float]] = None,
        rpy_rad: Optional[Sequence[float]] = None,
        grip: Optional[float] = None,
        path: PathMode = "auto",
        dry_run: bool = False,
        contact: bool = False,
        gentle: bool = False,
        speed_scale: float = 1.0,
        anchor_id: Optional[str] = None,
        scene: Any = None,
        op_id: str = "",
    ) -> SplinePlan:
        """Plan (and enqueue unless `dry_run=True`) a HexaShell-aligned `goto` command."""
        eff_scene = scene if scene is not None else self._scene
        assert_pure_rgb_collision_scene(eff_scene)

        ch = self.dual_arm.get_channel(arm)
        q_now = self.q_by_arm[arm]
        p_now, R_now = self.kin_by_arm[arm].fk_tcp(q_now)
        p_tgt = p_now.copy() if xyz is None else np.asarray(xyz, dtype=np.float64).reshape(3)
        if by is not None:
            p_tgt = p_tgt + np.asarray(by, dtype=np.float64).reshape(3)
        R_tgt = euler_xyz_to_mat(rpy_rad) if rpy_rad is not None else R_now
        rpy_tgt = mat_to_euler_xyz(R_tgt)
        target_tcp = (
            float(p_tgt[0]),
            float(p_tgt[1]),
            float(p_tgt[2]),
            float(rpy_tgt[0]),
            float(rpy_tgt[1]),
            float(rpy_tgt[2]),
        )

        other_arm_q = None
        for other_a, oq in self.q_by_arm.items():
            if other_a != arm:
                other_arm_q = (other_a, oq)
                break

        plan = self.planner.plan_motion(
            arm,
            q_now,
            p_tgt,
            R_tgt,
            scene=eff_scene,
            path=path,
            contact=contact,
            gentle=gentle,
            other_arm_q=other_arm_q,
        )
        if dry_run or not plan.ok:
            return plan

        op = MotionOp(
            op_kind="goto",
            arm=arm,
            xyz=target_tcp[:3],
            rpy_rad=target_tcp[3:6],
            grip=grip,
            path=path,
            contact=contact,
            gentle=gentle,
            speed_scale=speed_scale,
            anchor_id=anchor_id,
            op_id=op_id or f"goto_{arm}",
            expect_holding=ch.is_holding,
        )
        tier = self.classify_safety_tier(op, ch.actual_tcp, target_tcp)
        is_lift = bool(ch.is_holding and (target_tcp[2] - float(ch.actual_tcp[2])) >= 0.025)
        self.dual_arm.enqueue_arm_op(
            arm,
            op,
            target_tcp,
            safety_tier=tier,
            spline_waypoints=plan.joint_waypoints,
            total_steps=len(plan.joint_waypoints),
            is_post_grasp_lift=is_lift,
        )
        return plan

    def gripper(
        self,
        arm: str,
        opening: float,
        *,
        pre_commit_check: bool = True,
        op_id: str = "",
    ) -> Tuple[bool, Optional[PreemptReceipt]]:
        """Enqueue a `commit_lock` gripper close/open with Pre-Close / Pre-Open visual gate."""
        ch = self.dual_arm.get_channel(arm)
        goal = float(max(0.0, min(1.0, float(opening))))
        action_kind = "close" if goal <= 0.05 else "open"

        # Pre-Close / Pre-Open commit-time gate (D01 / D02 / D03): intercept BEFORE locking!
        if pre_commit_check and self.cfg.enable_midmotion_preempt:
            receipt = self.preempt_engine.check_pre_commit_gate(
                arm,
                action_kind=action_kind,
                shared_state=ch.shared_state,
                otg=ch.otg,
                current_tcp=ch.actual_tcp,
                is_holding=ch.is_holding,
            )
            if receipt is not None and receipt.accepted:
                return False, receipt

        op = MotionOp(
            op_kind="gripper",
            arm=arm,
            grip=goal,
            safety_tier="commit_lock",
            op_id=op_id or f"grip_{action_kind}_{arm}",
        )
        self.dual_arm.enqueue_arm_op(
            arm,
            op,
            ch.actual_tcp,
            safety_tier="commit_lock",
            spline_waypoints=None,
            total_steps=6,
        )
        return True, None

    def both(
        self,
        left_target_tcp: Sequence[float],
        right_target_tcp: Sequence[float],
        *,
        left_op: Optional[MotionOp] = None,
        right_op: Optional[MotionOp] = None,
        scene: Any = None,
        safety_tier: SafetyTier = "async_cruise",
    ) -> BimanualK4Plan:
        """True dual-arm K=4 collision-free time-aligned planning & dispatch."""
        eff_scene = scene if scene is not None else self._scene
        assert_pure_rgb_collision_scene(eff_scene)
        l_op = left_op or MotionOp(op_kind="goto", arm="left", xyz=tuple(float(v) for v in left_target_tcp[:3]))
        r_op = right_op or MotionOp(op_kind="goto", arm="right", xyz=tuple(float(v) for v in right_target_tcp[:3]))
        return self.dual_arm.submit_bimanual_k4_pair(
            l_op,
            self.q_by_arm["left"],
            left_target_tcp,
            r_op,
            self.q_by_arm["right"],
            right_target_tcp,
            scene=eff_scene,
            safety_tier=safety_tier,
        )

    # -----------------------------------------------------------------------
    # Duplex <-> System-0 Contract API (`submit_motion_cell`, `dry_run_cell`, `request_preempt`)
    # -----------------------------------------------------------------------
    def dry_run_cell(
        self,
        cell_ops: Sequence[MotionOp],
        predicted_start_q_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
        rgb_scene_geom: Any = None,
    ) -> DryRunReport:
        eff_scene = rgb_scene_geom if rgb_scene_geom is not None else self._scene
        start_q = predicted_start_q_by_arm if predicted_start_q_by_arm is not None else self.q_by_arm
        return self.planner.dry_run_cell(cell_ops, start_q, eff_scene)

    def submit_motion_cell(
        self,
        cell: MotionCell,
        *,
        safety_tier: Optional[SafetyTier] = None,
        arm: Optional[str] = None,
        scene: Any = None,
    ) -> MotionExecutionHandle:
        """Submit a `MotionCell` asynchronously to per-arm channel(s) and return execution handle."""
        eff_scene = scene if scene is not None else self._scene
        assert_pure_rgb_collision_scene(eff_scene)
        eff_arm = arm or cell.arm
        eff_tier = safety_tier or cell.safety_tier
        self.preempt_engine.set_generation(eff_arm, cell.generation)

        for op in cell.ops:
            op_arm = op.arm or eff_arm
            self.preempt_engine.set_generation(op_arm, cell.generation)
            if op.op_kind == "gripper":
                self.gripper(op_arm, 1.0 if op.grip is None else op.grip, op_id=op.op_id or cell.cell_id)
            elif op.op_kind == "goto":
                self.goto(
                    op_arm,
                    xyz=op.xyz,
                    by=op.by,
                    rpy_rad=op.rpy_rad,
                    grip=op.grip,
                    path=op.path,
                    contact=op.contact,
                    gentle=op.gentle,
                    speed_scale=op.speed_scale,
                    anchor_id=op.anchor_id,
                    scene=eff_scene,
                    op_id=op.op_id or cell.cell_id,
                )

        def _rem() -> float:
            sts = self.dual_arm.all_statuses()
            if eff_arm in sts:
                return sts[eff_arm].remaining_est_s
            return max((s.remaining_est_s for s in sts.values()), default=0.0)

        def _prog() -> float:
            sts = self.dual_arm.all_statuses()
            if eff_arm in sts:
                return sts[eff_arm].progress_frac
            vals = [s.progress_frac for s in sts.values()]
            return float(sum(vals) / len(vals)) if vals else 1.0

        def _locked() -> bool:
            if eff_arm in self.dual_arm.channels:
                return self.dual_arm.channels[eff_arm].is_commit_locked()
            return any(ch.is_commit_locked() for ch in self.dual_arm.channels.values())

        def _pred_fk() -> Optional[Tuple[float, ...]]:
            if eff_arm in self.dual_arm.channels:
                return self.dual_arm.channels[eff_arm].shared_state.snapshot().target_tcp
            return None

        return MotionExecutionHandle(
            cell_id=cell.cell_id,
            arm=eff_arm,
            safety_tier=eff_tier,
            _status_fn=self.dual_arm.all_statuses,
            _remaining_fn=_rem,
            _progress_fn=_prog,
            _commit_lock_fn=_locked,
            _predicted_fk_fn=_pred_fk,
            _rolled_back_fn=self.dual_arm.all_rolled_back_grippers,
        )

    def push_preempt_signal(self, raw_signal: Any) -> PreemptSignal:
        """Non-blocking ingestion of a System-1 signal into the preemption mailbox."""
        return self.preempt_engine.push_signal(raw_signal)

    def request_preempt(self, raw_signal: Any) -> PreemptReceipt:
        """Immediate synchronous sub-ms preemption evaluation (for Duplex / System-1 direct call)."""
        sig = PreemptSignal.from_any(raw_signal)
        ch = self.dual_arm.get_channel(sig.arm)
        tier: SafetyTier = "commit_lock" if (self.cfg.enable_commit_lock_barrier and ch.is_commit_locked()) else "async_cruise"
        receipt = self.preempt_engine.evaluate_signal(
            sig,
            shared_state=ch.shared_state,
            otg=ch.otg,
            current_tcp=ch.actual_tcp,
            safety_tier=tier,
            is_holding=ch.is_holding,
        )
        if receipt.accepted and receipt.action_taken == "abort_replan":
            self.dual_arm.isolate_arm_fault(sig.arm, receipt.reason, state_label="preempted")
        return receipt

    # -----------------------------------------------------------------------
    # Real-Time High-Rate Control Tick (Zero Sim Pause, Per-Arm Isolated)
    # -----------------------------------------------------------------------
    def tick_all_arms(
        self,
        *,
        dt: Optional[float] = None,
        meas_q_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
        meas_tcp_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
        ext_force_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
        measured_width_by_arm: Optional[Mapping[str, float]] = None,
        lag_changed_by_arm: Optional[Mapping[str, bool]] = None,
        transient_glitch_by_arm: Optional[Mapping[str, bool]] = None,
        fault_inject_by_arm: Optional[Mapping[str, str]] = None,
    ) -> TickReport:
        """Advance all arm channels by one non-blocking control tick.

        Guarantees:
        - Evaluates System-1 preemption mailbox in <0.1ms CPU without pausing sim.
        - Isolates single-arm faults/truncations with atomic gripper rollback (opposite arm unaffected).
        - Applies T5o soft-breakaway loaded lift ramp when lifting a held object.
        - Handles D20 contact-free joint jumps & D14–D16 / Smith-predictor lag residual re-anchoring.
        """
        dt_s = self.cfg.step_dt_s if dt is None else float(dt)
        cmds: Dict[str, Dict[str, Any]] = {}
        receipts: Dict[str, PreemptReceipt] = {}
        alerts: Dict[str, PhysicalTelemetryAlert] = {}
        completed: List[str] = []
        faulted: List[str] = []

        # Update measured FK state per arm
        for arm, ch in self.dual_arm.channels.items():
            if meas_q_by_arm is not None and arm in meas_q_by_arm:
                self.q_by_arm[arm] = np.asarray(meas_q_by_arm[arm], dtype=np.float64).copy()
                p_m, R_m = self.kin_by_arm[arm].fk_tcp(self.q_by_arm[arm])
                rpy_m = mat_to_euler_xyz(R_m)
                ch.actual_tcp = (
                    float(p_m[0]),
                    float(p_m[1]),
                    float(p_m[2]),
                    float(rpy_m[0]),
                    float(rpy_m[1]),
                    float(rpy_m[2]),
                )
            elif meas_tcp_by_arm is not None and arm in meas_tcp_by_arm:
                ch.actual_tcp = tuple(float(v) for v in meas_tcp_by_arm[arm][:6])

        # Process each arm completely independently!
        for arm, ch in self.dual_arm.channels.items():
            # Check explicit single-arm fault injection / hardware exception
            if fault_inject_by_arm and arm in fault_inject_by_arm and fault_inject_by_arm[arm]:
                self.dual_arm.isolate_arm_fault(arm, fault_inject_by_arm[arm], state_label="faulted")
                faulted.append(arm)
                cmds[arm] = {"tcp": ch.actual_tcp, "gripper": ch.pending_gripper_goal, "mode": "fault_hold"}
                continue

            f_vec = (
                np.asarray(ext_force_by_arm[arm], dtype=np.float64).reshape(3)
                if (ext_force_by_arm is not None and arm in ext_force_by_arm)
                else np.zeros(3, dtype=np.float64)
            )
            f_norm = float(np.linalg.norm(f_vec))

            # 1. Sub-ms preemption mailbox poll (never blocks, strictly obeys commit_lock!)
            if self.cfg.enable_midmotion_preempt:
                tier: SafetyTier = (
                    "commit_lock" if (self.cfg.enable_commit_lock_barrier and ch.is_commit_locked()) else "async_cruise"
                )
                rc = self.preempt_engine.poll_mailbox(
                    arm,
                    shared_state=ch.shared_state,
                    otg=ch.otg,
                    current_tcp=ch.actual_tcp,
                    safety_tier=tier,
                    is_holding=ch.is_holding,
                )
                if rc is not None:
                    receipts[arm] = rc
                    if rc.accepted and rc.action_taken == "abort_replan":
                        self.dual_arm.isolate_arm_fault(arm, rc.reason, state_label="preempted")
                        faulted.append(arm)
                        cmds[arm] = {"tcp": ch.actual_tcp, "gripper": ch.pending_gripper_goal, "mode": "preempt_hold"}
                        continue
                    elif rc.accepted and rc.action_taken == "hot_swap" and ch.active is not None:
                        # Switch from open-loop joint spline to live SmoothHotSwapOTG chase!
                        ch.active.spline_waypoints = None
                        if rc.residual_goal is not None:
                            ch.active.target_tcp = tuple(float(v) for v in rc.residual_goal[:6])

            # 2. Idle arm holds steady
            act = ch.active
            if act is None:
                cmds[arm] = {"tcp": ch.actual_tcp, "gripper": ch.last_executed_gripper, "mode": "idle"}
                continue

            # 3. D20 contact-free joint/TCP jump smooth re-anchor
            if self.cfg.enable_d20_jump_reanchor and ch.otg._initialized:
                self.preempt_engine.try_smooth_reanchor_on_jump(
                    arm,
                    expected_tcp=np.concatenate([ch.otg.pos, mat_to_euler_xyz(ch.otg.rot)]),
                    measured_tcp=ch.actual_tcp,
                    ext_force_n=f_norm,
                    otg=ch.otg,
                )

            # 4. Decoupled axial vs lateral contact force check
            motion_vec = np.asarray(act.target_tcp[:3]) - np.asarray(ch.actual_tcp[:3])
            fd = classify_contact_force_decoupled(
                f_vec, motion_vec, is_contact_phase=act.op.contact
            )
            if fd.status in ("lateral_collision", "axial_overload"):
                self.dual_arm.isolate_arm_fault(arm, f"force_guard:{fd.status}", state_label="faulted")
                faulted.append(arm)
                cmds[arm] = {"tcp": ch.actual_tcp, "gripper": ch.pending_gripper_goal, "mode": "force_stop"}
                continue

            # 5. Execute either joint-spline knot OR SmoothHotSwapOTG step
            if act.op.op_kind == "gripper":
                act.executed_steps += 1
                g_cmd = float(act.op.grip if act.op.grip is not None else ch.last_executed_gripper)
                ch.last_executed_gripper = g_cmd
                cmds[arm] = {"tcp": ch.actual_tcp, "gripper": g_cmd, "mode": "gripper_commit"}
                if act.executed_steps >= act.total_steps:
                    ch.is_holding = g_cmd <= 0.05
                    ch.complete_active(executed_gripper=g_cmd)
                    completed.append(arm)
            elif act.spline_waypoints is not None and act.spline_idx < len(act.spline_waypoints):
                # Smith-predictor lag / D14–D16 transient glitch residual re-anchor on spline
                lag_ch = bool(lag_changed_by_arm.get(arm, False)) if lag_changed_by_arm else False
                gl_ch = bool(transient_glitch_by_arm.get(arm, False)) if transient_glitch_by_arm else False
                re_idx = self.preempt_engine.nearest_spline_index_for_residual_reanchor(
                    arm,
                    self.q_by_arm[arm],
                    act.spline_waypoints,
                    act.spline_idx,
                    lag_changed=lag_ch,
                    transient_glitch_detected=gl_ch,
                )
                if re_idx is not None:
                    act.spline_idx = re_idx
                q_cmd = act.spline_waypoints[act.spline_idx]
                act.spline_idx += 1
                act.executed_steps += 1
                p_c, R_c = self.kin_by_arm[arm].fk_tcp(q_cmd)
                rpy_c = mat_to_euler_xyz(R_c)
                tcp_c = (float(p_c[0]), float(p_c[1]), float(p_c[2]), float(rpy_c[0]), float(rpy_c[1]), float(rpy_c[2]))
                self.q_by_arm[arm] = q_cmd.copy()
                ch.actual_tcp = tcp_c
                ch.otg.reset(tcp_c, initial_gripper=ch.pending_gripper_goal)
                ch.last_executed_gripper = ch.pending_gripper_goal
                cmds[arm] = {
                    "q": q_cmd.copy(),
                    "tcp": tcp_c,
                    "gripper": ch.last_executed_gripper,
                    "mode": "joint_spline",
                }
                if act.spline_idx >= len(act.spline_waypoints):
                    ch.complete_active(executed_gripper=ch.last_executed_gripper)
                    completed.append(arm)
            else:
                soft_ramp = (
                    (act.start_z_m, act.target_tcp[2], self.cfg.soft_breakaway_config)
                    if (self.cfg.enable_soft_breakaway_lift and act.is_post_grasp_lift)
                    else None
                )
                nxt_tcp, nxt_grip = ch.otg.step_shared_state(
                    ch.shared_state,
                    current_tcp=ch.actual_tcp,
                    cur_force_n=f_norm,
                    dt=dt_s,
                    soft_lift_ramp=soft_ramp,
                )
                act.executed_steps += 1
                ch.actual_tcp = tuple(float(v) for v in nxt_tcp[:6])
                ch.last_executed_gripper = float(nxt_grip)
                cmds[arm] = {
                    "tcp": ch.actual_tcp,
                    "gripper": ch.last_executed_gripper,
                    "mode": "smooth_hotswap_otg",
                }
                if ch.otg.is_at_target(ch.shared_state.snapshot().target_tcp):
                    ch.complete_active(executed_gripper=ch.last_executed_gripper)
                    completed.append(arm)

            # 6. Proprioceptive execution telemetry
            w_m = measured_width_by_arm.get(arm) if measured_width_by_arm else None
            alerts[arm] = self.monitor.evaluate_step(
                arm,
                cmds[arm]["tcp"],
                ch.actual_tcp,
                is_holding=ch.is_holding,
                measured_width_m=w_m,
            )

        replan_reqs = self.preempt_engine.pop_replan_requests()
        return TickReport(
            commands_by_arm=cmds,
            preempt_receipts=receipts,
            replan_requests=replan_reqs,
            alerts_by_arm=alerts,
            completed_arms=completed,
            faulted_arms=faulted,
            sim_stepped=True,
        )

    def step_realtime_hold_still(self, hold_step_fn: Callable[[Dict[str, Tuple[float, ...]]], None]) -> bool:
        """Strictly isolated 20 Hz real-time streaming clock stress mode helper (rev 426).

        No-op under official discrete-step protocol (`realtime_hold_still_hz is None`).
        When enabled for the dedicated stress benchmark, advances physical `hold_still` ticks
        during cloud-wait without mutating any arm target.
        """
        if self.cfg.realtime_hold_still_hz is None or self.cfg.realtime_hold_still_hz <= 0.0:
            return False
        hold_poses = {arm: ch.actual_tcp for arm, ch in self.dual_arm.channels.items()}
        hold_step_fn(hold_poses)
        self._hold_still_steps += 1
        return True

    @property
    def clock_mode(self) -> str:
        """Explicit protocol clock mode tag for `@verifier` anti-mixing enforcement."""
        if self.cfg.realtime_hold_still_hz is not None and self.cfg.realtime_hold_still_hz > 0.0:
            return f"realtime_hold_still_{int(round(self.cfg.realtime_hold_still_hz))}hz"
        return "official_stepped"

    def telemetry_summary(self) -> Dict[str, Any]:
        out = self.preempt_engine.telemetry.summary()
        out["clock_mode"] = self.clock_mode
        out["realtime_hold_still_steps"] = self._hold_still_steps
        out["arm_statuses"] = {k: v.state for k, v in self.dual_arm.all_statuses().items()}
        return out
