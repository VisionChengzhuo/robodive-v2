"""Sub-millisecond Mid-Motion Dynamic Preemption Engine (System-0).

Designed specifically to give RoboDive v2 a principled, 100% object-agnostic physical advantage
under dynamic perturbations (e.g., LIBERO-Pro 2.0 Dynamic D01–D06 / D14–D20) while never
violating `commit_lock` safety or pausing simulation to wait for cloud inference.

Key properties:
- Lock-free / minimal-lock non-blocking mailbox receiving System-1 `PreemptSignal` /
  `DisturbanceEvent` / `DynamicMotionSignal` events.
- Sub-0.1ms per-tick evaluation on CPU (zero sim pause, zero cloud wait).
- Strict `commit_lock` boundary: non-emergency signals NEVER overwrite active grasp close,
  release, or `<2.5cm` contact commits; they are deferred cleanly until commit completes.
- Pre-grasp approach (`>= 2.5cm`) stays `async_cruise` (hot-swappable) so pre-grasp target
  displacements (`D01`) trigger instant `SmoothHotSwapOTG` chase (`2.5–12cm`) or immediate
  jerk-limited abort + `PreemptReplanRequest` (`>= 12cm` or `D05` sudden obstacle intrusion).
- Pre-Close / Pre-Open commit-time gate: verifies latest pure-RGB observation before locking
  into irreversible gripper close/open (`D01/D02/D03`).
- `D17` grasp-failure backoff cooldown, `D20` contact-free joint-jump smooth re-anchor, and
  `D14/D15/D16` short-window execution residual re-anchor (fully compatible with HexaShell's
  `liberopro2/timing.py` Smith predictor).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import (
    CollisionSceneLeakError,
    PreemptAction,
    PreemptReceipt,
    PreemptReplanRequest,
    PreemptSignal,
    SafetyTier,
    validate_pure_rgb_provenance,
)
from .otg import SafetyEnvelope, SharedControlState, SmoothHotSwapOTG, clamp_safety_envelope


def _segment_intersects_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    inflate_m: float = 0.045,
) -> bool:
    """Slab test checking if line segment `[p0, p1]` intersects inflated AABB `[box_min, box_max]`."""
    lo = box_min - float(inflate_m)
    hi = box_max + float(inflate_m)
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


@dataclass(frozen=True)
class PreemptConfig:
    """100% object-agnostic geometric & safety thresholds for mid-motion preemption."""

    min_confidence: float = 0.55
    # Displacements below `min_chase_disp_m` are ignored to avoid visual jitter.
    min_chase_disp_m: float = 0.025
    # Tighter threshold during pre-grasp approach (`remaining_dist <= 0.15m`) to catch D01 early.
    approach_chase_disp_m: float = 0.015
    approach_zone_m: float = 0.15
    # Displacements >= `replan_disp_m` abort current spline/motion and trigger next-Cell replan.
    replan_disp_m: float = 0.12
    # Obstacle swept-volume inflation radius (generic gripper/wrist clearance).
    obstacle_inflate_m: float = 0.045
    # Quintic RTC cross-fade duration on mid-flight hot_swap.
    rtc_blend_s: float = 0.14
    # Distance below which a terminal descent enters `commit_lock` (pre-grasp above stays hot-swappable).
    commit_lock_touchdown_m: float = 0.025
    # D17 grasp-failure backoff window (in 20Hz steps; >=8cm lift clears transient grasp inhibition).
    grasp_fail_backoff_steps: Tuple[int, ...] = (12, 24, 40)
    grasp_fail_retract_z_m: float = 0.08
    # D20 contact-free joint/TCP jump smooth re-anchor thresholds.
    jump_reanchor_min_m: float = 0.020
    jump_reanchor_max_m: float = 0.250
    jump_contact_free_force_n: float = 5.0
    # D14/D15/D16 transient execution glitch residual re-anchor window (steps).
    transient_glitch_window_steps: int = 24
    transient_glitch_max_resets: int = 3


@dataclass
class PreemptTelemetry:
    """Latency and action-count telemetry for transparent reporting in EpisodeLatencyBreakdown."""

    total_signals: int = 0
    hot_swap_count: int = 0
    abort_replan_count: int = 0
    deferred_commit_lock_count: int = 0
    ignored_count: int = 0
    stale_dropped_count: int = 0
    reanchor_jump_count: int = 0
    grasp_backoff_count: int = 0
    latencies_ms: List[float] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        arr = np.asarray(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.zeros(0)
        return {
            "total_signals": self.total_signals,
            "preempt_count": self.hot_swap_count + self.abort_replan_count,
            "hot_swap_count": self.hot_swap_count,
            "abort_replan_count": self.abort_replan_count,
            "deferred_commit_lock_count": self.deferred_commit_lock_count,
            "ignored_count": self.ignored_count,
            "stale_dropped_count": self.stale_dropped_count,
            "reanchor_jump_count": self.reanchor_jump_count,
            "grasp_backoff_count": self.grasp_backoff_count,
            "preempt_reaction_ms_p50": float(np.percentile(arr, 50)) if arr.size else 0.0,
            "preempt_reaction_ms_p90": float(np.percentile(arr, 90)) if arr.size else 0.0,
            "preempt_reaction_ms_max": float(np.max(arr)) if arr.size else 0.0,
        }


class MidMotionPreemptEngine:
    """Non-blocking per-arm preemption evaluator bridging System-1 signals and SmoothHotSwapOTG."""

    def __init__(
        self,
        config: Optional[PreemptConfig] = None,
        *,
        on_replan_request: Optional[Callable[[PreemptReplanRequest], None]] = None,
        reachability_fn: Optional[Callable[[str, Sequence[float]], bool]] = None,
    ) -> None:
        self.cfg = config if config is not None else PreemptConfig()
        self._on_replan_request = on_replan_request
        self._reachability_fn = reachability_fn
        self._binding_validator: Optional[Callable[[PreemptSignal], Tuple[bool, str]]] = None
        self._lock = threading.Lock()
        self._mailbox_by_arm: Dict[str, Deque[PreemptSignal]] = {}
        self._deferred_by_arm: Dict[str, PreemptSignal] = {}
        self._last_frame_by_arm: Dict[str, int] = {}
        self._active_generation_by_arm: Dict[str, int] = {}
        self._replan_queue: Deque[PreemptReplanRequest] = deque()
        self._grasp_fail_streak_by_arm: Dict[str, int] = {}
        self._transient_resets_by_arm: Dict[str, int] = {}
        self.telemetry = PreemptTelemetry()

    def set_generation(self, arm: str, generation: int) -> None:
        with self._lock:
            self._active_generation_by_arm[str(arm)] = int(generation)

    def set_binding_validator(
        self,
        validator: Optional[Callable[[PreemptSignal], Tuple[bool, str]]],
    ) -> None:
        """Register fail-closed pre-mutation provenance validator (Codex #5 P0-C)."""
        with self._lock:
            self._binding_validator = validator

    def reset(self, arm: Optional[str] = None) -> None:
        with self._lock:
            if arm is None:
                self._mailbox_by_arm.clear()
                self._deferred_by_arm.clear()
                self._last_frame_by_arm.clear()
                self._active_generation_by_arm.clear()
                self._replan_queue.clear()
                self._grasp_fail_streak_by_arm.clear()
                self._transient_resets_by_arm.clear()
            else:
                k = str(arm)
                self._mailbox_by_arm.pop(k, None)
                self._deferred_by_arm.pop(k, None)
                self._grasp_fail_streak_by_arm.pop(k, None)
                self._transient_resets_by_arm.pop(k, None)

    def push_signal(self, raw_signal: Any) -> PreemptSignal:
        """Non-blocking push of a System-1 disturbance signal into the arm's mailbox.

        Validates obstacle provenance immediately (fail-closed against sim GT / depth leaks).
        """
        sig = PreemptSignal.from_any(raw_signal)
        if sig.kind == "sudden_obstacle" or sig.obstacle_aabb_world is not None:
            validate_pure_rgb_provenance(sig.obstacle_provenance, context="preempt_signal.obstacle")
        with self._lock:
            q = self._mailbox_by_arm.setdefault(sig.arm, deque(maxlen=8))
            q.append(sig)
        return sig

    def pop_replan_requests(self) -> List[PreemptReplanRequest]:
        with self._lock:
            out = list(self._replan_queue)
            self._replan_queue.clear()
            return out

    def _emit_replan(self, req: PreemptReplanRequest) -> None:
        with self._lock:
            self._replan_queue.append(req)
        if self._on_replan_request is not None:
            self._on_replan_request(req)

    @staticmethod
    def _build_receipt(
        sig: PreemptSignal,
        *,
        accepted: bool,
        deferred_commit_lock: bool,
        action_taken: PreemptAction,
        preempt_latency_ms: float,
        actual_fk: Tuple[float, ...],
        active_gen: int,
        residual_goal: Optional[Tuple[float, ...]] = None,
        reason: str = "",
    ) -> PreemptReceipt:
        return PreemptReceipt(
            accepted=accepted,
            deferred_commit_lock=deferred_commit_lock,
            action_taken=action_taken,
            preempt_latency_ms=preempt_latency_ms,
            arm=sig.arm,
            actual_fk=actual_fk,
            fresh_frame_id=sig.frame_id,
            residual_goal=residual_goal,
            reason=reason,
            episode_uid=sig.episode_uid,
            grasp_rev=sig.grasp_rev,
            anchor_id="" if sig.anchor_id is None else str(sig.anchor_id),
            goal_rev=sig.goal_rev,
            obs_step=sig.obs_step,
            generation=max(int(sig.generation), int(active_gen)) if accepted else int(sig.generation),
        )

    def evaluate_signal(
        self,
        raw_signal: Any,
        *,
        shared_state: SharedControlState,
        otg: SmoothHotSwapOTG,
        current_tcp: Sequence[float],
        safety_tier: SafetyTier = "async_cruise",
        is_holding: bool = False,
        safety_envelope: Optional[SafetyEnvelope] = None,
    ) -> PreemptReceipt:
        """Evaluate one preemption signal synchronously in sub-ms CPU time (zero sim pause)."""
        t0 = time.perf_counter()
        sig = PreemptSignal.from_any(raw_signal)
        if sig.kind == "sudden_obstacle" or sig.obstacle_aabb_world is not None:
            validate_pure_rgb_provenance(sig.obstacle_provenance, context="preempt_signal.obstacle")

        self.telemetry.total_signals += 1
        cur_arr = np.asarray(current_tcp[:6], dtype=np.float64)
        actual_fk = tuple(float(v) for v in cur_arr)
        snap = shared_state.snapshot()
        goal_arr = np.asarray(snap.target_tcp[:6], dtype=np.float64)

        # 1. Monotonic frame_id & generation staleness filter + pre-mutation provenance validation
        #    (Codex #5 P0-C: reject invalid signals BEFORE mutating _last_frame_by_arm, shared_state, or OTG!)
        with self._lock:
            active_gen = self._active_generation_by_arm.get(sig.arm, 0)
            last_fid = self._last_frame_by_arm.get(sig.arm, -1)
            validator = self._binding_validator
            if sig.kind != "hard_stop":
                if sig.generation > 0 and active_gen > 0 and sig.generation < active_gen:
                    self.telemetry.stale_dropped_count += 1
                    self.telemetry.ignored_count += 1
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.telemetry.latencies_ms.append(dt_ms)
                    return self._build_receipt(
                        sig,
                        accepted=False,
                        deferred_commit_lock=False,
                        action_taken="ignored",
                        preempt_latency_ms=dt_ms,
                        actual_fk=actual_fk,
                        reason=f"stale_generation:{sig.generation}<{active_gen}",
                        active_gen=active_gen,
                    )
                if sig.frame_id > 0 and last_fid > 0 and sig.frame_id < last_fid:
                    self.telemetry.stale_dropped_count += 1
                    self.telemetry.ignored_count += 1
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.telemetry.latencies_ms.append(dt_ms)
                    return self._build_receipt(
                        sig,
                        accepted=False,
                        deferred_commit_lock=False,
                        action_taken="ignored",
                        preempt_latency_ms=dt_ms,
                        actual_fk=actual_fk,
                        reason=f"stale_frame:{sig.frame_id}<{last_fid}",
                        active_gen=active_gen,
                    )

        if sig.kind != "hard_stop" and validator is not None:
            valid_ok, valid_reason = validator(sig)
            if not valid_ok:
                self.telemetry.stale_dropped_count += 1
                self.telemetry.ignored_count += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.telemetry.latencies_ms.append(dt_ms)
                return self._build_receipt(
                    sig,
                    accepted=False,
                    deferred_commit_lock=False,
                    action_taken="ignored",
                    preempt_latency_ms=dt_ms,
                    actual_fk=actual_fk,
                    reason=valid_reason or "invalid_binding_provenance",
                    active_gen=active_gen,
                )

        # 2. Hard safety stop ALWAYS executes bounded-jerk stop immediately (even under commit_lock)
        if sig.kind == "hard_stop":
            with self._lock:
                if sig.frame_id > self._last_frame_by_arm.get(sig.arm, -1):
                    self._last_frame_by_arm[sig.arm] = sig.frame_id
            otg.latch_safety_stop("preempt_hard_stop")
            self.telemetry.abort_replan_count += 1
            req = PreemptReplanRequest(
                arm=sig.arm,
                mono_ts=sig.mono_ts or time.perf_counter(),
                frame_id=sig.frame_id,
                generation=max(sig.generation, active_gen),
                reason="hard_stop",
                residual_goal=snap.target_tcp,
                actual_fk=actual_fk,
                signal_kind="hard_stop",
            )
            self._emit_replan(req)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return self._build_receipt(
                sig,
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=dt_ms,
                actual_fk=actual_fk,
                active_gen=active_gen,
                residual_goal=snap.target_tcp,
                reason="hard_stop_latched",
            )

        # 3. Confidence gate (prevent low-confidence visual noise from destabilizing motion)
        if sig.confidence < self.cfg.min_confidence:
            self.telemetry.ignored_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return self._build_receipt(
                sig,
                accepted=False,
                deferred_commit_lock=False,
                action_taken="ignored",
                preempt_latency_ms=dt_ms,
                actual_fk=actual_fk,
                active_gen=active_gen,
                reason=f"low_confidence:{sig.confidence:.2f}<{self.cfg.min_confidence:.2f}",
            )

        with self._lock:
            if sig.frame_id > self._last_frame_by_arm.get(sig.arm, -1):
                self._last_frame_by_arm[sig.arm] = sig.frame_id

        # 4. Strict `commit_lock` barrier: never clobber active grasp/release/contact commit
        rem_dist_m = float(np.linalg.norm(goal_arr[:3] - cur_arr[:3]))
        in_commit = (
            safety_tier == "commit_lock"
            or shared_state.is_commit_locked()
            or (
                snap.active_phase is not None
                and snap.active_phase.contact
                and rem_dist_m <= self.cfg.commit_lock_touchdown_m
            )
        )
        if in_commit:
            with self._lock:
                self._deferred_by_arm[sig.arm] = sig
            self.telemetry.deferred_commit_lock_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return PreemptReceipt(
                accepted=False,
                deferred_commit_lock=True,
                action_taken="deferred_commit_lock",
                preempt_latency_ms=dt_ms,
                arm=sig.arm,
                actual_fk=actual_fk,
                fresh_frame_id=sig.frame_id,
                residual_goal=snap.target_tcp,
                reason="deferred_by_commit_lock",
            )

        # 5. Handle `slip_or_drop` (D18 carry drop interception)
        if sig.kind == "slip_or_drop":
            if not is_holding:
                self.telemetry.ignored_count += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.telemetry.latencies_ms.append(dt_ms)
                return PreemptReceipt(
                    accepted=False,
                    deferred_commit_lock=False,
                    action_taken="ignored",
                    preempt_latency_ms=dt_ms,
                    arm=sig.arm,
                    actual_fk=actual_fk,
                    fresh_frame_id=sig.frame_id,
                    reason="not_holding_ignore_slip",
                )
            shared_state.clear_queue_on_abort(actual_fk, snap.target_gripper)
            otg.start_rtc_blend(snap.target_tcp, blend_duration_s=0.08)
            self.telemetry.abort_replan_count += 1
            req = PreemptReplanRequest(
                arm=sig.arm,
                mono_ts=sig.mono_ts or time.perf_counter(),
                frame_id=sig.frame_id,
                generation=max(sig.generation, active_gen),
                reason="slip_or_drop_mid_carry",
                residual_goal=snap.target_tcp,
                actual_fk=actual_fk,
                signal_kind="slip_or_drop",
            )
            self._emit_replan(req)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return self._build_receipt(
                sig,
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=dt_ms,
                actual_fk=actual_fk,
                active_gen=active_gen,
                residual_goal=snap.target_tcp,
                reason="slip_or_drop_abort",
            )

        # 6. Handle `sudden_obstacle` (D05 path intrusion / D03 occupied container)
        if sig.kind == "sudden_obstacle":
            intersects = True
            if sig.obstacle_aabb_world is not None:
                lo = np.asarray(sig.obstacle_aabb_world[0], dtype=np.float64)
                hi = np.asarray(sig.obstacle_aabb_world[1], dtype=np.float64)
                intersects = _segment_intersects_aabb(
                    cur_arr[:3], goal_arr[:3], lo, hi, inflate_m=self.cfg.obstacle_inflate_m
                )
            elif not sig.occluded:
                intersects = False

            if not intersects:
                self.telemetry.ignored_count += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.telemetry.latencies_ms.append(dt_ms)
                return PreemptReceipt(
                    accepted=False,
                    deferred_commit_lock=False,
                    action_taken="ignored",
                    preempt_latency_ms=dt_ms,
                    arm=sig.arm,
                    actual_fk=actual_fk,
                    fresh_frame_id=sig.frame_id,
                    reason="obstacle_clear_of_remaining_path",
                )

            shared_state.clear_queue_on_abort(actual_fk, snap.target_gripper)
            otg.start_rtc_blend(snap.target_tcp, blend_duration_s=0.08)
            self.telemetry.abort_replan_count += 1
            req = PreemptReplanRequest(
                arm=sig.arm,
                mono_ts=sig.mono_ts or time.perf_counter(),
                frame_id=sig.frame_id,
                generation=max(sig.generation, active_gen),
                reason="sudden_obstacle_in_path",
                residual_goal=snap.target_tcp,
                actual_fk=actual_fk,
                signal_kind="sudden_obstacle",
            )
            self._emit_replan(req)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return self._build_receipt(
                sig,
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=dt_ms,
                actual_fk=actual_fk,
                active_gen=active_gen,
                residual_goal=snap.target_tcp,
                reason="sudden_obstacle_abort_replan",
            )

        # 7. Handle `target_moved` (D01 pre-grasp teleport / D02 pre-place displacement)
        new_xyz: Optional[np.ndarray] = None
        if sig.new_target_xyz is not None:
            new_xyz = np.asarray(sig.new_target_xyz, dtype=np.float64)
            disp_m = max(sig.displacement_m, float(np.linalg.norm(new_xyz - goal_arr[:3])))
        elif sig.delta_xyz_m is not None:
            delta = np.asarray(sig.delta_xyz_m, dtype=np.float64)
            new_xyz = goal_arr[:3] + delta
            disp_m = max(sig.displacement_m, float(np.linalg.norm(delta)))
        else:
            disp_m = float(sig.displacement_m)

        thresh = (
            self.cfg.approach_chase_disp_m
            if rem_dist_m <= self.cfg.approach_zone_m
            else self.cfg.min_chase_disp_m
        )
        if disp_m < thresh:
            self.telemetry.ignored_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return PreemptReceipt(
                accepted=False,
                deferred_commit_lock=False,
                action_taken="ignored",
                preempt_latency_ms=dt_ms,
                arm=sig.arm,
                actual_fk=actual_fk,
                fresh_frame_id=sig.frame_id,
                reason=f"below_threshold:{disp_m:.4f}m<{thresh:.4f}m",
            )

        # Construct candidate hot-swapped pose preserving commanded orientation
        cand_pose: Optional[np.ndarray] = None
        if new_xyz is not None and np.all(np.isfinite(new_xyz)):
            cand_pose = np.concatenate([new_xyz, goal_arr[3:6]])
            env_lim = safety_envelope if safety_envelope is not None else otg.cfg.safety
            if env_lim.support_plane_valid:
                cand_pose = clamp_safety_envelope(cand_pose, env_lim)

        # Only invoke kinematic reachability check for the hot-swap chase band (`< replan_disp_m`);
        # large displacements (`>= replan_disp_m`) always take the sub-0.1ms abort_replan fast path!
        reachable = True
        if cand_pose is not None and disp_m < self.cfg.replan_disp_m and self._reachability_fn is not None:
            reachable = bool(self._reachability_fn(sig.arm, cand_pose))

        # Tier A: Small-to-medium displacement -> instant sub-ms SmoothHotSwapOTG chase!
        if cand_pose is not None and disp_m < self.cfg.replan_disp_m and reachable:
            prev_target = snap.target_tcp
            if sig.anchor_id and snap.active_anchor is not None and snap.active_anchor.anchor_id == sig.anchor_id:
                _, _, deferred = shared_state.update_anchor(
                    sig.anchor_id,
                    cand_pose[:3],
                    confidence=sig.confidence,
                    timestamp_s=sig.mono_ts or time.perf_counter(),
                    respect_commit_lock=True,
                )
            else:
                _, deferred = shared_state.hot_swap(
                    cand_pose,
                    phase_name=f"{snap.phase_name}_chase",
                    respect_commit_lock=True,
                )
            if deferred:
                with self._lock:
                    self._deferred_by_arm[sig.arm] = sig
                self.telemetry.deferred_commit_lock_count += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.telemetry.latencies_ms.append(dt_ms)
                return PreemptReceipt(
                    accepted=False,
                    deferred_commit_lock=True,
                    action_taken="deferred_commit_lock",
                    preempt_latency_ms=dt_ms,
                    arm=sig.arm,
                    actual_fk=actual_fk,
                    fresh_frame_id=sig.frame_id,
                    residual_goal=tuple(float(v) for v in cand_pose),
                    reason="deferred_by_commit_lock_race",
                )
            otg.start_rtc_blend(prev_target, blend_duration_s=self.cfg.rtc_blend_s)
            self.telemetry.hot_swap_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.telemetry.latencies_ms.append(dt_ms)
            return self._build_receipt(
                sig,
                accepted=True,
                deferred_commit_lock=False,
                action_taken="hot_swap",
                preempt_latency_ms=dt_ms,
                actual_fk=actual_fk,
                active_gen=active_gen,
                residual_goal=tuple(float(v) for v in cand_pose),
                reason=f"smooth_hotswap_chase:{disp_m*1000.0:.1f}mm",
            )

        # Tier B: Large displacement (>=12cm) or unreachable -> instant abort + next-Cell replan!
        shared_state.clear_queue_on_abort(actual_fk, snap.target_gripper)
        otg.start_rtc_blend(snap.target_tcp, blend_duration_s=0.08)
        self.telemetry.abort_replan_count += 1
        res_goal = tuple(float(v) for v in cand_pose) if cand_pose is not None else snap.target_tcp
        reason = (
            f"target_moved_unreachable:{disp_m*1000.0:.1f}mm"
            if not reachable
            else f"target_moved_large_replan:{disp_m*1000.0:.1f}mm"
        )
        req = PreemptReplanRequest(
            arm=sig.arm,
            mono_ts=sig.mono_ts or time.perf_counter(),
            frame_id=sig.frame_id,
            generation=max(sig.generation, active_gen),
            reason=reason,
            residual_goal=res_goal,
            actual_fk=actual_fk,
            signal_kind="target_moved",
            displacement_m=disp_m,
        )
        self._emit_replan(req)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.telemetry.latencies_ms.append(dt_ms)
        return self._build_receipt(
            sig,
            accepted=True,
            deferred_commit_lock=False,
            action_taken="abort_replan",
            preempt_latency_ms=dt_ms,
            actual_fk=actual_fk,
            active_gen=active_gen,
            residual_goal=res_goal,
            reason=reason,
        )

    def poll_mailbox(
        self,
        arm: str,
        *,
        shared_state: SharedControlState,
        otg: SmoothHotSwapOTG,
        current_tcp: Sequence[float],
        safety_tier: SafetyTier = "async_cruise",
        is_holding: bool = False,
        safety_envelope: Optional[SafetyEnvelope] = None,
    ) -> Optional[PreemptReceipt]:
        """Pop the freshest pending signal (or previously deferred post-commit signal) and evaluate."""
        sig: Optional[PreemptSignal] = None
        with self._lock:
            q = self._mailbox_by_arm.get(arm)
            if q:
                # Prefer hard_stop if present; otherwise coalesce to freshest frame.
                hard = [s for s in q if s.kind == "hard_stop"]
                sig = hard[-1] if hard else q[-1]
                q.clear()
            elif safety_tier != "commit_lock" and not shared_state.is_commit_locked():
                sig = self._deferred_by_arm.pop(arm, None)
        if sig is None:
            return None
        return self.evaluate_signal(
            sig,
            shared_state=shared_state,
            otg=otg,
            current_tcp=current_tcp,
            safety_tier=safety_tier,
            is_holding=is_holding,
            safety_envelope=safety_envelope,
        )

    # -----------------------------------------------------------------------
    # Pre-Close / Pre-Open Commit-Time Gate (D01/D02/D03)
    # -----------------------------------------------------------------------
    def check_pre_commit_gate(
        self,
        arm: str,
        *,
        action_kind: str,  # "close" | "open"
        shared_state: SharedControlState,
        otg: SmoothHotSwapOTG,
        current_tcp: Sequence[float],
        is_holding: bool = False,
    ) -> Optional[PreemptReceipt]:
        """Run non-blocking commit-time check right before locking into gripper close/open.

        If a pending target displacement or container obstruction signal arrived right before
        commit_lock, intercepts BEFORE executing an irreversible miss/drop.
        """
        receipt = self.poll_mailbox(
            arm,
            shared_state=shared_state,
            otg=otg,
            current_tcp=current_tcp,
            safety_tier="async_cruise",  # evaluate BEFORE entering commit_lock!
            is_holding=is_holding,
        )
        if receipt is not None and receipt.accepted:
            return PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken=receipt.action_taken,
                preempt_latency_ms=receipt.preempt_latency_ms,
                arm=arm,
                actual_fk=receipt.actual_fk,
                fresh_frame_id=receipt.fresh_frame_id,
                residual_goal=receipt.residual_goal,
                reason=f"pre_{action_kind}_gate:{receipt.reason}",
                episode_uid=receipt.episode_uid,
                grasp_rev=receipt.grasp_rev,
                anchor_id=receipt.anchor_id,
                goal_rev=receipt.goal_rev,
                obs_step=receipt.obs_step,
                generation=receipt.generation,
            )
        return None

    # -----------------------------------------------------------------------
    # D17 Grasp-Failure Backoff + D20 Joint-Jump Re-Anchor + D14-D16 Glitch
    # -----------------------------------------------------------------------
    def record_grasp_outcome(self, arm: str, *, succeeded: bool) -> Tuple[int, float]:
        """Object-agnostic grasp-failure backoff (mitigates D17 ~40-step forced-failure window).

        Returns `(wait_steps, retract_z_m)` to step past transient grasp-failure windows without
        burning retries in rapid succession.
        """
        with self._lock:
            if succeeded:
                self._grasp_fail_streak_by_arm[arm] = 0
                return 0, 0.0
            streak = self._grasp_fail_streak_by_arm.get(arm, 0) + 1
            self._grasp_fail_streak_by_arm[arm] = streak
            self.telemetry.grasp_backoff_count += 1
            schedule = self.cfg.grasp_fail_backoff_steps
            idx = min(streak - 1, len(schedule) - 1)
            return int(schedule[idx]), float(self.cfg.grasp_fail_retract_z_m)

    def try_smooth_reanchor_on_jump(
        self,
        arm: str,
        *,
        expected_tcp: Sequence[float],
        measured_tcp: Sequence[float],
        ext_force_n: float,
        otg: SmoothHotSwapOTG,
    ) -> bool:
        """Detect contact-free sudden joint/TCP offset (D20) and smoothly re-anchor OTG.

        Distinguishes a contact-free kinematic offset from a hard physical collision so the arm
        recovers cleanly in-flight instead of falsely aborting the entire Cell.
        """
        exp_p = np.asarray(expected_tcp[:3], dtype=np.float64)
        meas_p = np.asarray(measured_tcp[:3], dtype=np.float64)
        if not (np.all(np.isfinite(exp_p)) and np.all(np.isfinite(meas_p))):
            return False
        jump_m = float(np.linalg.norm(meas_p - exp_p))
        if (
            self.cfg.jump_reanchor_min_m <= jump_m <= self.cfg.jump_reanchor_max_m
            and float(ext_force_n) < self.cfg.jump_contact_free_force_n
        ):
            otg.reset(measured_tcp, initial_gripper=otg._last_safe_gripper)
            self.telemetry.reanchor_jump_count += 1
            return True
        return False

    def nearest_spline_index_for_residual_reanchor(
        self,
        arm: str,
        current_q: Sequence[float],
        waypoints_q: Sequence[np.ndarray],
        current_idx: int,
        *,
        lag_changed: bool = False,
        transient_glitch_detected: bool = False,
    ) -> Optional[int]:
        """Short-window residual re-anchoring (D14/D15/D16 + Smith predictor lag changes).

        Returns the nearest forward/nearby waypoint index to resume from cleanly without
        falsely tripping hard-stall aborts during 6–24 step command-drop / takeover windows.
        """
        if not waypoints_q or not (lag_changed or transient_glitch_detected):
            return None
        with self._lock:
            resets = self._transient_resets_by_arm.get(arm, 0)
            if transient_glitch_detected and resets >= self.cfg.transient_glitch_max_resets:
                return None
            if transient_glitch_detected:
                self._transient_resets_by_arm[arm] = resets + 1
        q_now = np.asarray(current_q, dtype=np.float64)
        lo = max(0, int(current_idx) - self.cfg.transient_glitch_window_steps)
        hi = min(len(waypoints_q), int(current_idx) + self.cfg.transient_glitch_window_steps + 1)
        best_i = int(current_idx)
        best_d = float("inf")
        for i in range(lo, hi):
            d = float(np.linalg.norm(np.asarray(waypoints_q[i], dtype=np.float64) - q_now))
            if d < best_d:
                best_d = d
                best_i = i
        return min(len(waypoints_q) - 1, best_i + 1)
