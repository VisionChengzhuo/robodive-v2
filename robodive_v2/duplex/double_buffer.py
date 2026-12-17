"""`K=2` Cell Rolling Double-Buffer Scheduler (Motion-Hidden Cloud Thinking + Commit-Time Validation).

Core speed engine of RoboDive v2 (aligned with `@scout` Wave-0 brief #15 & `#8/#11/#12/#13`):
- Launches `Cell[0]` immediately (zero cold-start fill penalty).
- While `Cell[t]` executes an `async_cruise` long-horizon motion segment, asynchronously
  runs next-turn System-2 planning (`GPT-6.2-Astra xhigh`) against an **immutable append-only
  snapshot** of the conversation + predicted terminal FK state (protecting prefix KV-cache and
  never polluting live conversation history if discarded!).
- Validates candidate `Cell[t+1]` via `sys0.dry_run_cell(...)` (pure URDF + RGB/FK geometry)
  BEFORE `Cell[t]` finishes, feeding structured rejection back for rewrite if needed.
- At `Cell[t]` end, performs Commit-Time Validation (generation match, cell success, no
  LIBERO-Pro 2.0 dynamic instruction change, FK pose match within tolerance, and pure-RGB 3D
  tracked object evidence match). Swaps in `0 ms` if valid; otherwise invalidates cleanly and
  triggers fresh-frame replanning.
- Integrates asymmetric System-1 JEV verdicts (silent_finish turn skipping + constrained recheck,
  strictly ZERO hard veto on active motion).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
import math
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import (
    DryRunReport,
    DuplexConfig,
    JevVerdict,
    Sys0MotionProtocol,
    mono_now,
    validate_provenance,
)
from .latency_tracker import LatencyBreakdownTracker
from .safety_boundary import SafetyBoundaryController
from .stream_ast import code_has_irreversible_release, code_is_read_only_observation
from .streaming_gateway import StreamingReply

# Background planner callable:
#   planner_fn(messages_snapshot, predicted_start_fk, dry_run_feedback, cancel_event) -> (code, reply, parsed_ops)
StandbyPlannerFn = Callable[
    [List[Dict[str, Any]], Mapping[str, Any], Optional[str], threading.Event],
    Tuple[str, StreamingReply, List[Dict[str, Any]]],
]


@dataclass(frozen=True)
class StandbyCandidate:
    """Pre-planned and dry-run verified `Cell[t+1]` awaiting zero-wait swap."""

    generation: int
    code: str
    reply: StreamingReply
    dry_run: DryRunReport
    plan_started_mono: float
    plan_ready_mono: float
    predicted_start_fk: Mapping[str, Any]
    tracked_3d_snapshot: Mapping[str, Tuple[float, float, float]] = field(default_factory=dict)
    rewrites_used: int = 0


@dataclass(frozen=True)
class SwapDecision:
    """Result of validating and swapping `Cell[t+1]` at `Cell[t]` boundary."""

    accepted: bool
    reason: str
    candidate: Optional[StandbyCandidate] = None
    tail_wait_s: float = 0.0
    overlap_saved_s: float = 0.0


@dataclass(frozen=True)
class JevDecision:
    """Asymmetric System-1 verdict interpretation (NEVER hard-vetoes active motion)."""

    action: str  # "silent_finish" | "continue" | "constrained_recheck" | "loop_blocked" | "ignored_stale"
    reason: str
    candidates: Tuple[str, ...] = ()


def _extract_pos_rot(fk: Mapping[str, Any]) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]:
    pos = None
    rot = None
    for k in ("tcp_xyz", "xyz", "pos", "at"):
        v = fk.get(k)
        if isinstance(v, (list, tuple)) and len(v) >= 3:
            pos = (float(v[0]), float(v[1]), float(v[2]))
            break
    for k in ("angles", "rpy_deg", "euler_deg"):
        v = fk.get(k)
        if isinstance(v, (list, tuple)) and len(v) >= 3:
            rot = (float(v[0]), float(v[1]), float(v[2]))
            break
    return pos, rot


def _fk_within_tolerance(
    predicted_fk: Mapping[str, Any],
    actual_fk: Mapping[str, Any],
    *,
    pos_tol_m: float,
    rot_tol_deg: float,
) -> Tuple[bool, str]:
    p_pred, r_pred = _extract_pos_rot(predicted_fk)
    p_act, r_act = _extract_pos_rot(actual_fk)
    if p_pred is not None and p_act is not None:
        dist = math.sqrt(
            (p_pred[0] - p_act[0]) ** 2
            + (p_pred[1] - p_act[1]) ** 2
            + (p_pred[2] - p_act[2]) ** 2
        )
        if dist > pos_tol_m:
            return False, f"fk_pos_drift_{dist:.4f}m_gt_{pos_tol_m:.3f}m"
    if r_pred is not None and r_act is not None:
        max_ang = max(abs(a - b) for a, b in zip(r_pred, r_act))
        if max_ang > rot_tol_deg:
            return False, f"fk_rot_drift_{max_ang:.1f}deg_gt_{rot_tol_deg:.1f}deg"
    return True, "ok"


def _evidence_3d_within_tolerance(
    before_3d: Mapping[str, Tuple[float, float, float]],
    after_3d: Mapping[str, Tuple[float, float, float]],
    *,
    drift_tol_m: float = 0.04,
) -> Tuple[bool, str]:
    """Commit-Time 3D Evidence check: ensure no tracked object moved significantly."""
    for name, p0 in before_3d.items():
        if name in after_3d:
            p1 = after_3d[name]
            dist = math.sqrt((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 + (p0[2] - p1[2]) ** 2)
            if dist > drift_tol_m:
                return False, f"object_3d_drift:{name}:{dist:.4f}m"
    return True, "ok"


class DoubleBufferCoordinator:
    """`K=2` Cell Rolling Double-Buffer Coordinator with pure-RGB dry_run & honest clock billing."""

    def __init__(
        self,
        config: DuplexConfig,
        safety: SafetyBoundaryController,
        tracker: LatencyBreakdownTracker,
        *,
        sys0: Optional[Sys0MotionProtocol] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.cfg = config
        self.safety = safety
        self.tracker = tracker
        self.sys0 = sys0
        self._clock = clock

        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="robodive-k2")
        self._inflight_future: Optional[Future[Optional[StandbyCandidate]]] = None
        self._inflight_cancel: Optional[threading.Event] = None
        self._inflight_started_mono: float = 0.0
        self._inflight_generation: int = -1
        self._standby: Optional[StandbyCandidate] = None
        self._consumed_standby_keys: set[Tuple[int, float]] = set()

    def close(self) -> None:
        self.invalidate_standby("coordinator_closed")
        self._executor.shutdown(wait=False)

    @property
    def has_standby_or_inflight(self) -> bool:
        with self._lock:
            return self._standby is not None or (
                self._inflight_future is not None and not self._inflight_future.done()
            )

    def spawn_standby(
        self,
        *,
        planner_fn: StandbyPlannerFn,
        messages_snapshot: Sequence[Mapping[str, Any]],
        predicted_start_fk: Mapping[str, Any],
        rgb_scene_geom: Optional[Mapping[str, Any]] = None,
        tracked_3d_snapshot: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        remaining_est_s: float,
        progress_frac: float,
        has_pending_barrier: bool = False,
    ) -> Tuple[bool, str]:
        """Launch asynchronous `Cell[t+1]` planning + System-0 `dry_run` during `async_cruise`."""
        allowed, reason = self.safety.can_launch_k2_standby(
            remaining_est_s=remaining_est_s,
            progress_frac=progress_frac,
            has_pending_barrier=has_pending_barrier,
        )
        if not allowed:
            return False, reason

        scene_geom = dict(rgb_scene_geom or {"provenance": "pure_rgb_fk"})
        if "provenance" in scene_geom:
            validate_provenance(str(scene_geom["provenance"]))

        with self._lock:
            if self._standby is not None:
                return False, "standby_already_ready"
            if self._inflight_future is not None and not self._inflight_future.done():
                return False, "standby_already_inflight"
            target_gen = self.safety.generation
            cancel_ev = threading.Event()
            t_start = mono_now(self._clock)
            self._inflight_cancel = cancel_ev
            self._inflight_started_mono = t_start
            self._inflight_generation = target_gen
            self.tracker.record_k2_launch()

        # Deep-copy snapshot so live Conversation remains 100% untouched & append-only!
        frozen_msgs = copy.deepcopy(list(messages_snapshot))
        frozen_fk = copy.deepcopy(dict(predicted_start_fk))
        frozen_3d = dict(tracked_3d_snapshot or {})

        def _worker() -> Optional[StandbyCandidate]:
            feedback: Optional[str] = None
            max_tries = 1 + max(0, int(self.cfg.k2_max_dry_run_rewrites))
            for attempt in range(max_tries):
                if cancel_ev.is_set() or self.safety.generation != target_gen:
                    return None
                code, reply, parsed_ops = planner_fn(frozen_msgs, frozen_fk, feedback, cancel_ev)
                if cancel_ev.is_set() or reply.cancelled or self.safety.generation != target_gen:
                    return None
                if not reply.calls and not (code or "").strip():
                    return None
                if (code or "").strip() and code_is_read_only_observation(code):
                    # Reject pure read-only/look-only K=2 standby cells (zero physical motion!)
                    # so we never burn a turn on redundant `print(state); look()` instead of fresh Astra.
                    return None
                if (code or "").strip() and code_has_irreversible_release(code):
                    # Never commit a speculative K=2 standby containing an irreversible gripper release;
                    # System-2 must inspect a fresh visual frame before opening/releasing.
                    return None

                if self.sys0 is not None:
                    dry = self.sys0.dry_run_cell(parsed_ops, frozen_fk, scene_geom)
                else:
                    dry = DryRunReport(
                        ok=True,
                        est_duration_s=0.0,
                        predicted_end_fk=frozen_fk,
                        provenance="pure_rgb_fk",
                    )

                if dry.ok:
                    ready_mono = mono_now(self._clock)
                    cand = StandbyCandidate(
                        generation=target_gen,
                        code=code,
                        reply=reply,
                        dry_run=dry,
                        plan_started_mono=t_start,
                        plan_ready_mono=ready_mono,
                        predicted_start_fk=frozen_fk,
                        tracked_3d_snapshot=frozen_3d,
                        rewrites_used=attempt,
                    )
                    with self._lock:
                        if cancel_ev.is_set() or self.safety.generation != target_gen:
                            return None
                        # Only publish to `_standby` if `await_and_validate_swap` has NOT already
                        # claimed this future (prevents double-swap of the same candidate!).
                        if self._inflight_cancel is cancel_ev:
                            self._standby = cand
                    return cand

                # Dry-run rejected candidate BEFORE execution: feed back for rewrite while arm moves!
                self.tracker.record_k2_dry_run_reject()
                feedback = (
                    f"Pre-execution dry_run rejected op #{dry.failed_op_idx}: "
                    f"[{dry.reason_code}] {dry.reason}. Revise before execution."
                )
            return None

        fut = self._executor.submit(_worker)
        with self._lock:
            self._inflight_future = fut
        return True, "launched"

    def invalidate_standby(self, reason: str) -> None:
        """Immediately cancel in-flight standby stream (`<1 ms`), discard slot, bump generation."""
        self.safety.bump_generation()
        now = mono_now(self._clock)
        with self._lock:
            had_work = False
            started = self._inflight_started_mono
            if self._inflight_cancel is not None:
                self._inflight_cancel.set()
            if self._standby is not None:
                had_work = True
                self.tracker.record_background_cloud_span(
                    self._standby.plan_started_mono,
                    self._standby.plan_ready_mono,
                    committed=False,
                )
                self._standby = None
            elif self._inflight_future is not None:
                had_work = True
                if started > 0.0:
                    self.tracker.record_background_cloud_span(started, now, committed=False)
            self._inflight_future = None
            self._inflight_cancel = None
            self._inflight_started_mono = 0.0
            if had_work:
                self.tracker.record_k2_discard()

    def await_and_validate_swap(
        self,
        actual_fk: Mapping[str, Any],
        *,
        cell_ok: bool,
        instruction_changed: bool = False,
        tracked_3d_now: Optional[Mapping[str, Tuple[float, float, float]]] = None,
        has_disturbance: bool = False,
        has_settle_barrier: bool = False,
        timeout_s: float = 120.0,
    ) -> SwapDecision:
        """Validate standby `Cell[t+1]` at `Cell[t]` completion, billing any unhidden wait tail."""
        # Fast-fail invalidation before waiting on any in-flight future!
        if not cell_ok:
            self.invalidate_standby("active_cell_failed")
            return SwapDecision(accepted=False, reason="active_cell_failed")
        if instruction_changed:
            self.invalidate_standby("dynamic_instruction_changed")
            return SwapDecision(accepted=False, reason="dynamic_instruction_changed")
        if has_disturbance:
            self.invalidate_standby("disturbance_occurred")
            return SwapDecision(accepted=False, reason="disturbance_occurred")
        if has_settle_barrier:
            self.invalidate_standby("sync_settle_barrier_required")
            return SwapDecision(accepted=False, reason="sync_settle_barrier_required")

        with self._lock:
            cand = self._standby
            fut = self._inflight_future
            self._standby = None
            self._inflight_future = None
            self._inflight_cancel = None

        tail_wait_s = 0.0
        if cand is None and fut is not None:
            if fut.done():
                cand = fut.result()
            else:
                # Motion has ended and action queue is empty -> 100% honest cloud_wait billing!
                t_w0 = mono_now(self._clock)
                with self.tracker.span("cloud_wait"):
                    cand = fut.result(timeout=timeout_s)
                tail_wait_s = max(0.0, mono_now(self._clock) - t_w0)
            if cand is not None:
                with self._lock:
                    if self._standby is cand:
                        self._standby = None

        if cand is None:
            return SwapDecision(accepted=False, reason="no_standby_candidate", tail_wait_s=tail_wait_s)

        cand_key = (int(cand.generation), float(cand.plan_started_mono))
        with self._lock:
            if cand_key in self._consumed_standby_keys:
                return SwapDecision(accepted=False, reason="standby_already_consumed", tail_wait_s=tail_wait_s)
            self._consumed_standby_keys.add(cand_key)

        if cand.generation != self.safety.generation:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            return SwapDecision(accepted=False, reason="stale_generation", tail_wait_s=tail_wait_s)

        if not cand.dry_run.ok:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            return SwapDecision(accepted=False, reason="dry_run_not_ok", tail_wait_s=tail_wait_s)

        if (cand.code or "").strip() and code_has_irreversible_release(cand.code):
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            return SwapDecision(
                accepted=False, reason="k2_irreversible_release_blocked", tail_wait_s=tail_wait_s
            )

        fk_ok, fk_reason = _fk_within_tolerance(
            cand.predicted_start_fk,
            actual_fk,
            pos_tol_m=self.cfg.k2_fk_pos_tol_m,
            rot_tol_deg=self.cfg.k2_fk_rot_tol_deg,
        )
        if not fk_ok:
            self.tracker.record_background_cloud_span(
                cand.plan_started_mono, cand.plan_ready_mono, committed=False
            )
            self.tracker.record_k2_discard()
            self.safety.bump_generation()
            return SwapDecision(accepted=False, reason=fk_reason, tail_wait_s=tail_wait_s)

        if tracked_3d_now and cand.tracked_3d_snapshot:
            ev_ok, ev_reason = _evidence_3d_within_tolerance(cand.tracked_3d_snapshot, tracked_3d_now)
            if not ev_ok:
                self.tracker.record_background_cloud_span(
                    cand.plan_started_mono, cand.plan_ready_mono, committed=False
                )
                self.tracker.record_k2_discard()
                self.safety.bump_generation()
                return SwapDecision(accepted=False, reason=ev_reason, tail_wait_s=tail_wait_s)

        # Accepted! Credit exact physical motion overlap transparently.
        overlap_s = self.tracker.record_background_cloud_span(
            cand.plan_started_mono, cand.plan_ready_mono, committed=True
        )
        if tail_wait_s <= 1e-4:
            self.tracker.record_k2_zero_wait_swap()
        return SwapDecision(
            accepted=True,
            reason="committed",
            candidate=cand,
            tail_wait_s=tail_wait_s,
            overlap_saved_s=overlap_s,
        )

    def evaluate_jev_verdict(
        self,
        verdict: JevVerdict,
        *,
        min_frame_id: int = 0,
    ) -> JevDecision:
        """Interpret System-1 JEV verdict under strict asymmetric authority (ZERO hard veto)."""
        if verdict.is_stale(current_generation=self.safety.generation, min_frame_id=min_frame_id):
            return JevDecision(action="ignored_stale", reason="stale_generation_or_frame")

        if verdict.status == "loop_blocked" or verdict.directive == "loop_blocked":
            return JevDecision(action="loop_blocked", reason=verdict.reason or "zero_progress_loop")

        if (
            verdict.status == "pass"
            and (verdict.silent_finish or verdict.directive == "silent_finish")
            and verdict.confidence >= self.cfg.jev_pass_confidence_threshold
        ):
            self.tracker.record_jev_turn_saved()
            return JevDecision(action="silent_finish", reason=verdict.reason or "high_conf_subgoal_pass")

        # Non-pass / abstained / timeout / diverge / invalid NEVER hard-vetoes motion!
        if verdict.directive == "constrained_recheck" and verdict.restricted_recheck_candidates:
            self.tracker.record_jev_constrained_recheck()
            return JevDecision(
                action="constrained_recheck",
                reason=f"asymmetric_recheck:{verdict.status}",
                candidates=verdict.restricted_recheck_candidates,
            )

        return JevDecision(action="continue", reason=f"non_veto_{verdict.status}")
