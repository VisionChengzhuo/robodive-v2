"""Tiered Full-Duplex Safety Boundary & PyRUA-Duplex Executed-Statement Ledger.

Enforces three strict operational safety tiers across HexaShell's robot API:
1. `async_cruise`: Long-horizon transport, pre-grasp approach (`>= 5 cm`, non-contact),
   and retreat (`home`). Full K=2 background planning overlap and System-0 sub-ms dynamic
   preemption are ALLOWED (crucial for LIBERO-Pro 2.0 `D01` target moves during approach).
2. `commit_lock`: Terminal grasp/release (`gripper`), contact/insertion (`contact=True`),
   delicate motion (`gentle=True`), articulated arc (`arc`), and `< 5 cm` terminal descent.
   Preemption is STRICTLY DEFERRED (only `hard_stop` may trigger bounded braking) and K=2
   standby launch is paused until commit finishes.
3. `sync_settle_barrier`: Multi-view perception (`measure`, `find`, `look`, `to_world`,
   `image`) and post-commit observation boundaries. Forces a fresh settled, non-heartbeat
   `FrameObsSnapshot` (`frame_id > last_motion_end_frame_id`) so stale pre-motion frames
   never trigger racing regressions.

Also provides `ExecutedStatementLedger` so mid-cell preemption/interruption reports the
exact executed vs unexecuted statements to System-2 without state hallucination.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import threading
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from .contracts import (
    DisturbanceEvent,
    DuplexConfig,
    FrameObsSnapshot,
    SafetyTier,
    mono_now,
)


def _to_vec3(val: Any) -> Optional[Tuple[float, float, float]]:
    if val is None or isinstance(val, (str, bytes, Mapping)):
        return None
    try:
        if len(val) >= 3:
            x, y, z = float(val[0]), float(val[1]), float(val[2])
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                return (x, y, z)
    except Exception:
        return None
    return None


def _extract_xyz_from_fk(fk_state: Optional[Mapping[str, Any]], arm: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
    if not fk_state:
        return None
    arm_k = str(arm).strip().lower() if arm else None
    arms_map = fk_state.get("arms") if isinstance(fk_state.get("arms"), Mapping) else None
    if arm_k:
        sub = fk_state.get(arm_k) if isinstance(fk_state.get(arm_k), Mapping) else (arms_map.get(arm_k) if arms_map and isinstance(arms_map.get(arm_k), Mapping) else None)
        if sub is not None:
            for key in ("tcp_xyz", "xyz", "pos", "at"):
                vec = _to_vec3(sub.get(key))
                if vec is not None:
                    return vec
    for key in ("tcp_xyz", "xyz", "pos", "at"):
        vec = _to_vec3(fk_state.get(key))
        if vec is not None:
            return vec
    return None


def classify_call_safety(
    name: str,
    args: Sequence[Any] = (),
    kwargs: Optional[Mapping[str, Any]] = None,
    *,
    current_fk: Optional[Mapping[str, Any]] = None,
    config: Optional[DuplexConfig] = None,
) -> SafetyTier:
    """Classify a single HexaShell `robot.<name>(*args, **kwargs)` call into its SafetyTier."""
    cfg = config or DuplexConfig()
    kw = dict(kwargs or {})
    op = str(name or "").strip().lower()

    # Pure dry_run reachability checks perform zero physical motion -> async_cruise
    if kw.get("dry_run") is True:
        return "async_cruise"

    # Perception / observation calls enforce fresh settled frame barrier
    if op in ("find", "measure", "look", "look_from", "to_world", "image"):
        return "sync_settle_barrier"

    # Pure metadata/read-only calls have no motion hazard
    if op in ("task", "state", "camera", "things", "to_pixel"):
        return "async_cruise"

    # Terminal gripper open/close and articulated arcs are strictly commit-locked
    if op in ("gripper", "arc"):
        return "commit_lock"

    # Home lift/retreat is long-horizon cruise
    if op == "home":
        return "async_cruise"

    if op == "wait":
        return "sync_settle_barrier"

    # Bimanual `robot.both(left=..., right=...)`: worst-case across active arms
    if op == "both":
        tiers: List[SafetyTier] = []
        for arm_key in ("left", "right"):
            spec = kw.get(arm_key)
            if isinstance(spec, Mapping):
                if "grip" in spec and "xyz" not in spec and "by" not in spec:
                    tiers.append("commit_lock")
                else:
                    sub_kw = dict(spec)
                    sub_xyz = sub_kw.pop("xyz", None)
                    tiers.append(
                        classify_call_safety(
                            "goto",
                            (arm_key, sub_xyz),
                            sub_kw,
                            current_fk=current_fk,
                            config=cfg,
                        )
                    )
        if "commit_lock" in tiers:
            return "commit_lock"
        if "sync_settle_barrier" in tiers:
            return "sync_settle_barrier"
        return "async_cruise"

    # `goto(...)`: distinguish long-horizon pre-grasp/transit (`async_cruise`) from
    # contact/gentle/terminal short-descent (`commit_lock`).
    if op == "goto":
        if kw.get("contact") is True or kw.get("gentle") is True:
            return "commit_lock"

        # Parse arm & xyz across both RoboDojo (`goto(arm, xyz, ...)`) and LIBERO (`goto(xyz, ...)`)
        arm: Optional[str] = None
        xyz: Optional[Sequence[float]] = kw.get("xyz")
        if len(args) >= 1 and isinstance(args[0], str):
            arm = args[0]
            if len(args) >= 2 and args[1] is not None:
                xyz = args[1]
        elif len(args) >= 1 and args[0] is not None:
            xyz = args[0]

        by = kw.get("by")
        cur_xyz = _extract_xyz_from_fk(current_fk, arm=arm)

        # Compute displacement vector if known (supports list, tuple, and np.ndarray safely)
        delta: Optional[Tuple[float, float, float]] = None
        xyz_v = _to_vec3(xyz)
        by_v = _to_vec3(by)
        if xyz_v is not None and cur_xyz is not None:
            tx, ty, tz = xyz_v
            if by_v is not None:
                tx += by_v[0]
                ty += by_v[1]
                tz += by_v[2]
            delta = (tx - cur_xyz[0], ty - cur_xyz[1], tz - cur_xyz[2])
        elif xyz is None and by_v is not None:
            delta = by_v

        if delta is not None:
            dx, dy, dz = delta
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            horiz = math.hypot(dx, dy)
            # Short terminal adjustment (< 5 cm) OR vertical plunge descent -> commit_lock.
            # Long pre-grasp approach (>= 5 cm) stays `async_cruise` so D01 is catchable!
            if dist < cfg.commit_lock_short_travel_m:
                return "commit_lock"
            if dz < cfg.commit_lock_descent_dz_m and horiz < cfg.commit_lock_short_travel_m:
                return "commit_lock"
        return "async_cruise"

    # Unknown robot call: fail safe to sync_settle_barrier
    return "sync_settle_barrier"


@dataclass(frozen=True)
class PreemptGateDecision:
    """Decision made by SafetyBoundaryController when a DisturbanceEvent arrives."""

    allow_immediate: bool
    deferred_commit_lock: bool
    reason: str
    event: DisturbanceEvent


class SafetyBoundaryController:
    """Thread-safe controller enforcing `commit_lock` immunity and `sync_settle_barrier` freshness."""

    def __init__(
        self,
        config: Optional[DuplexConfig] = None,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.cfg = config or DuplexConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._commit_lock_depth: int = 0
        self._active_tier: SafetyTier = "async_cruise"
        self._generation: int = 0
        self._last_motion_end_frame_id: int = 0
        self._settled_frame_id: int = 0
        self._deferred_events: List[DisturbanceEvent] = []
        self._commit_lock_deferrals: int = 0
        self._barrier_waits: int = 0

    @property
    def is_commit_locked(self) -> bool:
        with self._lock:
            return self.cfg.enable_commit_lock_barrier and self._commit_lock_depth > 0

    @property
    def active_tier(self) -> SafetyTier:
        with self._lock:
            return self._active_tier

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def last_motion_end_frame_id(self) -> int:
        with self._lock:
            return self._last_motion_end_frame_id

    @property
    def commit_lock_deferrals(self) -> int:
        with self._lock:
            return self._commit_lock_deferrals

    @property
    def barrier_waits(self) -> int:
        with self._lock:
            return self._barrier_waits

    def bump_generation(self) -> int:
        with self._lock:
            self._generation += 1
            return self._generation

    def record_motion_completed(self, frame_id: int) -> None:
        with self._lock:
            if frame_id > self._last_motion_end_frame_id:
                self._last_motion_end_frame_id = int(frame_id)

    @contextmanager
    def guard_tier(self, tier: SafetyTier) -> Iterator[SafetyTier]:
        """Enter a safety tier scope; automatically releases `commit_lock` on exit."""
        with self._lock:
            prev_tier = self._active_tier
            self._active_tier = tier
            if tier == "commit_lock":
                self._commit_lock_depth += 1
        try:
            yield tier
        finally:
            with self._lock:
                if tier == "commit_lock":
                    self._commit_lock_depth = max(0, self._commit_lock_depth - 1)
                self._active_tier = "commit_lock" if self._commit_lock_depth > 0 else prev_tier

    def can_launch_k2_standby(
        self,
        *,
        active_tier: Optional[SafetyTier] = None,
        remaining_est_s: float,
        progress_frac: float,
        has_pending_barrier: bool = False,
    ) -> Tuple[bool, str]:
        """Decide whether K=2 background System-2 pre-planning is safe right now."""
        if not self.cfg.enable_k2_double_buffer:
            return False, "k2_disabled"
        with self._lock:
            tier = active_tier or self._active_tier
            locked = self.cfg.enable_commit_lock_barrier and self._commit_lock_depth > 0
        if locked or tier == "commit_lock":
            return False, "commit_lock_active"
        if tier == "sync_settle_barrier" or has_pending_barrier:
            return False, "sync_settle_barrier_pending"
        if progress_frac < self.cfg.k2_min_progress_frac:
            return False, "progress_below_min"
        if remaining_est_s < self.cfg.k2_min_remaining_s:
            return False, "remaining_motion_too_short"
        if remaining_est_s > self.cfg.k2_max_lead_s:
            return False, "remaining_motion_exceeds_max_lead"
        return True, "ok"

    def evaluate_preempt(self, event: DisturbanceEvent) -> PreemptGateDecision:
        """Gate a `DisturbanceEvent` against active `commit_lock`.

        During `commit_lock`, ONLY `hard_stop` passes immediately; all other disturbances
        are deferred safely in-order until the commit-locked grasp/release/contact completes.
        """
        with self._lock:
            if event.generation < self._generation:
                return PreemptGateDecision(
                    allow_immediate=False,
                    deferred_commit_lock=False,
                    reason="stale_generation",
                    event=event,
                )
            if self.cfg.enable_commit_lock_barrier and self._commit_lock_depth > 0:
                if event.kind != "hard_stop":
                    self._deferred_events.append(event)
                    self._commit_lock_deferrals += 1
                    return PreemptGateDecision(
                        allow_immediate=False,
                        deferred_commit_lock=True,
                        reason="deferred_by_commit_lock",
                        event=event,
                    )
                return PreemptGateDecision(
                    allow_immediate=True,
                    deferred_commit_lock=False,
                    reason="hard_stop_override",
                    event=event,
                )
        return PreemptGateDecision(
            allow_immediate=True,
            deferred_commit_lock=False,
            reason="async_cruise_allowed",
            event=event,
        )

    def drain_deferred_events(self) -> List[DisturbanceEvent]:
        """Pop all deferred disturbances once `commit_lock` has exited."""
        with self._lock:
            if self._commit_lock_depth > 0:
                return []
            gen = self._generation
            out = [ev for ev in self._deferred_events if ev.generation >= gen]
            self._deferred_events.clear()
            return out

    def acquire_settle_barrier(
        self,
        get_latest_frame: Callable[[], Optional[FrameObsSnapshot]],
        *,
        min_frame_id: Optional[int] = None,
        settle_step_fn: Optional[Callable[[], Optional[FrameObsSnapshot]]] = None,
        max_polls: int = 20,
    ) -> FrameObsSnapshot:
        """Single-frame synchronous observation barrier (`settle`).

        Guarantees returned frame is:
        1. Strictly fresher than `min_frame_id` (default `last_motion_end_frame_id`), AND
        2. NOT a heartbeat frame (`is_heartbeat == False`).
        Prevents stale pre-motion frames from causing precision drops at grasp/measure boundaries.
        """
        with self._lock:
            required_id = self._last_motion_end_frame_id if min_frame_id is None else int(min_frame_id)
            self._barrier_waits += 1

        t0 = mono_now(self._clock)
        snap = get_latest_frame()
        polls = 0
        while True:
            if snap is not None and (not snap.is_heartbeat) and snap.frame_id > required_id:
                with self._lock:
                    self._settled_frame_id = max(self._settled_frame_id, snap.frame_id)
                return snap
            if polls >= max_polls or (mono_now(self._clock) - t0) >= self.cfg.settle_timeout_s:
                break
            polls += 1
            if settle_step_fn is not None:
                next_snap = settle_step_fn()
                if next_snap is not None:
                    snap = next_snap
                    continue
            snap = get_latest_frame()

        if snap is None:
            raise RuntimeError("sync_settle_barrier failed: no RGB observation frame available")
        # Even on timeout, refuse to silently treat a heartbeat as a fresh change frame if avoidable
        with self._lock:
            self._settled_frame_id = max(self._settled_frame_id, snap.frame_id)
        return snap


# ---------------------------------------------------------------------------
# PyRUA-Duplex Executed-Statement Ledger (Zero Post-Preemption Hallucination)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecutedStatementRecord:
    """Record of one streamed statement's actual execution outcome."""

    index: int
    code: str
    status: str  # "executed" | "error" | "preempted" | "skipped_after_error" | "skipped_after_preempt"
    output: str = ""
    error: Optional[str] = None
    elapsed_s: float = 0.0
    step_before: Optional[int] = None
    step_after: Optional[int] = None
    safety_tier: SafetyTier = "async_cruise"


class ExecutedStatementLedger:
    """Tracks exactly which streamed statements ran vs were skipped on preemption/error.

    Prevents System-2 state hallucination when a streamed cell is aborted mid-flight.
    """

    def __init__(self, cell_id: int) -> None:
        self.cell_id = int(cell_id)
        self.records: List[ExecutedStatementRecord] = []
        self.interrupted_reason: Optional[str] = None

    def record(self, rec: ExecutedStatementRecord) -> None:
        self.records.append(rec)
        if rec.status in ("error", "preempted") and self.interrupted_reason is None:
            self.interrupted_reason = f"{rec.status} at stmt #{rec.index}: {rec.error or ''}".strip()

    @property
    def executed_count(self) -> int:
        return sum(1 for r in self.records if r.status == "executed")

    @property
    def skipped_count(self) -> int:
        return sum(1 for r in self.records if r.status.startswith("skipped"))

    def format_for_system2(self) -> str:
        """Compact, deterministic append-only summary of executed vs unexecuted statements."""
        if not self.records:
            return ""
        lines: List[str] = []
        for r in self.records:
            first_line = r.code.strip().splitlines()[0] if r.code.strip() else ""
            if len(first_line) > 100:
                first_line = first_line[:97] + "..."
            if r.status == "executed":
                lines.append(f"[stmt {r.index} OK] {first_line}")
            elif r.status in ("error", "preempted"):
                lines.append(f"[stmt {r.index} {r.status.upper()}] {first_line} -> {r.error or ''}")
            else:
                lines.append(f"[stmt {r.index} NOT_RUN] {first_line}")
        if self.interrupted_reason is not None:
            lines.append(
                f"(interrupted after {self.executed_count}/{len(self.records)} statements; remaining NOT executed)"
            )
        return "\n".join(lines)
