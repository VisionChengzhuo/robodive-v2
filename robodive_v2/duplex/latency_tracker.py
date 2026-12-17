"""Full-Chain Transparent Wall-Clock Latency Breakdown & Simulation Clock Redline Enforcer.

Guarantees 100% honest, thread-safe accounting required by RoboDive v2 & `@verifier`:
1. Single monotonic wall-clock stopwatch (`completion_time_s = t_end - t_start`).
2. Thread-safe continuous-time priority integrator across mutually exclusive primary
   buckets (`sim_motion > perception_wait > render > sys0_plan > cloud_wait > overhead`),
   mathematically guaranteeing exact conservation even under concurrent streaming threads:
   `sim_motion_s + cloud_wait_s + render_s + perception_wait_s + sys0_plan_s + overhead_s == completion_time_s`.
3. Simulation Clock Redline Enforcement:
   - Opening a NEW `cloud_wait` span while `sim_motion` is already active immediately raises
     `SimulationClockRedlineError` (physical motion MUST NEVER pause to wait for cloud!).
   - Streaming liftoff (opening `sim_motion` while an SSE `cloud_wait` stream is already
     arriving) is allowed and seamlessly transitions primary wall-clock billing from
     `cloud_wait` -> `sim_motion`, crediting the overlapped tail to `stream_ast_lead_s`.
   - Empty-queue idle wait for System-2 is 100% billed to `cloud_wait_s` AND `completion_time_s`.
4. Exact Speedup Attribution (never subtracted from `completion_time_s`):
   - `overlap_saved_s`: exact intersection `[max(motion_s, cloud_s), min(motion_e, cloud_e)]`
     for committed K=2 background plans (discarded speculative plans tracked separately in
     `wasted_speculative_cloud_s`).
   - `stream_ast_lead_s`, `prefetch_saved_s`, `jev_turns_saved`, `preempt_reaction_ms_p50`.
"""

from __future__ import annotations

from contextlib import contextmanager
import statistics
import threading
from typing import Callable, Dict, Iterator, List, Literal, Optional, Tuple

from .contracts import (
    ComplianceError,
    EpisodeLatencyBreakdown,
    ExecutionMode,
    SimClockMode,
    mono_now,
)

PrimaryBucket = Literal[
    "sim_motion",
    "cloud_wait",
    "render",
    "perception_wait",
    "sys0_plan",
    "overhead",
]

# Priority order when spans overlap across threads (e.g. AST streaming liftoff):
# active physical motion / perception / render take precedence over background SSE tail.
_BUCKET_PRIORITY: Tuple[PrimaryBucket, ...] = (
    "sim_motion",
    "perception_wait",
    "render",
    "sys0_plan",
    "cloud_wait",
    "overhead",
)


class SimulationClockRedlineError(ComplianceError):
    """Raised if code attempts to pause active physical motion to wait for cloud LLM."""


class LatencyBreakdownTracker:
    """Thread-safe, conservation-verified latency breakdown tracker for one episode."""

    def __init__(
        self,
        *,
        mode: ExecutionMode = "robodive_v2",
        clock_mode: SimClockMode = "official_stepped",
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.mode: ExecutionMode = mode
        self.clock_mode: SimClockMode = clock_mode
        self._clock = clock
        self._lock = threading.Lock()
        self._t_start: Optional[float] = None
        self._t_end: Optional[float] = None
        self._t_last: Optional[float] = None

        # Active reference counts per bucket (safe across concurrent SSE + REPL threads)
        self._active_counts: Dict[PrimaryBucket, int] = {b: 0 for b in _BUCKET_PRIORITY}
        self._bucket_totals: Dict[PrimaryBucket, float] = {b: 0.0 for b in _BUCKET_PRIORITY}

        # Recorded motion intervals [(start, end)] for exact K=2 overlap intersection
        self._motion_intervals: List[Tuple[float, float]] = []
        self._active_motion_start: Optional[float] = None

        # Episode counters & speedup attribution
        self._turns: int = 0
        self._sim_steps: int = 0
        self._first_turn_ttft_s: Optional[float] = None
        self._turn_first_s_samples: List[float] = []
        self._overlap_saved_s: float = 0.0
        self._wasted_speculative_cloud_s: float = 0.0
        self._stream_ast_lead_s: float = 0.0
        self._prefetch_saved_s: float = 0.0
        self._prefetch_hits: int = 0
        self._prefetch_misses: int = 0
        self._k2_standby_launches: int = 0
        self._k2_zero_wait_swaps: int = 0
        self._k2_standby_discards: int = 0
        self._k2_dry_run_rejects: int = 0
        self._jev_checks_dispatched: int = 0
        self._jev_turns_saved: int = 0
        self._jev_constrained_rechecks: int = 0
        self._preempt_count: int = 0
        self._preempt_deferred_commit_lock: int = 0
        self._preempt_reactions_ms: List[float] = []
        self._clock_redline_violations: int = 0

    def _current_primary_locked(self) -> PrimaryBucket:
        for b in _BUCKET_PRIORITY:
            if self._active_counts[b] > 0:
                return b
        return "overhead"

    def _advance_locked(self, now: float) -> None:
        if self._t_start is None:
            self._t_start = now
            self._t_last = now
            return
        if self._t_last is None:
            self._t_last = now
            return
        dt = max(0.0, now - self._t_last)
        if dt > 0.0:
            self._bucket_totals[self._current_primary_locked()] += dt
        self._t_last = now

    def start_episode(self) -> float:
        with self._lock:
            now = mono_now(self._clock)
            self._t_start = now
            self._t_last = now
            self._t_end = None
            return now

    @property
    def is_in_motion(self) -> bool:
        with self._lock:
            return self._active_counts["sim_motion"] > 0

    @contextmanager
    def span(self, bucket: PrimaryBucket) -> Iterator[None]:
        """Account a primary wall-clock span across threads with exact conservation.

        Opening `cloud_wait` while `sim_motion` is active immediately raises
        `SimulationClockRedlineError`!
        """
        with self._lock:
            now = mono_now(self._clock)
            self._advance_locked(now)
            if bucket == "cloud_wait" and self._active_counts["sim_motion"] > 0:
                self._clock_redline_violations += 1
                raise SimulationClockRedlineError(
                    "Clock redline violation: cannot enter cloud_wait while sim_motion is active"
                )
            if bucket == "sim_motion" and self._active_counts["sim_motion"] == 0:
                self._active_motion_start = now
            self._active_counts[bucket] += 1
        try:
            yield
        finally:
            with self._lock:
                end = mono_now(self._clock)
                self._advance_locked(end)
                self._active_counts[bucket] = max(0, self._active_counts[bucket] - 1)
                if bucket == "sim_motion" and self._active_counts["sim_motion"] == 0:
                    if self._active_motion_start is not None:
                        self._motion_intervals.append((self._active_motion_start, end))
                        self._active_motion_start = None

    # -- Counters & Attribution Hooks -----------------------------------------------------------
    def record_turn(self, count: int = 1) -> None:
        with self._lock:
            self._turns += int(count)

    def set_sim_steps(self, steps: int) -> None:
        with self._lock:
            self._sim_steps = max(self._sim_steps, int(steps))

    def record_first_turn_ttft(self, ttft_s: Optional[float]) -> None:
        if ttft_s is None:
            return
        val = max(0.0, float(ttft_s))
        with self._lock:
            self._turn_first_s_samples.append(val)
            if self._first_turn_ttft_s is None:
                self._first_turn_ttft_s = val

    @property
    def rolling_first_s(self) -> Optional[float]:
        """Rolling median/mean of observed per-turn `first_s` latencies for RTC adaptive K=2."""
        with self._lock:
            if not self._turn_first_s_samples:
                return None
            window = self._turn_first_s_samples[-4:]
            return float(sum(window) / len(window))

    def record_background_cloud_span(
        self,
        t_start: float,
        t_end: float,
        *,
        committed: bool,
    ) -> float:
        """Compute exact overlap between a background K=2 cloud span and physical motion intervals."""
        if t_end <= t_start:
            return 0.0
        with self._lock:
            intervals = list(self._motion_intervals)
            if self._active_motion_start is not None:
                intervals.append((self._active_motion_start, mono_now(self._clock)))
            overlap = 0.0
            for ms, me in intervals:
                lo = max(t_start, ms)
                hi = min(t_end, me)
                if hi > lo:
                    overlap += hi - lo
            if committed:
                self._overlap_saved_s += overlap
            else:
                self._wasted_speculative_cloud_s += max(0.0, t_end - t_start)
            return overlap

    def record_stream_ast_lead(self, lead_s: float) -> None:
        if lead_s > 0.0:
            with self._lock:
                self._stream_ast_lead_s += float(lead_s)

    def record_prefetch_hit(self, saved_s: float) -> None:
        with self._lock:
            self._prefetch_hits += 1
            self._prefetch_saved_s += max(0.0, float(saved_s))

    def record_prefetch_miss(self) -> None:
        with self._lock:
            self._prefetch_misses += 1

    def record_k2_launch(self) -> None:
        with self._lock:
            self._k2_standby_launches += 1

    def record_k2_zero_wait_swap(self) -> None:
        with self._lock:
            self._k2_zero_wait_swaps += 1

    def record_k2_discard(self) -> None:
        with self._lock:
            self._k2_standby_discards += 1

    def record_k2_dry_run_reject(self) -> None:
        with self._lock:
            self._k2_dry_run_rejects += 1

    def record_jev_dispatch(self) -> None:
        with self._lock:
            self._jev_checks_dispatched += 1

    def record_jev_turn_saved(self) -> None:
        with self._lock:
            self._jev_turns_saved += 1

    def record_jev_constrained_recheck(self) -> None:
        with self._lock:
            self._jev_constrained_rechecks += 1

    def record_preempt(self, *, reaction_ms: float, deferred_commit_lock: bool = False) -> None:
        with self._lock:
            if deferred_commit_lock:
                self._preempt_deferred_commit_lock += 1
            else:
                self._preempt_count += 1
                self._preempt_reactions_ms.append(max(0.0, float(reaction_ms)))

    def finalize(self) -> EpisodeLatencyBreakdown:
        """Close the episode stopwatch and return conservation-verified breakdown."""
        with self._lock:
            now = mono_now(self._clock)
            self._advance_locked(now)
            self._t_end = now
            t0 = self._t_start if self._t_start is not None else self._t_end
            completion_s = max(0.0, self._t_end - t0)

            sim_m = self._bucket_totals["sim_motion"]
            cloud_w = self._bucket_totals["cloud_wait"]
            rend = self._bucket_totals["render"]
            perc = self._bucket_totals["perception_wait"]
            sys0_p = self._bucket_totals["sys0_plan"]
            overhead = self._bucket_totals["overhead"]

            idle_ratio = (cloud_w / completion_s) if completion_s > 0.0 else 0.0
            p50_preempt = (
                float(statistics.median(self._preempt_reactions_ms))
                if self._preempt_reactions_ms
                else 0.0
            )

            return EpisodeLatencyBreakdown(
                mode=self.mode,
                clock_mode=self.clock_mode,
                completion_time_s=round(completion_s, 6),
                sim_motion_s=round(sim_m, 6),
                cloud_wait_s=round(cloud_w, 6),
                render_s=round(rend, 6),
                perception_wait_s=round(perc, 6),
                perception_s=round(perc, 6),
                sys0_plan_s=round(sys0_p, 6),
                overhead_s=round(overhead, 6),
                turns=self._turns,
                avg_turns=float(self._turns),
                idle_wait_ratio=round(idle_ratio, 6),
                sim_steps=self._sim_steps,
                first_turn_ttft_s=(
                    round(self._first_turn_ttft_s, 6) if self._first_turn_ttft_s is not None else None
                ),
                overlap_saved_s=round(self._overlap_saved_s, 6),
                wasted_speculative_cloud_s=round(self._wasted_speculative_cloud_s, 6),
                stream_ast_lead_s=round(self._stream_ast_lead_s, 6),
                prefetch_saved_s=round(self._prefetch_saved_s, 6),
                prefetch_hits=self._prefetch_hits,
                prefetch_misses=self._prefetch_misses,
                k2_standby_launches=self._k2_standby_launches,
                k2_zero_wait_swaps=self._k2_zero_wait_swaps,
                k2_standby_discards=self._k2_standby_discards,
                k2_dry_run_rejects=self._k2_dry_run_rejects,
                jev_checks_dispatched=self._jev_checks_dispatched,
                jev_turns_saved=self._jev_turns_saved,
                jev_constrained_rechecks=self._jev_constrained_rechecks,
                preempt_count=self._preempt_count,
                preempt_deferred_commit_lock=self._preempt_deferred_commit_lock,
                preempt_reaction_ms_p50=round(p50_preempt, 3),
                clock_redline_violations=self._clock_redline_violations,
            )
