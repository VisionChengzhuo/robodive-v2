"""General, State-Driven Adaptive Reasoning Effort Router (`rev 436` compliant).

Strict compliance invariants:
1. Downward-only routing under the pinned `GPT-6.2-Astra` ceiling (`base_effort`, e.g.
   `high` for single-arm or `xhigh` for dual-arm). NEVER routes upward above `base_effort`.
2. 100% general runtime-state routing: uses ONLY task/object/benchmark-agnostic execution
   signals (turn index, error/block/empty-grasp/NO-EFFECT/disturbance/visual-anomaly/
   contact-zoom/unlocalized-stdout recovery, measured target count, budget urgency,
   early-exit verification, and K=2 speculative standby flag). ZERO task, object, or
   benchmark hardcoding.
3. Seamless full-effort fallback on any uncertainty, error, disturbance, unlocalized target,
   or periodic sanity check. `sync_baseline` is strictly locked to `mode="fixed"`.
4. 100% transparent accounting of `effort_call_counts`, `effort_ratios`, and per-effort
   mean cloud latencies for `result.json` and `events.jsonl`.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Dict, Literal, Optional

EffortLevel = Literal["low", "medium", "high", "xhigh"]
EffortRoutingMode = Literal["fixed", "adaptive_safe", "adaptive_fast"]

_EFFORT_RANK: Dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "xhigh": 3,
}
_RANK_TO_EFFORT: Dict[int, EffortLevel] = {v: k for k, v in _EFFORT_RANK.items()}  # type: ignore[misc]


def normalize_effort(effort: Optional[str], *, default: EffortLevel = "high") -> EffortLevel:
    key = str(effort or default).strip().lower()
    if key in _EFFORT_RANK:
        return key  # type: ignore[return-value]
    return default


def clamp_effort_downward(requested: str, *, ceiling: str) -> EffortLevel:
    """Clamp `requested` strictly at or below `ceiling` (NEVER routes upward!)."""
    req_norm = normalize_effort(requested)
    ceil_norm = normalize_effort(ceiling)
    r_rank = min(_EFFORT_RANK[req_norm], _EFFORT_RANK[ceil_norm])
    return _RANK_TO_EFFORT[r_rank]


@dataclass(frozen=True)
class EffortRoutingContext:
    """100% task/object/benchmark-agnostic runtime state snapshot for per-turn effort selection."""

    turn_index: int  # 0-based (0 = Turn 1 initial scene exploration)
    is_k2_standby: bool = False
    prev_had_error: bool = False
    prev_motion_not_clean: bool = False
    prev_grasp_empty: bool = False
    prev_disturbance: bool = False
    prev_instruction_changed: bool = False
    prev_had_contact_zoom: bool = False
    prev_had_unlocalized_or_rough: bool = False
    measured_thing_count: int = 0
    holding_now: bool = False
    low_budget_urgency: bool = False
    verify_finish_escalation: bool = False


@dataclass(frozen=True)
class EffortDecision:
    """Selected reasoning effort and human-readable routing reason."""

    effort: EffortLevel
    reason: str
    escalated: bool = False


class AdaptiveEffortRouter:
    """Thread-safe downward-only reasoning effort router with full telemetry accounting."""

    def __init__(
        self,
        *,
        mode: EffortRoutingMode = "fixed",
        base_effort: str = "high",
        periodic_full_check_interval: int = 4,
    ) -> None:
        clean_mode = str(mode or "fixed").strip().lower()
        if clean_mode not in ("fixed", "adaptive_safe", "adaptive_fast"):
            raise ValueError(f"Unknown effort_routing_mode={mode!r}")
        self.mode: EffortRoutingMode = clean_mode  # type: ignore[assignment]
        self.base_effort: EffortLevel = normalize_effort(base_effort)
        self.periodic_full_check_interval: int = max(2, int(periodic_full_check_interval))

        self._lock = threading.Lock()
        self._consecutive_downshifted: int = 0
        self._call_counts: Dict[str, int] = {"low": 0, "medium": 0, "high": 0, "xhigh": 0}
        self._k2_call_counts: Dict[str, int] = {"low": 0, "medium": 0, "high": 0, "xhigh": 0}
        self._latency_sum_s: Dict[str, float] = {"low": 0.0, "medium": 0.0, "high": 0.0, "xhigh": 0.0}
        self._latency_counts: Dict[str, int] = {"low": 0, "medium": 0, "high": 0, "xhigh": 0}
        self._escalations: int = 0
        self._verify_finish_intercepts: int = 0

    def reset_episode(self) -> None:
        with self._lock:
            self._consecutive_downshifted = 0
            for k in self._call_counts:
                self._call_counts[k] = 0
                self._k2_call_counts[k] = 0
                self._latency_sum_s[k] = 0.0
                self._latency_counts[k] = 0
            self._escalations = 0
            self._verify_finish_intercepts = 0

    def select_effort(self, ctx: EffortRoutingContext) -> EffortDecision:
        """Choose reasoning effort strictly at or below `self.base_effort`."""
        if self.mode == "fixed":
            return EffortDecision(effort=self.base_effort, reason="fixed_mode", escalated=False)

        # K=2 background speculative standby during physical motion: always `low` (~1.0-1.5s),
        # exempt from any foreground `medium` floor so background planning completes 100% inside
        # 1.5-4.0s physical motion for true 0ms zero-wait hot swaps.
        if ctx.is_k2_standby:
            eff = clamp_effort_downward("low", ceiling=self.base_effort)
            return EffortDecision(effort=eff, reason="k2_speculative_low", escalated=False)

        # Seamless full-effort escalation on exploration, unlocalized targets, any anomaly,
        # early-exit verification, or late-episode budget urgency.
        if ctx.verify_finish_escalation:
            return EffortDecision(effort=self.base_effort, reason="verify_finish_high_effort", escalated=True)
        if ctx.turn_index <= 0:
            return EffortDecision(effort=self.base_effort, reason="turn1_initial_explore", escalated=True)
        if ctx.prev_had_error:
            return EffortDecision(effort=self.base_effort, reason="recover_prev_error", escalated=True)
        if ctx.prev_disturbance:
            return EffortDecision(effort=self.base_effort, reason="recover_disturbance", escalated=True)
        if ctx.prev_instruction_changed:
            return EffortDecision(effort=self.base_effort, reason="recover_instruction_change", escalated=True)
        if ctx.prev_motion_not_clean:
            return EffortDecision(effort=self.base_effort, reason="recover_blocked_or_no_effect", escalated=True)
        if ctx.prev_grasp_empty:
            return EffortDecision(effort=self.base_effort, reason="recover_empty_grasp", escalated=True)
        if ctx.prev_had_contact_zoom:
            return EffortDecision(effort=self.base_effort, reason="recover_contact_zoom", escalated=True)
        if ctx.prev_had_unlocalized_or_rough:
            return EffortDecision(effort=self.base_effort, reason="recover_unlocalized_or_rough", escalated=True)
        if ctx.measured_thing_count < 2:
            return EffortDecision(effort=self.base_effort, reason="explore_unmeasured_scene", escalated=True)
        if ctx.low_budget_urgency:
            return EffortDecision(effort=self.base_effort, reason="late_turn_or_step_urgency", escalated=True)

        with self._lock:
            consec = self._consecutive_downshifted
        if consec >= self.periodic_full_check_interval:
            return EffortDecision(effort=self.base_effort, reason="periodic_full_effort_check", escalated=True)

        # Clean, fully localized routine execution turn -> downward routing by profile
        if self.mode == "adaptive_safe":
            eff = clamp_effort_downward("medium", ceiling=self.base_effort)
            return EffortDecision(effort=eff, reason="clean_routine_medium", escalated=False)

        eff = clamp_effort_downward("low", ceiling=self.base_effort)
        return EffortDecision(effort=eff, reason="clean_localized_low", escalated=False)

    def record_verify_finish_intercept(self) -> None:
        with self._lock:
            self._verify_finish_intercepts += 1

    def record_call(
        self,
        effort: str,
        *,
        is_k2_standby: bool = False,
        escalated: bool = False,
        latency_s: Optional[float] = None,
    ) -> None:
        """Record one completed or dispatched cloud call for transparent telemetry."""
        eff = clamp_effort_downward(effort, ceiling=self.base_effort)
        with self._lock:
            self._call_counts[eff] = self._call_counts.get(eff, 0) + 1
            if latency_s is not None and float(latency_s) >= 0.0:
                self._latency_sum_s[eff] = self._latency_sum_s.get(eff, 0.0) + float(latency_s)
                self._latency_counts[eff] = self._latency_counts.get(eff, 0) + 1
            if is_k2_standby:
                self._k2_call_counts[eff] = self._k2_call_counts.get(eff, 0) + 1
            else:
                if _EFFORT_RANK[eff] < _EFFORT_RANK[self.base_effort]:
                    self._consecutive_downshifted += 1
                else:
                    self._consecutive_downshifted = 0
                if escalated:
                    self._escalations += 1

    def telemetry_dict(self) -> Dict[str, Any]:
        """Export transparent effort counts, ratios, and mean latencies for `result.json`."""
        with self._lock:
            counts = {k: int(v) for k, v in self._call_counts.items() if v > 0}
            k2_counts = {k: int(v) for k, v in self._k2_call_counts.items() if v > 0}
            total = sum(counts.values())
            ratios = {k: round(float(v) / float(total), 4) for k, v in counts.items()} if total > 0 else {}
            lat_means = {
                k: round(self._latency_sum_s[k] / float(self._latency_counts[k]), 3)
                for k in self._latency_counts
                if self._latency_counts[k] > 0
            }
            return {
                "effort_routing_mode": self.mode,
                "base_effort": self.base_effort,
                "effort_call_counts": counts,
                "effort_ratios": ratios,
                "effort_latency_mean_s": lat_means,
                "k2_effort_call_counts": k2_counts,
                "total_cloud_calls": total,
                "full_effort_escalations": int(self._escalations),
                "verify_finish_intercepts": int(self._verify_finish_intercepts),
            }
