"""Shared immutable data contracts for RoboDive v2 System-1.

Aligned with swarm interface contract v0.2 (#8 / #11 / #12) using duck-type compatible
field names so `duplex`, `sys1`, `perception`, and `sys0` compose with zero file conflicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Literal, Mapping, Sequence, Tuple

VerdictStatus = Literal["pass", "abstained", "diverge", "timeout", "invalid", "loop_blocked"]
VerdictDirective = Literal["silent_finish", "continue", "constrained_recheck", "loop_blocked"]
PreemptKind = Literal["target_moved", "sudden_obstacle", "slip_or_drop", "hard_stop"]
ArmName = Literal["single", "left", "right"]

ALLOWED_PURE_RGB_PROVENANCE = frozenset(
    {
        "pure_rgb_triangulation",
        "pure_rgb_visual_hull",
        "pure_rgb_fk",
    }
)


@dataclass(frozen=True)
class FrameEnvelope:
    """Pure-RGB timestamped frame envelope (zero sim depth, zero sim GT).

    `is_heartbeat=True` marks background heartbeat/polling frames which MUST NEVER
    overwrite real pre-action or post-action transition frames.
    """

    frame_id: int
    mono_ts: float
    sim_step: int = 0
    turn_id: int = 0
    cell_id: str = ""
    generation: int = 0
    rgb_by_cam: Mapping[str, Any] = field(default_factory=dict)
    camera_calib: Mapping[str, Any] = field(default_factory=dict)
    fk_state: Mapping[str, Any] = field(default_factory=dict)
    robot_masks_by_cam: Mapping[str, Any] = field(default_factory=dict)
    is_heartbeat: bool = False


@dataclass(frozen=True)
class ActionCandidate:
    """Immutable candidate plan option for constrained System-2 recheck (zero new params)."""

    candidate_id: str
    summary: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SubgoalVerifyRequest:
    """Request to verify an intermediate subgoal (e.g., grasped, placed, drawer opened)."""

    req_id: str
    turn_id: int
    step_id: str
    generation: int
    frame_id: int
    mono_ts: float
    subgoal: str
    kind: str = "subgoal_verify"  # grasp_verify | placement_verify | articulated_verify | subgoal_verify
    task_instruction: str = ""
    before_frame: FrameEnvelope | None = None
    after_frame: FrameEnvelope | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    candidates: Tuple[ActionCandidate, ...] = ()
    target_detail_crop: bytes | None = None
    budget_s: float | None = None


@dataclass(frozen=True)
class TargetPlanItem:
    """One planned target inside a System-2 batch plan for same-frame JEV corroboration."""

    target_id: str
    label: str
    cam: str
    pixel_uv: Tuple[float, float]  # Always in original full-image pixel coordinates!
    world_xyz: Tuple[float, float, float] | None = None
    action_summary: str = ""


@dataclass(frozen=True)
class BatchCorroborateRequest:
    """Request to corroborate all targets of a System-2 plan on a single timestamped frame."""

    req_id: str
    turn_id: int
    generation: int
    frame: FrameEnvelope
    targets: Tuple[TargetPlanItem, ...]
    task_instruction: str = ""
    candidates: Tuple[ActionCandidate, ...] = ()
    budget_s: float | None = None


@dataclass(frozen=True)
class JevVerdict:
    """Read-only System-1 verification verdict enforcing strict asymmetric authority.

    Invariants:
    - System-1 NEVER hard-vetoes or aborts motion on timeout, invalid output, abstention,
      or disagreement with System-2.
    - When `directive == "constrained_recheck"`, System-2 may ONLY choose among
      `restricted_recheck_candidates` at `recheck_reasoning_effort` without generating
      new action parameters.
    """

    req_id: str
    status: VerdictStatus
    directive: VerdictDirective
    confidence: float
    generation: int
    frame_id: int
    latency_s: float
    silent_finish: bool = False
    restricted_recheck_candidates: Tuple[ActionCandidate, ...] = ()
    recheck_reasoning_effort: str = "low"
    reason: str = ""
    backend_used: str = ""
    stale_discarded: bool = False
    per_target_results: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    raw_signals: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Hard invariant: non-pass statuses NEVER claim silent_finish!
        if self.status != "pass" and self.silent_finish:
            object.__setattr__(self, "silent_finish", False)
        # Hard invariant: directive must be in allowed read-only set (zero hard-veto!)
        if self.directive not in ("silent_finish", "continue", "constrained_recheck", "loop_blocked"):
            raise ValueError(f"Forbidden System-1 directive {self.directive!r}; hard veto is disallowed.")


@dataclass(frozen=True)
class PreemptSignal:
    """Non-blocking pure-RGB disturbance signal pushed from System-1 to System-0."""

    event_id: str
    kind: PreemptKind
    arm: ArmName
    frame_id: int
    mono_ts: float
    generation: int
    anchor_id: str | None = None
    new_target_xyz: Tuple[float, float, float] | None = None
    delta_xyz_m: Tuple[float, float, float] | None = None
    displacement_m: float = 0.0
    occluded: bool = False
    obstacle_aabb_world: Tuple[Tuple[float, float, float], Tuple[float, float, float]] | None = None
    obstacle_provenance: str = "pure_rgb_triangulation"
    confidence: float = 1.0
    # Immutable capture-time 7-tuple provenance:
    # `(episode_uid, arm, grasp_rev, anchor_id, goal_rev, obs_step, generation)`.
    episode_uid: str = ""
    grasp_rev: int = 0
    goal_rev: int = 0
    obs_step: int = -1

    @property
    def sim_step(self) -> int:
        return int(self.obs_step)

    @property
    def capture_binding(self) -> Tuple[str, str, int, str, int, int, int]:
        return (
            str(self.episode_uid),
            str(self.arm),
            int(self.grasp_rev),
            str(self.anchor_id or ""),
            int(self.goal_rev),
            int(self.obs_step),
            int(self.generation),
        )

    def __post_init__(self) -> None:
        if self.obstacle_provenance not in ALLOWED_PURE_RGB_PROVENANCE:
            raise ValueError(
                f"PreemptSignal rejected non-pure-RGB provenance {self.obstacle_provenance!r}; "
                f"allowed={sorted(ALLOWED_PURE_RGB_PROVENANCE)}"
            )


@dataclass(frozen=True)
class StallVerdict:
    """Object-agnostic zero-progress deadlock detection output."""

    stalled: bool
    streak: int
    reason: str
    visual_delta_l1: float = 0.0
    tcp_delta_m: float = 0.0
    gripper_delta: float = 0.0
    frame_id: int = 0
    mono_ts: float = field(default_factory=time.monotonic)
    no_effect: bool = False
    no_effect_note: str = ""
