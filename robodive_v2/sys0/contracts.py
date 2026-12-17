"""RoboDive v2 System-0 immutable contracts and pure-RGB collision scene anti-leak guards.

Design invariants:
- 100% object-, task-, and benchmark-agnostic (only geometric / kinematic / physical quantities).
- Strict zero-simulator-oracle and zero-simulator-depth provenance enforcement on collision scenes.
- Duck-type compatible with `robodive_v2.duplex.contracts` and `robodive_v2.sys1` events so feature
  branches stay zero-conflict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple

SafetyTier = Literal["async_cruise", "commit_lock", "sync_settle_barrier"]
PreemptKind = Literal["target_moved", "sudden_obstacle", "slip_or_drop", "hard_stop"]
PreemptAction = Literal["hot_swap", "abort_replan", "deferred_commit_lock", "ignored"]
PathMode = Literal["auto", "line", "swing"]
ArmStateLabel = Literal["idle", "running", "commit_locked", "preempted", "faulted"]

# Strictly allowed provenance tags for any geometry entering System-0 collision checking.
ALLOWED_PURE_RGB_PROVENANCES: frozenset[str] = frozenset({
    "pure_rgb_fk",
    "pure_rgb_triangulation",
    "pure_rgb_visual_hull",
    "robot_urdf_only",
})

# Explicitly forbidden provenance keywords indicating simulator ground-truth or depth leakage.
FORBIDDEN_PROVENANCE_TOKENS: Tuple[str, ...] = (
    "sim_gt",
    "sim_depth",
    "depth_map",
    "depth_pc",
    "rgbd",
    "ground_truth",
    "oracle",
    "mujoco_body",
    "mujoco_geom",
    "isaac_prim",
    "sim_bbox",
    "sim_object",
    "gt_pose",
)

ALLOWED_TABLE_CUBOID_NAMES: frozenset[str] = frozenset({
    "table",
    "table_plane",
    "support_plane",
    "tabletop",
})


class CollisionSceneLeakError(ValueError):
    """Raised fail-closed when simulator GT or depth-derived geometry is passed to System-0."""


def validate_pure_rgb_provenance(provenance: Any, *, context: str = "scene_geometry") -> str:
    """Strictly verify that geometry provenance is pure-RGB / FK / URDF and never sim GT / depth."""
    prov = str(provenance or "").strip().lower()
    if not prov:
        raise CollisionSceneLeakError(f"{context}: missing provenance tag (fail-closed)")
    for bad in FORBIDDEN_PROVENANCE_TOKENS:
        if bad in prov:
            raise CollisionSceneLeakError(
                f"{context}: forbidden simulator/depth provenance {provenance!r}"
            )
    if prov not in ALLOWED_PURE_RGB_PROVENANCES:
        raise CollisionSceneLeakError(
            f"{context}: untrusted provenance {provenance!r}; allowed={sorted(ALLOWED_PURE_RGB_PROVENANCES)}"
        )
    return prov


@dataclass(frozen=True)
class SceneObstacleBox:
    """Axis-aligned 3D obstacle box estimated strictly from pure multi-view RGB / visual hull."""

    box_id: str
    min_xyz: Tuple[float, float, float]
    max_xyz: Tuple[float, float, float]
    provenance: str = "pure_rgb_triangulation"
    confidence: float = 1.0
    frame_id: int = 0

    def __post_init__(self) -> None:
        validate_pure_rgb_provenance(self.provenance, context=f"obstacle:{self.box_id}")
        lo = tuple(float(v) for v in self.min_xyz)
        hi = tuple(float(v) for v in self.max_xyz)
        if len(lo) != 3 or len(hi) != 3:
            raise ValueError(f"SceneObstacleBox {self.box_id!r} requires 3D min/max bounds")
        if not all(math.isfinite(v) for v in (*lo, *hi)):
            raise ValueError(f"SceneObstacleBox {self.box_id!r} contains non-finite coordinates")
        if any(lo[i] > hi[i] for i in range(3)):
            raise ValueError(f"SceneObstacleBox {self.box_id!r} has min_xyz > max_xyz: {lo} vs {hi}")


@dataclass(frozen=True)
class PureRGBCollisionScene:
    """Robot-URDF + pure-RGB/FK tabletop & estimated scene geometry for collision-free planning.

    Strictly forbids simulator ground-truth object boxes, meshes, or simulator depth point clouds.
    """

    table_z_m: Optional[float] = None
    table_x_bounds: Tuple[float, float] = (-1.5, 1.5)
    table_y_bounds: Tuple[float, float] = (-1.5, 1.5)
    table_provenance: str = "pure_rgb_fk"
    obstacles: Tuple[SceneObstacleBox, ...] = ()
    frame_id: int = 0
    mono_ts: float = 0.0

    def __post_init__(self) -> None:
        if self.table_z_m is not None:
            if not math.isfinite(float(self.table_z_m)):
                raise ValueError(f"Non-finite table_z_m: {self.table_z_m!r}")
            validate_pure_rgb_provenance(self.table_provenance, context="table_plane")
        for obs in self.obstacles:
            if not isinstance(obs, SceneObstacleBox):
                raise CollisionSceneLeakError(
                    f"Unsupported obstacle type {type(obs).__name__}; must be SceneObstacleBox"
                )
            validate_pure_rgb_provenance(obs.provenance, context=f"obstacle:{obs.box_id}")

    def to_curobo_scene_model(self) -> Dict[str, Any]:
        """Export robot-only + pure-RGB tabletop/obstacle cuboid dict for cuRobo."""
        cuboids: Dict[str, Dict[str, Any]] = {}
        if self.table_z_m is not None:
            x0, x1 = float(self.table_x_bounds[0]), float(self.table_x_bounds[1])
            y0, y1 = float(self.table_y_bounds[0]), float(self.table_y_bounds[1])
            thickness = 0.05
            cuboids["table_plane"] = {
                "dims": [max(0.1, x1 - x0), max(0.1, y1 - y0), thickness],
                "pose": [0.5 * (x0 + x1), 0.5 * (y0 + y1), float(self.table_z_m) - 0.5 * thickness, 1.0, 0.0, 0.0, 0.0],
                "provenance": self.table_provenance,
            }
        for idx, obs in enumerate(self.obstacles):
            cx = 0.5 * (obs.min_xyz[0] + obs.max_xyz[0])
            cy = 0.5 * (obs.min_xyz[1] + obs.max_xyz[1])
            cz = 0.5 * (obs.min_xyz[2] + obs.max_xyz[2])
            dx = max(0.005, obs.max_xyz[0] - obs.min_xyz[0])
            dy = max(0.005, obs.max_xyz[1] - obs.min_xyz[1])
            dz = max(0.005, obs.max_xyz[2] - obs.min_xyz[2])
            cuboids[f"rgb_obs_{idx}_{obs.box_id}"] = {
                "dims": [dx, dy, dz],
                "pose": [cx, cy, cz, 1.0, 0.0, 0.0, 0.0],
                "provenance": obs.provenance,
            }
        return {"cuboid": cuboids} if cuboids else {}


def assert_pure_rgb_collision_scene(scene: Any) -> Tuple[bool, str]:
    """Fail-closed audit of any collision scene (PureRGBCollisionScene or raw cuRobo dict).

    Raises `CollisionSceneLeakError` on any simulator GT object box, mesh, point cloud,
    depth-derived geometry, or untagged cuboid.
    """
    if scene is None:
        return True, "robot_urdf_only"
    if isinstance(scene, PureRGBCollisionScene):
        # Already validated in __post_init__, re-verify defensively.
        if scene.table_z_m is not None:
            validate_pure_rgb_provenance(scene.table_provenance, context="table_plane")
        for obs in scene.obstacles:
            validate_pure_rgb_provenance(obs.provenance, context=f"obstacle:{obs.box_id}")
        return True, "pure_rgb_collision_scene"
    if not isinstance(scene, Mapping):
        raise CollisionSceneLeakError(
            f"Unsupported collision scene type {type(scene).__name__} (fail-closed)"
        )
    # Raw dict audit (e.g., cuRobo scene_model dict)
    for geom_kind, entries in scene.items():
        if not entries:
            continue
        kind_l = str(geom_kind).lower()
        if kind_l in ("pointcloud", "depth_cloud", "depth", "mesh", "sim_objects", "gt_boxes"):
            raise CollisionSceneLeakError(f"Forbidden collision geometry kind: {geom_kind!r}")
        if kind_l != "cuboid":
            raise CollisionSceneLeakError(f"Unsupported collision geometry kind: {geom_kind!r}")
        if not isinstance(entries, Mapping):
            raise CollisionSceneLeakError("Malformed cuboid entries in collision scene")
        for cname, cspec in entries.items():
            cname_l = str(cname).lower()
            for bad in FORBIDDEN_PROVENANCE_TOKENS:
                if bad in cname_l:
                    raise CollisionSceneLeakError(f"Forbidden cuboid name indicating leak: {cname!r}")
            prov = cspec.get("provenance") if isinstance(cspec, Mapping) else None
            if cname_l in ALLOWED_TABLE_CUBOID_NAMES:
                if prov is not None:
                    validate_pure_rgb_provenance(prov, context=f"cuboid:{cname}")
            else:
                # Any non-table cuboid MUST carry an explicit verified pure-RGB provenance tag.
                validate_pure_rgb_provenance(prov, context=f"cuboid:{cname}")
    return True, "validated_pure_rgb_dict"


@dataclass(frozen=True)
class PreemptSignal:
    """Non-blocking mid-motion disturbance / preemption signal from System-1 to System-0."""

    kind: PreemptKind
    arm: str = "single"
    frame_id: int = 0
    mono_ts: float = 0.0
    generation: int = 0
    anchor_id: Optional[str] = None
    new_target_xyz: Optional[Tuple[float, float, float]] = None
    delta_xyz_m: Optional[Tuple[float, float, float]] = None
    displacement_m: float = 0.0
    occluded: bool = False
    obstacle_aabb_world: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    obstacle_provenance: str = "pure_rgb_triangulation"
    confidence: float = 1.0
    event_id: str = ""
    # Codex P0-2 provenance binding fields (immutable at observation time):
    episode_uid: str = ""
    grasp_rev: int = -1
    goal_rev: int = -1
    obs_step: int = -1

    @classmethod
    def from_any(cls, obj: Any) -> "PreemptSignal":
        """Normalize `PreemptSignal`, `DisturbanceEvent`, `DynamicMotionSignal`, or mapping."""
        if isinstance(obj, cls):
            return obj
        get = obj.get if isinstance(obj, Mapping) else (lambda k, d=None: getattr(obj, k, d))
        raw_kind = str(get("kind", "") or "").strip().lower()
        kind_map: Dict[str, PreemptKind] = {
            "target_moved": "target_moved",
            "target_displaced": "target_moved",
            "sudden_obstacle": "sudden_obstacle",
            "obstacle_intrusion": "sudden_obstacle",
            "slip_or_drop": "slip_or_drop",
            "hard_stop": "hard_stop",
        }
        if not raw_kind:
            # Duck-type `DynamicMotionSignal(frame_id, timestamp_s, target_id, delta_xyz_m, occluded, confidence)`
            if bool(get("occluded", False)):
                kind: PreemptKind = "sudden_obstacle"
            else:
                kind = "target_moved"
        else:
            if raw_kind not in kind_map:
                raise ValueError(f"Unknown preemption signal kind: {raw_kind!r}")
            kind = kind_map[raw_kind]

        raw_delta = get("delta_xyz_m", None)
        delta_t: Optional[Tuple[float, float, float]] = None
        if raw_delta is not None:
            dvals = tuple(float(v) for v in raw_delta)
            if len(dvals) == 3 and all(math.isfinite(v) for v in dvals):
                delta_t = dvals

        raw_new = get("new_target_xyz", None)
        new_t: Optional[Tuple[float, float, float]] = None
        if raw_new is not None:
            nvals = tuple(float(v) for v in raw_new)
            if len(nvals) == 3 and all(math.isfinite(v) for v in nvals):
                new_t = nvals

        disp = get("displacement_m", None)
        if disp is None:
            disp_f = math.sqrt(sum(v * v for v in delta_t)) if delta_t is not None else 0.0
        else:
            disp_f = float(disp)

        raw_box = get("obstacle_aabb_world", None)
        box_t: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
        if raw_box is not None and len(raw_box) == 2:
            lo = tuple(float(v) for v in raw_box[0])
            hi = tuple(float(v) for v in raw_box[1])
            if len(lo) == 3 and len(hi) == 3:
                box_t = (lo, hi)

        ts = get("mono_ts", None)
        if ts is None:
            ts = get("timestamp_s", 0.0)

        anchor = get("anchor_id", None)
        if anchor is None:
            anchor = get("target_id", None)

        return cls(
            kind=kind,
            arm=str(get("arm", "single") or "single"),
            frame_id=int(get("frame_id", 0) or 0),
            mono_ts=float(ts or 0.0),
            generation=int(get("generation", 0) or 0),
            anchor_id=None if anchor is None else str(anchor),
            new_target_xyz=new_t,
            delta_xyz_m=delta_t,
            displacement_m=float(disp_f),
            occluded=bool(get("occluded", False)),
            obstacle_aabb_world=box_t,
            obstacle_provenance=str(get("obstacle_provenance", "pure_rgb_triangulation") or ""),
            confidence=float(get("confidence", 1.0)),
            event_id=str(get("event_id", "") or ""),
            episode_uid=str(get("episode_uid", "") or ""),
            grasp_rev=int(get("grasp_rev", -1) if get("grasp_rev", None) is not None else -1),
            goal_rev=int(get("goal_rev", -1) if get("goal_rev", None) is not None else -1),
            obs_step=int(get("obs_step", -1) if get("obs_step", None) is not None else -1),
        )


@dataclass(frozen=True)
class PreemptReceipt:
    """Immediate sub-ms receipt returned to System-1 / Duplex when a preemption is evaluated."""

    accepted: bool
    deferred_commit_lock: bool
    action_taken: PreemptAction
    preempt_latency_ms: float
    arm: str
    actual_fk: Optional[Tuple[float, ...]] = None
    fresh_frame_id: int = 0
    residual_goal: Optional[Tuple[float, ...]] = None
    reason: str = ""
    # Codex P0-2/P0-3 provenance binding fields (prevent cross-episode/arm/grasp/target/goal bleed):
    episode_uid: str = ""
    grasp_rev: int = -1
    anchor_id: str = ""
    goal_rev: int = -1
    obs_step: int = -1
    generation: int = 0


@dataclass(frozen=True)
class PreemptReplanRequest:
    """Emitted to `@duplex-core` when a mid-motion disturbance requires next-Cell replanning."""

    arm: str
    mono_ts: float
    frame_id: int
    generation: int
    reason: str
    residual_goal: Optional[Tuple[float, ...]] = None
    actual_fk: Optional[Tuple[float, ...]] = None
    signal_kind: PreemptKind = "target_moved"
    displacement_m: float = 0.0


@dataclass(frozen=True)
class MotionOp:
    """HexaShell-aligned motion primitive operation for single or dual arm execution."""

    op_kind: Literal["goto", "gripper", "home", "wait"]
    arm: str = "single"
    xyz: Optional[Tuple[float, float, float]] = None
    by: Optional[Tuple[float, float, float]] = None
    rpy_rad: Optional[Tuple[float, float, float]] = None
    pitch_deg: Optional[float] = None
    yaw_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    grip: Optional[float] = None  # 0.0=closed .. 1.0=open
    path: PathMode = "auto"
    contact: bool = False
    gentle: bool = False
    speed_scale: float = 1.0
    anchor_id: Optional[str] = None
    safety_tier: Optional[SafetyTier] = None
    op_id: str = ""
    expect_holding: bool = False
    wait_steps: int = 0


@dataclass(frozen=True)
class MotionCell:
    """Sequence of motion operations emitted by System-2 / Duplex for System-0 execution."""

    cell_id: str
    ops: Tuple[MotionOp, ...]
    generation: int = 0
    arm: str = "single"
    safety_tier: SafetyTier = "async_cruise"
    together: bool = False


@dataclass(frozen=True)
class DryRunReport:
    """Fast CPU kinematic + pure-RGB collision pre-check report for K=2 speculative lookahead."""

    ok: bool
    failed_op_idx: Optional[int] = None
    reason_code: str = ""
    reason: str = ""
    est_duration_s: float = 0.0
    est_steps: int = 0
    predicted_end_fk: Optional[Tuple[float, ...]] = None
    path_kind: str = "line"
    min_arm_clearance_m: Optional[float] = None
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ArmStatus:
    """Isolated runtime status for one robotic arm channel."""

    arm: str
    state: ArmStateLabel
    queue_depth: int
    commit_locked: bool
    active_op_id: str = ""
    last_error: str = ""
    last_executed_gripper: float = 1.0
    rolled_back_gripper: Optional[float] = None
    remaining_est_s: float = 0.0
    progress_frac: float = 0.0
    actual_tcp: Optional[Tuple[float, ...]] = None


@dataclass
class MotionExecutionHandle:
    """Non-blocking execution handle returned to `@duplex-core` by `submit_motion_cell`."""

    cell_id: str
    arm: str
    safety_tier: SafetyTier
    _status_fn: Any = field(repr=False)
    _remaining_fn: Any = field(repr=False)
    _progress_fn: Any = field(repr=False)
    _commit_lock_fn: Any = field(repr=False)
    _predicted_fk_fn: Any = field(repr=False)
    _rolled_back_fn: Any = field(repr=False)

    def remaining_est_s(self) -> float:
        return float(self._remaining_fn())

    def progress_frac(self) -> float:
        return float(self._progress_fn())

    def is_commit_locked(self) -> bool:
        return bool(self._commit_lock_fn())

    def predicted_terminal_fk(self) -> Optional[Tuple[float, ...]]:
        return self._predicted_fk_fn()

    def arm_status(self) -> Dict[str, ArmStatus]:
        return dict(self._status_fn())

    @property
    def arm_statuses(self) -> Dict[str, ArmStatus]:
        return self.arm_status()

    @property
    def rolled_back_grippers(self) -> Dict[str, float]:
        return dict(self._rolled_back_fn())
