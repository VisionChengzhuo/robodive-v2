"""Zero-invasion live HexaShell dispatch hook for RoboDive v2 System-0.

Bridges `Sys0ControlEngine` + `PureRGBMotionMonitor` directly into live HexaShell
`session.dispatch(...)` calls in `robodive_v2` mode (never touched in `sync_baseline`):

1. **Segmented Preemptible `goto`** (LIBERO-Pro 2.0 Dynamic & RoboDojo):
   Splits long-range (`>= 10cm`), non-contact, non-gentle `async_cruise` `goto` moves into
   bounded smooth segments (~8cm each). Between segments (zero sim pause, zero cloud wait),
   polls pure-RGB camera frames (`image(...)` + `state()`, NEVER `depth()`), routes them
   through `FrameValidityGate` -> `PureRGBMotionMonitor` -> `Sys0ControlEngine.request_preempt`:
   - Small/medium target displacement (`2.5–12cm`, `D01`): hot-swaps remaining segment target
     mid-flight inside the SAME `goto()` call!
   - Large displacement (`>= 12cm`), sudden obstacle (`D05`), or carry drop (`D18`): aborts
     remaining blind segments immediately, saving 15–40 wasted steps and returning fresh pose
     notes for immediate System-2 replanning.
2. **Pre-Close / Pre-Open Commit-Time Gate & D17 Grasp-Failure Backoff** on `gripper(...)`:
   Polls one fresh pure-RGB frame right before locking into `commit_lock`, and mitigates
   consecutive D17 forced grasp-failure windows via bounded object-agnostic backoff.
3. **RoboDojo Real `X5A.urdf` `both()` K=4 Collision Recovery & Per-Arm Fault Isolation**:
   If native straight-line `both()` refuses due to inter-arm proximity (`< 8cm`), automatically
   computes a `K=4` collision-free homotopy midpoint pair via `Sys0ControlEngine.both(...)` and
   executes it transparently; isolates single-arm faults with atomic gripper rollback.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .contracts import PreemptReceipt, PreemptSignal
from .engine import Sys0ControlEngine
from .otg import euler_xyz_to_mat, mat_to_euler_xyz


@dataclass(frozen=True)
class LiveMotionHookConfig:
    """Configuration for `Sys0LiveMotionHook` (100% object-agnostic, benchmark-general)."""

    benchmark: str = "liberopro2"  # "liberopro2" | "robodojo"
    # Opt-in mid-motion goto splitting (default False: 31-ep LIBERO-Pro 2.0 telemetry showed
    # 55 splits -> 0 midmotion swaps/aborts while adding ~12 settle steps per split; real D01
    # shifts are caught with 0 static step tax via post-goto on_after_dispatch + Pre-Close chase).
    enable_segmented_preempt: bool = False
    enable_pre_commit_gate: bool = True
    enable_pre_commit_chase: bool = True
    enable_d17_grasp_backoff: bool = True
    enable_bimanual_k4_recovery: bool = True
    # Wave-3 v1-proven object-agnostic guards (directly targeting 8/11 sync48 failures):
    enable_corridor_obstruction_guard: bool = True  # T4j: repeated blocked/short corridor note (>=2 in 5cm XY)
    enable_loaded_lift_soft_breakaway: bool = True  # T5o: softer speed on pure vertical post-grasp lift
    # Wave-5 zero-step IK unreachable nearby pitch/z hint (prevents NotExecuted -> home() 123-step burns)
    enable_ik_unreachable_hint: bool = True
    # Wave-5 <1ms cached-support Release Floor guard (opt-in default False: multi-level scenes with
    # elevated drawers/shelves/racks can match lower table objects in 12cm XY radius and falsely block
    # legitimate high releases).
    enable_release_floor_guard: bool = False
    release_floor_max_height_m: float = 0.18
    # Wave-6 P0-3 & P1-1: per-episode rejected pose memory + digit-normalized Blocked-Inventory +
    # read-only wrist headroom advisory (<0.65 rad) & empty-hand Rz(pi) yaw+/-180 zero-step probe.
    enable_blocked_inventory: bool = True
    blocked_inventory_max_buckets: int = 6
    blocked_inventory_pos_bucket_m: float = 0.02
    blocked_inventory_ang_bucket_rad: float = 0.10
    enable_wrist_headroom_hint: bool = True
    wrist_headroom_warn_rad: float = 0.65
    corridor_cluster_xy_m: float = 0.05
    corridor_min_repeats: int = 2
    loaded_lift_speed_mps: float = 0.14
    loaded_lift_min_dz_m: float = 0.025
    loaded_lift_max_dz_m: float = 0.14
    loaded_lift_max_horiz_m: float = 0.04
    # Only segment very long horizontal async_cruise traverses >= 22cm (max 2 segments = at most 1
    # midpoint settle stop!) so normal 10–21cm moves and vertical descents incur ZERO extra step tax!
    segment_min_trigger_m: float = 0.22
    segment_min_horiz_m: float = 0.035
    segment_length_m: float = 0.14
    max_segments: int = 2
    # Vertical clearance lift during one-shot pre-close/pre-open chase (m)
    chase_clearance_lift_m: float = 0.05
    chase_min_disp_m: float = 0.025
    chase_max_disp_m: float = 0.12
    # Cameras polled for pure-RGB mid-motion monitoring (never depth!)
    monitor_cams_liberopro2: Tuple[str, ...] = ("agentview",)
    monitor_cams_robodojo: Tuple[str, ...] = ("head",)


class RepeatedCorridorObstructionTracker:
    """T4j object-agnostic repeated collision/short-stop corridor tracker (0ms on healthy moves).

    Detects when an arm repeatedly hits `blocked` or `short of target` (>=12mm residual) within
    the same 5cm XY corridor and emits a pure-geometry retraction/clearance note to break
    repeated stall loops without any task or object hardcoding. Cleared every episode.
    """

    def __init__(self, *, cluster_xy_m: float = 0.05, min_repeats: int = 2) -> None:
        self.cluster_xy_m = float(cluster_xy_m)
        self.min_repeats = max(2, int(min_repeats))
        self._hits_by_arm: Dict[str, List[Tuple[float, float, float]]] = {}

    def reset(self) -> None:
        self._hits_by_arm.clear()

    def observe_move(
        self,
        arm: str,
        move_obj: Any,
        *,
        target_xyz: Optional[Sequence[float]] = None,
    ) -> Optional[str]:
        if move_obj is None:
            return None
        blocked = bool(getattr(move_obj, "blocked", False))
        reached = getattr(move_obj, "reached", True)
        err_mm = float(getattr(move_obj, "err_mm", 0.0) or 0.0)
        lag_mm = float(getattr(move_obj, "lag_mm", 0.0) or 0.0)
        is_obstructed = blocked or (reached is False and max(err_mm, lag_mm) >= 10.0)
        if not is_obstructed:
            return None

        tgt = target_xyz if target_xyz is not None else getattr(move_obj, "target", None)
        at = getattr(move_obj, "at", None)
        ref = tgt if (tgt is not None and len(tgt) >= 3) else at
        if ref is None or len(ref) < 3:
            return None
        rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])
        if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)):
            return None

        hist = self._hits_by_arm.setdefault(str(arm), [])
        hist.append((rx, ry, rz))
        near = [h for h in hist if math.hypot(h[0] - rx, h[1] - ry) <= self.cluster_xy_m]
        if len(near) < self.min_repeats:
            return None
        at_z = float(at[2]) if (at is not None and len(at) >= 3) else rz
        return (
            f"[sys0_corridor_guard] repeated obstruction (N={len(near)}) within "
            f"{self.cluster_xy_m*100:.0f}cm XY of ({rx:.3f}, {ry:.3f}) (stopped near z={at_z:.3f}): "
            "do not repeat the same straight-line approach; back out along the blocked axis and "
            "adjust approach height (+4-6cm or clear vertical offset) or lateral entry angle before retrying."
        )


_NUM_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WS_RE = re.compile(r"\s+")


class BlockedInventoryTracker:
    """Wave-6 P0-3 consolidated per-episode failure deduplicator & rejected pose memory (<1ms).

    - Digit-normalizes physical error text (replaces numeric coords/distances with `#`) to detect
      repeated identical failure causes across minor coordinate tweaks (`>=3` repeats).
    - Buckets rejected poses at `2cm / 0.1rad` (FIFO max 6 entries, strictly cleared per episode).
    - Tracks consecutive contact/motion failures per arm (`stagnation_alert` at `>=2`).
    - Emits 0 bytes / 0ms output on healthy moves.
    """

    def __init__(
        self,
        *,
        max_buckets: int = 6,
        pos_bucket_m: float = 0.02,
        ang_bucket_rad: float = 0.10,
    ) -> None:
        self.max_buckets = max(1, int(max_buckets))
        self.pos_bucket_m = max(0.005, float(pos_bucket_m))
        self.ang_bucket_rad = max(0.02, float(ang_bucket_rad))
        self._pose_buckets: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
        self._sig_counts: Dict[Tuple[str, str], int] = {}
        self._contact_fail_streak_by_arm: Dict[str, int] = {}

    def reset(self) -> None:
        self._pose_buckets.clear()
        self._sig_counts.clear()
        self._contact_fail_streak_by_arm.clear()

    @staticmethod
    def normalize_failure_sig(text: str) -> str:
        norm = _NUM_TOKEN_RE.sub("#", str(text or "").strip().lower())
        norm = _WS_RE.sub(" ", norm).strip()
        return norm[:96]

    def record_progress(self, arm: str) -> None:
        """Reset consecutive contact-failure stagnation streak on any healthy move/grasp."""
        self._contact_fail_streak_by_arm[str(arm)] = 0

    def _bucket_key(
        self,
        arm: str,
        pose_xyz: Optional[Sequence[float]],
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
    ) -> Optional[Tuple[Any, ...]]:
        if pose_xyz is None or len(pose_xyz) < 3:
            return None
        x, y, z = float(pose_xyz[0]), float(pose_xyz[1]), float(pose_xyz[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None
        bx = int(round(x / self.pos_bucket_m))
        by = int(round(y / self.pos_bucket_m))
        bz = int(round(z / self.pos_bucket_m))
        bp = int(round(math.radians(float(pitch_deg)) / self.ang_bucket_rad)) if pitch_deg is not None else 0
        bw = int(round(math.radians(float(yaw_deg)) / self.ang_bucket_rad)) if yaw_deg is not None else 0
        return (str(arm), bx, by, bz, bp, bw)

    def record_failure(
        self,
        arm: str,
        reason_text: str,
        *,
        pose_xyz: Optional[Sequence[float]] = None,
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
        reachable_hint: Optional[str] = None,
        is_contact_failure: bool = True,
    ) -> Optional[str]:
        """Record a physical failure and return a single consolidated note only when repeated/stagnant."""
        arm_k = str(arm)
        sig = self.normalize_failure_sig(reason_text)
        sig_count = 0
        if sig:
            sk = (arm_k, sig)
            sig_count = self._sig_counts.get(sk, 0) + 1
            self._sig_counts[sk] = sig_count

        bucket_count = 0
        cached_hint = reachable_hint
        bkey = self._bucket_key(arm_k, pose_xyz, pitch_deg=pitch_deg, yaw_deg=yaw_deg)
        if bkey is not None:
            entry = self._pose_buckets.get(bkey)
            if entry is None:
                while len(self._pose_buckets) >= self.max_buckets:
                    self._pose_buckets.popitem(last=False)
                entry = {"count": 1, "sig": sig, "hint": reachable_hint}
                self._pose_buckets[bkey] = entry
            else:
                entry["count"] = int(entry["count"]) + 1
                if reachable_hint:
                    entry["hint"] = reachable_hint
                self._pose_buckets.move_to_end(bkey)
            bucket_count = int(entry["count"])
            cached_hint = entry.get("hint") or cached_hint

        streak = self._contact_fail_streak_by_arm.get(arm_k, 0)
        if is_contact_failure:
            streak += 1
            self._contact_fail_streak_by_arm[arm_k] = streak

        if bucket_count < 2 and sig_count < 3 and streak < 2:
            return None

        tags: List[str] = []
        if bucket_count >= 2:
            tags.append(f"rejected_pose_repeat={bucket_count}x")
        if sig_count >= 3:
            tags.append(f"same_error={sig_count}x")
        if streak >= 2:
            tags.append(f"stagnation_alert={streak}")
        hint_suffix = f"; cached_alt={cached_hint}" if cached_hint else ""
        return (
            f"[sys0_blocked_inventory] ({', '.join(tags)}) "
            "do not repeat the same blocked/unreachable pose; switch approach angle, clearance, or "
            f"yaw±180° (when empty){hint_suffix}"
        )


class Sys0LiveMotionHook:
    """Zero-invasion HexaShell `session.dispatch` wrapper activating live System-0 control."""

    def __init__(
        self,
        engine: Sys0ControlEngine,
        *,
        config: Optional[LiveMotionHookConfig] = None,
        on_rgb_frame_cb: Optional[Callable[[Dict[str, Any]], Tuple[Any, Optional[Any]]]] = None,
        is_commit_locked_fn: Optional[Callable[[], bool]] = None,
        consume_pending_receipt_fn: Optional[Callable[[], Optional[Any]]] = None,
        is_tracking_armed_fn: Optional[Callable[[], bool]] = None,
        get_frame_id_fn: Optional[Callable[[], int]] = None,
        get_support_surface_z_fn: Optional[Callable[[Tuple[float, float]], Optional[float]]] = None,
    ) -> None:
        self.engine = engine
        self.cfg = config if config is not None else LiveMotionHookConfig()
        self._on_rgb_frame_cb = on_rgb_frame_cb
        self._is_commit_locked_fn = is_commit_locked_fn
        self._consume_pending_receipt_fn = consume_pending_receipt_fn
        self._is_tracking_armed_fn = is_tracking_armed_fn
        self._get_frame_id_fn = get_frame_id_fn
        self._get_support_surface_z_fn = get_support_surface_z_fn
        self._frame_seq: int = 0
        self._generation: int = 0
        self._lock = threading.Lock()
        # Per-pose once-only Pre-Close & Release-Floor guards: if System-2 explicitly retries
        # within 3.5cm of an already-guarded pose, obey System-2 immediately (never loop/deadlock!).
        self._last_pre_close_xy_by_arm: Dict[str, Tuple[float, float]] = {}
        self._last_release_floor_xy_by_arm: Dict[str, Tuple[float, float]] = {}
        self.corridor_tracker = RepeatedCorridorObstructionTracker(
            cluster_xy_m=self.cfg.corridor_cluster_xy_m,
            min_repeats=self.cfg.corridor_min_repeats,
        )
        self.blocked_inventory = BlockedInventoryTracker(
            max_buckets=self.cfg.blocked_inventory_max_buckets,
            pos_bucket_m=self.cfg.blocked_inventory_pos_bucket_m,
            ang_bucket_rad=self.cfg.blocked_inventory_ang_bucket_rad,
        )
        self.stats: Dict[str, int] = {
            "segmented_gotos": 0,
            "midmotion_rgb_polls": 0,
            "midmotion_hot_swaps": 0,
            "midmotion_aborts": 0,
            "pre_commit_chase_swaps": 0,
            "pre_commit_intercepts": 0,
            "d17_backoffs": 0,
            "both_calls": 0,
            "k4_recoveries": 0,
            "k4_sequential_fallbacks": 0,
            "corridor_guard_notes": 0,
            "loaded_lift_soft_ramps": 0,
            "ik_unreachable_hints": 0,
            "release_floor_guards": 0,
            "blocked_inventory_notes": 0,
            "wrist_headroom_notes": 0,
            "yaw_flip_probes_ok": 0,
        }

    def reset_episode(self) -> None:
        """Clear all per-episode state and counters (zero cross-episode memory)."""
        with self._lock:
            self._frame_seq = 0
            self._generation = 0
            self._last_pre_close_xy_by_arm.clear()
            self._last_release_floor_xy_by_arm.clear()
            self.corridor_tracker.reset()
            self.blocked_inventory.reset()
            self.engine.preempt_engine.reset()
            for k in self.stats:
                self.stats[k] = 0

    def on_generation_change(self, generation: int) -> None:
        """Synchronize Sys0 preemption epoch with Duplex / Sys1 monotonic generation."""
        gen = max(0, int(generation))
        with self._lock:
            self._generation = gen
        arms = set(self.engine.dual_arm.channels.keys()) | {"single", "left", "right"}
        for arm in arms:
            self.engine.preempt_engine.set_generation(arm, gen)

    def _next_frame_id(self) -> int:
        if self._get_frame_id_fn is not None:
            try:
                ext_fid = int(self._get_frame_id_fn())
                if ext_fid > 0:
                    with self._lock:
                        self._frame_seq = max(self._frame_seq, ext_fid)
                    return ext_fid
            except Exception:
                pass
        with self._lock:
            self._frame_seq += 1
            return self._frame_seq

    def _cams_to_poll(self) -> Tuple[str, ...]:
        if self.cfg.benchmark == "robodojo":
            return self.cfg.monitor_cams_robodojo
        return self.cfg.monitor_cams_liberopro2

    @staticmethod
    def _extract_arm_at(state_obj: Any, arm: str) -> Optional[Tuple[float, float, float]]:
        """Extract current 3D TCP position `(x, y, z)` from HexaShell LIBERO or RoboDojo State."""
        if state_obj is None:
            return None
        if isinstance(state_obj, Mapping):
            sub = state_obj.get(arm, state_obj)
            if isinstance(sub, Mapping) and "at" in sub and sub["at"] is not None:
                v = sub["at"]
                return (float(v[0]), float(v[1]), float(v[2]))
            return None
        # RoboDojo State has `.left` / `.right` ArmState objects; LIBERO State has `.at` directly
        sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_obj
        at = getattr(target, "at", None)
        if at is not None and len(at) >= 3:
            return (float(at[0]), float(at[1]), float(at[2]))
        return None

    @staticmethod
    def _extract_holding(state_obj: Any, arm: str) -> Optional[bool]:
        if state_obj is None:
            return None
        sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_obj
        h = getattr(target, "holding", None)
        return None if h is None else bool(h)

    @staticmethod
    def _extract_step(state_obj: Any) -> int:
        if state_obj is None:
            return 0
        for attr in ("step", "steps", "steps_used"):
            val = getattr(state_obj, attr, None)
            if isinstance(val, (int, float)):
                return int(val)
        return 0

    @staticmethod
    def _extract_joints(state_obj: Any, arm: str) -> Optional[np.ndarray]:
        if state_obj is None:
            return None
        sub = getattr(state_obj, arm, None) if arm in ("left", "right") else None
        target = sub if sub is not None else state_obj
        j = getattr(target, "joints", None)
        if j is not None and len(j) > 0:
            arr = np.asarray(j, dtype=np.float64)
            if np.all(np.isfinite(arr)):
                return arr
        return None

    def _sync_engine_state(self, state_obj: Any, arm: str) -> Optional[Tuple[float, float, float]]:
        at = self._extract_arm_at(state_obj, arm)
        hold = self._extract_holding(state_obj, arm)
        joints = self._extract_joints(state_obj, arm)
        if arm in self.engine.dual_arm.channels:
            ch = self.engine.dual_arm.channels[arm]
            if at is not None:
                prev_rpy = ch.actual_tcp[3:6] if len(ch.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
                ch.actual_tcp = (at[0], at[1], at[2], float(prev_rpy[0]), float(prev_rpy[1]), float(prev_rpy[2]))
            if hold is not None:
                ch.is_holding = hold
            if joints is not None and arm in self.engine.q_by_arm and joints.shape == self.engine.q_by_arm[arm].shape:
                self.engine.q_by_arm[arm] = joints.copy()
                kin = self.engine.kin_by_arm.get(arm)
                if kin is not None:
                    fk_p, fk_R = kin.fk_tcp(self.engine.q_by_arm[arm])
                    fk_rpy = mat_to_euler_xyz(fk_R)
                    px, py, pz = at if at is not None else (float(fk_p[0]), float(fk_p[1]), float(fk_p[2]))
                    ch.actual_tcp = (
                        float(px),
                        float(py),
                        float(pz),
                        float(fk_rpy[0]),
                        float(fk_rpy[1]),
                        float(fk_rpy[2]),
                    )
        return at

    def _poll_pure_rgb_monitor(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        is_heartbeat: bool = False,
    ) -> Optional[Any]:
        """Poll pure-RGB camera frame(s) + FK state (ZERO depth!) and invoke preemption callback."""
        if self._on_rgb_frame_cb is None:
            return None
        rgb_by_cam: Dict[str, Any] = {}
        state_obj = None
        try:
            with dispatch_lock:
                state_obj = raw_dispatch("state", (), {})
                for cam in self._cams_to_poll():
                    img = raw_dispatch("image", (cam,), {})
                    if img is not None:
                        rgb_by_cam[cam] = img
        except Exception:
            return None

        if not rgb_by_cam:
            return None

        at = self._sync_engine_state(state_obj, arm)
        fid = self._next_frame_id()
        self.stats["midmotion_rgb_polls"] += 1
        payload = {
            "frame_id": fid,
            "generation": self._generation,
            "mono_ts": time.monotonic(),
            "sim_step": self._extract_step(state_obj),
            "rgb_by_cam": rgb_by_cam,
            "fk_state": {"at": at, "arm": arm} if at is not None else {"arm": arm},
            "is_heartbeat": bool(is_heartbeat),
        }
        try:
            _, receipt = self._on_rgb_frame_cb(payload)
            return receipt
        except Exception:
            return None

    def _parse_goto_signature(
        self,
        args: tuple,
        kwargs: dict,
    ) -> Tuple[str, Optional[Sequence[float]], Optional[Sequence[float]], dict]:
        """Normalize LIBERO (`goto(xyz, ...)`) and RoboDojo (`goto(arm, xyz, ...)`) signatures."""
        kw = dict(kwargs)
        if self.cfg.benchmark == "robodojo":
            arm = str(args[0]) if len(args) >= 1 else str(kw.get("arm", "left"))
            xyz = args[1] if len(args) >= 2 else kw.get("xyz")
        else:
            arm = "single"
            xyz = args[0] if len(args) >= 1 else kw.get("xyz")
        by = kw.get("by")
        return arm, xyz, by, kw

    def _call_goto_segment(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        seg_xyz: Tuple[float, float, float],
        base_kwargs: Mapping[str, Any],
        grip_override: Optional[Any] = None,
    ) -> Any:
        kw = dict(base_kwargs)
        kw.pop("xyz", None)
        kw.pop("by", None)
        if grip_override is not None:
            kw["grip"] = grip_override
        elif "grip" in kw:
            kw["grip"] = None
        if self.cfg.benchmark == "robodojo":
            kw.pop("arm", None)
            with dispatch_lock:
                return raw_dispatch("goto", (arm, seg_xyz), kw)
        with dispatch_lock:
            return raw_dispatch("goto", (seg_xyz,), kw)

    def _check_wrist_headroom_note(self, arm: str) -> Optional[str]:
        """Wave-6 P1-1 read-only wrist joint limit headroom note (<0.65 rad; called on failure only)."""
        if not self.cfg.enable_wrist_headroom_hint:
            return None
        q = self.engine.q_by_arm.get(arm)
        kin = self.engine.kin_by_arm.get(arm)
        if q is None or kin is None:
            return None
        q_min = getattr(kin, "q_min", None)
        q_max = getattr(kin, "q_max", None)
        if q_min is None or q_max is None or len(q) < 3 or len(q_min) != len(q) or len(q_max) != len(q):
            return None
        # Last 3 revolute joints are the wrist joints on both 7-DoF fr3.urdf and 6-DoF X5A.urdf
        wrist_start = max(0, len(q) - 3)
        headrooms = [
            min(float(q[j] - q_min[j]), float(q_max[j] - q[j]))
            for j in range(wrist_start, len(q))
        ]
        min_hr = min(headrooms)
        if not math.isfinite(min_hr) or min_hr >= float(self.cfg.wrist_headroom_warn_rad):
            return None
        self.stats["wrist_headroom_notes"] += 1
        return (
            f"[sys0_wrist_headroom] wrist joint near limit (headroom={min_hr:.2f} rad < "
            f"{self.cfg.wrist_headroom_warn_rad:.2f}); consider yaw±180° when empty or smaller wrist turn"
        )

    def _annotate_corridor_guard(
        self,
        arm: str,
        move_obj: Any,
        *,
        target_xyz: Optional[Sequence[float]] = None,
        pitch_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
    ) -> Any:
        if move_obj is None:
            return move_obj
        blocked = bool(getattr(move_obj, "blocked", False))
        reached = getattr(move_obj, "reached", True)
        err_mm = float(getattr(move_obj, "err_mm", 0.0) or 0.0)
        lag_mm = float(getattr(move_obj, "lag_mm", 0.0) or 0.0)
        is_obstructed = blocked or (reached is False and max(err_mm, lag_mm) >= 10.0)
        if not is_obstructed:
            # Healthy move: reset stagnation streak in <0.01ms with 0 bytes added!
            self.blocked_inventory.record_progress(arm)
            return move_obj

        notes_list = move_obj.notes if (hasattr(move_obj, "notes") and isinstance(move_obj.notes, list)) else None
        if self.cfg.enable_corridor_obstruction_guard:
            note = self.corridor_tracker.observe_move(arm, move_obj, target_xyz=target_xyz)
            if note and notes_list is not None:
                notes_list.append(note)
                self.stats["corridor_guard_notes"] += 1
        if self.cfg.enable_blocked_inventory:
            inv_note = self.blocked_inventory.record_failure(
                arm,
                f"blocked={blocked} err={err_mm:.0f}mm lag={lag_mm:.0f}mm",
                pose_xyz=target_xyz if target_xyz is not None else getattr(move_obj, "target", None),
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                is_contact_failure=True,
            )
            if inv_note and notes_list is not None:
                notes_list.append(inv_note)
                self.stats["blocked_inventory_notes"] += 1
        hr_note = self._check_wrist_headroom_note(arm)
        if hr_note and notes_list is not None:
            notes_list.append(hr_note)
        return move_obj

    def _maybe_apply_loaded_lift_soft_ramp(
        self,
        arm: str,
        p_cur: np.ndarray,
        p_goal: np.ndarray,
        kwargs: dict,
    ) -> dict:
        """T5o object-agnostic soft-breakaway loaded lift ramp (zero tax on empty/horizontal moves)."""
        if not self.cfg.enable_loaded_lift_soft_breakaway or bool(kwargs.get("dry_run", False)):
            return kwargs
        ch = self.engine.dual_arm.channels.get(arm)
        if ch is None or not ch.is_holding:
            return kwargs
        dz = float(p_goal[2] - p_cur[2])
        horiz = math.hypot(float(p_goal[0] - p_cur[0]), float(p_goal[1] - p_cur[1]))
        if not (
            self.cfg.loaded_lift_min_dz_m <= dz <= self.cfg.loaded_lift_max_dz_m
            and horiz <= self.cfg.loaded_lift_max_horiz_m
        ):
            return kwargs
        out_kw = dict(kwargs)
        if self.cfg.benchmark == "robodojo":
            if "gentle" not in out_kw or out_kw["gentle"] is None:
                out_kw["gentle"] = True
                self.stats["loaded_lift_soft_ramps"] += 1
        else:
            if out_kw.get("speed") is None:
                out_kw["speed"] = float(self.cfg.loaded_lift_speed_mps)
                self.stats["loaded_lift_soft_ramps"] += 1
        return out_kw

    def _probe_nearby_reachable_hint(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        *,
        arm: str,
        p_goal: np.ndarray,
        base_kwargs: Mapping[str, Any],
    ) -> Optional[str]:
        """Probe up to 5 zero-step `dry_run=True` nearby alternatives on `NotExecuted` (<5ms).

        Includes empty-hand Rz(pi) parallel-jaw symmetry (`yaw±180°`) FIRST when not holding
        (strictly on `NotExecuted`, NEVER hijacking reachable `0°` grasps per T5n-RD1a).
        """
        if not self.cfg.enable_ik_unreachable_hint:
            return None
        gx, gy, gz = float(p_goal[0]), float(p_goal[1]), float(p_goal[2])
        cur_pitch = base_kwargs.get("pitch")
        cur_yaw = base_kwargs.get("yaw")
        ch = self.engine.dual_arm.channels.get(arm)
        is_holding = bool(ch.is_holding) if ch is not None else False

        # Tuple: (label, xyz, pitch_override, yaw_override)
        probes: List[Tuple[str, Tuple[float, float, float], Optional[float], Optional[float]]] = []
        if not is_holding:
            yaw_base = 0.0 if cur_yaw is None else float(cur_yaw)
            yaw_flip = ((yaw_base + 180.0 + 180.0) % 360.0) - 180.0
            probes.append((f"yaw={yaw_flip:.0f}(Rz180)", (gx, gy, gz), None if cur_pitch is None else float(cur_pitch), yaw_flip))
        probes.extend(
            [
                ("pitch=65", (gx, gy, gz), 65.0, None),
                ("pitch=45", (gx, gy, gz), 45.0, None),
                ("z+4cm", (gx, gy, gz + 0.04), None if cur_pitch is None else float(cur_pitch), None),
                ("retract+4cm", (gx * 0.88, gy * 0.88, gz + 0.04), 65.0, None),
            ]
        )
        found: List[str] = []
        for label, probe_xyz, probe_pitch, probe_yaw in probes:
            if (
                probe_yaw is None
                and cur_pitch is not None
                and probe_pitch is not None
                and abs(float(cur_pitch) - probe_pitch) < 5.0
                and "z+" not in label
                and "retract" not in label
            ):
                continue
            kw = dict(base_kwargs)
            kw.pop("xyz", None)
            kw.pop("by", None)
            kw.pop("arm", None)
            kw["dry_run"] = True
            if probe_pitch is not None:
                kw["pitch"] = probe_pitch
            if probe_yaw is not None:
                kw["yaw"] = probe_yaw
            try:
                with dispatch_lock:
                    probe_args = (arm, probe_xyz) if self.cfg.benchmark == "robodojo" else (probe_xyz,)
                    res = raw_dispatch("goto", probe_args, kw)
                if bool(getattr(res, "reached", False)):
                    found.append(label)
                    if probe_yaw is not None:
                        self.stats["yaw_flip_probes_ok"] += 1
                    if len(found) >= 2:
                        break
            except Exception:
                continue
        if not found:
            return None
        self.stats["ik_unreachable_hints"] += 1
        return (
            f"[sys0_ik_hint] nearby reachable alternative(s) (0-step dry_run): {', '.join(found)}; "
            "adjust yaw/pitch/clearance instead of calling home()"
        )

    def _dispatch_preemptible_goto(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """Execute `goto` with T5o loaded lift soft-breakaway, T4j corridor guard & optional preemption."""
        if bool(kwargs.get("dry_run", False)):
            with dispatch_lock:
                return raw_dispatch("goto", args, kwargs)

        arm, xyz, by, kw = self._parse_goto_signature(args, kwargs)
        cur_at: Optional[Tuple[float, float, float]] = None
        if self.cfg.enable_loaded_lift_soft_breakaway or (
            self.cfg.enable_segmented_preempt and self.cfg.benchmark != "robodojo"
        ):
            try:
                with dispatch_lock:
                    st0 = raw_dispatch("state", (), {})
                cur_at = self._sync_engine_state(st0, arm)
            except Exception:
                cur_at = None

        p_goal_est: Optional[np.ndarray] = None
        eff_kwargs = kwargs
        if cur_at is not None:
            p_cur = np.asarray(cur_at, dtype=np.float64)
            p_goal = (
                np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
                if xyz is not None
                else p_cur.copy()
            )
            if by is not None:
                p_goal = p_goal + np.asarray([float(by[0]), float(by[1]), float(by[2])], dtype=np.float64)
            if np.all(np.isfinite(p_goal)):
                p_goal_est = p_goal
                eff_kwargs = self._maybe_apply_loaded_lift_soft_ramp(arm, p_cur, p_goal, kwargs)
                kw = dict(eff_kwargs)

        # On RoboDojo, HexaShell `motion=v2` relies on an uninterrupted trapezoidal cruise profile
        # across the table (chopping adds ramp+settle tax with zero dynamic-teleport benefit).
        if (
            not self.cfg.enable_segmented_preempt
            or self.cfg.benchmark == "robodojo"
            or self._on_rgb_frame_cb is None
            or (self._is_tracking_armed_fn is not None and not self._is_tracking_armed_fn())
            or bool(eff_kwargs.get("contact", False))
            or bool(eff_kwargs.get("gentle", False))
            or cur_at is None
            or p_goal_est is None
        ):
            try:
                with dispatch_lock:
                    mv = raw_dispatch("goto", args, eff_kwargs)
            except Exception as exc:
                if (
                    p_goal_est is not None
                    and getattr(exc, "kind", None) == "NotExecuted"
                    and hasattr(exc, "text")
                ):
                    exc_low = str(getattr(exc, "text", "")).lower()
                    if "stretched almost straight now" in exc_low:
                        self.stats["ik_unreachable_hints"] += 1
                        hint = (
                            "[sys0_ik_hint] elbow is locked near straight by arm controller; "
                            "after recovering with home(), re-approach with a slightly closer XY or "
                            "tilted pitch (60-75 deg) to avoid re-entering full extension"
                        )
                    else:
                        hint = self._probe_nearby_reachable_hint(
                            raw_dispatch,
                            dispatch_lock,
                            arm=arm,
                            p_goal=p_goal_est,
                            base_kwargs=kw,
                        )
                    extra_lines: List[str] = []
                    if hint:
                        extra_lines.append(hint)
                    if self.cfg.enable_blocked_inventory:
                        inv_note = self.blocked_inventory.record_failure(
                            arm,
                            str(getattr(exc, "text", "")),
                            pose_xyz=p_goal_est,
                            pitch_deg=kw.get("pitch"),
                            yaw_deg=kw.get("yaw"),
                            reachable_hint=hint,
                            is_contact_failure=True,
                        )
                        if inv_note:
                            self.stats["blocked_inventory_notes"] += 1
                            extra_lines.append(inv_note)
                    hr_note = self._check_wrist_headroom_note(arm)
                    if hr_note:
                        extra_lines.append(hr_note)
                    if extra_lines:
                        new_text = f"{exc.text}\n  " + "\n  ".join(extra_lines)
                        exc.text = new_text
                        exc.args = (new_text,)
                raise
            return self._annotate_corridor_guard(
                arm,
                mv,
                target_xyz=p_goal_est,
                pitch_deg=kw.get("pitch"),
                yaw_deg=kw.get("yaw"),
            )

        p_cur = np.asarray(cur_at, dtype=np.float64)
        p_goal = p_goal_est.copy()
        dist_m = float(np.linalg.norm(p_goal - p_cur))
        horiz_m = float(math.hypot(float(p_goal[0] - p_cur[0]), float(p_goal[1] - p_cur[1])))
        # Never split normal <22cm moves or pure vertical descents/lifts (avoids redundant settle stops!)
        if dist_m < self.cfg.segment_min_trigger_m or horiz_m < self.cfg.segment_min_horiz_m:
            with dispatch_lock:
                mv = raw_dispatch("goto", args, eff_kwargs)
            return self._annotate_corridor_guard(arm, mv, target_xyz=p_goal)

        n_segs = min(self.cfg.max_segments, max(2, int(math.ceil(dist_m / max(0.03, self.cfg.segment_length_m)))))
        self.stats["segmented_gotos"] += 1

        # Keep Sys0 shared_state synced to active target for sub-ms hot_swap math
        if arm in self.engine.dual_arm.channels:
            ch = self.engine.dual_arm.channels[arm]
            prev_rpy = ch.actual_tcp[3:6] if len(ch.actual_tcp) >= 6 else (0.0, 0.0, 0.0)
            goal6 = (float(p_goal[0]), float(p_goal[1]), float(p_goal[2]), prev_rpy[0], prev_rpy[1], prev_rpy[2])
            ch.shared_state.hot_swap(goal6, phase_name="live_goto_cruise", respect_commit_lock=False)

        orig_grip = kw.get("grip")
        total_steps = 0
        accumulated_notes: List[str] = []
        last_move = None
        for seg_idx in range(n_segs):
            # Recompute smooth linear interpolation from current live position to (possibly hot-swapped) goal
            rem_segs = n_segs - seg_idx
            frac = 1.0 / float(rem_segs)
            seg_pt = p_cur + frac * (p_goal - p_cur)
            seg_xyz = (float(seg_pt[0]), float(seg_pt[1]), float(seg_pt[2]))
            # Send grip only on first segment (open on approach) or last segment (close)
            grip_arg = None
            if orig_grip is not None:
                is_open_cmd = (isinstance(orig_grip, str) and orig_grip.lower() == "open") or (
                    isinstance(orig_grip, (int, float)) and float(orig_grip) > 0.5
                )
                if (is_open_cmd and seg_idx == 0) or ((not is_open_cmd) and seg_idx == n_segs - 1):
                    grip_arg = orig_grip

            last_move = self._call_goto_segment(
                raw_dispatch,
                dispatch_lock,
                arm=arm,
                seg_xyz=seg_xyz,
                base_kwargs=kw,
                grip_override=grip_arg,
            )
            total_steps += int(getattr(last_move, "steps", 0) or 0)
            at_now = getattr(last_move, "at", None)
            if at_now is not None and len(at_now) >= 3:
                p_cur = np.asarray([float(at_now[0]), float(at_now[1]), float(at_now[2])], dtype=np.float64)

            # Stop immediately if HexaShell reported blocked/dropped/not reached
            if bool(getattr(last_move, "blocked", False)) or bool(getattr(last_move, "dropped", False)):
                break

            # Between segments: poll live pure-RGB monitor for dynamic target shift / sudden obstacle!
            if seg_idx < n_segs - 1:
                receipt = self._poll_pure_rgb_monitor(raw_dispatch, dispatch_lock, arm=arm)
                if receipt is not None and bool(getattr(receipt, "accepted", False)):
                    action_taken = str(getattr(receipt, "action_taken", "") or "")
                    if action_taken == "hot_swap":
                        res_goal = getattr(receipt, "residual_goal", None)
                        if res_goal is not None and len(res_goal) >= 3:
                            p_goal = np.asarray([float(res_goal[0]), float(res_goal[1]), float(res_goal[2])], dtype=np.float64)
                            self.stats["midmotion_hot_swaps"] += 1
                            accumulated_notes.append(
                                f"[sys0_preempt] mid-flight hot_swap chase -> ({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
                            )
                    elif action_taken == "abort_replan":
                        self.stats["midmotion_aborts"] += 1
                        accumulated_notes.append(
                            f"[sys0_preempt] aborted remaining {n_segs - 1 - seg_idx} segment(s) for replan: "
                            f"{getattr(receipt, 'reason', 'disturbance')}"
                        )
                        if hasattr(last_move, "reached"):
                            try:
                                last_move.reached = False
                            except Exception:
                                pass
                        break

        if last_move is not None:
            if hasattr(last_move, "steps"):
                try:
                    last_move.steps = total_steps
                except Exception:
                    pass
            if accumulated_notes and hasattr(last_move, "notes") and isinstance(last_move.notes, list):
                last_move.notes.extend(accumulated_notes)
        return self._annotate_corridor_guard(arm, last_move, target_xyz=p_goal)

    def _make_refused_grip(
        self,
        *,
        arm: str,
        note: str,
        steps_left: Optional[int] = None,
        holding: bool = False,
        opening: float = 1.0,
    ) -> Any:
        """Build a 100% wire-compatible HexaShell `Grip` object (0 extra steps).

        Prevents `AttributeError: 'Waited' object has no attribute 'holding'` when System-2
        inspects `g.holding` right after a Pre-Close or Release-Floor interception.
        """
        if self.cfg.benchmark == "robodojo":
            from hexashell.robot.results import Grip as RdGrip

            return RdGrip(
                arm=arm,
                opening=float(opening),
                width_m=0.03 if holding else 0.089,
                holding=bool(holding),
                steps=0,
                goal=0.0 if holding else 1.0,
                steps_left=steps_left,
                notes=[note],
                refused=True,
            )
        from hexashell.benches.results import Grip as BenchGrip

        return BenchGrip(
            opening=float(opening),
            width_m=0.03 if holding else 0.08,
            holding=bool(holding),
            goal=0.0 if holding else 1.0,
            steps=0,
            steps_left=steps_left,
            notes=[note],
        )

    def _dispatch_gripper(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """Run Pre-Close / Pre-Open commit-time gate before locking into gripper, plus D17 backoff."""
        if self.cfg.benchmark == "robodojo":
            arm = str(args[0]) if len(args) >= 1 else str(kwargs.get("arm", "left"))
            opening = args[1] if len(args) >= 2 else kwargs.get("opening", "close")
        else:
            arm = "single"
            opening = args[0] if len(args) >= 1 else kwargs.get("opening", "close")

        is_close = (isinstance(opening, str) and opening.lower() == "close") or (
            isinstance(opening, (int, float)) and float(opening) <= 0.05
        )
        is_open = (isinstance(opening, str) and opening.lower() == "open") or (
            isinstance(opening, (int, float)) and float(opening) >= 0.50
        )

        # Wave-5 <1ms Cached-Support Release Floor guard (prevents accidental high mid-air release):
        # Strictly passive unless `get_support_surface_z_fn` returns a known local surface Z at (x, y);
        # once-only per-pose rule guarantees intentional elevated drops are NEVER deadlocked.
        if (
            is_open
            and self.cfg.enable_release_floor_guard
            and self._get_support_surface_z_fn is not None
        ):
            try:
                with dispatch_lock:
                    st_open = raw_dispatch("state", (), {})
                at_open = self._sync_engine_state(st_open, arm)
                ch_open = self.engine.dual_arm.channels.get(arm)
                is_holding_now = bool(ch_open.is_holding) if ch_open is not None else False
                if is_holding_now and at_open is not None:
                    cur_xy_open = (float(at_open[0]), float(at_open[1]))
                    prev_rf_xy = self._last_release_floor_xy_by_arm.get(arm)
                    skip_rf = False
                    if prev_rf_xy is not None:
                        if math.hypot(cur_xy_open[0] - prev_rf_xy[0], cur_xy_open[1] - prev_rf_xy[1]) <= 0.035:
                            skip_rf = True
                            self._last_release_floor_xy_by_arm.pop(arm, None)
                        else:
                            self._last_release_floor_xy_by_arm.pop(arm, None)
                    if not skip_rf:
                        sup_z = self._get_support_surface_z_fn(cur_xy_open)
                        if sup_z is not None and math.isfinite(float(sup_z)):
                            clearance_m = float(at_open[2]) - float(sup_z)
                            if clearance_m > float(self.cfg.release_floor_max_height_m):
                                self.stats["release_floor_guards"] += 1
                                self._last_release_floor_xy_by_arm[arm] = cur_xy_open
                                note = (
                                    f"[sys0_release_floor] arm is {clearance_m*100:.1f}cm above cached support "
                                    f"(z={float(sup_z):.3f}) while holding; descend before opening "
                                    "(opening again here will release)"
                                )
                                return self._make_refused_grip(
                                    arm=arm,
                                    note=note,
                                    holding=True,
                                    opening=0.25,
                                )
            except Exception:
                pass

        # Pre-Close / Pre-Open visual check BEFORE entering commit_lock:
        # 1) Once-only per-pose rule (mirrors HexaShell driver.py "refused once; closing again closes"):
        #    if System-2 explicitly retries gripper("close") within 3.5cm of an already-intercepted
        #    or already-chased pose, obey System-2 immediately so false visual jumps can NEVER loop!
        # 2) Otherwise consume any fresh pending receipt caught by post-goto monitoring, or poll 1 frame.
        chase_note = ""
        cur_xy_pre: Optional[Tuple[float, float]] = None
        skip_gate_retry = False
        if is_close:
            try:
                with dispatch_lock:
                    st_chk = raw_dispatch("state", (), {})
                at_chk = self._sync_engine_state(st_chk, arm)
                if at_chk is not None:
                    cur_xy_pre = (float(at_chk[0]), float(at_chk[1]))
                    prev_xy = self._last_pre_close_xy_by_arm.get(arm)
                    if prev_xy is not None:
                        d_retry = math.hypot(cur_xy_pre[0] - prev_xy[0], cur_xy_pre[1] - prev_xy[1])
                        if d_retry <= 0.035:
                            skip_gate_retry = True
                            self._last_pre_close_xy_by_arm.pop(arm, None)
                        elif d_retry >= 0.05:
                            self._last_pre_close_xy_by_arm.pop(arm, None)
            except Exception:
                pass

        if (
            self.cfg.enable_pre_commit_gate
            and self.cfg.benchmark != "robodojo"
            and is_close
            and (not skip_gate_retry)
            and (self._consume_pending_receipt_fn is not None or self._on_rgb_frame_cb is not None)
        ):
            receipt = None
            if self._consume_pending_receipt_fn is not None:
                try:
                    receipt = self._consume_pending_receipt_fn()
                except Exception:
                    receipt = None
            if receipt is None and self._on_rgb_frame_cb is not None:
                receipt = self._poll_pure_rgb_monitor(raw_dispatch, dispatch_lock, arm=arm)

            if receipt is not None and bool(getattr(receipt, "accepted", False)):
                action_taken = str(getattr(receipt, "action_taken", "") or "")
                res_goal = getattr(receipt, "residual_goal", None)

                # Wave-2 One-Shot Pre-Close / Pre-Open Chase (D01 / D02 2.5–12cm shift):
                # Re-align directly over the displaced target BEFORE closing/opening in the SAME call!
                if (
                    action_taken == "hot_swap"
                    and self.cfg.enable_pre_commit_chase
                    and res_goal is not None
                    and len(res_goal) >= 2
                ):
                    try:
                        with dispatch_lock:
                            st_pre = raw_dispatch("state", (), {})
                        cur_at = self._sync_engine_state(st_pre, arm)
                        if cur_at is not None:
                            nx, ny = float(res_goal[0]), float(res_goal[1])
                            cx, cy, cz = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
                            pdist = math.hypot(nx - cx, ny - cy)
                            if (
                                math.isfinite(pdist)
                                and self.cfg.chase_min_disp_m <= pdist <= self.cfg.chase_max_disp_m
                            ):
                                z_clear = cz + float(self.cfg.chase_clearance_lift_m)
                                # 2-leg smooth chase (diagonal lift-shift -> vertical descend) saves ~12 steps vs 3-leg!
                                self._call_goto_segment(
                                    raw_dispatch,
                                    dispatch_lock,
                                    arm=arm,
                                    seg_xyz=(nx, ny, z_clear),
                                    base_kwargs={},
                                )
                                self._call_goto_segment(
                                    raw_dispatch,
                                    dispatch_lock,
                                    arm=arm,
                                    seg_xyz=(nx, ny, cz),
                                    base_kwargs={},
                                )
                                self.stats["pre_commit_chase_swaps"] += 1
                                self._last_pre_close_xy_by_arm[arm] = (nx, ny)
                                chase_note = (
                                    f"[sys0_pre_commit_chase] shifted {pdist*100:.1f}cm to "
                                    f"({nx:.3f}, {ny:.3f}, {cz:.3f}) before gripper({opening!r})"
                                )
                    except Exception:
                        # Fail safe: abort close cleanly returning a wire-safe Grip(holding=False)
                        self.stats["pre_commit_intercepts"] += 1
                        if cur_xy_pre is not None:
                            self._last_pre_close_xy_by_arm[arm] = cur_xy_pre
                        return self._make_refused_grip(
                            arm=arm,
                            note=(
                                f"[sys0_pre_commit_gate] chase unreachable before gripper({opening!r}); "
                                "replan needed (closing again here will close)"
                            ),
                        )

                elif action_taken == "abort_replan":
                    self.stats["pre_commit_intercepts"] += 1
                    if is_close and cur_xy_pre is not None:
                        self._last_pre_close_xy_by_arm[arm] = cur_xy_pre
                    res_hint = ""
                    if res_goal is not None and len(res_goal) >= 2:
                        res_hint = f" (observed_new_xy=({float(res_goal[0]):.3f}, {float(res_goal[1]):.3f}))"
                    note = (
                        f"[sys0_pre_commit_gate] disturbance before gripper({opening!r}): "
                        f"{getattr(receipt, 'reason', '')}{res_hint} (closing again here will close)"
                    )
                    if is_close:
                        return self._make_refused_grip(arm=arm, note=note)
                    with dispatch_lock:
                        out = raw_dispatch("gripper", args, kwargs)
                    if hasattr(out, "notes") and isinstance(out.notes, list):
                        out.notes.append(note)
                    return out

        with dispatch_lock:
            res = raw_dispatch("gripper", args, kwargs)
        if is_close:
            self._last_pre_close_xy_by_arm.pop(arm, None)
        if chase_note and hasattr(res, "notes") and isinstance(res.notes, list):
            res.notes.append(chase_note)

        # Clear any stale pending preempt receipt immediately on successful grasp (`holding=True`)
        if is_close and getattr(res, "holding", None) is True and self._consume_pending_receipt_fn is not None:
            try:
                self._consume_pending_receipt_fn()
            except Exception:
                pass
        # D17 consecutive grasp-failure backoff + Wave-6 stagnation tracking
        if is_close:
            holding = getattr(res, "holding", None)
            if holding is True:
                self.blocked_inventory.record_progress(arm)
                if self.cfg.enable_d17_grasp_backoff:
                    self.engine.preempt_engine.record_grasp_outcome(arm, succeeded=True)
            elif holding is False:
                if self.cfg.enable_blocked_inventory:
                    ch_g = self.engine.dual_arm.channels.get(arm)
                    pose_g = ch_g.actual_tcp[:3] if ch_g is not None else None
                    inv_g = self.blocked_inventory.record_failure(
                        arm,
                        "empty_grasp_miss",
                        pose_xyz=pose_g,
                        is_contact_failure=True,
                    )
                    if inv_g and hasattr(res, "notes") and isinstance(res.notes, list):
                        res.notes.append(inv_g)
                        self.stats["blocked_inventory_notes"] += 1
                if self.cfg.enable_d17_grasp_backoff:
                    wait_steps, retract_z = self.engine.preempt_engine.record_grasp_outcome(arm, succeeded=False)
                    if wait_steps >= 24:
                        self.stats["d17_backoffs"] += 1
                        if hasattr(res, "notes") and isinstance(res.notes, list):
                            res.notes.append(
                                f"[sys0_d17_backoff] consecutive grasp failure detected; "
                                f"recommend +{retract_z*100:.0f}cm lift & ~{wait_steps} step settle before retry"
                            )
        return res

    @staticmethod
    def _resolve_both_target_xyz(
        spec: Mapping[str, Any],
        cur_at: Optional[Tuple[float, float, float]],
    ) -> Optional[Tuple[float, float, float]]:
        xyz = spec.get("xyz")
        by = spec.get("by")
        if xyz is not None and len(xyz) >= 3:
            px, py, pz = float(xyz[0]), float(xyz[1]), float(xyz[2])
        elif cur_at is not None:
            px, py, pz = float(cur_at[0]), float(cur_at[1]), float(cur_at[2])
        else:
            return None
        if by is not None and len(by) >= 3:
            px += float(by[0])
            py += float(by[1])
            pz += float(by[2])
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            return None
        return (px, py, pz)

    @staticmethod
    def _run_arm_spec_sequential(
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        arm: str,
        spec: Mapping[str, Any],
    ) -> Any:
        if set(spec.keys()) == {"grip"}:
            with dispatch_lock:
                return raw_dispatch("gripper", (arm, spec["grip"]), {})
        kw = dict(spec)
        xyz = kw.pop("xyz", None)
        args = (arm, xyz) if xyz is not None else (arm,)
        with dispatch_lock:
            return raw_dispatch("goto", args, kw)

    @staticmethod
    def _make_both_result(left_res: Any, right_res: Any) -> Any:
        steps = int(getattr(left_res, "steps", 0) or 0) + int(getattr(right_res, "steps", 0) or 0)
        steps_left = getattr(right_res, "steps_left", None)
        if steps_left is None:
            steps_left = getattr(left_res, "steps_left", None)
        from hexashell.robot.results import Both as RobotBoth

        return RobotBoth(left=left_res, right=right_res, steps=steps, steps_left=steps_left)

    def _dispatch_both(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """RoboDojo `both()` with live-joint K=4 homotopy recovery & safe sequential fallback."""
        self.stats["both_calls"] += 1
        try:
            with dispatch_lock:
                return raw_dispatch("both", args, kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            is_arm_clash = ("come within" in msg or "each other" in msg)
            left_spec = kwargs.get("left") if "left" in kwargs else (args[0] if len(args) >= 1 else None)
            right_spec = kwargs.get("right") if "right" in kwargs else (args[1] if len(args) >= 2 else None)
            if not (self.cfg.enable_bimanual_k4_recovery and is_arm_clash):
                if (
                    self.cfg.enable_ik_unreachable_hint
                    and getattr(exc, "kind", None) == "NotExecuted"
                    and hasattr(exc, "text")
                ):
                    try:
                        with dispatch_lock:
                            st_ik = raw_dispatch("state", (), {})
                    except Exception:
                        st_ik = None
                    hints: List[str] = []
                    for arm_name, sp in (("left", left_spec), ("right", right_spec)):
                        if not isinstance(sp, Mapping) or set(sp.keys()) == {"grip"}:
                            continue
                        if arm_name in msg or ("left" not in msg and "right" not in msg):
                            cur_a = self._sync_engine_state(st_ik, arm_name) if st_ik is not None else None
                            tgt_a = self._resolve_both_target_xyz(sp, cur_a)
                            h = None
                            if tgt_a is not None:
                                h = self._probe_nearby_reachable_hint(
                                    raw_dispatch,
                                    dispatch_lock,
                                    arm=arm_name,
                                    p_goal=np.asarray(tgt_a, dtype=np.float64),
                                    base_kwargs=sp,
                                )
                                if h:
                                    hints.append(f"({arm_name}) {h}")
                            if self.cfg.enable_blocked_inventory:
                                inv_b = self.blocked_inventory.record_failure(
                                    arm_name,
                                    str(getattr(exc, "text", "")),
                                    pose_xyz=tgt_a,
                                    pitch_deg=sp.get("pitch"),
                                    yaw_deg=sp.get("yaw"),
                                    reachable_hint=h,
                                    is_contact_failure=True,
                                )
                                if inv_b:
                                    self.stats["blocked_inventory_notes"] += 1
                                    hints.append(f"({arm_name}) {inv_b}")
                            hr_b = self._check_wrist_headroom_note(arm_name)
                            if hr_b:
                                hints.append(f"({arm_name}) {hr_b}")
                    if hints:
                        new_text = f"{exc.text}\n  " + "\n  ".join(hints)
                        exc.text = new_text
                        exc.args = (new_text,)
                raise
            if not (isinstance(left_spec, Mapping) and isinstance(right_spec, Mapping)):
                raise

            # Sync live arm TCP + joint angles before planning K=4 collision-free homotopy
            l_cur: Optional[Tuple[float, float, float]] = None
            r_cur: Optional[Tuple[float, float, float]] = None
            try:
                with dispatch_lock:
                    st_now = raw_dispatch("state", (), {})
                l_cur = self._sync_engine_state(st_now, "left")
                r_cur = self._sync_engine_state(st_now, "right")
            except Exception:
                pass

            l_xyz = self._resolve_both_target_xyz(left_spec, l_cur)
            r_xyz = self._resolve_both_target_xyz(right_spec, r_cur)
            if (
                l_xyz is not None
                and r_xyz is not None
                and "left" in self.engine.kin_by_arm
                and "right" in self.engine.kin_by_arm
            ):
                l_rpy = self.engine.dual_arm.get_channel("left").actual_tcp[3:6]
                r_rpy = self.engine.dual_arm.get_channel("right").actual_tcp[3:6]
                k4 = self.engine.both(
                    (l_xyz[0], l_xyz[1], l_xyz[2], float(l_rpy[0]), float(l_rpy[1]), float(l_rpy[2])),
                    (r_xyz[0], r_xyz[1], r_xyz[2], float(r_rpy[0]), float(r_rpy[1]), float(r_rpy[2])),
                )
                if (
                    k4.ok
                    and k4.left_plan
                    and k4.right_plan
                    and k4.left_plan.joint_waypoints
                    and k4.right_plan.joint_waypoints
                ):
                    mid_ql = k4.left_plan.joint_waypoints[len(k4.left_plan.joint_waypoints) // 2]
                    mid_qr = k4.right_plan.joint_waypoints[len(k4.right_plan.joint_waypoints) // 2]
                    mid_pl, _ = self.engine.kin_by_arm["left"].fk_tcp(mid_ql)
                    mid_pr, _ = self.engine.kin_by_arm["right"].fk_tcp(mid_qr)
                    via_l = dict(left_spec)
                    via_r = dict(right_spec)
                    via_l["xyz"] = (float(mid_pl[0]), float(mid_pl[1]), float(mid_pl[2]))
                    via_r["xyz"] = (float(mid_pr[0]), float(mid_pr[1]), float(mid_pr[2]))
                    via_l.pop("by", None)
                    via_r.pop("by", None)
                    # Never fire grip open/close prematurely at the midpoint waypoint!
                    via_l.pop("grip", None)
                    via_r.pop("grip", None)
                    final_l = dict(left_spec)
                    final_r = dict(right_spec)
                    final_l["xyz"] = l_xyz
                    final_r["xyz"] = r_xyz
                    final_l.pop("by", None)
                    final_r.pop("by", None)
                    try:
                        with dispatch_lock:
                            raw_dispatch(
                                "both",
                                (),
                                {"left": via_l, "right": via_r, "together": bool(kwargs.get("together", True))},
                            )
                            res = raw_dispatch(
                                "both",
                                (),
                                {"left": final_l, "right": final_r, "together": bool(kwargs.get("together", False))},
                            )
                        self.stats["k4_recoveries"] += 1
                        return res
                    except Exception:
                        pass

            # Fail-safe sequential fallback if K=4 2-leg still clashes (e.g. target endpoints <8cm apart).
            # Use absolute resolved xyz specs when available so `by=` is never double-applied after a via leg.
            fb_left = dict(left_spec)
            fb_right = dict(right_spec)
            if l_xyz is not None and "xyz" not in fb_left:
                fb_left["xyz"] = l_xyz
                fb_left.pop("by", None)
            if r_xyz is not None and "xyz" not in fb_right:
                fb_right["xyz"] = r_xyz
                fb_right.pop("by", None)
            res_l = self._run_arm_spec_sequential(raw_dispatch, dispatch_lock, "left", fb_left)
            res_r = self._run_arm_spec_sequential(raw_dispatch, dispatch_lock, "right", fb_right)
            self.stats["k4_sequential_fallbacks"] += 1
            return self._make_both_result(res_l, res_r)

    def wrap_dispatch(
        self,
        raw_dispatch: Callable[[str, tuple, dict], Any],
        dispatch_lock: Any,
    ) -> Callable[[str, tuple, dict], Any]:
        """Return a wrapped `dispatch(name, args, kwargs)` activating live System-0 control."""

        def _wrapped(name: str, args: tuple, kwargs: dict) -> Any:
            op = str(name or "").strip().lower()
            if op == "goto":
                return self._dispatch_preemptible_goto(raw_dispatch, dispatch_lock, args, kwargs)
            if op == "gripper":
                return self._dispatch_gripper(raw_dispatch, dispatch_lock, args, kwargs)
            if op == "both" and self.cfg.benchmark == "robodojo":
                return self._dispatch_both(raw_dispatch, dispatch_lock, args, kwargs)
            with dispatch_lock:
                return raw_dispatch(name, args, kwargs)

        return _wrapped
