"""Live HexaShell Pure-RGB Hook wiring `EpisodeThingCache`, `FrameValidityGate`, and `PureRGBMotionMonitor`.

Zero simulator depth, zero simulator GT, zero modifications to upstream `hexashell/`:
- Reads ONLY calibrated pure-RGB frames (`image`), `Camera`, and FK-predicted `RobotPixels`
  (`robot`/`parts`) from HexaShell `session.host`.
- Automatically populates `EpisodeThingCache` whenever `robot.measure(...)` returns a `Thing`.
- Automatically arms `PureRGBMotionMonitor` before non-contact `goto(...)` (`async_cruise`)
  and validates live pure-RGB frames through the 4-item `FrameValidityGate` (D07–D11):
  - Rejects D08 blackout/low-variance, D09 global exposure jump, D10/D11 frozen frames, and
    D07 viewpoint shifts (invalidating stale caches on frozen/viewpoint frames).
  - Emits pure-RGB `PreemptSignal` (`obstacle_provenance="pure_rgb_triangulation"`) when a
    tracked target moves beyond threshold during non-`commit_lock` motion.
- Exports transparent telemetry counters for `result.json` audit verification.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .motion_monitor import FrameValidityReport, PureRGBMotionMonitor
from .types import ArmName, FrameEnvelope, PreemptSignal


def _extract_host_pure_rgb(
    host: Any, preferred_cams: Sequence[str] = ("agentview", "head")
) -> Tuple[Optional[str], Optional[np.ndarray], Optional[Any], Optional[np.ndarray], Optional[Tuple[float, float, float]]]:
    """Safely extract `(cam_name, rgb_uint8, camera_model, robot_mask, tcp_xyz)` from a HexaShell host.

    Strictly pure RGB + FK only; never accesses any depth buffer.
    """
    if host is None:
        return None, None, None, None, None

    cam_name: Optional[str] = None
    rgb: Optional[np.ndarray] = None
    camera: Any = None
    robot_mask: Optional[np.ndarray] = None
    tcp_xyz: Optional[Tuple[float, float, float]] = None

    # 1. LIBERO-Pro 2.0 / ArmHost style (`host.views()` -> dict[cam, Shot(image, camera, robot/parts)])
    views_fn = getattr(host, "views", None)
    if callable(views_fn):
        try:
            vmap = views_fn()
            if isinstance(vmap, Mapping) and vmap:
                for c in preferred_cams:
                    if c in vmap:
                        cam_name = c
                        break
                if cam_name is None:
                    cam_name = next(iter(vmap.keys()))
                shot = vmap[cam_name]
                img = getattr(shot, "image", None)
                if img is not None:
                    rgb = np.asarray(img, dtype=np.uint8)[:, :, :3]
                camera = getattr(shot, "camera", None)
                rm = getattr(shot, "robot", None)
                if rm is None and getattr(shot, "parts", None) is not None:
                    rm = np.asarray(shot.parts) > 0
                if rm is not None:
                    robot_mask = np.asarray(rm, dtype=bool)
        except Exception:
            pass

    # 2. RoboDojo `RobotHost` style (`host.pictures_now()` + `host.cameras_now()`)
    if rgb is None:
        pics_fn = getattr(host, "pictures_now", None)
        cams_fn = getattr(host, "cameras_now", None)
        if callable(pics_fn):
            try:
                pmap = pics_fn()
                if isinstance(pmap, Mapping) and pmap:
                    for c in preferred_cams:
                        if c in pmap and pmap[c] is not None:
                            cam_name = c
                            break
                    if cam_name is None:
                        cam_name = next((k for k, v in pmap.items() if v is not None), None)
                    if cam_name is not None:
                        rgb = np.asarray(pmap[cam_name], dtype=np.uint8)[:, :, :3]
                        if callable(cams_fn):
                            cmap = cams_fn([cam_name])
                            if isinstance(cmap, Mapping):
                                camera = cmap.get(cam_name)
            except Exception:
                pass
        # Optional FK robot mask from Scene.views()
        scene = getattr(host, "scene", None)
        if scene is not None and cam_name is not None and robot_mask is None:
            try:
                sv = scene.views().get(cam_name)
                if sv is not None and getattr(sv, "robot", None) is not None:
                    robot_mask = np.asarray(sv.robot, dtype=bool)
            except Exception:
                pass

    # 3. Extract current FK TCP position if available
    try:
        if hasattr(host, "_tcp") and callable(host._tcp):
            t = np.asarray(host._tcp(), dtype=np.float64)
            if t.shape == (4, 4):
                tcp_xyz = (float(t[0, 3]), float(t[1, 3]), float(t[2, 3]))
        elif hasattr(host, "snap") and getattr(host.snap, "arms", None):
            arm_r = next(iter(host.snap.arms.values()))
            fl = np.asarray(arm_r.flange, dtype=np.float64)
            if fl.shape == (4, 4):
                tcp_xyz = (float(fl[0, 3]), float(fl[1, 3]), float(fl[2, 3]))
    except Exception:
        pass

    return cam_name, rgb, camera, robot_mask, tcp_xyz


def _extract_goto_xyz_and_arm(args: tuple, kwargs: dict, default_arm: ArmName) -> Tuple[Optional[Tuple[float, float, float]], ArmName]:
    arm: ArmName = default_arm
    xyz = kwargs.get("xyz")
    if len(args) >= 2 and isinstance(args[0], str):
        a_str = args[0].strip().lower()
        if a_str in ("left", "right"):
            arm = a_str  # type: ignore[assignment]
        if xyz is None:
            xyz = args[1]
    elif len(args) >= 1 and not isinstance(args[0], str) and xyz is None:
        xyz = args[0]
    if isinstance(xyz, (list, tuple, np.ndarray)) and len(xyz) >= 3:
        try:
            return (float(xyz[0]), float(xyz[1]), float(xyz[2])), arm
        except Exception:
            return None, arm
    return None, arm


class LiveSimSys1Hook:
    """Zero-intrusion pure-RGB runtime hook connecting HexaShell dispatch to System-1 & Perception."""

    def __init__(
        self,
        motion_monitor: PureRGBMotionMonitor,
        perception_facade: Any = None,
        *,
        on_preempt: Optional[Callable[[PreemptSignal], Any]] = None,
        benchmark: str = "liberopro2",
        enable_motion_monitor: bool = True,
    ) -> None:
        self.motion_monitor = motion_monitor
        self.perception_facade = perception_facade
        self.on_preempt = on_preempt
        self.benchmark = str(benchmark or "liberopro2").strip().lower()
        self.enable_motion_monitor = bool(enable_motion_monitor)
        self._preferred_cams = ("agentview", "head") if self.benchmark == "liberopro2" else ("head", "agentview")
        self._default_arm: ArmName = "single" if self.benchmark == "liberopro2" else "left"
        self._lock = threading.Lock()
        self._measured_targets: Dict[str, Dict[str, Any]] = {}
        self._frame_seq: int = 0
        self._pending_preempt: Optional[PreemptSignal] = None
        self._telemetry: Dict[str, int] = {
            "thing_cache_recorded": 0,
            "tracks_armed": 0,
            "validity_checks": 0,
            "d08_blackout": 0,
            "d09_exposure": 0,
            "d10_frozen": 0,
            "d07_viewpoint": 0,
            "preempt_emitted": 0,
            "hook_errors": 0,
        }

    def reset_episode(self) -> None:
        with self._lock:
            self._measured_targets.clear()
            self._frame_seq = 0
            self._pending_preempt = None
            for k in self._telemetry:
                self._telemetry[k] = 0
        self.motion_monitor.reset()

    def default_head_cam(self) -> str:
        return self._preferred_cams[0]

    @property
    def monitor(self) -> PureRGBMotionMonitor:
        """Alias for `motion_monitor`."""
        return self.motion_monitor

    def has_active_track(self) -> bool:
        """Whether `PureRGBMotionMonitor` currently has an armed target track."""
        return self.motion_monitor._target is not None

    def peek_pending_preempt(self) -> Optional[PreemptSignal]:
        """Inspect latest unconsumed pure-RGB `PreemptSignal` (e.g. tail of `goto` before `gripper`)."""
        with self._lock:
            return self._pending_preempt

    def consume_pending_preempt(self) -> Optional[PreemptSignal]:
        """Consume and clear latest pending pure-RGB `PreemptSignal`."""
        with self._lock:
            sig = self._pending_preempt
            self._pending_preempt = None
            return sig

    def on_before_dispatch(
        self,
        op_name: str,
        args: tuple,
        kwargs: dict,
        *,
        host: Any,
        commit_locked: bool = False,
    ) -> None:
        """Arm `PureRGBMotionMonitor` before non-contact `goto` when a measured target matches."""
        if not self.enable_motion_monitor or commit_locked:
            return
        if str(op_name or "").strip().lower() != "goto":
            return
        if kwargs.get("dry_run") or kwargs.get("contact") or kwargs.get("gentle"):
            return
        with self._lock:
            self._pending_preempt = None
        goal_xyz, arm = _extract_goto_xyz_and_arm(args, kwargs, self._default_arm)
        if goal_xyz is None:
            return
        try:
            cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
            if cam is None or rgb is None or camera is None:
                return
            # Match nearest measured target within 12cm XY of goto target (object-agnostic!)
            matched = None
            best_d = 0.12
            with self._lock:
                for rec in self._measured_targets.values():
                    c3 = rec["center_xyz"]
                    dxy = math.hypot(c3[0] - goal_xyz[0], c3[1] - goal_xyz[1])
                    if dxy < best_d:
                        best_d = dxy
                        matched = rec
            if matched is None:
                return
            target_xyz = matched["center_xyz"]
            # Align ray-plane intersection plane_z with projected target_xyz[2] so static tall
            # objects (top_z != center_z) have zero monocular parallax / Z-offset bias.
            plane_z = float(target_xyz[2])
            px = camera.pixel(target_xyz) if hasattr(camera, "pixel") else None
            if px is None:
                return
            armed = self.motion_monitor.start_tracking(
                anchor_id=str(matched["anchor_id"]),
                cam=cam,
                rgb=rgb,
                target_xyz=target_xyz,
                ref_uv=(float(px[0]), float(px[1])),
                plane_z=plane_z,
                arm=arm,
                tcp_xyz=tcp_xyz,
                robot_mask=robot_mask,
            )
            if armed:
                with self._lock:
                    self._telemetry["tracks_armed"] += 1
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1

    def on_after_dispatch(
        self,
        op_name: str,
        args: tuple,
        kwargs: dict,
        result: Any,
        *,
        host: Any,
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
        commit_locked: bool = False,
    ) -> Tuple[Optional[FrameValidityReport], Optional[PreemptSignal]]:
        """Record measured `Thing` into `EpisodeThingCache` and run pure-RGB `FrameValidityGate` + `MotionMonitor`."""
        op = str(op_name or "").strip().lower()
        try:
            if op == "measure" and result is not None and bool(getattr(result, "found", False)):
                if self.perception_facade is not None:
                    rec = self.perception_facade.record_measured_thing(result, frame_id=int(sim_step))
                    if rec is not None:
                        with self._lock:
                            self._telemetry["thing_cache_recorded"] += 1
                c_xyz = getattr(result, "center_xyz", None)
                if c_xyz is not None and len(c_xyz) >= 3:
                    tid = f"thing_{getattr(result, 'id', 0)}_{getattr(result, 'label', 'obj')}"
                    with self._lock:
                        self._measured_targets[tid] = {
                            "anchor_id": tid,
                            "label": str(getattr(result, "label", "")),
                            "center_xyz": (float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2])),
                            "top_z": float(result.top) if getattr(result, "top", None) is not None else float(c_xyz[2]),
                        }
                return None, None

            if op == "gripper":
                # Once an object is grasped, disarm old pickup-spot tracking so carry-phase
                # motions do not false-trigger against the vacated pickup location (while
                # keeping FrameValidityGate 100% active on every subsequent frame).
                if result is not None and bool(getattr(result, "holding", False)):
                    self.motion_monitor._target = None
                with self._lock:
                    self._pending_preempt = None
                return None, None

            if not self.enable_motion_monitor:
                return None, None
            if op not in ("goto", "wait", "both") or kwargs.get("dry_run"):
                return None, None

            return self.poll_host_frame(
                host,
                sim_step=sim_step,
                turn_id=turn_id,
                generation=generation,
                commit_locked=commit_locked,
            )
        except Exception:
            with self._lock:
                self._telemetry["hook_errors"] += 1
            return None, None

    def poll_host_frame(
        self,
        host: Any,
        *,
        sim_step: int = 0,
        turn_id: int = 0,
        generation: int = 0,
        commit_locked: bool = False,
        is_heartbeat: bool = False,
    ) -> Tuple[Optional[FrameValidityReport], Optional[PreemptSignal]]:
        """Run 4-item `FrameValidityGate` + `PureRGBMotionMonitor` on current pure-RGB host frame."""
        if not self.enable_motion_monitor:
            return None, None
        cam, rgb, camera, robot_mask, tcp_xyz = _extract_host_pure_rgb(host, self._preferred_cams)
        if cam is None or rgb is None:
            return None, None

        with self._lock:
            # Strictly monotonic frame_id even when multiple polls occur within the same sim_step
            # (e.g. tail of goto followed immediately by Pre-Close gripper check).
            self._frame_seq = max(self._frame_seq + 1, int(sim_step))
            fid = self._frame_seq

        env = FrameEnvelope(
            frame_id=fid,
            mono_ts=time.monotonic(),
            sim_step=int(sim_step),
            turn_id=int(turn_id),
            generation=int(generation),
            rgb_by_cam={cam: rgb},
            camera_calib={cam: camera} if camera is not None else {},
            fk_state={"tcp_xyz": tcp_xyz} if tcp_xyz is not None else {},
            robot_masks_by_cam={cam: robot_mask} if robot_mask is not None else {},
            is_heartbeat=bool(is_heartbeat),
        )
        val_rep, sig = self.motion_monitor.process_frame(env, commit_locked=commit_locked)
        with self._lock:
            self._telemetry["validity_checks"] += 1
            if val_rep.blackout_or_low_var:
                self._telemetry["d08_blackout"] += 1
            if val_rep.exposure_jump:
                self._telemetry["d09_exposure"] += 1
            if val_rep.frozen_frame:
                self._telemetry["d10_frozen"] += 1
            if val_rep.viewpoint_shift:
                self._telemetry["d07_viewpoint"] += 1

        if not val_rep.valid and (val_rep.frozen_frame or val_rep.viewpoint_shift):
            if self.perception_facade is not None:
                self.perception_facade.on_motion_or_disturbance(fid + 1, frozen_frame=True)
            return val_rep, None

        if sig is not None:
            with self._lock:
                self._telemetry["preempt_emitted"] += 1
                self._pending_preempt = sig
            if self.on_preempt is not None:
                self.on_preempt(sig)
        return val_rep, sig

    def telemetry_snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._telemetry)
