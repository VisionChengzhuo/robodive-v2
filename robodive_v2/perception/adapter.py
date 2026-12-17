"""Modular RoboDive v2 Perception Facade wrapping HexaShell `Scene` / `LiberoScene`.

Guarantees:
- In `sync_baseline` mode (all enhancement toggles OFF), calls pass directly through to
  HexaShell's native pure-RGB Visual Hull `Scene` with zero behavior change.
- Always enforces `ZeroSimDepthGuard` (`assert_hexashell_pure_rgb` + `assert_zero_sim_depth_obs`).
- Cleanly wires each modular A/B switch:
  1. `enable_t3j_mask_triangulation` -> T3j border-safe multi-view triangulation cross-check
  2. `enable_episode_thing_cache` -> single-episode `EpisodeThingCache` (wiped on `reset_episode()`)
  3. `enable_speculative_prefetch` -> streaming AST `prefetch_perception` / `consume_prefetched`
  4. `enable_active_look_from` -> unobstructed `ActiveLookFromPlanner`
  5. `enable_pre_descend_refinement` -> 1-Shot Pre-Descend wrist refinement (~20ms)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .active_look import ActiveLookFromPlanner, ActiveLookPose
from .config import PerceptionConfig
from .depth_guard import assert_hexashell_pure_rgb, assert_zero_sim_depth_obs
from .geometry_t3j import CalibratedRGBView, TriangulationResult, refine_hexashell_shape_with_t3j
from .pre_descend import PreDescendRefiner, PreDescendResult
from .thing_cache import CachedThingGeom, EpisodeThingCache, PrefetchRequest, SpeculativePerceptionPrefetcher


class RoboDivePerceptionFacade:
    """Modular, zero-sim-depth perception coordinator wrapping HexaShell `Scene`."""

    def __init__(
        self,
        scene: Any = None,
        *,
        config: Optional[PerceptionConfig] = None,
        prefetch_worker_fn: Optional[Callable[[PrefetchRequest], Any]] = None,
    ) -> None:
        self.config = config or PerceptionConfig()
        self.scene = scene
        if scene is not None and getattr(scene, "host", None) is not None:
            assert_hexashell_pure_rgb(scene.host, context="RoboDivePerceptionFacade.__init__")

        self.thing_cache = EpisodeThingCache(invalidation_move_m=self.config.cache_invalidation_move_m)
        self.active_look = ActiveLookFromPlanner(
            min_clearance=self.config.look_min_clearance,
            standoff_m=self.config.look_standoff_m,
            max_looks_per_episode=self.config.look_max_per_episode,
        )
        self.pre_descend = PreDescendRefiner(
            max_correction_m=self.config.pre_descend_max_correction_m,
            min_correction_m=self.config.pre_descend_min_correction_m,
            min_mask_px=self.config.pre_descend_min_mask_px,
            max_robot_overlap=self.config.pre_descend_max_robot_overlap,
        )
        worker = prefetch_worker_fn or self._default_prefetch_worker
        self.prefetcher = SpeculativePerceptionPrefetcher(
            worker,
            max_workers=self.config.prefetch_max_workers,
            max_age_s=self.config.prefetch_max_age_s,
        )

    def reset_episode(self) -> None:
        """Clear all single-episode state (enforces zero cross-episode memory!)."""
        self.thing_cache.reset()
        self.active_look.reset()
        self.pre_descend.reset_episode()
        self.prefetcher.reset()

    def close(self) -> None:
        self.prefetcher.close()

    def _default_prefetch_worker(self, req: PrefetchRequest) -> Any:
        if self.scene is None:
            return None
        if req.op_kind == "find":
            return self.scene.find(req.cam, req.query)
        if req.op_kind == "measure":
            return self.scene.measure(req.query)
        return None

    # ------------------------------------------------------------------
    # Streaming AST Speculative Prefetch (`duplex <-> perception`)
    # ------------------------------------------------------------------
    def prefetch_perception(self, req: PrefetchRequest) -> bool:
        if not self.config.enable_speculative_prefetch:
            return False
        return self.prefetcher.prefetch_perception(req)

    def consume_prefetched(
        self,
        query: str,
        *,
        min_frame_id: int,
        op_kind: str = "find",
        cam: str = "head",
        timeout_s: float = 0.25,
    ) -> Optional[Any]:
        if not self.config.enable_speculative_prefetch:
            return None
        return self.prefetcher.consume_prefetched(
            query, min_frame_id=min_frame_id, op_kind=op_kind, cam=cam, timeout_s=timeout_s
        )

    def on_motion_or_disturbance(self, new_frame_id: int, *, frozen_frame: bool = False, anchor_id: Optional[str] = None) -> None:
        """Invalidate stale prefetches and displaced/frozen cached Things immediately."""
        self.prefetcher.invalidate_before(int(new_frame_id))
        if frozen_frame:
            self.thing_cache.invalidate_all_dynamic()
        elif anchor_id:
            self.thing_cache.invalidate_key(anchor_id)

    # ------------------------------------------------------------------
    # Pure-RGB Measurement & T3j Refinement + Episode Cache Recording
    # ------------------------------------------------------------------
    def validate_observation(self, obs: Mapping[str, Any]) -> None:
        assert_zero_sim_depth_obs(obs, context="RoboDivePerceptionFacade.validate_observation")

    def cross_check_shape(
        self,
        shape: Any,
        views: Sequence[CalibratedRGBView],
        masks_by_view: Mapping[str, np.ndarray],
        *,
        table_z: float = 0.0,
    ) -> Tuple[Optional[TriangulationResult], bool]:
        """Run T3j analytic 2v/Nv triangulation cross-check when toggle is ON."""
        if not self.config.enable_t3j_mask_triangulation:
            return None, False
        return refine_hexashell_shape_with_t3j(
            shape,
            views,
            masks_by_view,
            table_z=table_z,
            max_ray_gap_mm=self.config.t3j_max_ray_gap_mm,
            min_parallax_deg=self.config.t3j_min_parallax_deg,
            max_reproj_px=self.config.t3j_max_reproj_px,
        )

    def record_measured_thing(self, thing: Any, *, frame_id: int) -> Optional[CachedThingGeom]:
        """Record a measured HexaShell `Thing` in the single-episode geometry cache."""
        if not self.config.enable_episode_thing_cache:
            return None
        if not getattr(thing, "found", False) or getattr(thing, "center_xyz", None) is None or getattr(thing, "size", None) is None:
            return None
        c = tuple(float(v) for v in thing.center_xyz)
        sz = tuple(float(v) for v in thing.size)
        top_z = float(thing.top) if thing.top is not None else (c[2] + 0.5 * sz[2])
        height_m = float(sz[2])
        bottom_z = float(thing.on_z) if getattr(thing, "on_z", None) is not None else (top_z - height_m)
        err_mm = getattr(thing, "err_mm", None)
        unc_m = (float(err_mm) / 1000.0) if (err_mm is not None and err_mm > 0) else 0.015
        geom = CachedThingGeom(
            thing_key=str(getattr(thing, "label", "") or f"thing_{thing.id}"),
            thing_id=int(getattr(thing, "id", 0)),
            label=str(getattr(thing, "label", "")),
            center_xyz=(c[0], c[1], c[2]),
            size=(sz[0], sz[1], sz[2]),
            top_z=round(top_z, 4),
            bottom_z=round(bottom_z, 4),
            height_m=round(height_m, 4),
            yaw_deg=getattr(thing, "grip_yaw", None),
            is_round=bool(getattr(thing, "round", False)),
            frame_id=int(frame_id),
            mono_ts=time.monotonic(),
            uncertainty_m=round(unc_m, 4),
            views=tuple(getattr(thing, "views", ()) or ()),
            provenance="pure_rgb_visual_hull",
        )
        return self.thing_cache.put(geom)

    def plan_active_look_from(
        self,
        target_xyz: Sequence[float],
        *,
        existing_cam_origins: Sequence[Sequence[float]],
        candidate_arms: Sequence[str] = ("arm",),
        busy_arms: Sequence[str] = (),
        commit_locked: bool = False,
        current_tcp_by_arm: Optional[Mapping[str, Sequence[float]]] = None,
        look_from_eval_fn: Optional[Callable[[str, np.ndarray, float, float], Optional[Mapping[str, float]]]] = None,
    ) -> Optional[ActiveLookPose]:
        if not self.config.enable_active_look_from:
            return None
        return self.active_look.plan_unobstructed_look(
            target_xyz,
            existing_cam_origins=existing_cam_origins,
            candidate_arms=candidate_arms,
            busy_arms=busy_arms,
            commit_locked=commit_locked,
            current_tcp_by_arm=current_tcp_by_arm,
            look_from_eval_fn=look_from_eval_fn,
        )

    def run_pre_descend_refinement(
        self,
        *,
        grasp_id: str,
        wrist_rgb: np.ndarray,
        wrist_camera: Any,
        planned_xyz: Sequence[float],
        target_z_top: float,
        robot_mask: Optional[np.ndarray] = None,
        mask_override: Optional[np.ndarray] = None,
        mask_provider_fn: Optional[Callable[[np.ndarray, Tuple[float, float]], Optional[np.ndarray]]] = None,
        ref_lab_color: Optional[Sequence[float]] = None,
        commit_locked: bool = False,
    ) -> PreDescendResult:
        if not self.config.enable_pre_descend_refinement:
            orig_xy = (round(float(planned_xyz[0]), 4), round(float(planned_xyz[1]), 4))
            return PreDescendResult(
                applied=False,
                grasp_id=grasp_id,
                original_xy=orig_xy,
                refined_xy=orig_xy,
                delta_xy_m=(0.0, 0.0),
                correction_norm_mm=0.0,
                center_uv=None,
                center_mode="",
                latency_ms=0.0,
                confidence=0.0,
                reason="pre_descend_disabled",
            )
        return self.pre_descend.refine_once(
            grasp_id=grasp_id,
            wrist_rgb=wrist_rgb,
            wrist_camera=wrist_camera,
            planned_xyz=planned_xyz,
            target_z_top=target_z_top,
            robot_mask=robot_mask,
            mask_override=mask_override,
            mask_provider_fn=mask_provider_fn,
            ref_lab_color=ref_lab_color,
            commit_locked=commit_locked,
        )
