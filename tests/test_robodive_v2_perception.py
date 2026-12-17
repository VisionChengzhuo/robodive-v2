"""Offline CPU unit tests for RoboDive v2 Pure-RGB 3D Perception (Zero Sim Depth)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
import pytest

from hexashell.vision.cameras import Camera
from robodive_v2.perception import (
    ActiveLookFromPlanner,
    CachedThingGeom,
    CalibratedRGBView,
    EpisodeThingCache,
    PerceptionConfig,
    PreDescendRefiner,
    PrefetchRequest,
    RoboDivePerceptionFacade,
    SimDepthLeakError,
    SpeculativePerceptionPrefetcher,
    ZeroSimDepthEnvWrapper,
    assert_hexashell_pure_rgb,
    assert_zero_sim_depth_obs,
    aggregate_sparse_displacement_median,
    cv_camera_to_hexashell_pose,
    estimate_mask_grasp_axes_2d,
    estimate_surface_outward_normal_svd,
    extract_projective_mask_center_uv,
    hexashell_camera_to_cv,
    project_point_cv,
    refine_hexashell_shape_with_t3j,
    scan_source_for_sim_depth_leaks,
    strip_sim_depth_obs,
    triangulate_mask_centroid_pair,
)


def _look_at_gl_pose(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build HexaShell OpenGL camera-to-world pose (`-z` forward, `+y` up)."""
    fwd = np.asarray(target, float) - np.asarray(cam_pos, float)
    fwd /= np.linalg.norm(fwd)
    z_axis = -fwd
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z_axis, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = cam_pos
    return pose


def _render_horizontal_circle_mask(cam: Camera, center_xyz: np.ndarray, radius_m: float) -> np.ndarray:
    """Project a true horizontal 3D circle at `center_xyz` into `cam` to produce an exact binary mask."""
    angles = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    pts = np.column_stack(
        [
            center_xyz[0] + radius_m * np.cos(angles),
            center_xyz[1] + radius_m * np.sin(angles),
            np.full_like(angles, center_xyz[2]),
        ]
    )
    px, depth = cam.project(pts)
    assert np.all(depth > 0.05)
    mask = np.zeros((cam.height, cam.width), dtype=np.uint8)
    poly = np.round(px).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [poly], 1)
    return mask > 0


def test_perception_config_redlines_and_zero_sim_depth_guard():
    cfg = PerceptionConfig()
    assert cfg.enforce_zero_sim_depth is True
    assert cfg.allow_continuous_farfield_ibvs is False
    assert cfg.enable_t3j_mask_triangulation is False
    assert cfg.enable_pre_descend_refinement is False

    with pytest.raises(ValueError):
        PerceptionConfig(enforce_zero_sim_depth=False)
    with pytest.raises(ValueError):
        PerceptionConfig(allow_continuous_farfield_ibvs=True)

    leaky_obs = {"agentview_rgb": np.zeros((16, 16, 3), dtype=np.uint8), "agentview_depth": np.ones((16, 16))}
    with pytest.raises(SimDepthLeakError):
        assert_zero_sim_depth_obs(leaky_obs)
    clean = strip_sim_depth_obs(leaky_obs)
    assert_zero_sim_depth_obs(clean)
    assert clean["agentview_depth"] is None

    with pytest.raises(SimDepthLeakError):
        assert_hexashell_pure_rgb(SimpleNamespace(depth=True))
    assert_hexashell_pure_rgb(SimpleNamespace(depth=False))

    class _FakeEnv:
        def get_observation(self, render_depth=False):
            return {"head_rgb": np.zeros((8, 8, 3), dtype=np.uint8), "head_depth": np.ones((8, 8))}

    wrapped = ZeroSimDepthEnvWrapper(_FakeEnv(), strict_reject_request=True)
    with pytest.raises(SimDepthLeakError):
        wrapped.get_observation(render_depth=True)
    obs_ok = wrapped.get_observation()
    assert obs_ok["head_depth"] is None

    # Static AST self-audit across ALL robodive_v2/sys1 & robodive_v2/perception source files!
    repo_root = Path(__file__).resolve().parents[1]
    for sub in ("robodive_v2/sys1", "robodive_v2/perception"):
        for pyf in sorted((repo_root / sub).glob("*.py")):
            findings = scan_source_for_sim_depth_leaks(pyf)
            assert findings == [], f"Unexpected sim-depth leak in {pyf}: {findings}"


def test_hexashell_camera_cv_roundtrip_exact():
    cam = Camera("head", focal=350.0, pose=_look_at_gl_pose(np.array([0.0, -0.5, 1.3]), np.array([0.05, 0.1, 0.8])), width=640, height=480)
    K, T_cv, w, h = hexashell_camera_to_cv(cam)
    assert (w, h) == (640, 480)
    assert np.allclose(cv_camera_to_hexashell_pose(T_cv), cam.pose, atol=1e-12)

    pt = np.array([0.08, 0.12, 0.84], dtype=np.float64)
    u_hs, v_hs = cam.pixel(pt)
    u_cv, v_cv, z_cv = project_point_cv(pt, K, np.linalg.inv(T_cv))
    assert z_cv > 0.1
    assert abs(u_hs - u_cv) < 1e-9
    assert abs(v_hs - v_cv) < 1e-9


def test_t3j_projective_circle_border_clipped_triangulation():
    # True 3D horizontal circular rim at unknown height z=0.84m (table_z=0.765m)
    true_center = np.array([0.12, 0.05, 0.84], dtype=np.float64)
    radius_m = 0.045

    cam1 = Camera("head", focal=420.0, pose=_look_at_gl_pose(np.array([0.0, -0.45, 1.32]), true_center), width=640, height=480)
    # Cam2 positioned so the circle sits right near the right edge (~25-30% clipped by image border!)
    cam2_target = true_center + np.array([-0.245, 0.0, 0.0])
    cam2 = Camera("wrist", focal=420.0, pose=_look_at_gl_pose(np.array([0.18, -0.10, 1.12]), cam2_target), width=640, height=480)

    mask1 = _render_horizontal_circle_mask(cam1, true_center, radius_m)
    mask2 = _render_horizontal_circle_mask(cam2, true_center, radius_m)
    # Confirm mask2 is genuinely border-clipped on an image edge!
    assert mask2[0, :].any() or mask2[-1, :].any() or mask2[:, 0].any() or mask2[:, -1].any()

    K1, T1, _, _ = hexashell_camera_to_cv(cam1)
    K2, T2, _, _ = hexashell_camera_to_cv(cam2)
    v1 = CalibratedRGBView("head", np.zeros((480, 640, 3), dtype=np.uint8), K1, T1)
    v2 = CalibratedRGBView("wrist", np.zeros((480, 640, 3), dtype=np.uint8), K2, T2)

    uv2, mode2 = extract_projective_mask_center_uv(v2, mask2, ref_z_world=0.765)
    assert uv2 is not None
    assert mode2 == "projective_circle_clipped"

    tri = triangulate_mask_centroid_pair(v1, mask1, v2, mask2, ref_z_world=0.765)
    assert tri.valid is True
    err_m = float(np.linalg.norm(np.array(tri.point_3d) - true_center))
    assert err_m < 0.004, f"Expected <4mm error on border-clipped 2v triangulation, got {err_m*1000:.2f}mm"

    # Cross-check with HexaShell shape helper: triggers refinement on clipped circle
    bad_shape = SimpleNamespace(ok=True, center=(0.15, 0.05, 0.80), explained={"head": 0.9, "wrist": 0.6})
    tri_out, should_apply = refine_hexashell_shape_with_t3j(bad_shape, [v1, v2], {"head": mask1, "wrist": mask2}, table_z=0.765)
    assert tri_out is not None and tri_out.valid is True
    assert should_apply is True


def test_episode_thing_cache_and_speculative_prefetcher():
    cache = EpisodeThingCache(invalidation_move_m=0.06)
    g_2v = CachedThingGeom(
        thing_key="red mug", thing_id=1, label="red mug",
        center_xyz=(0.1, 0.2, 0.81), size=(0.08, 0.08, 0.09),
        top_z=0.855, bottom_z=0.765, height_m=0.09, yaw_deg=15.0, is_round=True,
        frame_id=1, mono_ts=1.0, uncertainty_m=0.005, views=("head", "wrist"),
    )
    cache.put(g_2v)
    assert cache.get_known_height("red mug") == pytest.approx(0.09)

    # Single-view update nearby (<6cm) preserves 2-view height
    g_1v = CachedThingGeom(
        thing_key="red mug", thing_id=1, label="red mug",
        center_xyz=(0.11, 0.21, 0.79), size=(0.08, 0.08, 0.04),
        top_z=0.805, bottom_z=0.765, height_m=0.04, yaw_deg=15.0, is_round=True,
        frame_id=2, mono_ts=2.0, uncertainty_m=0.025, views=("head",),
    )
    merged = cache.put(g_1v)
    assert merged.height_m == pytest.approx(0.09)

    # Movement > 6cm replaces cleanly (does not smear stale pose!)
    g_moved = CachedThingGeom(
        thing_key="red mug", thing_id=1, label="red mug",
        center_xyz=(0.25, 0.20, 0.80), size=(0.08, 0.08, 0.07),
        top_z=0.835, bottom_z=0.765, height_m=0.07, yaw_deg=15.0, is_round=True,
        frame_id=3, mono_ts=3.0, uncertainty_m=0.006, views=("head", "wrist"),
    )
    replaced = cache.put(g_moved)
    assert replaced.center_xyz[0] == pytest.approx(0.25)
    assert replaced.height_m == pytest.approx(0.07)

    # Episode reset clears everything (zero cross-episode memory)
    cache.reset()
    assert cache.get("red mug") is None

    # Speculative prefetcher hit & motion invalidation
    calls = []

    def worker(req: PrefetchRequest):
        calls.append(req.req_id)
        return {"ok": True, "query": req.query, "frame_id": req.frame_id}

    pref = SpeculativePerceptionPrefetcher(worker)
    assert pref.prefetch_perception(PrefetchRequest("p1", "blue bowl", "find", frame_id=10, mono_ts=time.monotonic(), cam="head")) is True
    got = pref.consume_prefetched("blue bowl", min_frame_id=10, op_kind="find", cam="head", timeout_s=1.0)
    assert got is not None and got["frame_id"] == 10

    assert pref.prefetch_perception(PrefetchRequest("p2", "blue bowl", "find", frame_id=11, mono_ts=time.monotonic(), cam="head")) is True
    pref.invalidate_before(12)
    assert pref.consume_prefetched("blue bowl", min_frame_id=11, op_kind="find", cam="head", timeout_s=0.5) is None
    # Bogus camera-name query (e.g. `measure(('agentview', (x, y)))` mis-parsed as `'agentview'`) MUST be rejected!
    assert pref.prefetch_perception(PrefetchRequest("p_bad", "agentview", "measure", frame_id=13, mono_ts=time.monotonic(), cam="agentview")) is False
    assert pref.stats_snapshot()["rejected_cam_query"] == 1
    pref.close()


def test_active_look_from_planner_clearance_and_commit_lock():
    planner = ActiveLookFromPlanner(min_clearance=0.70, max_looks_per_episode=2)
    # Blocked under commit_lock
    assert planner.plan_unobstructed_look([0.1, 0.0, 0.8], existing_cam_origins=[[0.0, -0.45, 1.3]], commit_locked=True) is None
    # Skips busy arm
    assert planner.plan_unobstructed_look([0.1, 0.0, 0.8], existing_cam_origins=[[0.0, -0.45, 1.3]], candidate_arms=("left",), busy_arms=("left",)) is None

    def eval_fn(arm, pt, pitch, yaw):
        # Reward pitch=60 as unobstructed (0.92), pitch=75 as occluded (0.35)
        return {"head": 0.92, "wrist": 0.95} if abs(pitch - 60.0) < 1.0 else {"head": 0.35, "wrist": 0.90}

    pose = planner.plan_unobstructed_look(
        [0.1, 0.0, 0.8],
        existing_cam_origins=[[0.0, -0.45, 1.3]],
        candidate_arms=("left", "right"),
        busy_arms=("left",),
        look_from_eval_fn=eval_fn,
    )
    assert pose is not None
    assert pose.arm == "right"
    assert pose.pitch_deg == 60.0
    assert pose.min_clearance >= 0.70


def test_one_shot_pre_descend_wrist_refinement():
    # Top-down wrist camera 25cm above target plane z=0.80 (cam at z=1.05 looking straight down)
    planned_xy = (0.10, 0.05)
    true_xy = (0.118, 0.042)  # 19.7mm offset to be recovered in ONE shot!
    z_top = 0.80
    cam_pos = np.array([planned_xy[0], planned_xy[1], z_top + 0.25])
    wrist_cam = Camera("wrist", focal=400.0, pose=_look_at_gl_pose(cam_pos, np.array([planned_xy[0], planned_xy[1], z_top])), width=320, height=240)

    rgb = np.full((240, 320, 3), 180, dtype=np.uint8)
    mask_true = _render_horizontal_circle_mask(wrist_cam, np.array([true_xy[0], true_xy[1], z_top]), radius_m=0.022)
    rgb[mask_true] = (210, 45, 45)

    refiner = PreDescendRefiner(max_correction_m=0.035, min_correction_m=0.003)

    # Blocked under commit_lock (does NOT consume shot)
    res_locked = refiner.refine_once(
        grasp_id="g1", wrist_rgb=rgb, wrist_camera=wrist_cam,
        planned_xyz=(planned_xy[0], planned_xy[1], z_top), target_z_top=z_top,
        mask_override=mask_true, commit_locked=True,
    )
    assert res_locked.applied is False and res_locked.reason == "commit_lock_active"

    # Real 1-shot refinement recovers exact XY within <2mm and <20ms!
    res = refiner.refine_once(
        grasp_id="g1", wrist_rgb=rgb, wrist_camera=wrist_cam,
        planned_xyz=(planned_xy[0], planned_xy[1], z_top), target_z_top=z_top,
        mask_override=mask_true, commit_locked=False,
    )
    assert res.applied is True
    assert abs(res.refined_xy[0] - true_xy[0]) < 0.002
    assert abs(res.refined_xy[1] - true_xy[1]) < 0.002
    assert res.latency_ms < 20.0

    # Second call on same grasp_id is strictly refused (prevents IBVS loop!)
    res_dup = refiner.refine_once(
        grasp_id="g1", wrist_rgb=rgb, wrist_camera=wrist_cam,
        planned_xyz=(planned_xy[0], planned_xy[1], z_top), target_z_top=z_top,
        mask_override=mask_true,
    )
    assert res_dup.applied is False
    assert "one_shot_already_consumed" in res_dup.reason

    # Facade toggle OFF passes no-op cleanly
    facade = RoboDivePerceptionFacade(config=PerceptionConfig(enable_pre_descend_refinement=False))
    res_off = facade.run_pre_descend_refinement(
        grasp_id="g2", wrist_rgb=rgb, wrist_camera=wrist_cam,
        planned_xyz=(planned_xy[0], planned_xy[1], z_top), target_z_top=z_top,
    )
    assert res_off.applied is False and res_off.reason == "pre_descend_disabled"
    facade.close()


def test_wave5_one_to_two_view_upgrade_stale_counter_and_poisoned_oracle():
    # 1. One-time 1-view -> >=2-view calibration upgrade admits XY<=8cm / Z<=10cm refinement cleanly
    cache = EpisodeThingCache(invalidation_move_m=0.06)
    g1v = CachedThingGeom(
        thing_key="bowl", thing_id=1, label="bowl",
        center_xyz=(0.50, 0.10, 0.01), size=(0.10, 0.10, 0.04),
        top_z=0.03, bottom_z=-0.01, height_m=0.04, yaw_deg=0.0,
        is_round=True, frame_id=1, mono_ts=1.0, views=("agentview",),
    )
    g2v = CachedThingGeom(
        thing_key="bowl", thing_id=1, label="bowl",
        center_xyz=(0.56, 0.10, 0.09), size=(0.10, 0.10, 0.05),
        top_z=0.115, bottom_z=0.065, height_m=0.05, yaw_deg=0.0,
        is_round=True, frame_id=2, mono_ts=2.0, views=("agentview", "wrist"),
    )
    cache.put(g1v)
    upgraded = cache.put(g2v)
    assert upgraded.views == ("agentview", "wrist")
    assert abs(upgraded.top_z - 0.115) < 1e-4

    # 2. SpeculativePerceptionPrefetcher tracks rejected_stale_frame explicitly (Doppio V4 observability)
    pref = SpeculativePerceptionPrefetcher(lambda r: {"ok": True})
    pref.invalidate_before(5)
    assert pref.prefetch_perception(PrefetchRequest("stale_1", "bowl", "find", frame_id=0, mono_ts=time.monotonic(), cam="agentview")) is False
    assert pref.stats_snapshot()["rejected_stale_frame"] == 1
    pref.close()

    # 3. Poisoned-Oracle test: feeding poisoned depth/GT observations raises SimDepthLeakError
    #    and never leaks into pure-RGB perception or LiveSimSys1Hook!
    facade = RoboDivePerceptionFacade(config=PerceptionConfig())
    with pytest.raises(SimDepthLeakError):
        facade.validate_observation({"agentview_image": np.zeros((16, 16, 3), dtype=np.uint8), "agentview_depth": np.full((16, 16), 999.0)})
    with pytest.raises(SimDepthLeakError):
        assert_hexashell_pure_rgb(type("_PoisonHost", (), {"depth": True})(), context="poisoned_oracle")
    facade.close()


def test_wave7_articulated_pure_rgb_grasp_axes_and_svd_normal():
    # 1. Elongated horizontal handle mask -> major_angle ~ 0 deg, minor_angle ~ +/-90 deg, aspect >= 4
    m_horiz = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(m_horiz, (40, 55), (120, 67), 1, -1)
    ax = estimate_mask_grasp_axes_2d(m_horiz)
    assert ax.valid is True
    assert abs(ax.major_angle_deg) < 5.0
    assert abs(abs(ax.minor_angle_deg) - 90.0) < 5.0
    assert ax.aspect_ratio > 4.0

    # 2. Sparse pure-RGB triangulated vertical panel at x = 0.60, camera at x = 0.0 -> outward normal = (-1, 0, 0)
    pts_panel = np.array(
        [
            [0.60, -0.10, 0.10],
            [0.60, 0.10, 0.10],
            [0.60, -0.10, 0.25],
            [0.60, 0.10, 0.25],
            [0.601, 0.00, 0.18],
        ],
        dtype=np.float64,
    )
    n_out = estimate_surface_outward_normal_svd(pts_panel, camera_origin_xyz=(0.0, 0.0, 0.40))
    assert n_out is not None
    assert n_out[0] < -0.99 and abs(n_out[1]) < 0.05 and abs(n_out[2]) < 0.05

    # 3. Median sparse displacement ignores a wild triangulation outlier cleanly
    prev_pts = np.array([[0.5, 0.0, 0.1], [0.5, 0.05, 0.1], [0.5, -0.05, 0.1], [0.5, 0.0, 0.2]], dtype=np.float64)
    curr_pts = prev_pts + np.array([[-0.04, 0.0, 0.0], [-0.04, 0.0, 0.0], [-0.04, 0.0, 0.0], [0.90, -0.80, 0.50]])
    med = aggregate_sparse_displacement_median(prev_pts, curr_pts)
    assert med is not None and abs(med[0] - (-0.04)) < 1e-4 and abs(med[1]) < 1e-4

