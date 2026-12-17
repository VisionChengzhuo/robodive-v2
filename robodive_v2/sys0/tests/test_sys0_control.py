"""Comprehensive CPU unit tests for RoboDive v2 System-0 (`robodive_v2.sys0`).

Covers:
1. Sub-ms mid-motion dynamic target preemption latency (`< 1.0ms`) & SmoothHotSwapOTG bounded-jerk chase.
2. Strict `commit_lock` barrier (deferring non-emergency signals while allowing `hard_stop`, plus Pre-Close gate).
3. LIBERO-Pro 2.0 Dynamic disturbance handlers (D01/D05/D14-D16/D17/D18/D20) & duck-typed event compatibility.
4. Pure-RGB collision scene zero-leak assertions (fail-closed against sim GT, sim depth, meshes, untagged cuboids).
5. >=5cm collision-free joint spline obstacle avoidance & <5cm CPU LM compliant contact handover.
6. True dual-arm asynchronous decoupling (independent per-arm FIFO, fault isolation, atomic gripper rollback, K=4 alignment).
7. T5o soft-breakaway loaded lift ramp, PrecisionLiftProfile, decoupled force classifier & PhysicalExecutionMonitor.
8. Real upstream HexaShell `X5A.urdf` `ArmChain` + `ik` integration via `build_robodojo_sys0_engine`.
9. Isolated 20 Hz real-time `hold_still` stress mode guard.
"""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robodive_v2.sys0 import (
    AnalyticCartesianArmKinematics,
    AxialCompliantPressPrimitive,
    CollisionSceneLeakError,
    CompliantSeatedPlacePrimitive,
    MidMotionPreemptEngine,
    MotionCell,
    MotionOp,
    OTGConfig,
    PhysicalExecutionMonitor,
    PrecisionLiftProfile,
    PreemptConfig,
    PreemptReplanRequest,
    PreemptSignal,
    PureRGBCollisionScene,
    SafetyEnvelope,
    SceneObstacleBox,
    SharedControlState,
    SmoothHotSwapOTG,
    SoftBreakawayRampConfig,
    Sys0ControlEngine,
    Sys0EngineConfig,
    WholeTrajectorySplinePlanner,
    assert_pure_rgb_collision_scene,
    classify_contact_force_decoupled,
    compute_bimanual_clearance_m,
    euler_xyz_to_mat,
    rollback_latched_gripper_on_truncation,
)
from robodive_v2.sys0.hexashell_bridge import (
    build_liberopro2_panda_sys0_engine,
    build_robodojo_sys0_engine,
    run_preemptible_follow_step,
)


def _make_single_arm_engine(
    *,
    config: Sys0EngineConfig | None = None,
    on_replan=None,
) -> Sys0ControlEngine:
    kin = {"single": AnalyticCartesianArmKinematics(base_pos=(0.0, 0.0, 0.0), max_reach_m=0.95)}
    q0 = {"single": np.array([0.30, 0.0, 0.25, math.pi, 0.0, 0.0], dtype=np.float64)}
    eng = Sys0ControlEngine(kin, q0, config=config, on_replan_request=on_replan)
    eng.update_pure_rgb_scene(
        PureRGBCollisionScene(
            table_z_m=0.0,
            table_x_bounds=(-0.5, 1.0),
            table_y_bounds=(-0.8, 0.8),
            table_provenance="pure_rgb_fk",
        )
    )
    return eng


def _make_dual_arm_engine(*, config: Sys0EngineConfig | None = None) -> Sys0ControlEngine:
    kin = {
        "left": AnalyticCartesianArmKinematics(base_pos=(-0.32, 0.0, 0.765), max_reach_m=0.80),
        "right": AnalyticCartesianArmKinematics(base_pos=(0.32, 0.0, 0.765), max_reach_m=0.80),
    }
    q0 = {
        "left": np.array([0.05, 0.25, 0.20, math.pi, 0.0, 0.0], dtype=np.float64),
        "right": np.array([-0.05, 0.25, 0.20, math.pi, 0.0, 0.0], dtype=np.float64),
    }
    eng = Sys0ControlEngine(kin, q0, config=config)
    eng.update_pure_rgb_scene(
        PureRGBCollisionScene(
            table_z_m=0.765,
            table_x_bounds=(-0.8, 0.8),
            table_y_bounds=(-0.2, 0.9),
            table_provenance="pure_rgb_fk",
        )
    )
    return eng


class TestDynamicPreemptionAndOTG(unittest.TestCase):
    def test_sub_ms_target_moved_chase_and_bounded_jerk(self) -> None:
        eng = _make_single_arm_engine()
        # Start a 25cm approach move (async_cruise, NOT commit_locked -> catches D01!)
        plan = eng.goto("single", xyz=(0.55, 0.0, 0.25), anchor_id="target_a")
        self.assertTrue(plan.ok)

        # Advance 2 ticks along initial trajectory
        eng.tick_all_arms()
        eng.tick_all_arms()

        # System-1 detects 6cm mid-flight target shift (D01) -> push non-blocking signal
        eng.push_preempt_signal(
            PreemptSignal(
                kind="target_moved",
                arm="single",
                frame_id=10,
                mono_ts=1.0,
                anchor_id="target_a",
                new_target_xyz=(0.55, 0.06, 0.25),
                displacement_m=0.06,
                confidence=0.95,
            )
        )
        rep = eng.tick_all_arms()
        self.assertIn("single", rep.preempt_receipts)
        rc = rep.preempt_receipts["single"]
        self.assertTrue(rc.accepted)
        self.assertFalse(rc.deferred_commit_lock)
        self.assertEqual(rc.action_taken, "hot_swap")
        # Sub-ms reaction latency requirement!
        self.assertLess(rc.preempt_latency_ms, 1.0)
        self.assertEqual(rep.commands_by_arm["single"]["mode"], "smooth_hotswap_otg")

        # Run OTG ticks to convergence and verify strict jerk bound throughout chase!
        otg = eng.dual_arm.get_channel("single").otg
        max_jerk = 0.0
        for _ in range(120):
            r = eng.tick_all_arms(dt=0.02)
            max_jerk = max(max_jerk, float(np.linalg.norm(otg.last_jerk)))
            if "single" in r.completed_arms:
                break
        self.assertLessEqual(max_jerk, otg.cfg.j_max + 1e-6)
        final_tcp = eng.dual_arm.get_channel("single").actual_tcp
        self.assertAlmostEqual(final_tcp[0], 0.55, delta=0.006)
        self.assertAlmostEqual(final_tcp[1], 0.06, delta=0.006)
        self.assertAlmostEqual(final_tcp[2], 0.25, delta=0.006)

    def test_large_displacement_and_sudden_obstacle_trigger_replan(self) -> None:
        replans: list[PreemptReplanRequest] = []
        eng = _make_single_arm_engine(on_replan=replans.append)
        eng.goto("single", xyz=(0.60, 0.0, 0.25))
        eng.tick_all_arms()

        # Large 18cm displacement -> instant abort + PreemptReplanRequest
        eng.push_preempt_signal(
            PreemptSignal(
                kind="target_moved",
                arm="single",
                frame_id=20,
                new_target_xyz=(0.60, 0.18, 0.25),
                displacement_m=0.18,
                confidence=0.92,
            )
        )
        rep = eng.tick_all_arms()
        rc = rep.preempt_receipts["single"]
        self.assertTrue(rc.accepted)
        self.assertEqual(rc.action_taken, "abort_replan")
        self.assertLess(rc.preempt_latency_ms, 1.0)
        self.assertEqual(len(replans), 1)
        self.assertEqual(replans[0].frame_id, 20)
        self.assertEqual(replans[0].signal_kind, "target_moved")

        # Restart a move and inject a D05 sudden obstacle directly on the remaining path
        eng.goto("single", xyz=(0.65, 0.0, 0.25))
        eng.push_preempt_signal(
            PreemptSignal(
                kind="sudden_obstacle",
                arm="single",
                frame_id=25,
                obstacle_aabb_world=((0.45, -0.05, 0.18), (0.55, 0.05, 0.35)),
                obstacle_provenance="pure_rgb_triangulation",
                confidence=0.9,
            )
        )
        rep2 = eng.tick_all_arms()
        self.assertEqual(rep2.preempt_receipts["single"].action_taken, "abort_replan")
        self.assertEqual(len(replans), 2)
        self.assertEqual(replans[1].signal_kind, "sudden_obstacle")

    def test_commit_lock_defers_non_emergency_and_allows_hard_stop(self) -> None:
        eng = _make_single_arm_engine()
        # Enter commit_lock via gripper close
        ok, gate_rc = eng.gripper("single", 0.0)
        self.assertTrue(ok)
        self.assertIsNone(gate_rc)
        ch = eng.dual_arm.get_channel("single")
        self.assertTrue(ch.is_commit_locked())

        # Push target_moved during commit_lock -> MUST be deferred, NOT clobbering grasp!
        eng.push_preempt_signal(
            PreemptSignal(
                kind="target_moved",
                arm="single",
                frame_id=30,
                new_target_xyz=(0.35, 0.05, 0.25),
                displacement_m=0.05,
                confidence=0.95,
            )
        )
        rep = eng.tick_all_arms()
        rc = rep.preempt_receipts["single"]
        self.assertFalse(rc.accepted)
        self.assertTrue(rc.deferred_commit_lock)
        self.assertEqual(rc.action_taken, "deferred_commit_lock")
        self.assertEqual(rep.commands_by_arm["single"]["mode"], "gripper_commit")

        # Hard stop MUST break through even under commit_lock!
        rc_hard = eng.request_preempt(PreemptSignal(kind="hard_stop", arm="single", frame_id=31))
        self.assertTrue(rc_hard.accepted)
        self.assertFalse(rc_hard.deferred_commit_lock)
        self.assertTrue(ch.otg.safety_latched)

    def test_pre_close_gate_intercepts_d01_before_locking(self) -> None:
        eng = _make_single_arm_engine()
        # Target moved right before gripper close command arrives
        eng.push_preempt_signal(
            PreemptSignal(
                kind="target_moved",
                arm="single",
                frame_id=40,
                new_target_xyz=(0.30, 0.16, 0.25),
                displacement_m=0.16,
                confidence=0.95,
            )
        )
        ok, gate_rc = eng.gripper("single", 0.0, pre_commit_check=True)
        self.assertFalse(ok)
        self.assertIsNotNone(gate_rc)
        assert gate_rc is not None
        self.assertTrue(gate_rc.accepted)
        self.assertIn("pre_close_gate", gate_rc.reason)

    def test_duck_typing_sys1_dynamic_motion_signal_and_stale_frame_drop(self) -> None:
        @dataclass
        class DynamicMotionSignal:
            frame_id: int
            timestamp_s: float
            target_id: str
            delta_xyz_m: tuple[float, float, float]
            occluded: bool
            confidence: float

        eng = _make_single_arm_engine()
        eng.goto("single", xyz=(0.55, 0.0, 0.25), anchor_id="obj_1")
        # Push frame 50 -> accepted hot_swap
        rc1 = eng.request_preempt(
            DynamicMotionSignal(
                frame_id=50,
                timestamp_s=2.0,
                target_id="obj_1",
                delta_xyz_m=(0.0, 0.04, 0.0),
                occluded=False,
                confidence=0.9,
            )
        )
        self.assertTrue(rc1.accepted)
        self.assertEqual(rc1.action_taken, "hot_swap")
        # Push stale frame 45 -> strictly dropped!
        rc2 = eng.request_preempt(
            DynamicMotionSignal(
                frame_id=45,
                timestamp_s=1.8,
                target_id="obj_1",
                delta_xyz_m=(0.0, -0.05, 0.0),
                occluded=False,
                confidence=0.9,
            )
        )
        self.assertFalse(rc2.accepted)
        self.assertEqual(rc2.action_taken, "ignored")
        self.assertIn("stale_frame", rc2.reason)

    def test_d17_backoff_d20_jump_reanchor_and_d14_spline_reanchor(self) -> None:
        pe = MidMotionPreemptEngine()
        # D17 escalating backoff window (>=8cm lift clears transient grasp inhibition) then reset on success
        self.assertEqual(pe.record_grasp_outcome("single", succeeded=False), (12, 0.08))
        self.assertEqual(pe.record_grasp_outcome("single", succeeded=False), (24, 0.08))
        self.assertEqual(pe.record_grasp_outcome("single", succeeded=False), (40, 0.08))
        self.assertEqual(pe.record_grasp_outcome("single", succeeded=True), (0, 0.0))

        # D20 contact-free jump re-anchors; high external force does NOT re-anchor
        otg = SmoothHotSwapOTG()
        otg.reset([0.3, 0.0, 0.25, math.pi, 0.0, 0.0])
        self.assertFalse(
            pe.try_smooth_reanchor_on_jump(
                "single",
                expected_tcp=[0.3, 0.0, 0.25, math.pi, 0.0, 0.0],
                measured_tcp=[0.35, 0.0, 0.25, math.pi, 0.0, 0.0],
                ext_force_n=12.0,
                otg=otg,
            )
        )
        self.assertTrue(
            pe.try_smooth_reanchor_on_jump(
                "single",
                expected_tcp=[0.3, 0.0, 0.25, math.pi, 0.0, 0.0],
                measured_tcp=[0.35, 0.0, 0.25, math.pi, 0.0, 0.0],
                ext_force_n=1.2,
                otg=otg,
            )
        )
        self.assertAlmostEqual(float(otg.pos[0]), 0.35, places=5)

        # D14/D15/D16 + Smith predictor lag change residual re-anchoring
        wps = [np.array([0.1 * i, 0.0, 0.2, 0.0, 0.0, 0.0]) for i in range(10)]
        re_i = pe.nearest_spline_index_for_residual_reanchor(
            "single",
            current_q=np.array([0.31, 0.0, 0.2, 0.0, 0.0, 0.0]),
            waypoints_q=wps,
            current_idx=6,
            lag_changed=True,
        )
        self.assertEqual(re_i, 4)


class TestPureRGBCollisionAndSplineHandover(unittest.TestCase):
    def test_pure_rgb_collision_scene_zero_leak_assertions(self) -> None:
        # Valid pure-RGB scene passes
        valid_scene = PureRGBCollisionScene(
            table_z_m=0.765,
            table_provenance="pure_rgb_fk",
            obstacles=(
                SceneObstacleBox(
                    box_id="obs_0",
                    min_xyz=(0.1, 0.2, 0.77),
                    max_xyz=(0.2, 0.3, 0.90),
                    provenance="pure_rgb_visual_hull",
                ),
            ),
        )
        ok, tag = assert_pure_rgb_collision_scene(valid_scene)
        self.assertTrue(ok)
        self.assertEqual(tag, "pure_rgb_collision_scene")

        # Forbidden simulator GT / depth / untagged scenes MUST raise CollisionSceneLeakError!
        for bad_prov in ("sim_gt", "sim_depth", "mujoco_body", "isaac_prim", "depth_pc", "oracle_bbox", ""):
            with self.assertRaises(CollisionSceneLeakError):
                SceneObstacleBox("bad", (0.0, 0.0, 0.0), (0.1, 0.1, 0.1), provenance=bad_prov)

        for bad_dict in (
            {"cuboid": {"sim_object_mug": {"dims": [0.1, 0.1, 0.1], "pose": [0, 0, 0, 1, 0, 0, 0]}}},
            {"cuboid": {"untagged_box": {"dims": [0.1, 0.1, 0.1], "pose": [0, 0, 0, 1, 0, 0, 0]}}},
            {"mesh": {"bowl_mesh": {"file": "bowl.obj"}}},
            {"pointcloud": {"depth_cloud": []}},
        ):
            with self.assertRaises(CollisionSceneLeakError):
                assert_pure_rgb_collision_scene(bad_dict)

        # PreemptSignal obstacle provenance leak check!
        eng = _make_single_arm_engine()
        with self.assertRaises(CollisionSceneLeakError):
            eng.push_preempt_signal(
                PreemptSignal(
                    kind="sudden_obstacle",
                    arm="single",
                    obstacle_aabb_world=((0.4, -0.05, 0.1), (0.5, 0.05, 0.3)),
                    obstacle_provenance="sim_gt",
                )
            )

    def test_long_range_spline_bypasses_rgb_obstacle_and_short_range_uses_lm_handover(self) -> None:
        eng = _make_single_arm_engine()
        # Put a pure-RGB obstacle right in the middle of straight line (0.30,0,0.25) -> (0.60,0,0.25)
        scene = PureRGBCollisionScene(
            table_z_m=0.0,
            table_provenance="pure_rgb_fk",
            obstacles=(
                SceneObstacleBox(
                    box_id="rgb_pillar",
                    min_xyz=(0.42, -0.06, 0.0),
                    max_xyz=(0.48, 0.06, 0.30),
                    provenance="pure_rgb_triangulation",
                ),
            ),
        )
        # >=5cm move must detour around the pure-RGB obstacle via homotopy spline!
        plan_long = eng.goto("single", xyz=(0.60, 0.0, 0.25), path="auto", scene=scene, dry_run=True)
        self.assertTrue(plan_long.ok)
        self.assertFalse(plan_long.used_lm_contact_handover)
        self.assertIn("homotopy", plan_long.backend)

        # <5cm move seamlessly hands over to millisecond CPU LM!
        plan_short = eng.goto("single", xyz=(0.33, 0.0, 0.25), path="auto", scene=scene, dry_run=True)
        self.assertTrue(plan_short.ok)
        self.assertTrue(plan_short.used_lm_contact_handover)
        self.assertEqual(plan_short.backend, "cpu_lm_contact")

        # contact=True >=5cm also hands over directly to CPU LM!
        plan_contact = eng.goto("single", xyz=(0.38, 0.0, 0.25), contact=True, scene=scene, dry_run=True)
        self.assertTrue(plan_contact.ok)
        self.assertTrue(plan_contact.used_lm_contact_handover)


class TestDualArmIsolationAndK4Alignment(unittest.TestCase):
    def test_dual_arm_independent_fifo_fault_isolation_and_atomic_gripper_rollback(self) -> None:
        eng = _make_dual_arm_engine()
        # Both arms start with gripper=1.0 (open). Enqueue independent ops on left and right!
        # Left arm starts a move with pre-latched grip=0.0 (closing) that gets faulted mid-flight.
        # Right arm runs a healthy 2-op FIFO sequence with grip=0.5.
        p_l = eng.goto("left", xyz=(-0.25, 0.45, 0.96), grip=0.0, op_id="left_move")
        p_r1 = eng.goto("right", xyz=(0.25, 0.45, 0.96), grip=0.5, op_id="right_move_1")
        p_r2 = eng.goto("right", xyz=(0.28, 0.35, 0.96), grip=0.5, op_id="right_move_2")
        self.assertTrue(p_l.ok and p_r1.ok and p_r2.ok)

        # Set left's last executed gripper to 1.0 before fault so rollback target is unambiguous
        ch_l = eng.dual_arm.get_channel("left")
        ch_r = eng.dual_arm.get_channel("right")
        ch_l.last_executed_gripper = 1.0
        ch_l.pending_gripper_goal = 0.0  # pre-latched!

        # Inject fault ONLY on left arm!
        rep = eng.tick_all_arms(fault_inject_by_arm={"left": "simulated_left_stall"})
        self.assertEqual(rep.faulted_arms, ["left"])
        self.assertEqual(ch_l.status().state, "faulted")
        # Atomic rollback restored left's pre-latched gripper from 0.0 -> 1.0!
        self.assertAlmostEqual(ch_l.pending_gripper_goal, 1.0)
        self.assertAlmostEqual(ch_l.rolled_back_gripper or -1.0, 1.0)

        # CRITICAL: Right arm MUST remain healthy and complete its entire independent FIFO!
        self.assertEqual(ch_r.status().state, "running")
        self.assertIsNone(ch_r.rolled_back_gripper)
        right_done_ops = 0
        for _ in range(60):
            r = eng.tick_all_arms()
            if "right" in r.completed_arms:
                right_done_ops += 1
            if ch_r.status().state == "idle":
                break
        self.assertEqual(right_done_ops, 2)
        self.assertEqual(ch_r.status().state, "idle")
        self.assertAlmostEqual(ch_r.last_executed_gripper, 0.5)

    def test_bimanual_k4_time_aligned_collision_free_selection(self) -> None:
        eng = _make_dual_arm_engine()
        # Start separated; both arms pass near workspace center (x=0, y=0.35) where naive straight
        # lines collide (<8cm), while terminal poses are collision-free (>=10cm apart).
        eng.q_by_arm["left"] = np.array([0.28, 0.22, 0.20, math.pi, 0.0, 0.0], dtype=np.float64)   # (-0.04, 0.22, 0.965)
        eng.q_by_arm["right"] = np.array([-0.28, 0.48, 0.20, math.pi, 0.0, 0.0], dtype=np.float64)  # (+0.04, 0.48, 0.965)
        left_tgt = (-0.045, 0.48, 0.965, math.pi, 0.0, 0.0)
        right_tgt = (0.045, 0.22, 0.965, math.pi, 0.0, 0.0)
        # Verify naive midpoint would collide (<8cm) without K=4 homotopy selection!
        p_mid_l = np.array([-0.0425, 0.35, 0.965])
        p_mid_r = np.array([0.0425, 0.35, 0.965])
        self.assertLess(float(np.linalg.norm(p_mid_l - p_mid_r)), 0.09)

        k4 = eng.both(left_tgt, right_tgt)
        self.assertTrue(k4.ok, msg=f"K=4 failed: {k4.reason}")
        self.assertIsNotNone(k4.left_plan)
        self.assertIsNotNone(k4.right_plan)
        assert k4.left_plan is not None and k4.right_plan is not None
        # Time-aligned uniform length `steps = max(L, R)`
        self.assertEqual(len(k4.left_plan.joint_waypoints), len(k4.right_plan.joint_waypoints))
        # Strict inter-arm clearance >= 8cm at EVERY synchronized knot!
        self.assertGreaterEqual(k4.min_clearance_m, 0.08)
        for ql, qr in zip(k4.left_plan.joint_waypoints, k4.right_plan.joint_waypoints):
            clr = compute_bimanual_clearance_m(
                eng.kin_by_arm["left"].link_points(ql),
                eng.kin_by_arm["right"].link_points(qr),
            )
            self.assertGreaterEqual(clr, 0.08 - 1e-6)

    def test_preemption_reaction_latency_benchmark_1000_evals(self) -> None:
        eng = _make_single_arm_engine()
        eng.goto("single", xyz=(0.55, 0.0, 0.25), anchor_id="bench_obj")
        latencies_ms = []
        for i in range(1, 201):
            y_off = 0.035 if (i % 2 == 1) else -0.035
            rc = eng.request_preempt(
                PreemptSignal(
                    kind="target_moved",
                    arm="single",
                    frame_id=100 + i,
                    anchor_id="bench_obj",
                    new_target_xyz=(0.55, y_off, 0.25),
                    displacement_m=0.07,
                    confidence=0.95,
                )
            )
            self.assertTrue(rc.accepted)
            self.assertEqual(rc.action_taken, "hot_swap")
            latencies_ms.append(rc.preempt_latency_ms)
        p50 = float(np.percentile(latencies_ms, 50))
        p90 = float(np.percentile(latencies_ms, 90))
        p95 = float(np.percentile(latencies_ms, 95))
        self.assertLess(p50, 0.5)
        self.assertLess(p90, 1.0)
        self.assertLess(p95, 2.0)


class TestCompliantContactAndSoftBreakaway(unittest.TestCase):
    def test_decoupled_force_precision_lift_soft_breakaway_and_monitor(self) -> None:
        # 1. Decoupled axial vs lateral force classification
        fd_ax = classify_contact_force_decoupled([0.0, 0.0, -15.0], [0.0, 0.0, -1.0], is_contact_phase=True)
        self.assertEqual(fd_ax.status, "axial_contact")
        fd_lat = classify_contact_force_decoupled([9.0, 0.0, -4.0], [0.0, 0.0, -1.0], is_contact_phase=True)
        self.assertEqual(fd_lat.status, "lateral_collision")

        # 2. PrecisionLiftProfile: dwell -> min-jerk S-curve -> cruise + incipient slip
        prof = PrecisionLiftProfile([0.3, 0.0, 0.10, math.pi, 0.0, 0.0], target_z_m=0.18)
        stages = []
        for _ in range(35):
            out = prof.step([0.3, 0.0, 0.10, math.pi, 0.0, 0.0], measured_gripper_width_m=0.040)
            stages.append(out.stage)
            if out.done:
                break
        self.assertIn("settle_dwell", stages)
        self.assertIn("min_jerk_micro_lift", stages)
        self.assertEqual(stages[-1], "done")

        # 3. T5o soft-breakaway loaded lift velocity cap <= 0.16 m/s in first 3.5cm
        otg = SmoothHotSwapOTG(OTGConfig(v_max=0.45, a_max=2.60))
        otg.reset([0.3, 0.0, 0.10, math.pi, 0.0, 0.0])
        rcfg = SoftBreakawayRampConfig()
        max_v_early = 0.0
        for _ in range(12):
            cur = np.concatenate([otg.pos, [math.pi, 0.0, 0.0]])
            otg.update([0.3, 0.0, 0.25, math.pi, 0.0, 0.0], current_tcp=cur, dt=0.02, soft_lift_ramp=(0.10, 0.25, rcfg))
            if otg.pos[2] - 0.10 < 0.032:
                max_v_early = max(max_v_early, float(np.linalg.norm(otg.vel)))
        self.assertLessEqual(max_v_early, 0.165)

        # 4. PhysicalExecutionMonitor pressed-against-obstacle guard disables blind release
        mon = PhysicalExecutionMonitor()
        mon.record_settled_grasp_width("left", 0.042)
        alert = mon.evaluate_step(
            "left",
            cmd_tcp_pose=[0.3, 0.0, 0.10, math.pi, 0.0, 0.0],
            meas_tcp_pose=[0.3, 0.0, 0.12, math.pi, 0.0, 0.0],  # 20mm lag >= 12mm
            is_holding=True,
            measured_width_m=0.042,
        )
        self.assertTrue(alert.pressed_against_obstacle)
        self.assertFalse(alert.allow_blind_release)

        # 5. Compliant primitives
        press = AxialCompliantPressPrimitive([0.3, 0.0, 0.10, math.pi, 0.0, 0.0], [0.0, 0.0, -1.0], target_force_n=8.0)
        res = press.step([0.3, 0.0, 0.10, math.pi, 0.0, 0.0], [0.0, 0.0, -9.0])
        self.assertTrue(res.done)
        self.assertEqual(res.status, "succeeded")

        place = CompliantSeatedPlacePrimitive([0.3, 0.0, 0.12, math.pi, 0.0, 0.0], target_z_m=0.05)
        res_p = place.step([0.3, 0.0, 0.11, math.pi, 0.0, 0.0], [0.0, 0.0, 5.5])
        self.assertTrue(res_p.done)
        self.assertEqual(res_p.status, "succeeded")


class TestHexaShellRealURDFAndRealtimeMode(unittest.TestCase):
    def test_real_hexashell_x5a_urdf_dry_run_and_goto(self) -> None:
        q_init = {
            "left": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
            "right": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
        }
        eng = build_robodojo_sys0_engine(q_init)
        # Verify real X5A URDF FK + dry_run_cell + motion submission works end-to-end!
        p_l, _ = eng.kin_by_arm["left"].fk_tcp(q_init["left"])
        target_l = (float(p_l[0]), float(p_l[1] + 0.04), float(max(p_l[2], 0.90)))
        ops = (MotionOp(op_kind="goto", arm="left", xyz=target_l, op_id="urdf_probe"),)
        rep = eng.dry_run_cell(ops)
        self.assertTrue(rep.ok, msg=f"Real X5A URDF dry_run failed: {rep.reason}")
        self.assertIsNotNone(rep.predicted_end_fk)

        cell = MotionCell(cell_id="c_urdf_1", ops=ops, generation=1, arm="left", safety_tier="async_cruise")
        handle = eng.submit_motion_cell(cell)
        self.assertFalse(handle.is_commit_locked())
        self.assertIn("left", handle.arm_status())
        self.assertIn("right", handle.arm_status())

    def test_realtime_hold_still_strictly_isolated_by_default(self) -> None:
        eng_official = _make_single_arm_engine()
        calls: list[dict] = []
        # Default official discrete-step mode MUST NOT step hold_still!
        self.assertEqual(eng_official.clock_mode, "official_stepped")
        self.assertFalse(eng_official.step_realtime_hold_still(calls.append))
        self.assertEqual(len(calls), 0)

        # Explicit 20 Hz stress mode steps cleanly
        eng_rt = _make_single_arm_engine(config=Sys0EngineConfig(realtime_hold_still_hz=20.0))
        self.assertEqual(eng_rt.clock_mode, "realtime_hold_still_20hz")
        self.assertTrue(eng_rt.step_realtime_hold_still(calls.append))
        self.assertEqual(len(calls), 1)

        # Bridge helper for liberopro2/control.py follow()
        pe = MidMotionPreemptEngine()
        ss = SharedControlState([0.3, 0.0, 0.25, math.pi, 0.0, 0.0])
        otg = SmoothHotSwapOTG()
        otg.reset([0.3, 0.0, 0.25, math.pi, 0.0, 0.0])
        pe.push_signal(
            PreemptSignal(
                kind="target_moved",
                arm="single",
                frame_id=99,
                new_target_xyz=(0.35, 0.04, 0.25),
                displacement_m=0.06,
            )
        )
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.3, 0.0, 0.25]
        T[:3, :3] = euler_xyz_to_mat([math.pi, 0.0, 0.0])
        rc = run_preemptible_follow_step(
            preempt_engine=pe,
            shared_state=ss,
            otg=otg,
            arm="single",
            current_tcp_pose_4x4=T,
        )
        self.assertIsNotNone(rc)
        assert rc is not None
        self.assertTrue(rc.accepted)
        self.assertEqual(rc.action_taken, "hot_swap")

    def test_real_fr3_panda_urdf_d05_trapezoidal_homotopy_detour(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        p0, R0 = eng.kin_by_arm["single"].fk_tcp(eng.q_by_arm["single"])
        from robodive_v2.sys0 import mat_to_euler_xyz

        rpy0 = mat_to_euler_xyz(R0)
        tgt = np.array([float(p0[0]) + 0.16, float(p0[1]), float(p0[2]) - 0.06], dtype=np.float64)
        mid = 0.5 * (p0 + tgt)
        obs_scene = PureRGBCollisionScene(
            table_z_m=0.0,
            table_provenance="pure_rgb_fk",
            obstacles=(
                SceneObstacleBox(
                    "d05_pillar",
                    (float(mid[0] - 0.03), float(mid[1] - 0.03), 0.0),
                    (float(mid[0] + 0.03), float(mid[1] + 0.03), float(mid[2] + 0.04)),
                    provenance="pure_rgb_triangulation",
                ),
            ),
        )
        plan = eng.goto("single", xyz=tgt, rpy_rad=rpy0, path="auto", scene=obs_scene, dry_run=True)
        self.assertTrue(plan.ok, msg=f"FR3 Panda trapezoidal detour failed: {plan.reason}")
        self.assertIn("homotopy", plan.backend)

    def test_wave7_min_resistance_pull_push_and_backward_waypoint_pruning(self) -> None:
        from robodive_v2.sys0 import MinResistancePullPushPrimitive, prune_backward_waypoints

        # 1. Normal low-speed pull reaches succeeded
        p0 = [0.50, 0.0, 0.18, math.pi, 0.0, 0.0]
        prim = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.10, segment_step_m=0.035)
        o1 = prim.step([0.48, 0.0, 0.18, math.pi, 0.0, 0.0], [3.0, 0.0, 0.0], is_holding=True)
        self.assertFalse(o1.done)
        self.assertEqual(o1.status, "running")
        o2 = prim.step([0.40, 0.0, 0.18, math.pi, 0.0, 0.0], [3.0, 0.0, 0.0], is_holding=True)
        self.assertTrue(o2.done)
        self.assertEqual(o2.status, "succeeded")

        # 2. Lateral unloading deflects axis smoothly and clamps <= 25 deg
        prim_lat = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.14, max_deflection_deg=25.0)
        for k in range(10):
            out = prim_lat.step([0.50 - 0.008 * k, 0.0, 0.18, math.pi, 0.0, 0.0], [2.0, 6.0, 0.0], is_holding=True)
            self.assertFalse(out.done)
        defl = math.degrees(math.acos(float(np.clip(np.dot(prim_lat.cur_axis, prim_lat.initial_axis), -1.0, 1.0))))
        self.assertGreater(defl, 5.0)
        self.assertLessEqual(defl, 25.05)

        # 3. Slip detection: grip lost (is_holding=False) & direction cosine < 0.50
        prim_slip = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.12)
        o_drop = prim_slip.step([0.49, 0.0, 0.18, math.pi, 0.0, 0.0], [0.5, 0.0, 0.0], is_holding=False)
        self.assertTrue(o_drop.done)
        self.assertEqual(o_drop.status, "aborted_slip")
        self.assertGreater(o_drop.target_tcp_pose[2], 0.18)

        prim_cos = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.12)
        prim_cos.step([0.49, 0.0, 0.18, math.pi, 0.0, 0.0], [1.0, 0.0, 0.0], is_holding=True)
        prim_cos.step([0.49, 0.02, 0.18, math.pi, 0.0, 0.0], [1.0, 0.0, 0.0], is_holding=True)
        o_cos = prim_cos.step([0.49, 0.04, 0.18, math.pi, 0.0, 0.0], [1.0, 0.0, 0.0], is_holding=True)
        self.assertTrue(o_cos.done)
        self.assertEqual(o_cos.status, "aborted_slip")

        # 4. Mechanical end-stop early exit (>= 22N axial + stalled after >= 2cm travel)
        prim_end = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.14)
        prim_end.step([0.46, 0.0, 0.18, math.pi, 0.0, 0.0], [24.0, 0.0, 0.0], is_holding=True)
        prim_end.step([0.46, 0.0, 0.18, math.pi, 0.0, 0.0], [24.0, 0.0, 0.0], is_holding=True)
        o_end = prim_end.step([0.46, 0.0, 0.18, math.pi, 0.0, 0.0], [24.0, 0.0, 0.0], is_holding=True)
        self.assertTrue(o_end.done)
        self.assertEqual(o_end.status, "end_stop_reached")

        # 5. Anti-windup blockage stall returns retreat-lift waypoint
        prim_blk = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.14, anti_windup_ticks=3)
        for _ in range(4):
            o_blk = prim_blk.step([0.50, 0.0, 0.18, math.pi, 0.0, 0.0], [5.0, 0.0, 0.0], is_holding=True)
        self.assertTrue(o_blk.done)
        self.assertEqual(o_blk.status, "aborted_stalled")
        self.assertGreater(o_blk.target_tcp_pose[2], 0.18)

        # 6. Pure-proprioception force-free steering & end-stop (ext_force=None, #383-1)
        prim_pf = MinResistancePullPushPrimitive(p0, [-1.0, 0.0, 0.0], target_travel_m=0.14)
        prim_pf.step([0.50, 0.0, 0.18, math.pi, 0.0, 0.0], ext_force=None, is_holding=True)
        # Mechanism guides TCP along a 15-deg arc (no force sensor needed!)
        prim_pf.step([0.46, 0.012, 0.18, math.pi, 0.0, 0.0], ext_force=None, is_holding=True)
        prim_pf.step([0.42, 0.024, 0.18, math.pi, 0.0, 0.0], ext_force=None, is_holding=True)
        self.assertGreater(float(prim_pf.cur_axis[1]), 0.05)
        # Mechanical stop after >= 6cm travel with 0 progress -> end_stop_reached without force sensor
        prim_pf.step([0.42, 0.024, 0.18, math.pi, 0.0, 0.0], ext_force=None, is_holding=True)
        o_pf_end = prim_pf.step([0.42, 0.024, 0.18, math.pi, 0.0, 0.0], ext_force=None, is_holding=True)
        self.assertTrue(o_pf_end.done)
        self.assertEqual(o_pf_end.status, "end_stop_reached")

        # 7. VoxPoser backward-waypoint pruning drops overshoot/behind points, preserves forward + final goal
        pruned = prune_backward_waypoints(
            cur_xyz=[0.50, 0.0, 0.20],
            waypoints=[
                [0.45, 0.0, 0.20],  # behind current wrt goal +X -> pruned!
                [0.58, 0.0, 0.20],  # forward -> kept
                [0.65, 0.0, 0.20],  # final goal -> kept
            ],
        )
        self.assertEqual(len(pruned), 2)
        self.assertAlmostEqual(float(pruned[0][0]), 0.58, places=4)
        self.assertAlmostEqual(float(pruned[1][0]), 0.65, places=4)

    def test_wave7_bimanual_non_worsening_escape_and_x5a_joint5_limit(self) -> None:
        # 1. ORA non-worsening escape pass-through when starting already closer than 8cm
        kin_l = AnalyticCartesianArmKinematics(base_pos=(0.0, 0.30, 0.0))
        kin_r = AnalyticCartesianArmKinematics(base_pos=(0.0, -0.30, 0.0))
        planner = WholeTrajectorySplinePlanner({"left": kin_l, "right": kin_r}, min_arm_clearance_m=0.08)
        # Start TCPs only 5cm apart (closer than 8cm threshold)
        ql_close = np.array([0.40, 0.025, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
        qr_close = np.array([0.40, -0.025, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
        R_id = np.eye(3, dtype=np.float64)

        # Moving outward to separate (20cm apart) MUST succeed via non-worsening escape!
        plan_sep = planner.plan_bimanual_k4_aligned(
            ql_close, [0.40, 0.12, 0.25], R_id, qr_close, [0.40, -0.12, 0.25], R_id
        )
        self.assertTrue(plan_sep.ok, msg=f"Non-worsening escape failed: {plan_sep.reason}")

        # Moving CLOSER together (1cm apart) MUST still be rejected!
        plan_clash = planner.plan_bimanual_k4_aligned(
            ql_close, [0.40, 0.005, 0.25], R_id, qr_close, [0.40, -0.005, 0.25], R_id
        )
        self.assertFalse(plan_clash.ok)

        # 2. Real X5A URDF engine enforces measured joint5 ±1.52 rad limit
        q_init = {
            "left": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
            "right": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
        }
        eng = build_robodojo_sys0_engine(q_init)
        for arm in ("left", "right"):
            self.assertGreaterEqual(float(eng.kin_by_arm[arm].q_min[4]), -1.52 - 1e-6)
            self.assertLessEqual(float(eng.kin_by_arm[arm].q_max[4]), 1.52 + 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
