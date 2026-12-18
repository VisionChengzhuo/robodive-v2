"""CPU unit tests for `Sys0LiveMotionHook` (live HexaShell dispatch integration)."""

from __future__ import annotations

import math
import sys
import threading
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robodive_v2.sys0 import PreemptReceipt
from robodive_v2.sys0.hexashell_bridge import build_liberopro2_panda_sys0_engine, build_robodojo_sys0_engine
from robodive_v2.sys0.live_driver import LiveMotionHookConfig, Sys0LiveMotionHook


@dataclass
class _MockMove:
    at: Tuple[float, float, float]
    steps: int = 5
    reached: bool = True
    blocked: bool = False
    dropped: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class _MockGrip:
    holding: bool | None = True
    steps: int = 4
    notes: List[str] = field(default_factory=list)


@dataclass
class _MockState:
    at: Tuple[float, float, float]
    holding: bool = False
    step: int = 10


class TestSys0LiveMotionHook(unittest.TestCase):
    def test_segmented_goto_midflight_hotswap_and_abort(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        pos = [0.30, 0.00, 0.30]
        sent_xyzs: List[Tuple[float, float, float]] = []
        depth_called = [False]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "depth":
                depth_called[0] = True
                raise AssertionError("depth must NEVER be called!")
            if name == "state":
                return _MockState(at=(pos[0], pos[1], pos[2]), step=len(sent_xyzs) * 5)
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "goto":
                tgt = args[0]
                sent_xyzs.append(tgt)
                pos[0], pos[1], pos[2] = tgt[0], tgt[1], tgt[2]
                return _MockMove(at=tgt, steps=6)
            return None

        # Simulate D01 6cm Y-shift detected after segment 1 -> hot_swap chases in SAME goto()!
        poll_count = [0]

        def on_rgb_hotswap(payload: dict):
            poll_count[0] += 1
            if poll_count[0] == 1:
                return None, PreemptReceipt(
                    accepted=True,
                    deferred_commit_lock=False,
                    action_taken="hot_swap",
                    preempt_latency_ms=0.15,
                    arm=str(payload["arm"]),
                    residual_goal=(0.54, 0.06, 0.30, 0.0, 0.0, 0.0),
                    reason="d01_shift_6cm",
                    episode_uid=str(payload["episode_uid"]),
                    grasp_rev=int(payload["grasp_rev"]),
                    anchor_id=str(payload["anchor_id"]),
                    goal_rev=int(payload["goal_rev"]),
                    obs_step=int(payload["obs_step"]),
                    generation=int(payload["generation"]),
                )
            return None, None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_segmented_preempt=True),
            on_rgb_frame_cb=on_rgb_hotswap,
        )
        hook.set_active_anchor("single", "target_0")
        wrapped = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        mv = wrapped("goto", ((0.54, 0.00, 0.30),), {})
        self.assertFalse(depth_called[0])
        self.assertGreaterEqual(len(sent_xyzs), 2)
        # Final segment chased the hot-swapped Y=0.06 target!
        self.assertAlmostEqual(sent_xyzs[-1][0], 0.54, places=3)
        self.assertAlmostEqual(sent_xyzs[-1][1], 0.06, places=3)
        self.assertEqual(hook.stats["midmotion_hot_swaps"], 1)
        self.assertTrue(any("hot_swap" in n for n in mv.notes))

        # Now simulate D05 sudden obstacle -> abort_replan stops remaining segments immediately!
        sent_xyzs.clear()
        pos[:] = [0.30, 0.00, 0.30]

        def on_rgb_abort(payload: dict):
            return None, PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=0.10,
                arm=str(payload["arm"]),
                reason="sudden_obstacle_in_path",
                episode_uid=str(payload["episode_uid"]),
                grasp_rev=int(payload["grasp_rev"]),
                anchor_id=str(payload["anchor_id"]),
                goal_rev=int(payload["goal_rev"]),
                obs_step=int(payload["obs_step"]),
                generation=int(payload["generation"]),
            )

        hook2 = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_segmented_preempt=True),
            on_rgb_frame_cb=on_rgb_abort,
        )
        hook2.set_active_anchor("single", "target_0")
        wrapped2 = hook2.wrap_dispatch(raw_dispatch, threading.RLock())
        mv2 = wrapped2("goto", ((0.62, 0.00, 0.30),), {})
        # Aborted right after segment 1 instead of executing all 4 segments!
        self.assertEqual(len(sent_xyzs), 1)
        self.assertFalse(mv2.reached)
        self.assertEqual(hook2.stats["midmotion_aborts"], 1)

    def test_pre_close_gate_and_d17_backoff_and_robodojo_k4_recovery(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        grip_calls = [0]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.4, 0.0, 0.2))
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "gripper":
                grip_calls[0] += 1
                return _MockGrip(holding=False)
            if name == "wait":
                return _MockMove(at=(0.4, 0.0, 0.2), steps=1)
            return None

        # Pre-close gate intercepts D01 abort before executing gripper("close")
        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2"),
            on_rgb_frame_cb=lambda p: (
                None,
                PreemptReceipt(
                    accepted=True,
                    deferred_commit_lock=False,
                    action_taken="abort_replan",
                    preempt_latency_ms=0.1,
                    arm=str(p["arm"]),
                    reason="d01_before_close",
                    episode_uid=str(p["episode_uid"]),
                    grasp_rev=int(p["grasp_rev"]),
                    anchor_id=str(p["anchor_id"]),
                    goal_rev=int(p["goal_rev"]),
                    obs_step=int(p["obs_step"]),
                    generation=int(p["generation"]),
                ),
            ),
        )
        hook.set_active_anchor("single", "target_0")
        wrapped = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        res = wrapped("gripper", ("close",), {})
        self.assertEqual(grip_calls[0], 0)
        self.assertEqual(hook.stats["pre_commit_intercepts"], 1)
        # Returned object MUST be a real HexaShell Grip with .holding == False (never Waited!)
        self.assertIs(res.holding, False)
        self.assertGreater(res.width_m, 0.05)
        self.assertTrue(any("pre_commit_gate" in n for n in res.notes))

        # Closing AGAIN at the same pose MUST obey System-2 immediately (once-only guard, never loop!)
        res_retry = wrapped("gripper", ("close",), {})
        self.assertEqual(grip_calls[0], 1)
        self.assertEqual(hook.stats["pre_commit_intercepts"], 1)
        self.assertIsInstance(res_retry, _MockGrip)

        # D17 consecutive grasp failures trigger backoff recommendation note on 2nd miss
        eng_d17 = build_liberopro2_panda_sys0_engine()
        hook_d17 = Sys0LiveMotionHook(eng_d17, config=LiveMotionHookConfig(benchmark="liberopro2"), on_rgb_frame_cb=None)
        w17 = hook_d17.wrap_dispatch(raw_dispatch, threading.RLock())
        w17("gripper", ("close",), {})
        g2 = w17("gripper", ("close",), {})
        self.assertEqual(hook_d17.stats["d17_backoffs"], 1)
        self.assertTrue(any("d17_backoff" in n for n in g2.notes))

        # RoboDojo K=4 collision recovery when native `both()` fails with arm clash
        q_home = {
            "left": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
            "right": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
        }
        rd_eng = build_robodojo_sys0_engine(q_home)
        pl0, _ = rd_eng.kin_by_arm["left"].fk_tcp(q_home["left"])
        pr0, _ = rd_eng.kin_by_arm["right"].fk_tcp(q_home["right"])
        both_calls: List[dict] = []

        from hexashell.kernel.host import CallFailed as _Cf

        def rd_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "both":
                both_calls.append(dict(kwargs))
                if len(both_calls) == 1:
                    raise _Cf("NotExecuted", "the arms would come within 6 cm of each other on the way")
                return {"ok": True}
            return None

        rd_hook = Sys0LiveMotionHook(rd_eng, config=LiveMotionHookConfig(benchmark="robodojo"))
        w_rd = rd_hook.wrap_dispatch(rd_dispatch, threading.RLock())
        out = w_rd(
            "both",
            (),
            {
                "left": {"xyz": (float(pl0[0] + 0.12), float(pl0[1] + 0.10), 0.98)},
                "right": {"xyz": (float(pr0[0] - 0.12), float(pr0[1] + 0.10), 0.98)},
                "together": True,
            },
        )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(rd_hook.stats["k4_recoveries"], 1)
        # 1st failed straight-line + 2nd K=4 via midpoint + 3rd final target
        self.assertEqual(len(both_calls), 3)

        # RoboDojo long goto MUST NOT be segmented (preserves HexaShell motion=v2 cruise profile!)
        rd_gotos: List[tuple] = []

        def rd_goto_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "goto":
                rd_gotos.append(args)
                return _MockMove(at=args[1], steps=11)
            return _MockState(at=(-0.39, -0.15, 0.86))

        rd_hook2 = Sys0LiveMotionHook(
            rd_eng,
            config=LiveMotionHookConfig(benchmark="robodojo"),
            on_rgb_frame_cb=lambda _p: (None, None),
        )
        w_rd2 = rd_hook2.wrap_dispatch(rd_goto_dispatch, threading.RLock())
        w_rd2("goto", ("left", (0.05, -0.08, 0.83)), {})
        self.assertEqual(len(rd_gotos), 1)
        self.assertEqual(rd_hook2.stats["segmented_gotos"], 0)

        # RoboDojo gripper("close") MUST NOT run LIBERO D01 pre_commit_gate (static dual-arm env!)
        rd_grip_calls = [0]

        def rd_grip_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "gripper":
                rd_grip_calls[0] += 1
                return _MockGrip(holding=True)
            if name == "state":
                return _MockState(at=(-0.24, -0.09, 0.85))
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            return None

        rd_hook_no_gate = Sys0LiveMotionHook(
            rd_eng,
            config=LiveMotionHookConfig(benchmark="robodojo"),
            on_rgb_frame_cb=lambda _p: (
                None,
                PreemptReceipt(
                    accepted=True,
                    deferred_commit_lock=False,
                    action_taken="abort_replan",
                    preempt_latency_ms=0.1,
                    arm="left",
                    reason="false_other_arm_motion",
                ),
            ),
        )
        w_rd_g = rd_hook_no_gate.wrap_dispatch(rd_grip_dispatch, threading.RLock())
        g_rd = w_rd_g("gripper", ("left", "close"), {})
        self.assertEqual(rd_grip_calls[0], 1)
        self.assertIs(g_rd.holding, True)
        self.assertEqual(rd_hook_no_gate.stats["pre_commit_intercepts"], 0)
        self.assertEqual(rd_hook_no_gate.stats["midmotion_rgb_polls"], 0)

    def test_wave2_zero_step_tax_on_short_and_vertical_moves_plus_pre_close_d01_chase(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        pos = [0.60, 0.16, 0.14]
        goto_calls: List[Tuple[float, float, float]] = []
        grip_positions: List[Tuple[float, float, float]] = []

        sim_step_w2 = [0]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(pos[0], pos[1], pos[2]), step=sim_step_w2[0])
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "goto":
                tgt = args[0]
                goto_calls.append(tgt)
                pos[0], pos[1], pos[2] = tgt[0], tgt[1], tgt[2]
                sim_step_w2[0] += 6
                return _MockMove(at=tgt, steps=6)
            if name == "gripper":
                grip_positions.append((pos[0], pos[1], pos[2]))
                return _MockGrip(holding=True)
            return None

        # Pending D01 8.8cm shift caught at end of descent (reproduces real Astra canary!)
        pending: List[PreemptReceipt] = []

        def consume_pending():
            return pending.pop(0) if pending else None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2"),
            on_rgb_frame_cb=lambda _p: (None, None),
            consume_pending_receipt_fn=consume_pending,
        )
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Pure vertical descent (12cm) MUST NOT be segmented (zero extra settle stops!)
        w("goto", ((0.596, 0.159, 0.020),), {})
        self.assertEqual(len(goto_calls), 1)
        self.assertEqual(hook.stats["segmented_gotos"], 0)

        # 2. Normal 15cm horizontal carry (<22cm) MUST NOT be segmented!
        pos[:] = [0.60, 0.16, 0.10]
        w("goto", ((0.72, 0.16, 0.10),), {})
        self.assertEqual(len(goto_calls), 2)
        self.assertEqual(hook.stats["segmented_gotos"], 0)

        # 2b. Even a 35cm cross-table move MUST NOT be segmented under default config (0 extra settle steps!)
        pos[:] = [0.596, 0.241, 0.194]
        w("goto", ((0.646, -0.103, 0.110),), {})
        self.assertEqual(len(goto_calls), 3)
        self.assertEqual(hook.stats["segmented_gotos"], 0)

        # 2c. Even when opt-in enable_segmented_preempt=True, 30cm move MUST NOT split if tracking is unarmed!
        hook_unarmed = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_segmented_preempt=True),
            on_rgb_frame_cb=lambda _p: (None, None),
            is_tracking_armed_fn=lambda: False,
        )
        w_unarmed = hook_unarmed.wrap_dispatch(raw_dispatch, threading.RLock())
        pos[:] = [0.30, 0.0, 0.25]
        goto_calls.clear()
        w_unarmed("goto", ((0.60, 0.0, 0.25),), {})
        self.assertEqual(len(goto_calls), 1)
        self.assertEqual(hook_unarmed.stats["segmented_gotos"], 0)

        # 3. Pre-Close One-Shot Chase consumes pending D01 8.8cm hot_swap and grasps AT moved target (2-leg)!
        pos[:] = [0.596, 0.159, 0.020]
        goto_calls.clear()
        hook.set_active_anchor("single", "target_0")
        ep_u, _, g_r, anc_i, goal_r, _ = hook.get_binding_tuple("single")
        pending.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="hot_swap",
                preempt_latency_ms=0.14,
                arm="single",
                residual_goal=(0.620, 0.241, 0.020, 0.0, 0.0, 0.0),
                reason="smooth_hotswap_chase:88.0mm",
                episode_uid=ep_u,
                grasp_rev=g_r,
                anchor_id=anc_i,
                goal_rev=goal_r,
                obs_step=sim_step_w2[0],
            )
        )
        g = w("gripper", ("close",), {})
        self.assertEqual(hook.stats["pre_commit_chase_swaps"], 1)
        # 2-leg smooth chase: (0.620, 0.241, 0.070) -> (0.620, 0.241, 0.020)
        self.assertEqual(len(goto_calls), 2)
        self.assertAlmostEqual(goto_calls[0][2], 0.070, places=3)
        self.assertAlmostEqual(goto_calls[1][0], 0.620, places=3)
        self.assertAlmostEqual(goto_calls[1][1], 0.241, places=3)
        self.assertAlmostEqual(goto_calls[1][2], 0.020, places=3)
        # Closed gripper directly on the moved target!
        self.assertEqual(len(grip_positions), 1)
        self.assertAlmostEqual(grip_positions[0][0], 0.620, places=3)
        self.assertAlmostEqual(grip_positions[0][1], 0.241, places=3)
        self.assertTrue(any("pre_commit_chase" in n for n in g.notes))

        # 4. gripper("open") MUST NEVER execute pre_commit_chase even if a hot_swap receipt is pending!
        pending.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="hot_swap",
                preempt_latency_ms=0.12,
                arm="single",
                residual_goal=(0.671, 0.181, 0.052, 0.0, 0.0, 0.0),
                reason="false_plate_rim_shift:54.0mm",
            )
        )
        pos[:] = [0.715, 0.151, 0.052]
        goto_calls.clear()
        g_open = w("gripper", ("open",), {})
        self.assertEqual(len(goto_calls), 0)
        self.assertEqual(hook.stats["pre_commit_chase_swaps"], 1)
        self.assertAlmostEqual(grip_positions[-1][0], 0.715, places=3)
        self.assertFalse(any("pre_commit_chase" in n for n in g_open.notes))

    def test_wave3_t4j_corridor_guard_and_t5o_loaded_lift_soft_breakaway(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        pos = [0.68, -0.14, 0.03]
        holding = [False]
        seen_kwargs: List[dict] = []
        block_next = [False]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(pos[0], pos[1], pos[2]), holding=holding[0])
            if name == "goto":
                seen_kwargs.append(dict(kwargs))
                tgt = args[0]
                if block_next[0]:
                    return _MockMove(at=(pos[0], pos[1], pos[2]), reached=False, blocked=True)
                pos[0], pos[1], pos[2] = tgt[0], tgt[1], tgt[2]
                return _MockMove(at=tgt, reached=True, blocked=False)
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Empty vertical lift -> NO speed cap!
        holding[0] = False
        w("goto", ((0.68, -0.14, 0.11),), {})
        self.assertIsNone(seen_kwargs[-1].get("speed"))
        self.assertEqual(hook.stats["loaded_lift_soft_ramps"], 0)

        # 2. Loaded pure vertical lift -> T5o speed=0.14 applied automatically!
        pos[:] = [0.68, -0.14, 0.03]
        holding[0] = True
        w("goto", ((0.68, -0.14, 0.11),), {})
        self.assertAlmostEqual(seen_kwargs[-1].get("speed"), 0.14, places=3)
        self.assertEqual(hook.stats["loaded_lift_soft_ramps"], 1)

        # 3. Loaded horizontal carry -> NO speed cap (zero cruise tax)!
        w("goto", ((0.55, 0.05, 0.11),), {})
        self.assertIsNone(seen_kwargs[-1].get("speed"))
        self.assertEqual(hook.stats["loaded_lift_soft_ramps"], 1)

        # 4. T4j RepeatedCorridorObstructionTracker: 1st block silent, 2nd block within 5cm XY emits guard note!
        block_next[0] = True
        mv1 = w("goto", ((0.680, -0.136, 0.194),), {})
        self.assertEqual(hook.stats["corridor_guard_notes"], 0)
        self.assertFalse(any("corridor_guard" in n for n in mv1.notes))

        mv2 = w("goto", ((0.685, -0.140, 0.190),), {})
        self.assertEqual(hook.stats["corridor_guard_notes"], 1)
        self.assertTrue(any("corridor_guard" in n for n in mv2.notes))

        # 5. reset_episode clears corridor history (zero cross-episode memory!)
        hook.reset_episode()
        mv3 = w("goto", ((0.680, -0.136, 0.194),), {})
        self.assertEqual(hook.stats["corridor_guard_notes"], 0)
        self.assertFalse(any("corridor_guard" in n for n in mv3.notes))

    def test_wave4_robodojo_both_live_joint_k4_by_and_sequential_fallback(self) -> None:
        q_home = {
            "left": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
            "right": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
        }
        rd_eng = build_robodojo_sys0_engine(q_home)
        q_live_l = np.array([0.10, 0.60, 0.80, -0.60, 0.0, 0.0])
        q_live_r = np.array([-0.10, 0.60, 0.80, -0.60, 0.0, 0.0])
        pl_live, _ = rd_eng.kin_by_arm["left"].fk_tcp(q_live_l)
        pr_live, _ = rd_eng.kin_by_arm["right"].fk_tcp(q_live_r)

        @dataclass
        class _ArmSt:
            at: Tuple[float, float, float]
            joints: Tuple[float, ...]
            holding: bool = False

        @dataclass
        class _DualSt:
            left: _ArmSt
            right: _ArmSt
            step: int = 25

        both_calls: List[dict] = []

        from hexashell.kernel.host import CallFailed as _Cf4

        def rd_dispatch_k4(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _DualSt(
                    left=_ArmSt(at=(float(pl_live[0]), float(pl_live[1]), float(pl_live[2])), joints=tuple(q_live_l)),
                    right=_ArmSt(at=(float(pr_live[0]), float(pr_live[1]), float(pr_live[2])), joints=tuple(q_live_r)),
                )
            if name == "both":
                both_calls.append(dict(kwargs))
                if len(both_calls) == 1:
                    raise _Cf4("NotExecuted", "the arms would come within 5 cm of each other on the way")
                return {"ok": True}
            return None

        hook = Sys0LiveMotionHook(rd_eng, config=LiveMotionHookConfig(benchmark="robodojo"))
        w = hook.wrap_dispatch(rd_dispatch_k4, threading.RLock())
        # Relative `by=` + `grip='open'` -> live state synced, K=4 midpoint strips `grip`, final leg preserves `grip`!
        out = w(
            "both",
            (),
            {
                "left": {"by": (0.12, 0.10, -0.04), "grip": "open"},
                "right": {"by": (-0.12, 0.10, -0.04), "grip": "open"},
                "together": True,
            },
        )
        self.assertEqual(out, {"ok": True})
        self.assertEqual(hook.stats["both_calls"], 1)
        self.assertEqual(hook.stats["k4_recoveries"], 1)
        self.assertEqual(len(both_calls), 3)
        # Live joints were synced into engine!
        np.testing.assert_allclose(rd_eng.q_by_arm["left"], q_live_l, atol=1e-6)
        # Midpoint leg stripped `grip` and resolved `by` -> `xyz`; final leg preserved `grip='open'`!
        self.assertNotIn("grip", both_calls[1]["left"])
        self.assertNotIn("by", both_calls[1]["left"])
        self.assertEqual(both_calls[2]["left"].get("grip"), "open")

        # Sequential fallback when even K=4 2-leg clashes -> executes left then right with absolute xyz & returns real Both!
        seq_gotos: List[Tuple[str, Any, dict]] = []

        def rd_dispatch_always_clash(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _DualSt(
                    left=_ArmSt(at=(float(pl_live[0]), float(pl_live[1]), float(pl_live[2])), joints=tuple(q_live_l)),
                    right=_ArmSt(at=(float(pr_live[0]), float(pr_live[1]), float(pr_live[2])), joints=tuple(q_live_r)),
                )
            if name == "both":
                raise _Cf4("NotExecuted", "the arms would come within 4 cm of each other on the way")
            if name == "goto":
                seq_gotos.append((args[0], args[1] if len(args) > 1 else None, dict(kwargs)))
                return _MockMove(at=args[1] if len(args) > 1 else (0.0, 0.0, 0.9), steps=7)
            return None

        w2 = hook.wrap_dispatch(rd_dispatch_always_clash, threading.RLock())
        res_fb = w2(
            "both",
            (),
            {
                "left": {"by": (0.05, 0.02, 0.0)},
                "right": {"by": (-0.05, 0.02, 0.0)},
                "together": False,
            },
        )
        self.assertEqual(hook.stats["k4_sequential_fallbacks"], 1)
        self.assertEqual(len(seq_gotos), 2)
        self.assertEqual(seq_gotos[0][0], "left")
        self.assertEqual(seq_gotos[1][0], "right")
        # Absolute xyz resolved (never double-applying `by=`!)
        self.assertNotIn("by", seq_gotos[0][2])
        self.assertEqual(res_fb.steps, 14)
        self.assertIsNotNone(res_fb.left)
        self.assertIsNotNone(res_fb.right)

    def test_wave5_unified_frame_id_and_generation_sync(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        seen_payloads: List[dict] = []
        hub_fid = [41]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.5, 0.0, 0.2), step=15)
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            if name == "gripper":
                return _MockGrip(holding=True)
            return None

        def on_rgb(payload: dict):
            seen_payloads.append(dict(payload))
            return None, None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2"),
            on_rgb_frame_cb=on_rgb,
            get_frame_id_fn=lambda: hub_fid[0],
        )
        hook.on_generation_change(7)
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        w("gripper", ("close",), {})
        self.assertEqual(len(seen_payloads), 1)
        self.assertEqual(seen_payloads[0]["frame_id"], 41)
        self.assertEqual(seen_payloads[0]["generation"], 7)

        # Stale generation (<7) MUST be rejected by engine.preempt_engine
        from robodive_v2.sys0.contracts import PreemptSignal

        r_stale = eng.request_preempt(
            PreemptSignal(
                kind="target_moved",
                arm="single",
                frame_id=42,
                generation=5,
                displacement_m=0.06,
                confidence=0.95,
            )
        )
        self.assertFalse(r_stale.accepted)
        self.assertIn("stale_generation", r_stale.reason)

        # reset_episode clears generation cleanly (zero cross-episode state)
        hook.reset_episode()
        hub_fid[0] = 2
        w("gripper", ("close",), {})
        self.assertEqual(seen_payloads[-1]["frame_id"], 2)
        self.assertEqual(seen_payloads[-1]["generation"], 0)

    def test_wave5_not_executed_zero_step_ik_hint(self) -> None:
        from hexashell.kernel.host import CallFailed

        eng = build_liberopro2_panda_sys0_engine()
        dry_run_probes: List[Tuple[Tuple[float, float, float], dict]] = []

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.50, 0.00, 0.25), step=40)
            if name == "goto":
                if kwargs.get("dry_run"):
                    dry_run_probes.append((args[0], dict(kwargs)))
                    ok = kwargs.get("pitch") == 65.0 or args[0][2] > 0.04
                    return _MockMove(at=args[0], steps=0, reached=ok)
                raise CallFailed("NotExecuted", "target unreachable at pitch 90")
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        with self.assertRaises(CallFailed) as ctx:
            w("goto", ((0.76, -0.08, 0.015),), {"pitch": 90})
        self.assertEqual(ctx.exception.kind, "NotExecuted")
        self.assertIn("sys0_ik_hint", ctx.exception.text)
        self.assertIn("pitch=65", ctx.exception.text)
        self.assertEqual(hook.stats["ik_unreachable_hints"], 1)
        self.assertTrue(all(kw.get("dry_run") is True for _, kw in dry_run_probes))

        # RoboDojo both() non-clash NotExecuted (e.g. wrist singularity) also gets zero-step IK hint!
        rd_eng = build_robodojo_sys0_engine(
            {
                "left": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
                "right": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
            }
        )

        def rd_singularity_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "both":
                raise CallFailed("NotExecuted", "left: wrist singularity; nothing moved")
            if name == "goto" and kwargs.get("dry_run"):
                ok = kwargs.get("pitch") == 45.0
                return _MockMove(at=args[1], steps=0, reached=ok)
            return None

        rd_hook = Sys0LiveMotionHook(rd_eng, config=LiveMotionHookConfig(benchmark="robodojo"))
        w_rd = rd_hook.wrap_dispatch(rd_singularity_dispatch, threading.RLock())
        with self.assertRaises(CallFailed) as ctx_rd:
            w_rd("both", (), {"left": {"xyz": (-0.25, -0.15, 0.80), "pitch": 90}, "right": {"grip": "open"}})
        self.assertEqual(ctx_rd.exception.kind, "NotExecuted")
        self.assertIn("(left)", ctx_rd.exception.text)
        self.assertIn("pitch=45", ctx_rd.exception.text)
        self.assertEqual(rd_hook.stats["ik_unreachable_hints"], 1)

        # Already-stretched armserver lock emits 0ms post-home re-approach hint without useless dry_run loops
        stretched_probes = [0]

        def stretched_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.76, -0.15, 0.11), step=60)
            if name == "goto":
                if kwargs.get("dry_run"):
                    stretched_probes[0] += 1
                    return _MockMove(at=args[0], steps=0, reached=False)
                raise CallFailed("NotExecuted", "Move: NOT executed - the arm is stretched almost straight now")
            return None

        w_st = hook.wrap_dispatch(stretched_dispatch, threading.RLock())
        with self.assertRaises(CallFailed) as ctx_st:
            w_st("goto", ((0.56, -0.06, 0.13),), {"pitch": 75})
        self.assertEqual(stretched_probes[0], 0)
        self.assertIn("sys0_ik_hint", ctx_st.exception.text)
        self.assertIn("60-75", ctx_st.exception.text)

    def test_wave5_rotation_aware_proprio_stall_and_release_floor_guard(self) -> None:
        from robodive_v2.sys0 import RotationAwareProprioStallDetector

        det = RotationAwareProprioStallDetector(min_stall_ticks=3)
        tgt = (0.60, 0.00, 0.20, 0.0, 1.57, 1.20)
        # Pure wrist yaw rotation at constant xyz MUST NEVER trigger false proprio_stall!
        for k in range(6):
            st = det.observe("single", (0.60, 0.00, 0.20, 0.0, 1.57, 0.10 * k), tgt)
            self.assertFalse(st.stalled)
        # Truly frozen pose (both xyz and rpy stuck away from target) MUST trigger at tick 3!
        for k in range(3):
            st = det.observe("single", (0.60, 0.00, 0.20, 0.0, 1.57, 0.50), tgt)
        self.assertTrue(st.stalled)
        self.assertEqual(st.reason, "proprio_stall")
        det.reset()

        # <1ms cached-support Release Floor guard: high mid-air open guarded once, 2nd call obeys System-2!
        eng = build_liberopro2_panda_sys0_engine()
        pos = [0.60, 0.15, 0.28]  # 28cm above cached support z=0.02 (>18cm)
        holding = [True]
        open_calls = [0]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(pos[0], pos[1], pos[2]), holding=holding[0], step=30)
            if name == "gripper":
                open_calls[0] += 1
                holding[0] = False
                return _MockGrip(holding=False)
            return None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_release_floor_guard=True),
            get_support_surface_z_fn=lambda _xy: 0.02,
        )
        # Default config MUST keep enable_release_floor_guard=False (never false-block elevated drawers/shelves!)
        self.assertFalse(LiveMotionHookConfig().enable_release_floor_guard)
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        # 1st high-air open while holding -> safely refused (holding=True!)
        g1 = w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 0)
        self.assertIs(g1.holding, True)
        self.assertEqual(hook.stats["release_floor_guards"], 1)
        self.assertTrue(any("sys0_release_floor" in n for n in g1.notes))
        # 2nd explicit open at same pose -> obeys System-2 immediately (never deadlocks!)
        g2 = w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 1)
        self.assertIs(g2.holding, False)
        # Low-height open (8cm above support <= 18cm) -> executes immediately on 1st try!
        pos[2] = 0.10
        holding[0] = True
        g3 = w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 2)
        self.assertEqual(hook.stats["release_floor_guards"], 1)

    def test_wave6_blocked_inventory_yaw_flip_and_wrist_headroom(self) -> None:
        from hexashell.kernel.host import CallFailed
        from robodive_v2.sys0 import BlockedInventoryTracker

        # 1. Digit-normalized failure dedup + D3 2cm/0.1rad FIFO max 6 buckets + reset()
        inv = BlockedInventoryTracker(max_buckets=6)
        self.assertEqual(
            inv.normalize_failure_sig("NotExecuted at (0.612, -0.104, 0.015) err 23.4mm"),
            inv.normalize_failure_sig("NotExecuted at (0.635, -0.118, 0.022) err 41.0mm"),
        )
        # Fill 7 distinct buckets -> FIFO caps at 6!
        for k in range(7):
            inv.record_failure("single", f"err_{k}", pose_xyz=(0.1 * k, 0.0, 0.1), is_contact_failure=False)
        self.assertEqual(len(inv._pose_buckets), 6)
        # Repeating same 2cm pose bucket triggers rejected_pose_repeat=2x
        note_rep = inv.record_failure("single", "different_err", pose_xyz=(0.605, 0.004, 0.103), is_contact_failure=False)
        self.assertIsNotNone(note_rep)
        self.assertIn("rejected_pose_repeat=2x", note_rep)
        inv.reset()
        self.assertEqual(len(inv._pose_buckets), 0)

        # 2. Empty-hand Rz(pi) yaw+/-180 zero-step probe + read-only wrist_headroom < 0.65 rad + 0-byte healthy move
        eng = build_liberopro2_panda_sys0_engine()
        # Put Panda joint 6 (wrist yaw) 0.25 rad from upper limit -> headroom < 0.65 rad!
        q_near_limit = eng.q_by_arm["single"].copy()
        q_near_limit[-1] = float(eng.kin_by_arm["single"].q_max[-1]) - 0.25
        holding_flag = [False]
        fail_goto = [False]

        @dataclass
        class _JointState:
            at: Tuple[float, float, float]
            joints: Tuple[float, ...]
            holding: bool = False
            step: int = 20

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _JointState(at=(0.55, 0.0, 0.18), joints=tuple(q_near_limit), holding=holding_flag[0])
            if name == "goto":
                if kwargs.get("dry_run"):
                    # Only yaw=-170 (Rz180 flip of yaw=10) is reachable!
                    ok = kwargs.get("yaw") is not None and abs(float(kwargs["yaw"]) - (-170.0)) < 2.0
                    return _MockMove(at=args[0], steps=0, reached=ok)
                if fail_goto[0]:
                    raise CallFailed("NotExecuted", "wrist joint limit at yaw 10")
                return _MockMove(at=args[0], steps=8, reached=True, blocked=False)
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # Healthy move -> 0 bytes added (NO wrist_headroom or blocked_inventory spam!)
        mv_ok = w("goto", ((0.60, 0.0, 0.15),), {"pitch": 90, "yaw": 10})
        self.assertEqual(mv_ok.notes, [])
        self.assertEqual(hook.stats["wrist_headroom_notes"], 0)
        self.assertEqual(hook.stats["blocked_inventory_notes"], 0)

        # Empty-hand NotExecuted -> Rz(pi) yaw=-170 probe succeeds + wrist_headroom < 0.65 rad noted!
        fail_goto[0] = True
        with self.assertRaises(CallFailed) as ctx1:
            w("goto", ((0.62, -0.05, 0.03),), {"pitch": 90, "yaw": 10})
        self.assertIn("yaw=-170(Rz180)", ctx1.exception.text)
        self.assertIn("sys0_wrist_headroom", ctx1.exception.text)
        self.assertEqual(hook.stats["yaw_flip_probes_ok"], 1)
        self.assertEqual(hook.stats["wrist_headroom_notes"], 1)

        # Repeating same 2cm pose triggers consolidated [sys0_blocked_inventory] (rejected_pose_repeat=2x & stagnation_alert=2)!
        with self.assertRaises(CallFailed) as ctx2:
            w("goto", ((0.624, -0.048, 0.032),), {"pitch": 90, "yaw": 10})
        self.assertIn("sys0_blocked_inventory", ctx2.exception.text)
        self.assertIn("rejected_pose_repeat=2x", ctx2.exception.text)
        self.assertIn("stagnation_alert=2", ctx2.exception.text)

        # Holding an object MUST NOT suggest yaw+/-180 flip!
        holding_flag[0] = True
        with self.assertRaises(CallFailed) as ctx3:
            w("goto", ((0.68, 0.05, 0.03),), {"pitch": 90, "yaw": 10})
        self.assertNotIn("Rz180", ctx3.exception.text)
        # Count stayed at 2 (from the 2 empty-hand calls above) and did NOT increment while holding!
        self.assertEqual(hook.stats["yaw_flip_probes_ok"], 2)

        # reset_episode clears all Wave-6 state cleanly!
        hook.reset_episode()
        self.assertEqual(len(hook.blocked_inventory._pose_buckets), 0)
        self.assertEqual(hook.stats["blocked_inventory_notes"], 0)
        self.assertEqual(hook.stats["wrist_headroom_notes"], 0)

    def test_wave7_low_wrist_lift_and_short_move_not_executed_bugfix(self) -> None:
        from hexashell.kernel.host import CallFailed

        eng = build_liberopro2_panda_sys0_engine()
        calls: List[Tuple[str, tuple, dict]] = []
        state_at = [(0.55, 0.0, 0.14)]
        state_ang = [(15.0, 0.0, 0.0)]  # low-altitude side grasp!
        fail_non_dry = [False]

        @dataclass
        class _AngState:
            at: Tuple[float, float, float]
            angles: Tuple[float, float, float]
            holding: bool = False
            step: int = 10

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            calls.append((name, args, dict(kwargs)))
            if name == "state":
                return _AngState(at=state_at[0], angles=state_ang[0], holding=False)
            if name == "goto":
                if kwargs.get("dry_run"):
                    # Only approach-1.5cm retract probe succeeds!
                    tgt = args[0]
                    ok = float(tgt[0]) < 0.67
                    return _MockMove(at=tgt, steps=0, reached=ok)
                if fail_non_dry[0]:
                    raise CallFailed("NotExecuted", "target slightly out of reach")
                tgt = args[0]
                state_at[0] = tgt
                return _MockMove(at=tgt, steps=6, reached=True)
            return None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(
                benchmark="liberopro2",
                enable_segmented_preempt=False,
                enable_low_wrist_reorient_clearance=True,
            ),
            on_rgb_frame_cb=lambda payload: (None, None),
            is_dynamic_motion_detected_fn=lambda: True,
        )
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Low-altitude (z=0.14) side grasp (pitch=15) -> horizontal move with pitch=90 (|dp|=75>=30)
        # MUST first lift in-place +7.5cm (to z=0.215) preserving pitch=15, then move to target!
        mv = w("goto", ((0.68, 0.12, 0.16),), {"pitch": 90, "yaw": 0})
        goto_calls = [c for c in calls if c[0] == "goto"]
        self.assertEqual(len(goto_calls), 2)
        self.assertAlmostEqual(goto_calls[0][1][0][2], 0.215, places=3)
        self.assertAlmostEqual(goto_calls[0][2]["pitch"], 15.0, places=1)
        self.assertEqual(hook.stats["low_wrist_clearance_lifts"], 1)
        self.assertTrue(any("sys0_low_wrist_lift" in n for n in mv.notes))

        # 2. Distal r_xy > 0.74m caps clearance lift at z <= 0.22m!
        calls.clear()
        state_at[0] = (0.76, 0.0, 0.16)
        state_ang[0] = (10.0, 0.0, 0.0)
        w("goto", ((0.62, 0.10, 0.16),), {"pitch": 90, "yaw": 0})
        goto_distal = [c for c in calls if c[0] == "goto"]
        self.assertEqual(len(goto_distal), 2)
        self.assertAlmostEqual(goto_distal[0][1][0][2], 0.22, places=3)

        # 3. Normal top-down grasp (pitch=88 -> 90 AND pitch=90 -> 15 side approach) -> 0 lifts, 0 step tax!
        calls.clear()
        state_at[0] = (0.55, 0.0, 0.14)
        state_ang[0] = (88.0, 0.0, 0.0)
        w("goto", ((0.65, 0.05, 0.12),), {"pitch": 90, "yaw": 0})
        self.assertEqual(len([c for c in calls if c[0] == "goto"]), 1)
        calls.clear()
        state_at[0] = (0.55, 0.0, 0.20)
        state_ang[0] = (90.0, 0.0, 0.0)
        w("goto", ((0.68, -0.05, 0.18),), {"pitch": 15, "yaw": -90})
        self.assertEqual(len([c for c in calls if c[0] == "goto"]), 1)
        self.assertEqual(hook.stats["low_wrist_clearance_lifts"], 2)

        # 4. #351-2 bugfix: dynamic mode ON + short (<22cm) goto raising NotExecuted MUST NOT bypass
        # zero-step IK probes (including approach-1.5cm)!
        fail_non_dry[0] = True
        state_at[0] = (0.58, 0.0, 0.18)
        state_ang[0] = (90.0, 0.0, 0.0)
        with self.assertRaises(CallFailed) as ctx:
            w("goto", ((0.68, 0.0, 0.18),), {"pitch": 90, "yaw": 0})
        self.assertIn("approach-1.5cm", ctx.exception.text)

    def test_wave7_empty_yaw_flip_auto_retry_and_thin_object_guard(self) -> None:
        from hexashell.kernel.host import CallFailed

        eng = build_liberopro2_panda_sys0_engine()
        state_holder = [{"holding": False, "goal": 1.0, "gripper": 1.0}]

        @dataclass
        class _ThinState:
            at: Tuple[float, float, float]
            holding: bool
            goal: float
            gripper: float
            step: int = 12

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                s = state_holder[0]
                return _ThinState(at=(0.55, 0.0, 0.18), holding=s["holding"], goal=s["goal"], gripper=s["gripper"])
            if name == "goto":
                yaw = kwargs.get("yaw", 0.0)
                if yaw is not None and abs(float(yaw) - (-170.0)) < 2.0:
                    return _MockMove(at=args[0], steps=0 if kwargs.get("dry_run") else 7, reached=True)
                if kwargs.get("dry_run"):
                    return _MockMove(at=args[0], steps=0, reached=False)
                raise CallFailed("NotExecuted", "wrist limit at yaw=10")
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Empty-hand NotExecuted auto-retries yaw=-170 transparently in SAME turn!
        mv = w("goto", ((0.62, -0.05, 0.05),), {"pitch": 90, "yaw": 10})
        self.assertTrue(mv.reached)
        self.assertEqual(hook.stats["yaw_flip_auto_retries"], 1)
        self.assertTrue(any("sys0_yaw_flip_retry" in n for n in mv.notes))

        # 2. Thin held object (holding=False, goal=0.0, gripper=0.025) MUST NOT flip yaw±180!
        state_holder[0] = {"holding": False, "goal": 0.0, "gripper": 0.025}
        with self.assertRaises(CallFailed) as ctx:
            w("goto", ((0.62, -0.05, 0.05),), {"pitch": 90, "yaw": 10})
        self.assertEqual(hook.stats["yaw_flip_auto_retries"], 1)
        self.assertNotIn("Rz180", ctx.exception.text)

    def test_wave7_on_demand_dynamic_air_realign_and_rekep_drop_abort(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        dyn_flag = [False]
        drop_flag = [False]
        seg_targets: List[Tuple[float, float, float]] = []

        sim_step = [10]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.25, 0.0, 0.24), holding=False, step=sim_step[0])
            if name == "image":
                return np.zeros((32, 32, 3), dtype=np.uint8)
            if name == "goto":
                tgt = args[0]
                sim_step[0] += 8
                seg_targets.append(tgt)
                return _MockMove(at=tgt, steps=8, reached=True, dropped=drop_flag[0])
            return None

        def on_rgb(payload: dict) -> Tuple[Any, Any]:
            return (
                None,
                PreemptReceipt(
                    accepted=True,
                    deferred_commit_lock=False,
                    action_taken="hot_swap",
                    preempt_latency_ms=0.05,
                    arm=str(payload["arm"]),
                    residual_goal=(0.58, 0.08, 0.06, math.pi, 0.0, 0.0),
                    reason="target_moved",
                    episode_uid=str(payload["episode_uid"]),
                    grasp_rev=int(payload["grasp_rev"]),
                    anchor_id=str(payload["anchor_id"]),
                    goal_rev=int(payload["goal_rev"]),
                    obs_step=int(payload["obs_step"]),
                    generation=int(payload["generation"]),
                ),
            )

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_segmented_preempt=False),
            on_rgb_frame_cb=on_rgb,
            is_dynamic_motion_detected_fn=lambda: dyn_flag[0],
        )
        hook.set_active_anchor("single", "target_0")
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Static episode (dyn_flag=False): 0 segmented gotos (0 step tax!)
        w("goto", ((0.55, 0.0, 0.06),), {})
        self.assertEqual(hook.stats["segmented_gotos"], 0)
        self.assertEqual(len(seg_targets), 1)

        # 2. Dynamic episode (dyn_flag=True): 1-midpoint hot_swap while elevated -> altitude-hold air re-align!
        seg_targets.clear()
        dyn_flag[0] = True
        mv_dyn = w("goto", ((0.55, 0.0, 0.06),), {})
        self.assertEqual(hook.stats["segmented_gotos"], 1)
        self.assertEqual(hook.stats["air_realign_hotswaps"], 1)
        self.assertTrue(any("altitude-hold air re-align" in n for n in mv_dyn.notes))
        # Second segment holds elevated Z over new XY (0.58, 0.08) before descending to z=0.06!
        self.assertGreaterEqual(len(seg_targets), 3)
        self.assertAlmostEqual(seg_targets[1][0], 0.58, places=3)
        self.assertAlmostEqual(seg_targets[1][1], 0.08, places=3)
        self.assertGreater(seg_targets[1][2], 0.10)
        self.assertAlmostEqual(seg_targets[-1][2], 0.06, places=3)

        # 3. ReKep drop path-invariant immediate cell abort latch!
        dyn_flag[0] = False
        drop_flag[0] = True
        mv_drop = w("goto", ((0.40, 0.0, 0.20),), {})
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 1)
        self.assertTrue(any("sys0_invariant_abort" in n for n in mv_drop.notes))
        self.assertEqual(hook.consume_cell_abort_reason(), "rekep_drop_invariant:single")
        self.assertIsNone(hook.consume_cell_abort_reason())

    def test_wave7_robodojo_both_target_rpy_and_bikc_stagger(self) -> None:
        q_init = {
            "left": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
            "right": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
        }
        eng = build_robodojo_sys0_engine(q_init)
        # Verify _spec_target_rpy forwards explicit degrees as radians cleanly
        rpy = Sys0LiveMotionHook._spec_target_rpy({"pitch": 60.0, "yaw": -90.0}, (0.1, 0.2, 0.3))
        self.assertAlmostEqual(rpy[0], 0.1, places=5)
        self.assertAlmostEqual(rpy[1], math.radians(60.0), places=5)
        self.assertAlmostEqual(rpy[2], math.radians(-90.0), places=5)

        @dataclass
        class _ArmSt:
            at: Tuple[float, float, float]
            joints: Tuple[float, ...]
            holding: bool = False

        @dataclass
        class _DualSt:
            left: _ArmSt
            right: _ArmSt
            step: int = 5

        stagger_calls: List[Tuple[str, tuple, dict]] = []
        staggered_done = [False]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            stagger_calls.append((name, args, dict(kwargs)))
            if name == "state":
                return _DualSt(
                    left=_ArmSt(at=(0.20, 0.20, 1.00), joints=tuple(q_init["left"])),
                    right=_ArmSt(at=(0.20, -0.20, 1.00), joints=tuple(q_init["right"])),
                )
            if name == "goto":
                # Leading arm 35% stagger leg MUST strip `grip`!
                self.assertNotIn("grip", kwargs)
                staggered_done[0] = True
                return _MockMove(at=args[1], steps=4, reached=True)
            if name == "both":
                if not staggered_done[0]:
                    from hexashell.kernel.host import CallFailed as _Cf7

                    raise _Cf7("NotExecuted", "arms would come within 4 cm of each other")
                return _MockMove(at=(0.40, 0.0, 1.00), steps=10, reached=True)
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="robodojo"))
        # Force K=4 planner to fail so BiKC 35% stagger path is exercised directly!
        eng.both = lambda *a, **kw: type("_FailK4", (), {"ok": False})()
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # Left arm has longer travel (0.30m vs right 0.10m) -> left advances 35% first, then `both()` succeeds!
        res = w(
            "both",
            (),
            {
                "left": {"xyz": (0.50, 0.20, 1.00), "pitch": 60.0, "grip": "close"},
                "right": {"xyz": (0.30, -0.20, 1.00), "pitch": 60.0},
            },
        )
        self.assertTrue(res.reached)
        self.assertEqual(hook.stats["k4_stagger_recoveries"], 1)
        self.assertEqual(hook.stats["k4_sequential_fallbacks"], 0)
        gotos = [c for c in stagger_calls if c[0] == "goto"]
        self.assertEqual(len(gotos), 1)
        self.assertEqual(gotos[0][1][0], "left")
        self.assertAlmostEqual(gotos[0][1][1][0], 0.20 + 0.35 * 0.30, places=3)

        # Verify #360 fix: RoboDojo soft/thin grasps (holding=False) MUST NOT fire D17 backoff!
        def rd_grip_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _DualSt(
                    left=_ArmSt(at=(0.20, 0.20, 1.00), joints=tuple(q_init["left"])),
                    right=_ArmSt(at=(0.20, -0.20, 1.00), joints=tuple(q_init["right"])),
                )
            if name == "gripper":
                return _MockGrip(holding=False)
            return None

        w_rd = hook.wrap_dispatch(rd_grip_dispatch, threading.RLock())
        for _ in range(4):
            g_rd = w_rd("gripper", ("left", "close"), {})
            self.assertFalse(any("d17_backoff" in n for n in g_rd.notes))
        self.assertEqual(hook.stats["d17_backoffs"], 0)

    def test_wave7b_bug11_so3_finger_flip_bug10_partial_k4_and_step_budget_pull_ramp(self) -> None:
        from hexashell.benches.pose import rotation_of as bench_rot_of
        from hexashell.kernel.host import CallFailed

        # 1. Codex Bug 11: exact SO(3) finger_flip() preserves approach direction (col 0) at ALL pitches!
        # Vertical (pitch=90, yaw=10, roll=0) -> yaw=-170 (Rz180)
        f_vert = Sys0LiveMotionHook._so3_finger_flip(90.0, 10.0, 0.0)
        self.assertIsNotNone(f_vert)
        assert f_vert is not None
        self.assertAlmostEqual(float(f_vert[1]), -170.0, places=3)
        self.assertIn("Rz180", f_vert[3])

        # Tilted (pitch=66, yaw=10, roll=0) -> MUST NOT change yaw (which would deviate approach by 48 deg!);
        # instead flips roll=-180 (Rx(pi) around tool approach axis -> 0.000 deg approach deviation!).
        f_tilt = Sys0LiveMotionHook._so3_finger_flip(66.0, 10.0, 0.0)
        self.assertIsNotNone(f_tilt)
        assert f_tilt is not None
        self.assertAlmostEqual(float(f_tilt[1]), 10.0, places=3)
        self.assertAlmostEqual(abs(float(f_tilt[2])), 180.0, places=3)
        self.assertIn("finger_flip", f_tilt[3])
        R_orig = bench_rot_of(66.0, 10.0, 0.0)
        R_flip = bench_rot_of(float(f_tilt[0]), float(f_tilt[1]), float(f_tilt[2]))
        np.testing.assert_allclose(R_orig[:, 0], R_flip[:, 0], atol=1e-9)
        np.testing.assert_allclose(R_orig[:, 1], -R_flip[:, 1], atol=1e-9)

        # Unknown pitch -> returns None (refuses to guess!)
        self.assertIsNone(Sys0LiveMotionHook._so3_finger_flip(None, 10.0, 0.0))

        # 2. Tilted empty-hand NotExecuted auto-retries via roll=±180 (NEVER yaw±180)!
        eng = build_liberopro2_panda_sys0_engine()
        seen_live_kw: List[dict] = []

        @dataclass
        class _StepBudgetState:
            at: Tuple[float, float, float]
            angles: Tuple[float, float, float]
            holding: bool = False
            step: int = 10
            step_limit: int = 300

        st_box = [_StepBudgetState(at=(0.55, 0.0, 0.18), angles=(66.0, 10.0, 0.0), holding=False, step_limit=300)]

        def tilt_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return st_box[0]
            if name == "goto":
                if kwargs.get("dry_run"):
                    ok = kwargs.get("roll") is not None and abs(abs(float(kwargs["roll"])) - 180.0) < 1.0
                    return _MockMove(at=args[0], steps=0, reached=ok)
                if kwargs.get("roll") is not None and abs(abs(float(kwargs["roll"])) - 180.0) < 1.0:
                    seen_live_kw.append(dict(kwargs))
                    return _MockMove(at=args[0], steps=7, reached=True)
                if kwargs.get("pitch") == 66.0 and not st_box[0].holding:
                    raise CallFailed("NotExecuted", "wrist limit at tilted pitch=66")
                seen_live_kw.append(dict(kwargs))
                return _MockMove(at=args[0], steps=6, reached=True)
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(tilt_dispatch, threading.RLock())
        mv_tilt = w("goto", ((0.62, -0.05, 0.14),), {"pitch": 66.0, "yaw": 10.0})
        self.assertTrue(mv_tilt.reached)
        self.assertEqual(hook.stats["yaw_flip_auto_retries"], 1)
        self.assertAlmostEqual(float(seen_live_kw[-1]["yaw"]), 10.0, places=3)
        self.assertAlmostEqual(abs(float(seen_live_kw[-1]["roll"])), 180.0, places=3)

        # 3. Tight step_limit<=350 skips 0.14m/s loaded lift slowdown, while tilted horizontal pull applies 0.09m/s!
        seen_live_kw.clear()
        st_box[0] = _StepBudgetState(at=(0.55, 0.0, 0.08), angles=(90.0, 0.0, 0.0), holding=True, step_limit=300)
        w("goto", ((0.55, 0.0, 0.16),), {})
        self.assertIsNone(seen_live_kw[-1].get("speed"))
        self.assertEqual(hook.stats["loaded_lift_soft_ramps"], 0)

        # Long step_limit=520 keeps 0.14m/s loaded lift ramp
        st_box[0] = _StepBudgetState(at=(0.55, 0.0, 0.08), angles=(90.0, 0.0, 0.0), holding=True, step_limit=520)
        w("goto", ((0.55, 0.0, 0.16),), {})
        self.assertAlmostEqual(float(seen_live_kw[-1]["speed"]), 0.14, places=3)
        self.assertEqual(hook.stats["loaded_lift_soft_ramps"], 1)

        # Tilted holding horizontal pull on tight step_limit=300 skips pre-emptive 0.09m/s slowdown
        # (saves 25-35 steps on clean first-try pulls!), and activates reactively ONLY after obstruction
        # or on long step-budget episodes (step_limit=520)!
        st_box[0] = _StepBudgetState(at=(0.68, -0.14, 0.18), angles=(15.0, -90.0, -90.0), holding=True, step_limit=300)
        w("goto", ((0.68, 0.02, 0.18),), {"pitch": 15.0, "yaw": -90.0, "roll": -90.0})
        self.assertIsNone(seen_live_kw[-1].get("speed"))
        self.assertEqual(hook.stats["compliant_pull_ramps"], 0)

        # Reactive pull ramp activates on tight budget AFTER an obstructed pull (or on long budget=520)
        hook._pull_obstructed_by_arm["single"] = True
        w("goto", ((0.68, 0.02, 0.18),), {"pitch": 15.0, "yaw": -90.0, "roll": -90.0})
        self.assertAlmostEqual(float(seen_live_kw[-1]["speed"]), 0.09, places=3)
        self.assertEqual(hook.stats["compliant_pull_ramps"], 1)

        # Wave-7c/7e pure-geometry overhead overhang detector ([sys0_overhead_blocked]):
        # Default MUST be False (zero false-trigger tax on tabletop D01/D07/D10/D16/D17 grasps!).
        self.assertFalse(hook.cfg.enable_overhead_blocked_guard)
        hook.engine.dual_arm.get_channel("single").is_holding = False
        mv_def = _MockMove(at=(0.688, -0.083, 0.225), steps=12, reached=False, blocked=True)
        mv_def = hook._annotate_corridor_guard(
            "single", mv_def, target_xyz=(0.684, -0.141, 0.173), pitch_deg=90.0, start_z=0.26
        )
        self.assertEqual(hook.stats["overhead_blocked_notes"], 0)
        self.assertFalse(any("sys0_overhead_blocked" in n for n in mv_def.notes))

        # When explicitly opted in, tests exact empty-hand top-down geometry gating:
        hook_ob = Sys0LiveMotionHook(
            eng, config=LiveMotionHookConfig(benchmark="liberopro2", enable_overhead_blocked_guard=True)
        )
        hook_ob.engine.dual_arm.get_channel("single").is_holding = False
        mv_ov = _MockMove(at=(0.688, -0.083, 0.225), steps=12, reached=False, blocked=True)
        mv_ov = hook_ob._annotate_corridor_guard(
            "single", mv_ov, target_xyz=(0.684, -0.141, 0.173), pitch_deg=90.0, start_z=0.26
        )
        self.assertEqual(hook_ob.stats["overhead_blocked_notes"], 1)
        self.assertTrue(any("sys0_overhead_blocked" in n for n in mv_ov.notes))
        # 2) Empty-hand short-of-target (blocked=False, dz_above=1.9cm, err_mm=20mm) ALSO fires!
        mv_short = _MockMove(at=(0.684, -0.141, 0.192), steps=12, reached=False, blocked=False)
        mv_short.err_mm = 20.0
        mv_short = hook_ob._annotate_corridor_guard(
            "single", mv_short, target_xyz=(0.684, -0.141, 0.173), pitch_deg=90.0, start_z=0.25
        )
        self.assertEqual(hook_ob.stats["overhead_blocked_notes"], 2)
        self.assertTrue(any("sys0_overhead_blocked" in n for n in mv_short.notes))
        # 3) Horizontal move (start_z <= target_z + 2cm) OR holding OR side approach (pitch=15) MUST NOT fire!
        mv_horiz = _MockMove(at=(0.688, -0.144, 0.225), steps=12, reached=False, blocked=True)
        mv_horiz = hook_ob._annotate_corridor_guard(
            "single", mv_horiz, target_xyz=(0.684, -0.141, 0.173), pitch_deg=90.0, start_z=0.18
        )
        self.assertEqual(hook_ob.stats["overhead_blocked_notes"], 2)
        hook_ob.engine.dual_arm.get_channel("single").is_holding = True
        mv_hold = _MockMove(at=(0.688, -0.144, 0.225), steps=12, reached=False, blocked=True)
        mv_hold = hook_ob._annotate_corridor_guard(
            "single", mv_hold, target_xyz=(0.684, -0.141, 0.173), pitch_deg=90.0, start_z=0.26
        )
        self.assertEqual(hook_ob.stats["overhead_blocked_notes"], 2)
        hook_ob.engine.dual_arm.get_channel("single").is_holding = False
        mv_side = _MockMove(at=(0.688, -0.144, 0.225), steps=12, reached=False, blocked=True)
        mv_side = hook_ob._annotate_corridor_guard(
            "single", mv_side, target_xyz=(0.684, -0.141, 0.173), pitch_deg=15.0, start_z=0.26
        )
        self.assertEqual(hook_ob.stats["overhead_blocked_notes"], 2)
        self.assertFalse(any("sys0_overhead_blocked" in n for n in mv_side.notes))

        # 4. Codex Bug 10: if K=4 Leg 1 succeeds and Leg 2 fails, MUST NOT replay BiKC stagger using stale pose!
        q_init = {
            "left": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
            "right": np.array([0.0, 0.6, 0.8, -0.6, 0.0, 0.0], dtype=np.float64),
        }
        eng_rd = build_robodojo_sys0_engine(q_init)
        both_count = [0]
        seq_gotos: List[Tuple[str, tuple, dict]] = []

        @dataclass
        class _ArmSt2:
            at: Tuple[float, float, float]
            joints: Tuple[float, ...]
            holding: bool = False

        @dataclass
        class _DualSt2:
            left: _ArmSt2
            right: _ArmSt2
            step: int = 5

        def partial_k4_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _DualSt2(
                    left=_ArmSt2(at=(0.25, 0.18, 1.02), joints=tuple(q_init["left"])),
                    right=_ArmSt2(at=(0.25, -0.18, 1.02), joints=tuple(q_init["right"])),
                )
            if name == "both":
                both_count[0] += 1
                if both_count[0] == 1:
                    raise CallFailed("NotExecuted", "arms would come within 4 cm of each other")
                if both_count[0] == 2:
                    # K=4 Leg 1 (midpoint via) SUCCEEDS!
                    return _MockMove(at=(0.35, 0.0, 1.10), steps=5, reached=True)
                # K=4 Leg 2 FAILS!
                raise CallFailed("NotExecuted", "arms would come within 5 cm of each other on final leg")
            if name == "goto":
                seq_gotos.append((args[0], args[1], dict(kwargs)))
                return _MockMove(at=args[1], steps=6, reached=True)
            return None

        hook_rd = Sys0LiveMotionHook(eng_rd, config=LiveMotionHookConfig(benchmark="robodojo"))
        # Provide a deterministic K=4 plan with midpoint waypoints
        fake_plan = type("_Plan", (), {"joint_waypoints": [q_init["left"], q_init["left"], q_init["left"]]})()
        eng_rd.both = lambda *a, **kw: type("_OkK4", (), {"ok": True, "left_plan": fake_plan, "right_plan": fake_plan})()
        w_rd2 = hook_rd.wrap_dispatch(partial_k4_dispatch, threading.RLock())
        # Codex #4 P0-D: after K=4 Leg 1 already moved physically, MUST stop & re-raise (NEVER fall through
        # to BiKC stagger OR uncounted sequential fallback)!
        with self.assertRaises(CallFailed):
            w_rd2("both", (), {"left": {"by": (0.20, 0.0, 0.0)}, "right": {"by": (0.10, 0.0, 0.0)}})
        self.assertEqual(hook_rd.stats["k4_stagger_recoveries"], 0)
        self.assertEqual(hook_rd.stats["k4_sequential_fallbacks"], 0)
        self.assertEqual(len(seq_gotos), 0)

    def test_wave8_opt_in_pre_open_chase_and_once_only_abort_override(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        pending_rc: List[Any] = []
        moved_pts: List[Tuple[float, float, float]] = []
        open_calls = [0]
        holding_now = [True]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.50, 0.00, 0.14), holding=holding_now[0])
            if name == "goto":
                moved_pts.append(args[0])
                return _MockMove(at=args[0], steps=6, reached=True)
            if name == "gripper":
                open_calls[0] += 1
                return _MockGrip(holding=False)
            return None

        def consume_rc() -> Any:
            return pending_rc.pop(0) if pending_rc else None

        # 1. Default enable_pre_open_chase=False MUST NOT intercept gripper("open")!
        hook_def = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2"),
            consume_pending_receipt_fn=consume_rc,
        )
        self.assertFalse(hook_def.cfg.enable_pre_open_chase)
        pending_rc.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="hot_swap",
                preempt_latency_ms=0.05,
                arm="single",
                residual_goal=(0.56, 0.04, 0.14, math.pi, 0.0, 0.0),
                reason="receptacle_moved",
            )
        )
        w_def = hook_def.wrap_dispatch(raw_dispatch, threading.RLock())
        w_def("gripper", ("open",), {})
        self.assertEqual(len(moved_pts), 0)
        self.assertEqual(open_calls[0], 1)
        self.assertEqual(len(pending_rc), 1)  # untouched!

        # 2. Opt-in enable_pre_open_chase=True with holding=True NEVER auto-shifts-and-drops on hot_swap!
        # Instead refuses ONCE (holding=True, steps=0) reporting observed_new_xy so System-2 verifies placement,
        # and obeys immediately on explicit retry within 3.5cm!
        hook_on = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_pre_open_chase=True),
            consume_pending_receipt_fn=consume_rc,
        )
        hook_on.set_active_anchor("single", "receptacle_0")
        w_on = hook_on.wrap_dispatch(raw_dispatch, threading.RLock())
        pending_rc.clear()
        ep_on, _, gr_on, anc_on, gl_on, _ = hook_on.get_binding_tuple("single")
        pending_rc.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="hot_swap",
                preempt_latency_ms=0.05,
                arm="single",
                residual_goal=(0.56, 0.04, 0.14, math.pi, 0.0, 0.0),
                reason="receptacle_moved",
                episode_uid=ep_on,
                grasp_rev=gr_on,
                anchor_id=anc_on,
                goal_rev=gl_on,
                obs_step=10,
            )
        )
        open_calls[0] = 0
        g_hot_ref = w_on("gripper", ("open",), {})
        self.assertEqual(len(moved_pts), 0)  # ZERO blind shift-and-drop!
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g_hot_ref.holding)
        self.assertEqual(g_hot_ref.steps, 0)
        self.assertEqual(hook_on.stats["pre_commit_chase_swaps"], 0)
        self.assertEqual(hook_on.stats["pre_commit_intercepts"], 1)
        self.assertTrue(any("observed_new_xy=(0.560, 0.040)" in n for n in g_hot_ref.notes))
        self.assertTrue(any("opening again here will open" in n for n in g_hot_ref.notes))
        # Explicit retry after fresh look() within 3.5cm opens immediately (clears once-only lock)
        w_on("look", (), {})
        w_on("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 1)

        # 3. abort_replan on Pre-Open refuses ONCE (holding=True, steps=0) and obeys explicit retry within 3.5cm!
        open_calls[0] = 0
        ep_on, _, gr_on, anc_on, gl_on, _ = hook_on.get_binding_tuple("single")
        pending_rc.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=0.05,
                arm="single",
                residual_goal=(0.72, 0.15, 0.14, math.pi, 0.0, 0.0),
                reason="large_receptacle_shift",
                episode_uid=ep_on,
                grasp_rev=gr_on,
                anchor_id=anc_on,
                goal_rev=gl_on,
                obs_step=10,
            )
        )
        g_ref = w_on("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g_ref.holding)
        self.assertEqual(g_ref.steps, 0)
        self.assertTrue(any("opening again here will open" in n for n in g_ref.notes))
        # Explicit retry after fresh look() within 3.5cm MUST open immediately (never deadlock!)
        w_on("look", (), {})
        pending_rc.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=0.05,
                arm="single",
                residual_goal=(0.72, 0.15, 0.14, math.pi, 0.0, 0.0),
                reason="large_receptacle_shift",
                episode_uid=ep_on,
                grasp_rev=gr_on,
                anchor_id=anc_on,
                goal_rev=gl_on,
                obs_step=10,
            )
        )
        w_on("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 1)

        # 4. Empty-hand gripper("open") (holding=False) is NEVER intercepted!
        holding_now[0] = False
        open_calls[0] = 0
        w_on("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 1)

    def test_wave8c_codex_p02_p03_binding_and_blocked_chase_guards(self) -> None:
        eng = build_liberopro2_panda_sys0_engine()
        pending_rc: List[Any] = []
        close_calls = [0]
        block_leg1 = [False]

        @dataclass
        class _MeasuredState:
            at: Tuple[float, float, float]
            holding: bool = False
            gripper: float = 0.88
            width_m: float = 0.072
            step: int = 40
            steps_left: int = 260

        sim_step = [40]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MeasuredState(at=(0.50, 0.00, 0.08), step=sim_step[0])
            if name == "goto":
                if block_leg1[0]:
                    sim_step[0] += 12
                    return _MockMove(at=(0.51, 0.00, 0.10), steps=12, reached=False, blocked=True)
                sim_step[0] += 7
                return _MockMove(at=args[0], steps=7, reached=True)
            if name == "gripper":
                close_calls[0] += 1
                return _MockGrip(holding=True)
            return None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_pre_open_chase=True),
            consume_pending_receipt_fn=lambda: pending_rc.pop(0) if pending_rc else None,
        )
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. P0-2 B: Ordinary non-segmented goto MUST sync shared_state target & bump goal_rev!
        w("goto", ((0.50, 0.00, 0.08),), {})
        ep_uid, _, g_rev, _, goal_rev, _ = hook.get_binding_tuple("single")
        self.assertEqual(goal_rev, 1)
        snap = eng.dual_arm.get_channel("single").shared_state.snapshot()
        self.assertAlmostEqual(float(snap.target_tcp[0]), 0.50, places=3)

        # 2. P0-2 C: Cross-episode, cross-arm, cross-grasp, cross-anchor, cross-goal, stale-step receipts ALL dropped!
        hook.set_active_anchor("single", "target_B")
        for bad_rc in (
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid="wrong_ep", grasp_rev=g_rev, goal_rev=goal_rev, anchor_id="target_B", obs_step=47),
            PreemptReceipt(True, False, "abort_replan", 0.05, "left", episode_uid=ep_uid, grasp_rev=g_rev, goal_rev=goal_rev, anchor_id="target_B", obs_step=47),
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_uid, grasp_rev=g_rev + 1, goal_rev=goal_rev, anchor_id="target_B", obs_step=47),
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_uid, grasp_rev=g_rev, goal_rev=goal_rev - 1, anchor_id="target_B", obs_step=47),
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_uid, grasp_rev=g_rev, goal_rev=goal_rev, anchor_id="target_A", obs_step=47),
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_uid, grasp_rev=g_rev, goal_rev=goal_rev, anchor_id="target_B", obs_step=40),
        ):
            self.assertFalse(hook._is_receipt_valid_for_binding(bad_rc, arm="single", cur_sim_step=47))
        self.assertEqual(hook.stats["stale_binding_receipts_dropped"], 6)

        # Matching binding tuple at post-move obs_step=47 is ACCEPTED!
        good_rc = PreemptReceipt(
            True,
            False,
            "hot_swap",
            0.05,
            "single",
            residual_goal=(0.56, 0.02, 0.08, math.pi, 0.0, 0.0),
            episode_uid=ep_uid,
            grasp_rev=g_rev,
            anchor_id="target_B",
            goal_rev=goal_rev,
            obs_step=47,
        )
        self.assertTrue(hook._is_receipt_valid_for_binding(good_rc, arm="single", cur_sim_step=47))

        # 3. P0-2 A / P0-3 #3: If mid-motion hot_swap already applied same shift for this goal_rev, MUST NOT double-apply!
        hook._applied_midmotion_shift_by_arm["single"] = (goal_rev, 47, (0.56, 0.02))
        self.assertFalse(hook._is_receipt_valid_for_binding(good_rc, arm="single", cur_sim_step=47))
        hook._applied_midmotion_shift_by_arm.clear()

        # 4. P0-3: Blocked chase leg MUST NOT fall through to blind gripper("close"), AND preserves 12 steps + live width!
        block_leg1[0] = True
        pending_rc.append(good_rc)
        g_blk = w("gripper", ("close",), {})
        self.assertEqual(close_calls[0], 0)  # NEVER closed blindly after blocked chase!
        self.assertEqual(g_blk.steps, 12)  # Preserves real consumed chase steps!
        self.assertAlmostEqual(g_blk.width_m, 0.072, places=3)
        self.assertAlmostEqual(g_blk.opening, 0.88, places=3)
        self.assertEqual(g_blk.steps_left, 260)

        # 5. P0-3: A new goto (bumping goal_rev) to the SAME XY MUST NOT suppress refusal from old goal_rev!
        block_leg1[0] = False
        w("goto", ((0.50, 0.00, 0.08),), {})
        _, _, g_rev2, _, goal_rev2, _ = hook.get_binding_tuple("single")
        self.assertEqual(goal_rev2, 2)
        # Out-of-radius shift (20cm > 12cm) MUST refuse cleanly instead of falling through to blind close!
        pending_rc.append(
            PreemptReceipt(
                True,
                False,
                "hot_swap",
                0.05,
                "single",
                residual_goal=(0.70, 0.00, 0.08, math.pi, 0.0, 0.0),
                episode_uid=ep_uid,
                grasp_rev=g_rev2,
                anchor_id="target_B",
                goal_rev=goal_rev2,
                obs_step=sim_step[0],
            )
        )
        g_oor = w("gripper", ("close",), {})
        self.assertEqual(close_calls[0], 0)
        self.assertTrue(any("chase_out_of_radius" in n for n in g_oor.notes))

    def test_wave9_codex2_p0a_live_carry_drop_detection(self) -> None:
        """Codex #2 P0-A: upstream Move.notes slip detection (NO .dropped attr) + proprio drop + no false abort on grip='open'."""
        eng = build_liberopro2_panda_sys0_engine()

        @dataclass
        class _UpstreamMoveNoDroppedAttr:
            at: Tuple[float, float, float]
            steps: int = 14
            reached: bool = True
            blocked: bool = False
            notes: List[str] = field(default_factory=list)

        holding_st = [True]
        step_st = [100]
        next_notes: List[List[str]] = [[]]
        drop_on_move = [False]
        seg_calls = [0]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.50, 0.00, 0.12), holding=holding_st[0], step=step_st[0])
            if name == "goto":
                seg_calls[0] += 1
                step_st[0] += 14
                if drop_on_move[0]:
                    holding_st[0] = False
                if kwargs.get("grip") in ("open", "opened") or (
                    isinstance(kwargs.get("grip"), (int, float)) and float(kwargs["grip"]) > 0.05
                ):
                    holding_st[0] = False
                mv_notes = list(next_notes[0])
                next_notes[0] = []
                return _UpstreamMoveNoDroppedAttr(at=args[0], steps=14, notes=mv_notes)
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Exact upstream HexaShell `armhost.py` slip note with NO `.dropped` attr!
        _, _, gr0, _, _, _ = hook.get_binding_tuple("single")
        next_notes[0] = ["the fingers closed fully: what they held slipped out - look where it went"]
        drop_on_move[0] = True
        mv1 = w("goto", ((0.55, 0.10, 0.14),), {})
        self.assertFalse(hasattr(mv1, "dropped"))
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 1)
        self.assertEqual(hook.consume_cell_abort_reason(), "rekep_drop_invariant:single")
        self.assertFalse(eng.dual_arm.get_channel("single").is_holding)
        _, _, gr1, _, _, _ = hook.get_binding_tuple("single")
        self.assertEqual(gr1, gr0 + 1)
        self.assertTrue(any("[sys0_invariant_abort]" in n for n in mv1.notes))

        # 2. Pure proprioceptive drop (`holding: True -> False`) WITHOUT slip note!
        holding_st[0] = True
        drop_on_move[0] = True
        next_notes[0] = []
        mv2 = w("goto", ((0.58, 0.12, 0.14),), {})
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 2)
        self.assertEqual(hook.consume_cell_abort_reason(), "rekep_drop_invariant:single")
        self.assertFalse(eng.dual_arm.get_channel("single").is_holding)
        self.assertTrue(any("[sys0_invariant_abort]" in n for n in mv2.notes))

        # 3. Intentional release via `goto(..., grip="opened")` MUST NOT false-abort, AND bumps grasp_rev!
        holding_st[0] = True
        drop_on_move[0] = False
        _, _, gr_before_rel, _, _, _ = hook.get_binding_tuple("single")
        mv3 = w("goto", ((0.60, 0.12, 0.08),), {"grip": "opened"})
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 2)
        self.assertIsNone(hook.consume_cell_abort_reason())
        _, _, gr_after_rel, _, _, _ = hook.get_binding_tuple("single")
        self.assertEqual(gr_after_rel, gr_before_rel + 1)
        self.assertFalse(any("[sys0_invariant_abort]" in n for n in mv3.notes))

        # 4. Segmented goto breaks immediately on segment 1 slip without executing segment 2!
        hook_seg = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_segmented_preempt=True),
            on_rgb_frame_cb=lambda _p: (None, None),
        )
        w_seg = hook_seg.wrap_dispatch(raw_dispatch, threading.RLock())
        holding_st[0] = True
        drop_on_move[0] = True
        seg_calls[0] = 0
        next_notes[0] = ["the fingers closed in to where they were set: what they held slipped out - look where it went"]
        w_seg("goto", ((0.85, 0.00, 0.12),), {})
        self.assertEqual(seg_calls[0], 1)  # Aborted before segment 2!
        self.assertEqual(hook_seg.stats["rekep_invariant_aborts"], 1)
        self.assertEqual(hook_seg.consume_cell_abort_reason(), "rekep_drop_invariant:single")

    def test_wave9_codex2_p02_p03_e2e_provenance_stop_and_fresh_shift(self) -> None:
        """Codex #2 P0-2 & P0-3: E2E PreemptSignal->PreemptReceipt provenance, fail-closed, HexaShell Stop, anchor key & fresh shift."""
        from robodive_v2.sys0 import PreemptSignal

        eng = build_liberopro2_panda_sys0_engine()
        sim_step = [150]
        raise_stop = [False]
        open_calls = [0]

        class Stop(Exception):
            pass

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if raise_stop[0]:
                raise Stop("episode ended")
            if name == "state":
                return _MockState(at=(0.50, 0.00, 0.12), holding=True, step=sim_step[0])
            if name == "image":
                return np.zeros((16, 16, 3), dtype=np.uint8)
            if name == "goto":
                sim_step[0] += 25
                return _MockMove(at=args[0], steps=25, reached=True)
            if name == "gripper":
                open_calls[0] += 1
                return _MockGrip(holding=False)
            return None

        def e2e_rgb_cb(payload: Dict[str, Any]):
            sig = PreemptSignal.from_any(
                {
                    "signal_type": "target_moved",
                    "arm": payload["arm"],
                    "frame_id": payload["frame_id"],
                    "generation": payload["generation"],
                    "displacement_m": 0.06,
                    "new_target_xyz": (0.56, 0.02, 0.12),
                    "confidence": 0.95,
                    "episode_uid": payload["episode_uid"],
                    "grasp_rev": payload["grasp_rev"],
                    "anchor_id": payload["anchor_id"],
                    "goal_rev": payload["goal_rev"],
                    "obs_step": payload["obs_step"],
                }
            )
            rc = eng.request_preempt(sig)
            return sig, rc

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_pre_open_chase=True),
            on_rgb_frame_cb=e2e_rgb_cb,
        )
        hook.on_generation_change(3)
        hook.set_active_anchor("single", "bowl_1")
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Ordinary goto at step=150 taking 25 steps sets TRUE absolute end step = 175 (NOT bare 25!)
        w("goto", ((0.50, 0.00, 0.12),), {})
        self.assertEqual(hook._last_motion_end_step_by_arm["single"], 175)

        # 2. Production E2E: _poll_pure_rgb_monitor -> PreemptSignal -> MidMotionPreemptEngine -> PreemptReceipt!
        #    Must populate ALL 7 provenance fields and pass fail-closed binding validation!
        rc_e2e = hook._poll_pure_rgb_monitor(raw_dispatch, threading.RLock(), arm="single")
        self.assertIsNotNone(rc_e2e)
        ep_u, _, gr_u, anc_u, gl_u, _ = hook.get_binding_tuple("single")
        self.assertEqual(rc_e2e.episode_uid, ep_u)
        self.assertEqual(rc_e2e.arm, "single")
        self.assertEqual(rc_e2e.grasp_rev, gr_u)
        self.assertEqual(rc_e2e.anchor_id, "bowl_1")
        self.assertEqual(rc_e2e.goal_rev, gl_u)
        self.assertEqual(rc_e2e.obs_step, 175)
        self.assertEqual(rc_e2e.generation, 3)
        self.assertTrue(hook._is_receipt_valid_for_binding(rc_e2e, arm="single", cur_sim_step=175))

        # Fail-closed: bare/unpopulated receipts (missing episode_uid or obs_step=-1 or stale obs_step=160) REJECTED!
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "hot_swap", 0.05, "single"),
                arm="single",
                cur_sim_step=175,
            )
        )
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(
                    True, False, "hot_swap", 0.05, "single",
                    episode_uid=ep_u, grasp_rev=gr_u, anchor_id="bowl_1", goal_rev=gl_u, obs_step=160, generation=3,
                ),
                arm="single",
                cur_sim_step=175,
            )
        )

        # 3. P0-3 #3: Mid-motion hot_swap blocks identical shift, but ALLOWS genuinely NEW shift at newer obs_step!
        hook._applied_midmotion_shift_by_arm["single"] = (gl_u, 175, (0.56, 0.02))
        self.assertFalse(hook._is_receipt_valid_for_binding(rc_e2e, arm="single", cur_sim_step=175))
        fresh_rc = PreemptReceipt(
            True, False, "hot_swap", 0.05, "single",
            residual_goal=(0.62, 0.06, 0.12, math.pi, 0.0, 0.0),
            episode_uid=ep_u, grasp_rev=gr_u, anchor_id="bowl_1", goal_rev=gl_u, obs_step=182, generation=3,
        )
        self.assertTrue(hook._is_receipt_valid_for_binding(fresh_rc, arm="single", cur_sim_step=182))
        hook._applied_midmotion_shift_by_arm.clear()

        # 4. P0-3 #1 & #4: gripper("opened") recognized as open; changing anchor_id invalidates retry suppression!
        g_ref1 = w("gripper", ("opened",), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g_ref1.holding)
        # Switch anchor_id to a different receptacle at same XY -> MUST NOT suppress refusal!
        hook.set_active_anchor("single", "plate_2")
        g_ref2 = w("gripper", ("opened",), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g_ref2.holding)
        # Retry with SAME anchor_id="plate_2" after fresh look() -> obeys immediately!
        w("look", (), {})
        w("gripper", ("opened",), {})
        self.assertEqual(open_calls[0], 1)

        # 5. P0-3 #4: HexaShell `Stop` exception MUST propagate immediately (never swallowed)!
        raise_stop[0] = True
        with self.assertRaises(Stop):
            w("goto", ((0.52, 0.00, 0.12),), {})
        with self.assertRaises(Stop):
            w("gripper", ("close",), {})
        with self.assertRaises(Stop):
            hook._poll_pure_rgb_monitor(raw_dispatch, threading.RLock(), arm="single")

    def test_wave9d_disable_low_wrist_lift_default_and_thin_grasp_drop_guard(self) -> None:
        """Wave-9d (ER-34): low_wrist_lift permanently default False; P0-A drop abort ignores thin grasps (<1.2cm)."""
        eng = build_liberopro2_panda_sys0_engine()
        self.assertFalse(LiveMotionHookConfig().enable_low_wrist_reorient_clearance)
        self.assertAlmostEqual(LiveMotionHookConfig().rekep_drop_min_grasp_width_m, 0.012, places=4)

        @dataclass
        class _RichStatus:
            at: Tuple[float, float, float]
            angles: Tuple[float, float, float] = (15.0, 0.0, 0.0)
            holding: bool = True
            width_m: float = 0.007
            grasp_m: Optional[float] = 0.007
            step: int = 80

        @dataclass
        class _RichGrip:
            holding: bool = True
            width_m: float = 0.008
            notes: List[str] = field(default_factory=list)

        cur_st = {"holding": True, "width_m": 0.007, "grasp_m": 0.007, "step": 80}
        goto_calls: List[Tuple[float, float, float]] = []
        emit_slip = [False]
        drop_after = [False]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _RichStatus(
                    at=(0.55, 0.0, 0.14),
                    holding=cur_st["holding"],
                    width_m=cur_st["width_m"],
                    grasp_m=cur_st["grasp_m"],
                    step=cur_st["step"],
                )
            if name == "gripper":
                return _RichGrip(holding=True, width_m=cur_st["width_m"])
            if name == "goto":
                goto_calls.append(args[0])
                cur_st["step"] += 15
                if drop_after[0]:
                    cur_st["holding"] = False
                    cur_st["width_m"] = 0.001
                notes = (
                    ["the fingers closed fully: what they held slipped out - look where it went"]
                    if emit_slip[0]
                    else []
                )
                return _MockMove(at=args[0], steps=15, reached=True, notes=notes)
            return None

        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())

        # 1. Low-altitude tilted side->top move MUST NOT trigger [sys0_low_wrist_lift] under default config!
        cur_st.update({"holding": False, "width_m": 0.08, "grasp_m": None})
        mv_side = w("goto", ((0.65, 0.10, 0.12),), {"pitch": 88.0, "roll": 90.0})
        self.assertEqual(len(goto_calls), 1)
        self.assertEqual(hook.stats["low_wrist_clearance_lifts"], 0)
        self.assertFalse(any("low_wrist_lift" in n for n in mv_side.notes))

        # 2. Thin-walled grasp (0.7 cm < 1.2 cm): upstream slip note + holding False MUST NOT force-abort cell!
        cur_st.update({"holding": True, "width_m": 0.007, "grasp_m": 0.007})
        w("gripper", ("close",), {})
        emit_slip[0] = True
        drop_after[0] = True
        mv_thin = w("goto", ((0.60, 0.12, 0.16),), {})
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 0)
        self.assertIsNone(hook.consume_cell_abort_reason())
        self.assertFalse(any("[sys0_invariant_abort]" in n for n in mv_thin.notes))

        # 3. Thin-walled grasp cached from gripper("close") (0.8 cm) even if Status.grasp_m is None -> STILL no abort!
        cur_st.update({"holding": True, "width_m": 0.008, "grasp_m": None})
        w("gripper", ("close",), {})
        mv_thin2 = w("goto", ((0.62, 0.12, 0.16),), {})
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 0)
        self.assertIsNone(hook.consume_cell_abort_reason())
        self.assertFalse(any("[sys0_invariant_abort]" in n for n in mv_thin2.notes))

        # 4. Solid thick object grasp (3.8 cm >= 1.2 cm): slip note + holding False MUST IMMEDIATELY abort cell!
        cur_st.update({"holding": True, "width_m": 0.038, "grasp_m": 0.038})
        w("gripper", ("close",), {})
        mv_thick = w("goto", ((0.64, 0.14, 0.16),), {})
        self.assertEqual(hook.stats["rekep_invariant_aborts"], 1)
        self.assertEqual(hook.consume_cell_abort_reason(), "rekep_drop_invariant:single")
        self.assertTrue(any("[sys0_invariant_abort]" in n for n in mv_thick.notes))

    def test_wave9e_codex3_bimanual_drop_propagation_and_generation_decouple(self) -> None:
        """Codex #3 New P0 & P0-2: RoboDojo bimanual recovery NEVER swallows Dropped/Blocked; standby generation bump NEVER drops valid receipt."""
        from hexashell.kernel.host import CallFailed

        # 1. RoboDojo bimanual recovery MUST immediately propagate CallFailed('Dropped') from stagger lead
        #    and NEVER fall through to sequential left/right moves (e.g., grip='open')!
        q_home = {
            "left": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
            "right": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]),
        }
        rd_eng = build_robodojo_sys0_engine(q_home)
        pl0, _ = rd_eng.kin_by_arm["left"].fk_tcp(q_home["left"])
        pr0, _ = rd_eng.kin_by_arm["right"].fk_tcp(q_home["right"])

        @dataclass
        class _DualArmSub:
            at: Tuple[float, float, float]
            joints: Tuple[float, ...]
            holding: bool = True

        @dataclass
        class _DualState:
            left: _DualArmSub
            right: _DualArmSub

        goto_log: List[Tuple[str, dict]] = []
        both_count = [0]
        drop_on_lead = [True]

        def rd_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _DualState(
                    left=_DualArmSub(at=tuple(float(v) for v in pl0), joints=tuple(float(v) for v in q_home["left"])),
                    right=_DualArmSub(at=tuple(float(v) for v in pr0), joints=tuple(float(v) for v in q_home["right"])),
                )
            if name == "both":
                both_count[0] += 1
                if both_count[0] == 1:
                    raise CallFailed("NotExecuted", "the arms would come within 5 cm of each other")
                if both_count[0] == 2:
                    # K=4 Leg 1 also hits zero-motion clash -> falls through to BiKC stagger!
                    raise CallFailed("NotExecuted", "the arms would come within 5 cm of each other")
                return _MockMove(at=(0.0, 0.0, 0.9), steps=13)
            if name == "goto":
                arm_c = str(args[0])
                goto_log.append((arm_c, dict(kwargs)))
                if drop_on_lead[0]:
                    raise CallFailed("Dropped", "left arm dropped payload during stagger lead")
                return _MockMove(at=args[1], steps=9)
            return None

        rd_hook = Sys0LiveMotionHook(rd_eng, config=LiveMotionHookConfig(benchmark="robodojo"))
        w_rd = rd_hook.wrap_dispatch(rd_dispatch, threading.RLock())
        with self.assertRaises(CallFailed) as ctx:
            w_rd(
                "both",
                (),
                {
                    "left": {"xyz": (float(pl0[0] + 0.14), float(pl0[1] + 0.10), 0.98)},
                    "right": {"xyz": (float(pr0[0] - 0.14), float(pr0[1] + 0.10), 0.98), "grip": "open"},
                    "together": False,
                },
            )
        self.assertEqual(ctx.exception.kind, "Dropped")
        # Strictly stopped on lead drop: ONLY the lead stagger move ran, ZERO sequential right grip='open'!
        self.assertEqual(len(goto_log), 1)
        self.assertIsNone(goto_log[0][1].get("grip"))
        self.assertEqual(rd_hook.stats["k4_sequential_fallbacks"], 0)

        # 2. When BiKC stagger succeeds (9-step lead + 13-step both), reported steps == 22 (accurate cumulative accounting)!
        drop_on_lead[0] = False
        both_count[0] = 0
        goto_log.clear()
        res_ok = w_rd(
            "both",
            (),
            {
                "left": {"xyz": (float(pl0[0] + 0.14), float(pl0[1] + 0.10), 0.98)},
                "right": {"xyz": (float(pr0[0] - 0.14), float(pr0[1] + 0.10), 0.98)},
                "together": False,
            },
        )
        self.assertEqual(rd_hook.stats["k4_stagger_recoveries"], 1)
        self.assertEqual(res_ok.steps, 22)

        # 3. Codex #3 P0-2: standby generation bump (1->2) MUST NOT invalidate a valid pending abort_replan receipt!
        eng = build_liberopro2_panda_sys0_engine()
        close_calls = [0]
        pending: List[PreemptReceipt] = []

        def lp_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.50, 0.00, 0.08), holding=False, step=100)
            if name == "gripper":
                close_calls[0] += 1
                return _MockGrip(holding=True)
            return None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2"),
            consume_pending_receipt_fn=lambda _arm: pending.pop(0) if pending else None,
        )
        hook.on_generation_change(1)
        hook.set_active_anchor("single", "target_obj")
        ep_u, _, gr_u, anc_u, gl_u, _ = hook.get_binding_tuple("single")
        pending.append(
            PreemptReceipt(
                accepted=True,
                deferred_commit_lock=False,
                action_taken="abort_replan",
                preempt_latency_ms=0.05,
                arm="single",
                episode_uid=ep_u,
                grasp_rev=gr_u,
                anchor_id=anc_u,
                goal_rev=gl_u,
                obs_step=100,
                generation=1,
                reason="d01_large_shift_14cm",
            )
        )
        # Simulate K=2 standby invalidation bumping generation 1 -> 2 right before gripper("close")!
        hook.on_generation_change(2)
        w = hook.wrap_dispatch(lp_dispatch, threading.RLock())
        g_ref = w("gripper", ("close",), {})
        self.assertEqual(close_calls[0], 0)
        self.assertEqual(hook.stats["pre_commit_intercepts"], 1)
        self.assertTrue(any("d01_large_shift_14cm" in n for n in g_ref.notes))

        # Negative generation & future obs_step (> cur_sim_step + 1) & float-string grip classification:
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id=anc_u, goal_rev=gl_u, obs_step=100, generation=-1),
                arm="single",
                cur_sim_step=100,
            )
        )
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id=anc_u, goal_rev=gl_u, obs_step=150, generation=1),
                arm="single",
                cur_sim_step=100,
            )
        )
        self.assertEqual(Sys0LiveMotionHook._classify_grip_cmd("0.8"), (True, False))
        self.assertEqual(Sys0LiveMotionHook._classify_grip_cmd("0.0"), (False, True))

    def test_wave10_codex4_p0c_p0d_and_dynamic_root_causes(self) -> None:
        """Wave-10 Codex #4 P0-C/P0-D + Dynamic #1/#3 overhead inventory, wide-grasp verify & micro-stall."""
        from hexashell.kernel.host import CallFailed

        eng = build_liberopro2_panda_sys0_engine()
        sim_step = [100]
        open_calls = [0]
        seen_goto_grips: List[Any] = []
        pending_rc: List[PreemptReceipt] = []

        @dataclass
        class _WideGrip:
            holding: bool = True
            width_m: float = 0.078
            notes: List[str] = field(default_factory=list)

        grip_width = [0.078]

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _MockState(at=(0.50, 0.00, 0.14), holding=True, step=sim_step[0])
            if name == "look":
                return {"ok": True}
            if name == "goto":
                seen_goto_grips.append(kwargs.get("grip"))
                sim_step[0] += 8
                return _MockMove(at=args[0], steps=8, reached=True)
            if name == "gripper":
                op_v = args[0] if args else kwargs.get("opening")
                if op_v in ("open", "opened") or op_v is True:
                    open_calls[0] += 1
                    return _MockGrip(holding=False)
                return _WideGrip(holding=True, width_m=grip_width[0])
            return None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_pre_open_chase=True),
            consume_pending_receipt_fn=lambda _a: pending_rc.pop(0) if pending_rc else None,
        )
        hook.on_generation_change(1)
        ep_u, _, gr_u, _, gl_u, _ = hook.get_binding_tuple("single")

        # 1. P0-C ALL 6 direct probes:
        # (a) Both anchors empty -> REJECTED!
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="", goal_rev=gl_u, obs_step=100, generation=1),
                arm="single",
                cur_sim_step=100,
            )
        )
        hook.set_active_anchor("single", "receptacle_1")
        # (b) Future generation 999 vs current 1 -> REJECTED!
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=100, generation=999),
                arm="single",
                cur_sim_step=100,
            )
        )
        # (c) Future obs_step 101 vs current 100 -> REJECTED!
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=101, generation=1),
                arm="single",
                cur_sim_step=100,
            )
        )
        # (d) Stale obs_step 1 vs current 100 without motion boundary -> REJECTED!
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=1, generation=1),
                arm="single",
                cur_sim_step=100,
            )
        )
        # (e) Boolean True -> open, False -> close!
        self.assertEqual(Sys0LiveMotionHook._classify_grip_cmd(True), (True, False))
        self.assertEqual(Sys0LiveMotionHook._classify_grip_cmd(False), (False, True))

        # (f) Immediate same-step same-frame retry after refused open -> STILL REFUSED; after look() -> OBEYED!
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        mk_rc = lambda step_v: PreemptReceipt(
            True, False, "abort_replan", 0.05, "single",
            residual_goal=(0.60, 0.05, 0.14, math.pi, 0.0, 0.0),
            episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=step_v, generation=1,
            reason="receptacle_shift",
        )
        pending_rc.append(mk_rc(100))
        g1 = w("gripper", (True,), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g1.holding)
        # Immediate retry without look() or step advance -> STILL blocked!
        pending_rc.append(mk_rc(100))
        g2 = w("gripper", (True,), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g2.holding)
        # Fresh look() advances frame -> explicit retry obeys immediately!
        w("look", (), {})
        pending_rc.append(mk_rc(100))
        w("gripper", (True,), {})
        self.assertEqual(open_calls[0], 1)

        # (g) Loaded embedded `goto(..., grip='open')` routed through Pre-Open gate -> strips grip!
        pending_rc.clear()
        _, _, gr_emb, _, gl_emb, _ = hook.get_binding_tuple("single")
        pending_rc.append(
            PreemptReceipt(
                True, False, "abort_replan", 0.05, "single",
                residual_goal=(0.62, 0.04, 0.14, math.pi, 0.0, 0.0),
                episode_uid=ep_u, grasp_rev=gr_emb, anchor_id="receptacle_1", goal_rev=gl_emb, obs_step=100, generation=1,
                reason="embedded_open_shift",
            )
        )
        mv_emb = w("goto", ((0.52, 0.00, 0.10),), {"grip": "open"})
        self.assertIsNone(seen_goto_grips[-1])  # Stripped grip so payload was NOT dropped!
        self.assertEqual(hook.stats["embedded_open_intercepts"], 1)
        self.assertTrue(any("embedded release blocked" in n for n in mv_emb.notes))

        # 2. Dynamic #3: suspicious nearly-full-open holding grasp (7.8cm >= 7.2cm) emits [sys0_grasp_verify]!
        g_wide = w("gripper", ("close",), {})
        self.assertEqual(hook.stats["suspicious_wide_grasps"], 1)
        self.assertTrue(any("sys0_grasp_verify" in n for n in g_wide.notes))
        grip_width[0] = 0.045
        g_solid = w("gripper", ("close",), {})
        self.assertEqual(hook.stats["suspicious_wide_grasps"], 1)
        self.assertFalse(any("sys0_grasp_verify" in n for n in g_solid.notes))

        # 3. Dynamic #1: zero-tabletop-FPR overhead obstruction diagnosis inside repeated [sys0_blocked_inventory]!
        hook.reset_episode()
        hook.engine.dual_arm.get_channel("single").is_holding = False
        # Tabletop block (at_z=0.11m, tz=0.02m) x2 -> standard inventory note, ZERO overhead diagnosis!
        for _ in range(2):
            mv_tab = _MockMove(at=(0.55, 0.00, 0.11), steps=10, reached=False, blocked=True)
            hook._annotate_corridor_guard("single", mv_tab, target_xyz=(0.55, 0.00, 0.02), pitch_deg=90.0)
        self.assertEqual(hook.stats["overhead_inventory_notes"], 0)
        self.assertTrue(any("prefer local retract" in n for n in mv_tab.notes))
        self.assertIsNone(hook.consume_cell_abort_reason())

        # Elevated overhead block (at_z=0.22m, tz=0.17m, dz=5cm, pitch=90) -> 1st hit silent, 2nd diagnoses, 3rd aborts!
        hook.reset_episode()
        hook.engine.dual_arm.get_channel("single").is_holding = False
        mv_o1 = _MockMove(at=(0.68, -0.10, 0.22), steps=12, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_o1, target_xyz=(0.68, -0.12, 0.17), pitch_deg=90.0)
        self.assertEqual(hook.stats["overhead_inventory_notes"], 0)
        mv_o2 = _MockMove(at=(0.68, -0.10, 0.22), steps=12, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_o2, target_xyz=(0.68, -0.12, 0.17), pitch_deg=90.0)
        self.assertEqual(hook.stats["overhead_inventory_notes"], 1)
        self.assertTrue(any("overhead obstruction" in n and "pitch<=45" in n for n in mv_o2.notes))
        self.assertIsNone(hook.consume_cell_abort_reason())
        mv_o3 = _MockMove(at=(0.68, -0.10, 0.22), steps=12, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_o3, target_xyz=(0.68, -0.12, 0.17), pitch_deg=90.0)
        self.assertEqual(hook.consume_cell_abort_reason(), "repeated_overhead_block:single")

        # 4. RoboDojo micro-step contact stall (4 consecutive 9-step moves <1.2cm) -> warn at 3, abort at 4!
        q_home = {"left": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]), "right": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0])}
        rd_eng = build_robodojo_sys0_engine(q_home)
        rd_hook = Sys0LiveMotionHook(rd_eng, config=LiveMotionHookConfig(benchmark="robodojo"))
        for k in range(4):
            mv_m = _MockMove(at=(0.20, 0.10 + 0.002 * k, 0.90), steps=9, reached=True, blocked=False)
            rd_hook._annotate_corridor_guard(
                "left", mv_m, target_xyz=(0.20, 0.15, 0.90), start_xyz=(0.20, 0.10 + 0.002 * k, 0.90), is_contact_cmd=True
            )
            if k == 2:
                self.assertEqual(rd_hook.stats["micro_stall_warnings"], 1)
                self.assertTrue(any("sys0_micro_stall" in n for n in mv_m.notes))
        self.assertEqual(rd_hook.consume_cell_abort_reason(), "contact_micro_stall:left")

        # 5. P0-D: `together=True` MUST NEVER decompose into async stagger or sequential when K=4 fails!
        rd_eng.both = lambda *a, **kw: type("_FailK4", (), {"ok": False})()
        seq_called = [0]

        def rd_tog_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "both":
                raise CallFailed("NotExecuted", "the arms would come within 4 cm of each other")
            if name == "goto":
                seq_called[0] += 1
                return _MockMove(at=args[1], steps=7)
            return None

        w_tog = rd_hook.wrap_dispatch(rd_tog_dispatch, threading.RLock())
        with self.assertRaises(CallFailed):
            w_tog(
                "both",
                (),
                {"left": {"xyz": (0.1, 0.1, 0.95)}, "right": {"xyz": (-0.1, 0.1, 0.95)}, "together": True},
            )
        self.assertEqual(seq_called[0], 0)
        self.assertEqual(rd_hook.stats["k4_sequential_fallbacks"], 0)

    def test_wave11_codex5_p0c_p0d_and_p15_clean_sweep(self) -> None:
        """Wave-11 Codex #5 P0-C (step-0/gen-0/pre-mutation/fresh-obs lock/embedded-open), P0-D (step-0 both/partial K4/blocked midpoint/micro-stall dispatch), P1-5 & overhead streak isolation."""
        from hexashell.kernel.host import CallFailed
        from hexashell.robot.results import Both as RobotBoth
        from robodive_v2.sys0.contracts import PreemptSignal

        eng = build_liberopro2_panda_sys0_engine()
        sim_step = [0]
        open_calls = [0]
        seen_goto_grips: List[Any] = []
        pending_rc: List[Any] = []
        pos = [0.50, 0.00, 0.14]

        @dataclass
        class _W11State:
            at: Tuple[float, float, float]
            angles: Tuple[float, float, float] = (15.0, -90.0, -90.0)
            holding: bool = True
            gripper: float = 0.25
            width_m: float = 0.045
            grasp_m: float = 0.045
            step: int = 0
            step_limit: int = 300
            steps_left: int = 300

        def raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _W11State(at=(pos[0], pos[1], pos[2]), step=sim_step[0])
            if name == "look":
                return "frame"
            if name == "gripper":
                if Sys0LiveMotionHook._classify_grip_cmd(args[0])[0]:
                    open_calls[0] += 1
                    return _MockGrip(holding=False)
                return _MockGrip(holding=True)
            if name == "goto":
                seen_goto_grips.append(kwargs.get("grip"))
                tgt = args[0]
                pos[0], pos[1], pos[2] = float(tgt[0]), float(tgt[1]), float(tgt[2])
                sim_step[0] += 10
                return _MockMove(at=tgt, steps=10, reached=True)
            return None

        hook = Sys0LiveMotionHook(
            eng,
            config=LiveMotionHookConfig(benchmark="liberopro2", enable_pre_open_chase=True),
            consume_pending_receipt_fn=lambda arm="single": pending_rc.pop(0) if pending_rc else None,
            get_sim_step_fn=lambda: sim_step[0],
        )
        hook.set_active_anchor("single", "receptacle_1")
        ep_u, _, gr_u, _, gl_u, _ = hook.get_binding_tuple("single")

        # 1. P0-C Probe 1 & 2: gen=999 vs gen=0 AND obs_step=5 vs step=0 MUST BOTH be rejected!
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=0, generation=999),
                arm="single",
                cur_sim_step=0,
            )
        )
        self.assertFalse(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=5, generation=0),
                arm="single",
                cur_sim_step=0,
            )
        )
        # Valid step=0, gen=0 receipt IS accepted!
        self.assertTrue(
            hook._is_receipt_valid_for_binding(
                PreemptReceipt(True, False, "abort_replan", 0.05, "single", episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=0, generation=0),
                arm="single",
                cur_sim_step=0,
            )
        )

        # 2. P0-C Defect 2: Pre-mutation validation in MidMotionPreemptEngine.evaluate_signal!
        #    Six independently invalid signals MUST leave shared_state.target_tcp, _last_frame_by_arm,
        #    and _active_generation_by_arm 100% UNMUTATED!
        ch_s = eng.dual_arm.get_channel("single")
        init_tcp = (0.50, 0.00, 0.14, math.pi, 0.0, 0.0)
        ch_s.actual_tcp = init_tcp
        ch_s.shared_state.hot_swap(init_tcp, phase_name="test_init", respect_commit_lock=False)
        invalid_signals = [
            PreemptSignal(kind="target_moved", arm="single", frame_id=10, generation=0, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid=ep_u, grasp_rev=gr_u, anchor_id="", goal_rev=gl_u, obs_step=0),
            PreemptSignal(kind="target_moved", arm="single", frame_id=11, generation=0, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid="wrong_ep", grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=0),
            PreemptSignal(kind="target_moved", arm="single", frame_id=12, generation=0, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid=ep_u, grasp_rev=gr_u + 1, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=0),
            PreemptSignal(kind="target_moved", arm="single", frame_id=13, generation=0, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u + 1, obs_step=0),
            PreemptSignal(kind="target_moved", arm="single", frame_id=14, generation=999, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=0),
            PreemptSignal(kind="target_moved", arm="single", frame_id=15, generation=0, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=5),
        ]
        for bad_sig in invalid_signals:
            rc_bad = eng.request_preempt(bad_sig)
            self.assertFalse(rc_bad.accepted)
            self.assertEqual(rc_bad.action_taken, "ignored")
            self.assertEqual(ch_s.shared_state.snapshot().target_tcp, init_tcp)
            self.assertNotIn("single", eng.preempt_engine._last_frame_by_arm)
        # Valid signal at earlier frame_id=10 STILL accepted (invalid signals did NOT poison _last_frame_by_arm!)
        rc_ok = eng.request_preempt(
            PreemptSignal(kind="target_moved", arm="single", frame_id=10, generation=0, displacement_m=0.08, delta_xyz_m=(0.08, 0.0, 0.0), confidence=0.95, episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=0)
        )
        self.assertTrue(rc_ok.accepted)
        self.assertAlmostEqual(ch_s.shared_state.snapshot().target_tcp[0], 0.58, places=3)

        # 3. P0-C Probe 3: Immediate retry after refused open WITHOUT another receipt -> STILL REFUSED!
        w = hook.wrap_dispatch(raw_dispatch, threading.RLock())
        sim_step[0] = 50
        pending_rc.append(
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", residual_goal=(0.58, 0.0, 0.14, math.pi, 0.0, 0.0), episode_uid=ep_u, grasp_rev=gr_u, anchor_id="receptacle_1", goal_rev=gl_u, obs_step=50, generation=0, reason="shift")
        )
        g_r1 = w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g_r1.holding)
        # NO receipt queued! Immediate retry MUST STILL BE REFUSED!
        self.assertEqual(len(pending_rc), 0)
        g_r2 = w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 0)
        self.assertTrue(g_r2.holding)
        self.assertTrue(any("fresh observation required" in n for n in g_r2.notes))
        # Fresh look() clears persistent lock -> explicit retry now obeys!
        w("look", (), {})
        w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 1)

        # 4. P0-C Probe 4: Loaded embedded open on 6 cm movement strips grip AND keeps fresh-obs lock
        #    active at post-move step so immediate `gripper('open')` without `look()` is STILL refused!
        _, _, gr_6, _, gl_6, _ = hook.get_binding_tuple("single")
        pending_rc.append(
            PreemptReceipt(True, False, "abort_replan", 0.05, "single", residual_goal=(0.60, 0.0, 0.14, math.pi, 0.0, 0.0), episode_uid=ep_u, grasp_rev=gr_6, anchor_id="receptacle_1", goal_rev=gl_6, obs_step=sim_step[0], generation=0, reason="carry_6cm_shift")
        )
        mv_6cm = w("goto", ((0.56, 0.00, 0.14),), {"grip": "open"})
        self.assertIsNone(seen_goto_grips[-1])
        self.assertTrue(any("[sys0_pre_commit_gate]" in n for n in mv_6cm.notes))
        # Immediate gripper('open') right after grip-stripped 6cm move WITHOUT look() -> STILL REFUSED!
        g_post6 = w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 1)
        self.assertTrue(g_post6.holding)
        w("look", (), {})
        w("gripper", ("open",), {})
        self.assertEqual(open_calls[0], 2)

        # 5. P0-D Defect 1, 2, 3: RoboDojo bimanual step-0 partial execution, partial K4 leg1, and blocked midpoint!
        q_home = {"left": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0]), "right": np.array([0.0, 0.65, 0.85, -0.65, 0.0, 0.0])}
        rd_eng = build_robodojo_sys0_engine(q_home)
        rd_step = [0]
        rd_both_calls: List[dict] = []
        rd_goto_calls: List[Tuple[str, Any]] = []
        rd_mode = ["step0_partial"]

        @dataclass
        class _W11ArmState:
            at: Tuple[float, float, float]
            joints: Any
            holding: bool = False

        @dataclass
        class _W11DualState:
            left: _W11ArmState
            right: _W11ArmState
            steps: int = 0

        def rd_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if name == "state":
                return _W11DualState(
                    left=_W11ArmState(at=(0.20, 0.20, 0.90), joints=q_home["left"]),
                    right=_W11ArmState(at=(0.20, -0.20, 0.90), joints=q_home["right"]),
                    steps=rd_step[0],
                )
            if name == "both":
                rd_both_calls.append(dict(kwargs))
                if rd_mode[0] == "step0_partial":
                    rd_step[0] += 4
                    raise CallFailed("NotExecuted", "the arms would come within 4 cm of each other")
                if rd_mode[0] == "k4_leg1_partial_exc":
                    if len(rd_both_calls) == 1:
                        raise CallFailed("NotExecuted", "the arms would come within 4 cm of each other")
                    rd_step[0] += 4
                    raise CallFailed("NotExecuted", "the arms would come within 3 cm of each other")
                if rd_mode[0] == "k4_midpoint_blocked":
                    if len(rd_both_calls) == 1:
                        raise CallFailed("NotExecuted", "the arms would come within 4 cm of each other")
                    rd_step[0] += 7
                    return RobotBoth(
                        left=_MockMove(at=(0.22, 0.05, 0.90), steps=7, reached=False, blocked=True),
                        right=_MockMove(at=(0.22, -0.05, 0.90), steps=7, reached=True, blocked=False),
                        steps=7,
                        steps_left=200,
                    )
                return RobotBoth(left=_MockMove(at=(0.25, 0.0, 0.90), steps=5), right=_MockMove(at=(0.25, 0.0, 0.90), steps=5), steps=10, steps_left=190)
            if name == "goto":
                if kwargs.get("dry_run"):
                    return _MockMove(at=(0.20, 0.20, 0.90), steps=0, reached=False, blocked=False)
                rd_goto_calls.append((args[0], args[1]))
                rd_step[0] += 9
                return _MockMove(at=(0.20, 0.20, 0.90), steps=9, reached=True, blocked=False)
            return None

        rd_hook = Sys0LiveMotionHook(
            rd_eng,
            config=LiveMotionHookConfig(benchmark="robodojo"),
            get_sim_step_fn=lambda: rd_step[0],
        )
        fake_k4_plan = type("_K4Plan", (), {"joint_waypoints": [q_home["left"], q_home["left"], q_home["left"]]})()
        rd_eng.both = lambda *a, **kw: type("_OkK4", (), {"ok": True, "left_plan": fake_k4_plan, "right_plan": fake_k4_plan})()
        w_rd = rd_hook.wrap_dispatch(rd_dispatch, threading.RLock())
        spec_pair = {
            "left": {"xyz": (0.25, 0.02, 0.90), "grip": "open"},
            "right": {"xyz": (0.25, -0.02, 0.90), "grip": "open"},
            "together": False,
        }

        # (5a) Step-0 start + 4 physical steps + NotExecuted -> MUST NOT recover (no K4, stagger, or serial)!
        with self.assertRaises(CallFailed):
            w_rd("both", (), spec_pair)
        self.assertEqual(len(rd_both_calls), 1)
        self.assertEqual(len(rd_goto_calls), 0)
        self.assertEqual(rd_hook.stats["k4_recoveries"], 0)
        self.assertEqual(rd_hook.stats["k4_sequential_fallbacks"], 0)

        # (5b) Partially executed K=4 Leg 1 (4 steps before NotExecuted) with together=False -> MUST NOT fall back!
        rd_mode[0] = "k4_leg1_partial_exc"
        rd_both_calls.clear()
        rd_goto_calls.clear()
        with self.assertRaises(CallFailed):
            w_rd("both", (), spec_pair)
        self.assertEqual(len(rd_both_calls), 2)
        self.assertEqual(len(rd_goto_calls), 0)
        self.assertEqual(rd_hook.stats["k4_stagger_recoveries"], 0)
        self.assertEqual(rd_hook.stats["k4_sequential_fallbacks"], 0)

        # (5c) Returned blocked K=4 midpoint -> MUST return midpoint immediately and NEVER run final leg with grip='open'!
        rd_mode[0] = "k4_midpoint_blocked"
        rd_both_calls.clear()
        rd_goto_calls.clear()
        res_mid = w_rd("both", (), spec_pair)
        self.assertEqual(len(rd_both_calls), 2)
        self.assertEqual(rd_hook.stats["k4_midpoint_aborts"], 1)
        self.assertEqual(rd_hook.stats["k4_recoveries"], 0)
        self.assertEqual(res_mid.steps, 7)
        self.assertTrue(res_mid.left.blocked)
        self.assertTrue(any("sys0_k4_midpoint_aborted" in n for n in res_mid.left.notes))
        self.assertNotIn("grip", rd_both_calls[-1]["left"])

        # 6. P0-D Defect 4: `contact_micro_stall` directly intercepted inside dispatch on 4th hit!
        rd_hook.reset_episode()
        rd_goto_calls.clear()
        iters_ran = 0
        with self.assertRaises(CallFailed) as cm_stall:
            for _ in range(20):
                iters_ran += 1
                w_rd("goto", ("left", (0.20, 0.25, 0.90)), {"contact": True})
        self.assertEqual(iters_ran, 4)
        self.assertEqual(len(rd_goto_calls), 4)
        self.assertEqual(rd_hook.stats["micro_stall_aborts"], 1)
        self.assertIn("sys0_micro_stall", str(cm_stall.exception))
        self.assertEqual(rd_hook.consume_cell_abort_reason(), "contact_micro_stall:left")

        # 7. P1-5 & Overhead Streak Isolation:
        #    (a) Vertical obstruction while holding MUST NOT trigger horizontal 0.09 m/s pull ramp!
        hook.reset_episode()
        hook.engine.dual_arm.get_channel("single").is_holding = True
        mv_vert_obs = _MockMove(at=(0.68, -0.14, 0.22), steps=10, reached=False, blocked=True)
        hook._annotate_corridor_guard(
            "single", mv_vert_obs, target_xyz=(0.68, -0.14, 0.14), start_xyz=(0.68, -0.14, 0.24), pitch_deg=90.0
        )
        self.assertFalse(hook._pull_obstructed_by_arm.get("single", False))
        #    Horizontal obstruction while holding DOES trigger reactive pull ramp!
        mv_hor_obs = _MockMove(at=(0.68, -0.12, 0.18), steps=10, reached=False, blocked=True)
        hook._annotate_corridor_guard(
            "single", mv_hor_obs, target_xyz=(0.68, -0.02, 0.18), start_xyz=(0.68, -0.14, 0.18), pitch_deg=15.0
        )
        self.assertTrue(hook._pull_obstructed_by_arm.get("single", False))

        #    (b) Two unrelated tabletop obstructions + 1st qualifying overhead block MUST NOT emit overhead
        #        diagnosis OR abort (requires 2 consecutive overhead hits to diagnose, 3 to abort)!
        hook.reset_episode()
        hook.engine.dual_arm.get_channel("single").is_holding = False
        for _ in range(2):
            mv_t = _MockMove(at=(0.55, 0.00, 0.11), steps=10, reached=False, blocked=True)
            hook._annotate_corridor_guard("single", mv_t, target_xyz=(0.55, 0.00, 0.02), pitch_deg=90.0)
        mv_oh1 = _MockMove(at=(0.68, -0.10, 0.22), steps=12, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_oh1, target_xyz=(0.68, -0.12, 0.17), pitch_deg=90.0)
        self.assertEqual(hook.stats["overhead_inventory_notes"], 0)
        self.assertIsNone(hook.consume_cell_abort_reason())
        mv_oh2 = _MockMove(at=(0.68, -0.10, 0.22), steps=12, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_oh2, target_xyz=(0.68, -0.12, 0.17), pitch_deg=90.0)
        self.assertEqual(hook.stats["overhead_inventory_notes"], 1)
        self.assertIsNone(hook.consume_cell_abort_reason())
        mv_oh3 = _MockMove(at=(0.68, -0.10, 0.22), steps=12, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_oh3, target_xyz=(0.68, -0.12, 0.17), pitch_deg=90.0)
        self.assertEqual(hook.consume_cell_abort_reason(), "repeated_overhead_block:single")

    def test_wave12_first_block_local_retract_hint(self) -> None:
        """Wave-12 Bucket-A (#896): emit local-retract hint on 1st hard BLOCKED (not on short-of-target or elbow-lock)."""
        eng = build_liberopro2_panda_sys0_engine()
        hook = Sys0LiveMotionHook(eng, config=LiveMotionHookConfig(benchmark="liberopro2"))

        # 1. Pure short-of-target (blocked=False) -> MUST NOT fire first-block retract hint!
        mv_short = _MockMove(at=(0.64, -0.10, 0.12), steps=20, reached=False, blocked=False)
        mv_short.err_mm = 16.0
        hook._annotate_corridor_guard("single", mv_short, target_xyz=(0.64, -0.10, 0.10), pitch_deg=90.0)
        self.assertEqual(hook.stats["first_block_retract_notes"], 0)
        self.assertFalse(any("sys0_first_block_retract" in n for n in mv_short.notes))

        # 2. 1st hard BLOCKED (fresh episode) -> emits [sys0_first_block_retract] preferring local retract over home()!
        hook.reset_episode()
        mv_blk1 = _MockMove(at=(0.68, -0.09, 0.27), steps=55, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_blk1, target_xyz=(0.64, -0.10, 0.12), pitch_deg=90.0)
        self.assertEqual(hook.stats["first_block_retract_notes"], 1)
        self.assertEqual(hook.stats["blocked_inventory_notes"], 0)
        self.assertTrue(any("sys0_first_block_retract" in n and "by=(0,0,+0.10)" in n and "robot.home()" in n for n in mv_blk1.notes))

        # 3. 2nd consecutive BLOCKED -> falls into [sys0_blocked_inventory], ZERO duplicate first_block_retract!
        mv_blk2 = _MockMove(at=(0.68, -0.09, 0.27), steps=30, reached=False, blocked=True)
        hook._annotate_corridor_guard("single", mv_blk2, target_xyz=(0.64, -0.10, 0.12), pitch_deg=90.0)
        self.assertEqual(hook.stats["first_block_retract_notes"], 1)
        self.assertEqual(hook.stats["blocked_inventory_notes"], 1)
        self.assertFalse(any("sys0_first_block_retract" in n for n in mv_blk2.notes))

        # 4. Hard elbow-lock ("stretched almost straight now") -> MUST NOT contradict upstream home() requirement!
        hook.reset_episode()
        mv_lock = _MockMove(
            at=(0.74, -0.13, 0.12),
            steps=59,
            reached=False,
            blocked=True,
            notes=["the arm is stretched almost straight now; call robot.home()"],
        )
        hook._annotate_corridor_guard("single", mv_lock, target_xyz=(0.64, -0.10, 0.12), pitch_deg=90.0)
        self.assertEqual(hook.stats["first_block_retract_notes"], 0)
        self.assertFalse(any("sys0_first_block_retract" in n for n in mv_lock.notes))


if __name__ == "__main__":
    unittest.main(verbosity=2)
