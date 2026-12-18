"""End-to-end L0 Integration Tests for RoboDive v2 (`duplex + sys1 + perception + sys0`).

Verifies 0-Token cross-layer integration across all 4 subsystems:
1. CLI / IntegratedConfig parity (`sync_baseline` vs `robodive_v2`, rev 433 effort profiles).
2. 0-Token `ReplayMockStreamer` -> `StreamedCellExecutor` -> real `RoboDivePerceptionFacade`
   speculative prefetch hit & post-motion cache invalidation.
3. Real `AsyncSys1Verifier` <-> `DoubleBufferCoordinator` asymmetric JEV verdicts (zero hard veto).
4. Real `FrameValidityGate` (D08/D09/D10) -> `PureRGBMotionMonitor` -> `DuplexEpisodeRunner` ->
   real `Sys0ControlEngine` (`SmoothHotSwapOTG` sub-ms preemption & `commit_lock` deferral).
5. Real `Sys0ControlEngine.dry_run_cell` + fail-closed provenance guard during K=2 double-buffering.
6. End-to-end `RoboDiveV2Runtime.run_episode` (`sync_baseline` vs `robodive_v2`) + `result.json`
   metadata & latency breakdown verification.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pytest

from robodive_v2.duplex import (
    ComplianceError,
    DisturbanceEvent,
    DuplexDispatchInterceptor,
    FrameObsSnapshot,
    ReplayMockStreamer,
    StatementExecOutcome,
    StreamTraceRecorder,
    StreamedCellExecutor,
    StreamingGatewayAdapter,
    StreamingReply,
    SubgoalVerifyRequest,
)
from robodive_v2.integrated import (
    IntegratedConfig,
    RoboDiveV2Runtime,
    build_arg_parser,
    config_from_args,
)
from robodive_v2.sys0 import MotionCell, MotionOp
from robodive_v2.sys1 import RawTransportResult


def _make_textured_rgb_with_patch(
    h: int = 96,
    w: int = 96,
    *,
    patch_center_uv: tuple[int, int] = (48, 48),
    brightness_offset: int = 0,
) -> np.ndarray:
    """Create a deterministic pure-RGB textured scene with a distinct colored target patch."""
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack(
        [
            ((xx * 3 + yy * 2) % 40 + 60),
            ((xx * 2 + yy * 5) % 40 + 65),
            ((xx * 5 + yy * 3) % 40 + 70),
        ],
        axis=-1,
    ).astype(np.int32)
    u0, v0 = patch_center_uv
    y0, y1 = max(0, v0 - 8), min(h, v0 + 9)
    x0, x1 = max(0, u0 - 8), min(w, u0 + 9)
    # High-contrast distinctive target patch
    bg[y0:y1, x0:x1, 0] = 220
    bg[y0:y1, x0:x1, 1] = 35
    bg[y0:y1, x0:x1, 2] = 40
    # Add inner checkerboard texture inside patch for crisp ZNCC matching
    sub_y, sub_x = np.mgrid[y0:y1, x0:x1]
    checker = ((sub_x // 3 + sub_y // 3) % 2) * 40
    bg[y0:y1, x0:x1, 1] += checker
    bg = np.clip(bg + int(brightness_offset), 0, 255).astype(np.uint8)
    return bg


def _make_pinhole_calib(w: int = 96, h: int = 96) -> Dict[str, Any]:
    """Simple overhead pinhole camera looking straight down from z=1.5m onto table z=0.0m."""
    # OpenGL/HexaShell convention or OpenCV K + T_cam_in_world (camera at [0, 0, 1.5], z_cam=-z_world)
    K = np.array([[200.0, 0.0, w / 2.0], [0.0, 200.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # T_world_cam: camera axes in world: x_cam=+x, y_cam=-y, z_cam=-z (looking down from z=1.5)
    T_wc = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return {"K": K, "T_frame_cam": T_wc, "fx": 200.0, "fy": 200.0, "cx": w / 2.0, "cy": h / 2.0}


# ---------------------------------------------------------------------------
# 1. CLI & Config Parity
# ---------------------------------------------------------------------------
def test_integrated_cli_and_config_parity() -> None:
    ap = build_arg_parser()
    args_v2 = ap.parse_args(
        [
            "--bench", "liberopro2",
            "--task", "libero_goal_t9_S15",
            "--seed", "152",
            "--mode", "robodive_v2",
            "--clock-mode", "realtime_hold_still_20hz",
            "--stress-clock-scale", "0.5",
            "--stress-max-steps", "400",
            "--max-turns", "15",
            "--out", "/tmp/out",
        ]
    )
    icfg_v2 = config_from_args(args_v2)
    assert icfg_v2.effective_reasoning_effort() == "high"
    # Wave-9e Codex #3 P0-1: K=2 defaults OFF across both benchmarks; opt-in via --enable-k2
    assert icfg_v2.to_duplex_config().enable_k2_double_buffer is False
    assert config_from_args(ap.parse_args(["--bench", "liberopro2", "--task", "t0", "--seed", "1", "--out", "/tmp/o", "--enable-k2"])).to_duplex_config().enable_k2_double_buffer is True
    assert icfg_v2.to_sys1_config().enable_silent_finish is False  # Default OFF!
    assert icfg_v2.to_duplex_config().realtime_stress_hz == pytest.approx(10.0)

    args_base = ap.parse_args(
        [
            "--bench", "robodojo",
            "--task", "pick_cup",
            "--seed", "0",
            "--mode", "sync_baseline",
            "--out", "/tmp/out",
        ]
    )
    icfg_base = config_from_args(args_base)
    assert icfg_base.effective_reasoning_effort() == "xhigh"
    assert icfg_base.to_duplex_config().enable_k2_double_buffer is False
    assert icfg_base.to_duplex_config().enable_stream_ast_dispatch is False
    assert icfg_base.to_sys0_config().enable_midmotion_preempt is False

    # Rejects low/medium reasoning effort unless dev_proxy_only=True
    with pytest.raises(ComplianceError):
        IntegratedConfig(benchmark="liberopro2", reasoning_effort="low").effective_reasoning_effort()


# ---------------------------------------------------------------------------
# 2. 0-Token ReplayMockStreamer + Real Perception Facade Prefetch & Invalidation
# ---------------------------------------------------------------------------
def test_l0_replay_streamer_with_real_perception_prefetch_and_invalidation(tmp_path: Path) -> None:
    prefetch_calls: List[str] = []

    def _mock_sam3_worker(req) -> Any:
        prefetch_calls.append(f"{req.op_kind}:{req.query}@f{req.frame_id}")
        return {"label": req.query, "center": (0.20, 0.05, 0.80)}

    icfg = IntegratedConfig(
        benchmark="liberopro2",
        mode="robodive_v2",
        enable_speculative_prefetch=True,
        enable_stream_ast_dispatch=True,
    )
    rt = RoboDiveV2Runtime(icfg, prefetch_worker_fn=_mock_sam3_worker)
    rt.runner.tracker.start_episode()

    # Record a 0-token SSE stream trace and replay it back through StreamingGatewayAdapter
    trace_path = tmp_path / "l0_replay.jsonl"
    rec = StreamTraceRecorder(trace_path, model="gpt-6.2-astra", reasoning_effort="high")
    chunks = [
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "python", "arguments": '{"code": "t = robot.measure(\\"red cup\\")\\n'}}]}}]}),
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'robot.goto((0.2, 0.0, 0.85))\\n'}}]}}]}),
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 't2 = robot.measure(\\"red cup\\")\\n"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 12}}),
        "[DONE]",
    ]
    rec_adapter = StreamingGatewayAdapter(stream_factory=rec.wrap_stream_factory(lambda _b: iter(chunks)))
    rec_adapter.ask_streaming([], [], deadline=time.monotonic() + 10.0)

    # Now replay at 0 Astra tokens directly into StreamedCellExecutor + DuplexDispatchInterceptor!
    raw_dispatches: List[str] = []
    frame_id_box = [1]

    def _raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        raw_dispatches.append(name)
        if name == "goto":
            frame_id_box[0] += 1
        return {"raw": name, "frame": frame_id_box[0]}

    interceptor = DuplexDispatchInterceptor(
        _raw_dispatch,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        get_latest_frame=lambda: FrameObsSnapshot(frame_id=frame_id_box[0], mono_ts=time.monotonic(), sim_step=frame_id_box[0]),
        settle_step_fn=lambda: FrameObsSnapshot(frame_id=frame_id_box[0] + 1, mono_ts=time.monotonic(), sim_step=frame_id_box[0] + 1),
    )

    def _run_stmt(code: str) -> StatementExecOutcome:
        if "measure" in code:
            time.sleep(0.02)  # Give prefetch worker thread time to populate cache
            res = interceptor.dispatch("measure", ("red cup",), {})
            return StatementExecOutcome(output=str(res))
        if "goto" in code:
            res = interceptor.dispatch("goto", ((0.2, 0.0, 0.85),), {})
            return StatementExecOutcome(output=str(res))
        return StatementExecOutcome()

    ex = StreamedCellExecutor(
        cell_id=1,
        run_statement=_run_stmt,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        get_frame_id=lambda: frame_id_box[0],
    )
    ex.start()

    replayer = ReplayMockStreamer.from_jsonl(trace_path, speed_factor=0.0)
    rep_adapter = StreamingGatewayAdapter(stream_factory=replayer)
    rep_adapter.ask_streaming(
        [],
        [],
        deadline=time.monotonic() + 10.0,
        on_tool_arg_delta=lambda idx, name, delta, ts: ex.on_arg_delta(delta),
    )
    outcome, ledger = ex.finish_stream(time.monotonic())
    bd = rt.runner.tracker.finalize()
    rt.close()

    assert outcome.error is None
    assert ledger.executed_count == 3
    # Pre-motion measure hit speculative SAM 3 prefetch (1 hit); post-motion measure did NOT reuse stale cache!
    assert len(prefetch_calls) == 1
    assert bd.prefetch_hits == 1
    assert bd.prefetch_misses == 1
    assert raw_dispatches == ["goto", "measure"]


# ---------------------------------------------------------------------------
# 3. Real AsyncSys1Verifier <-> DoubleBufferCoordinator (Asymmetric Authority)
# ---------------------------------------------------------------------------
def test_integrated_sys1_jev_asymmetric_authority_zero_hard_veto() -> None:
    responses = iter(
        [
            RawTransportResult(
                ok=True,
                status="ok",
                http_status=200,
                backend="jev",
                model="jev-latest",
                latency_s=0.45,
                parsed_answers={
                    "subgoal_achieved": {"choice": "YES", "confidence": 0.96, "noul": 0.96},
                    "view_unoccluded": {"choice": "YES", "confidence": 0.95, "noul": 0.95},
                },
            ),
            RawTransportResult(
                ok=False,
                status="timeout",
                http_status=504,
                backend="jev",
                model="jev-latest",
                latency_s=1.40,
                reason="timeout",
            ),
        ]
    )

    def _transport(_url, _payload, _timeout):
        return next(responses)

    icfg = IntegratedConfig(
        benchmark="liberopro2",
        mode="robodive_v2",
        enable_sys1_jev_verify=True,
    )
    rt = RoboDiveV2Runtime(icfg, jev_transport_fn=_transport)
    rt.runner.safety.bump_generation()  # gen = 1
    rt.sys1_verifier.advance_generation(1, turn_id=1)

    # Call 1: High-confidence intermediate subgoal pass -> silent_finish saves a S2 turn!
    v1 = rt.verifier_bridge.verify_subgoal_async(
        SubgoalVerifyRequest(
            turn_id=1,
            step_id=10,
            generation=1,
            frame_id=5,
            mono_ts=time.monotonic(),
            subgoal_desc="object grasped cleanly",
        )
    ).result(timeout=5.0)
    dec1 = rt.runner.double_buffer.evaluate_jev_verdict(v1, min_frame_id=5)
    assert dec1.action in ("silent_finish", "continue")

    # Call 2: Timeout MUST NEVER hard-veto active motion (returns continue / constrained_recheck)
    v2 = rt.verifier_bridge.verify_subgoal_async(
        SubgoalVerifyRequest(
            turn_id=1,
            step_id=11,
            generation=1,
            frame_id=6,
            mono_ts=time.monotonic(),
            subgoal_desc="placed in bowl",
        )
    ).result(timeout=5.0)
    dec2 = rt.runner.double_buffer.evaluate_jev_verdict(v2, min_frame_id=6)
    assert dec2.action in ("continue", "constrained_recheck")
    rt.close()


# ---------------------------------------------------------------------------
# 4. Real FrameValidityGate (D08/D09/D10) -> MotionMonitor -> Duplex -> Sys0 Preempt & Commit Lock
# ---------------------------------------------------------------------------
def test_integrated_frame_validity_gate_and_sys0_subms_preempt_and_commit_lock() -> None:
    icfg = IntegratedConfig(
        benchmark="liberopro2",
        mode="robodive_v2",
        enable_sys1_motion_monitor=True,
        enable_sys0_midmotion_preempt=True,
        enable_commit_lock_barrier=True,
    )
    rt = RoboDiveV2Runtime(icfg)
    rt.runner.tracker.start_episode()

    # Submit an active async_cruise motion cell to real Sys0ControlEngine
    rt.sys0_engine.submit_motion_cell(
        MotionCell(
            cell_id="c1",
            arm="single",
            safety_tier="async_cruise",
            generation=0,
            ops=(MotionOp(op_kind="goto", arm="single", xyz=(0.25, 0.0, 0.20), op_id="op1"),),
        )
    )

    calib = {"agentview": _make_pinhole_calib(96, 96)}
    img_ref = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(48, 48))
    rt.motion_monitor.start_tracking(
        anchor_id="target_bowl",
        cam="agentview",
        rgb=img_ref,
        ref_uv=(48.0, 48.0),
        target_xyz=(0.0, 0.0, 0.0),
        plane_z=0.0,
        arm="single",
        tcp_xyz=(0.25, 0.0, 0.35),
    )

    # Seed reference frame so FrameValidityGate has baseline luminance & hash
    snap0 = FrameObsSnapshot(
        frame_id=1,
        mono_ts=1.0,
        sim_step=1,
        generation=0,
        rgb_by_cam={"agentview": img_ref},
        camera_calib=calib,
        fk_state={"tcp_xyz": (0.25, 0.0, 0.35)},
    )
    rep0, rec0 = rt.process_rgb_frame(snap0)
    assert rep0.valid is True and rec0 is None

    # D08: Black / dead camera frame -> rejected by FrameValidityGate, ZERO false preempt!
    snap_d08 = FrameObsSnapshot(
        frame_id=2,
        mono_ts=1.05,
        sim_step=2,
        generation=0,
        rgb_by_cam={"agentview": np.zeros((96, 96, 3), dtype=np.uint8)},
        camera_calib=calib,
        fk_state={"tcp_xyz": (0.25, 0.0, 0.35)},
    )
    rep_d08, rec_d08 = rt.process_rgb_frame(snap_d08)
    assert rep_d08.valid is False and rec_d08 is None

    # D09: Global exposure jump (+100 brightness) -> rejected by FrameValidityGate!
    snap_d09 = FrameObsSnapshot(
        frame_id=3,
        mono_ts=1.10,
        sim_step=3,
        generation=0,
        rgb_by_cam={"agentview": _make_textured_rgb_with_patch(96, 96, patch_center_uv=(48, 48), brightness_offset=100)},
        camera_calib=calib,
        fk_state={"tcp_xyz": (0.25, 0.0, 0.35)},
    )
    rep_d09, rec_d09 = rt.process_rgb_frame(snap_d09)
    assert rep_d09.valid is False and rec_d09 is None

    # D10: Frozen frame (identical RGB bytes while TCP moved 8 cm!) -> rejected by FrameValidityGate!
    snap_d10 = FrameObsSnapshot(
        frame_id=4,
        mono_ts=1.15,
        sim_step=4,
        generation=0,
        rgb_by_cam={"agentview": img_ref},
        camera_calib=calib,
        fk_state={"tcp_xyz": (0.33, 0.0, 0.35)},
    )
    rep_d10, rec_d10 = rt.process_rgb_frame(snap_d10)
    assert rep_d10.valid is False and rec_d10 is None

    # Genuine D01 target displacement (10 px = ~7.5 cm on table) during commit_lock -> DEFERRED!
    img_moved = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(58, 48))
    snap_moved_locked = FrameObsSnapshot(
        frame_id=5,
        mono_ts=1.20,
        sim_step=5,
        generation=0,
        rgb_by_cam={"agentview": img_moved},
        camera_calib=calib,
        fk_state={"tcp_xyz": (0.33, 0.0, 0.35)},
    )
    with rt.runner.safety.guard_tier("commit_lock"):
        rep_lk, rec_lk = rt.process_rgb_frame(snap_moved_locked)
        assert rep_lk.valid is True and rec_lk is None  # MotionMonitor respects commit_lock!

    # Same genuine D01 displacement during async_cruise -> sub-ms Sys0 SmoothHotSwapOTG preempt!
    rt.runner.active_session = type("_Sess", (), {"step": 6})()
    snap_moved_free = FrameObsSnapshot(
        frame_id=6,
        mono_ts=1.25,
        sim_step=6,
        generation=0,
        rgb_by_cam={"agentview": img_moved},
        camera_calib=calib,
        fk_state={"tcp_xyz": (0.33, 0.0, 0.35)},
    )
    rep_free, rec_free = rt.process_rgb_frame(snap_moved_free)
    assert rep_free.valid is True
    assert rec_free is not None
    assert rec_free.accepted is True
    assert rec_free.action_taken in ("hot_swap", "abort_replan")
    assert rec_free.preempt_latency_ms < 20.0

    bd = rt.runner.tracker.finalize()
    assert bd.preempt_count == 1
    rt.close()


# ---------------------------------------------------------------------------
# 5. Real Sys0 dry_run_cell Provenance Guard & End-to-End sync_baseline vs robodive_v2
# ---------------------------------------------------------------------------
def test_integrated_sys0_dry_run_and_end_to_end_episode_modes(tmp_path: Path) -> None:
    from hexashell.runtime.episode import Settings
    from hexashell.runtime.session import Session

    # Verify Sys0ToDuplexBridge dry_run_cell passes pure_rgb_fk and fails closed on sim_gt
    icfg_check = IntegratedConfig(benchmark="liberopro2", mode="robodive_v2")
    rt_check = RoboDiveV2Runtime(icfg_check)
    dry_ok = rt_check.sys0_bridge.dry_run_cell(
        [{"op_kind": "goto", "arm": "single", "xyz": (0.30, 0.05, 0.25)}],
        {"at": (0.25, 0.0, 0.35)},
        {"provenance": "pure_rgb_fk", "table_z_m": 0.0},
    )
    assert dry_ok.ok is True
    with pytest.raises(ComplianceError):
        rt_check.sys0_bridge.dry_run_cell(
            [{"op_kind": "goto", "arm": "single", "xyz": (0.30, 0.05, 0.25)}],
            {"at": (0.25, 0.0, 0.35)},
            {"provenance": "sim_gt"},
        )
    rt_check.close()

    # End-to-end episode run for BOTH sync_baseline and robodive_v2
    class _MiniSession(Session):
        bench = "liberopro2"
        proxy = "hexashell.benches.liberopro2.proxy"

        def __init__(self) -> None:
            super().__init__({"task_name": "libero_spatial_t0_base", "eval_seed": 152})
            self._step = 0
            self._over = False

        def open(self, settings, rec, attach) -> None:
            pass

        def conclude(self, timeout_s: float) -> dict:
            return {"success": True, "progress": 1.0, "step": self._step, "step_limit": 200}

        @property
        def over(self) -> bool:
            return self._over

        @property
        def verdict(self) -> dict:
            return {"success": True, "progress": 1.0, "step": self._step, "step_limit": 200}

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            if name == "goto":
                self._step += 12
                self._over = True
                return {"ok": True, "reached": True, "steps": 12}
            if name == "state":
                return {"at": (0.25, 0.0, 0.35), "angles": (90.0, 0.0, 0.0)}
            return {}

        def card(self, settings) -> tuple[str, dict]:
            return "# Task card\nPick up the bowl.\n", {"task": "libero_spatial_t0_base"}

        def start_pictures(self) -> list[tuple[str, np.ndarray]]:
            return [("agentview", np.zeros((32, 32, 3), dtype=np.uint8))]

        @property
        def step(self) -> int:
            return self._step

        @property
        def step_limit(self) -> int:
            return 200

        @property
        def instruction(self) -> str:
            return "pick up the bowl"

        def over_text(self) -> str:
            return "Episode complete."

    script_file = tmp_path / "script.py"
    script_file.write_text("robot.goto((0.30, 0.05, 0.25))\n", encoding="utf-8")

    # Verify sibling episode result.json in shared parent --out dir is NEVER overwritten!
    shared_out = tmp_path / "shared_batch_out"
    prior_ep = shared_out / "prior_episode"
    prior_ep.mkdir(parents=True)
    prior_res = prior_ep / "result.json"
    prior_res.write_text(json.dumps({"robodive_v2_config": {"mode": "prior_sentinel"}}), encoding="utf-8")

    for mode in ("sync_baseline", "robodive_v2"):
        icfg = IntegratedConfig(
            benchmark="liberopro2",
            mode=mode,
            clock_mode="official_stepped",
            reasoning_effort="high",
            max_turns_cap=15,
            eval_tier_tag="L0_REPLAY_MOCK",
        )
        rt = RoboDiveV2Runtime(icfg)
        settings = Settings(
            model="gpt-6.2-astra",
            reasoning_effort="high",
            script=str(script_file),
            stream=False,
            depth=False,
            skills=False,
        )
        bd = rt.run_episode(_MiniSession(), settings, shared_out)
        assert bd.mode == mode
        if mode == "sync_baseline":
            assert bd.sim_steps == 12
        else:
            # Sys0LiveMotionHook segments >=10cm goto into 2 preemptible legs in robodive_v2
            assert bd.sim_steps >= 12
        assert rt.runner.last_record_dir is not None
        res_path = rt.runner.last_record_dir / "result.json"
        assert res_path.is_file()
        data = json.loads(res_path.read_text(encoding="utf-8"))
        assert data["robodive_mode"] == mode
        assert data["clock_mode"] == "official_stepped"
        assert data["eval_tier_tag"] == "L0_REPLAY_MOCK"
        assert data["robodive_v2_config"]["mode"] == mode
        assert "live_sys1_telemetry" in data and "live_sys0_telemetry" in data
        if mode == "robodive_v2":
            # Wave-2 tightened segmentation (`>=22cm` AND tracking armed): short 12cm untracked goto has 0 extra segments!
            assert data["live_sys0_telemetry"]["segmented_gotos"] == 0
        else:
            assert data["live_sys0_telemetry"]["segmented_gotos"] == 0
        assert "overlap_saved_s" in data and "stream_ast_lead_s" in data
        # Prior sibling episode MUST remain completely untouched!
        assert json.loads(prior_res.read_text(encoding="utf-8"))["robodive_v2_config"]["mode"] == "prior_sentinel"


def test_robodojo_xpl_policy_host_env_routing(monkeypatch, tmp_path: Path) -> None:
    """Verify RoboDivePolicyHost routes ROBODIVE_MODE/ROBODIVE_* cleanly to play_robodojo."""
    from robodive_v2.eval import xpl_policy

    monkeypatch.setenv("ROBODIVE_MODE", "robodive_v2")
    monkeypatch.setenv("ROBODIVE_CLOCK_MODE", "official_stepped")
    monkeypatch.setenv("ROBODIVE_MAX_TURNS_CAP", "25")
    monkeypatch.setenv("ROBODIVE_EVAL_TIER_TAG", "L1_LOCAL_27B_PROXY")
    monkeypatch.setenv("ROBODIVE_DEV_PROXY_ONLY", "1")

    icfg = xpl_policy.build_robodojo_integrated_config({"model": "qwen3.8-27b-l1-proxy"})
    assert icfg.benchmark == "robodojo"
    assert icfg.mode == "robodive_v2"
    assert icfg.max_turns_cap == 25
    assert icfg.eval_tier_tag == "L1_LOCAL_27B_PROXY"
    assert icfg.dev_proxy_only is True
    assert icfg.effective_reasoning_effort() == "xhigh"

    captured: List[Any] = []

    def _fake_play(bridge, info, cfg, result_dir, *, integrated_cfg=None):
        captured.append((info, integrated_cfg))

    class _FakeBridge:
        def __init__(self) -> None:
            self.finished = False

        def finish(self) -> None:
            self.finished = True

    monkeypatch.setattr(xpl_policy, "play_robodojo", _fake_play)
    host = xpl_policy.RoboDivePolicyHost({"action_type": "joint", "result_dir": str(tmp_path)})
    br = _FakeBridge()
    host._episode(br, {"task_name": "pick_cup"})  # type: ignore[arg-type]
    assert br.finished is True
    assert len(captured) == 1
    assert captured[0][0]["task_name"] == "pick_cup"
    assert captured[0][1].mode == "robodive_v2"
    assert captured[0][1].eval_tier_tag == "L1_LOCAL_27B_PROXY"

    # Also verify sync_baseline switch via ROBODIVE_MODE=sync_baseline and ROBODIVE_MAX_TURNS alias
    monkeypatch.delenv("ROBODIVE_MAX_TURNS_CAP", raising=False)
    monkeypatch.setenv("ROBODIVE_MAX_TURNS", "18")
    monkeypatch.setenv("ROBODIVE_MODE", "sync_baseline")
    icfg_sync = xpl_policy.build_robodojo_integrated_config({})
    assert icfg_sync.mode == "sync_baseline"
    assert icfg_sync.max_turns_cap == 18
    assert icfg_sync.to_duplex_config().enable_k2_double_buffer is False

    # Verify LIBERO-Pro 2.0 CLI `--set` passthrough (model, api_base, budget_s, max_turns, history_reasoning)
    from hexashell.benches.run import settings_for

    ap = build_arg_parser()
    cli_args = ap.parse_args(
        [
            "--bench", "liberopro2",
            "--task", "libero_goal_t9_S15",
            "--seed", "152",
            "--mode", "robodive_v2",
            "--dev-proxy-only",
            "--eval-tier-tag", "L1_LOCAL_27B_PROXY",
            "--out", str(tmp_path),
            "--set", "model=qwen3.8-27b-l1-proxy",
            "--set", "api_base=http://127.0.0.1:18400/v1",
            "--set", "budget_s=600",
            "--set", "max_turns=15",
            "--set", "history_reasoning=true",
        ]
    )
    icfg_cli = config_from_args(cli_args)
    sets = list(cli_args.set) + [
        f"reasoning_effort={icfg_cli.effective_reasoning_effort()}",
        "depth=false",
        "skills=false",
    ]
    s_obj = settings_for("liberopro2", cli_args.task, cli_args.config, sets)
    assert s_obj.model == "qwen3.8-27b-l1-proxy"
    assert s_obj.api_base == "http://127.0.0.1:18400/v1"
    assert s_obj.budget_s == pytest.approx(600.0)
    assert s_obj.max_turns == 15
    assert s_obj.history_reasoning is True
    assert s_obj.depth is False and s_obj.skills is False


def test_robodive_v2_gateway_error_handling_and_events_parity(monkeypatch, tmp_path: Path) -> None:
    """Fix #63-1: GatewayError in robodive_v2 writes end='gateway_error' (never 'unknown') + events parity."""
    from hexashell.runtime.episode import Settings
    from hexashell.runtime.llm import GatewayError
    from hexashell.runtime.session import Session
    from robodive_v2.duplex import streaming_gateway as sg_mod

    class _FailGatewaySession(Session):
        bench = "liberopro2"
        proxy = "hexashell.benches.liberopro2.proxy"

        def __init__(self) -> None:
            super().__init__({"task_name": "libero_goal_t9_S15", "eval_seed": 152})
            self._over = False

        def open(self, settings, rec, attach) -> None:
            pass

        def conclude(self, timeout_s: float) -> dict:
            return {"success": False, "progress": 0.0, "step": 0, "step_limit": 200}

        @property
        def over(self) -> bool:
            return self._over

        @property
        def verdict(self) -> dict:
            return {"success": False, "progress": 0.0, "step": 0, "step_limit": 200}

        def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
            return {}

        def card(self, settings) -> tuple[str, dict]:
            return "# Task card\nTest gateway error.\n", {"task": "libero_goal_t9_S15"}

        def start_pictures(self) -> list[tuple[str, np.ndarray]]:
            return [("agentview", np.zeros((32, 32, 3), dtype=np.uint8))]

        @property
        def step(self) -> int:
            return 0

        @property
        def step_limit(self) -> int:
            return 200

        @property
        def instruction(self) -> str:
            return "test"

        def over_text(self) -> str:
            return "over"

    def _boom_stream(self, *args, **kwargs):
        raise GatewayError("the gateway refused the request: 400 max_tokens too large", "refused", 400)

    monkeypatch.setattr(sg_mod.StreamingGatewayAdapter, "ask_streaming", _boom_stream)

    script_file = tmp_path / "dummy.py"
    script_file.write_text("pass\n", encoding="utf-8")

    icfg = IntegratedConfig(
        benchmark="liberopro2",
        mode="robodive_v2",
        reasoning_effort="high",
        dev_proxy_only=True,
        eval_tier_tag="L1_LOCAL_27B_PROXY",
    )
    rt = RoboDiveV2Runtime(icfg)
    settings = Settings(
        model="qwen3.8-27b-l1-proxy",
        reasoning_effort="high",
        script=str(script_file),
        stream=False,
        depth=False,
        skills=False,
    )
    bd = rt.run_episode(_FailGatewaySession(), settings, tmp_path / "gw_err_out")
    assert rt.runner.last_record_dir is not None
    res = json.loads((rt.runner.last_record_dir / "result.json").read_text(encoding="utf-8"))
    assert res["end"] == "gateway_error"
    assert any("400 max_tokens too large" in e for e in res["errors"])
    assert bd.mode == "robodive_v2"


def test_stress_liberopro2_server_expands_horizon_symmetrically(monkeypatch) -> None:
    """Fix #68: StressLiberoPro2Server expands sim.horizon & rs.horizon strictly when stress_max_steps is set."""
    from robodive_v2.eval.liberopro2_stress_server import (
        StressLiberoPro2Server,
        StressLiberoPro2Session,
        _UpstreamLiberoPro2Server,
    )

    class _DummyRS:
        horizon = 1000

    class _DummySim:
        horizon = 220
        rs = _DummyRS()

    def _fake_upstream_open(self, task, seed, size=512, init_state=0, depth=False):
        self.sim = _DummySim()
        return {"facts": {"horizon": 220}, "start": {}, "seconds": 0.1, "level": 0.0, "record": {}}

    monkeypatch.setattr(_UpstreamLiberoPro2Server, "open", _fake_upstream_open)

    srv = StressLiberoPro2Server()
    out_official = srv.open("libero_spatial_t0_D01", 152, stress_max_steps=None)
    assert srv.sim.horizon == 220
    assert out_official["facts"]["horizon"] == 220

    out_stress = srv.open("libero_spatial_t0_D01", 152, stress_max_steps=1200)
    assert srv.sim.horizon == 1200
    assert srv.sim.rs.horizon >= 1250
    assert out_stress["facts"]["horizon"] == 1200

    sess = StressLiberoPro2Session(
        {"task_name": "libero_spatial_t0_D01", "eval_seed": 152},
        python="python3",
        stress_max_steps=600,
    )
    assert sess.open_args()["stress_max_steps"] == 600


def test_live_bound_prefetch_hits_and_k2_post_motion_barrier_semantics() -> None:
    """Fix #68: late-bound live prefetch hits SAM 3 cache + K=2 allows measure->goto but guards goto->look."""
    import threading

    icfg = IntegratedConfig(
        benchmark="liberopro2",
        mode="robodive_v2",
        enable_speculative_prefetch=True,
        enable_k2_double_buffer=True,
    )
    rt = RoboDiveV2Runtime(icfg)
    rt.runner.tracker.start_episode()

    dispatch_lock = threading.RLock()
    raw_calls: List[str] = []

    def _raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        raw_calls.append(f"{name}:{args}")
        if name == "find":
            time.sleep(0.04)  # Simulate 40ms SAM 3 call
            return [{"mask_id": 1, "label": args[1]}]
        return {"ok": True}

    rt.perc_bridge.bind_dispatch(_raw_dispatch, dispatch_lock)

    # Fire mid-stream speculative prefetch, wait for it to finish, then dispatch `find`
    from robodive_v2.duplex import PrefetchRequest

    rt.perc_bridge.prefetch_perception(
        PrefetchRequest(
            request_id="pf_1",
            query="cream cheese box",
            op_kind="find",
            cam="agentview",
            frame_id=1,
            mono_ts=time.monotonic(),
        )
    )
    time.sleep(0.07)

    interceptor = DuplexDispatchInterceptor(
        _raw_dispatch,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        dispatch_lock=dispatch_lock,
    )

    # Cell A: pre-motion `find` hits prefetched SAM 3 cache -> then `goto` has NO post-motion barrier!
    res = interceptor.dispatch("find", ("agentview", "cream cheese box"), {})
    assert res == [{"mask_id": 1, "label": "cream cheese box"}]
    assert len(raw_calls) == 1  # Zero duplicate SAM 3 round-trip!
    assert interceptor.saw_settle_barrier_in_cell is True
    assert interceptor.saw_post_motion_barrier_in_cell is False

    interceptor.dispatch("goto", ((0.30, 0.0, 0.25),), {})
    assert interceptor.saw_motion_in_cell is True
    assert interceptor.saw_post_motion_barrier_in_cell is False  # K=2 allowed during measure->goto!

    # Post-motion `look` sets `saw_post_motion_barrier_in_cell` -> K=2 standby properly guarded!
    interceptor.dispatch("look", ("all",), {})
    assert interceptor.saw_post_motion_barrier_in_cell is True

    bd = rt.runner.tracker.finalize()
    assert bd.prefetch_hits == 1
    assert bd.prefetch_saved_s >= 0.02
    rt.close()


def test_responses_api_gateway_streaming_tools_usage_and_cli(monkeypatch) -> None:
    """Fix #74: OpenAI /v1/responses streaming adapter works for both sync_baseline and robodive_v2."""
    import inspect
    import httpx
    from hexashell.benches.armserver import main as serve_main
    from hexashell.runtime.episode import TOOLS
    from hexashell.runtime.llm import Gateway
    from robodive_v2.duplex import (
        DuplexConfig,
        ResponsesApiGateway,
        StreamingGatewayAdapter,
        parse_whole_responses_json,
    )
    from robodive_v2.eval import xpl_policy

    # Verify StressLiberoPro2Server serve_main call matches 2-arg signature `(argv, server)`
    sig = inspect.signature(serve_main)
    assert len(sig.parameters) == 2

    # Verify request body conversion (instructions, input_image, function_call, function_call_output, reasoning.effort)
    gw = ResponsesApiGateway(
        "http://127.0.0.1:4141/v1",
        "copilot",
        "gpt-6.2-astra",
        reasoning_effort="xhigh",
        max_tokens=4096,
        stream=True,
    )
    assert gw.url == "http://127.0.0.1:4141/v1/responses"
    messages = [
        {"role": "system", "content": "You are a robot controller."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Task card"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        },
        {
            "role": "assistant",
            "content": "Checking object.",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "python", "arguments": '{"code": "x=1"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    body = gw.body(messages, TOOLS)
    assert body["instructions"] == "You are a robot controller."
    assert body["reasoning"] == {"effort": "xhigh"}
    assert body["max_output_tokens"] == 4096
    assert body["store"] is False and body["stream"] is True
    assert body["tools"][0]["type"] == "function" and body["tools"][0]["name"] == "python"
    assert any(it.get("type") == "function_call" and it.get("call_id") == "call_1" for it in body["input"])
    assert any(it.get("type") == "function_call_output" and it.get("call_id") == "call_1" for it in body["input"])
    user_parts = body["input"][0]["content"]
    assert user_parts[1] == {"type": "input_image", "image_url": "data:image/jpeg;base64,AAAA"}

    # Verify streaming SSE over mock HTTP transport for BOTH Gateway.ask (sync_baseline) AND StreamingGatewayAdapter (v2)
    sse_events = [
        {"type": "response.reasoning_summary_text.delta", "delta": "plan move"},
        {"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "call_r1", "name": "python"}},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"code": "a = 1\\n'},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": 'b = 2\\n"}'},
        {
            "type": "response.completed",
            "response": {
                "model": "gpt-6.2-astra",
                "usage": {
                    "input_tokens": 1200,
                    "output_tokens": 80,
                    "input_tokens_details": {"cached_tokens": 900},
                    "output_tokens_details": {"reasoning_tokens": 45},
                },
            },
        },
    ]
    sse_body = "".join(f"data: {json.dumps(e)}\n\n" for e in sse_events).encode("utf-8")

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/responses")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

    gw._http = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    # 1) sync_baseline path via Gateway.ask
    reply_sync = gw.ask(messages, TOOLS, deadline=time.monotonic() + 10.0)
    assert reply_sync.finish_reason == "tool_calls"
    assert reply_sync.usage == {"prompt": 1200, "completion": 80, "cached": 900, "reasoning": 45}
    assert json.loads(reply_sync.calls[0]["function"]["arguments"])["code"] == "a = 1\nb = 2\n"

    # 2) robodive_v2 path via StreamingGatewayAdapter live deltas
    seen_deltas: List[str] = []
    adapter = StreamingGatewayAdapter(gw, config=DuplexConfig(pinned_reasoning_effort="xhigh"))
    reply_v2 = adapter.ask_streaming(
        messages,
        TOOLS,
        deadline=time.monotonic() + 10.0,
        on_tool_arg_delta=lambda idx, name, delta, ts: seen_deltas.append(delta),
    )
    assert "".join(seen_deltas) == '{"code": "a = 1\\nb = 2\\n"}'
    assert reply_v2.usage == {"prompt": 1200, "completion": 80, "cached": 900, "reasoning": 45}

    # 3) Non-streaming JSON parsing & from_hexashell_gateway conversion
    st_code, parsed_whole, err_whole = parse_whole_responses_json(
        {
            "model": "gpt-6.2-astra",
            "output": [{"type": "function_call", "call_id": "c_ns", "name": "python", "arguments": '{"code": "z=3"}'}],
            "usage": {"input_tokens": 100, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 60}},
        }
    )
    assert st_code == 200 and err_whole is None
    assert parsed_whole["usage"]["prompt_tokens_details"]["cached_tokens"] == 60

    orig_gw = Gateway("http://127.0.0.1:4141/v1", "secret_tok", "gpt-6.2-astra", reasoning_effort="high")
    wrapped_gw = ResponsesApiGateway.from_hexashell_gateway(orig_gw)
    assert wrapped_gw.url == "http://127.0.0.1:4141/v1/responses"
    assert wrapped_gw.reasoning_effort == "high"
    orig_gw.close()
    wrapped_gw.close()
    gw.close()

    # 4) CLI `--api-protocol responses` & `ROBODIVE_API_PROTOCOL=responses`
    ap = build_arg_parser()
    a = ap.parse_args(
        ["--bench", "liberopro2", "--task", "libero_goal_t9_S15", "--seed", "152", "--api-protocol", "responses", "--out", "/tmp/o"]
    )
    assert config_from_args(a).api_protocol == "responses"
    monkeypatch.setenv("ROBODIVE_API_PROTOCOL", "responses")
    assert xpl_policy.build_robodojo_integrated_config({}).api_protocol == "responses"


def test_live_sys1_hook_wiring_default_cam_and_camera_token_filter() -> None:
    """Fix #78: LiveSimSys1Hook wired into dispatch, liberopro2 default_cam='agentview', camera query filtered."""
    from robodive_v2.duplex import SpeculativePerceptionScanner

    # 1) Scanner ignores camera-name tokens as invalid `measure(...)` queries
    sc = SpeculativePerceptionScanner()
    assert sc.scan_delta("t = robot.measure('agentview')\n") == []
    assert sc.scan_delta("t = robot.measure('head')\n") == []
    intents = sc.scan_delta("t = robot.measure('red cup')\n")
    assert len(intents) == 1 and intents[0].query == "red cup"

    # 2) Default camera matches benchmark (`agentview` for liberopro2, `head` for robodojo)
    rt_lp2 = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    assert rt_lp2.perc_bridge.default_cam == "agentview"
    rt_lp2.close()

    rt_rd = RoboDiveV2Runtime(IntegratedConfig(benchmark="robodojo", mode="robodive_v2"))
    assert rt_rd.perc_bridge.default_cam == "head"
    rt_rd.close()

    # 3) LiveSimSys1Hook wired end-to-end through DuplexDispatchInterceptor on measure -> goto
    icfg = IntegratedConfig(benchmark="liberopro2", mode="robodive_v2", enable_sys1_motion_monitor=True)
    rt = RoboDiveV2Runtime(icfg)
    rt.runner.tracker.start_episode()

    img0 = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(48, 48))
    img_moved = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(58, 48))

    class _FakeCam:
        def pixel(self, xyz):
            return (48.0, 48.0)

        def on_plane(self, uvs, z):
            u, v = uvs[0]
            return [np.array([(u - 48.0) * 0.0075, -(v - 48.0) * 0.0075, z], dtype=np.float64)]

    class _FakeShot:
        def __init__(self, img):
            self.image = img
            self.camera = _FakeCam()
            self.robot = None
            self.parts = None

    class _FakeHost:
        def __init__(self):
            self.cur_img = img0

        def views(self):
            return {"agentview": _FakeShot(self.cur_img)}

        def _tcp(self):
            T = np.eye(4)
            T[:3, 3] = [0.25, 0.0, 0.35]
            return T

    class _FakeThing:
        found = True
        id = 1
        label = "bowl"
        center_xyz = (0.0, 0.0, 0.0)
        size = (0.08, 0.08, 0.05)
        top = 0.05
        on_z = 0.0
        err_mm = 2.0

    host = _FakeHost()

    def _raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "measure":
            return _FakeThing()
        if name == "goto":
            host.cur_img = img_moved  # Target shifts dynamically during goto!
            return {"ok": True}
        return {}

    interceptor = DuplexDispatchInterceptor(
        _raw_dispatch,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        on_before_dispatch=lambda op, a, kw, lk: rt.live_sys1_hook.on_before_dispatch(op, a, kw, host=host, commit_locked=lk),
        on_after_dispatch=lambda op, a, kw, r, lk: rt.live_sys1_hook.on_after_dispatch(op, a, kw, r, host=host, sim_step=10, turn_id=1, generation=0, commit_locked=lk),
    )

    interceptor.dispatch("measure", ("bowl",), {})
    interceptor.dispatch("goto", ((0.0, 0.0, 0.15),), {})
    telem = rt.live_sys1_hook.telemetry_snapshot()
    assert telem["thing_cache_recorded"] == 1
    assert telem["tracks_armed"] == 1
    assert telem["validity_checks"] == 1
    assert telem["preempt_emitted"] == 1
    rt.close()


def test_live_sys0_hook_real_urdf_segmented_preempt_and_pre_close_gate() -> None:
    """Fix #81/#82: Real URDF sys0 factories + Sys0LiveMotionHook wired into robodive_v2 (0 touch on sync_baseline)."""
    import threading
    from dataclasses import dataclass, field
    from robodive_v2.sys0.hexashell_bridge import PandaFR3URDFKinematics
    from robodive_v2.sys0.spline_planner import HexaShellArmChainAdapter

    # 1) Real URDF factories used by default (not AnalyticCartesianArmKinematics mock!)
    rt_lp2 = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    assert isinstance(rt_lp2.sys0_engine.kin_by_arm["single"], PandaFR3URDFKinematics)
    assert rt_lp2.runner.live_sys0_hook is rt_lp2.live_sys0_hook
    # Wave-3d (#161): default segmented_preempt is False (eliminates +12 step midpoint settle tax)
    assert rt_lp2.live_sys0_hook.cfg.enable_segmented_preempt is False
    rt_lp2.close()

    rt_rd = RoboDiveV2Runtime(IntegratedConfig(benchmark="robodojo", mode="robodive_v2"))
    assert isinstance(rt_rd.sys0_engine.kin_by_arm["left"], HexaShellArmChainAdapter)
    assert isinstance(rt_rd.sys0_engine.kin_by_arm["right"], HexaShellArmChainAdapter)
    rt_rd.close()

    # sync_baseline MUST NOT attach live_sys0_hook
    rt_base = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="sync_baseline"))
    assert rt_base.runner.live_sys0_hook is None
    rt_base.close()

    # 2) End-to-end 4-layer live wiring:
    #    measure -> LiveSimSys1Hook arms PureRGBMotionMonitor
    #    long goto -> Sys0LiveMotionHook segments + polls host pure-RGB -> D01 shift -> hot_swap mid-flight!
    #    gripper("close") -> Pre-Close pure-RGB check runs BEFORE commit_lock; actual gripper runs INSIDE commit_lock!
    rt = RoboDiveV2Runtime(
        IntegratedConfig(
            benchmark="liberopro2",
            mode="robodive_v2",
            enable_sys1_motion_monitor=True,
            enable_sys0_midmotion_preempt=True,
        )
    )
    # Opt-in segmented preempt for this explicit mid-flight segmentation unit test
    from dataclasses import replace as _dc_replace

    rt.live_sys0_hook.cfg = _dc_replace(rt.live_sys0_hook.cfg, enable_segmented_preempt=True)
    rt.runner.tracker.start_episode()

    img0 = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(48, 48))
    img_d01_small = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(56, 48))  # ~6cm shift -> hot_swap
    img_d01_large = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(70, 48))  # ~16.5cm shift -> abort_replan

    class _FakeCam:
        def pixel(self, xyz):
            return (48.0, 48.0)

        def on_plane(self, uvs, z):
            u, v = uvs[0]
            return [np.array([0.46 + (u - 48.0) * 0.0075, (v - 48.0) * 0.0075, z], dtype=np.float64)]

    class _FakeShot:
        def __init__(self, img):
            self.image = img
            self.camera = _FakeCam()
            self.robot = None
            self.parts = None

    class _FakeHost:
        def __init__(self):
            self.cur_img = img0
            self.tcp = [0.22, 0.0, 0.30]

        def views(self):
            return {"agentview": _FakeShot(self.cur_img)}

        def _tcp(self):
            T = np.eye(4)
            T[:3, 3] = self.tcp
            return T

    class _FakeSession:
        def __init__(self, host):
            self.host = host
            self.step = 0

    @dataclass
    class _MockMove:
        at: Tuple[float, float, float]
        steps: int = 5
        reached: bool = True
        blocked: bool = False
        dropped: bool = False
        notes: List[str] = field(default_factory=list)

    @dataclass
    class _MockState:
        at: Tuple[float, float, float]
        holding: bool = False
        step: int = 5

    @dataclass
    class _MockGrip:
        holding: bool = True
        steps: int = 4
        notes: List[str] = field(default_factory=list)

    class _FakeThing:
        found = True
        id = 1
        label = "mug"
        center_xyz = (0.46, 0.0, 0.05)
        size = (0.08, 0.08, 0.08)
        top = 0.09
        on_z = 0.0
        err_mm = 2.0

    host = _FakeHost()
    rt.runner.active_session = _FakeSession(host)
    sent_gotos: List[Tuple[float, float, float]] = []
    grip_locked_states: List[bool] = []
    lock = threading.RLock()

    def _orig_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "depth":
            raise AssertionError("depth must NEVER be called")
        if name == "measure":
            return _FakeThing()
        if name == "state":
            return _MockState(at=tuple(host.tcp), step=len(sent_gotos) * 5)
        if name == "image":
            return host.cur_img
        if name == "goto":
            tgt = tuple(float(v) for v in args[0])
            sent_gotos.append(tgt)
            host.tcp = list(tgt)
            rt.runner.active_session.step = len(sent_gotos) * 5
            # Trigger 6cm D01 shift right after segment 1!
            if len(sent_gotos) == 1:
                host.cur_img = img_d01_small
            return _MockMove(at=tgt, steps=5)
        if name == "gripper":
            grip_locked_states.append(rt.runner.safety.is_commit_locked)
            return _MockGrip(holding=True)
        if name == "wait":
            return _MockMove(at=tuple(host.tcp), steps=1)
        return None

    def _guarded_raw(name: str, args: tuple, kwargs: dict) -> Any:
        if str(name or "").strip().lower() == "gripper":
            with rt.runner.safety.guard_tier("commit_lock"):
                return _orig_dispatch(name, args, kwargs)
        return _orig_dispatch(name, args, kwargs)

    wrapped = rt.live_sys0_hook.wrap_dispatch(_guarded_raw, lock)
    interceptor = DuplexDispatchInterceptor(
        wrapped,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        on_before_dispatch=lambda op, a, kw, lk: rt.live_sys1_hook.on_before_dispatch(op, a, kw, host=host, commit_locked=lk),
        on_after_dispatch=lambda op, a, kw, r, lk: rt.live_sys1_hook.on_after_dispatch(op, a, kw, r, host=host, sim_step=10, turn_id=1, generation=rt.runner.safety.generation, commit_locked=lk),
        sys0_manages_gripper_commit_lock=True,
        dispatch_lock=lock,
    )

    # Step 1: measure tall mug (top=0.09 vs center_z=0.05 -> 4cm vertical diff!) -> populates EpisodeThingCache
    interceptor.dispatch("measure", ("mug",), {})
    # Step 1b: static tall mug (0px shift!) MUST NOT trigger false preempt despite top - center_z = 4cm!
    static_rec = rt._on_live_preempt(
        type(
            "_Sig",
            (),
            {
                "frame_id": 1,
                "generation": 0,
                "mono_ts": 1.0,
                "kind": "target_moved",
                "arm": "single",
                "anchor_id": "mug",
                "displacement_m": 0.04,
                "delta_xyz_m": (0.0, 0.0, 0.04),
                "new_target_xyz": (0.46, 0.0, 0.09),
                "occluded": False,
                "obstacle_aabb_world": None,
                "obstacle_provenance": "pure_rgb_triangulation",
                "confidence": 0.99,
            },
        )()
    )
    assert static_rec is not None and static_rec.accepted is False and "planar_disp" in static_rec.reason
    # Step 2: long-range goto (24cm) -> segmented into >=2 legs, polls pure RGB mid-flight, detects 6cm D01, hot-swaps preserving Z=0.30!
    mv = interceptor.dispatch("goto", ((0.46, 0.0, 0.30),), {})
    assert rt.live_sys0_hook.stats["segmented_gotos"] == 1
    assert rt.live_sys0_hook.stats["midmotion_rgb_polls"] >= 1
    assert rt.live_sys0_hook.stats["midmotion_hot_swaps"] >= 1
    assert len(sent_gotos) >= 2
    assert abs(sent_gotos[-1][0] - 0.52) < 0.015  # chased +6cm X shift!
    assert abs(sent_gotos[-1][2] - 0.30) < 1e-6   # preserved Z=0.30 hover clearance!
    assert any("hot_swap" in n for n in mv.notes)

    # Step 3: gripper("close") when clean -> actually runs INSIDE commit_lock!
    host.cur_img = img0
    rt.motion_monitor.reset()
    interceptor.dispatch("gripper", ("close",), {})
    assert grip_locked_states == [True]

    # Step 4: gripper("close") when target abruptly jumps >=12cm right before close -> Pre-Close gate intercepts BEFORE commit_lock!
    interceptor.dispatch("measure", ("mug",), {})
    rt.motion_monitor.start_tracking(
        anchor_id="mug_preclose",
        cam="agentview",
        rgb=img0,
        target_xyz=(0.46, 0.0, 0.05),
        ref_uv=(48.0, 48.0),
        plane_z=0.05,
        arm="single",
        tcp_xyz=tuple(host.tcp),
    )
    host.cur_img = img_d01_large
    g_res = interceptor.dispatch("gripper", ("close",), {})
    assert rt.live_sys0_hook.stats["pre_commit_intercepts"] == 1
    assert len(grip_locked_states) == 1  # gripper("close") was intercepted, NOT executed!
    assert any("pre_commit_gate" in n for n in g_res.notes)

    rt.runner.active_session = None
    rt.close()


def test_wave2_semicolon_ast_point_prompt_prefetch_k2_barrier_guard_and_d01_preclose_chase() -> None:
    """Wave-2 (#97-#105): `;` streaming split, point-prompt prefetch, K=2 barrier gate, and D01 Pre-Close JIT chase."""
    import threading
    from dataclasses import dataclass, field
    from robodive_v2.duplex.stream_ast import (
        IncrementalASTStreamSplitter,
        code_has_post_motion_barrier,
        decode_point_query,
        encode_point_query,
    )

    # 1) Top-level semicolon `;` incremental streaming split + point-prompt intent detection
    sp = IncrementalASTStreamSplitter()
    stmts1, ints1 = sp.feed("b=robot.measure(('agentview',(384,300))); ")
    assert len(stmts1) == 1 and "384" in stmts1[0].code
    assert len(ints1) == 1 and ints1[0].op_kind == "measure"
    assert decode_point_query(ints1[0].query) == ("agentview", (384, 300))

    stmts2, ints2 = sp.feed("p=robot.measure(('agentview',(395,368))); print('a;b'); ")
    assert len(stmts2) == 2
    assert "395" in stmts2[0].code and "print('a;b')" in stmts2[1].code
    assert len(ints2) == 1 and decode_point_query(ints2[0].query) == ("agentview", (395, 368))

    # Compound one-liner MUST NOT split on `;` before newline/finalize!
    stmts3, _ = sp.feed("if True: x = 1; y = 2")
    assert stmts3 == []
    tail = sp.finalize()
    assert len(tail) == 1 and "if True: x = 1; y = 2" in tail[0].code

    # 2) K=2 look-ahead AST post-motion barrier guard
    assert code_has_post_motion_barrier("print(robot.goto((0.6,0.16,0.14))); robot.look('all',tile=True)") is True
    assert code_has_post_motion_barrier("print(robot.goto((0.6,0.16,0.14))); print(robot.measure(b))") is True
    assert code_has_post_motion_barrier("b=robot.measure(('agentview',(384,300))); print(robot.goto((0.6,0.16,0.14)))") is False
    assert code_has_post_motion_barrier("robot.goto((0.6,0.16,0.14)); print('done')") is False

    # 3) Live-bound point-prompt `measure(('agentview', (384, 300)))` speculative prefetch hit!
    rt_pf = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    rt_pf.runner.tracker.start_episode()
    lock_pf = threading.RLock()
    measure_args_seen: List[Any] = []

    def _raw_pf(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "measure":
            time.sleep(0.02)
            measure_args_seen.append(args[0])
            return {"id": 1, "center": (0.60, 0.20, 0.03)}
        return {}

    rt_pf.perc_bridge.bind_dispatch(_raw_pf, lock_pf)
    from robodive_v2.duplex.contracts import PrefetchRequest

    pt_q = encode_point_query("agentview", 384, 300)
    rt_pf.perc_bridge.prefetch_perception(
        PrefetchRequest(request_id="pt1", query=pt_q, op_kind="measure", cam="agentview", frame_id=1, mono_ts=time.monotonic())
    )
    time.sleep(0.06)
    inter_pf = DuplexDispatchInterceptor(
        _raw_pf,
        config=rt_pf.duplex_cfg,
        safety=rt_pf.runner.safety,
        tracker=rt_pf.runner.tracker,
        sys1_perception=rt_pf.perc_bridge,
        dispatch_lock=lock_pf,
    )
    res_pt = inter_pf.dispatch("measure", (("agentview", (384, 300)),), {})
    assert res_pt["id"] == 1
    assert measure_args_seen == [("agentview", (384, 300))]  # Only called ONCE (prefetch hit!)
    bd_pf = rt_pf.runner.tracker.finalize()
    assert bd_pf.prefetch_hits == 1 and bd_pf.prefetch_saved_s >= 0.015
    rt_pf.close()

    # 4) Exact D01 T3 scenario: non-segmented vertical descent goto -> bowl shifts +8.25cm at end of descent ->
    #    immediately followed by gripper('close') -> Pre-Close JIT hot_swap chases in SAME turn (`pre_commit_chase_swaps==1`)!
    rt = RoboDiveV2Runtime(
        IntegratedConfig(
            benchmark="liberopro2",
            mode="robodive_v2",
            enable_sys1_motion_monitor=True,
            enable_sys0_midmotion_preempt=True,
        )
    )
    # Opt-in segmented preempt for this explicit mid-flight segmentation unit test
    from dataclasses import replace as _dc_replace

    rt.live_sys0_hook.cfg = _dc_replace(rt.live_sys0_hook.cfg, enable_segmented_preempt=True)
    rt.runner.tracker.start_episode()

    img0 = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(48, 48))
    img_d01_8cm = _make_textured_rgb_with_patch(96, 96, patch_center_uv=(59, 48))  # 11px * 7.5mm = 8.25cm!

    class _FakeCam:
        def pixel(self, xyz):
            return (48.0, 48.0)

        def on_plane(self, uvs, z):
            u, v = uvs[0]
            return [np.array([0.596 + (u - 48.0) * 0.0075, 0.159 + (v - 48.0) * 0.0075, z], dtype=np.float64)]

    class _FakeShot:
        def __init__(self, img):
            self.image = img
            self.camera = _FakeCam()
            self.robot = None
            self.parts = None

    class _FakeHost:
        def __init__(self):
            self.cur_img = img0
            self.tcp = [0.596, 0.159, 0.138]

        def views(self):
            return {"agentview": _FakeShot(self.cur_img)}

        def _tcp(self):
            T = np.eye(4)
            T[:3, 3] = self.tcp
            return T

    class _FakeSession:
        def __init__(self, host):
            self.host = host
            self.step = 50

    @dataclass
    class _MockMove:
        at: Tuple[float, float, float]
        steps: int = 10
        reached: bool = True
        blocked: bool = False
        dropped: bool = False
        notes: List[str] = field(default_factory=list)

    @dataclass
    class _MockState:
        at: Tuple[float, float, float]
        holding: bool = False
        step: int = 50

    @dataclass
    class _MockGrip:
        holding: bool = True
        steps: int = 10
        notes: List[str] = field(default_factory=list)

    class _FakeThing:
        found = True
        id = 1
        label = "bowl"
        center_xyz = (0.596, 0.159, 0.032)
        size = (0.10, 0.10, 0.023)
        top = 0.043
        on_z = 0.020
        err_mm = 2.0

    host = _FakeHost()
    rt.runner.active_session = _FakeSession(host)
    sent_gotos: List[Tuple[float, float, float]] = []
    grip_pos_at_close: List[Tuple[float, float, float]] = []
    lock = threading.RLock()

    def _orig_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "measure":
            return _FakeThing()
        if name == "state":
            return _MockState(at=tuple(host.tcp), step=50 + len(sent_gotos) * 10)
        if name == "image":
            return host.cur_img
        if name == "goto":
            tgt = tuple(float(v) for v in args[0])
            sent_gotos.append(tgt)
            host.tcp = list(tgt)
            rt.runner.active_session.step = 50 + len(sent_gotos) * 10
            if len(sent_gotos) == 1:
                host.cur_img = img_d01_8cm  # D01 bowl shifts +8.25cm right as descent finishes!
            return _MockMove(at=tgt)
        if name == "gripper":
            grip_pos_at_close.append(tuple(host.tcp))
            return _MockGrip(holding=True)
        return None

    def _guarded_raw(name: str, args: tuple, kwargs: dict) -> Any:
        if str(name or "").strip().lower() == "gripper":
            with rt.runner.safety.guard_tier("commit_lock"):
                return _orig_dispatch(name, args, kwargs)
        return _orig_dispatch(name, args, kwargs)

    wrapped = rt.live_sys0_hook.wrap_dispatch(_guarded_raw, lock)
    interceptor = DuplexDispatchInterceptor(
        wrapped,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
        sys1_perception=rt.perc_bridge,
        on_before_dispatch=lambda op, a, kw, lk: rt.live_sys1_hook.on_before_dispatch(op, a, kw, host=host, commit_locked=lk),
        on_after_dispatch=lambda op, a, kw, r, lk: rt.live_sys1_hook.on_after_dispatch(
            op, a, kw, r, host=host, sim_step=rt.runner.active_session.step, turn_id=3, generation=rt.runner.safety.generation, commit_locked=lk
        ),
        sys0_manages_gripper_commit_lock=True,
        dispatch_lock=lock,
    )

    interceptor.dispatch("measure", ("bowl",), {})
    # Pure vertical descent (11.8cm, horiz=0): MUST NOT be segmented!
    interceptor.dispatch("goto", ((0.596, 0.159, 0.020),), {})
    assert rt.live_sys0_hook.stats["segmented_gotos"] == 0
    assert len(sent_gotos) == 1
    # Immediately next statement: gripper('close') consumes pending D01 receipt -> lifts +5cm, slides +8.25cm, descends, closes!
    g_out = interceptor.dispatch("gripper", ("close",), {})
    assert rt.live_sys0_hook.stats["pre_commit_chase_swaps"] == 1
    assert len(grip_pos_at_close) == 1
    assert abs(grip_pos_at_close[0][0] - (0.596 + 0.0825)) < 0.015  # Closed directly on shifted bowl!
    assert abs(grip_pos_at_close[0][2] - 0.020) < 1e-6
    assert any("pre_commit_chase" in n for n in g_out.notes)

    # 5) RoboDojo two_hands routing: ON by default in robodive_v2, strictly OFF in sync_baseline!
    from robodive_v2.eval import xpl_policy

    cfg_rd_v2 = xpl_policy.build_robodojo_integrated_config({"robodive_mode": "robodive_v2"})
    assert cfg_rd_v2.effective_robodojo_two_hands() is True
    cfg_rd_sync = xpl_policy.build_robodojo_integrated_config({"robodive_mode": "sync_baseline", "robodive_two_hands": "1"})
    assert cfg_rd_sync.effective_robodojo_two_hands() is False

    rt.runner.active_session = None
    rt.close()


def test_wave3_semicolon_leading_space_chunk_boundaries_and_jev_k2_gate() -> None:
    """Wave-3 (#123/#126): Zero `SyntaxError: unexpected indent` across any `;` chunk split + JEV-gated K=2."""
    import ast
    from robodive_v2.duplex.stream_ast import (
        IncrementalASTStreamSplitter,
        code_has_post_motion_barrier,
        code_has_post_motion_measure_or_find,
    )

    # 1) Exact failing real-Astra cells from Wave-2 (`l2_astra_lp2_48_v2_w2`):
    real_cells = [
        "c=robot.measure('cream cheese'); print(c)\nb=robot.measure('basket'); print(b)\nrobot.look('all',tile=True)",
        "bm=robot.find('agentview',at=(334,300))[0]; pm=robot.find('agentview',at=(390,365))[0]; print(bm,pm); b=robot.measure(bm)",
        "x,y,_=book.center\nm=robot.goto((x,y,.084),pitch=90,yaw=book.grip_yaw); print(m)\nif m.ok:\n g=robot.gripper('close');print(g)\n if g.holding:\n  print(robot.goto((x,y,.27)))\nrobot.look('all',tile=True)",
        "b=robot.measure(('agentview',(384,300)));  \t  p=robot.measure(('agentview',(395,368)));   print(b);  ",
    ]
    # Test BOTH exact split right after `;` AND 1-char-at-a-time streaming!
    for cell in real_cells:
        # Split immediately after every `;` (the exact worst-case boundary!)
        chunks: List[str] = []
        buf = ""
        for ch in cell:
            buf += ch
            if ch == ";":
                chunks.append(buf)
                buf = ""
        if buf:
            chunks.append(buf)

        sp = IncrementalASTStreamSplitter()
        emitted: List[str] = []
        for ch_chunk in chunks:
            stmts, _ = sp.feed(ch_chunk)
            emitted.extend(s.code for s in stmts)
        emitted.extend(s.code for s in sp.finalize())
        assert len(emitted) >= 1
        for stmt_code in emitted:
            ast.parse(stmt_code, "<test>", "exec")  # MUST NEVER raise SyntaxError: unexpected indent!

        # 1-char streaming
        sp_char = IncrementalASTStreamSplitter()
        emitted_c: List[str] = []
        for ch in cell:
            stmts, _ = sp_char.feed(ch)
            emitted_c.extend(s.code for s in stmts)
        emitted_c.extend(s.code for s in sp_char.finalize())
        assert len(emitted_c) >= 1
        for stmt_code in emitted_c:
            ast.parse(stmt_code, "<test_char>", "exec")

    # 2) Wave-3 JEV K=2 barrier classification (`D/E` goto+look allowed under JEV; `C` goto+measure blocked)
    assert code_has_post_motion_barrier("print(robot.goto((.6,.16,.14))); robot.look('all')") is True
    assert code_has_post_motion_measure_or_find("print(robot.goto((.6,.16,.14))); robot.look('all')") is False
    assert code_has_post_motion_measure_or_find("print(robot.goto((.6,.16,.14))); print(robot.measure(b)); robot.look('all')") is True

    # 3) LiveSimSys1Hook receives sys1_verifier from RoboDiveV2Runtime for Wave-3 JEV-gated K=2
    rt_jev = RoboDiveV2Runtime(
        IntegratedConfig(
            benchmark="liberopro2",
            mode="robodive_v2",
            enable_sys1_jev_verify=True,
        )
    )
    assert rt_jev.live_sys1_hook.sys1_verifier is rt_jev.sys1_verifier
    rt_jev.close()


def test_wave3c_terminal_fk_and_layer0_proprio_k2_gate() -> None:
    """Wave-3c (#147/#148): multi-goto terminal FK + 0ms Layer-0 proprioceptive & FrameValidityGate K=2 swap gate."""
    from dataclasses import dataclass, field
    from robodive_v2.duplex.stream_ast import estimate_cell_terminal_fk

    # 1) Terminal FK estimation on multi-goto grasp+lift cells (prevents false FK drift discard!)
    code_lift = (
        "m=robot.goto((0.597, 0.155, 0.018)); print(m)\n"
        "g=robot.gripper('close')\n"
        "if g.holding: print(robot.goto((0.597, 0.155, 0.086)))\n"
        "robot.look('all', tile=True)\n"
    )
    tfk = estimate_cell_terminal_fk(code_lift, {"at": (0.597, 0.155, 0.018)})
    assert tfk["at"] == (0.597, 0.155, 0.086)

    code_rel = "robot.goto((0.60, 0.20, 0.02)); robot.gripper('close'); robot.goto(by=(0.0, 0.0, 0.07))"
    tfk_rel = estimate_cell_terminal_fk(code_rel, {"at": (0.60, 0.20, 0.02)})
    assert abs(tfk_rel["at"][2] - 0.09) < 1e-6

    # 2) DuplexDispatchInterceptor tracks proprioceptive motion cleanliness (`blocked`, `reached=False`, `short of target`)
    @dataclass
    class _Mv:
        reached: bool = True
        blocked: bool = False
        dropped: bool = False
        notes: List[str] = field(default_factory=list)

    rt = RoboDiveV2Runtime(IntegratedConfig(benchmark="liberopro2", mode="robodive_v2"))
    rt.runner.tracker.start_episode()

    mv_clean = _Mv(reached=True, blocked=False, notes=[])
    mv_short = _Mv(reached=True, blocked=False, notes=["Move: short of target by 18mm"])
    mv_blocked = _Mv(reached=False, blocked=True, notes=["blocked"])
    seq = [mv_clean, mv_short, mv_blocked, mv_clean]
    idx = [0]

    def _raw(name: str, args: tuple, kwargs: dict) -> Any:
        if name == "goto":
            r = seq[idx[0]]
            idx[0] += 1
            return r
        return {}

    inter = DuplexDispatchInterceptor(
        _raw,
        config=rt.duplex_cfg,
        safety=rt.runner.safety,
        tracker=rt.runner.tracker,
    )
    inter.reset_cell_flags()
    inter.dispatch("goto", ((0.5, 0.1, 0.2),), {})
    assert inter.last_motion_clean is True

    inter.reset_cell_flags()
    inter.dispatch("goto", ((0.5, 0.1, 0.2),), {})
    assert inter.last_motion_clean is False  # `short of target` caught!

    inter.reset_cell_flags()
    inter.dispatch("goto", ((0.5, 0.1, 0.2),), {})
    assert inter.last_motion_clean is False  # `blocked=True` caught!

    # 3) RoboDojo bimanual `R.Status(arms={'left': ArmStatus, 'right': ArmStatus})` FK + holding extraction
    from hexashell.robot.results import ArmStatus, Status

    rd_status = Status(
        step=25,
        step_limit=400,
        arms={
            "left": ArmStatus("left", (-0.25, -0.10, 0.88), (90.0, 0.0, 0.0), 1.0, 1.0, False, (0.0,) * 6, 0.1, 5.0),
            "right": ArmStatus("right", (0.28, -0.12, 0.85), (90.0, -15.0, 0.0), 0.2, 0.0, True, (0.0,) * 6, 0.2, 10.0),
        },
    )
    inter.reset_cell_flags()
    inter.dispatch("goto", ("right", (0.28, -0.12, 0.85)), {})
    assert inter.last_motion_arm == "right"
    arms_map = rd_status.arms
    pick_arm = inter.last_motion_arm if inter.last_motion_arm in arms_map else next(iter(arms_map.keys()))
    assert pick_arm == "right"
    assert arms_map[pick_arm].at == (0.28, -0.12, 0.85)
    assert arms_map[pick_arm].holding is True

    rt.close()


def test_wave3d_k2_no_double_swap_and_reject_read_only_standby() -> None:
    """Wave-3d (#157): prevent in-flight await double-swap race & reject pure read-only K=2 standbys."""
    from robodive_v2.duplex.contracts import DuplexConfig
    from robodive_v2.duplex.double_buffer import DoubleBufferCoordinator
    from robodive_v2.duplex.latency_tracker import LatencyBreakdownTracker
    from robodive_v2.duplex.safety_boundary import SafetyBoundaryController
    from robodive_v2.duplex.stream_ast import code_is_read_only_observation
    from robodive_v2.duplex.streaming_gateway import StreamingReply

    # 1) Read-only standby filter: rejects pure state/look/print, accepts robot motion & REPL helpers!
    assert code_is_read_only_observation("print(robot.state()); print(robot.task); robot.look('all', tile=True)") is True
    assert code_is_read_only_observation("robot.goto((0.5, 0.1, 0.2), dry_run=True); print('ok')") is True
    assert code_is_read_only_observation("print(robot.goto((0.71, 0.15, 0.08))); robot.gripper('open')") is False
    assert code_is_read_only_observation("place(R, 1, 0, high=0.827); robot.look('right_wrist')") is False

    cfg = DuplexConfig(mode="robodive_v2")
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()
    db = DoubleBufferCoordinator(cfg, safety, tracker)

    # 2) In-flight await MUST NOT leave `_standby` populated (zero double-swap!)
    def _slow_planner(msgs, fk, fb, cancel_ev):
        time.sleep(0.04)
        rep = StreamingReply(
            text="",
            calls=[{"id": "c_k2", "type": "function", "function": {"name": "python", "arguments": '{"code": "robot.goto((0.7,0.1,0.1))"}'}}],
            finish_reason="tool_calls",
            usage={"prompt": 100, "completion": 20, "cached": 50, "reasoning": 0},
            seconds=0.04,
        )
        return "robot.goto((0.7,0.1,0.1))", rep, []

    ok, _ = db.spawn_standby(
        planner_fn=_slow_planner,
        messages_snapshot=[{"role": "user", "content": "hi"}],
        predicted_start_fk={"at": (0.6, 0.1, 0.1)},
        remaining_est_s=2.0,
        progress_frac=0.5,
    )
    assert ok is True
    # Immediately await while worker is STILL in-flight (reproduces the exact #157 race!)
    dec1 = db.await_and_validate_swap({"at": (0.6, 0.1, 0.1)}, cell_ok=True)
    assert dec1.accepted is True and dec1.candidate is not None
    # Critical: `_standby` MUST be cleared — `has_standby_or_inflight` MUST be False!
    assert db.has_standby_or_inflight is False
    dec2 = db.await_and_validate_swap({"at": (0.6, 0.1, 0.1)}, cell_ok=True)
    assert dec2.accepted is False and dec2.reason == "no_standby_candidate"

    # 3) Pure read-only standby reply MUST be rejected cleanly (returns no_standby_candidate)
    def _ro_planner(msgs, fk, fb, cancel_ev):
        rep = StreamingReply(
            text="",
            calls=[{"id": "c_ro", "type": "function", "function": {"name": "python", "arguments": '{"code": "print(robot.state()); robot.look(\'all\')"}'}}],
            finish_reason="tool_calls",
            usage={"prompt": 100, "completion": 20, "cached": 50, "reasoning": 0},
            seconds=0.01,
        )
        return "print(robot.state()); robot.look('all')", rep, []

    ok_ro, _ = db.spawn_standby(
        planner_fn=_ro_planner,
        messages_snapshot=[{"role": "user", "content": "hi"}],
        predicted_start_fk={"at": (0.6, 0.1, 0.1)},
        remaining_est_s=2.0,
        progress_frac=0.5,
    )
    assert ok_ro is True
    dec_ro = db.await_and_validate_swap({"at": (0.6, 0.1, 0.1)}, cell_ok=True)
    assert dec_ro.accepted is False and dec_ro.reason == "no_standby_candidate"
    db.close()











