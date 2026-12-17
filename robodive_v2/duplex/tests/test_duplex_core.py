"""Comprehensive CPU unit tests for RoboDive v2 System-2 Full-Duplex Streaming Core."""

from __future__ import annotations

from concurrent.futures import Future
import json
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pytest

from robodive_v2.duplex import (
    ComplianceError,
    DisturbanceEvent,
    DoubleBufferCoordinator,
    DryRunReport,
    DuplexConfig,
    DuplexDispatchInterceptor,
    DuplexEpisodeRunner,
    FrameObsSnapshot,
    IncrementalASTStreamSplitter,
    IncrementalJsonCodeExtractor,
    JevVerdict,
    LatencyBreakdownTracker,
    PreemptReceipt,
    PrefetchRequest,
    PrefetchResult,
    RealtimeHoldStillTicker,
    ReplayMockStreamer,
    SafetyBoundaryController,
    SimulationClockRedlineError,
    StatementExecOutcome,
    StreamTraceRecorder,
    StreamedCellExecutor,
    StreamingGatewayAdapter,
    StreamingReply,
    build_k2_standby_messages_snapshot,
    classify_call_safety,
    validate_openai_message_sequence,
    validate_provenance,
)


class FakeClock:
    """Deterministic monotonic fake clock for microsecond-accurate accounting tests."""

    def __init__(self, start: float = 100.0) -> None:
        self._now = float(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, dt_s: float) -> float:
        with self._lock:
            self._now += float(dt_s)
            return self._now


# ---------------------------------------------------------------------------
# 1. Contracts, Provenance, Zero-Depth & Policy Compliance Guards
# ---------------------------------------------------------------------------
def test_provenance_and_zero_depth_guards() -> None:
    assert validate_provenance("pure_rgb_fk") == "pure_rgb_fk"
    assert validate_provenance("pure_rgb_triangulation") == "pure_rgb_triangulation"
    assert validate_provenance("pure_rgb_visual_hull") == "pure_rgb_visual_hull"

    for bad in ("sim_depth", "sim_gt", "oracle", "mujoco_gt", ""):
        with pytest.raises(ComplianceError):
            validate_provenance(bad)

    # FrameObsSnapshot blocks depth / oracle keys fail-closed
    ok_snap = FrameObsSnapshot(
        frame_id=1,
        mono_ts=1.0,
        sim_step=10,
        rgb_by_cam={"head": "rgb_array"},
        fk_state={"at": (0.1, 0.2, 0.3)},
    )
    assert ok_snap.timestamp_s == 1.0

    with pytest.raises(ComplianceError):
        FrameObsSnapshot(frame_id=2, mono_ts=2.0, sim_step=11, rgb_by_cam={"head_depth": "bad"})

    with pytest.raises(ComplianceError):
        FrameObsSnapshot(frame_id=3, mono_ts=3.0, sim_step=12, fk_state={"oracle_state": {}})

    # DisturbanceEvent blocks non-RGB obstacle provenance
    with pytest.raises(ComplianceError):
        DisturbanceEvent(
            event_id=1,
            generation=0,
            frame_id=1,
            mono_ts=1.0,
            kind="sudden_obstacle",
            obstacle_aabb_world=(0, 0, 0, 1, 1, 1),
            obstacle_provenance="sim_gt",
        )


def test_config_effort_pin_and_clock_mode_validation() -> None:
    cfg = DuplexConfig(pinned_model="gpt-6.2-astra", pinned_reasoning_effort="xhigh")
    cfg.validate_compliance(active_model="gpt-6.2-astra", active_effort="xhigh")

    with pytest.raises(ComplianceError):
        cfg.validate_compliance(active_model="gpt-6.2-astra", active_effort="high")

    with pytest.raises(ComplianceError):
        cfg.validate_compliance(active_model="gpt-4o-mini", active_effort="xhigh")

    cfg_stress = DuplexConfig.from_env_and_dict(
        {"mode": "sync_baseline", "clock_mode": "realtime_hold_still_20hz"}
    )
    assert cfg_stress.mode == "sync_baseline"
    assert cfg_stress.clock_mode == "realtime_hold_still_20hz"

    with pytest.raises(ValueError):
        DuplexConfig.from_env_and_dict({"clock_mode": "invalid_clock"})


# ---------------------------------------------------------------------------
# 2. Incremental JSON Code Extraction & AST Statement Splitting
# ---------------------------------------------------------------------------
def test_incremental_json_code_extractor_fragmented_escapes() -> None:
    source = 'x = robot.measure("red \\"cup\\"")\ny = "tab\\there\\u0021"\nprint(x, y)\n'
    raw_json = json.dumps({"extra": [1, {"nested": "ok"}], "code": source})

    ext = IncrementalJsonCodeExtractor()
    reconstructed = []
    # Feed in awkward 3-char chunks to stress escape & unicode boundaries
    for i in range(0, len(raw_json), 3):
        reconstructed.append(ext.feed(raw_json[i : i + 3]))

    assert ext.finished
    assert "".join(reconstructed) == source
    assert ext.full_code == source


def test_incremental_ast_splitter_simple_multiline_and_compound() -> None:
    clock = FakeClock(10.0)
    splitter = IncrementalASTStreamSplitter(clock=clock)

    # 1) Simple statement emits immediately on newline
    stmts, intents = splitter.feed('t = robot.measure("red cup")\n')
    assert len(stmts) == 1
    assert stmts[0].ast_kind == "Assign"
    assert stmts[0].safety_tier == "sync_settle_barrier"
    assert stmts[0].suppress_expr_repr is True
    assert len(intents) == 1
    assert intents[0].op_kind == "measure" and intents[0].query == "red cup"

    # 2) Multiline call with brackets + triple-quoted string MUST NOT split prematurely
    clock.advance(0.1)
    s_part1, _ = splitter.feed('msg = """line 1\nline 2"""\n')
    assert len(s_part1) == 1
    assert s_part1[0].ast_kind == "Assign"

    s_open, _ = splitter.feed("robot.goto(\n    'left',\n")
    assert s_open == []  # Still inside parens!
    s_close, _ = splitter.feed("    (0.1, 0.2, 0.9),\n    pitch=90,\n)\n")
    assert len(s_close) == 1
    assert s_close[0].has_motion is True
    assert s_close[0].safety_tier == "async_cruise"

    # 3) Compound `if / elif / else` holds until next col-0 non-continuation statement
    s1, _ = splitter.feed("if t is not None:\n")
    assert s1 == []
    s2, _ = splitter.feed("    x = 1\n")
    assert s2 == []
    s3, _ = splitter.feed("elif False:\n    x = 2\n")
    assert s3 == []
    s4, _ = splitter.feed("else:\n    x = 3\n")
    assert s4 == []
    # Next col-0 statement flushes the entire if/elif/else block AND emits itself!
    s5, _ = splitter.feed("x + 1\n")
    assert len(s5) == 2
    assert s5[0].ast_kind == "If"
    assert s5[1].ast_kind == "Expr"

    # 4) Final trailing expression without newline flushes on finalize with suppress_expr_repr=False
    s6, _ = splitter.feed("x * 2")
    assert s6 == []
    tail = splitter.finalize()
    assert len(tail) == 1
    assert tail[0].is_final is True
    assert tail[0].suppress_expr_repr is False


def test_speculative_perception_suppressed_after_motion() -> None:
    splitter = IncrementalASTStreamSplitter()

    # Pre-motion dry_run does NOT block speculative prefetch
    _, intents0 = splitter.feed("robot.goto('left', (0.1, 0.2, 0.9), dry_run=True)\n")
    assert intents0 == []
    assert splitter.scanner.motion_barrier_active is False

    # Pre-motion find & measure trigger immediately even before newline!
    _, intents1 = splitter.feed('m = robot.find("head", "blue mug")')
    assert len(intents1) == 1
    assert intents1[0].op_kind == "find"
    assert intents1[0].cam == "head"
    assert intents1[0].query == "blue mug"

    # Real motion activates barrier -> post-motion measure MUST NOT prefetch stale pre-motion frame!
    _, intents2 = splitter.feed('\nrobot.goto("left", (0.2, 0.2, 0.85))\n')
    assert intents2 == []
    assert splitter.scanner.motion_barrier_active is True

    _, intents3 = splitter.feed('after = robot.measure("green bowl")\n')
    assert intents3 == []


# ---------------------------------------------------------------------------
# 3. Tiered Safety Boundary (`commit_lock` & `sync_settle_barrier`)
# ---------------------------------------------------------------------------
def test_safety_tier_classification_protects_d01_and_commit() -> None:
    fk = {"left": {"at": (0.0, 0.0, 0.90)}}
    # Long pre-grasp approach (>= 5 cm, non-contact) MUST be async_cruise (catchable for D01!)
    assert (
        classify_call_safety("goto", ("left", (0.20, 0.0, 0.90)), {"contact": False}, current_fk=fk)
        == "async_cruise"
    )
    # Short terminal travel (< 5 cm) -> commit_lock
    assert (
        classify_call_safety("goto", ("left", (0.02, 0.0, 0.90)), {}, current_fk=fk)
        == "commit_lock"
    )
    # Vertical plunge descent -> commit_lock
    assert (
        classify_call_safety("goto", ("left", None), {"by": (0.0, 0.0, -0.04)}, current_fk=fk)
        == "commit_lock"
    )
    # Contact, gentle, gripper, arc -> commit_lock
    assert classify_call_safety("goto", ("left", (0.3, 0, 0.9)), {"contact": True}, current_fk=fk) == "commit_lock"
    assert classify_call_safety("goto", ("left", (0.3, 0, 0.9)), {"gentle": True}, current_fk=fk) == "commit_lock"
    assert classify_call_safety("gripper", ("left", "close"), {}) == "commit_lock"
    assert classify_call_safety("arc", ((0.1, 0.1, 0.8), 45), {}) == "commit_lock"
    # Perception -> sync_settle_barrier
    assert classify_call_safety("measure", ("red cup",), {}) == "sync_settle_barrier"
    assert classify_call_safety("find", ("head", "red cup"), {}) == "sync_settle_barrier"


def test_commit_lock_defers_preempt_and_settle_barrier_blocks_stale_and_heartbeat() -> None:
    clock = FakeClock(50.0)
    safety = SafetyBoundaryController(DuplexConfig(), clock=clock)

    ev_move = DisturbanceEvent(
        event_id=1,
        generation=0,
        frame_id=5,
        mono_ts=clock(),
        kind="target_moved",
        displacement_m=0.15,
    )
    ev_stop = DisturbanceEvent(
        event_id=2,
        generation=0,
        frame_id=6,
        mono_ts=clock(),
        kind="hard_stop",
    )

    with safety.guard_tier("commit_lock"):
        assert safety.is_commit_locked is True
        # K=2 standby blocked during commit_lock
        ok_k2, why = safety.can_launch_k2_standby(remaining_est_s=3.0, progress_frac=0.5)
        assert ok_k2 is False and why == "commit_lock_active"

        # target_moved MUST be deferred during commit_lock
        dec1 = safety.evaluate_preempt(ev_move)
        assert dec1.allow_immediate is False
        assert dec1.deferred_commit_lock is True
        assert safety.commit_lock_deferrals == 1

        # hard_stop MUST still pass for safety braking
        dec2 = safety.evaluate_preempt(ev_stop)
        assert dec2.allow_immediate is True
        assert dec2.deferred_commit_lock is False

    # Exiting commit_lock releases deferred events cleanly
    assert safety.is_commit_locked is False
    drained = safety.drain_deferred_events()
    assert len(drained) == 1 and drained[0].event_id == 1

    # Single-frame sync_settle_barrier rejects stale pre-motion frames AND heartbeat frames
    safety.record_motion_completed(frame_id=10)
    frames = iter(
        [
            FrameObsSnapshot(frame_id=10, mono_ts=51.0, sim_step=100, is_heartbeat=False),  # stale
            FrameObsSnapshot(frame_id=11, mono_ts=51.1, sim_step=101, is_heartbeat=True),   # heartbeat!
            FrameObsSnapshot(frame_id=12, mono_ts=51.2, sim_step=102, is_heartbeat=False),  # fresh settled!
        ]
    )
    current = [next(frames)]

    def _step() -> FrameObsSnapshot:
        clock.advance(0.05)
        current[0] = next(frames)
        return current[0]

    settled = safety.acquire_settle_barrier(lambda: current[0], settle_step_fn=_step)
    assert settled.frame_id == 12
    assert settled.is_heartbeat is False


# ---------------------------------------------------------------------------
# 4. Transparent Latency Conservation Law & Simulation Clock Redline
# ---------------------------------------------------------------------------
def test_latency_conservation_law_and_clock_redline_enforcement() -> None:
    clock = FakeClock(0.0)
    tracker = LatencyBreakdownTracker(mode="robodive_v2", clock_mode="official_stepped", clock=clock)
    tracker.start_episode()

    # Turn 1 initial cloud wait (empty queue -> 100% billed!)
    with tracker.span("cloud_wait"):
        clock.advance(4.0)
        tracker.record_first_turn_ttft(3.5)
        # Streaming liftoff at t=4.0: sim_motion overlaps SSE decode tail [4.0, 5.0]
        with tracker.span("sim_motion"):
            clock.advance(1.0)
            # Redline check: attempting to enter NEW cloud_wait during active sim_motion MUST raise!
            with pytest.raises(SimulationClockRedlineError):
                with tracker.span("cloud_wait"):
                    pass
            clock.advance(2.0)  # sim_motion total = 3.0s
    tracker.record_turn(1)

    with tracker.span("perception_wait"):
        clock.advance(0.5)
    with tracker.span("render"):
        clock.advance(0.25)
    with tracker.span("sys0_plan"):
        clock.advance(0.15)
    clock.advance(0.10)  # uninstrumented glue -> transparently billed to overhead_s

    tracker.set_sim_steps(60)
    bd = tracker.finalize()

    assert bd.completion_time_s == pytest.approx(8.0, abs=1e-5)
    assert bd.cloud_wait_s == pytest.approx(4.0, abs=1e-5)
    assert bd.sim_motion_s == pytest.approx(3.0, abs=1e-5)
    assert bd.perception_wait_s == pytest.approx(0.5, abs=1e-5)
    assert bd.perception_s == pytest.approx(0.5, abs=1e-5)
    assert bd.render_s == pytest.approx(0.25, abs=1e-5)
    assert bd.sys0_plan_s == pytest.approx(0.15, abs=1e-5)
    assert bd.overhead_s == pytest.approx(0.10, abs=1e-5)
    bucket_sum = (
        bd.sim_motion_s
        + bd.cloud_wait_s
        + bd.render_s
        + bd.perception_wait_s
        + bd.sys0_plan_s
        + bd.overhead_s
    )
    assert bucket_sum == pytest.approx(bd.completion_time_s, abs=1e-5)
    assert bd.idle_wait_ratio == pytest.approx(4.0 / 8.0, abs=1e-5)
    assert bd.first_turn_ttft_s == pytest.approx(3.5, abs=1e-5)
    assert bd.clock_redline_violations == 1


# ---------------------------------------------------------------------------
# 5. K=2 Double-Buffer Timing, Dry-Run Rewrite, Invalidation & Asymmetric JEV
# ---------------------------------------------------------------------------
class _FakeSys0:
    def __init__(self, fail_first_dry_run: bool = False) -> None:
        self.dry_run_calls = 0
        self.fail_first = fail_first_dry_run
        self.preempt_calls: List[DisturbanceEvent] = []

    def dry_run_cell(
        self,
        cell_ops: Sequence[Mapping[str, Any]],
        predicted_start_fk: Mapping[str, Any],
        rgb_scene_geom: Mapping[str, Any],
    ) -> DryRunReport:
        self.dry_run_calls += 1
        validate_provenance(str(rgb_scene_geom.get("provenance", "pure_rgb_fk")))
        if self.fail_first and self.dry_run_calls == 1:
            return DryRunReport(
                ok=False,
                failed_op_idx=0,
                reason_code="OUT_OF_REACH",
                reason="target exceeds arm reach; lower z by 0.05m",
                provenance="pure_rgb_fk",
            )
        return DryRunReport(
            ok=True,
            est_duration_s=2.0,
            predicted_end_fk=predicted_start_fk,
            provenance="pure_rgb_fk",
        )

    def request_preempt(self, event: DisturbanceEvent) -> PreemptReceipt:
        self.preempt_calls.append(event)
        action = "abort_replan" if event.displacement_m >= 0.12 or event.kind == "sudden_obstacle" else "hot_swap"
        return PreemptReceipt(
            accepted=True,
            action_taken=action,
            deferred_commit_lock=False,
            preempt_latency_ms=0.4,
            fresh_frame_id=event.frame_id,
        )


def test_k2_double_buffer_zero_wait_swap_and_dry_run_rewrite() -> None:
    cfg = DuplexConfig(enable_k2_double_buffer=True, k2_max_dry_run_rewrites=1)
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    sys0 = _FakeSys0(fail_first_dry_run=True)
    db = DoubleBufferCoordinator(cfg, safety, tracker, sys0=sys0)
    tracker.start_episode()

    live_messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    planner_feedbacks: List[Optional[str]] = []

    def _planner(frozen_msgs, pred_fk, feedback, cancel_ev):
        planner_feedbacks.append(feedback)
        # Mutating frozen_msgs must NEVER pollute live_messages (KV-cache append-only safety!)
        frozen_msgs.append({"role": "user", "content": "speculative_mutation"})
        time.sleep(0.03)
        rep = StreamingReply(
            text="",
            calls=[{"id": "c2", "type": "function", "function": {"name": "python", "arguments": '{"code": "x=2"}'}}],
            finish_reason="tool_calls",
            usage={"prompt": 100, "completion": 20, "cached": 90, "reasoning": 10},
            seconds=0.03,
        )
        return "x=2", rep, [{"op": "goto"}]

    # Simulate physical async_cruise motion overlapping standby planning + dry_run rewrite
    with safety.guard_tier("async_cruise"):
        with tracker.span("sim_motion"):
            ok, why = db.spawn_standby(
                planner_fn=_planner,
                messages_snapshot=live_messages,
                predicted_start_fk={"at": (0.2, 0.0, 0.85), "angles": (90.0, 0.0, 0.0)},
                rgb_scene_geom={"provenance": "pure_rgb_fk"},
                tracked_3d_snapshot={"cup": (0.2, 0.0, 0.80)},
                remaining_est_s=2.5,
                progress_frac=0.3,
            )
            assert ok is True and why == "launched"
            time.sleep(0.14)  # Motion outlasts both initial plan + dry_run rewrite!

    # Live conversation untouched!
    assert len(live_messages) == 2

    swap = db.await_and_validate_swap(
        actual_fk={"at": (0.205, 0.0, 0.852), "angles": (90.0, 1.0, 0.0)},
        cell_ok=True,
        instruction_changed=False,
        tracked_3d_now={"cup": (0.205, 0.0, 0.80)},
    )
    assert swap.accepted is True
    assert swap.candidate is not None
    assert swap.candidate.rewrites_used == 1
    assert swap.tail_wait_s == 0.0
    assert swap.overlap_saved_s > 0.04
    assert sys0.dry_run_calls == 2
    assert planner_feedbacks[0] is None and "OUT_OF_REACH" in (planner_feedbacks[1] or "")

    bd = tracker.finalize()
    assert bd.k2_standby_launches == 1
    assert bd.k2_zero_wait_swaps == 1
    assert bd.k2_dry_run_rejects == 1
    assert bd.overlap_saved_s > 0.04
    db.close()


def test_k2_invalidation_on_instruction_change_3d_drift_and_preempt() -> None:
    cfg = DuplexConfig(enable_k2_double_buffer=True)
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    db = DoubleBufferCoordinator(cfg, safety, tracker)
    tracker.start_episode()

    def _fast_planner(frozen_msgs, pred_fk, feedback, cancel_ev):
        rep = StreamingReply(text="", calls=[], finish_reason="stop", usage={}, seconds=0.01)
        return "pass", rep, []

    # Case A: LIBERO-Pro 2.0 dynamic instruction change invalidates standby
    ok, _ = db.spawn_standby(
        planner_fn=_fast_planner,
        messages_snapshot=[],
        predicted_start_fk={"at": (0.1, 0.1, 0.8)},
        remaining_est_s=2.0,
        progress_frac=0.3,
    )
    assert ok
    time.sleep(0.03)
    swap_a = db.await_and_validate_swap({"at": (0.1, 0.1, 0.8)}, cell_ok=True, instruction_changed=True)
    assert swap_a.accepted is False and swap_a.reason == "dynamic_instruction_changed"

    # Case B: Commit-Time 3D object drift (> 4 cm) invalidates standby
    ok, _ = db.spawn_standby(
        planner_fn=_fast_planner,
        messages_snapshot=[],
        predicted_start_fk={"at": (0.1, 0.1, 0.8)},
        tracked_3d_snapshot={"bowl": (0.3, 0.0, 0.78)},
        remaining_est_s=2.0,
        progress_frac=0.3,
    )
    assert ok
    time.sleep(0.03)
    swap_b = db.await_and_validate_swap(
        {"at": (0.1, 0.1, 0.8)},
        cell_ok=True,
        tracked_3d_now={"bowl": (0.42, 0.0, 0.78)},  # 12 cm dynamic move!
    )
    assert swap_b.accepted is False and swap_b.reason.startswith("object_3d_drift:bowl")

    # Case C: FK terminal mismatch invalidates standby
    ok, _ = db.spawn_standby(
        planner_fn=_fast_planner,
        messages_snapshot=[],
        predicted_start_fk={"at": (0.1, 0.1, 0.8)},
        remaining_est_s=2.0,
        progress_frac=0.3,
    )
    assert ok
    time.sleep(0.03)
    swap_c = db.await_and_validate_swap({"at": (0.25, 0.1, 0.8)}, cell_ok=True)
    assert swap_c.accepted is False and swap_c.reason.startswith("fk_pos_drift")

    bd = tracker.finalize()
    assert bd.k2_standby_discards == 3
    db.close()


def test_asymmetric_jev_authority_zero_hard_veto() -> None:
    cfg = DuplexConfig(enable_sys1_jev_verify=True, jev_pass_confidence_threshold=0.85)
    safety = SafetyBoundaryController(cfg)
    safety.bump_generation()  # generation = 1
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    db = DoubleBufferCoordinator(cfg, safety, tracker)

    # 1) Stale generation verdict dropped
    v_stale = JevVerdict(status="pass", directive="silent_finish", confidence=0.99, generation=0, frame_id=5, silent_finish=True)
    assert db.evaluate_jev_verdict(v_stale).action == "ignored_stale"

    # 2) High-confidence silent_finish saves a System-2 turn
    v_pass = JevVerdict(status="pass", directive="silent_finish", confidence=0.92, generation=1, frame_id=5, silent_finish=True)
    assert db.evaluate_jev_verdict(v_pass, min_frame_id=4).action == "silent_finish"

    # 3) Abstained / Timeout / Invalid NEVER hard-vetoes motion
    for st in ("abstained", "timeout", "invalid"):
        v_non = JevVerdict(status=st, directive="continue", confidence=0.2, generation=1, frame_id=6)
        assert db.evaluate_jev_verdict(v_non).action == "continue"

    # 4) Diverge with candidates triggers constrained_recheck (no hard abort!)
    v_div = JevVerdict(
        status="diverge",
        directive="constrained_recheck",
        confidence=0.7,
        generation=1,
        frame_id=7,
        restricted_recheck_candidates=("cand_A", "cand_B"),
    )
    d_div = db.evaluate_jev_verdict(v_div)
    assert d_div.action == "constrained_recheck"
    assert d_div.candidates == ("cand_A", "cand_B")

    bd = tracker.finalize()
    assert bd.jev_turns_saved == 1
    assert bd.jev_constrained_rechecks == 1
    db.close()


# ---------------------------------------------------------------------------
# 6. Streaming Gateway (Chat + Responses + Logical Drain) & StreamedCellExecutor
# ---------------------------------------------------------------------------
def test_streaming_gateway_chat_and_responses_and_logical_drain_cancel() -> None:
    # Chat Completions SSE
    chat_chunks = [
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "python", "arguments": '{"co'}}]}}]}),
        json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'de": "x = 1\\ny = 2\\n"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}}),
        "[DONE]",
    ]
    seen_deltas: List[str] = []
    adapter = StreamingGatewayAdapter(stream_factory=lambda _b: iter(chat_chunks))
    rep = adapter.ask_streaming(
        [],
        [],
        deadline=time.monotonic() + 10.0,
        on_tool_arg_delta=lambda idx, name, delta, ts: seen_deltas.append(delta),
    )
    assert rep.cancelled is False
    assert rep.usage["prompt"] == 50
    assert "".join(seen_deltas) == '{"code": "x = 1\\ny = 2\\n"}'

    # Responses API SSE
    resp_chunks = [
        json.dumps({"type": "response.output_item.added", "item": {"type": "function_call", "id": "fc_1", "call_id": "call_r1", "name": "python"}}),
        json.dumps({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": '{"code": "a=1\\n'} ),
        json.dumps({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": 'b=2"}'}),
        json.dumps({"type": "response.completed", "response": {"usage": {"input_tokens": 80, "output_tokens": 15}}}),
    ]
    resp_deltas: List[str] = []
    adapter_r = StreamingGatewayAdapter(stream_factory=lambda _b: iter(resp_chunks))
    rep_r = adapter_r.ask_streaming(
        [],
        [],
        deadline=time.monotonic() + 10.0,
        on_tool_arg_delta=lambda idx, name, delta, ts: resp_deltas.append(delta),
    )
    assert rep_r.usage["prompt"] == 80
    assert json.loads(rep_r.calls[0]["function"]["arguments"])["code"] == "a=1\nb=2"

    # Sub-ms logical_drain cancel drains remaining chunks in background daemon thread
    drained_done = threading.Event()

    def _slow_stream(_b):
        yield chat_chunks[0]
        for _ in range(5):
            time.sleep(0.01)
            yield chat_chunks[1]
        drained_done.set()
        yield "[DONE]"

    cancel_ev = threading.Event()
    adapter_c = StreamingGatewayAdapter(
        config=DuplexConfig(stream_cancel_mode="logical_drain"),
        stream_factory=_slow_stream,
    )
    rep_c = adapter_c.ask_streaming(
        [],
        [],
        deadline=time.monotonic() + 10.0,
        on_tool_arg_delta=lambda idx, name, delta, ts: cancel_ev.set(),
        cancel_event=cancel_ev,
    )
    assert rep_c.cancelled is True
    assert rep_c.cancel_latency_ms < 50.0
    assert drained_done.wait(timeout=1.0) is True  # Background thread drained stream cleanly!


def test_streamed_cell_executor_early_dispatch_prefetch_and_error_ledger() -> None:
    cfg = DuplexConfig(enable_stream_ast_dispatch=True, enable_speculative_prefetch=True)
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()

    prefetched: List[PrefetchRequest] = []

    class _FakeSys1Perc:
        def __init__(self) -> None:
            self.cache: Dict[Tuple[str, str], PrefetchResult] = {}

        def prefetch_perception(self, req: PrefetchRequest) -> Future[PrefetchResult]:
            prefetched.append(req)
            fut: Future[PrefetchResult] = Future()
            res = PrefetchResult(
                request_id=req.request_id,
                query=req.query,
                op_kind=req.op_kind,
                frame_id=req.frame_id,
                mono_ts=req.mono_ts,
                ok=True,
                value={"center": (0.1, 0.2, 0.8)},
                latency_s=0.18,
                provenance="pure_rgb_triangulation",
            )
            self.cache[(req.op_kind, req.query)] = res
            fut.set_result(res)
            return fut

        def consume_prefetched(self, query: str, *, op_kind, cam=None, min_frame_id=0) -> Optional[PrefetchResult]:
            res = self.cache.get((op_kind, query))
            if res is not None and res.frame_id >= min_frame_id:
                return res
            return None

        def invalidate_before(self, frame_id: int) -> None:
            self.cache = {k: v for k, v in self.cache.items() if v.frame_id >= frame_id}

    sys1_p = _FakeSys1Perc()
    exec_timestamps: List[Tuple[str, float]] = []

    def _run_stmt(code: str) -> StatementExecOutcome:
        exec_timestamps.append((code.strip(), time.monotonic()))
        if "raise RuntimeError" in code:
            return StatementExecOutcome(error="RuntimeError: boom")
        return StatementExecOutcome(output=f"ran:{code.strip()}\n")

    ex = StreamedCellExecutor(
        cell_id=1,
        run_statement=_run_stmt,
        config=cfg,
        safety=safety,
        tracker=tracker,
        sys1_perception=sys1_p,
        get_frame_id=lambda: 5,
    )
    ex.start()

    # Stream statement 1, sleep 50ms while statement 1 ALREADY executes concurrently!
    ex.on_arg_delta('{"code": "t = robot.measure(\\"red cup\\")\\n')
    time.sleep(0.05)
    t_mid = time.monotonic()
    # Statement 1 MUST have executed BEFORE statement 2 even finished arriving!
    assert len(exec_timestamps) == 1
    assert exec_timestamps[0][1] < t_mid
    assert len(prefetched) == 1 and prefetched[0].query == "red cup"

    # Statement 2 errors -> Statement 3 MUST be skipped cleanly in ExecutedStatementLedger!
    ex.on_arg_delta('raise RuntimeError(\\"boom\\")\\n')
    ex.on_arg_delta('robot.goto(\\"left\\", (0.2, 0.2, 0.9))\\n"}')
    stream_done = time.monotonic()
    outcome, ledger = ex.finish_stream(stream_done)

    assert outcome.error == "RuntimeError: boom"
    assert ledger.executed_count == 1
    assert ledger.skipped_count == 1
    assert "NOT_RUN" in ledger.format_for_system2()
    bd = tracker.finalize()
    assert bd.stream_ast_lead_s > 0.03


def test_interceptor_zero_depth_prefetch_hit_and_post_motion_invalidation() -> None:
    cfg = DuplexConfig(enable_speculative_prefetch=True)
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2")
    tracker.start_episode()

    raw_calls: List[str] = []

    def _raw_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        raw_calls.append(name)
        return f"raw:{name}"

    class _CachePerc:
        def __init__(self) -> None:
            self.min_valid = 0

        def prefetch_perception(self, req: PrefetchRequest) -> Future[PrefetchResult]:
            fut: Future[PrefetchResult] = Future()
            fut.set_result(PrefetchResult(req.request_id, req.query, req.op_kind, req.frame_id, req.mono_ts, True))
            return fut

        def consume_prefetched(self, query: str, *, op_kind, cam=None, min_frame_id=0) -> Optional[PrefetchResult]:
            if 5 >= max(min_frame_id, self.min_valid):
                return PrefetchResult("p1", query, op_kind, 5, 1.0, True, value="cached_cup", latency_s=0.12)
            return None

        def invalidate_before(self, frame_id: int) -> None:
            self.min_valid = max(self.min_valid, frame_id)

    perc = _CachePerc()
    frames = [FrameObsSnapshot(frame_id=5, mono_ts=1.0, sim_step=0)]
    interceptor = DuplexDispatchInterceptor(
        _raw_dispatch,
        config=cfg,
        safety=safety,
        tracker=tracker,
        sys1_perception=perc,
        get_latest_frame=lambda: frames[0],
        settle_step_fn=lambda: FrameObsSnapshot(frame_id=6, mono_ts=1.1, sim_step=1),
    )

    # Zero-depth hard guard
    with pytest.raises(ComplianceError):
        interceptor.dispatch("depth", ("agentview",), {})

    # Pre-motion measure hits fresh prefetched cache!
    assert interceptor.dispatch("measure", ("red cup",), {}) == "cached_cup"
    assert raw_calls == []

    # Motion invalidates pre-motion frame 5 -> subsequent measure MUST NOT hit stale cache!
    assert interceptor.dispatch("goto", ("left", (0.2, 0.2, 0.9)), {}) == "raw:goto"
    assert interceptor.dispatch("measure", ("red cup",), {}) == "raw:measure"

    bd = tracker.finalize()
    assert bd.prefetch_hits == 1
    assert bd.prefetch_misses == 1
    assert bd.prefetch_saved_s == pytest.approx(0.12, abs=1e-5)


def test_runner_handle_disturbance_and_realtime_20hz_stress_ticker() -> None:
    cfg = DuplexConfig(clock_mode="realtime_hold_still_20hz", realtime_stress_hz=50.0)
    sys0 = _FakeSys0()
    runner = DuplexEpisodeRunner(cfg, sys0_motion=sys0)

    # Disturbance during commit_lock is deferred; during async_cruise triggers abort_replan
    ev = DisturbanceEvent(event_id=1, generation=0, frame_id=10, mono_ts=1.0, kind="target_moved", displacement_m=0.18)
    with runner.safety.guard_tier("commit_lock"):
        r1 = runner.handle_disturbance(ev)
        assert r1.accepted is False and r1.deferred_commit_lock is True and r1.action_taken == "deferred_commit_lock"

    r2 = runner.handle_disturbance(ev)
    assert r2.accepted is True and r2.action_taken == "abort_replan"
    assert len(sys0.preempt_calls) == 1

    # RealtimeHoldStillTicker runs cleanly and stops cleanly
    ticks = [0]
    ticker = RealtimeHoldStillTicker(lambda: ticks.__setitem__(0, ticks[0] + 1), hz=50.0)
    ticker.start()
    time.sleep(0.08)
    ticker.stop()
    assert ticks[0] >= 2
    assert ticker.steps_ticked == ticks[0]


def test_mode_switch_sync_baseline_vs_robodive_v2_and_result_enrichment(tmp_path) -> None:
    """Verify both `sync_baseline` and `robodive_v2` run cleanly and enrich result.json."""
    from pathlib import Path
    import numpy as np
    from hexashell.runtime.episode import Settings
    from hexashell.runtime.session import Session

    class _MiniSession(Session):
        bench = "liberopro2"
        proxy = "hexashell.benches.liberopro2.proxy"

        def __init__(self) -> None:
            super().__init__({"task_name": "spatial_t0_base", "eval_seed": 152})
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
                self._step += 10
                self._over = True
                return {"ok": True, "reached": True, "steps": 10}
            if name == "state":
                return {"at": (0.2, 0.0, 0.9), "angles": (90.0, 0.0, 0.0)}
            return {}

        def card(self, settings) -> tuple[str, dict]:
            return "# Task card\nMove to target.\n", {"task": "spatial_t0_base"}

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
            return "move arm"

        def over_text(self) -> str:
            return "Episode complete."

    script_file = tmp_path / "script.py"
    script_file.write_text('robot.goto((0.2, 0.0, 0.9))\n', encoding="utf-8")

    for mode in ("sync_baseline", "robodive_v2"):
        out_dir = tmp_path / mode
        cfg = DuplexConfig(
            mode=mode,
            clock_mode="official_stepped",
            pinned_model="gpt-6.2-astra",
            pinned_reasoning_effort="xhigh",
        )
        settings = Settings(
            model="gpt-6.2-astra",
            reasoning_effort="xhigh",
            script=str(script_file),
            stream=False,
        )
        runner = DuplexEpisodeRunner(cfg)
        bd = runner.run_hexashell_episode(_MiniSession(), settings, out_dir)
        assert bd.mode == mode
        assert bd.clock_mode == "official_stepped"
        assert bd.completion_time_s > 0.0
        assert bd.sim_steps == 10
        res_files = list(Path(out_dir).rglob("result.json"))
        lat_files = list(Path(out_dir).rglob("robodive_latency.json"))
        assert len(res_files) == 1 and len(lat_files) == 1
        res_data = json.loads(res_files[0].read_text(encoding="utf-8"))
        assert res_data["robodive_mode"] == mode
        assert res_data["clock_mode"] == "official_stepped"
        for required_key in (
            "completion_time_s",
            "sim_motion_s",
            "cloud_wait_s",
            "render_s",
            "perception_s",
            "idle_wait_ratio",
            "turns",
            "overlap_saved_s",
            "stream_ast_lead_s",
            "prefetch_saved_s",
            "jev_turns_saved",
            "preempt_count",
            "preempt_reaction_ms_p50",
        ):
            assert required_key in res_data, f"Missing top-level field {required_key} in result.json"

    # Startup protocol gate: fail closed on depth=True or skills=True in BOTH modes!
    for mode in ("sync_baseline", "robodive_v2"):
        cfg = DuplexConfig(mode=mode, pinned_model="gpt-6.2-astra", pinned_reasoning_effort="xhigh")
        with pytest.raises(ComplianceError):
            DuplexEpisodeRunner(cfg).run_hexashell_episode(
                _MiniSession(),
                Settings(model="gpt-6.2-astra", reasoning_effort="xhigh", depth=True, script=str(script_file)),
                tmp_path / f"{mode}_bad_depth",
            )
        with pytest.raises(ComplianceError):
            DuplexEpisodeRunner(cfg).run_hexashell_episode(
                _MiniSession(),
                Settings(model="gpt-6.2-astra", reasoning_effort="xhigh", skills=True, script=str(script_file)),
                tmp_path / f"{mode}_bad_skills",
            )


def test_k2_standby_openai_message_sequence_legality() -> None:
    """Fix #27-1: verify BOTH non-streaming trailing tool_call and streaming pre-assistant paths."""
    base_clean = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "pick red cup"},
    ]

    # Case B (streaming AST path: ep.conv has NOT yet appended current assistant(tool_calls))
    snap_stream = build_k2_standby_messages_snapshot(
        base_clean,
        inflight_call_id="call_1_0",
        inflight_code='robot.goto("left", (0.2, 0.0, 0.9))',
        motion_name="goto",
        pred_fk={"at": (0.2, 0.0, 0.9)},
    )
    validate_openai_message_sequence(snap_stream)
    assert len(base_clean) == 2  # Live conversation 100% untouched!
    assert snap_stream[-2]["role"] == "assistant"
    assert snap_stream[-2]["tool_calls"][0]["id"] == "call_1_0"
    assert snap_stream[-1]["role"] == "tool"
    assert snap_stream[-1]["tool_call_id"] == "call_1_0"

    # Case A (non-streaming / committed standby path: trailing assistant(tool_calls) lacks tool reply)
    base_unanswered = list(base_clean) + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc_a", "type": "function", "function": {"name": "python", "arguments": '{"code": "x=1"}'}},
                {"id": "tc_b", "type": "function", "function": {"name": "python", "arguments": '{"code": "y=2"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "tc_a", "content": "ok"},
    ]
    snap_pending = build_k2_standby_messages_snapshot(
        base_unanswered,
        inflight_call_id="ignored",
        inflight_code="",
        motion_name="goto",
        pred_fk={"at": (0.3, 0.0, 0.85)},
    )
    validate_openai_message_sequence(snap_pending)
    assert len(base_unanswered) == 4  # Live conversation 100% untouched!
    assert snap_pending[-1]["role"] == "tool"
    assert snap_pending[-1]["tool_call_id"] == "tc_b"

    # Sanity: illegal sequence (user message directly after unanswered assistant tool_calls) raises ValueError
    with pytest.raises(ValueError):
        validate_openai_message_sequence(base_unanswered + [{"role": "user", "content": "illegal"}])


def test_realtime_ticker_and_streamed_dispatch_zero_concurrent_reentry() -> None:
    """Fix #27-2: verify ZERO concurrent simulator re-entry between 20 Hz ticker and streamed REPL calls."""
    cfg = DuplexConfig(clock_mode="realtime_hold_still_20hz", realtime_stress_hz=100.0)
    safety = SafetyBoundaryController(cfg)
    tracker = LatencyBreakdownTracker(mode="robodive_v2", clock_mode="realtime_hold_still_20hz")
    tracker.start_episode()
    dispatch_lock = threading.RLock()

    active_calls = [0]
    max_concurrent = [0]
    state_lock = threading.Lock()

    def _non_threadsafe_sim_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
        with state_lock:
            active_calls[0] += 1
            if active_calls[0] > max_concurrent[0]:
                max_concurrent[0] = active_calls[0]
        try:
            time.sleep(0.005)
            return f"ok:{name}"
        finally:
            with state_lock:
                active_calls[0] -= 1

    interceptor = DuplexDispatchInterceptor(
        _non_threadsafe_sim_dispatch,
        config=cfg,
        safety=safety,
        tracker=tracker,
        dispatch_lock=dispatch_lock,
    )
    ticker = RealtimeHoldStillTicker(
        lambda: _non_threadsafe_sim_dispatch("wait", (1,), {}),
        hz=100.0,
        dispatch_lock=dispatch_lock,
    )
    ticker.start()
    time.sleep(0.03)  # Let ticker tick multiple times

    # Run streamed find/look/goto calls via StreamedCellExecutor with synchronous ticker pause
    def _run_stmt(code: str) -> StatementExecOutcome:
        if "find" in code:
            interceptor.dispatch("find", ("head", "cup"), {})
        elif "look" in code:
            interceptor.dispatch("look", ("head",), {})
        elif "goto" in code:
            interceptor.dispatch("goto", ("left", (0.2, 0.0, 0.9)), {})
        return StatementExecOutcome(output="ok")

    ex = StreamedCellExecutor(
        cell_id=1,
        run_statement=_run_stmt,
        config=cfg,
        safety=safety,
        tracker=tracker,
        on_before_exec=ticker.pause,
    )
    ex.start()
    ex.on_arg_delta('{"code": "robot.find(\\"head\\", \\"cup\\")\\nrobot.look(\\"head\\")\\nrobot.goto(\\"left\\", (0.2, 0.0, 0.9))\\n"}')
    outcome, ledger = ex.finish_stream(time.monotonic())
    ticker.stop()

    assert outcome.error is None
    assert ledger.executed_count == 3
    assert ticker.steps_ticked >= 1
    assert max_concurrent[0] == 1, f"Detected concurrent simulator re-entry: max_concurrent={max_concurrent[0]}"


def test_l0_record_and_replay_mock_streamer_and_rev433_profiles(tmp_path) -> None:
    """Rev 433: 0-token record/replay streamer + paired benchmark effort profiles & caps."""
    clock = FakeClock(0.0)
    trace_path = tmp_path / "astra_trace.jsonl"
    recorder = StreamTraceRecorder(trace_path, model="gpt-6.2-astra", reasoning_effort="high", clock=clock)

    raw_chunks = [
        (0.05, json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "python", "arguments": '{"code": "a = 1\\n'}}]}}]})),
        (0.08, json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'b = 2\\n"}'}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 42, "completion_tokens": 8}})),
        (0.02, "[DONE]"),
    ]

    def _live_mock(_body: Dict[str, Any]):
        for dt, payload in raw_chunks:
            clock.advance(dt)
            yield payload

    rec_adapter = StreamingGatewayAdapter(stream_factory=recorder.wrap_stream_factory(_live_mock), clock=clock)
    rec_reply = rec_adapter.ask_streaming([{"role": "user", "content": "hi"}], [], deadline=100.0)
    assert rec_reply.usage["prompt"] == 42
    assert trace_path.is_file()
    raw_trace_text = trace_path.read_text(encoding="utf-8")
    assert "Authorization" not in raw_trace_text and "Bearer" not in raw_trace_text

    # Replay at 0 Astra tokens with recorded timing faithfully observed
    slept: List[float] = []
    replayer = ReplayMockStreamer.from_jsonl(trace_path, speed_factor=2.0, sleep_fn=slept.append)
    rep_adapter = StreamingGatewayAdapter(stream_factory=replayer)
    deltas: List[str] = []
    rep = rep_adapter.ask_streaming(
        [{"role": "user", "content": "hi"}],
        [],
        deadline=time.monotonic() + 10.0,
        on_tool_arg_delta=lambda idx, name, delta, ts: deltas.append(delta),
    )
    assert rep.usage["prompt"] == 42
    assert "".join(deltas) == '{"code": "a = 1\\nb = 2\\n"}'
    assert len(slept) == 3 and slept[0] == pytest.approx(0.025, abs=1e-4)

    # Benchmark profiles (rev 433: RoboDojo xhigh, LIBERO-Pro 2.0 high; low/medium forbidden)
    cfg_dojo = DuplexConfig.for_benchmark_profile("robodojo", max_turns_cap=25, images_max_cap=60)
    assert cfg_dojo.pinned_reasoning_effort == "xhigh"
    assert cfg_dojo.max_turns_cap == 25 and cfg_dojo.images_max_cap == 60

    cfg_libero = DuplexConfig.for_benchmark_profile("liberopro2", max_turns_cap=15)
    assert cfg_libero.pinned_reasoning_effort == "high"
    assert cfg_libero.max_turns_cap == 15

    with pytest.raises(ComplianceError):
        DuplexConfig.for_benchmark_profile("liberopro2", reasoning_effort="low")


