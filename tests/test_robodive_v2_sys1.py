"""Offline CPU unit tests for RoboDive v2 System-1 (JEV / Doppio / Frame-Validity / Stall Guard)."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import pytest

from hexashell.vision.cameras import Camera
from robodive_v2.sys1 import (
    ActionCandidate,
    AsyncSys1Verifier,
    BatchCorroborateRequest,
    FailureDeduplicator,
    FrameEnvelope,
    FrameValidityGate,
    JevVerdict,
    LiveSimSys1Hook,
    ObjectAgnosticStallGuard,
    PreemptSignal,
    PureRGBMotionMonitor,
    SameTimestampFrameTracker,
    SubgoalVerifyRequest,
    Sys1Config,
    TargetPlanItem,
    build_target_detail_composite,
    normalize_failure_cause,
    render_contact_zoom_rgb,
    restore_degraded_rgb_zero_tax,
    compute_residual_lag_flow,
    sanitize_error_text,
    validate_endpoint_url,
)


def _textured_rgb(h: int = 240, w: int = 320, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(80, 150, size=(h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (90, 80), (200, 60, 60), -1)
    cv2.circle(img, (220, 150), 28, (50, 180, 70), -1)
    cv2.line(img, (10, 200), (300, 210), (220, 220, 40), 3)
    return img


def test_sys1_config_defaults_and_security():
    cfg = Sys1Config()
    assert cfg.normalized_backend() == "disabled"
    assert cfg.enable_silent_finish is False
    assert cfg.enable_pre_action_corroboration is False
    assert cfg.enable_constrained_recheck is False
    assert cfg.enable_stall_guard is False

    with pytest.raises(ValueError):
        Sys1Config(backend="qwen_flash").normalized_backend()

    ok_lb, _ = validate_endpoint_url("http://127.0.0.1:18769/v1/systemone", allow_loopback_bridge=True)
    assert ok_lb is True
    ok_klink, _ = validate_endpoint_url("http://klink.internal/v1/responses")
    assert ok_klink is True
    ok_bad, _ = validate_endpoint_url("http://example.com/v1/systemone")
    assert ok_bad is False

    redacted = sanitize_error_text("Authorization: Bearer sk-secret1234567890 failed", secret="mysecretkey")
    assert "sk-secret1234567890" not in redacted
    assert "<REDACTED>" in redacted


def test_silent_finish_high_conf_pass_and_asymmetric_zero_hard_veto():
    cands = (
        ActionCandidate("c1", "grasp red mug at (0.1, 0.2)"),
        ActionCandidate("c2", "grasp blue mug at (0.3, 0.1)"),
    )
    img_before = _textured_rgb(seed=1)
    img_after = _textured_rgb(seed=2)
    env_b = FrameEnvelope(frame_id=1, mono_ts=1.0, turn_id=1, generation=1, rgb_by_cam={"head": img_before})
    env_a = FrameEnvelope(frame_id=2, mono_ts=1.5, turn_id=1, generation=1, rgb_by_cam={"head": img_after})

    # 1. High-confidence JEV PASS -> silent_finish=True
    def ok_transport(url, headers, payload, timeout_s):
        assert headers.get("TypeSafe-Danger-Zone-Images") == "true"
        assert "state" in payload and "questions" in payload
        body = json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.05},
                    "subgoal_achieved": {"type": "noul", "noul": 0.94},
                    "state_changed": {"type": "noul", "noul": 0.91},
                    "verdict": {"type": "choice", "choice": "PASS", "probabilities": {"PASS": 0.95, "FAIL": 0.02, "AMBIGUOUS": 0.03}},
                }
            }
        )
        return 200, {}, body

    cfg = Sys1Config(backend="jev", enable_silent_finish=True, enable_constrained_recheck=True)
    verifier = AsyncSys1Verifier(cfg, transport_fn=ok_transport)
    verifier.observe_frame(env_b, role="pre_action")
    verifier.observe_frame(env_a, role="post_action")
    req = SubgoalVerifyRequest(
        req_id="r1", turn_id=1, step_id="s1", generation=1, frame_id=2, mono_ts=1.5,
        subgoal="grasp mug", before_frame=env_b, after_frame=env_a, candidates=cands,
    )
    v_ok = verifier.verify_subgoal_sync(req)
    assert v_ok.status == "pass"
    assert v_ok.silent_finish is True
    assert v_ok.directive == "silent_finish"
    assert v_ok.confidence >= 0.85

    # 2. Timeout -> NEVER hard-veto, continues safely
    def timeout_transport(url, headers, payload, timeout_s):
        return 504, {}, json.dumps({"error": "timeout"})

    v_to = AsyncSys1Verifier(cfg, transport_fn=timeout_transport).verify_subgoal_sync(req)
    assert v_to.status == "timeout"
    assert v_to.directive == "continue"
    assert v_to.silent_finish is False

    # 3. Occluded -> ABSTAINED, NEVER hard-veto
    def occ_transport(url, headers, payload, timeout_s):
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.72},
                    "subgoal_achieved": {"type": "noul", "noul": 0.10},
                    "state_changed": {"type": "noul", "noul": 0.10},
                    "verdict": {"type": "choice", "choice": "FAIL", "probabilities": {"FAIL": 0.90}},
                }
            }
        )

    v_occ = AsyncSys1Verifier(cfg, transport_fn=occ_transport).verify_subgoal_sync(req)
    assert v_occ.status == "abstained"
    assert v_occ.directive == "continue"
    assert v_occ.silent_finish is False

    # 4. Divergence -> constrained_recheck over ORIGINAL candidates ONLY at low reasoning effort!
    def diverge_transport(url, headers, payload, timeout_s):
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.05},
                    "subgoal_achieved": {"type": "noul", "noul": 0.12},
                    "state_changed": {"type": "noul", "noul": 0.10},
                    "verdict": {"type": "choice", "choice": "FAIL", "probabilities": {"FAIL": 0.92}},
                }
            }
        )

    v_div = AsyncSys1Verifier(cfg, transport_fn=diverge_transport).verify_subgoal_sync(req)
    assert v_div.status == "diverge"
    assert v_div.directive == "constrained_recheck"
    assert v_div.restricted_recheck_candidates == cands
    assert v_div.recheck_reasoning_effort == "low"
    assert v_div.silent_finish is False

    # 5. Forbidden motor keys in response -> rejected as invalid, NEVER hard veto
    def bad_keys_transport(url, headers, payload, timeout_s):
        return 200, {}, json.dumps({"answers": {"verdict": {"choice": "PASS"}}, "tcp_pose": [0, 0, 0]})

    v_inv = AsyncSys1Verifier(cfg, transport_fn=bad_keys_transport).verify_subgoal_sync(req)
    assert v_inv.status == "invalid"
    assert v_inv.directive == "continue"

    verifier.close()


def test_jev_fallback_to_klink_luna():
    calls = []

    def fallback_transport(url, headers, payload, timeout_s):
        calls.append(url)
        if "18769" in url:
            return 502, {}, json.dumps({"error": "bridge_down"})
        return 200, {}, json.dumps(
            {
                "output_text": json.dumps({"verdict": "PASS", "confidence": 0.92, "p_occluded": 0.05, "reason": "held"}),
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }
        )

    cfg = Sys1Config(backend="jev", fallback_backend="luna", enable_silent_finish=True)
    verifier = AsyncSys1Verifier(cfg, transport_fn=fallback_transport)
    req = SubgoalVerifyRequest(
        req_id="fb1", turn_id=1, step_id="s1", generation=1, frame_id=1, mono_ts=1.0,
        subgoal="grasp cube", metrics={"holding_now": True},
    )
    verdict = verifier.verify_subgoal_sync(req)
    assert len(calls) == 2
    assert "klink.internal" in calls[1]
    assert verdict.backend_used == "luna"
    assert verdict.status == "pass"
    assert verdict.silent_finish is True
    verifier.close()


def test_pre_action_batch_corroboration_same_frame_and_orig_coords():
    img = _textured_rgb(h=240, w=320, seed=7)
    comp = build_target_detail_composite(img, [("pick", (55.0, 50.0)), ("place", (220.0, 150.0))])
    assert comp is not None
    assert comp.coord_frame == "original_image"
    assert comp.orig_size_wh == (320, 240)
    assert len(comp.crops_meta) == 2
    assert comp.crops_meta[0]["orig_uv"] == [55.0, 50.0]

    seen_payloads = []

    def batch_transport(url, headers, payload, timeout_s):
        seen_payloads.append(payload)
        assert "full_frame" in payload["assets"]
        assert "target_detail" in payload["assets"]
        assert payload["state"]["coordinate_frame"] == "original_image"
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.04},
                    "batch_corroborated": {"type": "noul", "noul": 0.92},
                    "target_ok_pick": {"type": "noul", "noul": 0.94},
                    "target_ok_place": {"type": "noul", "noul": 0.89},
                }
            }
        )

    cfg = Sys1Config(backend="jev", enable_pre_action_corroboration=True)
    verifier = AsyncSys1Verifier(cfg, transport_fn=batch_transport)
    env = FrameEnvelope(frame_id=5, mono_ts=2.0, turn_id=1, generation=1, rgb_by_cam={"head": img})
    req = BatchCorroborateRequest(
        req_id="b1",
        turn_id=1,
        generation=1,
        frame=env,
        targets=(
            TargetPlanItem("pick", "red block", "head", (55.0, 50.0)),
            TargetPlanItem("place", "green plate", "head", (220.0, 150.0)),
        ),
        task_instruction="put red block on green plate",
    )
    v = verifier.corroborate_plan_batch_sync(req)
    assert len(seen_payloads) == 1
    assert v.status == "pass"
    assert v.directive == "continue"
    assert v.per_target_results["pick"]["coord_frame"] == "original_image"
    assert v.per_target_results["place"]["orig_uv"] == [220.0, 150.0]
    verifier.close()


def test_same_timestamp_heartbeat_isolation_and_stale_discard():
    tracker = SameTimestampFrameTracker()
    f1 = FrameEnvelope(frame_id=10, mono_ts=1.0, turn_id=1, cell_id="c1", generation=1, is_heartbeat=False)
    f2 = FrameEnvelope(frame_id=11, mono_ts=1.2, turn_id=1, cell_id="c1", generation=1, is_heartbeat=False)
    hb = FrameEnvelope(frame_id=12, mono_ts=1.4, turn_id=1, cell_id="c1", generation=1, is_heartbeat=True)

    assert tracker.ingest(f1, role="pre_action") is True
    assert tracker.ingest(f2, role="post_action") is True
    assert tracker.ingest(hb, role="obs") is True

    # Heartbeat MUST NEVER overwrite real pre/post action frames!
    before, after = tracker.get_before_after_pair("c1")
    assert before is f1 and after is f2
    assert tracker.latest_real is f2
    assert tracker.latest_heartbeat is hb

    # Generation advance immediately marks older in-flight responses stale
    def slow_transport(url, headers, payload, timeout_s):
        tracker_ref.advance_generation(2, turn_id=2)
        return 200, {}, json.dumps({"answers": {"is_occluded": {"noul": 0.0}, "subgoal_achieved": {"noul": 0.99}, "state_changed": {"noul": 0.99}, "verdict": {"choice": "PASS", "probabilities": {"PASS": 0.99}}}})

    cfg = Sys1Config(backend="jev", enable_silent_finish=True)
    verifier = AsyncSys1Verifier(cfg, transport_fn=slow_transport)
    tracker_ref = verifier.frames
    req = SubgoalVerifyRequest(req_id="stale1", turn_id=1, step_id="s1", generation=1, frame_id=11, mono_ts=1.2, subgoal="grasp")
    v = verifier.verify_subgoal_sync(req)
    assert v.stale_discarded is True
    assert v.silent_finish is False
    assert v.directive == "continue"
    verifier.close()


def test_object_agnostic_stall_guard():
    guard = ObjectAgnosticStallGuard(max_streak=3, visual_l1_eps=0.015, tcp_delta_eps_m=0.01)
    img1 = _textured_rgb(seed=10)
    img_changed = _textured_rgb(seed=99)

    assert guard.observe(FrameEnvelope(frame_id=1, mono_ts=1.0, rgb_by_cam={"head": img1}, fk_state={"tcp_xyz": [0.1, 0.2, 0.3], "gripper": 0.8}), subgoal_signature="pick").stalled is False
    # Heartbeats are ignored and do not increment streak
    assert guard.observe(FrameEnvelope(frame_id=2, mono_ts=1.1, rgb_by_cam={"head": img1}, is_heartbeat=True)).streak == 0
    assert guard.observe(FrameEnvelope(frame_id=3, mono_ts=2.0, rgb_by_cam={"head": img1}, fk_state={"tcp_xyz": [0.1, 0.2, 0.3], "gripper": 0.8}), subgoal_signature="pick").streak == 1
    assert guard.observe(FrameEnvelope(frame_id=4, mono_ts=3.0, rgb_by_cam={"head": img1}, fk_state={"tcp_xyz": [0.1, 0.2, 0.3], "gripper": 0.8}), subgoal_signature="pick").streak == 2
    sv = guard.observe(FrameEnvelope(frame_id=5, mono_ts=4.0, rgb_by_cam={"head": img1}, fk_state={"tcp_xyz": [0.1, 0.2, 0.3], "gripper": 0.8}), subgoal_signature="pick")
    assert sv.stalled is True and sv.streak == 3

    # Real progress resets streak
    sv_reset = guard.observe(FrameEnvelope(frame_id=6, mono_ts=5.0, rgb_by_cam={"head": img_changed}, fk_state={"tcp_xyz": [0.25, 0.2, 0.3], "gripper": 0.2}), subgoal_signature="place")
    assert sv_reset.stalled is False and sv_reset.streak == 0


def test_frame_validity_gate_d07_d08_d09_d10_and_motion_preempt():
    gate = FrameValidityGate()
    base = _textured_rgb(h=240, w=320, seed=42)
    assert gate.check("head", base, tcp_xyz=[0.0, 0.0, 0.5]).valid is True

    # D08 blackout
    black = np.zeros_like(base)
    r_d08 = gate.check("head", black, tcp_xyz=[0.0, 0.0, 0.5])
    assert r_d08.valid is False and r_d08.blackout_or_low_var is True

    # D09 global exposure jump (brightened uniformly while edge structure preserved)
    bright = np.clip(base.astype(np.int32) + 55, 0, 255).astype(np.uint8)
    r_d09 = gate.check("head", bright, tcp_xyz=[0.0, 0.0, 0.5])
    assert r_d09.valid is False and r_d09.exposure_jump is True

    # D10/D11 frozen frame while TCP moved > 10mm
    r_d10 = gate.check("head", base.copy(), tcp_xyz=[0.05, 0.0, 0.5])
    assert r_d10.valid is False and r_d10.frozen_frame is True

    # D07 viewpoint shift (completely scrambled background structure)
    shifted = np.flip(np.rot90(_textured_rgb(h=240, w=320, seed=123), 2), axis=1)
    r_d07 = gate.check("head", shifted, tcp_xyz=[0.0, 0.0, 0.5])
    assert r_d07.valid is False and r_d07.viewpoint_shift is True and r_d07.needs_recalibration is True

    # Mid-motion target move emits pure-RGB PreemptSignal (and respects commit_lock!)
    # Top-down camera at z=1.0 looking straight down at z=0.0
    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("head", focal=320.0, pose=pose_gl, width=320, height=240)

    def _scene_with_target(tx: int, ty: int) -> np.ndarray:
        im = np.full((240, 320, 3), 135, dtype=np.uint8)
        # Static tabletop border & room background (realistic scene variance)
        im[:35, :] = (65, 70, 80)
        im[210:, :] = (90, 85, 75)
        cv2.rectangle(im, (15, 50), (60, 110), (70, 120, 170), -1)
        cv2.rectangle(im, (tx - 12, ty - 12), (tx + 12, ty + 12), (220, 40, 40), -1)
        cv2.circle(im, (tx, ty), 6, (250, 240, 50), -1)
        return im

    img0 = _scene_with_target(160, 120)
    # Shift target +20px in x -> ~62.5mm at z=0 from 1m away with f=320
    img1 = _scene_with_target(180, 120)

    mon = PureRGBMotionMonitor(move_thresh_m=0.025)
    assert mon.start_tracking(anchor_id="obj1", cam="head", rgb=img0, target_xyz=(0.0, 0.0, 0.0), ref_uv=(160.0, 120.0), plane_z=0.0)

    env_moved = FrameEnvelope(frame_id=2, mono_ts=1.1, generation=1, rgb_by_cam={"head": img1}, camera_calib={"head": cam}, fk_state={"tcp_xyz": [0.0, 0.0, 0.6]})
    # Under commit_lock -> suppressed!
    _, sig_locked = mon.process_frame(env_moved, commit_locked=True)
    assert sig_locked is None

    # Reset & re-check without commit_lock -> fires PreemptSignal!
    mon.start_tracking(anchor_id="obj1", cam="head", rgb=img0, target_xyz=(0.0, 0.0, 0.0), ref_uv=(160.0, 120.0), plane_z=0.0)
    rep, sig = mon.process_frame(env_moved, commit_locked=False)
    assert rep.valid is True
    assert sig is not None
    assert sig.kind == "target_moved"
    assert sig.obstacle_provenance == "pure_rgb_triangulation"
    assert sig.displacement_m >= 0.05

    # Reject non-pure-RGB provenance
    with pytest.raises(ValueError):
        PreemptSignal(event_id="bad", kind="sudden_obstacle", arm="single", frame_id=1, mono_ts=0.0, generation=1, obstacle_provenance="sim_gt_bbox")


def test_live_sim_sys1_hook_end_to_end():
    from types import SimpleNamespace
    from robodive_v2.perception import PerceptionConfig, RoboDivePerceptionFacade

    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)

    def _scene(tx: int, ty: int) -> np.ndarray:
        im = np.full((240, 320, 3), 135, dtype=np.uint8)
        im[:35, :] = (65, 70, 80)
        im[210:, :] = (90, 85, 75)
        cv2.rectangle(im, (15, 50), (60, 110), (70, 120, 170), -1)
        cv2.rectangle(im, (tx - 12, ty - 12), (tx + 12, ty + 12), (220, 40, 40), -1)
        cv2.circle(im, (tx, ty), 6, (250, 240, 50), -1)
        return im

    class _MockHost:
        def __init__(self, img):
            self.img = img
            self.tcp_x = 0.0
            self.depth = False

        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=np.zeros((240, 320), dtype=bool))}

        def _tcp(self):
            t = np.eye(4)
            t[0, 3] = self.tcp_x
            t[2, 3] = 0.5
            return t

    facade = RoboDivePerceptionFacade(config=PerceptionConfig(enable_episode_thing_cache=True))
    emitted = []
    hook = LiveSimSys1Hook(PureRGBMotionMonitor(move_thresh_m=0.025), facade, on_preempt=emitted.append, benchmark="liberopro2")
    assert hook.default_head_cam() == "agentview"

    host = _MockHost(_scene(160, 120))
    thing = SimpleNamespace(id=1, label="red block", found=True, center_xyz=(0.0, 0.0, 0.0), top=0.0, size=(0.05, 0.05, 0.05), on_z=-0.05, err_mm=2.0, views=["agentview", "wrist"], grip_yaw=0.0, round=False)
    hook.on_after_dispatch("measure", ("red block",), {}, thing, host=host, sim_step=1)
    assert facade.thing_cache.get("red block") is not None

    # Arm tracking before non-contact goto
    hook.on_before_dispatch("goto", ((0.0, 0.0, 0.05),), {"contact": False}, host=host, commit_locked=False)
    assert hook.telemetry_snapshot()["tracks_armed"] == 1

    # D08 blackout frame -> blocked by validity gate, zero PreemptSignal!
    host.img = np.zeros((240, 320, 3), dtype=np.uint8)
    rep_d08, sig_d08 = hook.on_after_dispatch("goto", ((0.0, 0.0, 0.05),), {}, None, host=host, sim_step=2)
    assert rep_d08 is not None and rep_d08.blackout_or_low_var is True and sig_d08 is None

    # D10/D11 temporary frozen frame while TCP moved -> blocked by validity gate while preserving
    # valid pre-freeze 3D ThingCache (only permanent D07 viewpoint shift wipes dynamic 3D cache).
    host.img = _scene(160, 120)
    host.tcp_x = 0.05
    rep_d10, sig_d10 = hook.on_after_dispatch("wait", (1,), {}, None, host=host, sim_step=3)
    assert rep_d10 is not None and rep_d10.frozen_frame is True and sig_d10 is None
    assert facade.thing_cache.get("red block") is not None

    # Real target shift +20px -> emits pure-RGB PreemptSignal!
    host.img = _scene(180, 120)
    rep_mv, sig_mv = hook.on_after_dispatch("goto", ((0.0, 0.0, 0.05),), {}, None, host=host, sim_step=4)
    assert rep_mv is not None and rep_mv.valid is True
    assert sig_mv is not None and sig_mv.kind == "target_moved"
    assert len(emitted) == 1
    assert hook.telemetry_snapshot()["preempt_emitted"] == 1
    facade.close()


def test_live_hook_tall_object_zero_parallax_and_unarmed_validity_and_monochrome():
    from types import SimpleNamespace

    # Oblique ~45 deg camera looking at origin from (0, -0.7, 0.7)
    eye = np.array([0.0, -0.7, 0.7], dtype=np.float64)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    z_axis = eye - target  # OpenGL camera +Z points back toward eye
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose_gl = np.eye(4)
    pose_gl[:3, 0] = x_axis
    pose_gl[:3, 1] = y_axis
    pose_gl[:3, 2] = z_axis
    pose_gl[:3, 3] = eye
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)

    def _mono_scene(world_pt: tuple[float, float, float]) -> np.ndarray:
        im = np.full((240, 320, 3), 120, dtype=np.uint8)
        im[:35, :] = (65, 65, 65)
        im[210:, :] = (90, 90, 90)
        cv2.rectangle(im, (15, 50), (60, 110), (70, 70, 70), -1)
        px = cam.pixel(world_pt)
        u, v = int(round(px[0])), int(round(px[1]))
        # Monochrome high-contrast white/dark mug (a/b chroma std == 0!)
        cv2.rectangle(im, (u - 10, v - 10), (u + 10, v + 10), (245, 245, 245), -1)
        cv2.circle(im, (u, v), 5, (30, 30, 30), -1)
        return im

    class _Host:
        def __init__(self, img, rmask=None):
            self.img = img
            self.rmask = np.zeros((240, 320), dtype=bool) if rmask is None else rmask
            self.depth = False

        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}

        def _tcp(self):
            t = np.eye(4)
            t[2, 3] = 0.4
            return t

    mon = PureRGBMotionMonitor(move_thresh_m=0.025)
    emitted = []
    hook = LiveSimSys1Hook(mon, None, on_preempt=emitted.append, benchmark="liberopro2")

    # 1. Even BEFORE any track is armed, FrameValidityGate still catches D08 blackout!
    host = _Host(np.zeros((240, 320, 3), dtype=np.uint8))
    rep0, sig0 = hook.on_after_dispatch("wait", (1,), {}, None, host=host, sim_step=1)
    assert rep0 is not None and rep0.valid is False and rep0.blackout_or_low_var is True and sig0 is None

    # 2. Occluded reference patch refuses to arm
    host.img = _mono_scene((0.0, 0.0, 0.0))
    tall_thing = SimpleNamespace(id=2, label="white mug", found=True, center_xyz=(0.0, 0.0, 0.0), top=0.14)
    hook.on_after_dispatch("measure", ("white mug",), {}, tall_thing, host=host, sim_step=2)
    host.rmask = np.ones((240, 320), dtype=bool)
    hook.on_before_dispatch("goto", ((0.0, 0.0, 0.20),), {}, host=host)
    assert hook.telemetry_snapshot()["tracks_armed"] == 0

    # 3. Unoccluded tall static monochrome mug -> arms cleanly, 0 false preempts despite top=0.14 vs center_z=0.0!
    host.rmask = np.zeros((240, 320), dtype=bool)
    hook.on_before_dispatch("goto", ((0.0, 0.0, 0.20),), {}, host=host)
    assert hook.telemetry_snapshot()["tracks_armed"] == 1
    rep_static, sig_static = hook.on_after_dispatch("goto", ((0.0, 0.0, 0.20),), {}, None, host=host, sim_step=3)
    assert rep_static is not None and rep_static.valid is True
    assert sig_static is None and len(emitted) == 0

    # 4. Real 6cm horizontal shift of monochrome mug -> fires target_moved with dz == 0.0!
    assert hook.has_active_track() is True
    host.img = _mono_scene((0.06, 0.0, 0.0))
    rep_mv, sig_mv = hook.on_after_dispatch("goto", ((0.0, 0.0, 0.20),), {}, None, host=host, sim_step=82)
    assert rep_mv is not None and rep_mv.valid is True
    assert sig_mv is not None and sig_mv.kind == "target_moved"
    assert abs(sig_mv.delta_xyz_m[2]) < 1e-4
    assert sig_mv.displacement_m >= 0.045
    assert hook.peek_pending_preempt() is sig_mv

    # 5. Same sim_step=82 poll (e.g. Pre-Close gripper check right after goto) gets strictly monotonic frame_id!
    _, sig_mv2 = hook.poll_host_frame(host, sim_step=82)
    assert sig_mv2 is not None and sig_mv2.frame_id > sig_mv.frame_id
    consumed = hook.consume_pending_preempt()
    assert consumed is sig_mv2 and hook.peek_pending_preempt() is None

    # 6. Successful grasp disarms old pickup-spot track (avoiding carry-phase false preempts)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True), host=host, sim_step=94)
    assert hook.has_active_track() is False


def test_wave2b_live_hook_jev_k2_gate_and_one_shot_pre_descend():
    from types import SimpleNamespace
    from robodive_v2.perception import PerceptionConfig, RoboDivePerceptionFacade

    # Top-down wrist camera at (0, 0, 0.30) looking straight down at z=0.05
    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 0.30]
    w_cam = Camera("wrist", focal=320.0, pose=pose_gl, width=320, height=240)
    h_cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)

    def _wrist_scene(ox_m: float, oy_m: float) -> np.ndarray:
        im = np.full((240, 320, 3), 130, dtype=np.uint8)
        im[:30, :] = (70, 75, 80)
        px = w_cam.pixel((ox_m, oy_m, 0.05))
        u, v = int(round(px[0])), int(round(px[1]))
        cv2.circle(im, (u, v), 28, (220, 45, 45), -1)
        return im

    class _DualViewHost:
        def __init__(self, img):
            self.img = img
            self.depth = False

        def views(self):
            rm = np.zeros((240, 320), dtype=bool)
            return {
                "agentview": SimpleNamespace(image=self.img, camera=h_cam, robot=rm),
                "wrist": SimpleNamespace(image=self.img, camera=w_cam, robot=rm),
            }

        def _tcp(self):
            t = np.eye(4)
            t[2, 3] = 0.30
            return t

    host = _DualViewHost(_wrist_scene(0.015, 0.0))

    # 1. Default-OFF toggles are zero-cost no-ops
    hook_off = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        RoboDivePerceptionFacade(config=PerceptionConfig()),
        sys1_verifier=AsyncSys1Verifier(Sys1Config()),
        benchmark="liberopro2",
    )
    assert hook_off.verify_k2_standby_with_jev(host, subgoal_desc="place bowl", holding_now=False) == (False, None)
    assert hook_off.maybe_run_pre_descend(host, grasp_id="g1", planned_xyz=(0.0, 0.0, 0.05), target_z_top=0.05) is None

    # 2. Wave-2b enabled: JEV K=2 gate + 1-shot pre-descend
    def pass_transport(url, headers, payload, timeout_s):
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.05},
                    "subgoal_achieved": {"type": "noul", "noul": 0.92},
                    "state_changed": {"type": "noul", "noul": 0.90},
                    "verdict": {"type": "choice", "choice": "PASS", "probabilities": {"PASS": 0.93, "FAIL": 0.03, "AMBIGUOUS": 0.04}},
                }
            }
        )

    v_on = AsyncSys1Verifier(Sys1Config(backend="jev", enable_silent_finish=True), transport_fn=pass_transport)
    pf_on = RoboDivePerceptionFacade(config=PerceptionConfig(enable_pre_descend_refinement=True))
    hook_on = LiveSimSys1Hook(PureRGBMotionMonitor(), pf_on, sys1_verifier=v_on, benchmark="liberopro2")
    hook_on.capture_cell_before_frame(host, sim_step=10, turn_id=1, generation=1)

    # Placement with holding_now=False -> JEV approves K=2 swap!
    ok_place, verd_place = hook_on.verify_k2_standby_with_jev(
        host, subgoal_desc="place bowl on plate", holding_now=False, verify_mode="placement_verify", sim_step=20, turn_id=1, generation=1
    )
    assert ok_place is True and verd_place is not None and verd_place.silent_finish is True

    # Universal release guard: placement_verify with holding_now=True MUST NOT approve!
    ok_still_held, verd_held = hook_on.verify_k2_standby_with_jev(
        host, subgoal_desc="place bowl on plate", holding_now=True, verify_mode="placement_verify", sim_step=21, turn_id=1, generation=1
    )
    assert ok_still_held is False and verd_held is not None and verd_held.directive == "continue"

    # D08 blackout frame -> rejected BEFORE calling JEV (zero hard veto, safe fallback)
    host.img = np.zeros((240, 320, 3), dtype=np.uint8)
    ok_d08, verd_d08 = hook_on.verify_k2_standby_with_jev(
        host, subgoal_desc="grasp bowl", holding_now=True, sim_step=22, turn_id=1, generation=1
    )
    assert ok_d08 is False and verd_d08 is None

    # 1-Shot Pre-Descend wrist refinement (~15mm X shift) applies once and refuses duplicate shot
    host.img = _wrist_scene(0.015, 0.0)
    res1 = hook_on.maybe_run_pre_descend(host, grasp_id="grasp_1", planned_xyz=(0.0, 0.0, 0.05), target_z_top=0.05)
    assert res1 is not None and res1.applied is True and abs(res1.refined_xy[0] - 0.015) < 0.005
    res2 = hook_on.maybe_run_pre_descend(host, grasp_id="grasp_1", planned_xyz=(0.0, 0.0, 0.05), target_z_top=0.05)
    assert res2 is not None and res2.applied is False and "already_consumed" in res2.reason

    tel = hook_on.telemetry_snapshot()
    assert tel["jev_k2_checks"] == 2
    assert tel["jev_k2_swaps_approved"] == 1
    assert tel["jev_k2_fallbacks"] == 2
    assert tel["pre_descend_shots"] == 2
    assert tel["pre_descend_applied"] == 1
    v_on.close()
    pf_on.close()
    hook_off.perception_facade.close()
    hook_off.sys1_verifier.close()


def test_wave3_lookalike_distractor_zero_false_preempt_and_sam3_confirm_and_d07_note():
    from types import SimpleNamespace

    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)

    def _two_bowl_scene(b1_uv: tuple[int, int], b2_uv: tuple[int, int], occlude_b1: bool = False) -> np.ndarray:
        im = np.full((240, 320, 3), 145, dtype=np.uint8)
        im[:35, :] = (65, 70, 80)
        im[210:, :] = (90, 85, 75)
        cv2.rectangle(im, (15, 50), (60, 110), (70, 120, 170), -1)
        # Identical monochrome black bowls #1 and #2
        for u, v in (b1_uv, b2_uv):
            cv2.circle(im, (u, v), 14, (25, 25, 25), -1)
            cv2.circle(im, (u, v), 7, (75, 75, 75), 2)
        if occlude_b1:
            # Arm shadow/body partially covers Bowl #1
            cv2.rectangle(im, (b1_uv[0] - 12, b1_uv[1] - 12), (b1_uv[0] + 8, b1_uv[1] + 12), (210, 210, 210), -1)
        return im

    class _MockHost:
        def __init__(self, img, rmask=None):
            self.img = img
            self.rmask = np.zeros((240, 320), dtype=bool) if rmask is None else rmask
            self.depth = False

        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}

        def _tcp(self):
            t = np.eye(4)
            t[2, 3] = 0.4
            return t

    # Bowl #1 at (140, 120), identical static distractor Bowl #2 at (190, 120) (~15.6cm away)
    im0 = _two_bowl_scene((140, 120), (190, 120), occlude_b1=False)
    pt0 = tuple(float(v) for v in cam.on_plane([(140.0, 120.0)], 0.0)[0])
    host = _MockHost(im0)

    sam3_mode = {"kind": "accept"}

    def _sam3_confirm(cam_name, uv, rmask):
        m = np.zeros((240, 320), dtype=bool)
        if sam3_mode["kind"] == "reject_empty":
            return None
        if sam3_mode["kind"] == "reject_robot":
            m[105:135, 145:175] = True
            return m
        # Accurate SAM3 mask centered on real moved Bowl #1 at (168, 120)
        cv2.circle(m.view(np.uint8), (168, 120), 14, 1, -1)
        return m

    emitted = []
    hook = LiveSimSys1Hook(
        PureRGBMotionMonitor(move_thresh_m=0.025),
        None,
        on_preempt=emitted.append,
        sam3_confirm_fn=_sam3_confirm,
        benchmark="liberopro2",
    )
    hook.on_after_dispatch("measure", ("bowl",), {}, SimpleNamespace(id=1, label="bowl", found=True, center_xyz=pt0, top=0.05), host=host, sim_step=1)
    assert hook.measured_thing_count() == 1
    hook.on_before_dispatch("goto", ((pt0[0], pt0[1], 0.08),), {}, host=host)
    assert hook.has_active_track() is True

    # 1. Arm occludes Bowl #1 -> MUST NOT jump to identical static distractor Bowl #2 (EVEN without robot_mask!)
    host.img = _two_bowl_scene((140, 120), (190, 120), occlude_b1=True)
    host.rmask = np.zeros((240, 320), dtype=bool)
    rep_occ, sig_occ = hook.on_after_dispatch("goto", ((pt0[0], pt0[1], 0.02),), {}, SimpleNamespace(notes=[]), host=host, sim_step=2)
    assert rep_occ is not None and rep_occ.valid is True
    assert sig_occ is None and len(emitted) == 0

    # 2. Real D01 move of Bowl #1 from (140,120) -> (168,120) (+8.75cm): Stage-2 SAM3 rejects when empty, accepts & refines when valid!
    host.img = _two_bowl_scene((168, 120), (190, 120), occlude_b1=False)
    sam3_mode["kind"] = "reject_empty"
    _, sig_rej = hook.poll_host_frame(host, sim_step=3)
    assert sig_rej is None and hook.telemetry_snapshot()["sam3_confirm_rejected"] == 1

    sam3_mode["kind"] = "accept"
    _, sig_ok = hook.poll_host_frame(host, sim_step=4)
    assert sig_ok is not None and sig_ok.kind == "target_moved"
    assert sig_ok.displacement_m >= 0.075
    assert hook.telemetry_snapshot()["sam3_confirm_accepted"] == 1
    assert len(emitted) == 1

    # 3. D07 viewpoint shift attaches pure-RGB sensor-gate advisory note to Move.notes
    host.img = np.flip(np.rot90(_textured_rgb(h=240, w=320, seed=123), 2), axis=1)
    mv_res = SimpleNamespace(notes=[])
    rep_d07, sig_d07 = hook.on_after_dispatch("goto", ((pt0[0], pt0[1], 0.08),), {}, mv_res, host=host, sim_step=5)
    assert rep_d07 is not None and rep_d07.viewpoint_shift is True and sig_d07 is None
    assert any("sys1_sensor_gate" in n and "viewpoint shifted" in n for n in mv_res.notes)

    # 4. Wave-3b carry-phase guard: while holding=True, goto toward measured receptacle MUST NOT arm tracking!
    #    (Start fresh episode after D07 since permanent D07 disables monocular ray_plane on shifted agentview.)
    hook.reset_episode()
    host.img = im0
    hook.on_after_dispatch("measure", ("bowl",), {}, SimpleNamespace(id=1, label="bowl", found=True, center_xyz=pt0, top=0.05), host=host, sim_step=1)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True), host=host, sim_step=6)
    assert hook.has_active_track() is False
    hook.on_before_dispatch("goto", ((pt0[0], pt0[1], 0.08),), {}, host=host)
    assert hook.has_active_track() is False
    # After gripper('open') releases object (holding=False), arming works cleanly again
    hook.on_after_dispatch("gripper", ("open",), {}, SimpleNamespace(holding=False), host=host, sim_step=7)
    hook.on_before_dispatch("goto", ((pt0[0], pt0[1], 0.08),), {}, host=host)
    assert hook.has_active_track() is True

    # 5. Wave-3b intermediate-step JEV prompt: never passes full-episode instruction as subgoal!
    seen_subgoals = []

    def _capture_transport(url, headers, payload, timeout_s):
        seen_subgoals.append(payload["state"]["subgoal"])
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.05},
                    "subgoal_achieved": {"type": "noul", "noul": 0.88},
                    "state_changed": {"type": "noul", "noul": 0.90},
                    "verdict": {"type": "choice", "choice": "PASS", "probabilities": {"PASS": 0.90}},
                }
            }
        )

    v_cap = AsyncSys1Verifier(Sys1Config(backend="jev", enable_silent_finish=True), transport_fn=_capture_transport)
    hook_jev = LiveSimSys1Hook(PureRGBMotionMonitor(), None, sys1_verifier=v_cap, benchmark="liberopro2")
    ok_mid, _ = hook_jev.verify_k2_standby_with_jev(
        host, subgoal_desc="Confirm motion completed cleanly for: put the cream cheese in the bowl", sim_step=10, turn_id=2, generation=1
    )
    assert ok_mid is True
    assert len(seen_subgoals) == 1
    assert "cream cheese" not in seen_subgoals[0]
    assert "intermediate waypoint" in seen_subgoals[0]
    # Physical grasp guard: grasp_verify while holding_now=False must refuse without approving
    ok_empty_grasp, _ = hook_jev.verify_k2_standby_with_jev(
        host, subgoal_desc="grasp", verify_mode="grasp_verify", holding_now=False, sim_step=11, turn_id=2, generation=1
    )
    assert ok_empty_grasp is False

    # Asymmetric Visual Anomaly Shield (Wave-3c):
    # - When holding_now=True (proprioception confirmed) & JEV is mildly uncertain (0.45, FAIL=0.72 < 0.85) -> APPROVE!
    def _uncertain_transport(url, headers, payload, timeout_s):
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.08},
                    "subgoal_achieved": {"type": "noul", "noul": 0.45},
                    "state_changed": {"type": "noul", "noul": 0.70},
                    "verdict": {"type": "choice", "choice": "FAIL", "probabilities": {"PASS": 0.28, "FAIL": 0.72}},
                }
            }
        )

    v_unc = AsyncSys1Verifier(Sys1Config(backend="jev", enable_silent_finish=True), transport_fn=_uncertain_transport)
    hook_unc = LiveSimSys1Hook(PureRGBMotionMonitor(), None, sys1_verifier=v_unc, benchmark="liberopro2")
    ok_grasp_unc, _ = hook_unc.verify_k2_standby_with_jev(
        host, subgoal_desc="grasp", verify_mode="grasp_verify", holding_now=True, sim_step=12, turn_id=3, generation=1
    )
    assert ok_grasp_unc is True
    # Placement STILL requires strict visual PASS >= 0.80 -> REJECT on uncertain JEV!
    ok_place_unc, _ = hook_unc.verify_k2_standby_with_jev(
        host, subgoal_desc="place", verify_mode="placement_verify", holding_now=False, sim_step=13, turn_id=3, generation=1
    )
    assert ok_place_unc is False

    # High-confidence visual anomaly (p_subgoal=0.05, FAIL=0.95) -> REJECT even on motion_verify!
    def _hard_fail_transport(url, headers, payload, timeout_s):
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.05},
                    "subgoal_achieved": {"type": "noul", "noul": 0.05},
                    "state_changed": {"type": "noul", "noul": 0.10},
                    "verdict": {"type": "choice", "choice": "FAIL", "probabilities": {"PASS": 0.05, "FAIL": 0.95}},
                }
            }
        )

    v_hf = AsyncSys1Verifier(Sys1Config(backend="jev", enable_silent_finish=True), transport_fn=_hard_fail_transport)
    hook_hf = LiveSimSys1Hook(PureRGBMotionMonitor(), None, sys1_verifier=v_hf, benchmark="liberopro2")
    ok_hf, _ = hook_hf.verify_k2_standby_with_jev(
        host, subgoal_desc="move", verify_mode="motion_verify", holding_now=False, sim_step=14, turn_id=4, generation=1
    )
    assert ok_hf is False
    v_cap.close()
    v_unc.close()
    v_hf.close()


def test_wave4_check_scene_changed_outside_robot_d02_vs_base_and_d09():
    from types import SimpleNamespace

    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)

    def _scene(
        arm_rect: tuple[int, int, int, int],
        obj_present: bool,
        basket_uv: tuple[int, int],
        luma_delta: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        im = np.full((240, 320, 3), 135, dtype=np.uint8)
        im[:30, :] = (65, 70, 80)
        im[210:, :] = (90, 85, 75)
        # Static background tabletop texture & fixtures (realistic scene edge structure)
        for gx in range(20, 310, 45):
            cv2.line(im, (gx, 32), (gx, 208), (45, 50, 55), 3)
        for gy in (65, 115, 165):
            cv2.line(im, (10, gy), (310, gy), (50, 55, 60), 3)
        cv2.rectangle(im, (15, 170), (55, 205), (40, 180, 70), -1)
        cv2.circle(im, (175, 55), 14, (40, 60, 210), -1)
        # Target object at grasp zone (110, 130)
        if obj_present:
            cv2.circle(im, (110, 130), 12, (210, 180, 40), -1)
        # Distant receptacle (basket) far from grasp zone
        bu, bv = basket_uv
        cv2.rectangle(im, (bu - 26, bv - 20), (bu + 26, bv + 20), (165, 95, 45), -1)
        cv2.rectangle(im, (bu - 20, bv - 14), (bu + 20, bv + 14), (40, 30, 25), -1)
        # Robot arm body + matching FK RobotPixels mask
        rm = np.zeros((240, 320), dtype=bool)
        x0, y0, x1, y1 = arm_rect
        cv2.rectangle(im, (x0, y0), (x1, y1), (225, 225, 230), -1)
        rm[y0:y1, x0:x1] = True
        if luma_delta != 0:
            im = np.clip(im.astype(np.int32) + int(luma_delta), 0, 255).astype(np.uint8)
        return im, rm

    class _Host:
        def __init__(self, img, rmask, tcp_xyz):
            self.img = img
            self.rmask = rmask
            self.tcp_xyz = tcp_xyz
            self.depth = False

        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}

        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = self.tcp_xyz
            return t

    hook = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="liberopro2")
    obj_pt = tuple(float(v) for v in cam.on_plane([(110.0, 130.0)], 0.0)[0])

    # 1. Static BASE: arm moves across table & picks up target at (110, 130); basket stays at (240, 120) -> MUST BE False!
    im0, rm0 = _scene((10, 40, 60, 150), obj_present=True, basket_uv=(240, 120))
    host = _Host(im0, rm0, (obj_pt[0], obj_pt[1], 0.15))
    hook.capture_cell_before_frame(host, sim_step=10)
    im_base_after, rm_base_after = _scene((70, 50, 125, 160), obj_present=False, basket_uv=(240, 120))
    host.img, host.rmask, host.tcp_xyz = im_base_after, rm_base_after, (obj_pt[0], obj_pt[1], 0.05)
    changed_base, reason_base = hook.check_scene_changed_outside_robot(host)
    assert changed_base is False and reason_base == "ok"

    # 2. D09 global illumination jump (+55 brightness) -> ignored by FrameValidityGate (MUST BE False!)
    host.img, host.rmask = im0, rm0
    hook.capture_cell_before_frame(host, sim_step=20)
    im_d09, rm_d09 = _scene((10, 40, 60, 150), obj_present=True, basket_uv=(240, 120), luma_delta=55)
    host.img, host.rmask = im_d09, rm_d09
    changed_d09, reason_d09 = hook.check_scene_changed_outside_robot(host)
    assert changed_d09 is False and "d09" in reason_d09

    # 3. Real D02 receptacle teleport: basket jumps from (240, 120) -> (265, 175) outside robot_mask & grasp zone -> MUST BE True!
    host.img, host.rmask = im0, rm0
    hook.capture_cell_before_frame(host, sim_step=30)
    im_d02, rm_d02 = _scene((70, 50, 125, 160), obj_present=False, basket_uv=(265, 175))
    host.img, host.rmask = im_d02, rm_d02
    changed_d02, reason_d02 = hook.check_scene_changed_outside_robot(host)
    assert changed_d02 is True and "scene_changed_outside_robot" in reason_d02
    assert hook.telemetry_snapshot()["scene_change_k2_blocks"] == 1

    # 4. RoboDojo static-env bypass: deformable/large object shift does NOT false-block K=2, while D08 still blocks!
    hook_rd = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="robodojo")
    host.img, host.rmask = im0, rm0
    hook_rd.capture_cell_before_frame(host, sim_step=40)
    host.img, host.rmask = im_d02, rm_d02
    ch_rd, why_rd = hook_rd.check_scene_changed_outside_robot(host)
    assert ch_rd is False and why_rd == "robodojo_static_env"

    # 5. Wave-5 Doppio-aligned zero-blocking async pre-action target_detail aim advisor + generation fence
    seen_aim_states = []

    def _diverge_aim_transport(url, headers, payload, timeout_s):
        seen_aim_states.append(str(payload.get("state", "")))
        return 200, {}, json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.04},
                    "batch_corroborated": {"type": "noul", "noul": 0.04},
                    "target_ok_thing_1_obj": {"type": "noul", "noul": 0.04},
                }
            }
        )

    v_aim = AsyncSys1Verifier(
        Sys1Config(backend="jev", enable_pre_action_corroboration=True),
        transport_fn=_diverge_aim_transport,
    )
    hook_aim = LiveSimSys1Hook(PureRGBMotionMonitor(), None, sys1_verifier=v_aim, benchmark="liberopro2")
    host.img, host.rmask = im0, rm0
    hook_aim.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=obj_pt, top=0.05), host=host, sim_step=1)
    assert abs((hook_aim.get_nearest_cached_top_z((obj_pt[0] + 0.02, obj_pt[1])) or 0.0) - 0.05) < 1e-6
    assert hook_aim.get_nearest_cached_top_z((obj_pt[0] + 0.50, obj_pt[1])) is None
    # Pre-grasp hover z = obj_pt[2] + 0.14 must project XY onto target Z plane (not mid-air above object!)
    hover_xyz = (obj_pt[0], obj_pt[1], obj_pt[2] + 0.14)
    exp_uv = cam.pixel(obj_pt)
    air_uv = cam.pixel(hover_xyz)
    assert float(np.hypot(exp_uv[0] - air_uv[0], exp_uv[1] - air_uv[1])) > 5.0
    hook_aim.on_before_dispatch("goto", (hover_xyz,), {}, host=host)
    assert hook_aim.telemetry_snapshot()["jev_aim_checks"] == 1
    # Wait briefly for fast mock transport, then verify non-blocking advisory note on Move.notes (ZERO hard veto!)
    time.sleep(0.05)
    assert seen_aim_states and f"[{exp_uv[0]:.1f}, {exp_uv[1]:.1f}]" in seen_aim_states[0]
    mv = SimpleNamespace(notes=[])
    hook_aim.on_after_dispatch("goto", (hover_xyz,), {}, mv, host=host, sim_step=2)
    assert hook_aim.telemetry_snapshot()["jev_aim_diverged"] == 1
    assert any("sys1_aim_advisory" in n for n in mv.notes)

    # Generation advance cancels & invalidates in-flight aim checks (Doppio V5 fix)
    hook_aim.on_before_dispatch("goto", ((obj_pt[0], obj_pt[1], 0.08),), {}, host=host)
    hook_aim.on_generation_change(99, turn_id=5)
    div_stale, _ = hook_aim.poll_async_aim_advisory(timeout_s=0.05)
    assert div_stale is False
    assert v_aim.frames.active_generation == 99
    v_aim.close()


def test_wave6_contact_zoom_and_no_effect_and_failure_dedup():
    from types import SimpleNamespace

    # 1. Pure-RGB 2.5x contact zoom macro crop: ZERO overlays, raw pixels preserved (<1ms CPU)
    rgb = np.full((240, 320, 3), 90, dtype=np.uint8)
    cv2.rectangle(rgb, (145, 105), (175, 135), (20, 210, 140), -1)  # distinctive mint patch at center
    crop = render_contact_zoom_rgb(rgb, (160.0, 120.0), zoom_factor=2.5, out_size=320)
    assert crop is not None and crop.shape == (320, 320, 3) and crop.dtype == np.uint8
    # Center pixel MUST be raw mint color (20, 210, 140) — proves ZERO crosshair/text overlay!
    center_px = crop[160, 160]
    assert int(center_px[0]) < 40 and int(center_px[1]) > 190 and int(center_px[2]) > 120

    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)
    tcp_center = tuple(float(v) for v in cam.on_plane([(160.0, 120.0)], 0.0)[0])

    class _Host:
        def __init__(self, img, tcp):
            self.img = img
            self.tcp = tcp
            self.depth = False

        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=np.zeros((240, 320), dtype=bool))}

        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = self.tcp
            return t

    host = _Host(rgb, tcp_center)
    hook = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="liberopro2", max_contact_zooms_per_episode=3)
    assert hook.telemetry_snapshot()["contact_zoom_rendered"] == 0
    z_cam, z_rgb = hook.render_contact_zoom_for_host(host, zoom_factor=2.5, out_size=320)
    assert z_cam == "agentview" and z_rgb is not None and z_rgb.shape == (320, 320, 3)
    # Duplicate TCP pose (<1.5cm move) is suppressed to avoid visual token bloat
    z_dup_cam, z_dup_rgb = hook.render_contact_zoom_for_host(host, zoom_factor=2.5, out_size=320)
    assert z_dup_cam is None and z_dup_rgb is None
    # Moving >=2cm allows next zoom; per-episode cap stops at 3
    host.tcp = (tcp_center[0] + 0.03, tcp_center[1], tcp_center[2])
    z_cam2, z_jpg = hook.render_contact_zoom_for_host(host, zoom_factor=2.5, out_size=320, as_jpeg=True)
    assert z_cam2 == "agentview" and isinstance(z_jpg, bytes) and len(z_jpg) > 500
    host.tcp = (tcp_center[0] + 0.06, tcp_center[1], tcp_center[2])
    z_cam3, z_rgb3 = hook.render_contact_zoom_for_host(host, zoom_factor=2.5, out_size=320)
    assert z_cam3 == "agentview" and z_rgb3 is not None
    host.tcp = (tcp_center[0] + 0.09, tcp_center[1], tcp_center[2])
    z_cam4, z_rgb4 = hook.render_contact_zoom_for_host(host, zoom_factor=2.5, out_size=320)
    assert z_cam4 is None and z_rgb4 is None
    assert hook.telemetry_snapshot()["contact_zoom_rendered"] == 3
    host.tcp = tcp_center

    # 2. Single-step NO EFFECT factual feedback (0 bytes on progress, ZERO hard veto on step 1)
    guard = ObjectAgnosticStallGuard(max_streak=3)
    f0 = FrameEnvelope(frame_id=1, mono_ts=1.0, rgb_by_cam={"agentview": rgb}, fk_state={"tcp_xyz": [0.1, 0.2, 0.3], "gripper": 0.5})
    v0 = guard.observe(f0)
    assert v0.stalled is False and v0.no_effect is False and v0.no_effect_note == ""
    f1 = FrameEnvelope(frame_id=2, mono_ts=2.0, rgb_by_cam={"agentview": rgb.copy()}, fk_state={"tcp_xyz": [0.1, 0.2, 0.3], "gripper": 0.5})
    v1 = guard.observe(f1)
    assert v1.stalled is False and v1.no_effect is True and "[obs] NO EFFECT" in v1.no_effect_note
    rgb_moved = rgb.copy()
    cv2.circle(rgb_moved, (60, 60), 30, (240, 40, 40), -1)
    f2 = FrameEnvelope(frame_id=3, mono_ts=3.0, rgb_by_cam={"agentview": rgb_moved}, fk_state={"tcp_xyz": [0.15, 0.2, 0.3], "gripper": 0.5})
    v2 = guard.observe(f2)
    assert v2.stalled is False and v2.no_effect is False and v2.no_effect_note == ""

    # LiveSimSys1Hook.check_single_step_no_effect end-to-end + EffortRouter visual anomaly signal
    hook.capture_cell_before_frame(host, sim_step=10)
    ne1, note1 = hook.check_single_step_no_effect(host)
    assert ne1 is True and "NO EFFECT" in note1
    assert hook.consume_turn_visual_anomaly() == "no_effect"
    assert hook.consume_turn_visual_anomaly() == ""
    host.img = rgb_moved
    host.tcp = (tcp_center[0] + 0.05, tcp_center[1], tcp_center[2])
    ne2, note2 = hook.check_single_step_no_effect(host)
    assert ne2 is False and note2 == ""

    # 3. Numeric-normalized physical FailureDeduplicator & Blocked-Inventory (single-episode reset!)
    assert normalize_failure_cause("NotExecuted: goto(0.512, -0.140, 0.08) blocked at dist=0.03m") == normalize_failure_cause(
        "NotExecuted: goto(0.525, -0.135, 0.09) blocked at dist=0.04m"
    )
    r1 = hook.record_physical_failure("NotExecuted: goto(0.51, -0.14) blocked")
    assert r1.count == 1 and r1.advisory_note == ""
    r2 = hook.record_physical_failure("NotExecuted: goto(0.52, -0.13) blocked")
    assert r2.count == 2 and "(repeated 2 times)" in r2.collapsed_msg and r2.advisory_note == ""
    r3 = hook.record_physical_failure("NotExecuted: goto(0.53, -0.12) blocked")
    assert r3.count == 3 and "Repeated identical physical failure (3 times)" in r3.advisory_note
    assert len(hook.failure_deduplicator.blocked_inventory()) == 1
    hook.reset_episode()
    assert hook.failure_deduplicator.blocked_inventory() == ()
    assert hook.telemetry_snapshot()["contact_zoom_rendered"] == 0
    assert hook.telemetry_snapshot()["no_effect_notes"] == 0


def test_wave6_motion_monitor_texture_global_fallback_distinct_peak_velocity_coast():
    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)

    def _base_table() -> np.ndarray:
        im = np.full((240, 320, 3), 125, dtype=np.uint8)
        for gx in range(25, 310, 45):
            cv2.line(im, (gx, 10), (gx, 230), (80, 82, 85), 2)
        for gy in range(25, 230, 45):
            cv2.line(im, (10, gy), (310, gy), (80, 82, 85), 2)
        return im

    def _draw_textured_target(im: np.ndarray, cx: int, cy: int) -> None:
        # Distinctive patterned target (high local texture, asymmetric color corners)
        cv2.rectangle(im, (cx - 10, cy - 10), (cx + 10, cy + 10), (220, 70, 30), -1)
        cv2.rectangle(im, (cx - 6, cy - 6), (cx + 1, cy + 1), (30, 200, 230), -1)
        cv2.circle(im, (cx + 4, cy + 4), 4, (240, 230, 40), -1)

    # 1. Anchor spatial texture gate rejects flat uniform patch
    mon = PureRGBMotionMonitor(search_radius_px=40, min_anchor_texture_ptp=8)
    flat_img = _base_table()
    # Pick a clean uniform region with no grid lines inside [20..40, 20..40]
    flat_img[100:140, 100:140] = (128, 128, 128)
    p_flat = tuple(float(v) for v in cam.on_plane([(120.0, 120.0)], 0.0)[0])
    assert mon.start_tracking(anchor_id="flat", cam="agentview", rgb=flat_img, target_xyz=p_flat, ref_uv=(120.0, 120.0)) is False

    # 2. Full-frame change-masked fallback catches 150px teleport far beyond search_radius_px=40
    im0 = _base_table()
    _draw_textured_target(im0, 60, 120)
    p0 = tuple(float(v) for v in cam.on_plane([(60.0, 120.0)], 0.0)[0])
    assert mon.start_tracking(anchor_id="obj", cam="agentview", rgb=im0, target_xyz=p0, ref_uv=(60.0, 120.0)) is True

    im_far = _base_table()
    _draw_textured_target(im_far, 240, 120)  # 180px jump > 40px local window!
    p_far_exp = cam.on_plane([(240.0, 120.0)], 0.0)[0]
    env_far = FrameEnvelope(frame_id=2, mono_ts=1.0, rgb_by_cam={"agentview": im_far}, camera_calib={"agentview": cam})
    rep_far, sig_far = mon.process_frame(env_far)
    assert rep_far.valid is True and sig_far is not None and sig_far.kind == "target_moved"
    assert abs(sig_far.new_target_xyz[0] - float(p_far_exp[0])) < 0.015

    # 3. Second-peak distinctness rejects ambiguous duplicate changed targets (best - second < 0.10)
    mon_dup = PureRGBMotionMonitor(search_radius_px=40, min_second_peak_margin=0.10)
    assert mon_dup.start_tracking(anchor_id="obj", cam="agentview", rgb=im0, target_xyz=p0, ref_uv=(60.0, 120.0)) is True
    im_dup = _base_table()
    _draw_textured_target(im_dup, 180, 90)
    _draw_textured_target(im_dup, 240, 150)  # identical twin changed peak -> ambiguous!
    rep_dup, sig_dup = mon_dup.process_frame(
        FrameEnvelope(frame_id=2, mono_ts=1.0, rgb_by_cam={"agentview": im_dup}, camera_calib={"agentview": cam})
    )
    assert rep_dup.valid is True and sig_dup is None

    # 4. Dual physical + pixel gate: sub-6px jitter does NOT trigger (zero static IBVS!)
    mon_jit = PureRGBMotionMonitor(move_thresh_m=0.005, min_disp_px=6.0)
    assert mon_jit.start_tracking(anchor_id="obj", cam="agentview", rgb=im0, target_xyz=p0, ref_uv=(60.0, 120.0)) is True
    im_jit = _base_table()
    _draw_textured_target(im_jit, 63, 120)  # only 3px shift (< 6px min_disp_px)
    _, sig_jit = mon_jit.process_frame(
        FrameEnvelope(frame_id=2, mono_ts=1.0, rgb_by_cam={"agentview": im_jit}, camera_calib={"agentview": cam})
    )
    assert sig_jit is None

    # 5. Pure-RGB 1.0s velocity fit + bounded lead extrapolation + short occlusion coasting + commit_locked freeze
    mon_v = PureRGBMotionMonitor(search_radius_px=120, vel_min_points=4, vel_lead_s=0.15)
    assert mon_v.start_tracking(anchor_id="mv", cam="agentview", rgb=im0, target_xyz=p0, ref_uv=(60.0, 120.0)) is True
    last_sig = None
    last_raw_x = 0.0
    for step_i, u_pos in enumerate((84, 100, 116, 132), start=1):
        im_t = _base_table()
        _draw_textured_target(im_t, u_pos, 120)
        last_raw_x = float(cam.on_plane([(float(u_pos), 120.0)], 0.0)[0][0])
        _, last_sig = mon_v.process_frame(
            FrameEnvelope(
                frame_id=10 + step_i,
                mono_ts=10.0 + 0.1 * step_i,
                rgb_by_cam={"agentview": im_t},
                camera_calib={"agentview": cam},
            )
        )
    assert last_sig is not None and last_sig.occluded is False
    # Velocity is +x -> lead-extrapolated x MUST be strictly ahead of raw_x!
    assert last_sig.new_target_xyz[0] > last_raw_x + 0.01

    # Next frame: arm occludes origin -> coasts along fitted velocity (occluded=True)
    rm_occ = np.zeros((240, 320), dtype=bool)
    rm_occ[100:145, 45:80] = True
    _, sig_coast = mon_v.process_frame(
        FrameEnvelope(
            frame_id=15,
            mono_ts=10.55,
            rgb_by_cam={"agentview": im_t},
            robot_masks_by_cam={"agentview": rm_occ},
            camera_calib={"agentview": cam},
        )
    )
    assert sig_coast is not None and sig_coast.occluded is True and sig_coast.new_target_xyz[0] > last_raw_x

    # During commit_locked=True, NEVER preempt active contact!
    _, sig_locked = mon_v.process_frame(
        FrameEnvelope(
            frame_id=16,
            mono_ts=10.65,
            rgb_by_cam={"agentview": im_t},
            robot_masks_by_cam={"agentview": rm_occ},
            camera_calib={"agentview": cam},
        ),
        commit_locked=True,
    )
    assert sig_locked is None


def test_wave7_d11_all_freeze_d07_permanent_fallback_hysteresis_and_age_fence():
    from types import SimpleNamespace

    # 1. D11 freeze_modalities="all": identical RGB hash after action_dispatched=True MUST flag frozen_frame
    #    even when TCP is identically frozen!
    gate = FrameValidityGate()
    im_ref = _textured_rgb(240, 320, seed=7)
    r0 = gate.check("agentview", im_ref, tcp_xyz=(0.2, 0.0, 0.3), is_heartbeat=False)
    assert r0.valid is True
    # Heartbeat frame with identical hash is still ignored
    r_hb = gate.check("agentview", im_ref.copy(), tcp_xyz=(0.2, 0.0, 0.3), is_heartbeat=True)
    assert r_hb.valid is True
    # Real post-action frames with identical RGB + frozen TCP: 1st tiny nudge tolerated (0% FPR),
    # 2nd consecutive dispatched frozen frame -> caught cleanly as D11!
    r_d11_1 = gate.check("agentview", im_ref.copy(), tcp_xyz=(0.2, 0.0, 0.3), is_heartbeat=False, action_dispatched=True)
    assert r_d11_1.valid is True
    r_d11_2 = gate.check("agentview", im_ref.copy(), tcp_xyz=(0.2, 0.0, 0.3), is_heartbeat=False, action_dispatched=True)
    assert r_d11_2.valid is False and r_d11_2.frozen_frame is True and "d11" in r_d11_2.reason

    # 2. StallGuard skips zero-progress accumulation during sensor_outage (D08 blackout / D10-D11 freeze)
    guard = ObjectAgnosticStallGuard(max_streak=2)
    f0 = FrameEnvelope(frame_id=1, mono_ts=1.0, rgb_by_cam={"agentview": im_ref}, fk_state={"tcp_xyz": [0.2, 0.0, 0.3], "gripper": 0.5})
    guard.observe(f0)
    f1 = FrameEnvelope(frame_id=2, mono_ts=2.0, rgb_by_cam={"agentview": im_ref.copy()}, fk_state={"tcp_xyz": [0.2, 0.0, 0.3], "gripper": 0.5})
    v_out1 = guard.observe(f1, sensor_outage=True)
    v_out2 = guard.observe(f1, sensor_outage=True)
    assert v_out1.stalled is False and v_out2.stalled is False and v_out2.no_effect is False and v_out2.streak == 0

    # 3. Three-state preempt hysteresis (confirm_frames=2) + 0.65s frame-age fence + scene_nonstationary
    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)
    im_b = np.full((240, 320, 3), 125, dtype=np.uint8)
    for gx in range(25, 310, 45):
        cv2.line(im_b, (gx, 10), (gx, 230), (80, 82, 85), 2)
    for gy in range(25, 230, 45):
        cv2.line(im_b, (10, gy), (310, gy), (80, 82, 85), 2)
    im_t0 = im_b.copy()
    cv2.rectangle(im_t0, (70, 110), (90, 130), (220, 70, 30), -1)
    cv2.circle(im_t0, (84, 124), 4, (240, 230, 40), -1)
    im_t1 = im_b.copy()
    cv2.rectangle(im_t1, (140, 110), (160, 130), (220, 70, 30), -1)
    cv2.circle(im_t1, (154, 124), 4, (240, 230, 40), -1)
    p0 = tuple(float(v) for v in cam.on_plane([(80.0, 120.0)], 0.0)[0])

    mon_h = PureRGBMotionMonitor(search_radius_px=100, confirm_frames=2, max_frame_age_s=0.65)
    assert mon_h.start_tracking(anchor_id="t", cam="agentview", rgb=im_t0, target_xyz=p0, ref_uv=(80.0, 120.0)) is True
    # Stale frame (>0.65s old) is ignored by frame-age fence!
    _, sig_stale = mon_h.process_frame(
        FrameEnvelope(frame_id=2, mono_ts=100.0, rgb_by_cam={"agentview": im_t1}, camera_calib={"agentview": cam}),
        now_mono_ts=100.80,
    )
    assert sig_stale is None and mon_h.preempt_state == "normal"
    # Fresh frame 1 -> suspect (soft-freeze), no hard preempt yet!
    _, sig_s1 = mon_h.process_frame(
        FrameEnvelope(frame_id=3, sim_step=10, mono_ts=101.0, rgb_by_cam={"agentview": im_t1}, camera_calib={"agentview": cam}),
        now_mono_ts=101.05,
    )
    assert sig_s1 is None and mon_h.is_preempt_suspect is True and mon_h.scene_nonstationary is False
    # Exact duplicate static frame MUST NOT count as a second independent confirmation!
    _, sig_dup_confirm = mon_h.process_frame(
        FrameEnvelope(frame_id=4, sim_step=10, mono_ts=101.08, rgb_by_cam={"agentview": im_t1.copy()}, camera_calib={"agentview": cam}),
        now_mono_ts=101.10,
    )
    assert sig_dup_confirm is None and mon_h.preempt_state == "suspect"
    # Distinct subsequent moved frame (new sim_step & distinct pixels) -> confirmed hard preempt!
    im_t2 = im_b.copy()
    cv2.rectangle(im_t2, (144, 110), (164, 130), (220, 70, 30), -1)
    cv2.circle(im_t2, (158, 124), 4, (240, 230, 40), -1)
    _, sig_s2 = mon_h.process_frame(
        FrameEnvelope(frame_id=5, sim_step=12, mono_ts=101.2, rgb_by_cam={"agentview": im_t2}, camera_calib={"agentview": cam}),
        now_mono_ts=101.25,
    )
    assert sig_s2 is not None and mon_h.preempt_state == "confirmed" and mon_h.scene_nonstationary is True

    # Consecutive start_tracking on SAME anchor_id preserves velocity history; simulation-time
    # velocity fitting ignores a 10s cloud wall-clock jump when sim_step advances normally!
    mon_sim = PureRGBMotionMonitor(search_radius_px=120, vel_min_points=4, vel_lead_s=0.15, sim_dt_s=0.05)
    assert mon_sim.start_tracking(anchor_id="same_obj", cam="agentview", rgb=im_t0, target_xyz=p0, ref_uv=(80.0, 120.0)) is True
    for i, u_x in enumerate((104, 118, 132, 146), start=1):
        im_s = im_b.copy()
        cv2.rectangle(im_s, (u_x - 10, 110), (u_x + 10, 130), (220, 70, 30), -1)
        cv2.circle(im_s, (u_x + 4, 124), 4, (240, 230, 40), -1)
        # Inject huge +10s wall-clock jump between calls, while sim_step advances cleanly by 2 steps (0.10s)
        _, sig_v = mon_sim.process_frame(
            FrameEnvelope(frame_id=20 + i, sim_step=10 + 2 * i, mono_ts=100.0 + 10.0 * i, rgb_by_cam={"agentview": im_s}, camera_calib={"agentview": cam})
        )
    assert sig_v is not None and mon_sim._last_vel is not None and mon_sim._last_vel[0] > 0.20
    prev_vh_len = len(mon_sim._vel_hist)
    assert mon_sim.start_tracking(anchor_id="same_obj", cam="agentview", rgb=im_t0, target_xyz=p0, ref_uv=(80.0, 120.0)) is True
    assert len(mon_sim._vel_hist) == prev_vh_len and mon_sim._last_vel is not None

    # 4. Permanent D07 camera miscalibration: disables agentview ray_plane & redirects contact_zoom to wrist!
    wrist_img = _textured_rgb(240, 320, seed=99)

    class _D07Host:
        def __init__(self, av_img):
            self.av_img = av_img
            self.depth = False

        def views(self):
            return {
                "agentview": SimpleNamespace(image=self.av_img, camera=cam, robot=np.zeros((240, 320), dtype=bool)),
                "wrist": SimpleNamespace(image=wrist_img, camera=cam, robot=np.zeros((240, 320), dtype=bool)),
            }

        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = (0.0, 0.0, 0.0)
            return t

    hook = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="liberopro2")
    host = _D07Host(im_ref)
    hook.poll_host_frame(host, sim_step=1)
    assert hook.is_cam_miscalibrated("agentview") is False
    # Trigger strong global structural viewpoint shift on agentview
    shifted = np.rot90(im_ref, 2).copy()
    cv2.rectangle(shifted, (40, 40), (280, 200), (30, 180, 220), -1)
    host.av_img = shifted
    rep_d07, _ = hook.poll_host_frame(host, sim_step=2)
    assert rep_d07 is not None and rep_d07.viewpoint_shift is True
    assert hook.is_cam_miscalibrated("agentview") is True
    # Contact zoom now automatically avoids miscalibrated agentview and falls back to wrist!
    z_cam, z_rgb = hook.render_contact_zoom_for_host(host, zoom_factor=2.5, out_size=320)
    assert z_cam == "wrist" and z_rgb is not None and z_rgb.shape == (320, 320, 3)
    hook.reset_episode()
    assert hook.is_cam_miscalibrated("agentview") is False
    assert hook.is_scene_nonstationary() is False

    # 5. Zero-static-tax D09/S19 denoise+gamma restoration (clean=0-copy passthrough) & D12 residual lag flow
    clean = np.full((128, 128, 3), 70, dtype=np.uint8)
    cv2.rectangle(clean, (20, 20), (100, 100), (210, 200, 190), -1)
    out_clean, tag_clean = restore_degraded_rgb_zero_tax(clean)
    assert out_clean is clean and tag_clean == "clean_passthrough"

    dark = np.clip((clean.astype(np.float32) * 0.22), 0, 255).astype(np.uint8)
    out_dark, tag_dark = restore_degraded_rgb_zero_tax(dark)
    assert "gamma(" in tag_dark and float(out_dark.mean()) > float(dark.mean()) + 40.0

    rng = np.random.default_rng(0)
    noisy = np.clip(clean.astype(np.int32) + rng.normal(0, 35, clean.shape).astype(np.int32), 0, 255).astype(np.uint8)
    out_noisy, tag_noisy = restore_degraded_rgb_zero_tax(noisy)
    assert "denoise(" in tag_noisy and float(np.std(cv2.Laplacian(cv2.cvtColor(out_noisy, cv2.COLOR_RGB2GRAY), cv2.CV_32F))) < float(np.std(cv2.Laplacian(cv2.cvtColor(noisy, cv2.COLOR_RGB2GRAY), cv2.CV_32F)))

    # D12 residual lag flow: 0.0 on settled identical frames, >0.05 on lagging moving arm
    assert compute_residual_lag_flow(clean, clean) == 0.0
    moved = clean.copy()
    cv2.rectangle(moved, (30, 30), (90, 90), (20, 20, 20), -1)
    assert compute_residual_lag_flow(clean, moved) > 0.05

    # Upstream ArmHost snap.pictures_behind + snap.pictured_arms & dict proprio (hexashell host.py:85-123)
    class _ArmHostLag(_D07Host):
        def __init__(self, av_img):
            super().__init__(av_img)
            st = np.eye(4)
            st[:3, 3] = (0.11, -0.05, 0.25)
            self.proprio = {"lag_steps": 3, "seen_tcp": st}
            self.snap = SimpleNamespace(
                pictures_behind=3,
                pictured_arms={"arm": SimpleNamespace(flange=st, gripper=0.8)},
                arms={"arm": SimpleNamespace(flange=np.eye(4), gripper=0.8)},
            )

    hook_lag = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="liberopro2")
    hook_lag.poll_host_frame(_ArmHostLag(im_ref), sim_step=1)
    assert hook_lag.last_lag_steps == 3 and hook_lag.is_scene_nonstationary() is True
    # Also verify _measured_targets stores BOTH center_xyz and center alias (Codex Bug 2)
    # and repeated measure() drift >= 2.5cm flips is_scene_nonstationary() True (ER-11 #380-3)!
    hook_drift = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="liberopro2")
    hook_drift.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=7, label="obj", found=True, center_xyz=(0.50, 0.10, 0.05), top=0.08, views=("agentview", "wrist")), host=host, sim_step=5)
    rec7 = next(iter(hook_drift._measured_targets.values()))
    assert rec7["center"] == (0.50, 0.10, 0.05) and rec7["center_xyz"] == (0.50, 0.10, 0.05) and rec7["sim_step"] == 5
    assert hook_drift.is_scene_nonstationary() is False
    hook_drift.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=7, label="obj", found=True, center_xyz=(0.55, 0.10, 0.05), top=0.08, views=("agentview", "wrist")), host=host, sim_step=15)
    assert hook_drift.is_scene_nonstationary() is True
    hook_drift.reset_episode()
    assert hook_drift.is_scene_nonstationary() is False

    # 6. RoboDojo bimanual NO EFFECT fix (#364 Bug #3): pure gripper change, in-place wrist turn (>2deg),
    #    or right-arm motion while left arm is static MUST NOT false-trigger [obs] NO EFFECT!
    class _BiHost:
        def __init__(self, img, l_fl, r_fl, l_g=0.08, r_g=0.08):
            self.img = img
            self.depth = False
            self.snap = SimpleNamespace(
                arms={
                    "left": SimpleNamespace(flange=l_fl.copy(), gripper=l_g),
                    "right": SimpleNamespace(flange=r_fl.copy(), gripper=r_g),
                }
            )

        def pictures_now(self):
            return {"head": self.img}

        def cameras_now(self, names):
            return {"head": cam}

    l0 = np.eye(4)
    r0 = np.eye(4)
    r0[:3, 3] = (0.3, -0.2, 0.4)
    bi_host = _BiHost(clean, l0, r0, l_g=0.08, r_g=0.08)
    hook_bi = LiveSimSys1Hook(PureRGBMotionMonitor(), None, benchmark="robodojo")
    hook_bi.capture_cell_before_frame(bi_host, sim_step=1)
    # Pure gripper close on right arm (identical image & identical TCPs) -> NOT no_effect!
    bi_host.snap.arms["right"].gripper = 0.01
    assert hook_bi.check_single_step_no_effect(bi_host)[0] is False
    # Reset gripper, rotate right wrist in-place by 15 deg -> NOT no_effect!
    bi_host.snap.arms["right"].gripper = 0.08
    ang = np.deg2rad(15.0)
    bi_host.snap.arms["right"].flange[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
    assert hook_bi.check_single_step_no_effect(bi_host)[0] is False
    # Reset rotation, translate right arm 3cm while left arm stays still -> NOT no_effect!
    bi_host.snap.arms["right"].flange = r0.copy()
    bi_host.snap.arms["right"].flange[0, 3] += 0.03
    assert hook_bi.check_single_step_no_effect(bi_host)[0] is False
    # Truly identical (zero visual, zero translation, zero rotation, zero gripper on BOTH arms) -> IS no_effect!
    bi_host.snap.arms["right"].flange = r0.copy()
    assert hook_bi.check_single_step_no_effect(bi_host)[0] is True


def test_wave8_checkpoint_tracker_rle_http_sidecar_and_fail_open():
    import threading
    from robodive_v2.sys1 import (
        Sam3TrackerHTTPClient,
        extract_non_robot_centroid,
        mask_to_rle,
        rle_to_mask,
        validate_loopback_tracker_url,
    )
    from robodive_v2.sys1.sam3_tracker_sidecar import create_tracker_http_server

    # 1. Loopback-only URL validation (zero external egress!)
    assert validate_loopback_tracker_url("http://127.0.0.1:18771") == ("127.0.0.1", 18771)
    assert validate_loopback_tracker_url("http://localhost:18772") == ("localhost", 18772)
    for bad_url in ("https://127.0.0.1:18771", "http://10.0.0.1:18771", "http://example.com:80"):
        try:
            validate_loopback_tracker_url(bad_url)
            raise AssertionError(f"Expected ValueError for {bad_url}")
        except ValueError:
            pass

    # 2. Vectorized RLE roundtrip on 512x512 mask
    m = np.zeros((512, 512), dtype=bool)
    m[120:180, 200:260] = True
    m[0, 0] = True  # edge case: starts with True pixel
    rle = mask_to_rle(m)
    m_dec = rle_to_mask(rle)
    assert np.array_equal(m, m_dec)

    # 3. FK RobotPixels exclusion & high-overlap rejection
    rm_partial = np.zeros((512, 512), dtype=bool)
    rm_partial[120:180, 200:210] = True  # 10/60 = 16.7% overlap -> cleanly excluded
    c_uv, bbox, area, ov, reason = extract_non_robot_centroid(m, rm_partial)
    assert reason == "ok" and c_uv is not None and 230.0 <= c_uv[0] <= 240.0 and 0.14 < ov < 0.20
    rm_heavy = np.zeros((512, 512), dtype=bool)
    rm_heavy[120:180, 200:250] = True  # >80% overlap -> robot_occluded!
    c_occ, _, _, ov2, reason2 = extract_non_robot_centroid(m, rm_heavy)
    assert c_occ is None and reason2 == "robot_occluded" and ov2 > 0.70

    # 4. Real loopback ThreadingHTTPServer <-> Sam3TrackerHTTPClient end-to-end RPC test
    class _FakeTrackerEngine:
        def __init__(self):
            self.tracks = {}
            self.resets = []
            self.mode = "visible"  # visible | moved | occluded

        def init_track(self, track_id, rgb, *, point_uv=None, bbox_xyxy=None, init_mask=None, robot_mask=None, image_id=None, return_mask=True):
            h, w = rgb.shape[:2]
            self.last_init_robot_mask = robot_mask
            mk = np.zeros((h, w), dtype=bool)
            cx = int(round(point_uv[0])) if point_uv else 80
            cy = int(round(point_uv[1])) if point_uv else 120
            mk[max(0, cy - 12):min(h, cy + 12), max(0, cx - 12):min(w, cx + 12)] = True
            self.tracks[track_id] = 1
            out = {"ok": True, "track_id": track_id, "frame_idx": 0, "object_score": 0.96, "iou_score": 0.94, "encode_ms": 18.2, "track_step_ms": 5.4, "total_ms": 23.6}
            if return_mask:
                out["mask_rle"] = mask_to_rle(mk)
            return out

        def step_track(self, track_id, rgb, *, robot_mask=None, image_id=None, return_mask=True):
            h, w = rgb.shape[:2]
            self.last_robot_mask = robot_mask
            fidx = self.tracks.get(track_id, 0)
            self.tracks[track_id] = fidx + 1
            if self.mode == "error500":
                raise RuntimeError("simulated_gpu_500")
            if self.mode == "occluded":
                return {"ok": True, "track_id": track_id, "frame_idx": fidx, "object_score": 0.08, "iou_score": 0.1, "encode_ms": 17.5, "track_step_ms": 5.1, "total_ms": 22.6}
            mk = np.zeros((h, w), dtype=bool)
            cx = 220 if self.mode == "moved" else 80
            mk[108:132, cx - 12:cx + 12] = True
            out = {"ok": True, "track_id": track_id, "frame_idx": fidx, "object_score": 0.93, "iou_score": 0.91, "encode_ms": 17.8, "track_step_ms": 5.2, "total_ms": 23.0}
            if return_mask:
                out["mask_rle"] = mask_to_rle(mk)
            return out

        def reset_track(self, track_id=None, *, prefix=None):
            self.resets.append((track_id, prefix))
            if prefix:
                for k in [t for t in self.tracks if t.startswith(prefix)]:
                    self.tracks.pop(k, None)
            elif track_id is None:
                self.tracks.clear()
            else:
                self.tracks.pop(track_id, None)
            return {"ok": True, "cleared": 1}

        def health(self):
            return {"ok": True, "gpu_name": "FakeGPU", "active_tracks": len(self.tracks)}

    fake_eng = _FakeTrackerEngine()
    srv = create_tracker_http_server(fake_eng, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = Sam3TrackerHTTPClient(f"http://127.0.0.1:{port}", timeout_s=1.0)
        h_info = client.health()
        assert h_info["ok"] is True and h_info["gpu_name"] == "FakeGPU"

        rgb = _textured_rgb(240, 320, seed=11)
        rm_init = np.zeros((240, 320), dtype=bool)
        obs0 = client.init_track("t1", rgb, init_uv=(80.0, 120.0), robot_mask=rm_init)
        assert obs0.ok is True and obs0.occluded is False and obs0.centroid_uv is not None
        assert abs(obs0.centroid_uv[0] - 80.0) <= 2.0 and obs0.track_step_ms > 0.0
        # Codex #2 P0-4: server MUST receive robot_mask_rle on /track/init before writing conditioning memory!
        assert getattr(fake_eng, "last_init_robot_mask", None) is not None and fake_eng.last_init_robot_mask.shape == (240, 320)

        fake_eng.mode = "moved"
        rm_none = np.zeros((240, 320), dtype=bool)
        obs1 = client.step_track("t1", rgb, robot_mask=rm_none)
        assert obs1.ok is True and obs1.occluded is False and obs1.centroid_uv is not None
        assert abs(obs1.centroid_uv[0] - 220.0) <= 2.0
        # Verify server received FK RobotPixels RLE for pre-memory-write occlusion gating (Codex P0-4)
        assert getattr(fake_eng, "last_robot_mask", None) is not None and fake_eng.last_robot_mask.shape == (240, 320)

        fake_eng.mode = "occluded"
        obs2 = client.step_track("t1", rgb, robot_mask=rm_none)
        assert obs2.ok is True and obs2.occluded is True and obs2.centroid_uv is None

        # Codex P1-3: empty POST /track/reset MUST return HTTP 400 and NEVER clear all tracks!
        st_bad, _ = client._request_json("POST", "/track/reset", {}, bypass_circuit=True)
        assert st_bad == 400 and "t1" in fake_eng.tracks

        # Codex P1-3: HTTP 500 JSON responses MUST increment circuit breaker (never reset errors!)
        fake_eng.mode = "error500"
        c500 = Sam3TrackerHTTPClient(f"http://127.0.0.1:{port}", timeout_s=1.0, max_consecutive_errors=2, circuit_cooldown_s=30.0)
        c500.step_track("t1", rgb)
        c500.step_track("t1", rgb)
        assert c500._circuit_open_until > time.monotonic()
        # Even if circuit breaker is open, reset_track() MUST bypass it to prevent active_tracks leaks
        # AND MUST NOT clear the open circuit breaker (Codex P1-3)!
        obs_blocked = c500.step_track("t1", rgb, robot_mask=rm_none)
        assert obs_blocked.ok is False and "circuit_open" in obs_blocked.reason
        c500.reset_track("t1")
        assert ("t1", None) in fake_eng.resets and len(fake_eng.tracks) == 0
        assert c500._circuit_open_until > time.monotonic()
        c500.close()

        client.reset_track(None)
        assert (None, None) in fake_eng.resets and len(fake_eng.tracks) == 0
        client.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # 5. Fail-open + circuit breaker when sidecar is offline
    dead_client = Sam3TrackerHTTPClient(f"http://127.0.0.1:{port}", timeout_s=0.05, max_consecutive_errors=2, circuit_cooldown_s=5.0)
    obs_dead = dead_client.init_track("t_dead", _textured_rgb(120, 160, seed=3), init_uv=(50.0, 50.0))
    assert obs_dead.ok is False and obs_dead.backend == "unavailable"
    dead_client.init_track("t_dead", _textured_rgb(120, 160, seed=3), init_uv=(50.0, 50.0))
    # 3rd call hits open circuit in <1ms without socket wait
    t0 = time.perf_counter()
    obs_cb = dead_client.step_track("t_dead", _textured_rgb(120, 160, seed=3))
    assert obs_cb.ok is False and "circuit_open" in obs_cb.reason and (time.perf_counter() - t0) < 0.02
    dead_client.close()


def test_wave8_live_hook_checkpoint_tracker_carry_receptacle_and_async_silent_finish():
    from types import SimpleNamespace
    from robodive_v2.sys1 import LocalCallableCheckpointTracker

    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)
    im_base = _textured_rgb(240, 320, seed=21)

    p_obj = tuple(float(v) for v in cam.on_plane([(80.0, 120.0)], 0.0)[0])
    p_rec = tuple(float(v) for v in cam.on_plane([(150.0, 120.0)], 0.0)[0])

    class _Host:
        def __init__(self, img, rmask=None, tcp=(0.0, 0.0, 0.35)):
            self.img = img
            self.rmask = np.zeros((240, 320), dtype=bool) if rmask is None else rmask
            self.tcp = tcp
            self.depth = False

        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}

        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = self.tcp
            return t

    state = {"cx": 80, "cy": 120, "rad": 14, "score": 0.95, "resets": 0}

    def _mk_circle(cx, cy, rad=14):
        mk = np.zeros((240, 320), dtype=bool)
        yy, xx = np.ogrid[:240, :320]
        mk[((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2] = True
        return mk

    def _init_fn(track_id, rgb, *, init_uv=None, **kw):
        cx = int(round(init_uv[0])) if init_uv else 80
        cy = int(round(init_uv[1])) if init_uv else 120
        return _mk_circle(cx, cy, 14), 0.96, 0.95

    def _step_fn(track_id, rgb, *, frame_idx=1, **kw):
        return _mk_circle(state["cx"], state["cy"], state["rad"]), state["score"], 0.92

    def _reset_fn(track_id):
        state["resets"] += 1

    tracker = LocalCallableCheckpointTracker(_init_fn, _step_fn, _reset_fn)
    host = _Host(im_base)

    # 1. Default-OFF invariance: enable_checkpoint_mask_tracker=False NEVER calls tracker
    hook_off = LiveSimSys1Hook(PureRGBMotionMonitor(), None, checkpoint_tracker=tracker, enable_checkpoint_mask_tracker=False)
    hook_off.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=p_obj, top=0.05), host=host, sim_step=1)
    hook_off.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, host=host)
    assert hook_off.telemetry_snapshot()["ckpt_tracker_inits"] == 0

    # 2. Approach phase: occlusion holds course (0 false preempt), large 150px jump re-acquires & emits PreemptSignal
    preempts = []
    hook = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        None,
        on_preempt=preempts.append,
        checkpoint_tracker=tracker,
        enable_checkpoint_mask_tracker=True,
        enable_carry_receptacle_tracking=True,
    )
    hook.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=p_obj, top=0.05), host=host, sim_step=1)
    hook.on_after_dispatch("measure", ("plate",), {}, SimpleNamespace(id=2, label="plate", found=True, center_xyz=p_rec, top=0.02), host=host, sim_step=2)
    hook.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, host=host)
    assert hook.telemetry_snapshot()["ckpt_tracker_inits"] == 1

    # Occluded frame (`object_score=0.10`) -> holds course, ZERO false preempt
    state["score"] = 0.10
    obs_occ, sig_occ = hook.step_checkpoint_tracker_for_host(host, sim_step=5, generation=1)
    assert obs_occ is not None and obs_occ.occluded is True and sig_occ is None
    assert hook.telemetry_snapshot()["ckpt_tracker_occluded"] == 1 and len(preempts) == 0

    # Target teleports +150px across table -> stateful track_step re-acquires & projects exact 3D world XY!
    state["score"] = 0.94
    state["cx"] = 230
    exp_moved = cam.on_plane([(230.0, 120.0)], 0.0)[0]
    obs_mv, sig_mv = hook.step_checkpoint_tracker_for_host(host, sim_step=8, generation=1)
    assert obs_mv is not None and obs_mv.occluded is False and sig_mv is not None
    assert sig_mv.kind == "target_moved" and sig_mv.obstacle_provenance == "pure_rgb_triangulation"
    assert abs(sig_mv.new_target_xyz[0] - float(exp_moved[0])) < 0.015
    assert hook.telemetry_snapshot()["ckpt_tracker_preempts"] == 1

    # 3. Carry-phase D02 receptacle tracking (#490 ER-21 + Codex P0-4 zero-static-FPR guards!):
    #    (a) Grasp object at p_obj: vertical post-grasp lift MUST NOT arm carry_receptacle on grasped object!
    host.tcp = (p_obj[0], p_obj[1], 0.04)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True), host=host, sim_step=10)
    assert hook._is_holding is True and hook._grasped_anchor_id == "thing_1_obj"
    hook.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.22),), {}, host=host)
    assert hook.telemetry_snapshot()["carry_receptacle_tracks"] == 0
    #    (b) Blackout frame during carry init MUST be rejected before tracker memory init (Codex P0-4)
    host.img = np.zeros((240, 320, 3), dtype=np.uint8)
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, host=host)
    assert hook.telemetry_snapshot()["carry_receptacle_tracks"] == 0
    host.img = im_base
    #    (c) Genuine horizontal carry (>=8cm) toward distant receptacle arms carry_receptacle on plate
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, host=host)
    assert hook.telemetry_snapshot()["carry_receptacle_tracks"] == 1
    #    (d) Held object hovering near receptacle (TCP within 60px) or shrinking mask area >40% -> ZERO false preempt!
    state["cx"] = 240
    state["rad"] = 7  # area drops ~75% (>40% shrinkage) -> occluded, hold course!
    im_carry = im_base.copy()
    cv2.circle(im_carry, (240, 120), 16, (235, 60, 40), -1)
    host.img = im_carry
    _, sig_shrink = hook.poll_host_frame(host, sim_step=14, generation=2)
    assert sig_shrink is None
    state["rad"] = 14
    # TCP directly above current detected mask `(240, 120)` (<60px / overlapping bbox) -> held-object occlusion, 0 false preempt!
    p_moved_cur = tuple(float(v) for v in cam.on_plane([(240.0, 120.0)], 0.0)[0])
    host.tcp = (p_moved_cur[0], p_moved_cur[1], 0.12)
    im_carry_near = im_carry.copy()
    cv2.circle(im_carry_near, (150, 120), 10, (70, 70, 80), -1)
    host.img = im_carry_near
    _, sig_near = hook.poll_host_frame(host, sim_step=15, generation=2)
    assert sig_near is None
    #    (e) True D02 receptacle teleport while TCP is >60px clear & mask area intact: requires 2 consecutive consistent frames!
    host.tcp = (p_obj[0], p_obj[1], 0.20)  # far from both init (150,120) and moved (240,120)
    im_carry_c1 = im_carry.copy()
    cv2.circle(im_carry_c1, (80, 95), 8, (90, 90, 95), -1)
    host.img = im_carry_c1
    _, sig_c1 = hook.poll_host_frame(host, sim_step=16, generation=2)
    assert sig_c1 is None  # frame 1: pending confirmation (0 single-frame spikes!)
    im_carry2 = im_carry.copy()
    cv2.circle(im_carry2, (82, 95), 8, (90, 90, 95), -1)
    host.img = im_carry2
    _, sig_carry = hook.poll_host_frame(host, sim_step=17, generation=2)
    assert sig_carry is not None and sig_carry.anchor_id == "thing_2_plate"
    assert hook.telemetry_snapshot()["carry_receptacle_preempts"] == 1
    #    (f) Confidence is calibrated raw object_score (no artificial 0.85 floor, Codex P0-4)
    #        AND approach-phase 1-shot at `action_dispatched=True` catches low-texture D01 jumps
    #        even when CPU ZNCC does NOT trigger (`is_preempt_suspect=False`) while rejecting <8px static jitter!
    state["score"] = 0.62
    state["cx"] = 84  # only 4px static jitter (<8px min) -> 0 false preempt!
    host.tcp = (p_obj[0], p_obj[1], 0.20)
    hook.on_after_dispatch("gripper", ("open",), {}, SimpleNamespace(holding=False), host=host, sim_step=18)
    hook.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, host=host)
    im_ap1 = im_base.copy()
    cv2.circle(im_ap1, (82, 95), 6, (100, 100, 100), -1)
    host.img = im_ap1
    _, sig_jit_ap = hook.poll_host_frame(host, sim_step=19, generation=2, action_dispatched=True)
    assert sig_jit_ap is None
    # Now real D01 jump at `action_dispatched=True` (without ZNCC suspect!) -> 1-shot catches it cleanly!
    state["cx"] = 245
    im_ap2 = im_base.copy()
    cv2.circle(im_ap2, (84, 95), 6, (100, 100, 100), -1)
    host.img = im_ap2
    _, sig_cal = hook.poll_host_frame(host, sim_step=20, generation=2, action_dispatched=True)
    assert sig_cal is not None and abs(sig_cal.confidence - 0.62) < 0.01
    #    (g) Unambiguous 1-shot carry_receptacle D02 at `action_dispatched=True` (>=5.5cm, intact area, TCP >75px clear!)
    #        PLUS Codex #2 P0-4 fail-closed checks: missing TCP or missing init_area MUST reject 1-shot,
    #        and polling the exact same RGB frame / same sim_step twice MUST NOT satisfy 2-frame confirmation!
    state["score"] = 0.94
    state["cx"] = 150
    host.tcp = (p_obj[0], p_obj[1], 0.04)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True), host=host, sim_step=21)
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, host=host)
    state["cx"] = 250
    im_d02_one = im_base.copy()
    cv2.circle(im_d02_one, (250, 120), 14, (235, 60, 40), -1)
    host.img = im_d02_one
    # Fail-closed when init_mask_area == 0 OR tcp_xyz is None:
    meta_missing = dict(hook._ckpt_track_meta)
    meta_missing["init_mask_area"] = 0
    _, sig_no_area = hook._evaluate_checkpoint_track_frame(
        meta_missing, rgb=im_d02_one, camera=cam, robot_mask=host.rmask,
        tcp_xyz=tuple(float(v) for v in cam.on_plane([(40.0, 120.0)], 0.20)[0]),
        action_dispatched=True, frame_id=101, sim_step=22, mono_ts=1.0, generation=2,
    )
    assert sig_no_area is None
    meta_ok = dict(hook._ckpt_track_meta)
    _, sig_no_tcp = hook._evaluate_checkpoint_track_frame(
        meta_ok, rgb=im_d02_one, camera=cam, robot_mask=host.rmask,
        tcp_xyz=None, action_dispatched=True, frame_id=102, sim_step=22, mono_ts=1.0, generation=2,
    )
    assert sig_no_tcp is None
    # Same exact unchanged RGB frame polled twice MUST NOT satisfy 2-frame confirmation!
    meta_fresh = dict(hook._ckpt_track_meta)
    _, sig_dup_same_img = hook._evaluate_checkpoint_track_frame(
        meta_fresh, rgb=im_d02_one, camera=cam, robot_mask=host.rmask,
        tcp_xyz=None, action_dispatched=False, frame_id=103, sim_step=23, mono_ts=1.1, generation=2,
    )
    assert sig_dup_same_img is None
    # Same sim_step with modified image also MUST NOT satisfy 2-frame confirmation!
    im_d02_mod = im_d02_one.copy()
    cv2.circle(im_d02_mod, (20, 20), 6, (240, 240, 240), -1)
    meta_fresh2 = dict(hook._ckpt_track_meta)
    _, sig_dup_same_step = hook._evaluate_checkpoint_track_frame(
        meta_fresh2, rgb=im_d02_mod, camera=cam, robot_mask=host.rmask,
        tcp_xyz=None, action_dispatched=False, frame_id=104, sim_step=22, mono_ts=1.2, generation=2,
    )
    assert sig_dup_same_step is None
    # Now valid unambiguous 1-shot with real TCP >75px clear and init_mask_area > 0 -> succeeds cleanly!
    hook._clear_ckpt_pending_confirm(hook._ckpt_track_meta["track_id"])
    host.tcp = tuple(float(v) for v in cam.on_plane([(40.0, 120.0)], 0.20)[0])
    host.img = im_d02_mod
    _, sig_d02_1shot = hook.poll_host_frame(host, sim_step=25, generation=2, action_dispatched=True)
    assert sig_d02_1shot is not None and sig_d02_1shot.anchor_id == "thing_2_plate"
    state["score"] = 0.95
    host.img = im_base
    host.tcp = (0.0, 0.0, 0.35)

    # 4. Episode reset clears ONLY this worker's UUID-namespaced track IDs (multi-worker shared-sidecar isolation!)
    #    Two concurrent workers with identical `thing_1_obj` anchor IDs sharing one tracker MUST NOT collide or wipe each other.
    reset_calls = []
    live_tracks = {}

    def _iso_init(track_id, rgb, *, init_uv=None, **kw):
        live_tracks[track_id] = True
        cx = int(round(init_uv[0])) if init_uv else 80
        cy = int(round(init_uv[1])) if init_uv else 120
        return _mk_circle(cx, cy), 0.96, 0.95

    def _iso_step(track_id, rgb, *, frame_idx=1, **kw):
        assert track_id in live_tracks, f"track {track_id} was wiped by another worker!"
        return _mk_circle(state["cx"], state["cy"]), 0.95, 0.92

    def _iso_reset(track_id):
        reset_calls.append(track_id)
        if track_id is None:
            live_tracks.clear()
        else:
            live_tracks.pop(track_id, None)

    shared_tracker = LocalCallableCheckpointTracker(_iso_init, _iso_step, _iso_reset)
    hook_a = LiveSimSys1Hook(PureRGBMotionMonitor(), None, checkpoint_tracker=shared_tracker, enable_checkpoint_mask_tracker=True)
    hook_b = LiveSimSys1Hook(PureRGBMotionMonitor(), None, checkpoint_tracker=shared_tracker, enable_checkpoint_mask_tracker=True)
    for h_i in (hook_a, hook_b):
        h_i.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=p_obj, top=0.05), host=host, sim_step=1)
        h_i.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, host=host)
    assert len(live_tracks) == 2
    tid_a = hook_a._ckpt_track_meta["track_id"]
    tid_b = hook_b._ckpt_track_meta["track_id"]
    assert tid_a != tid_b and tid_a.endswith(":approach_thing_1_obj") and tid_b.endswith(":approach_thing_1_obj")
    # Resetting worker A clears ONLY tid_a (never `reset_track(None)`), leaving worker B intact!
    hook_a.reset_episode()
    assert None not in reset_calls and tid_a in reset_calls and tid_b not in reset_calls
    assert tid_a not in live_tracks and tid_b in live_tracks
    state["cx"] = 230
    obs_b, sig_b = hook_b.step_checkpoint_tracker_for_host(host, sim_step=9, generation=1)
    assert obs_b is not None and obs_b.ok is True and sig_b is not None
    hook_b.reset_episode()
    assert len(live_tracks) == 0

    hook.reset_episode()
    assert state["resets"] >= 1 and hook.has_active_track() is False
    assert hook.telemetry_snapshot()["ckpt_tracker_inits"] == 0

    # 5. Phase-2 non-blocking async JEV `silent_finish` (generation-fenced, ZERO hard veto!)
    def _pass_transport(url, headers, payload, timeout_s):
        body = json.dumps(
            {
                "answers": {
                    "is_occluded": {"type": "noul", "noul": 0.04},
                    "subgoal_achieved": {"type": "noul", "noul": 0.94},
                    "state_changed": {"type": "noul", "noul": 0.92},
                    "verdict": {"type": "choice", "choice": "PASS", "probabilities": {"PASS": 0.95, "FAIL": 0.02, "AMBIGUOUS": 0.03}},
                }
            }
        )
        return 200, {}, body

    v_sf = AsyncSys1Verifier(
        Sys1Config(backend="jev", enable_silent_finish=True),
        transport_fn=_pass_transport,
    )
    hook_sf = LiveSimSys1Hook(PureRGBMotionMonitor(), None, sys1_verifier=v_sf, benchmark="liberopro2")
    host.img = im_base
    hook_sf.on_generation_change(5, turn_id=2)
    assert hook_sf.launch_async_subgoal_verify(
        host, subgoal_desc="place plate", holding_now=False, verify_mode="placement_verify", sim_step=20, turn_id=2, generation=5
    ) is True
    approved, verd = hook_sf.poll_async_subgoal_verify(timeout_s=0.5)
    assert approved is True and verd is not None and verd.silent_finish is True
    assert hook_sf.telemetry_snapshot()["async_subgoal_approved"] == 1

    # Advancing generation cancels & rejects stale in-flight async subgoal verify!
    assert hook_sf.launch_async_subgoal_verify(
        host, subgoal_desc="place plate", holding_now=False, verify_mode="placement_verify", sim_step=21, turn_id=2, generation=5
    ) is True
    hook_sf.on_generation_change(6, turn_id=3)
    app_stale, _ = hook_sf.poll_async_subgoal_verify(timeout_s=0.1)
    assert app_stale is False
    v_sf.close()


def test_wave10_codex4_p0e_p0c_p13_and_dynamic_root_cause2():
    """Verify Codex #4 P0-E, P0-C, P1-3, and Dynamic Root Cause #2 surgical fixes."""
    from dataclasses import FrozenInstanceError
    import http.client
    import threading
    from types import SimpleNamespace
    from robodive_v2.sys1 import (
        LocalCallableCheckpointTracker,
        Sam3TrackerHTTPClient,
        extract_non_robot_centroid,
        mask_to_rle,
        rle_to_mask,
    )
    from robodive_v2.sys1.sam3_tracker_sidecar import (
        create_tracker_http_server,
        validate_tracker_mask_for_memory,
    )

    # 1. P0-E: Strict malformed RLE rejection (no silent truncation, zero-pad, or bool dims/runs)
    for bad_rle in (
        {"h": 10, "w": 10},  # missing counts
        {"h": 0, "w": 10, "counts": []},  # non-positive dim
        {"h": True, "w": 10, "counts": [10]},  # bool dim
        {"h": 4, "w": 4, "counts": [10]},  # underflow (10 != 16)
        {"h": 4, "w": 4, "counts": [10, 10]},  # overflow (20 > 16)
        {"h": 4, "w": 4, "counts": [8, -2, 10]},  # negative run
        {"h": 4, "w": 4, "counts": [True, 15]},  # bool run
        {"h": 4, "w": 4, "counts": "16"},  # non-list counts
    ):
        try:
            rle_to_mask(bad_rle)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for malformed RLE {bad_rle!r}")
        except ValueError:
            pass

    # 2. P0-E: Unified pre-memory mask/area/score/robot-overlap validator (fail-closed!)
    m_ok = np.zeros((100, 100), dtype=bool)
    m_ok[30:50, 30:50] = True  # 400 px
    rm_ok = np.zeros((100, 100), dtype=bool)
    rm_bad_shape = np.zeros((50, 50), dtype=bool)
    rm_occ = np.zeros((100, 100), dtype=bool)
    rm_occ[30:50, 30:45] = True  # 75% overlap
    m_huge = np.ones((100, 100), dtype=bool)
    m_tiny = np.zeros((100, 100), dtype=bool)
    m_tiny[0:2, 0:2] = True

    assert validate_tracker_mask_for_memory(m_ok, h=100, w=100, obj_logit=1.0, robot_mask=rm_ok) == (True, "ok")
    assert validate_tracker_mask_for_memory(m_ok, h=100, w=100, obj_logit=1.0, robot_mask=None) == (False, "missing_robot_mask")
    assert validate_tracker_mask_for_memory(m_ok, h=100, w=100, obj_logit=1.0, robot_mask=rm_bad_shape) == (False, "invalid_robot_mask_shape")
    assert validate_tracker_mask_for_memory(m_ok, h=100, w=100, obj_logit=1.0, robot_mask=rm_occ) == (False, "robot_occluded")
    assert validate_tracker_mask_for_memory(m_huge, h=100, w=100, obj_logit=1.0, robot_mask=rm_ok) == (False, "mask_too_large")
    assert validate_tracker_mask_for_memory(m_tiny, h=100, w=100, obj_logit=1.0, robot_mask=rm_ok) == (False, "mask_too_small")
    assert validate_tracker_mask_for_memory(m_ok, h=100, w=100, obj_logit=-0.5, robot_mask=rm_ok) == (False, "low_object_score")
    # Client-side extract_non_robot_centroid also fails closed on wrong-shaped robot_mask!
    c_bad, _, _, _, r_bad = extract_non_robot_centroid(m_ok, rm_bad_shape)
    assert c_bad is None and r_bad == "invalid_robot_mask_shape"

    # 3. P0-E + P1-3: HTTP /health exposes git_sha, malformed RLE returns HTTP 400,
    #    stateful POST /track/step NEVER replays on transport disconnect, and reset_track returns bool ack!
    class _SpyEngine:
        def __init__(self):
            self.step_calls = 0
            self.reset_ok = True
            self.return_bad_rle = False

        def init_track(self, track_id, rgb, **kw):
            mk = np.zeros(rgb.shape[:2], dtype=bool)
            mk[10:30, 10:30] = True
            return {"ok": True, "track_id": track_id, "frame_idx": 0, "object_score": 0.95, "iou_score": 0.9, "mask_rle": mask_to_rle(mk)}

        def step_track(self, track_id, rgb, **kw):
            self.step_calls += 1
            if self.return_bad_rle:
                return {"ok": True, "track_id": track_id, "frame_idx": 1, "object_score": 0.95, "iou_score": 0.9, "mask_rle": {"h": 4, "w": 4, "counts": [3]}}
            mk = np.zeros(rgb.shape[:2], dtype=bool)
            mk[10:30, 10:30] = True
            return {"ok": True, "track_id": track_id, "frame_idx": 1, "object_score": 0.95, "iou_score": 0.9, "mask_rle": mask_to_rle(mk)}

        def reset_track(self, track_id=None, *, prefix=None):
            return {"ok": self.reset_ok, "cleared": 1 if self.reset_ok else 0}

        def health(self):
            return {"ok": True, "gpu_name": "SpyGPU", "active_tracks": 0}

    spy = _SpyEngine()
    srv = create_tracker_http_server(spy, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = Sam3TrackerHTTPClient(f"http://127.0.0.1:{port}", timeout_s=1.0)
        h_resp = client.health()
        assert h_resp["ok"] is True and isinstance(h_resp.get("git_sha"), str) and len(h_resp["git_sha"]) >= 4

        # Malformed RLE sent to server returns HTTP 400 (not 500 or silent decode)
        from robodive_v2.sys1.checkpoint_tracker import _encode_rgb_b64
        rgb = _textured_rgb(120, 160, seed=31)
        st400, d400 = client._request_json(
            "POST",
            "/track/init",
            {"track_id": "bad", "image_b64": _encode_rgb_b64(rgb), "robot_mask_rle": {"h": 4, "w": 4, "counts": [1]}},
            bypass_circuit=True,
        )
        assert st400 == 400 and d400.get("ok") is False
        st400_empty, _ = client._request_json(
            "POST",
            "/track/init",
            {"track_id": "bad", "image_b64": ""},
            bypass_circuit=True,
        )
        assert st400_empty == 400

        # Malformed RLE returned from server is safely rejected client-side (ok=False, malformed_mask_rle)
        spy.return_bad_rle = True
        obs_bad_rle = client.step_track("t1", rgb, robot_mask=np.zeros((120, 160), dtype=bool))
        assert obs_bad_rle.ok is False and obs_bad_rle.reason == "malformed_mask_rle"
        spy.return_bad_rle = False

        # P1-3: reset_track returns verified bool acknowledgment
        assert client.reset_track("t1") is True
        spy.reset_ok = False
        assert client.reset_track("t1") is False
        spy.reset_ok = True

        # P1-3: Stateful POST /track/step MUST NOT retry on RemoteDisconnected
        attempts = {"n": 0}
        class _DropConn:
            sock = None
            def request(self, *a, **kw):
                attempts["n"] += 1
            def getresponse(self):
                raise http.client.RemoteDisconnected("peer closed mid-step")
            def close(self):
                pass
        client._conn = _DropConn()  # type: ignore[assignment]
        obs_drop = client.step_track("t1", rgb, robot_mask=np.zeros((120, 160), dtype=bool))
        assert obs_drop.ok is False and attempts["n"] == 1
        client.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. P0-E + P0-C + Dynamic Root Cause #2 inside LiveSimSys1Hook
    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)
    im_base = _textured_rgb(240, 320, seed=41)
    p_obj = tuple(float(v) for v in cam.on_plane([(80.0, 120.0)], 0.0)[0])
    p_rec = tuple(float(v) for v in cam.on_plane([(190.0, 120.0)], 0.0)[0])

    class _Host:
        def __init__(self, img, step=1):
            self.img = img
            self.rmask = np.zeros((240, 320), dtype=bool)
            self.tcp = (p_obj[0], p_obj[1], 0.20)
            self.step = step
            self.depth = False
        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}
        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = self.tcp
            return t

    step_calls = {"n": 0, "cx": 80}
    def _mk_c(cx, cy=120, rad=14):
        mk = np.zeros((240, 320), dtype=bool)
        yy, xx = np.ogrid[:240, :320]
        mk[((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2] = True
        return mk
    tracker = LocalCallableCheckpointTracker(
        lambda tid, rgb, init_uv=None, **kw: (_mk_c(int(round(init_uv[0])) if init_uv else 80), 0.96, 0.95),
        lambda tid, rgb, **kw: (step_calls.__setitem__("n", step_calls["n"] + 1) or _mk_c(step_calls["cx"]), 0.94, 0.93),
        lambda tid: None,
    )
    host = _Host(im_base, step=5)
    hook = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        None,
        checkpoint_tracker=tracker,
        enable_checkpoint_mask_tracker=True,
        enable_carry_receptacle_tracking=True,
        enable_receptacle_occupancy_check=True,
        binding_provider=lambda arm, obs_step: ("ep_custom_42", arm, 3, "thing_1_obj", 7, obs_step),
    )
    hook.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=p_obj, top=0.05, views=["agentview"], notes=[]), host=host, sim_step=1)
    hook.on_after_dispatch("measure", ("plate",), {}, SimpleNamespace(id=2, label="plate", found=True, center_xyz=p_rec, top=0.02, views=["agentview"], notes=[]), host=host, sim_step=2)
    hook.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, host=host, sim_step=5)
    assert hook.telemetry_snapshot()["ckpt_tracker_inits"] == 1

    # P0-E: Non-increasing or unknown (<=0) sim_step MUST be skipped BEFORE calling step_track()!
    meta_snap = dict(hook._ckpt_track_meta)
    for bad_fid, bad_step in ((999, 0), (999, -1), (999, 5), (meta_snap["init_frame_id"], 10)):
        obs_skip, sig_skip = hook._evaluate_checkpoint_track_frame(
            meta_snap, rgb=im_base, camera=cam, robot_mask=host.rmask,
            action_dispatched=True, frame_id=bad_fid, sim_step=bad_step, mono_ts=1.0, generation=1,
        )
        assert obs_skip is None and sig_skip is None
    assert step_calls["n"] == 0 and hook.telemetry_snapshot()["ckpt_tracker_stale_skipped"] == 4

    # Dynamic #680-1 + P0-C: Genuine moved goto emits PreemptSignal with immutable 7-tuple AND appends [sys1_target_drift]!
    step_calls["cx"] = 220
    im_moved = im_base.copy()
    cv2.circle(im_moved, (220, 120), 14, (230, 50, 40), -1)
    host.img = im_moved
    host.step = 15
    mv_res = SimpleNamespace(ok=True, notes=[])
    _, sig_mv = hook.on_after_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, mv_res, host=host, sim_step=15, generation=4)
    assert sig_mv is not None and sig_mv.kind == "target_moved"
    assert sig_mv.capture_binding == ("ep_custom_42", "single", 3, "thing_1_obj", 7, 15, 4)
    assert sig_mv.sim_step == 15
    try:
        sig_mv.obs_step = 999  # type: ignore[misc]
        raise AssertionError("PreemptSignal must be frozen/immutable")
    except FrozenInstanceError:
        pass
    assert any("[sys1_target_drift]" in n for n in mv_res.notes)
    assert hook.telemetry_snapshot()["target_drift_notes"] == 1

    # P0-C: Refused grip MUST NOT clear or rebind tracker/holding state!
    host.tcp = (p_obj[0], p_obj[1], 0.04)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True), host=host, sim_step=16)
    assert hook._is_holding is True and hook._grasped_anchor_id == "thing_1_obj"
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, host=host, sim_step=17)
    saved_meta = hook._ckpt_track_meta
    assert saved_meta is not None and saved_meta["phase"] == "carry_receptacle"
    hook.on_after_dispatch("gripper", ("open",), {}, SimpleNamespace(holding=False, refused=True, notes=["[sys0_pre_commit_gate] refused"]), host=host, sim_step=18)
    assert hook._is_holding is True and hook._grasped_anchor_id == "thing_1_obj" and hook._ckpt_track_meta is saved_meta

    # Dynamic #2 opt-in pre-occlusion RGB occupancy check: new obstacle in placement zone while TCP > 75px away!
    im_occ_zone = im_moved.copy()
    cv2.rectangle(im_occ_zone, (172, 102), (208, 138), (20, 240, 20), -1)  # dramatic new object at init_uv=(190,120)
    host.img = im_occ_zone
    host.tcp = (p_obj[0], p_obj[1], 0.20)  # > 100px away from (190,120)
    step_calls["cx"] = 190  # receptacle itself did NOT translate!
    mv_occ = SimpleNamespace(ok=True, holding=True, notes=[])
    hook.on_after_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, mv_occ, host=host, sim_step=25, generation=5)
    assert any("[sys1_target_occupied]" in n for n in mv_occ.notes)
    assert hook.telemetry_snapshot()["receptacle_occupancy_notes"] == 1

    # P0-C: Embedded `goto(..., grip=True)` (bool True = open) reconciles System-1 holding phase to False!
    mv_emb_open = SimpleNamespace(ok=True, notes=[])
    hook.on_after_dispatch("goto", ((p_rec[0], p_rec[1], 0.12),), {"grip": True}, mv_emb_open, host=host, sim_step=28, generation=5)
    assert hook._is_holding is False and hook._ckpt_track_meta is None

    # Dynamic #680-3: Read-only D07 miscalibrated-camera reminder on measure()
    th_clean = SimpleNamespace(id=3, label="cup", found=True, center_xyz=p_obj, top=0.05, views=["agentview"], notes=[])
    hook.on_after_dispatch("measure", ("cup",), {}, th_clean, host=host, sim_step=29)
    assert len(th_clean.notes) == 0
    hook._miscalibrated_cams.add("agentview")
    th_miscal = SimpleNamespace(id=3, label="cup", found=True, center_xyz=p_obj, top=0.05, views=["agentview"], notes=[])
    hook.on_after_dispatch("measure", ("cup",), {}, th_miscal, host=host, sim_step=30)
    assert any("[sys1_sensor_gate]" in n and "agentview" in n for n in th_miscal.notes)
    assert hook.telemetry_snapshot()["measure_miscal_notes"] == 1


def test_wave11_codex5_p0e_sidecar_and_p0c_capture_binding_refusal():
    """Verify every Codex #5 P0-E and P0-C probe (based cleanly on Wave-10, zero w10b)."""
    from contextlib import nullcontext
    import json
    import threading
    from types import SimpleNamespace
    from robodive_v2.sys1 import LocalCallableCheckpointTracker
    from robodive_v2.sys1.sam3_tracker_sidecar import (
        Sam3TrackerEngine,
        validate_tracker_mask_for_memory,
    )

    # 1. P0-E: NaN / +Inf / -Inf object_score_logits MUST be rejected before memory admission!
    m_ok = np.zeros((100, 100), dtype=bool)
    m_ok[30:50, 30:50] = True
    rm_ok = np.zeros((100, 100), dtype=bool)
    for bad_logit in (float("nan"), float("inf"), float("-inf")):
        assert validate_tracker_mask_for_memory(m_ok, h=100, w=100, obj_logit=bad_logit, robot_mask=rm_ok) == (
            False,
            "non_finite_object_score",
        )

    # 2. P0-E: Mocked Sam3TrackerEngine CPU probe for NaN logit, missing stamps & stale re-init (1,1) after (30,30)!
    class _Scalar:
        def __init__(self, val):
            self._v = val
        def reshape(self, *a):
            return [self]
        def item(self):
            return self._v

    class _FakeTorch:
        float32 = np.float32
        int32 = np.int32
        class cuda:
            @staticmethod
            def synchronize():
                pass
        @staticmethod
        def inference_mode():
            return nullcontext()
        @staticmethod
        def tensor(x, **kw):
            return np.asarray(x)

    eng = object.__new__(Sam3TrackerEngine)
    eng._torch = _FakeTorch
    eng._lock = threading.Lock()
    eng._tracks = {}
    eng._track_high_water = {}
    eng._trunk_cache = {}
    eng.image_size = 100
    eng.min_area_px = 25
    eng.max_area_frac = 0.35
    eng.max_robot_overlap_for_mem = 0.35
    eng.occlusion_logit_thresh = 0.0
    eng.stale_track_ttl_s = 600.0
    eng.max_active_tracks = 128
    eng.max_non_cond_mem = 6
    eng.max_obj_ptrs_keep = 16
    eng._autocast = lambda: nullcontext()
    eng._encode_backbone_features = lambda rgb, image_id=None: ([], [], [], int(rgb.shape[0]), int(rgb.shape[1]), 1.0)
    eng._decode_pred_mask = lambda pm, h, w: m_ok.copy()
    eng._compact_mem_entry = lambda out, keep_spatial_mem=True: {"ok": True}
    eng._prune_track_memory = lambda st, fidx: None

    logit_box = {"val": 2.0}
    eng.tracker = SimpleNamespace(
        track_step=lambda **kw: {
            "pred_masks": None,
            "object_score_logits": _Scalar(logit_box["val"]),
            "iou_score": _Scalar(0.95),
        }
    )

    rgb100 = _textured_rgb(100, 100, seed=71)

    # (a) NaN logit on init_track rejected before committing to _tracks
    logit_box["val"] = float("nan")
    r_nan_init = eng.init_track("t_nan", rgb100, point_uv=[40.0, 40.0], robot_mask=rm_ok, frame_id=1, sim_step=1)
    assert r_nan_init["ok"] is False and "non_finite_object_score" in r_nan_init["error"]
    assert "t_nan" not in eng._tracks

    # (b) Valid init at (27, 28) -> missing frame_id / sim_step on step_track MUST be rejected!
    logit_box["val"] = 2.0
    r_init_ok = eng.init_track("t_seq", rgb100, point_uv=[40.0, 40.0], robot_mask=rm_ok, frame_id=27, sim_step=28)
    assert r_init_ok["ok"] is True and "t_seq" in eng._tracks
    for bad_kw in (
        {"frame_id": None, "sim_step": 29},
        {"frame_id": 28, "sim_step": None},
        {"frame_id": None, "sim_step": None},
        {"frame_id": 28, "sim_step": 0},
        {"frame_id": True, "sim_step": 29},
    ):
        r_bad = eng.step_track("t_seq", rgb100, robot_mask=rm_ok, **bad_kw)
        assert r_bad["ok"] is False
    assert len(eng._tracks["t_seq"].output_dict["non_cond_frame_outputs"]) == 0

    # (c) NaN logit on step_track MUST NOT write non_cond_frame_outputs and must stay JSON-clean
    logit_box["val"] = float("nan")
    r_nan_step = eng.step_track("t_seq", rgb100, robot_mask=rm_ok, frame_id=29, sim_step=29)
    assert r_nan_step["ok"] is True and r_nan_step["mem_admitted"] is False and r_nan_step["mem_reason"] == "non_finite_object_score"
    assert len(eng._tracks["t_seq"].output_dict["non_cond_frame_outputs"]) == 0
    json.dumps(r_nan_step, allow_nan=False)  # strict valid JSON!

    # (d) Advance to (30, 30), then same-ID re-init at (1, 1) MUST be rejected & preserve (30, 30) memory!
    logit_box["val"] = 2.0
    r_step30 = eng.step_track("t_seq", rgb100, robot_mask=rm_ok, frame_id=30, sim_step=30)
    assert r_step30["ok"] is True and r_step30["mem_admitted"] is True
    assert len(eng._tracks["t_seq"].output_dict["non_cond_frame_outputs"]) == 1
    r_stale_reinit = eng.init_track("t_seq", rgb100, point_uv=[40.0, 40.0], robot_mask=rm_ok, frame_id=1, sim_step=1)
    assert r_stale_reinit["ok"] is False and r_stale_reinit["error"] == "stale_reinit_non_monotonic"
    assert eng._tracks["t_seq"].last_frame_id == 30 and eng._tracks["t_seq"].last_sim_step == 30
    assert len(eng._tracks["t_seq"].output_dict["non_cond_frame_outputs"]) == 1
    # Explicit reset clears high-water mark so fresh (1, 1) init succeeds cleanly!
    eng.reset_track("t_seq")
    r_after_reset = eng.init_track("t_seq", rgb100, point_uv=[40.0, 40.0], robot_mask=rm_ok, frame_id=1, sim_step=1)
    assert r_after_reset["ok"] is True

    # 3. P0-C: Pre-inference capture_binding freeze (goal_rev 7 -> 17 during inference)
    #          AND LIBERO refused BenchGrip (no `.refused` attr) + stripped embedded grip preservation!
    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)
    im_base = _textured_rgb(240, 320, seed=72)
    p_obj = tuple(float(v) for v in cam.on_plane([(80.0, 120.0)], 0.0)[0])
    p_rec = tuple(float(v) for v in cam.on_plane([(190.0, 120.0)], 0.0)[0])

    class _Host:
        def __init__(self, img, step=5):
            self.img = img
            self.rmask = np.zeros((240, 320), dtype=bool)
            self.tcp = (p_obj[0], p_obj[1], 0.20)
            self.session = SimpleNamespace(step=step)  # mirrors HexaShell ArmHost.session.step
            self.depth = False
        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}
        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = self.tcp
            return t

    rev_state = {"goal_rev": 7, "cx": 225}
    def _mk_c(cx, cy=120, rad=14):
        mk = np.zeros((240, 320), dtype=bool)
        yy, xx = np.ogrid[:240, :320]
        mk[((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2] = True
        return mk

    def _mutating_step(tid, rgb, **kw):
        # Mutate goal_rev 7 -> 17 MID-INFERENCE (exact Codex #5 late-binding probe!)
        rev_state["goal_rev"] = 17
        return _mk_c(rev_state["cx"]), 0.94, 0.92

    tracker = LocalCallableCheckpointTracker(
        lambda tid, rgb, init_uv=None, **kw: (_mk_c(int(round(init_uv[0])) if init_uv else 80), 0.96, 0.95),
        _mutating_step,
        lambda tid: None,
    )
    host = _Host(im_base, step=5)
    hook = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        None,
        checkpoint_tracker=tracker,
        enable_checkpoint_mask_tracker=True,
        enable_carry_receptacle_tracking=True,
        binding_provider=lambda arm, obs_step: ("ep_freeze", arm, 2, "thing_1_obj", rev_state["goal_rev"], obs_step),
    )
    hook.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=p_obj, top=0.05, views=["agentview"], notes=[]), host=host, sim_step=1)
    hook.on_after_dispatch("measure", ("plate",), {}, SimpleNamespace(id=2, label="plate", found=True, center_xyz=p_rec, top=0.02, views=["agentview"], notes=[]), host=host, sim_step=2)
    hook.on_before_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, host=host)  # reads host.session.step == 5!
    assert hook._ckpt_track_meta["init_sim_step"] == 5

    im_mv = im_base.copy()
    cv2.circle(im_mv, (225, 120), 14, (230, 50, 40), -1)
    host.img = im_mv
    host.session.step = 15
    _, sig_frozen = hook.on_after_dispatch("goto", ((p_obj[0], p_obj[1], 0.12),), {}, SimpleNamespace(ok=True, notes=[]), host=host, sim_step=15, generation=3)
    assert sig_frozen is not None and rev_state["goal_rev"] == 17
    assert sig_frozen.goal_rev == 7 and sig_frozen.capture_binding == ("ep_freeze", "single", 2, "thing_1_obj", 7, 15, 3)

    # LIBERO BenchGrip refusal (NO `.refused` attribute!) & stripped embedded goto(..., grip='open')
    # MUST preserve `_is_holding`, `_grasped_anchor_id`, and `_ckpt_track_meta`!
    host.tcp = (p_obj[0], p_obj[1], 0.04)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True, notes=[]), host=host, sim_step=16)
    assert hook._is_holding is True and hook._grasped_anchor_id == "thing_1_obj"
    host.session.step = 17
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, host=host)
    saved_carry = hook._ckpt_track_meta
    assert saved_carry is not None and saved_carry["phase"] == "carry_receptacle"

    # (a) LIBERO BenchGrip without `.refused`, refused by Pre-Commit Gate
    libero_refused_grip = SimpleNamespace(holding=False, notes=["[sys0_pre_commit_gate] receptacle shift before gripper('open'): refused"])
    assert not hasattr(libero_refused_grip, "refused")
    hook.on_after_dispatch("gripper", ("open",), {}, libero_refused_grip, host=host, sim_step=18)
    assert hook._is_holding is True and hook._grasped_anchor_id == "thing_1_obj" and hook._ckpt_track_meta is saved_carry

    # (b) LIBERO BenchGrip without `.refused`, refused by Release-Floor Guard
    libero_floor_grip = SimpleNamespace(holding=True, notes=["[sys0_release_floor] arm is 15.0cm above cached support"])
    hook.on_after_dispatch("gripper", ("open",), {}, libero_floor_grip, host=host, sim_step=19)
    assert hook._is_holding is True and hook._ckpt_track_meta is saved_carry

    # (c) Codex #5 #764-4: 6cm short loaded embedded `goto(..., grip='open')` on_before_dispatch
    #     MUST preserve existing `carry_receptacle` track & pending preempt so Pre-Open Gate fires!
    host.tcp = (p_rec[0] - 0.06, p_rec[1], 0.14)  # 6cm (<8cm) horizontal distance to receptacle
    hook._pending_preempt = sig_frozen
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.12),), {"grip": "open"}, host=host)
    assert hook.has_active_track() is True and hook._ckpt_track_meta is saved_carry
    assert hook.peek_pending_preempt() is sig_frozen
    #     And when Sys0 strips embedded grip, on_after_dispatch preserves holding + carry track!
    stripped_move = SimpleNamespace(ok=True, notes=["[sys0_pre_commit_gate] embedded release blocked before goto(..., grip='open'): shift"])
    hook.on_after_dispatch("goto", ((p_rec[0], p_rec[1], 0.12),), {"grip": "open"}, stripped_move, host=host, sim_step=22, generation=4)
    assert hook._is_holding is True and hook._grasped_anchor_id == "thing_1_obj" and hook._ckpt_track_meta is saved_carry

    # (d) Real unstripped embedded `goto(..., grip=True)` cleanly releases holding & clears carry track
    real_open_move = SimpleNamespace(ok=True, notes=[])
    hook.on_after_dispatch("goto", ((p_rec[0], p_rec[1], 0.12),), {"grip": True}, real_open_move, host=host, sim_step=26, generation=4)
    assert hook._is_holding is False and hook._ckpt_track_meta is None


def test_wave12_carry_receptacle_arrival_d02_recall_and_static_bbox_guard():
    """Verify Wave-12 D02 carry_receptacle recall when TCP arrives at old `init_uv`
    while receptacle moved cleanly outside the TCP cone, AND 0% static FPR on overlapping bbox."""
    from types import SimpleNamespace
    from robodive_v2.sys1 import LocalCallableCheckpointTracker

    pose_gl = np.eye(4)
    pose_gl[:3, 3] = [0.0, 0.0, 1.0]
    cam = Camera("agentview", focal=320.0, pose=pose_gl, width=320, height=240)
    im_base = _textured_rgb(240, 320, seed=83)
    p_obj = tuple(float(v) for v in cam.on_plane([(70.0, 120.0)], 0.0)[0])
    p_rec = tuple(float(v) for v in cam.on_plane([(150.0, 120.0)], 0.0)[0])

    class _Host:
        def __init__(self, img, step=1):
            self.img = img
            self.rmask = np.zeros((240, 320), dtype=bool)
            self.tcp = (p_obj[0], p_obj[1], 0.04)
            self.session = SimpleNamespace(step=step)
        def views(self):
            return {"agentview": SimpleNamespace(image=self.img, camera=cam, robot=self.rmask)}
        def _tcp(self):
            t = np.eye(4)
            t[:3, 3] = self.tcp
            return t

    st = {"cx": 150, "rad": 16}
    def _mk_c(cx, cy=120, rad=16):
        mk = np.zeros((240, 320), dtype=bool)
        yy, xx = np.ogrid[:240, :320]
        mk[((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2] = True
        return mk

    tracker = LocalCallableCheckpointTracker(
        lambda tid, rgb, init_uv=None, **kw: (_mk_c(int(round(init_uv[0])) if init_uv else 150, rad=16), 0.96, 0.95),
        lambda tid, rgb, **kw: (_mk_c(st["cx"], rad=st["rad"]), 0.94, 0.93),
        lambda tid: None,
    )
    host = _Host(im_base, step=5)
    hook = LiveSimSys1Hook(
        PureRGBMotionMonitor(),
        None,
        checkpoint_tracker=tracker,
        enable_checkpoint_mask_tracker=True,
        enable_carry_receptacle_tracking=True,
    )
    hook.on_after_dispatch("measure", ("obj",), {}, SimpleNamespace(id=1, label="obj", found=True, center_xyz=p_obj, top=0.05, views=["agentview"], notes=[]), host=host, sim_step=1)
    hook.on_after_dispatch("measure", ("basket",), {}, SimpleNamespace(id=2, label="basket", found=True, center_xyz=p_rec, top=0.08, views=["agentview"], notes=[]), host=host, sim_step=2)
    hook.on_after_dispatch("gripper", ("close",), {}, SimpleNamespace(holding=True, notes=[]), host=host, sim_step=5)
    host.session.step = 6
    hook.on_before_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, host=host)
    assert hook.telemetry_snapshot()["carry_receptacle_tracks"] == 1

    # 1. Static large-basket partial-occlusion guard: TCP arrives at old `init_uv=(150,120)` and
    #    stationary basket's centroid nudges slightly to `172` (still within 60px / bbox overlaps TCP!) -> 0 FPR!
    host.tcp = (p_rec[0], p_rec[1], 0.14)  # directly above init_uv=(150,120)
    st["cx"] = 172
    st["rad"] = 18
    host.session.step = 15
    mv_static = SimpleNamespace(ok=True, holding=True, notes=[])
    _, sig_static = hook.on_after_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, mv_static, host=host, sim_step=15, generation=2)
    assert sig_static is None and len(mv_static.notes) == 0

    # 2. Real D02 arrival case (`object_t8_D02`): TCP arrives at old `init_uv=(150,120)`,
    #    meanwhile intact basket moved cleanly to `cx=250` (tcp_cur_dist=100px > 75px,
    #    tcp_bbox_dist=84px > 25px, area_ratio=1.0) -> CLEANLY DETECTED AT ARRIVAL!
    st["cx"] = 250
    st["rad"] = 16
    im_d02 = im_base.copy()
    cv2.circle(im_d02, (250, 120), 16, (230, 70, 50), -1)
    host.img = im_d02
    host.session.step = 25
    mv_d02 = SimpleNamespace(ok=True, holding=True, notes=[])
    _, sig_d02 = hook.on_after_dispatch("goto", ((p_rec[0], p_rec[1], 0.14),), {}, mv_d02, host=host, sim_step=25, generation=3)
    assert sig_d02 is not None and sig_d02.kind == "target_moved" and sig_d02.anchor_id == "thing_2_basket"
    assert hook.telemetry_snapshot()["carry_receptacle_preempts"] == 1
    assert any("[sys1_target_drift]" in n for n in mv_d02.notes)













