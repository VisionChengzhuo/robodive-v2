"""Zero-intrusion XPolicyLab PolicyHost wrapper for RoboDojo (`sync_baseline` vs `robodive_v2`).

Subclasses `hexashell.xpl.adapter.PolicyHost` without modifying any upstream file under
`hexashell/` or `xpolicylab/HexaShell/`. Routes episode execution through
`robodive_v2.integrated.play_robodojo(...)` according to `ROBODIVE_MODE` and `ROBODIVE_*`
environment variables (or `deploy.yml` keys), ensuring both `sync_baseline` and `robodive_v2`
emit transparent latency breakdowns and protocol metadata identically.
"""

from __future__ import annotations

import os
from pathlib import Path
import traceback
from typing import Any, Mapping

from hexashell.xpl.adapter import PolicyHost
from hexashell.xpl.bridge import Bridge

from ..integrated import IntegratedConfig, play_robodojo


def _env_or_cfg(cfg: Mapping[str, Any], key: str, default: Any = None) -> Any:
    env_val = os.environ.get("ROBODIVE_" + key.upper())
    if env_val is not None and env_val != "":
        return env_val
    return cfg.get(f"robodive_{key}", cfg.get(key, default))


def _as_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _as_opt_int(val: Any) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    return int(val)


def build_robodojo_integrated_config(cfg: Mapping[str, Any] | None = None) -> IntegratedConfig:
    """Build `IntegratedConfig(benchmark='robodojo', ...)` from `ROBODIVE_*` env + deploy cfg."""
    raw = dict(cfg or {})
    mode = str(_env_or_cfg(raw, "mode", "robodive_v2")).strip().lower()
    if mode not in ("sync_baseline", "robodive_v2"):
        raise ValueError(f"Invalid ROBODIVE_MODE={mode!r}; expected 'sync_baseline' or 'robodive_v2'")

    clock_mode = str(_env_or_cfg(raw, "clock_mode", "official_stepped")).strip().lower()
    if clock_mode not in ("official_stepped", "realtime_hold_still_20hz"):
        raise ValueError(f"Invalid ROBODIVE_CLOCK_MODE={clock_mode!r}")

    api_protocol = str(_env_or_cfg(raw, "api_protocol", "chat_completions")).strip().lower()
    if api_protocol not in ("chat_completions", "responses"):
        raise ValueError(f"Invalid ROBODIVE_API_PROTOCOL={api_protocol!r}")

    effort_raw = _env_or_cfg(raw, "reasoning_effort", None)
    effort = str(effort_raw).strip().lower() if effort_raw else None

    two_hands_raw = _env_or_cfg(raw, "two_hands", None)
    two_hands_val: bool | None = None if two_hands_raw is None else _as_bool(two_hands_raw, True)
    motion_prof_raw = _env_or_cfg(raw, "motion_profile", _env_or_cfg(raw, "motion_mode", None))
    motion_prof = str(motion_prof_raw).strip().lower() if motion_prof_raw else None
    if motion_prof is not None and motion_prof not in ("v1", "v2", "v3"):
        raise ValueError(f"Invalid ROBODIVE_MOTION_PROFILE={motion_prof!r}")

    prompt_profile = str(_env_or_cfg(raw, "prompt_profile", "w5b_sweet")).strip().lower()
    if prompt_profile not in ("off", "arm_a", "arm_b", "arm_c", "w4b_safe", "w4b_fast", "w5_light", "w5_med", "w5_safe", "w5_fast", "w5b_sweet", "w5b_gold", "w6b_gold", "w8_fast", "w8d_concise", "w8d_rd_concise", "w9_concise_safe", "w9b_concise_fast", "w9c_two_phase", "w9g_gold_inline"):
        raise ValueError(f"Invalid ROBODIVE_PROMPT_PROFILE={prompt_profile!r}")
    eff_mode_raw = str(_env_or_cfg(raw, "effort_routing_mode", _env_or_cfg(raw, "adaptive_effort", "fixed"))).strip().lower()
    if eff_mode_raw == "off":
        eff_mode_raw = "fixed"
    if eff_mode_raw not in ("fixed", "adaptive_safe", "adaptive_fast", "adaptive_fast_w12", "adaptive_med_w12", "adaptive_v2_safe", "adaptive_med_escalate"):
        raise ValueError(f"Invalid ROBODIVE_EFFORT_ROUTING_MODE={eff_mode_raw!r}")
    late_turn_frac = float(_env_or_cfg(raw, "late_turn_frac", 0.50))
    enable_compound = _as_bool(_env_or_cfg(raw, "enable_compound_cell_prompt", True), True) and (
        prompt_profile != "off"
    )
    enable_hysteresis = _as_bool(_env_or_cfg(raw, "enable_hysteresis_vision_window", False), False)
    enable_cache_key = _as_bool(_env_or_cfg(raw, "enable_prompt_cache_key", False), False)
    preserve_reasoning = _as_bool(_env_or_cfg(raw, "preserve_reasoning_output", False), False)

    return IntegratedConfig(
        benchmark="robodojo",
        mode=mode,  # type: ignore[arg-type]
        clock_mode=clock_mode,  # type: ignore[arg-type]
        api_protocol=api_protocol,  # type: ignore[arg-type]
        reasoning_effort=effort,
        max_turns_cap=_as_opt_int(_env_or_cfg(raw, "max_turns_cap", _env_or_cfg(raw, "max_turns", None))),
        images_max_cap=_as_opt_int(_env_or_cfg(raw, "images_max_cap", None)),
        images_low_cap=_as_opt_int(_env_or_cfg(raw, "images_low_cap", None)),
        stress_clock_scale=float(_env_or_cfg(raw, "stress_clock_scale", 1.0)),
        stress_max_steps=_as_opt_int(_env_or_cfg(raw, "stress_max_steps", None)),
        dev_proxy_only=_as_bool(_env_or_cfg(raw, "dev_proxy_only", False), False),
        eval_tier_tag=str(_env_or_cfg(raw, "eval_tier_tag", "") or ""),
        enable_stream_ast_dispatch=_as_bool(_env_or_cfg(raw, "enable_stream_ast_dispatch", True), True),
        enable_speculative_prefetch=_as_bool(_env_or_cfg(raw, "enable_speculative_prefetch", True), True),
        # Wave-9: RoboDojo K=2 defaults OFF (empirically net-negative tail wait on long xhigh turns;
        # explicitly opt-in via ROBODIVE_ENABLE_K2_DOUBLE_BUFFER=1 if needed).
        enable_k2_double_buffer=_as_bool(_env_or_cfg(raw, "enable_k2_double_buffer", False), False),
        enable_commit_lock_barrier=_as_bool(_env_or_cfg(raw, "enable_commit_lock_barrier", True), True),
        enable_compound_cell_prompt=enable_compound,
        enable_hysteresis_vision_window=enable_hysteresis,
        prompt_profile=prompt_profile,  # type: ignore[arg-type]
        effort_routing_mode=eff_mode_raw,  # type: ignore[arg-type]
        effort_late_turn_frac=late_turn_frac,
        enable_prompt_cache_key=enable_cache_key,
        preserve_reasoning_output=preserve_reasoning,
        enable_sys1_jev_verify=_as_bool(_env_or_cfg(raw, "enable_sys1_jev_verify", False), False),
        enable_sys1_motion_monitor=_as_bool(_env_or_cfg(raw, "enable_sys1_motion_monitor", True), True),
        enable_t3j_triangulation=_as_bool(_env_or_cfg(raw, "enable_t3j_triangulation", False), False),
        enable_episode_thing_cache=_as_bool(_env_or_cfg(raw, "enable_episode_thing_cache", True), True),
        enable_active_look_from=_as_bool(_env_or_cfg(raw, "enable_active_look_from", False), False),
        enable_pre_descend_refine=_as_bool(_env_or_cfg(raw, "enable_pre_descend_refine", False), False),
        enable_sys0_midmotion_preempt=_as_bool(_env_or_cfg(raw, "enable_sys0_midmotion_preempt", True), True),
        enable_bimanual_k4_alignment=_as_bool(_env_or_cfg(raw, "enable_bimanual_k4_alignment", True), True),
        enable_dual_arm_fault_isolation=_as_bool(_env_or_cfg(raw, "enable_dual_arm_fault_isolation", True), True),
        enable_soft_breakaway_lift=_as_bool(_env_or_cfg(raw, "enable_soft_breakaway_lift", True), True),
        robodojo_two_hands=two_hands_val,
        robodojo_motion_profile=(motion_prof if mode == "robodive_v2" else None),
    )


class RoboDivePolicyHost(PolicyHost):
    """Drop-in XPolicyLab PolicyHost routing episodes to `robodive_v2.integrated.play_robodojo`."""

    def _episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            icfg = build_robodojo_integrated_config(self.cfg)
            play_robodojo(bridge, info, self.cfg, Path(self.result_dir), integrated_cfg=icfg)
        except Exception:  # noqa: BLE001 - reported, and the client is released below
            print("[RoboDiveV2] the episode failed:\n" + traceback.format_exc(), flush=True)
        finally:
            bridge.finish()
