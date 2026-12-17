"""Zero-invasion bridge connecting `robodive_v2.sys0` with upstream HexaShell motion modules.

Preserves HexaShell's `sync_baseline` path completely untouched while exposing factory helpers to:
1. Build `Sys0ControlEngine` directly on HexaShell's real URDF `ArmChain` (`X5A.urdf` / `ROBODOJO`)
   and `hexashell.motion.ik`.
2. Wrap `liberopro2/control.py`'s `Robot.follow` loop with non-blocking mid-motion preemption
   polling while keeping `liberopro2/timing.py`'s Smith predictor (`Timing`/`Replica`) 100% intact.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np

from .contracts import PreemptReceipt, PureRGBCollisionScene, SafetyTier
from .engine import Sys0ControlEngine, Sys0EngineConfig
from .otg import SafetyEnvelope, SharedControlState, SmoothHotSwapOTG, mat_to_euler_xyz
from .preempt import MidMotionPreemptEngine
from .spline_planner import HexaShellArmChainAdapter


def build_robodojo_sys0_engine(
    initial_q_by_arm: Mapping[str, Sequence[float]],
    *,
    rig: Any = None,
    initial_gripper_by_arm: Optional[Mapping[str, float]] = None,
    config: Optional[Sys0EngineConfig] = None,
    curobo_hook: Optional[Any] = None,
    on_replan_request: Optional[Any] = None,
) -> Sys0ControlEngine:
    """Instantiate `Sys0ControlEngine` backed by HexaShell's real `X5A.urdf` `ArmChain` + `ik`."""
    from hexashell.motion import ik as hs_ik
    from hexashell.motion.chain import arm_chain
    from hexashell.motion.rig import ROBODOJO

    eff_rig = ROBODOJO if rig is None else rig
    kin_by_arm = {
        arm: HexaShellArmChainAdapter(arm_chain(arm, eff_rig), hs_ik)
        for arm in eff_rig.arms
    }
    engine = Sys0ControlEngine(
        kin_by_arm,
        initial_q_by_arm,
        initial_gripper_by_arm=initial_gripper_by_arm,
        config=config,
        curobo_hook=curobo_hook,
        on_replan_request=on_replan_request,
    )
    if eff_rig.table_known:
        scene = PureRGBCollisionScene(
            table_z_m=float(eff_rig.table_z),
            table_x_bounds=(float(eff_rig.table_x[0]), float(eff_rig.table_x[1])),
            table_y_bounds=(float(eff_rig.table_y[0]), float(eff_rig.table_y[1])),
            table_provenance="pure_rgb_fk",
        )
        engine.update_pure_rgb_scene(scene)
    return engine


def run_preemptible_follow_step(
    *,
    preempt_engine: MidMotionPreemptEngine,
    shared_state: SharedControlState,
    otg: SmoothHotSwapOTG,
    arm: str,
    current_tcp_pose_4x4: np.ndarray,
    safety_tier: SafetyTier = "async_cruise",
    is_holding: bool = False,
) -> Optional[PreemptReceipt]:
    """Non-blocking per-step preemption hook callable inside `liberopro2/control.py`'s `follow()`.

    Strictly preserves `liberopro2/timing.py` Smith predictor (`sim.data` / `sim.lag`) and never
    pauses simulation or waits on cloud inference. Returns `PreemptReceipt` if a signal was
    processed on this tick.
    """
    T = np.asarray(current_tcp_pose_4x4, dtype=np.float64).reshape(4, 4)
    rpy = mat_to_euler_xyz(T[:3, :3])
    cur_tcp6 = (
        float(T[0, 3]),
        float(T[1, 3]),
        float(T[2, 3]),
        float(rpy[0]),
        float(rpy[1]),
        float(rpy[2]),
    )
    return preempt_engine.poll_mailbox(
        arm,
        shared_state=shared_state,
        otg=otg,
        current_tcp=cur_tcp6,
        safety_tier=safety_tier,
        is_holding=is_holding,
    )
