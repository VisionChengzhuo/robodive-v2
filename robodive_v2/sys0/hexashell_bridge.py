"""Zero-invasion bridge connecting `robodive_v2.sys0` with upstream HexaShell motion modules.

Preserves HexaShell's `sync_baseline` path completely untouched while exposing factory helpers to:
1. Build `Sys0ControlEngine` directly on HexaShell's real URDF `ArmChain` (`X5A.urdf` / `ROBODOJO`)
   and `hexashell.motion.ik`.
2. Wrap `liberopro2/control.py`'s `Robot.follow` loop with non-blocking mid-motion preemption
   polling while keeping `liberopro2/timing.py`'s Smith predictor (`Timing`/`Replica`) 100% intact.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .contracts import PreemptReceipt, PureRGBCollisionScene, SafetyTier
from .engine import Sys0ControlEngine, Sys0EngineConfig
from .otg import (
    SafetyEnvelope,
    SharedControlState,
    SmoothHotSwapOTG,
    euler_xyz_to_mat,
    mat_to_euler_xyz,
    rotmat_to_rotvec,
)
from .preempt import MidMotionPreemptEngine
from .spline_planner import HexaShellArmChainAdapter


def _homogeneous(rot: np.ndarray, xyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
    return T


def _rodrigues_4x4(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    t = 1.0 - c
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ]
    return T


class PandaFR3URDFKinematics:
    """Real 7-DoF Franka Panda / FR3 URDF kinematics + millisecond CPU damped LM IK.

    Reads exact joint origins, axes, and limits directly from `hexashell/assets/fr3.urdf`
    (pure NumPy, zero MuJoCo/SciPy dependency).
    """

    DEFAULT_Q_HOME = np.array([0.0, -0.45, 0.0, -2.20, 0.0, 1.85, 0.785], dtype=np.float64)

    def __init__(
        self,
        urdf_path: Optional[Path] = None,
        *,
        base_pos: Sequence[float] = (0.0, 0.0, 0.0),
        grasp_z_offset_m: float = 0.1034,  # Franka Hand link8 -> finger pad grasp site
    ) -> None:
        if urdf_path is None:
            urdf_path = Path(__file__).resolve().parents[2] / "hexashell" / "assets" / "fr3.urdf"
        root = ET.parse(urdf_path).getroot()
        self.base_T = _homogeneous(np.eye(3, dtype=np.float64), base_pos)
        self._joints: List[Tuple[np.ndarray, np.ndarray]] = []
        q_lo: List[float] = []
        q_hi: List[float] = []
        self._flange_fixed = np.eye(4, dtype=np.float64)
        for el in root.findall("joint"):
            jtype = el.get("type", "")
            orig = el.find("origin")
            xyz = [float(v) for v in orig.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in orig.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            T_orig = _homogeneous(euler_xyz_to_mat(rpy), xyz)
            if jtype == "revolute":
                ax_el = el.find("axis")
                ax = np.array([float(v) for v in ax_el.get("xyz", "0 0 1").split()], dtype=np.float64)
                ax = ax / max(1e-12, float(np.linalg.norm(ax)))
                lim = el.find("limit")
                q_lo.append(float(lim.get("lower", "-2.89")) if lim is not None else -2.89)
                q_hi.append(float(lim.get("upper", "2.89")) if lim is not None else 2.89)
                self._joints.append((T_orig, ax))
            elif jtype == "fixed":
                self._flange_fixed = self._flange_fixed @ T_orig
        self._tcp_fixed = self._flange_fixed @ _homogeneous(np.eye(3), (0.0, 0.0, float(grasp_z_offset_m)))
        self.dof = len(self._joints)
        self.q_min = np.asarray(q_lo, dtype=np.float64)
        self.q_max = np.asarray(q_hi, dtype=np.float64)

    def _frames_and_tcp(self, q: Sequence[float]) -> Tuple[List[np.ndarray], np.ndarray]:
        qa = np.asarray(q, dtype=np.float64).reshape(self.dof)
        T = self.base_T
        frames: List[np.ndarray] = []
        for (T_orig, ax), ang in zip(self._joints, qa):
            T = T @ T_orig @ _rodrigues_4x4(ax, float(ang))
            frames.append(T)
        tcp = T @ self._tcp_fixed
        return frames, tcp

    def fk_tcp(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        _, tcp = self._frames_and_tcp(q)
        return tcp[:3, 3].copy(), tcp[:3, :3].copy()

    def link_points(self, q: Sequence[float]) -> np.ndarray:
        frames, tcp = self._frames_and_tcp(q)
        pts = [self.base_T[:3, 3].copy()] + [f[:3, 3].copy() for f in frames] + [tcp[:3, 3].copy()]
        return np.asarray(pts, dtype=np.float64)

    def jacobian_tcp(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        frames, tcp = self._frames_and_tcp(q)
        p = tcp[:3, 3]
        J = np.zeros((6, self.dof), dtype=np.float64)
        for i, ((_, ax), f) in enumerate(zip(self._joints, frames)):
            a = f[:3, :3] @ ax
            o = f[:3, 3]
            J[:3, i] = np.cross(a, p - o)
            J[3:, i] = a
        return J, tcp

    def solve_lm_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_seed: Sequence[float],
        *,
        max_iters: int = 80,
    ) -> Tuple[bool, np.ndarray, float, float]:
        tgt_p = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tgt_R = np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
        scale = np.array([1.0, 1.0, 1.0, 0.12, 0.12, 0.12], dtype=np.float64)
        q = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(self.dof).copy(), self.q_min, self.q_max)
        J, tcp = self.jacobian_tcp(q)
        err = np.concatenate([tgt_p - tcp[:3, 3], rotmat_to_rotvec(tgt_R @ tcp[:3, :3].T)])
        cost = float(np.sum((scale * err) ** 2))
        damp = 1e-3
        eye_d = np.eye(self.dof, dtype=np.float64)
        for _ in range(max_iters):
            if float(np.linalg.norm(err[:3])) < 3e-4 and float(np.linalg.norm(err[3:])) < math.radians(0.2):
                break
            Jw = J * scale[:, None]
            ew = err * scale
            H = Jw.T @ Jw
            g = Jw.T @ ew
            dq = np.linalg.solve(H + damp * (np.diag(np.diag(H)) + 1e-6 * eye_d), g)
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.35:
                dq *= 0.35 / max_step
            q_tr = np.clip(q + dq, self.q_min, self.q_max)
            J_tr, tcp_tr = self.jacobian_tcp(q_tr)
            err_tr = np.concatenate([tgt_p - tcp_tr[:3, 3], rotmat_to_rotvec(tgt_R @ tcp_tr[:3, :3].T)])
            cost_tr = float(np.sum((scale * err_tr) ** 2))
            if cost_tr < cost:
                q, J, err, cost = q_tr, J_tr, err_tr, cost_tr
                damp = max(damp * 0.25, 1e-7)
            else:
                damp = min(damp * 6.0, 1e4)
                if damp >= 1e4:
                    break
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err = float(np.linalg.norm(err[3:]))
        return bool(pos_err <= 0.0025 and rot_err <= math.radians(1.5)), q, pos_err, rot_err


def build_liberopro2_panda_sys0_engine(
    initial_q: Optional[Sequence[float]] = None,
    *,
    table_z_m: float = 0.0,
    config: Optional[Sys0EngineConfig] = None,
    on_replan_request: Optional[Any] = None,
) -> Sys0ControlEngine:
    """Instantiate `Sys0ControlEngine` backed by real 7-DoF Franka `fr3.urdf` kinematics."""
    kin = PandaFR3URDFKinematics()
    q0 = PandaFR3URDFKinematics.DEFAULT_Q_HOME.copy() if initial_q is None else np.asarray(initial_q, dtype=np.float64)
    eff_cfg = config if config is not None else Sys0EngineConfig(step_dt_s=0.05)  # LIBERO 20 Hz
    eng = Sys0ControlEngine(
        {"single": kin},
        {"single": q0},
        config=eff_cfg,
        on_replan_request=on_replan_request,
    )
    eng.update_pure_rgb_scene(
        PureRGBCollisionScene(
            table_z_m=float(table_z_m),
            table_x_bounds=(-0.3, 1.0),
            table_y_bounds=(-0.7, 0.7),
            table_provenance="pure_rgb_fk",
        )
    )
    return eng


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
    kin_by_arm = {}
    for arm in eff_rig.arms:
        adapter = HexaShellArmChainAdapter(arm_chain(arm, eff_rig), hs_ik)
        # Wave-7: tighten ARX-X5 measured wrist joint5 physical limit (±1.52 rad) inside Sys0 IK/headroom.
        if len(adapter.q_min) >= 6:
            adapter.q_min = adapter.q_min.copy()
            adapter.q_max = adapter.q_max.copy()
            adapter.q_min[4] = max(float(adapter.q_min[4]), -1.52)
            adapter.q_max[4] = min(float(adapter.q_max[4]), 1.52)
        kin_by_arm[arm] = adapter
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
