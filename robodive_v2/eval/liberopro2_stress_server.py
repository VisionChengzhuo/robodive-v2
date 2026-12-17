"""Isolated LIBERO-Pro 2.0 simulator server & session for `realtime_hold_still_20hz` stress tests.

Zero modifications to upstream `hexashell/`:
- Strictly ONLY used when `clock_mode == "realtime_hold_still_20hz"` AND `stress_max_steps`
  is explicitly set (applied 100% symmetrically to both `sync_baseline` and `robodive_v2`).
- NEVER used under `official_stepped` (official evaluation always runs upstream
  `hexashell.benches.liberopro2.server` verbatim with official task horizons).
- Expands `sim.horizon` and robosuite's internal `rs.horizon` to `max(official_horizon, stress_max_steps)`
  so 20 Hz hold-still stress runs on `libero_spatial` (official 220 steps = 11 s) do not
  trivially terminate at Turn 1 with `0% vs 0%`.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from hexashell.benches.armserver import main as serve_main
from hexashell.benches.liberopro2.server import Server as _UpstreamLiberoPro2Server
from hexashell.benches.liberopro2.session import LiberoPro2Session
from hexashell.benches.session import SimServer


class StressLiberoPro2Server(_UpstreamLiberoPro2Server):
    """Subclass of upstream LIBERO-Pro 2.0 Server honoring explicit `stress_max_steps`."""

    def open(
        self,
        task: str,
        seed: int,
        size: int = 512,
        init_state: int = 0,
        depth: bool = False,
        stress_max_steps: int | None = None,
    ) -> dict:
        out = super().open(task, seed, size=size, init_state=init_state, depth=depth)
        if stress_max_steps is not None and int(stress_max_steps) > 0 and self.sim is not None:
            target_h = max(int(self.sim.horizon), int(stress_max_steps))
            self.sim.horizon = target_h
            # Keep robosuite's underlying horizon safely above `sim.horizon` so it does not
            # terminate early before `sim.horizon` is reached.
            rs = getattr(self.sim, "rs", None)
            if rs is not None and hasattr(rs, "horizon"):
                rs.horizon = max(int(getattr(rs, "horizon", 1000)), target_h + 50)
            if isinstance(out.get("facts"), dict):
                out["facts"]["horizon"] = target_h
        return out


class StressSimServer(SimServer):
    """SimServer subclass launching `robodive_v2.eval.liberopro2_stress_server`."""

    def __init__(
        self,
        python: str,
        *,
        env_file: str | None = None,
        egl_device: str | None = None,
        log_path: Path | None = None,
        timeout_s: float = 900.0,
        address: str | None = None,
    ) -> None:
        super().__init__(
            "hexashell.benches.liberopro2.server",
            python,
            env_file=env_file,
            egl_device=egl_device,
            log_path=log_path,
            timeout_s=timeout_s,
            address=address,
        )
        # Override module strictly to our stress server subclass (never used in official_stepped)
        self.module = "robodive_v2.eval.liberopro2_stress_server"


class StressLiberoPro2Session(LiberoPro2Session):
    """LiberoPro2Session subclass passing symmetric `stress_max_steps` to `StressSimServer`."""

    def __init__(
        self,
        info: dict[str, Any],
        *,
        python: str,
        stress_max_steps: int,
        env_file: str | None = None,
        egl_device: str | None = None,
        size: int = 512,
    ) -> None:
        if int(stress_max_steps) <= 0:
            raise ValueError(f"stress_max_steps must be positive, got {stress_max_steps!r}")
        super().__init__(info, python=python, env_file=env_file, egl_device=egl_device, size=size)
        self.stress_max_steps = int(stress_max_steps)

    def open_args(self) -> dict[str, Any]:
        args = super().open_args()
        args["stress_max_steps"] = self.stress_max_steps
        return args

    def _start_server(self, rec) -> None:
        """Start `StressSimServer` instead of upstream `SimServer`."""
        self.server = StressSimServer(
            self.python,
            env_file=self.env_file,
            egl_device=self.egl_device,
            log_path=rec.dir / "server.log",
            address=self.sim_socket,
        )
        self.server.start()

    def open(self, settings, rec, attach) -> None:
        # Temporarily swap `SimServer` inside `hexashell.benches.session` ONLY while
        # `super().open(...)` creates `self.server`, preserving 100% of upstream setup
        # (including camera_check & LiberoScene!) without modifying `hexashell/`.
        import hexashell.benches.session as _bs

        orig_cls = _bs.SimServer

        def _stress_factory(_module, python, **kw):
            return StressSimServer(python, **kw)

        _bs.SimServer = _stress_factory  # type: ignore[assignment]
        try:
            super().open(settings, rec, attach)
        finally:
            _bs.SimServer = orig_cls


if __name__ == "__main__":
    serve_main(sys.argv[1:], StressLiberoPro2Server())
