"""RoboDojo-side episode loop re-exporting upstream `xpolicylab/HexaShell/deploy.py` verbatim."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_UPSTREAM_DEPLOY = Path(__file__).resolve().parents[3] / "xpolicylab" / "HexaShell" / "deploy.py"
_SPEC = importlib.util.spec_from_file_location("_hexashell_xpl_deploy", _UPSTREAM_DEPLOY)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Could not load upstream deploy module from {_UPSTREAM_DEPLOY}")
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

STATUS_KEY = _MOD.STATUS_KEY
eval_one_episode = _MOD.eval_one_episode
