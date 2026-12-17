"""Zero-Sim-Depth-Leak Hard Guard for RoboDive v2 (HexaShell + LIBERO-Pro 2.0 + RoboDojo).

Enforces the absolute zero-simulator-depth-leak red line both at runtime and via static AST scan:
1. Runtime sanitizer (`strip_sim_depth_obs`) & validator (`assert_zero_sim_depth_obs`).
2. HexaShell host/settings validator (`assert_hexashell_pure_rgb`) ensuring `depth == False`.
3. Transparent `ZeroSimDepthEnvWrapper` blocking `render_depth=True` / `depth=True`.
4. Static AST + regex scanner (`scan_source_for_sim_depth_leaks`) catching simulator depth APIs.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Tuple


class SimDepthLeakError(RuntimeError):
    """Raised whenever simulator depth data or requests violate the Pure-RGB red line."""


SIM_DEPTH_OBS_KEYS: frozenset[str] = frozenset(
    {
        "agentview_depth",
        "third_person_depth",
        "wrist_depth",
        "eye_in_hand_depth",
        "robot0_eye_in_hand_depth",
        "wrist_left_depth",
        "wrist_right_depth",
        "left_wrist_depth",
        "right_wrist_depth",
        "cam_head_depth",
        "cam_left_wrist_depth",
        "cam_right_wrist_depth",
        "head_depth",
        "depth",
        "depths",
        "depth_map",
        "sim_depth",
        "distance_to_image_plane",
        "distance_to_camera",
    }
)

ALLOWED_DEPTH_SUBSTR_KEYS: frozenset[str] = frozenset(
    {
        "rgb_estimated_depth",
        "rgb_depth_m",
        "rgb_depth_source",
        "rgb_depth_uncertainty_m",
        "depth_uncertainty_m",
        "pure_rgb_verified",
        "jaw_depth_m",
        "cavity_depth_m",
        "neural_depth_fallback_enabled",
        "enforce_zero_sim_depth",
    }
)

_FORBIDDEN_DEPTH_KWARGS: Tuple[str, ...] = ("render_depth", "depth")


def is_forbidden_sim_depth_key(key: str) -> bool:
    k = str(key).strip().lower()
    if k in ALLOWED_DEPTH_SUBSTR_KEYS:
        return False
    if k in SIM_DEPTH_OBS_KEYS:
        return True
    if k.endswith("_depth") and not k.startswith(("rgb_", "est_", "mono_", "pred_", "tri_", "level_")):
        return True
    if "distance_to_image_plane" in k:
        return True
    return False


def _find_sim_depth_leaks(obj: Mapping[str, Any], prefix: str = "", max_depth: int = 4) -> List[str]:
    if max_depth <= 0:
        return []
    leaks: List[str] = []
    for k, v in obj.items():
        ks = str(k)
        path = f"{prefix}.{ks}" if prefix else ks
        if is_forbidden_sim_depth_key(ks):
            if v is not None:
                leaks.append(f"{path} (type={type(v).__name__})")
            continue
        if isinstance(v, Mapping):
            leaks.extend(_find_sim_depth_leaks(v, prefix=path, max_depth=max_depth - 1))
        elif isinstance(v, (list, tuple)):
            for idx, elem in enumerate(v):
                if isinstance(elem, Mapping):
                    leaks.extend(_find_sim_depth_leaks(elem, prefix=f"{path}[{idx}]", max_depth=max_depth - 1))
    return leaks


def assert_zero_sim_depth_obs(obs: Mapping[str, Any], context: str = "") -> None:
    """Fail-closed if `obs` carries ANY non-None simulator depth payload."""
    if not isinstance(obs, Mapping):
        return
    leaks = _find_sim_depth_leaks(obs)
    if leaks:
        ctx = f" [{context}]" if context else ""
        raise SimDepthLeakError(f"Zero-Sim-Depth violation{ctx}: non-None depth key(s): {', '.join(leaks)}")


def _strip_recursive(obj: Any, *, remove_keys: bool, max_depth: int) -> Any:
    if max_depth <= 0:
        return obj
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = dict(obj)
        for k in list(out.keys()):
            if is_forbidden_sim_depth_key(k):
                if remove_keys:
                    out.pop(k, None)
                else:
                    out[k] = None
                continue
            v = out[k]
            if isinstance(v, (Mapping, list, tuple)):
                out[k] = _strip_recursive(v, remove_keys=remove_keys, max_depth=max_depth - 1)
        return out
    if isinstance(obj, list):
        return [_strip_recursive(e, remove_keys=remove_keys, max_depth=max_depth - 1) if isinstance(e, (Mapping, list, tuple)) else e for e in obj]
    if isinstance(obj, tuple):
        return tuple(_strip_recursive(e, remove_keys=remove_keys, max_depth=max_depth - 1) if isinstance(e, (Mapping, list, tuple)) else e for e in obj)
    return obj


def strip_sim_depth_obs(obs: Mapping[str, Any], *, remove_keys: bool = False, max_depth: int = 4) -> Dict[str, Any]:
    """Recursively strip all simulator depth buffers while keeping RGB, K, extrinsics, and FK."""
    out: Dict[str, Any] = _strip_recursive(obs, remove_keys=remove_keys, max_depth=int(max_depth))
    out["pure_rgb_verified"] = True
    return out


def assert_hexashell_pure_rgb(host_or_settings: Any, context: str = "") -> None:
    """Assert that a HexaShell host, session, or Settings object has `depth == False`."""
    if host_or_settings is None:
        return
    if hasattr(host_or_settings, "depth") and bool(getattr(host_or_settings, "depth")):
        ctx = f" [{context}]" if context else ""
        raise SimDepthLeakError(f"HexaShell pure-RGB violation{ctx}: `.depth` MUST be False (got True).")
    sess = getattr(host_or_settings, "session", None)
    if sess is not None and hasattr(sess, "depth") and bool(getattr(sess, "depth")):
        ctx = f" [{context}]" if context else ""
        raise SimDepthLeakError(f"HexaShell pure-RGB violation{ctx}: `session.depth` MUST be False (got True).")


class ZeroSimDepthEnvWrapper:
    """Runtime gateway forcing `render_depth=False` / `depth=False` and sanitizing observations."""

    def __init__(self, env: Any, *, strict_reject_request: bool = True, remove_depth_keys: bool = False) -> None:
        self._env = env
        self._strict_reject_request = bool(strict_reject_request)
        self._remove_depth_keys = bool(remove_depth_keys)
        self.depth_requests_blocked: int = 0
        self.observations_sanitized: int = 0

    def get_observation(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        for kw_key in _FORBIDDEN_DEPTH_KWARGS:
            if kwargs.get(kw_key, False):
                self.depth_requests_blocked += 1
                if self._strict_reject_request:
                    raise SimDepthLeakError("Blocked forbidden simulator depth request in get_observation().")
        fn = self._env.get_observation
        try:
            params = inspect.signature(fn).parameters
        except Exception:
            params = {}
        for kw_key in _FORBIDDEN_DEPTH_KWARGS:
            if kw_key in params:
                kwargs[kw_key] = False
            else:
                kwargs.pop(kw_key, None)
        raw = fn(*args, **kwargs)
        self.observations_sanitized += 1
        clean = strip_sim_depth_obs(raw, remove_keys=self._remove_depth_keys)
        assert_zero_sim_depth_obs(clean, context="ZeroSimDepthEnvWrapper.get_observation")
        return clean

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


_FORBIDDEN_CALL_KW: Tuple[Tuple[str, str, Any], ...] = (
    ("OffScreenRenderEnv", "camera_depths", True),
    ("render", "depth", True),
    ("Settings", "depth", True),
)

_FORBIDDEN_REGEXES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sim_depth_annotator_enabled", re.compile(r'["\']distance_to_image_plane_capture["\']\s*\]\s*=\s*\{')),
    ("robodojo_vision_depth_true", re.compile(r'\[["\']vision["\']\]\[["\']depth["\']\]\s*=\s*True')),
    ("get_real_depth_map_call", re.compile(r"\bget_real_depth_map\s*\(")),
)


def scan_source_for_sim_depth_leaks(file_path: Path) -> List[Dict[str, Any]]:
    """Statically audit a Python source file for simulator depth leaks."""
    p = Path(file_path)
    src = p.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    findings: List[Dict[str, Any]] = []

    for lineno, line in enumerate(lines, start=1):
        s = line.strip()
        if not s or s.startswith("#") or "# depth-guard-ok" in s:
            continue
        for rule, pat in _FORBIDDEN_REGEXES:
            if pat.search(line):
                findings.append({"file": str(p), "line": lineno, "rule": rule, "detail": s[:160]})

    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        findings.append({"file": str(p), "line": int(exc.lineno or 0), "rule": "syntax_error", "detail": str(exc)})
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            lineno = int(getattr(node, "lineno", 0))
            line_txt = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
            if "# depth-guard-ok" in line_txt:
                continue
            for target_fn, kw_name, bad_val in _FORBIDDEN_CALL_KW:
                if fn == target_fn:
                    for kw in node.keywords:
                        if kw.arg == kw_name and isinstance(kw.value, ast.Constant) and kw.value.value is bad_val:
                            findings.append({"file": str(p), "line": lineno, "rule": f"{target_fn}_{kw_name}_true", "detail": line_txt[:160]})
    return findings
