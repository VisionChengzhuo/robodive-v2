"""Incremental JSON-code unescaper, Python AST statement splitter & mid-stream SAM 3 prefetch scanner.

Absorbs PyRUA-Duplex streaming execution into HexaShell's persistent Python REPL:
1. `IncrementalJsonCodeExtractor` streams decoded Python source characters directly from
   live SSE `tool_calls[].function.arguments` JSON deltas (`{"code": "..."}`).
2. `IncrementalASTStreamSplitter` tracks lexical nesting/strings/compound blocks and emits
   each complete top-level `ast.stmt` the instant it is syntactically closed, without waiting
   for `[DONE]`.
3. `SpeculativePerceptionScanner` detects `robot.find(...)` / `robot.measure(...)` literal
   queries mid-stream to fire async SAM 3 prefetch — strictly suppressing speculative prefetch
   after any motion call in the same cell to prevent stale-frame precision loss.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from .contracts import SafetyTier, mono_now

# Compound statement starters & continuations at column 0
_COMPOUND_START_RE = re.compile(
    r"^(?:async\s+)?(?:def|class|if|for|while|try|with|match)\b|^@"
)
_COMPOUND_CONT_RE = re.compile(r"^(?:elif|else|except|finally|case)\b")

# Motion calls that invalidate pre-motion camera frames (unless dry_run=True)
_MOTION_CALL_NAMES = frozenset({"goto", "gripper", "home", "wait", "arc", "both"})
_COMMIT_LOCK_CALL_NAMES = frozenset({"gripper", "arc"})
_BARRIER_CALL_NAMES = frozenset({"find", "measure", "look", "look_from", "to_world", "image"})

_CAMERA_NAME_TOKENS = frozenset({"agentview", "wrist", "head", "left_wrist", "right_wrist", "all"})

# Lightweight regexes for mid-stream partial-line speculative perception intent detection
# Matches completed literal call arguments before newline arrives:
#   robot.measure("red cup") / robot.measure('red cup', cams='auto')
_PARTIAL_MEASURE_RE = re.compile(
    r"""\brobot\.measure\s*\(\s*(?P<q>['"])(?P<text>(?:\\.|[^\\'"\n])+?)(?P=q)\s*(?:,|\))"""
)
#   robot.measure(('agentview', (384, 300))) / robot.measure(("head", (210, 145)))
_PARTIAL_MEASURE_POINT_RE = re.compile(
    r"""\brobot\.measure\s*\(\s*\(\s*(?P<q>['"])(?P<cam>[a-zA-Z0-9_]+)(?P=q)\s*,\s*\(\s*(?P<u>\d+(?:\.\d+)?)\s*,\s*(?P<v>\d+(?:\.\d+)?)\s*\)\s*\)\s*(?:,|\))"""
)
#   robot.find("head", "red cup") or robot.find(cam="head", text="red cup") or robot.find(text="red cup")
_PARTIAL_FIND_POS_RE = re.compile(
    r"""\brobot\.find\s*\(\s*(?P<q1>['"])(?P<cam>[a-zA-Z0-9_]+)(?P=q1)\s*,\s*(?P<q2>['"])(?P<text>(?:\\.|[^\\'"\n])+?)(?P=q2)\s*(?:,|\))"""
)
_PARTIAL_FIND_KW_RE = re.compile(
    r"""\brobot\.find\s*\([^)\n]*?\btext\s*=\s*(?P<q>['"])(?P<text>(?:\\.|[^\\'"\n])+?)(?P=q)\s*(?:,|\))"""
)
#   robot.find('agentview', at=(334, 300)) / robot.find("wrist", at=(210, 145))
_PARTIAL_FIND_POINT_RE = re.compile(
    r"""\brobot\.find\s*\(\s*(?P<q>['"])(?P<cam>[a-zA-Z0-9_]+)(?P=q)\s*,\s*at\s*=\s*\(\s*(?P<u>\d+(?:\.\d+)?)\s*,\s*(?P<v>\d+(?:\.\d+)?)\s*\)\s*(?:,|\))"""
)
_PARTIAL_MOTION_RE = re.compile(
    r"""\brobot\.(?:goto|gripper|home|wait|arc|both)\s*\("""
)
_PARTIAL_BARRIER_RE = re.compile(
    r"""\brobot\.(?:look|look_from|measure|find|image)\s*\("""
)
_PARTIAL_MEASURE_OR_FIND_RE = re.compile(
    r"""\brobot\.(?:measure|find)\s*\("""
)

_POINT_QUERY_PREFIX = "__pt__:"


def encode_point_query(cam: str, u: float, v: float) -> str:
    """Encode a point-prompt `robot.measure((cam, (u, v)))` into a canonical cache key."""
    return f"{_POINT_QUERY_PREFIX}{cam.strip()}:{int(round(float(u)))}:{int(round(float(v)))}"


def decode_point_query(query: str) -> Optional[Tuple[str, Tuple[int, int]]]:
    """Decode a canonical point-prompt query key back into `(cam, (u, v))`."""
    if not isinstance(query, str) or not query.startswith(_POINT_QUERY_PREFIX):
        return None
    rest = query[len(_POINT_QUERY_PREFIX) :]
    parts = rest.split(":")
    if len(parts) != 3:
        return None
    cam, us, vs = parts[0].strip(), parts[1].strip(), parts[2].strip()
    if not cam:
        return None
    try:
        return (cam, (int(us), int(vs)))
    except ValueError:
        return None


def code_has_post_motion_barrier(code: str) -> bool:
    """Return True if `code` contains an observation barrier (`look`/`measure`/`find`/`image`) AFTER a non-dry-run motion call."""
    if not code:
        return False
    motion_pos = SpeculativePerceptionScanner._find_first_motion_pos(code)
    if motion_pos is None:
        return False
    tail = code[motion_pos + 1 :]
    return _PARTIAL_BARRIER_RE.search(tail) is not None


def code_has_post_motion_measure_or_find(code: str) -> bool:
    """Return True if `code` calls `measure`/`find` AFTER a non-dry-run motion call (cannot be verified by JEV alone)."""
    if not code:
        return False
    motion_pos = SpeculativePerceptionScanner._find_first_motion_pos(code)
    if motion_pos is None:
        return False
    tail = code[motion_pos + 1 :]
    return _PARTIAL_MEASURE_OR_FIND_RE.search(tail) is not None


_READ_ONLY_CALL_NAMES = frozenset(
    {
        "print",
        "len",
        "str",
        "repr",
        "round",
        "min",
        "max",
        "abs",
        "range",
        "list",
        "tuple",
        "dict",
        "set",
        "int",
        "float",
        "bool",
        "dir",
        "type",
        "getattr",
        "hasattr",
        "isinstance",
        "format",
        "state",
        "task",
        "look",
        "look_from",
        "image",
        "camera",
        "things",
        "to_world",
        "to_pixel",
        "find",
        "measure",
    }
)


def code_is_read_only_observation(code: str) -> bool:
    """Return True if `code` contains ZERO physical action calls (only read/print/look/measure).

    Used by K=2 double-buffering to reject useless read-only standby cells (e.g.
    `print(robot.state()); robot.look('all')`) while accepting both direct `robot.goto/gripper/both`
    and user-defined REPL helpers (`place(...)`, `picklow(...)`, `go(...)`).
    """
    if not code or not code.strip():
        return True
    try:
        tree = ast.parse(code, "<k2_ro>", "exec")
    except SyntaxError:
        return True
    saw_any_call = False
    saw_any_action = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        saw_any_call = True
        rname = _extract_robot_call_name(node)
        if rname is not None:
            if rname in _MOTION_CALL_NAMES and not _is_dry_run_true(node):
                saw_any_action = True
                break
            continue
        # Non-robot call (e.g. builtin `print` vs REPL helper `place(...)` / `go(...)`)
        fn = node.func
        cname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if cname and cname not in _READ_ONLY_CALL_NAMES:
            saw_any_action = True
            break
    return saw_any_call and (not saw_any_action)


_PARTIAL_LOOK_ONLY_RE = re.compile(r"""\brobot\.(?:look|look_from)\s*\(""")
_PARTIAL_IRREVERSIBLE_RELEASE_RE = re.compile(
    r"""\brobot\.gripper\s*\([^)\n]*(?:['"]open(?:ed)?['"]|\b(?:0\.(?:0[6-9]|[1-9]\d*)|1(?:\.0*)?)\b)"""
    r"""|\bgrip\s*=\s*(?:['"]open(?:ed)?['"]|(?:0\.(?:0[6-9]|[1-9]\d*)|1(?:\.0*)?)\b)"""
    r"""|['"]grip['"]\s*:\s*(?:['"]open(?:ed)?['"]|(?:0\.(?:0[6-9]|[1-9]\d*)|1(?:\.0*)?)\b)""",
    re.IGNORECASE,
)


def _is_open_opening_expr(node: Optional[ast.AST]) -> bool:
    if node is None:
        return False
    s = _const_str(node)
    if s is not None:
        return s.strip().lower() in ("open", "opened")
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        # Match upstream HexaShell `armhost.py:589` (`opening > 0.05` releases/opens the fingers)
        return float(node.value) > 0.05
    return False


def code_has_irreversible_release(code: str) -> bool:
    """Return True if `code` calls an irreversible gripper open/release (`gripper(..., 'open'/'opened'/>0.05)`,
    `goto(..., grip=...)`, `arc(..., grip=...)`, or `both(..., dict(grip=...))`).

    Used by K=2 double-buffering to prevent speculative blind standbys from executing an
    irreversible release without inspecting a fresh visual frame first.
    """
    if not code or not code.strip():
        return False
    try:
        tree = ast.parse(code, "<k2_release>", "exec")
    except SyntaxError:
        return _PARTIAL_IRREVERSIBLE_RELEASE_RE.search(code) is not None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        rname = _extract_robot_call_name(node)
        if rname is None or _is_dry_run_true(node):
            continue
        if rname == "gripper":
            for a in node.args:
                if _is_open_opening_expr(a):
                    return True
            for kw in node.keywords:
                if kw.arg in ("opening", "grip", "action", "cmd", "state", "width") and _is_open_opening_expr(
                    kw.value
                ):
                    return True
        elif rname in ("goto", "arc"):
            for kw in node.keywords:
                if kw.arg in ("grip", "gripper", "opening") and _is_open_opening_expr(kw.value):
                    return True
        elif rname == "both":
            for kw in node.keywords:
                if kw.arg in ("left", "right"):
                    if isinstance(kw.value, ast.Dict):
                        for dk, dv in zip(kw.value.keys, kw.value.values):
                            if _const_str(dk) in ("grip", "gripper", "opening") and _is_open_opening_expr(dv):
                                return True
                    elif (
                        isinstance(kw.value, ast.Call)
                        and isinstance(kw.value.func, ast.Name)
                        and kw.value.func.id == "dict"
                    ):
                        for dkw in kw.value.keywords:
                            if dkw.arg in ("grip", "gripper", "opening") and _is_open_opening_expr(dkw.value):
                                return True
    return False


def code_has_partial_irreversible_release(code: str) -> bool:
    """Fast mid-stream check detecting an irreversible gripper release before `[DONE]`."""
    if not code:
        return False
    return _PARTIAL_IRREVERSIBLE_RELEASE_RE.search(code) is not None


def count_non_dry_run_gotos(code: str) -> int:
    """Count non-dry-run `robot.goto(...)` / `robot.both(...)` calls in `code`, including calls
    to local wrapper helpers (`def go(...): ... robot.goto(...)`). Returns 0 on parse failure.
    """
    if not code or not code.strip():
        return 0
    try:
        tree = ast.parse(code, "<k2_goto_cnt>", "exec")
    except SyntaxError:
        return 0
    wrapper_names: Set[str] = set()
    def_nodes: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            def_nodes.add(id(node))
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    rname = _extract_robot_call_name(sub)
                    if rname in ("goto", "both") and not _is_dry_run_true(sub):
                        wrapper_names.add(node.name)
                        break

    def _walk_outside_defs(stmts: Sequence[ast.AST]) -> int:
        cnt = 0
        for st in stmts:
            if id(st) in def_nodes:
                continue
            for node in ast.walk(st):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(node, ast.Call):
                    rname = _extract_robot_call_name(node)
                    if rname in ("goto", "both") and not _is_dry_run_true(node):
                        cnt += 1
                    elif isinstance(node.func, ast.Name) and node.func.id in wrapper_names:
                        if not _is_dry_run_true(node):
                            cnt += 1
        return cnt

    return _walk_outside_defs(tree.body)


def code_has_leading_look_without_motion(code: str) -> bool:
    """Return True as soon as partial streaming code calls `robot.look()` with NO prior motion/action call.

    Used inside K=2 standby streaming to cancel useless read-only standbys mid-stream (`<0.5s`)
    instead of waiting 5+ seconds for `[DONE]` only to discard a read-only cell.
    """
    if not code:
        return False
    m_look = _PARTIAL_LOOK_ONLY_RE.search(code)
    if m_look is None:
        return False
    prefix = code[: m_look.start()]
    # If any non-dry-run robot motion appeared before `robot.look(`, it is NOT look-only!
    if SpeculativePerceptionScanner._find_first_motion_pos(prefix) is not None:
        return False
    # Check if any non-read-only helper call (like RoboDojo `place(...)`, `picklow(...)`, `go(...)`) appeared
    for m_call in re.finditer(r"""(?<!\.)\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(""", prefix):
        cname = m_call.group(1)
        if cname not in _READ_ONLY_CALL_NAMES and cname not in ("if", "for", "while", "with", "def", "class", "return", "elif"):
            return False
    return True


def estimate_cell_goto_travel_m(
    code: str,
    start_xyz: Optional[Tuple[float, float, float]],
) -> Optional[float]:
    """Estimate total Euclidean travel distance (m) of non-dry-run `robot.goto(...)` calls in `code`."""
    if not code or not code.strip():
        return None
    try:
        tree = ast.parse(code, "<k2_dist>", "exec")
    except SyntaxError:
        return None
    cur = start_xyz
    total = 0.0
    saw_goto = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        rname = _extract_robot_call_name(node)
        if rname not in ("goto", "both") or _is_dry_run_true(node):
            continue
        if rname == "both":
            best_d = 0.0
            last_nxt: Optional[Tuple[float, float, float]] = None
            for kw in node.keywords:
                if kw.arg in ("left", "right") and isinstance(kw.value, ast.Dict):
                    for dk, dv in zip(kw.value.keys, kw.value.values):
                        if _const_str(dk) == "xyz":
                            nums = _const_float_tuple(dv)
                            if nums is not None and len(nums) >= 3:
                                nxt = (nums[0], nums[1], nums[2])
                                last_nxt = nxt
                                if cur is not None:
                                    d_arm = ((nxt[0] - cur[0]) ** 2 + (nxt[1] - cur[1]) ** 2 + (nxt[2] - cur[2]) ** 2) ** 0.5
                                    best_d = max(best_d, d_arm)
                                    saw_goto = True
            if best_d > 0.0:
                total += best_d
            if last_nxt is not None:
                cur = last_nxt
            continue
        xyz_node = None
        by_node = None
        for kw in node.keywords:
            if kw.arg == "xyz":
                xyz_node = kw.value
            elif kw.arg == "by":
                by_node = kw.value
        if xyz_node is None:
            if len(node.args) >= 2 and _const_str(node.args[0]) is not None:
                xyz_node = node.args[1]
            elif len(node.args) >= 1 and _const_str(node.args[0]) is None:
                xyz_node = node.args[0]
        if xyz_node is not None:
            nums = _const_float_tuple(xyz_node)
            if nums is not None and len(nums) >= 3:
                nxt = (nums[0], nums[1], nums[2])
                if cur is not None:
                    total += ((nxt[0] - cur[0]) ** 2 + (nxt[1] - cur[1]) ** 2 + (nxt[2] - cur[2]) ** 2) ** 0.5
                    saw_goto = True
                cur = nxt
        if by_node is not None:
            dnums = _const_float_tuple(by_node)
            if dnums is not None and len(dnums) >= 3:
                total += (dnums[0] ** 2 + dnums[1] ** 2 + dnums[2] ** 2) ** 0.5
                saw_goto = True
                if cur is not None:
                    cur = (cur[0] + dnums[0], cur[1] + dnums[1], cur[2] + dnums[2])
    return total if saw_goto else None


def estimate_cell_terminal_fk(code: str, fallback_fk: dict) -> dict:
    """Estimate terminal TCP `{'at': (x, y, z)}` from the LAST non-dry-run `robot.goto(...)` in `code`.

    Handles multi-goto cells (e.g. `goto(descend); gripper('close'); goto(lift)`) so K=2
    Commit-Time FK validation compares against the end-of-cell pose rather than the first waypoint.
    """
    out = dict(fallback_fk)
    if not code or not code.strip():
        return out
    try:
        tree = ast.parse(code, "<k2_fk>", "exec")
    except SyntaxError:
        return out

    cur_xyz: Optional[Tuple[float, float, float]] = None
    if isinstance(out.get("at"), (list, tuple)) and len(out["at"]) >= 3:
        cur_xyz = (float(out["at"][0]), float(out["at"][1]), float(out["at"][2]))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        rname = _extract_robot_call_name(node)
        if rname not in ("goto", "both") or _is_dry_run_true(node):
            continue
        if rname == "both":
            for kw in node.keywords:
                if kw.arg in ("left", "right") and isinstance(kw.value, ast.Dict):
                    for dk, dv in zip(kw.value.keys, kw.value.values):
                        if _const_str(dk) == "xyz":
                            nums = _const_float_tuple(dv)
                            if nums is not None and len(nums) >= 3:
                                cur_xyz = (nums[0], nums[1], nums[2])
            continue
        xyz_node = None
        by_node = None
        for kw in node.keywords:
            if kw.arg == "xyz":
                xyz_node = kw.value
            elif kw.arg == "by":
                by_node = kw.value
        if xyz_node is None:
            if len(node.args) >= 2 and _const_str(node.args[0]) is not None:
                xyz_node = node.args[1]
            elif len(node.args) >= 1 and _const_str(node.args[0]) is None:
                xyz_node = node.args[0]
        if xyz_node is not None:
            nums = _const_float_tuple(xyz_node)
            if nums is not None and len(nums) >= 3:
                cur_xyz = (nums[0], nums[1], nums[2])
        if by_node is not None and cur_xyz is not None:
            dnums = _const_float_tuple(by_node)
            if dnums is not None and len(dnums) >= 3:
                cur_xyz = (cur_xyz[0] + dnums[0], cur_xyz[1] + dnums[1], cur_xyz[2] + dnums[2])

    if cur_xyz is not None:
        out["at"] = cur_xyz
    return out


@dataclass(frozen=True)
class SpeculativePerceptionIntent:
    """Perception intent discovered mid-stream for immediate async SAM 3 prefetch."""

    op_kind: Literal["find", "measure"]
    query: str
    cam: Optional[str]
    discovered_mono: float


@dataclass(frozen=True)
class StreamedStatement:
    """One complete top-level Python statement ready for immediate persistent-REPL dispatch."""

    index: int
    code: str
    ast_kind: str
    safety_tier: SafetyTier
    emitted_mono: float
    is_final: bool = False
    has_motion: bool = False
    has_perception: bool = False
    suppress_expr_repr: bool = True
    robot_calls: Tuple[str, ...] = ()
    perception_intents: Tuple[SpeculativePerceptionIntent, ...] = ()


# ---------------------------------------------------------------------------
# 1. Incremental JSON `"code"` Field Extractor
# ---------------------------------------------------------------------------
class IncrementalJsonCodeExtractor:
    """Streams the decoded value of `"code"` out of partial JSON `{"code": "..."}` deltas."""

    _SIMPLE_ESCAPES = {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }

    def __init__(self, target_key: str = "code") -> None:
        self._target_key = target_key
        # States: SEEK_OBJ -> SEEK_KEY -> IN_KEY -> SEEK_COLON -> SEEK_VAL -> IN_CODE | SKIP_VAL -> DONE
        self._state: str = "SEEK_OBJ"
        self._depth: int = 0
        self._key_buf: List[str] = []
        self._in_escape: bool = False
        self._unicode_buf: Optional[List[str]] = None
        self._pending_high_surrogate: Optional[int] = None
        self._skip_in_str: bool = False
        self._skip_escape: bool = False
        self._skip_depth: int = 0
        self.finished: bool = False
        self.full_code_parts: List[str] = []

    @property
    def full_code(self) -> str:
        return "".join(self.full_code_parts)

    def feed(self, delta: str) -> str:
        """Feed a raw JSON arguments delta and return newly decoded Python code characters."""
        if not delta or self.finished:
            return ""
        out: List[str] = []
        for ch in delta:
            if self._state == "IN_CODE":
                decoded = self._consume_code_char(ch)
                if decoded is not None:
                    out.append(decoded)
                if self._state == "DONE":
                    self.finished = True
                    break
            elif self._state == "SEEK_OBJ":
                if ch == "{":
                    self._depth = 1
                    self._state = "SEEK_KEY"
            elif self._state == "SEEK_KEY":
                if ch == '"':
                    self._key_buf = []
                    self._in_escape = False
                    self._state = "IN_KEY"
                elif ch == "}":
                    self._state = "DONE"
                    self.finished = True
                    break
            elif self._state == "IN_KEY":
                if self._in_escape:
                    self._key_buf.append(self._SIMPLE_ESCAPES.get(ch, ch))
                    self._in_escape = False
                elif ch == "\\":
                    self._in_escape = True
                elif ch == '"':
                    self._state = "SEEK_COLON"
                else:
                    self._key_buf.append(ch)
            elif self._state == "SEEK_COLON":
                if ch == ":":
                    key = "".join(self._key_buf)
                    if key == self._target_key:
                        self._state = "SEEK_CODE_QUOTE"
                    else:
                        self._state = "SKIP_VAL"
                        self._skip_in_str = False
                        self._skip_escape = False
                        self._skip_depth = 0
            elif self._state == "SEEK_CODE_QUOTE":
                if ch == '"':
                    self._in_escape = False
                    self._unicode_buf = None
                    self._pending_high_surrogate = None
                    self._state = "IN_CODE"
                elif not ch.isspace():
                    # Non-string value for code; bail out cleanly
                    self._state = "DONE"
                    self.finished = True
                    break
            elif self._state == "SKIP_VAL":
                if self._skip_in_str:
                    if self._skip_escape:
                        self._skip_escape = False
                    elif ch == "\\":
                        self._skip_escape = True
                    elif ch == '"':
                        self._skip_in_str = False
                else:
                    if ch == '"':
                        self._skip_in_str = True
                    elif ch in "{[":
                        self._skip_depth += 1
                    elif ch in "}]":
                        if self._skip_depth > 0:
                            self._skip_depth -= 1
                        elif ch == "}":
                            self._state = "DONE"
                            self.finished = True
                            break
                    elif ch == "," and self._skip_depth == 0:
                        self._state = "SEEK_KEY"
        chunk = "".join(out)
        if chunk:
            self.full_code_parts.append(chunk)
        return chunk

    def _consume_code_char(self, ch: str) -> Optional[str]:
        if self._unicode_buf is not None:
            self._unicode_buf.append(ch)
            if len(self._unicode_buf) == 4:
                hex_str = "".join(self._unicode_buf)
                self._unicode_buf = None
                try:
                    codepoint = int(hex_str, 16)
                except ValueError:
                    return f"\\u{hex_str}"
                if 0xD800 <= codepoint <= 0xDBFF:
                    self._pending_high_surrogate = codepoint
                    return None
                if 0xDC00 <= codepoint <= 0xDFFF and self._pending_high_surrogate is not None:
                    hi = self._pending_high_surrogate
                    self._pending_high_surrogate = None
                    full_cp = 0x10000 + ((hi - 0xD800) << 10) + (codepoint - 0xDC00)
                    return chr(full_cp)
                if self._pending_high_surrogate is not None:
                    # Orphan high surrogate; replace cleanly
                    self._pending_high_surrogate = None
                    return "\ufffd" + chr(codepoint)
                return chr(codepoint)
            return None

        if self._in_escape:
            self._in_escape = False
            if ch == "u":
                self._unicode_buf = []
                return None
            if self._pending_high_surrogate is not None:
                self._pending_high_surrogate = None
            return self._SIMPLE_ESCAPES.get(ch, ch)

        if self._pending_high_surrogate is not None:
            self._pending_high_surrogate = None

        if ch == "\\":
            self._in_escape = True
            return None
        if ch == '"':
            self._state = "DONE"
            return None
        return ch


# ---------------------------------------------------------------------------
# 2. AST Statement Inspection Helpers
# ---------------------------------------------------------------------------
def _extract_robot_call_name(call: ast.Call) -> Optional[str]:
    """Return `goto`/`find`/`measure`/etc. for `robot.<name>(...)` or `robot.both(...)`."""
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        if func.value.id == "robot":
            return func.attr
    return None


def _is_dry_run_true(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "dry_run" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return True
    return False


def _has_true_kw(call: ast.Call, kw_name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == kw_name and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return True
    return False


def _const_str(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        return val if val else None
    return None


def analyze_statement_ast(
    stmt: ast.stmt,
    *,
    now: float,
) -> Tuple[SafetyTier, bool, bool, Tuple[str, ...], Tuple[SpeculativePerceptionIntent, ...]]:
    """Conservatively classify a parsed `ast.stmt` for safety tier & perception intents."""
    tier: SafetyTier = "async_cruise"
    has_motion = False
    has_perception = False
    call_names: List[str] = []
    intents: List[SpeculativePerceptionIntent] = []

    def _upgrade_tier(candidate: SafetyTier) -> None:
        nonlocal tier
        rank = {"async_cruise": 0, "sync_settle_barrier": 1, "commit_lock": 2}
        if rank[candidate] > rank[tier]:
            tier = candidate

    for node in ast.walk(stmt):
        if not isinstance(node, ast.Call):
            continue
        name = _extract_robot_call_name(node)
        if name is None:
            continue
        call_names.append(name)

        if name in _MOTION_CALL_NAMES and not _is_dry_run_true(node):
            has_motion = True
            if name in _COMMIT_LOCK_CALL_NAMES:
                _upgrade_tier("commit_lock")
            elif name == "goto":
                if _has_true_kw(node, "contact") or _has_true_kw(node, "gentle"):
                    _upgrade_tier("commit_lock")
                else:
                    # Check relative `by=(dx, dy, dz)` short/descent heuristics statically
                    for kw in node.keywords:
                        if kw.arg == "by" and isinstance(kw.value, (ast.Tuple, ast.List)):
                            nums = _const_float_tuple(kw.value)
                            if nums is not None and len(nums) == 3:
                                dx, dy, dz = nums
                                dist = (dx * dx + dy * dy + dz * dz) ** 0.5
                                if dist < 0.05 or (dz < -0.02 and (dx * dx + dy * dy) ** 0.5 < 0.05):
                                    _upgrade_tier("commit_lock")
            elif name == "both":
                # Conservative: if either dict mentions grip/contact/gentle, commit_lock
                src_seg = ast.dump(node)
                if "'grip'" in src_seg or "'contact'" in src_seg or "'gentle'" in src_seg:
                    _upgrade_tier("commit_lock")
        elif name in _BARRIER_CALL_NAMES:
            has_perception = True
            _upgrade_tier("sync_settle_barrier")
            if name == "measure" and node.args:
                q = _const_str(node.args[0])
                if q and q.lower() not in _CAMERA_NAME_TOKENS:
                    intents.append(SpeculativePerceptionIntent("measure", q, None, now))
                elif isinstance(node.args[0], (ast.Tuple, ast.List)) and len(node.args[0].elts) == 2:
                    cam_p = _const_str(node.args[0].elts[0])
                    uv_p = _const_float_tuple(node.args[0].elts[1])
                    if cam_p and uv_p is not None and len(uv_p) == 2:
                        intents.append(
                            SpeculativePerceptionIntent("measure", encode_point_query(cam_p, uv_p[0], uv_p[1]), cam_p, now)
                        )
            elif name == "find":
                cam: Optional[str] = None
                q: Optional[str] = None
                if len(node.args) >= 1:
                    cam = _const_str(node.args[0])
                if len(node.args) >= 2:
                    q = _const_str(node.args[1])
                for kw in node.keywords:
                    if kw.arg == "cam":
                        cam = _const_str(kw.value)
                    elif kw.arg == "text":
                        q = _const_str(kw.value)
                if q:
                    intents.append(SpeculativePerceptionIntent("find", q, cam, now))

    return tier, has_motion, has_perception, tuple(call_names), tuple(intents)


def _const_float_tuple(node: ast.AST) -> Optional[Tuple[float, ...]]:
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None
    out: List[float] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float)):
            out.append(float(elt.value))
        elif (
            isinstance(elt, ast.UnaryOp)
            and isinstance(elt.op, ast.USub)
            and isinstance(elt.operand, ast.Constant)
            and isinstance(elt.operand.value, (int, float))
        ):
            out.append(-float(elt.operand.value))
        else:
            return None
    return tuple(out)


# ---------------------------------------------------------------------------
# 3. Mid-Stream Speculative Perception Scanner (Zero Stale-Frame Guarantee)
# ---------------------------------------------------------------------------
class SpeculativePerceptionScanner:
    """Scans streaming Python source for `robot.find`/`robot.measure` literal queries.

    Strict anti-staleness rule:
      Once any motion call (`goto`/`gripper`/`home`/`wait`/`arc`/`both`, excluding
      `dry_run=True`) is observed in the current cell stream, speculative prefetch
      is suppressed for all subsequent lines of that cell so we NEVER prefetch
      SAM 3 masks against pre-motion camera frames!
    """

    def __init__(self, *, clock: Optional[Callable[[], float]] = None) -> None:
        self._clock = clock
        self._buffer: str = ""
        self._seen_keys: Set[Tuple[str, str, Optional[str]]] = set()
        self.motion_barrier_active: bool = False

    def reset(self) -> None:
        self._buffer = ""
        self._seen_keys.clear()
        self.motion_barrier_active = False

    def notify_motion_settled(self) -> None:
        """Allow fresh speculative prefetch after a motion barrier has settled."""
        self.motion_barrier_active = False
        self._seen_keys.clear()

    def scan_delta(self, code_delta: str) -> List[SpeculativePerceptionIntent]:
        if not code_delta:
            return []
        prev_len = len(self._buffer)
        self._buffer += code_delta
        if self.motion_barrier_active:
            return []

        now = mono_now(self._clock)
        # Check if a non-dry-run motion call appeared anywhere in the new region
        # Find earliest motion call offset in full buffer (if not dry_run=True)
        motion_pos = self._find_first_motion_pos(self._buffer)
        search_text = self._buffer if motion_pos is None else self._buffer[:motion_pos]

        discovered: List[SpeculativePerceptionIntent] = []
        # Scan only up to `search_text` (strictly BEFORE any motion call!)
        for match in _PARTIAL_MEASURE_RE.finditer(search_text):
            q = match.group("text").strip()
            if q.lower() in _CAMERA_NAME_TOKENS:
                continue
            key = ("measure", q, None)
            if q and key not in self._seen_keys:
                self._seen_keys.add(key)
                discovered.append(SpeculativePerceptionIntent("measure", q, None, now))

        for match in _PARTIAL_MEASURE_POINT_RE.finditer(search_text):
            cam = match.group("cam").strip()
            pt_q = encode_point_query(cam, float(match.group("u")), float(match.group("v")))
            key = ("measure", pt_q, cam)
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                discovered.append(SpeculativePerceptionIntent("measure", pt_q, cam, now))

        for match in _PARTIAL_FIND_POS_RE.finditer(search_text):
            cam = match.group("cam").strip()
            q = match.group("text").strip()
            key = ("find", q, cam)
            if q and key not in self._seen_keys:
                self._seen_keys.add(key)
                discovered.append(SpeculativePerceptionIntent("find", q, cam, now))

        for match in _PARTIAL_FIND_KW_RE.finditer(search_text):
            q = match.group("text").strip()
            # Try to find cam=... inside the same call span
            span_txt = match.group(0)
            cam_m = re.search(r"""\bcam\s*=\s*['"]([a-zA-Z0-9_]+)['"]""", span_txt)
            cam = cam_m.group(1) if cam_m else None
            key = ("find", q, cam)
            if q and key not in self._seen_keys:
                self._seen_keys.add(key)
                discovered.append(SpeculativePerceptionIntent("find", q, cam, now))

        for match in _PARTIAL_FIND_POINT_RE.finditer(search_text):
            cam = match.group("cam").strip()
            pt_q = encode_point_query(cam, float(match.group("u")), float(match.group("v")))
            key = ("find", pt_q, cam)
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                discovered.append(SpeculativePerceptionIntent("find", pt_q, cam, now))

        if motion_pos is not None and motion_pos >= prev_len - 32:
            self.motion_barrier_active = True
        elif motion_pos is not None:
            self.motion_barrier_active = True

        return discovered

    @staticmethod
    def _find_first_motion_pos(text: str) -> Optional[int]:
        for m in _PARTIAL_MOTION_RE.finditer(text):
            # Ignore `robot.goto(..., dry_run=True)` by checking up to closing paren on line
            tail = text[m.start() : m.start() + 240]
            line_end = tail.find("\n")
            snippet = tail if line_end == -1 else tail[:line_end]
            if "dry_run=True" in snippet or "dry_run = True" in snippet:
                continue
            return m.start()
        return None


# ---------------------------------------------------------------------------
# 4. Incremental Top-Level Python AST Statement Splitter
# ---------------------------------------------------------------------------
class IncrementalASTStreamSplitter:
    """Incrementally splits streaming Python cell source into complete top-level AST statements.

    Guarantees:
    - Never splits inside multiline strings (`'''`/`\"\"\"`), bracketed expressions (`()`, `[]`,
      `{}`), line continuations (`\\`), or compound statements (`if`/`elif`/`else`, `for`/`else`,
      `try`/`except`/`finally`, `with`, `def`, `class`, decorators).
    - Emits simple top-level statements the instant their terminating newline arrives and
      `ast.parse` succeeds.
    - Emits compound statements as soon as a non-continuation top-level line starts at col 0,
      or at `finalize()`.
    - Preserves `suppress_expr_repr=True` for intermediate statements and `False` ONLY on the
      final statement of a cell, matching HexaShell's `worker.py` trailing-expression semantics.
    """

    def __init__(self, *, clock: Optional[Callable[[], float]] = None) -> None:
        self._clock = clock
        self._partial_line: str = ""
        self._stmt_lines: List[str] = []
        self._stmt_is_compound: bool = False
        self._paren_depth: int = 0
        self._in_string: Optional[str] = None  # "'", '"', "'''", '"""'
        self._stmt_index: int = 0
        self._finalized: bool = False
        self._after_top_level_semi: bool = False
        self.scanner = SpeculativePerceptionScanner(clock=clock)

    def reset(self) -> None:
        self._partial_line = ""
        self._stmt_lines.clear()
        self._stmt_is_compound = False
        self._paren_depth = 0
        self._in_string = None
        self._stmt_index = 0
        self._finalized = False
        self._after_top_level_semi = False
        self.scanner.reset()

    def feed(self, code_delta: str) -> Tuple[List[StreamedStatement], List[SpeculativePerceptionIntent]]:
        """Feed newly decoded Python source text; return `(ready_statements, prefetch_intents)`."""
        if self._finalized:
            raise RuntimeError("IncrementalASTStreamSplitter already finalized")
        if not code_delta:
            return [], []

        intents = self.scanner.scan_delta(code_delta)
        ready: List[StreamedStatement] = []

        self._partial_line += code_delta
        if self._after_top_level_semi:
            self._partial_line = self._partial_line.lstrip(" \t")
            if self._partial_line:
                self._after_top_level_semi = False

        while "\n" in self._partial_line:
            line, self._partial_line = self._partial_line.split("\n", 1)
            full_line = line + "\n"
            ready.extend(self._process_complete_line(full_line))

        # Wave-2: Immediately split top-level semicolon-separated simple statements (`a; b; c`)
        # before `\n` or `[DONE]` arrives — real GPT-6.2-Astra frequently emits single-line
        # semicolon-delimited cells (`measure(...); measure(...); print(...); look(...)`).
        if self._partial_line and not self._stmt_lines and self._paren_depth == 0 and self._in_string is None:
            ready.extend(self._flush_top_level_semicolons())

        return ready, intents

    def _flush_top_level_semicolons(self) -> List[StreamedStatement]:
        """Extract complete top-level simple statements delimited by `;` from `self._partial_line`."""
        ready: List[StreamedStatement] = []
        while ";" in self._partial_line:
            src = self._partial_line
            # Never split indented lines or compound headers (`if cond: a=1; b=2` belongs to one suite!)
            if src[0].isspace():
                break
            semi_idx = self._find_top_level_semicolon(src)
            if semi_idx is None:
                break
            seg = src[:semi_idx].strip()
            if not seg:
                self._partial_line = src[semi_idx + 1 :].lstrip(" \t")
                if not self._partial_line:
                    self._after_top_level_semi = True
                continue
            if _COMPOUND_START_RE.match(seg) or _COMPOUND_CONT_RE.match(seg):
                # Compound one-liner like `if cond: a=1; b=2` must stay whole until `\n` or finalize()
                break
            if not self._can_parse_exec(seg):
                break
            ready.extend(self._compile_and_emit(seg, is_final=False))
            self._partial_line = src[semi_idx + 1 :].lstrip(" \t")
            if not self._partial_line:
                self._after_top_level_semi = True
        return ready

    def finalize(self) -> List[StreamedStatement]:
        """Flush any remaining partial line/compound block at end-of-stream."""
        if self._finalized:
            return []
        self._finalized = True
        ready: List[StreamedStatement] = []
        if self._partial_line:
            if self._after_top_level_semi:
                self._partial_line = self._partial_line.lstrip(" \t")
                self._after_top_level_semi = False
            if self._partial_line:
                self._stmt_lines.append(self._partial_line)
            self._partial_line = ""
        if self._stmt_lines:
            src = "".join(self._stmt_lines)
            self._stmt_lines.clear()
            ready.extend(self._compile_and_emit(src, is_final=True))
        return ready

    @staticmethod
    def _find_top_level_semicolon(line: str) -> Optional[int]:
        """Return index of first `;` at bracket depth 0 outside strings and comments, or None."""
        i = 0
        n = len(line)
        depth = 0
        in_str: Optional[str] = None
        while i < n:
            ch = line[i]
            if in_str is not None:
                if ch == "\\":
                    i += 2
                    continue
                if len(in_str) == 3:
                    if line[i : i + 3] == in_str:
                        in_str = None
                        i += 3
                        continue
                else:
                    if ch == in_str:
                        in_str = None
                        i += 1
                        continue
                i += 1
                continue
            if ch == "#":
                return None
            if ch in ("'", '"'):
                if line[i : i + 3] in ("'''", '"""'):
                    in_str = line[i : i + 3]
                    i += 3
                else:
                    in_str = ch
                    i += 1
                continue
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                return i
            i += 1
        return None

    def _process_complete_line(self, line: str) -> List[StreamedStatement]:
        ready: List[StreamedStatement] = []
        stripped = line.strip()
        is_blank_or_comment = (not stripped) or stripped.startswith("#")
        at_col0 = len(line) > 0 and not line[0].isspace()

        # If we are currently buffering a compound statement at depth 0 outside strings,
        # and a new non-empty, non-comment column-0 line arrives that is NOT a continuation
        # clause (`elif`/`else`/`except`/`finally`/`case`), the buffered compound statement
        # is provably complete!
        if (
            self._stmt_lines
            and self._stmt_is_compound
            and self._paren_depth == 0
            and self._in_string is None
            and not self._prev_line_continued()
            and not is_blank_or_comment
            and at_col0
            and not _COMPOUND_CONT_RE.match(stripped)
        ):
            prev_src = "".join(self._stmt_lines)
            if self._can_parse_exec(prev_src):
                ready.extend(self._compile_and_emit(prev_src, is_final=False))
                self._stmt_lines.clear()
                self._stmt_is_compound = False

        # Ignore leading blank/comment lines when no statement is open
        if not self._stmt_lines and is_blank_or_comment and self._in_string is None:
            return ready

        # If starting a new statement, check whether it's a compound statement header
        if not self._stmt_lines:
            self._stmt_is_compound = bool(_COMPOUND_START_RE.match(stripped))

        self._stmt_lines.append(line)
        self._update_lexical_state(line)

        # If we have a complete simple (non-compound) statement at depth 0, emit immediately!
        if (
            not self._stmt_is_compound
            and self._paren_depth == 0
            and self._in_string is None
            and not self._line_ends_with_continuation(line)
        ):
            candidate = "".join(self._stmt_lines)
            if self._can_parse_exec(candidate):
                ready.extend(self._compile_and_emit(candidate, is_final=False))
                self._stmt_lines.clear()
                self._stmt_is_compound = False

        return ready

    def _prev_line_continued(self) -> bool:
        if not self._stmt_lines:
            return False
        return self._line_ends_with_continuation(self._stmt_lines[-1])

    @staticmethod
    def _line_ends_with_continuation(line: str) -> bool:
        s = line.rstrip("\r\n")
        return s.endswith("\\")

    def _update_lexical_state(self, line: str) -> None:
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if self._in_string is not None:
                quote = self._in_string
                if ch == "\\":
                    i += 2
                    continue
                if len(quote) == 3:
                    if line[i : i + 3] == quote:
                        self._in_string = None
                        i += 3
                        continue
                else:
                    if ch == quote:
                        self._in_string = None
                        i += 1
                        continue
                    if ch == "\n":
                        # Single-quoted string cannot span unescaped newline
                        self._in_string = None
                i += 1
                continue

            # Outside string
            if ch == "#":
                break  # Rest of line is a comment
            if ch in ("'", '"'):
                if line[i : i + 3] in ("'''", '"""'):
                    self._in_string = line[i : i + 3]
                    i += 3
                else:
                    self._in_string = ch
                    i += 1
                continue
            if ch in "([{":
                self._paren_depth += 1
            elif ch in ")]}":
                self._paren_depth = max(0, self._paren_depth - 1)
            i += 1

    @staticmethod
    def _can_parse_exec(src: str) -> bool:
        try:
            tree = ast.parse(src, "<stream>", "exec")
            return len(tree.body) > 0
        except SyntaxError:
            return False

    def _compile_and_emit(self, src: str, *, is_final: bool) -> List[StreamedStatement]:
        if not src.strip():
            return []
        tree = ast.parse(src, "<stream>", "exec")
        if not tree.body:
            return []
        now = mono_now(self._clock)
        out: List[StreamedStatement] = []
        # Usually `tree.body` has 1 top-level stmt; if semicolons put multiple on one line,
        # keep the original source intact as a single unit unless splitting is needed.
        if len(tree.body) == 1:
            stmt = tree.body[0]
            tier, has_m, has_p, calls, intents = analyze_statement_ast(stmt, now=now)
            self._stmt_index += 1
            out.append(
                StreamedStatement(
                    index=self._stmt_index,
                    code=src,
                    ast_kind=type(stmt).__name__,
                    safety_tier=tier,
                    emitted_mono=now,
                    is_final=is_final,
                    has_motion=has_m,
                    has_perception=has_p,
                    suppress_expr_repr=(not is_final),
                    robot_calls=calls,
                    perception_intents=intents,
                )
            )
        else:
            # Multiple semicolon-separated statements on one line: analyze aggregate worst-case tier
            rank = {"async_cruise": 0, "sync_settle_barrier": 1, "commit_lock": 2}
            worst_tier: SafetyTier = "async_cruise"
            any_m = False
            any_p = False
            all_calls: List[str] = []
            all_intents: List[SpeculativePerceptionIntent] = []
            for stmt in tree.body:
                t, m, p, cs, ints = analyze_statement_ast(stmt, now=now)
                if rank[t] > rank[worst_tier]:
                    worst_tier = t
                any_m = any_m or m
                any_p = any_p or p
                all_calls.extend(cs)
                all_intents.extend(ints)
            self._stmt_index += 1
            out.append(
                StreamedStatement(
                    index=self._stmt_index,
                    code=src,
                    ast_kind=type(tree.body[-1]).__name__,
                    safety_tier=worst_tier,
                    emitted_mono=now,
                    is_final=is_final,
                    has_motion=any_m,
                    has_perception=any_p,
                    suppress_expr_repr=(not is_final),
                    robot_calls=tuple(all_calls),
                    perception_intents=tuple(all_intents),
                )
            )
        return out


def validate_k2_draft_ast(code: str) -> Tuple[bool, str]:
    """<0.5ms static AST sanity pre-check for speculative K=2 drafts (clean-room).

    Catches deterministic syntax errors, non-finite numeric literals (`nan`/`inf`),
    and hallucinated `.ok` access on `robot.measure(...)` variables (`Thing` has `.found`,
    not `.ok`) BEFORE committing a speculative draft to the live REPL.
    """
    src = str(code or "").strip()
    if not src:
        return False, "empty_k2_draft"
    try:
        tree = ast.parse(src, "<k2_draft>", "exec")
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    thing_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            if node.value != node.value or abs(node.value) == float("inf"):
                return False, "non_finite_float_literal"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                s = node.args[0].value.strip().lower()
                if s in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
                    return False, f"non_finite_float_str:{s}"
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr == "measure":
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        thing_vars.add(tgt.id)
    if thing_vars:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "ok"
                and isinstance(node.value, ast.Name)
                and node.value.id in thing_vars
            ):
                return False, f"hallucinated_thing_ok:{node.value.id}.ok"
    return True, "ok"


_SAFE_ATTR_ALLOWLIST = frozenset({"center", "top", "xyz", "at", "center_xyz"})


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and (v == v) and abs(float(v)) != float("inf")


def _to_vec_tuple(v: Any) -> Optional[Tuple[float, ...]]:
    if isinstance(v, (tuple, list)) and 1 <= len(v) <= 6 and all(_is_finite_num(x) for x in v):
        return tuple(float(x) for x in v)
    return None


def _eval_safe_expr(node: Optional[ast.AST], env: Mapping[str, Any], *, depth: int = 0) -> Any:
    """Strictly side-effect-free pure-data AST evaluator (fail-closed -> returns None).

    Allows ONLY finite numbers/strings/bools, read-only `env` lookups, tuple/list/dict/np.array
    constructors, `(*xy, z)` starred unpacking, safe scalar/vector arithmetic (`+`, `-`, `*`, `/`),
    constant subscripting, and allowlisted pure-geometry attribute access (`.center`/`.top`/`.xyz`/`.at`).
    ANY arbitrary function call, unknown variable, or non-finite value returns `None`.
    """
    if node is None or depth > 12:
        return None
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, (bool, str)):
            return v
        if _is_finite_num(v):
            return float(v)
        return None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_safe_expr(node.operand, env, depth=depth + 1)
        if _is_finite_num(val):
            return -float(val) if isinstance(node.op, ast.USub) else float(val)
        vt = _to_vec_tuple(val)
        if vt is not None:
            return tuple(-x for x in vt) if isinstance(node.op, ast.USub) else vt
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        lv = _eval_safe_expr(node.left, env, depth=depth + 1)
        rv = _eval_safe_expr(node.right, env, depth=depth + 1)
        if lv is None or rv is None:
            return None
        if _is_finite_num(lv) and _is_finite_num(rv):
            a, b = float(lv), float(rv)
            if isinstance(node.op, ast.Add):
                out = a + b
            elif isinstance(node.op, ast.Sub):
                out = a - b
            elif isinstance(node.op, ast.Mult):
                out = a * b
            else:
                if abs(b) < 1e-12:
                    return None
                out = a / b
            return out if _is_finite_num(out) else None
        lvec, rvec = _to_vec_tuple(lv), _to_vec_tuple(rv)
        if lvec is not None and rvec is not None and len(lvec) == len(rvec):
            res: List[float] = []
            for a, b in zip(lvec, rvec):
                if isinstance(node.op, ast.Add):
                    c = a + b
                elif isinstance(node.op, ast.Sub):
                    c = a - b
                elif isinstance(node.op, ast.Mult):
                    c = a * b
                else:
                    if abs(b) < 1e-12:
                        return None
                    c = a / b
                if not _is_finite_num(c):
                    return None
                res.append(c)
            return tuple(res)
        if lvec is not None and _is_finite_num(rv) and isinstance(node.op, (ast.Mult, ast.Div, ast.Add, ast.Sub)):
            b = float(rv)
            if isinstance(node.op, ast.Div) and abs(b) < 1e-12:
                return None
            out_v = tuple(
                (a + b) if isinstance(node.op, ast.Add) else
                (a - b) if isinstance(node.op, ast.Sub) else
                (a * b) if isinstance(node.op, ast.Mult) else (a / b)
                for a in lvec
            )
            return out_v if all(_is_finite_num(x) for x in out_v) else None
        if _is_finite_num(lv) and rvec is not None and isinstance(node.op, (ast.Mult, ast.Add)):
            a = float(lv)
            out_v = tuple((a + b) if isinstance(node.op, ast.Add) else (a * b) for b in rvec)
            return out_v if all(_is_finite_num(x) for x in out_v) else None
        return None
    if isinstance(node, (ast.Tuple, ast.List)):
        items: List[Any] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                sv = _eval_safe_expr(elt.value, env, depth=depth + 1)
                if not isinstance(sv, (tuple, list)):
                    return None
                items.extend(sv)
            else:
                ev = _eval_safe_expr(elt, env, depth=depth + 1)
                if ev is None:
                    return None
                items.append(ev)
        return tuple(items)
    if isinstance(node, ast.Dict):
        out_d: Dict[str, Any] = {}
        for k_n, v_n in zip(node.keys, node.values):
            kv = _eval_safe_expr(k_n, env, depth=depth + 1)
            vv = _eval_safe_expr(v_n, env, depth=depth + 1)
            if not isinstance(kv, str) or vv is None:
                return None
            out_d[kv] = vv
        return out_d
    if isinstance(node, ast.Subscript):
        base = _eval_safe_expr(node.value, env, depth=depth + 1)
        if base is None:
            return None
        sl = node.slice
        if isinstance(sl, ast.Slice):
            lo = _eval_safe_expr(sl.lower, env, depth=depth + 1) if sl.lower is not None else None
            hi = _eval_safe_expr(sl.upper, env, depth=depth + 1) if sl.upper is not None else None
            st = _eval_safe_expr(sl.step, env, depth=depth + 1) if sl.step is not None else None
            if (sl.lower is not None and not _is_finite_num(lo)) or (sl.upper is not None and not _is_finite_num(hi)) or (sl.step is not None and not _is_finite_num(st)):
                return None
            if isinstance(base, (tuple, list)):
                return tuple(base[slice(int(lo) if lo is not None else None, int(hi) if hi is not None else None, int(st) if st is not None else None)])
            return None
        idx = _eval_safe_expr(sl, env, depth=depth + 1)
        if isinstance(base, (tuple, list)) and _is_finite_num(idx):
            i = int(idx)
            if -len(base) <= i < len(base):
                return base[i]
            return None
        if isinstance(base, Mapping) and isinstance(idx, str):
            return base.get(idx)
        return None
    if isinstance(node, ast.Attribute):
        if node.attr not in _SAFE_ATTR_ALLOWLIST:
            return None
        base = _eval_safe_expr(node.value, env, depth=depth + 1)
        if isinstance(base, Mapping):
            val = base.get(node.attr)
            if val is None and node.attr in ("center", "xyz", "at"):
                val = base.get("center_xyz") or base.get("center") or base.get("xyz")
            return val
        return None
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("tuple", "list") and len(node.args) == 1 and not node.keywords:
            v = _eval_safe_expr(node.args[0], env, depth=depth + 1)
            return tuple(v) if isinstance(v, (tuple, list)) else None
        if isinstance(fn, ast.Name) and fn.id == "dict" and not node.args:
            out_d2: Dict[str, Any] = {}
            for kw in node.keywords:
                if not kw.arg:
                    return None
                vv = _eval_safe_expr(kw.value, env, depth=depth + 1)
                if vv is not None:
                    out_d2[kw.arg] = vv
            return out_d2
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr in ("array", "asarray")
            and isinstance(fn.value, ast.Name)
            and fn.value.id in ("np", "numpy")
            and len(node.args) >= 1
        ):
            v = _eval_safe_expr(node.args[0], env, depth=depth + 1)
            return tuple(v) if isinstance(v, (tuple, list)) else None
        return None
    return None


def _eval_numeric_vec3(
    node: Optional[ast.AST], env: Optional[Mapping[str, Any]] = None
) -> Optional[Tuple[float, float, float]]:
    val = _eval_safe_expr(node, env or {})
    if isinstance(val, (tuple, list)) and len(val) >= 3 and all(_is_finite_num(x) for x in val[:3]):
        return (float(val[0]), float(val[1]), float(val[2]))
    return None


def _bind_safe_target(target: ast.AST, value: Any, env: Dict[str, Any]) -> None:
    if isinstance(target, ast.Name):
        if value is None:
            env.pop(target.id, None)
        else:
            env[target.id] = value
    elif isinstance(target, (ast.Tuple, ast.List)):
        if isinstance(value, (tuple, list)) and len(value) == len(target.elts):
            for t_elt, v_elt in zip(target.elts, value):
                _bind_safe_target(t_elt, v_elt, env)
        else:
            for t_elt in target.elts:
                if isinstance(t_elt, ast.Name):
                    env.pop(t_elt.id, None)


def _apply_safe_assignments_from_stmts(
    stmts: Sequence[ast.stmt],
    env: Dict[str, Any],
    *,
    measured_targets: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> None:
    for st in stmts:
        if isinstance(st, ast.Assign):
            val: Any = None
            # Map `t = robot.measure("query")` to live pure-RGB measured target dict if known
            if (
                measured_targets
                and isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Attribute)
                and st.value.func.attr in ("measure", "find")
                and st.value.args
                and isinstance(st.value.args[0], ast.Constant)
                and isinstance(st.value.args[0].value, str)
            ):
                q = st.value.args[0].value.strip().lower()
                for _aid, rec in measured_targets.items():
                    rq = str(rec.get("query") or "").strip().lower()
                    if rq == q:
                        cxyz = rec.get("center_xyz") or rec.get("center")
                        if isinstance(cxyz, (list, tuple)) and len(cxyz) >= 3:
                            ct = (float(cxyz[0]), float(cxyz[1]), float(cxyz[2]))
                            txyz = rec.get("top_xyz") or rec.get("top")
                            tt = (
                                (float(txyz[0]), float(txyz[1]), float(txyz[2]))
                                if isinstance(txyz, (list, tuple)) and len(txyz) >= 3
                                else ct
                            )
                            val = {"center": ct, "center_xyz": ct, "top": tt, "xyz": ct}
                            break
            if val is None:
                val = _eval_safe_expr(st.value, env)
            for tgt in st.targets:
                _bind_safe_target(tgt, val, env)
        elif isinstance(st, ast.AnnAssign) and st.value is not None:
            val = _eval_safe_expr(st.value, env)
            _bind_safe_target(st.target, val, env)


class PureVarSnapshotTracker:
    """Single-episode read-only pure-data variable snapshot tracker for K=2 dry-run resolution.

    Tracks ONLY pure scalar/vector/dict/measured-target assignments from executed cells via AST
    (zero `eval`/`exec`, zero subprocess IPC, strictly reset at episode start).
    """

    def __init__(self) -> None:
        self._env: Dict[str, Any] = {}

    def reset(self) -> None:
        self._env.clear()

    def snapshot(self) -> Dict[str, Any]:
        return dict(self._env)

    def update_from_code(
        self,
        code: str,
        *,
        measured_targets: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        src = str(code or "").strip()
        if not src:
            return
        try:
            tree = ast.parse(src, "<var_snap>", "exec")
        except SyntaxError:
            return
        _apply_safe_assignments_from_stmts(tree.body, self._env, measured_targets=measured_targets)


def _extract_dict_kw_spec(node: Optional[ast.AST], env: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    e = env or {}
    out: Dict[str, Any] = {}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        for kw in node.keywords:
            if not kw.arg:
                continue
            if kw.arg in ("xyz", "by"):
                vec = _eval_numeric_vec3(kw.value, e)
                if vec is not None:
                    out[kw.arg] = vec
            elif kw.arg in ("contact", "gentle", "dry_run") and isinstance(kw.value, ast.Constant):
                out[kw.arg] = bool(kw.value.value)
    elif isinstance(node, ast.Dict):
        for k_node, v_node in zip(node.keys, node.values):
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                k = k_node.value
                if k in ("xyz", "by"):
                    vec = _eval_numeric_vec3(v_node, e)
                    if vec is not None:
                        out[k] = vec
                elif k in ("contact", "gentle", "dry_run") and isinstance(v_node, ast.Constant):
                    out[k] = bool(v_node.value)
    else:
        val = _eval_safe_expr(node, e)
        if isinstance(val, Mapping):
            for k in ("xyz", "by"):
                vt = _to_vec_tuple(val.get(k))
                if vt is not None and len(vt) >= 3:
                    out[k] = (vt[0], vt[1], vt[2])
            for k in ("contact", "gentle", "dry_run"):
                if isinstance(val.get(k), bool):
                    out[k] = bool(val[k])
    return out


def _invalidate_target_names(tgt: ast.AST, env: Dict[str, Any]) -> None:
    """Remove assigned/mutated variable name(s) from `env` (handles subscripts like `p[0] = 0.9`)."""
    if isinstance(tgt, ast.Name):
        env.pop(tgt.id, None)
    elif isinstance(tgt, (ast.Subscript, ast.Attribute)):
        _invalidate_target_names(tgt.value, env)
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        for elt in tgt.elts:
            _invalidate_target_names(elt, env)


def _stmt_contains_non_dry_motion(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
            continue
        op = sub.func.attr.strip().lower()
        if op in ("goto", "both", "arc"):
            if op == "goto":
                kw_map = {kw.arg: kw.value for kw in sub.keywords if kw.arg}
                dry_node = kw_map.get("dry_run")
                if isinstance(dry_node, ast.Constant) and bool(dry_node.value):
                    continue
            return True
    return False


def extract_cell_motion_ops(
    code: str,
    *,
    env_snapshot: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Extract statically verifiable `goto` / `both` motion ops for System-0 `dry_run_cell`.

    Wave-9 Codex #2 fix: walks top-level statements SEQUENTIALLY in execution order so reassigned
    variables (e.g. `p = (0.9, 0, 0.2); robot.goto(p); p = (0.4, 0, 0.2); robot.goto(p)`) are
    resolved at the exact point of each call! Fails closed (`return []`) if any non-`dry_run`
    motion call is inside control flow or cannot be statically resolved, or if an unresolvable
    reassignment shadows a variable used later.
    """
    src = str(code or "").strip()
    if not src:
        return []
    try:
        tree = ast.parse(src, "<k2_ops>", "exec")
    except SyntaxError:
        return []

    local_env: Dict[str, Any] = dict(env_snapshot) if env_snapshot else {}
    ops: List[Dict[str, Any]] = []

    for stmt in tree.body:
        # Control-flow / function / loop blocks: fail closed if they contain any motion call;
        # invalidate any variables assigned inside branches so subsequent calls can't read stale values.
        if isinstance(
            stmt,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            if _stmt_contains_non_dry_motion(stmt):
                return []
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        _invalidate_target_names(t, local_env)
                elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                    _invalidate_target_names(sub.target, local_env)
            continue

        # 1. Extract all motion calls in this statement using the CURRENT `local_env` BEFORE
        #    applying any assignment target binding from this statement.
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            op = node.func.attr.strip().lower()
            if op == "arc":
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                dry_node = kw_map.get("dry_run")
                if not (isinstance(dry_node, ast.Constant) and bool(dry_node.value)):
                    # Arc motion cannot be statically verified as linear goto -> fail closed
                    return []
                continue
            if op == "goto":
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                dry_node = kw_map.get("dry_run")
                if isinstance(dry_node, ast.Constant) and bool(dry_node.value):
                    continue
                arm: Optional[str] = None
                xyz_node = kw_map.get("xyz")
                by_node = kw_map.get("by")
                xyz = _eval_numeric_vec3(xyz_node, local_env) if xyz_node is not None else None
                by = _eval_numeric_vec3(by_node, local_env) if by_node is not None else None
                if len(node.args) >= 2:
                    a0 = _eval_safe_expr(node.args[0], local_env)
                    if isinstance(a0, str):
                        arm = a0.strip().lower()
                        if xyz_node is None:
                            xyz_node = node.args[1]
                            xyz = _eval_numeric_vec3(xyz_node, local_env)
                elif len(node.args) >= 1 and xyz_node is None:
                    xyz_node = node.args[0]
                    xyz = _eval_numeric_vec3(xyz_node, local_env)
                if arm is None and "arm" in kw_map:
                    a_kw = _eval_safe_expr(kw_map.get("arm"), local_env)
                    if isinstance(a_kw, str):
                        arm = a_kw.strip().lower()
                # Wave-9e Codex #3 P0-1: fail closed if an explicit `xyz` or `by` arg is unresolvable!
                if (xyz_node is not None and xyz is None) or (by_node is not None and by is None):
                    return []
                if xyz is None and by is None:
                    # Fail closed if ANY non-dry_run goto in the cell cannot be statically resolved!
                    return []
                entry: Dict[str, Any] = {
                    "op_kind": "goto",
                    "contact": bool(isinstance(kw_map.get("contact"), ast.Constant) and kw_map["contact"].value),
                    "gentle": bool(isinstance(kw_map.get("gentle"), ast.Constant) and kw_map["gentle"].value),
                }
                if arm in ("left", "right", "single"):
                    entry["arm"] = arm
                if xyz is not None:
                    entry["xyz"] = xyz
                if by is not None:
                    entry["by"] = by
                ops.append(entry)
            elif op == "both":
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                arm_nodes: Dict[str, Optional[ast.AST]] = {
                    "left": kw_map.get("left") if "left" in kw_map else (node.args[0] if len(node.args) >= 1 else None),
                    "right": kw_map.get("right") if "right" in kw_map else (node.args[1] if len(node.args) >= 2 else None),
                }
                resolved_any = False
                for arm_k in ("left", "right"):
                    arm_node = arm_nodes.get(arm_k)
                    if arm_node is None or (isinstance(arm_node, ast.Constant) and arm_node.value is None):
                        continue
                    spec = _extract_dict_kw_spec(arm_node, local_env)
                    if bool(spec.get("dry_run", False)):
                        continue
                    if "xyz" not in spec and "by" not in spec:
                        # Unresolvable arm spec in `both(...)` -> fail closed!
                        return []
                    entry = {
                        "op_kind": "goto",
                        "arm": arm_k,
                        "contact": bool(spec.get("contact", False)),
                        "gentle": bool(spec.get("gentle", False)),
                    }
                    if "xyz" in spec:
                        entry["xyz"] = spec["xyz"]
                    if "by" in spec:
                        entry["by"] = spec["by"]
                    ops.append(entry)
                    resolved_any = True
                if not resolved_any:
                    return []

        # 2. Update `local_env` sequentially after this statement (Wave-11 Codex #5 P0-1:
        #    any subscript/attribute mutation like `q[0] = 0.9` or mutating container method
        #    clears `local_env` so aliased mutable coordinates fail closed!).
        has_mutating_op = False
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, (ast.Subscript, ast.Attribute)):
                    has_mutating_op = True
                    break
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            if isinstance(stmt.target, (ast.Subscript, ast.Attribute)):
                has_mutating_op = True
        elif isinstance(stmt, ast.Delete):
            has_mutating_op = True
        if not has_mutating_op:
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr
                    in ("append", "extend", "insert", "pop", "remove", "clear", "reverse", "sort", "update", "setdefault")
                ):
                    has_mutating_op = True
                    break
        if has_mutating_op:
            local_env.clear()
        elif isinstance(stmt, ast.Assign):
            val = _eval_safe_expr(stmt.value, local_env)
            for tgt in stmt.targets:
                if val is None or isinstance(tgt, (ast.Subscript, ast.Attribute)):
                    _invalidate_target_names(tgt, local_env)
                else:
                    _bind_safe_target(tgt, val, local_env)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None and not isinstance(stmt.target, (ast.Subscript, ast.Attribute)):
                val = _eval_safe_expr(stmt.value, local_env)
                if val is None:
                    _invalidate_target_names(stmt.target, local_env)
                else:
                    _bind_safe_target(stmt.target, val, local_env)
            else:
                _invalidate_target_names(stmt.target, local_env)
        elif isinstance(stmt, ast.AugAssign):
            _invalidate_target_names(stmt.target, local_env)

    return ops


