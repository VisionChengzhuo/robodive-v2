"""L0 0-Token Offline Stream Trace Recorder & Timing-Faithful Replay Mock Streamer.

Supports recording real baseline Astra SSE streams (strictly zero credentials / auth
headers / private tokens) and replaying the exact chunk sequence and relative timing
at **0 Astra Tokens** into `StreamingGatewayAdapter` to debug:
- Incremental JSON + Python AST statement splitting,
- Mid-stream speculative SAM 3 perception prefetch,
- `K=2` rolling double-buffering & dry_run rewrite,
- `commit_lock` / `sync_settle_barrier` & dynamic mid-motion preemption.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .contracts import mono_now


@dataclass(frozen=True)
class RecordedSSEChunk:
    """One recorded SSE `data:` payload with monotonic relative timestamp from turn start."""

    dt_s: float
    data: str


@dataclass(frozen=True)
class RecordedStreamTurn:
    """One complete recorded LLM turn (sanitized: zero credentials or auth headers)."""

    turn_index: int
    model: str
    reasoning_effort: str
    chunks: Tuple[RecordedSSEChunk, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        payload = {
            "turn_index": int(self.turn_index),
            "model": str(self.model),
            "reasoning_effort": str(self.reasoning_effort),
            "chunks": [{"dt_s": round(float(c.dt_s), 6), "data": c.data} for c in self.chunks],
            "meta": dict(self.meta),
        }
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_json_line(cls, line: str) -> "RecordedStreamTurn":
        obj = json.loads(line)
        chunks = tuple(
            RecordedSSEChunk(dt_s=float(c["dt_s"]), data=str(c["data"]))
            for c in (obj.get("chunks") or [])
        )
        return cls(
            turn_index=int(obj.get("turn_index", 0)),
            model=str(obj.get("model") or ""),
            reasoning_effort=str(obj.get("reasoning_effort") or ""),
            chunks=chunks,
            meta=dict(obj.get("meta") or {}),
        )


class StreamTraceRecorder:
    """Wraps a live SSE `stream_factory` and records sanitized turn traces to JSONL."""

    def __init__(
        self,
        trace_path: Path,
        *,
        model: str = "gpt-6.2-astra",
        reasoning_effort: str = "xhigh",
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.trace_path = Path(trace_path)
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self._clock = clock
        self._turn_index: int = 0
        self.recorded_turns: List[RecordedStreamTurn] = []

    def wrap_stream_factory(
        self,
        inner_factory: Callable[[Dict[str, Any]], Iterable[str]],
    ) -> Callable[[Dict[str, Any]], Iterable[str]]:
        """Return a drop-in `stream_factory` that tees chunks cleanly to `self.trace_path`."""

        def _wrapped(body: Dict[str, Any]) -> Iterator[str]:
            t0 = mono_now(self._clock)
            self._turn_index += 1
            turn_idx = self._turn_index
            buf: List[RecordedSSEChunk] = []
            try:
                for payload in inner_factory(body):
                    dt = max(0.0, mono_now(self._clock) - t0)
                    buf.append(RecordedSSEChunk(dt_s=dt, data=str(payload)))
                    yield payload
            finally:
                turn = RecordedStreamTurn(
                    turn_index=turn_idx,
                    model=str(body.get("model") or self.model),
                    reasoning_effort=str(body.get("reasoning_effort") or self.reasoning_effort),
                    chunks=tuple(buf),
                    meta={"message_count": len(body.get("messages") or [])},
                )
                self.recorded_turns.append(turn)
                self._append_turn(turn)

        return _wrapped

    def _append_turn(self, turn: RecordedStreamTurn) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(turn.to_json_line() + "\n")


class ReplayMockStreamer:
    """0-Token timing-faithful SSE replay streamer for `StreamingGatewayAdapter(stream_factory=...)`.

    Replays recorded JSONL turns at `speed_factor` (`1.0` = real recorded chunk cadence,
    `0.0` = zero-sleep instant replay for fast CPU unit tests) without spending any API tokens.
    """

    def __init__(
        self,
        turns: Sequence[RecordedStreamTurn],
        *,
        speed_factor: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        loop_on_exhaust: bool = False,
    ) -> None:
        self.turns: Tuple[RecordedStreamTurn, ...] = tuple(turns)
        self.speed_factor = max(0.0, float(speed_factor))
        self._sleep_fn = sleep_fn
        self._loop_on_exhaust = bool(loop_on_exhaust)
        self._cursor: int = 0
        self.requests_seen: List[Dict[str, Any]] = []
        self.total_replayed_chunks: int = 0

    @classmethod
    def from_jsonl(
        cls,
        trace_path: Path,
        *,
        speed_factor: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        loop_on_exhaust: bool = False,
    ) -> "ReplayMockStreamer":
        lines = [
            ln.strip()
            for ln in Path(trace_path).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        turns = [RecordedStreamTurn.from_json_line(ln) for ln in lines]
        return cls(turns, speed_factor=speed_factor, sleep_fn=sleep_fn, loop_on_exhaust=loop_on_exhaust)

    def reset(self) -> None:
        self._cursor = 0
        self.requests_seen.clear()
        self.total_replayed_chunks = 0

    def __call__(self, body: Dict[str, Any]) -> Iterator[str]:
        """Drop-in `stream_factory` compatible with `StreamingGatewayAdapter`."""
        self.requests_seen.append(
            {
                "turn": self._cursor + 1,
                "message_count": len(body.get("messages") or []),
                "tool_count": len(body.get("tools") or []),
            }
        )
        if not self.turns:
            yield "[DONE]"
            return
        if self._cursor >= len(self.turns):
            if self._loop_on_exhaust:
                self._cursor = 0
            else:
                yield "[DONE]"
                return
        turn = self.turns[self._cursor]
        self._cursor += 1

        prev_dt = 0.0
        for chunk in turn.chunks:
            delta_s = max(0.0, chunk.dt_s - prev_dt)
            prev_dt = chunk.dt_s
            if self.speed_factor > 0.0 and delta_s > 0.0:
                self._sleep_fn(delta_s / self.speed_factor)
            self.total_replayed_chunks += 1
            yield chunk.data
