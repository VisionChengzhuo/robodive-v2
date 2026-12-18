"""Cancellable SSE Streaming Gateway Adapter for HexaShell (`Chat Completions` + `Responses`).

Wraps upstream `hexashell.runtime.llm.Gateway` WITHOUT modifying upstream files:
- Invokes `on_tool_arg_delta(call_index, tool_name, arg_delta, mono_ts)` in real time as
  SSE chunks stream in, feeding `IncrementalJsonCodeExtractor` + `IncrementalASTStreamSplitter`.
- Supports sub-ms cancellation with two modes:
  - `"logical_drain"` (default, per `hexashell/runtime/llm.py:238`): detaches the caller in
    `<1 ms` while a background daemon thread drains the remaining SSE stream cleanly so
    OpenAI-compatible gateways never log a premature socket close as an error.
  - `"hard_close"`: immediately closes the HTTP stream on cancel.
- Strictly enforces `DuplexConfig.validate_compliance(...)` so `GPT-6.2-Astra xhigh` is
  never silently downgraded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from .contracts import DuplexConfig, mono_now
from .effort_router import clamp_effort_downward

ToolDeltaCallback = Callable[[int, str, str, float], None]
StreamChunkFactory = Callable[[Dict[str, Any]], Iterable[str]]


@dataclass
class StreamingReply:
    """Reply shape compatible with `hexashell.runtime.llm.Reply` plus streaming telemetry."""

    text: str
    calls: List[Dict[str, Any]]
    finish_reason: Optional[str]
    usage: Dict[str, int]
    reasoning: Optional[str] = None
    attempts: int = 1
    seconds: float = 0.0
    raw_message: Dict[str, Any] = field(default_factory=dict)
    ttft_s: Optional[float] = None
    first_tool_delta_s: Optional[float] = None
    cancelled: bool = False
    cancel_latency_ms: float = 0.0
    chunks_received: int = 0
    reasoning_effort: Optional[str] = None
    completed: bool = True
    incomplete_reason: Optional[str] = None


def _read_usage(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    u = usage or {}
    p_det = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    c_det = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    return {
        "prompt": int(u.get("prompt_tokens") or u.get("input_tokens") or 0),
        "completion": int(u.get("completion_tokens") or u.get("output_tokens") or 0),
        "cached": int(p_det.get("cached_tokens") or 0),
        "reasoning": int(c_det.get("reasoning_tokens") or 0),
    }


def _iter_sse_data_lines(byte_chunks: Iterable[bytes]) -> Iterator[str]:
    """Decode raw HTTP byte chunks into SSE `data:` payloads."""
    rest = b""
    data_lines: List[str] = []
    first_line = True
    for chunk in byte_chunks:
        rest += chunk
        *lines, rest = rest.split(b"\n")
        for raw_line in lines:
            line = raw_line.removesuffix(b"\r").decode("utf-8", "replace")
            if first_line:
                line = line.removeprefix("\ufeff")
                first_line = False
            if not line:
                if data_lines:
                    yield "\n".join(data_lines)
                    data_lines = []
                continue
            name, _, val = line.partition(":")
            if name == "data":
                data_lines.append(val[1:] if val.startswith(" ") else val)
    if rest:
        line = rest.removesuffix(b"\r").decode("utf-8", "replace")
        if line:
            name, _, val = line.partition(":")
            if name == "data":
                data_lines.append(val[1:] if val.startswith(" ") else val)
    if data_lines:
        yield "\n".join(data_lines)


class _StreamAssembler:
    """Reassembles OpenAI Chat Completions OR Responses SSE events while emitting live tool deltas."""

    def __init__(
        self,
        *,
        t0: float,
        on_tool_arg_delta: Optional[ToolDeltaCallback] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._t0 = t0
        self._on_tool_arg_delta = on_tool_arg_delta
        self._clock = clock
        self.text_parts: List[str] = []
        self.reasoning_parts: List[str] = []
        self.calls: Dict[int, Dict[str, Any]] = {}
        self._responses_item_to_idx: Dict[str, int] = {}
        self.raw_output_items: List[Dict[str, Any]] = []
        self.finish_reason: Optional[str] = None
        self.usage: Dict[str, int] = _read_usage(None)
        self.ttft_s: Optional[float] = None
        self.first_tool_delta_s: Optional[float] = None
        self.chunks_received: int = 0
        self.error: Optional[str] = None
        self.terminal_seen: bool = False
        self.incomplete_reason: Optional[str] = None

    def add_sse_payload(self, data: str) -> bool:
        """Process one SSE `data:` JSON payload. Returns True if stream reached `[DONE]`."""
        if data == "[DONE]":
            self.terminal_seen = True
            return True
        now = mono_now(self._clock)
        self.chunks_received += 1
        if self.ttft_s is None:
            self.ttft_s = max(0.0, now - self._t0)

        try:
            chunk = json.loads(data)
        except ValueError:
            self.error = f"unreadable SSE payload: {data[:200]}"
            return False
        if not isinstance(chunk, dict):
            self.error = f"non-object SSE payload: {data[:200]}"
            return False
        if chunk.get("error"):
            self.error = json.dumps(chunk["error"])[:400]
            return True

        # Handle OpenAI Responses API SSE format
        ev_type = chunk.get("type")
        if isinstance(ev_type, str) and ev_type.startswith("response."):
            return self._handle_responses_event(ev_type, chunk, now)

        # Standard OpenAI Chat Completions SSE format
        if chunk.get("usage"):
            self.usage = _read_usage(chunk["usage"])
        for choice in chunk.get("choices") or []:
            if (choice.get("index") or 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                self.text_parts.append(delta["content"])
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(thought, str):
                self.reasoning_parts.append(thought)
            for tc in delta.get("tool_calls") or []:
                self._handle_chat_tool_delta(tc, now)
            if choice.get("finish_reason"):
                self.finish_reason = str(choice["finish_reason"])
                if self.finish_reason in ("length", "content_filter"):
                    self.incomplete_reason = f"finish_reason:{self.finish_reason}"
                    self.terminal_seen = False
                else:
                    self.terminal_seen = True
        return False

    def _handle_chat_tool_delta(self, piece: Dict[str, Any], now: float) -> None:
        idx = piece.get("index")
        if not isinstance(idx, int):
            seen = [i for i, c in self.calls.items() if c["id"] and c["id"] == piece.get("id")]
            idx = seen[0] if seen else (len(self.calls) if piece.get("id") or not self.calls else max(self.calls))
        call = self.calls.setdefault(
            idx,
            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if piece.get("id"):
            call["id"] = piece["id"]
        if piece.get("type"):
            call["type"] = piece["type"]
        fn = piece.get("function") or {}
        if fn.get("name") and not call["function"]["name"]:
            call["function"]["name"] = fn["name"]
        arg_delta = fn.get("arguments")
        if isinstance(arg_delta, str) and arg_delta:
            call["function"]["arguments"] += arg_delta
            if self.first_tool_delta_s is None:
                self.first_tool_delta_s = max(0.0, now - self._t0)
            if self._on_tool_arg_delta is not None:
                self._on_tool_arg_delta(idx, call["function"]["name"], arg_delta, now)

    def _handle_responses_event(self, ev_type: str, chunk: Dict[str, Any], now: float) -> bool:
        if ev_type == "response.output_text.delta":
            delta = chunk.get("delta")
            if isinstance(delta, str):
                self.text_parts.append(delta)
        elif ev_type in ("response.reasoning_summary_text.delta", "response.reasoning.delta"):
            delta = chunk.get("delta")
            if isinstance(delta, str):
                self.reasoning_parts.append(delta)
        elif ev_type == "response.output_item.added":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                item_id = str(item.get("id") or item.get("call_id") or len(self.calls))
                idx = self._responses_item_to_idx.setdefault(item_id, len(self.calls))
                self.calls.setdefault(
                    idx,
                    {
                        "id": item.get("call_id") or item_id,
                        "type": "function",
                        "function": {"name": str(item.get("name") or ""), "arguments": ""},
                    },
                )
        elif ev_type == "response.function_call_arguments.delta":
            item_id = str(chunk.get("item_id") or chunk.get("call_id") or "0")
            idx = self._responses_item_to_idx.setdefault(item_id, len(self.calls))
            call = self.calls.setdefault(
                idx,
                {
                    "id": chunk.get("call_id") or item_id,
                    "type": "function",
                    "function": {"name": str(chunk.get("name") or "python"), "arguments": ""},
                },
            )
            arg_delta = chunk.get("delta")
            if isinstance(arg_delta, str) and arg_delta:
                call["function"]["arguments"] += arg_delta
                if self.first_tool_delta_s is None:
                    self.first_tool_delta_s = max(0.0, now - self._t0)
                if self._on_tool_arg_delta is not None:
                    self._on_tool_arg_delta(idx, call["function"]["name"], arg_delta, now)
        elif ev_type == "response.function_call_arguments.done":
            item_id = str(chunk.get("item_id") or chunk.get("call_id") or "0")
            idx = self._responses_item_to_idx.setdefault(item_id, len(self.calls))
            call = self.calls.setdefault(
                idx,
                {
                    "id": chunk.get("call_id") or item_id,
                    "type": "function",
                    "function": {"name": str(chunk.get("name") or "python"), "arguments": ""},
                },
            )
            full_args = chunk.get("arguments")
            if isinstance(full_args, str) and full_args:
                if call["function"]["arguments"] and call["function"]["arguments"] != full_args:
                    # Wave-11 Codex #5 P0-A: final arguments contradicted streamed deltas -> mark incomplete!
                    self.incomplete_reason = "contradicted_final_arguments"
                    self.terminal_seen = False
                    call["function"]["arguments"] = full_args
                elif not call["function"]["arguments"]:
                    call["function"]["arguments"] = full_args
                    if self.first_tool_delta_s is None:
                        self.first_tool_delta_s = max(0.0, now - self._t0)
                    if self._on_tool_arg_delta is not None:
                        self._on_tool_arg_delta(idx, call["function"]["name"], full_args, now)
        elif ev_type == "response.output_item.done":
            item = chunk.get("item") or {}
            if item.get("type") == "function_call":
                item_id = str(item.get("id") or item.get("call_id") or len(self.calls))
                idx = self._responses_item_to_idx.setdefault(item_id, len(self.calls))
                call = self.calls.setdefault(
                    idx,
                    {
                        "id": item.get("call_id") or item_id,
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if item.get("call_id"):
                    call["id"] = str(item["call_id"])
                if item.get("name"):
                    call["function"]["name"] = str(item["name"])
                full_args = item.get("arguments")
                if isinstance(full_args, str) and full_args:
                    if call["function"]["arguments"] and call["function"]["arguments"] != full_args:
                        # Wave-11 Codex #5 P0-A: final output_item arguments contradicted streamed deltas!
                        self.incomplete_reason = "contradicted_final_arguments"
                        self.terminal_seen = False
                        call["function"]["arguments"] = full_args
                    elif not call["function"]["arguments"]:
                        call["function"]["arguments"] = full_args
                        if self.first_tool_delta_s is None:
                            self.first_tool_delta_s = max(0.0, now - self._t0)
                        if self._on_tool_arg_delta is not None:
                            self._on_tool_arg_delta(idx, call["function"]["name"], full_args, now)
        elif ev_type == "response.failed":
            err_obj = chunk.get("error") or (chunk.get("response") or {}).get("error") or chunk
            self.error = json.dumps(err_obj, ensure_ascii=False)[:400]
            self.incomplete_reason = "response.failed"
            self.terminal_seen = False
            return True
        elif ev_type in ("response.completed", "response.incomplete"):
            resp = chunk.get("response") or {}
            if resp.get("usage"):
                self.usage = _read_usage(resp["usage"])
            raw_out = resp.get("output")
            if isinstance(raw_out, list):
                self.raw_output_items = [dict(x) for x in raw_out if isinstance(x, dict)]
            if ev_type == "response.incomplete":
                self.finish_reason = "length"
                self.incomplete_reason = "response.incomplete"
                self.terminal_seen = False
            else:
                self.finish_reason = "tool_calls" if self.calls else "stop"
                self.terminal_seen = True
            return True
        return False

    def build_reply(
        self,
        *,
        cancelled: bool = False,
        cancel_latency_ms: float = 0.0,
        reasoning_effort: Optional[str] = None,
        completed: Optional[bool] = None,
        incomplete_reason: Optional[str] = None,
    ) -> StreamingReply:
        now = mono_now(self._clock)
        ordered_calls = [self.calls[i] for i in sorted(self.calls)]
        text = "".join(self.text_parts)
        reasoning = "".join(self.reasoning_parts) or None
        raw_msg: Dict[str, Any] = {"role": "assistant", "content": text or None}
        if ordered_calls:
            raw_msg["tool_calls"] = ordered_calls
        if reasoning:
            raw_msg["reasoning_content"] = reasoning
        if self.raw_output_items:
            raw_msg["_responses_output"] = list(self.raw_output_items)
        eff_reason = incomplete_reason or self.incomplete_reason
        if cancelled:
            is_completed = False
            eff_reason = eff_reason or "cancelled"
        elif completed is not None:
            is_completed = bool(completed)
            if not is_completed and eff_reason is None:
                eff_reason = "incomplete"
        else:
            is_completed = (
                bool(self.terminal_seen)
                and (eff_reason is None)
                and (self.finish_reason not in ("length", "content_filter"))
            )
            if not is_completed and eff_reason is None:
                eff_reason = "unexpected_eof"
        return StreamingReply(
            text=text,
            calls=ordered_calls,
            finish_reason=self.finish_reason or ("cancelled" if cancelled else None),
            usage=self.usage,
            reasoning=reasoning,
            attempts=1,
            seconds=max(0.0, now - self._t0),
            raw_message=raw_msg,
            ttft_s=self.ttft_s,
            first_tool_delta_s=self.first_tool_delta_s,
            cancelled=cancelled,
            cancel_latency_ms=cancel_latency_ms,
            chunks_received=self.chunks_received,
            reasoning_effort=reasoning_effort,
            completed=is_completed,
            incomplete_reason=eff_reason if not is_completed else None,
        )


class StreamingGatewayAdapter:
    """Non-intrusive streaming wrapper over HexaShell `Gateway` or test `stream_factory`."""

    def __init__(
        self,
        gateway: Any = None,
        *,
        config: Optional[DuplexConfig] = None,
        stream_factory: Optional[StreamChunkFactory] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.gateway = gateway
        self.cfg = config or DuplexConfig()
        self._stream_factory = stream_factory
        self._clock = clock
        self._drain_threads: List[threading.Thread] = []

    def _check_compliance(self) -> None:
        if self.gateway is None:
            return
        if not hasattr(self.gateway, "model"):
            # Offline ScriptGateway has no remote model/effort; settings already validated by runner
            return
        model = str(getattr(self.gateway, "model", "") or "")
        effort = getattr(self.gateway, "reasoning_effort", None)
        self.cfg.validate_compliance(active_model=model, active_effort=effort)

    def _resolve_effective_effort(self, override: Optional[str]) -> Optional[str]:
        base = getattr(self.gateway, "reasoning_effort", None) if self.gateway is not None else None
        ceiling = str(base or self.cfg.pinned_reasoning_effort or "high")
        if override is None:
            return str(base) if base else None
        # Strictly downward-only clamp: NEVER route above the pinned gateway ceiling.
        return clamp_effort_downward(override, ceiling=ceiling)

    @staticmethod
    def _apply_effort_to_body(body: Dict[str, Any], effort: Optional[str]) -> None:
        if not effort:
            return
        if isinstance(body.get("reasoning"), dict):
            r = dict(body["reasoning"])
            r["effort"] = effort
            body["reasoning"] = r
        elif isinstance(body.get("input"), list):
            body["reasoning"] = {"effort": effort}
        else:
            body["reasoning_effort"] = effort

    def ask_streaming(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        deadline: float,
        stop: Callable[[], bool] = lambda: False,
        tool_choice: str = "auto",
        on_tool_arg_delta: Optional[ToolDeltaCallback] = None,
        cancel_event: Optional[threading.Event] = None,
        reasoning_effort_override: Optional[str] = None,
    ) -> StreamingReply:
        """Stream one LLM turn with live tool-argument delta callbacks & sub-ms cancel."""
        self._check_compliance()
        eff_effort = self._resolve_effective_effort(reasoning_effort_override)
        t0 = mono_now(self._clock)
        assembler = _StreamAssembler(t0=t0, on_tool_arg_delta=on_tool_arg_delta, clock=self._clock)

        if self._stream_factory is not None:
            body: Dict[str, Any] = {"messages": messages, "tools": tools, "tool_choice": tool_choice, "stream": True}
            self._apply_effort_to_body(body, eff_effort)
            return self._consume_sse_iterable(
                self._stream_factory(body),
                assembler=assembler,
                cancel_event=cancel_event,
                stop=stop,
                deadline=deadline,
                reasoning_effort=eff_effort,
            )

        if self.gateway is None:
            raise RuntimeError("StreamingGatewayAdapter requires either `gateway` or `stream_factory`")

        # Non-streaming or ScriptGateway fallback: emit whole tool args cleanly as a single delta
        if not getattr(self.gateway, "stream", False) or not hasattr(self.gateway, "_http"):
            reply = self.gateway.ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
            now = mono_now(self._clock)
            if on_tool_arg_delta is not None:
                for idx, call in enumerate(reply.calls):
                    fn = call.get("function") or {}
                    args_str = fn.get("arguments") or ""
                    if isinstance(args_str, str) and args_str:
                        on_tool_arg_delta(idx, str(fn.get("name") or ""), args_str, now)
            is_comp = reply.finish_reason not in ("length", "content_filter", "cancelled")
            return StreamingReply(
                text=reply.text,
                calls=list(reply.calls),
                finish_reason=reply.finish_reason,
                usage=dict(reply.usage),
                reasoning=reply.reasoning,
                attempts=reply.attempts,
                seconds=reply.seconds,
                raw_message=dict(reply.raw_message),
                ttft_s=getattr(reply, "first_s", None) if getattr(reply, "first_s", None) is not None else reply.seconds,
                first_tool_delta_s=reply.seconds if reply.calls else None,
                reasoning_effort=eff_effort,
                completed=is_comp,
                incomplete_reason=(f"finish_reason:{reply.finish_reason}" if not is_comp else None),
            )

        body = self.gateway.body(messages, tools, tool_choice)
        body["stream"] = True
        self._apply_effort_to_body(body, eff_effort)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8", "replace")
        base_gw_eff = str(getattr(self.gateway, "reasoning_effort", "") or "").strip().lower()
        is_downshifted = bool(eff_effort and base_gw_eff and eff_effort != base_gw_eff)
        req_cap_s = 25.0 if is_downshifted else float(getattr(self.gateway, "request_timeout_s", 900.0))
        timeout_s = max(1.0, min(req_cap_s, deadline - mono_now(self._clock)))

        def _fallback_to_gateway_ask() -> StreamingReply:
            reply = self.gateway.ask(messages, tools, deadline=deadline, stop=stop, tool_choice=tool_choice)
            now = mono_now(self._clock)
            if on_tool_arg_delta is not None:
                for idx, call in enumerate(reply.calls):
                    fn = call.get("function") or {}
                    args_str = fn.get("arguments") or ""
                    if isinstance(args_str, str) and args_str:
                        on_tool_arg_delta(idx, str(fn.get("name") or ""), args_str, now)
            is_comp = reply.finish_reason not in ("length", "content_filter", "cancelled")
            return StreamingReply(
                text=reply.text,
                calls=list(reply.calls),
                finish_reason=reply.finish_reason,
                usage=dict(reply.usage),
                reasoning=reply.reasoning,
                attempts=reply.attempts,
                seconds=reply.seconds,
                raw_message=dict(reply.raw_message),
                ttft_s=getattr(reply, "first_s", None) if getattr(reply, "first_s", None) is not None else reply.seconds,
                first_tool_delta_s=reply.seconds if reply.calls else None,
                reasoning_effort=getattr(self.gateway, "reasoning_effort", eff_effort),
                completed=is_comp,
                incomplete_reason=(f"finish_reason:{reply.finish_reason}" if not is_comp else None),
            )

        gw_log = getattr(self.gateway, "log", None)
        if callable(gw_log):
            try:
                gw_log(
                    {
                        "kind": "request",
                        "attempt": 1,
                        "stream": True,
                        "direct_stream": True,
                        "model": str(getattr(self.gateway, "model", "") or ""),
                        "reasoning_effort": eff_effort,
                        "bytes": len(payload),
                    }
                )
            except Exception:
                pass
        try:
            ctx = self.gateway._http.stream("POST", self.gateway.url, content=payload, timeout=timeout_s)
            response = ctx.__enter__()
        except Exception as exc:
            if callable(gw_log):
                try:
                    gw_log(
                        {
                            "kind": "request_error",
                            "attempt": 1,
                            "direct_stream": True,
                            "status": 0,
                            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                        }
                    )
                except Exception:
                    pass
            # Connection/transport failure before any streamed delta -> delegate to Gateway.ask retries
            return _fallback_to_gateway_ask()

        bg_draining = False
        ctx_exited = False
        try:
            if response.status_code != 200 or "event-stream" not in response.headers.get("content-type", ""):
                err_txt = ""
                try:
                    raw_b = response.read()
                    err_txt = raw_b.decode("utf-8", "replace")[:800]
                except Exception:
                    pass
                ctx.__exit__(None, None, None)
                ctx_exited = True
                if callable(gw_log):
                    try:
                        gw_log(
                            {
                                "kind": "request_error",
                                "attempt": 1,
                                "direct_stream": True,
                                "status": int(response.status_code),
                                "error": err_txt[:300],
                            }
                        )
                    except Exception:
                        pass
                err_low = err_txt.lower()
                if (
                    response.status_code == 413
                    or "request_body_too_large" in err_low
                    or "请求体过大" in err_txt
                ):
                    # Wave-8c P0-5: raise typed 413 immediately instead of repeating the identical
                    # oversized payload via fallback_gateway!
                    from hexashell.runtime.llm import GatewayError

                    raise GatewayError(
                        f"the gateway refused the request: {response.status_code} {err_txt}",
                        "refused",
                    )
                if (
                    response.status_code == 400
                    and hasattr(self.gateway, "strip_corrupted_reasoning_from_error")
                ):
                    try:
                        self.gateway.strip_corrupted_reasoning_from_error(err_txt)
                    except Exception:
                        pass
                # Delegate non-stream / error retry handling verbatim to HexaShell's battle-tested Gateway.ask
                return _fallback_to_gateway_ask()

            sse_iter = _iter_sse_data_lines(response.iter_bytes())
            reached_done = False
            deadline_hit = False
            for data in sse_iter:
                if (cancel_event is not None and cancel_event.is_set()) or stop():
                    t_c0 = mono_now(self._clock)
                    if self.cfg.stream_cancel_mode == "logical_drain":
                        bg_draining = True
                        self._spawn_background_drain(ctx, sse_iter)
                    else:
                        ctx.__exit__(None, None, None)
                        ctx_exited = True
                    cancel_ms = max(0.0, (mono_now(self._clock) - t_c0) * 1000.0)
                    return assembler.build_reply(
                        cancelled=True,
                        cancel_latency_ms=cancel_ms,
                        reasoning_effort=eff_effort,
                    )
                # Wave-11 Codex #5 P0-A: check deadline BEFORE consuming chunk so late completion is rejected!
                if mono_now(self._clock) >= deadline:
                    deadline_hit = True
                    break
                done = assembler.add_sse_payload(data)
                if done:
                    reached_done = True
                    break
                if mono_now(self._clock) >= deadline:
                    deadline_hit = True
                    break
        except Exception as exc:
            from hexashell.runtime.llm import GatewayError

            if isinstance(exc, GatewayError):
                raise
            if assembler.first_tool_delta_s is None:
                if not ctx_exited and not bg_draining:
                    try:
                        ctx.__exit__(None, None, None)
                        ctx_exited = True
                    except Exception:
                        pass
                return _fallback_to_gateway_ask()
            from hexashell.runtime.llm import GatewayError

            raise GatewayError(f"stream interrupted: {type(exc).__name__}: {exc}", "failing") from exc
        finally:
            if not bg_draining and not ctx_exited:
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass

        if assembler.error and assembler.first_tool_delta_s is None:
            return _fallback_to_gateway_ask()
        if assembler.error:
            from hexashell.runtime.llm import GatewayError

            raise GatewayError(assembler.error, "failing")

        if deadline_hit and not reached_done:
            return assembler.build_reply(
                cancelled=False,
                reasoning_effort=eff_effort,
                completed=False,
                incomplete_reason="deadline_expired",
            )
        if not reached_done and not assembler.terminal_seen:
            return assembler.build_reply(
                cancelled=False,
                reasoning_effort=eff_effort,
                completed=False,
                incomplete_reason="unexpected_eof",
            )
        return assembler.build_reply(cancelled=False, reasoning_effort=eff_effort)

    def _consume_sse_iterable(
        self,
        sse_payloads: Iterable[str],
        *,
        assembler: _StreamAssembler,
        cancel_event: Optional[threading.Event],
        stop: Callable[[], bool],
        deadline: float,
        reasoning_effort: Optional[str] = None,
    ) -> StreamingReply:
        it = iter(sse_payloads)
        reached_done = False
        deadline_hit = False
        for data in it:
            if (cancel_event is not None and cancel_event.is_set()) or stop():
                t_c0 = mono_now(self._clock)
                if self.cfg.stream_cancel_mode == "logical_drain":
                    self._spawn_iterable_drain(it)
                cancel_ms = max(0.0, (mono_now(self._clock) - t_c0) * 1000.0)
                return assembler.build_reply(
                    cancelled=True,
                    cancel_latency_ms=cancel_ms,
                    reasoning_effort=reasoning_effort,
                )
            # Wave-11 Codex #5 P0-A: check deadline BEFORE consuming chunk so late completion is rejected!
            if mono_now(self._clock) >= deadline:
                deadline_hit = True
                break
            done = assembler.add_sse_payload(data)
            if done:
                reached_done = True
                break
            if mono_now(self._clock) >= deadline:
                deadline_hit = True
                break
        if deadline_hit and not reached_done:
            return assembler.build_reply(
                cancelled=False,
                reasoning_effort=reasoning_effort,
                completed=False,
                incomplete_reason="deadline_expired",
            )
        if not reached_done and not assembler.terminal_seen:
            return assembler.build_reply(
                cancelled=False,
                reasoning_effort=reasoning_effort,
                completed=False,
                incomplete_reason="unexpected_eof",
            )
        return assembler.build_reply(cancelled=False, reasoning_effort=reasoning_effort)

    def _spawn_background_drain(self, ctx: Any, sse_iter: Iterator[str]) -> None:
        """Drain cancelled SSE stream cleanly in a daemon thread so gateway does not count failure."""

        def _drain() -> None:
            t_lim = time.monotonic() + 15.0
            try:
                for _ in sse_iter:
                    if time.monotonic() > t_lim:
                        break
            except Exception:
                pass
            finally:
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass

        t = threading.Thread(target=_drain, name="robodive-sse-drain", daemon=True)
        t.start()
        self._drain_threads = [th for th in self._drain_threads if th.is_alive()]
        self._drain_threads.append(t)

    def _spawn_iterable_drain(self, it: Iterator[str]) -> None:
        def _drain() -> None:
            try:
                for _ in it:
                    pass
            except Exception:
                pass

        t = threading.Thread(target=_drain, name="robodive-iter-drain", daemon=True)
        t.start()
        self._drain_threads = [th for th in self._drain_threads if th.is_alive()]
        self._drain_threads.append(t)
