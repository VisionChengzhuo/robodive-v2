"""Single-Episode `Thing` Geometry Cache & Speculative SAM3 Prefetcher.

Hard compliance invariants:
- Strictly SINGLE-EPISODE memory: `reset()` clears every geometry record and prefetch entry.
  Zero cross-episode persistence, zero object-specific hardcoding.
- Automatic invalidation: any object entry is invalidated if new observations move `> 6 cm`,
  if a `PreemptSignal` arrives, or if the 4-Item Frame-Validity Gate flags a frozen frame.
- `prefetch_perception(PrefetchRequest)` & `consume_prefetched(query, min_frame_id)` align
  directly with `@duplex-core`'s streaming AST speculative prefetch contract (#8 / #12).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class CachedThingGeom:
    """Single-episode cached pure-RGB 3D geometry & height for a measured `Thing`."""

    thing_key: str
    thing_id: int
    label: str
    center_xyz: Tuple[float, float, float]
    size: Tuple[float, float, float]
    top_z: float
    bottom_z: float
    height_m: float
    yaw_deg: Optional[float]
    is_round: bool
    frame_id: int
    mono_ts: float
    uncertainty_m: float = 0.01
    views: Tuple[str, ...] = ()
    provenance: str = "pure_rgb_visual_hull"


class EpisodeThingCache:
    """Strictly single-episode Thing geometry/height cache (zero cross-episode memory!)."""

    def __init__(self, *, invalidation_move_m: float = 0.06) -> None:
        self.invalidation_move_m = float(invalidation_move_m)
        self._lock = threading.Lock()
        self._by_key: Dict[str, CachedThingGeom] = {}
        self._by_id: Dict[int, str] = {}
        self._episode_generation: int = 0

    def reset(self) -> None:
        """Wipe all cached geometry at episode start/end (enforces zero cross-episode memory)."""
        with self._lock:
            self._by_key.clear()
            self._by_id.clear()
            self._episode_generation += 1

    @staticmethod
    def _norm_key(label: str) -> str:
        return " ".join(str(label or "").strip().lower().split())

    def put(self, geom: CachedThingGeom) -> CachedThingGeom:
        """Insert or inverse-variance update a Thing's single-episode geometry record."""
        key = self._norm_key(geom.thing_key or geom.label)
        with self._lock:
            prev = self._by_key.get(key)
            if prev is not None:
                dist = math.dist(prev.center_xyz, geom.center_xyz)
                # One-time monocular (1-view) -> multi-view (>=2-view) calibration upgrade:
                # allow wider tolerance (XY <= 8cm, Z <= 10cm) for initial depth-guess correction
                # without treating the upgrade as a dynamic object teleport.
                if len(prev.views) < 2 and len(geom.views) >= 2:
                    dxy = math.hypot(prev.center_xyz[0] - geom.center_xyz[0], prev.center_xyz[1] - geom.center_xyz[1])
                    dz = abs(prev.center_xyz[2] - geom.center_xyz[2])
                    if dxy <= 0.08 and dz <= 0.10:
                        self._by_key[key] = geom
                        if geom.thing_id > 0:
                            self._by_id[geom.thing_id] = key
                        return geom
                # Invalidate & replace cleanly if object moved > 6cm (never smear stale pose!)
                if dist > self.invalidation_move_m:
                    self._by_key[key] = geom
                    if geom.thing_id > 0:
                        self._by_id[geom.thing_id] = key
                    return geom
                # Preserve multi-view height when newer observation is single-view with higher uncertainty
                if len(prev.views) >= 2 and len(geom.views) < 2 and prev.height_m > 0.002:
                    merged = CachedThingGeom(
                        thing_key=key,
                        thing_id=geom.thing_id or prev.thing_id,
                        label=geom.label or prev.label,
                        center_xyz=(geom.center_xyz[0], geom.center_xyz[1], round(geom.bottom_z + 0.5 * prev.height_m, 4)),
                        size=(geom.size[0], geom.size[1], prev.height_m),
                        top_z=round(geom.bottom_z + prev.height_m, 4),
                        bottom_z=geom.bottom_z,
                        height_m=prev.height_m,
                        yaw_deg=geom.yaw_deg if geom.yaw_deg is not None else prev.yaw_deg,
                        is_round=prev.is_round,
                        frame_id=geom.frame_id,
                        mono_ts=geom.mono_ts,
                        uncertainty_m=min(prev.uncertainty_m, geom.uncertainty_m),
                        views=geom.views,
                        provenance=geom.provenance,
                    )
                    self._by_key[key] = merged
                    if merged.thing_id > 0:
                        self._by_id[merged.thing_id] = key
                    return merged
            self._by_key[key] = geom
            if geom.thing_id > 0:
                self._by_id[geom.thing_id] = key
            return geom

    def get(self, label_or_id: str | int, *, min_frame_id: int = 0) -> Optional[CachedThingGeom]:
        with self._lock:
            if isinstance(label_or_id, int):
                k = self._by_id.get(label_or_id)
                rec = self._by_key.get(k) if k is not None else None
            else:
                rec = self._by_key.get(self._norm_key(label_or_id))
            if rec is None or rec.frame_id < int(min_frame_id):
                return None
            return rec

    def get_known_height(self, label_or_id: str | int) -> Optional[float]:
        """Return cached multi-view height within the current episode (for 1-view fallback)."""
        rec = self.get(label_or_id)
        if rec is None or rec.height_m <= 0.002:
            return None
        return rec.height_m

    def invalidate_key(self, label_or_id: str | int) -> bool:
        with self._lock:
            if isinstance(label_or_id, int):
                k = self._by_id.pop(label_or_id, None)
                return self._by_key.pop(k, None) is not None if k else False
            k = self._norm_key(label_or_id)
            rec = self._by_key.pop(k, None)
            if rec is not None and rec.thing_id > 0:
                self._by_id.pop(rec.thing_id, None)
            return rec is not None

    def invalidate_all_dynamic(self) -> int:
        """Invalidate all cached poses (e.g. on frozen frame or global viewpoint shift D07/D10)."""
        with self._lock:
            n = len(self._by_key)
            self._by_key.clear()
            self._by_id.clear()
            return n

    def snapshot_all(self) -> List[CachedThingGeom]:
        with self._lock:
            return list(self._by_key.values())


# ---------------------------------------------------------------------------
# Streaming AST Speculative Perception Prefetcher (`duplex <-> perception`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PrefetchRequest:
    """Speculative perception prefetch request emitted when streaming AST sees `find`/`measure`."""

    req_id: str
    query: str
    op_kind: str  # "find" | "measure"
    frame_id: int
    mono_ts: float
    cam: str = "head"


@dataclass
class PrefetchEntry:
    req_id: str
    query: str
    op_kind: str
    cam: str
    frame_id: int
    mono_ts: float
    future: Future[Any]
    invalidated: bool = False


_CAMERA_NAME_TOKENS = frozenset(
    {"head", "agentview", "agent", "agent_view", "front", "wrist", "left_wrist", "right_wrist", "eye_in_hand", "all", "auto"}
)


class SpeculativePerceptionPrefetcher:
    """Background SAM3 / perception prefetcher aligned with `@duplex-core` contract v0.2."""

    def __init__(
        self,
        worker_fn: Callable[[PrefetchRequest], Any],
        *,
        max_workers: int = 3,
        max_age_s: float = 12.0,
    ) -> None:
        self._worker_fn = worker_fn
        self._max_age_s = float(max_age_s)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="perc-prefetch")
        self._lock = threading.Lock()
        self._entries: Dict[Tuple[str, str, str], PrefetchEntry] = {}
        self._min_valid_frame_id: int = 0
        self._stats = {
            "submitted": 0,
            "hits": 0,
            "misses": 0,
            "invalidated": 0,
            "rejected_cam_query": 0,
            "rejected_stale_frame": 0,
        }

    def reset(self) -> None:
        with self._lock:
            for e in self._entries.values():
                e.invalidated = True
                e.future.cancel()
            self._entries.clear()
            self._min_valid_frame_id = 0

    def close(self) -> None:
        self.reset()
        self._pool.shutdown(wait=False)

    @staticmethod
    def _key(op_kind: str, cam: str, query: str) -> Tuple[str, str, str]:
        return (str(op_kind).strip().lower(), str(cam).strip().lower(), " ".join(str(query).strip().lower().split()))

    def invalidate_before(self, min_frame_id: int) -> int:
        """Invalidate all prefetched results older than `min_frame_id` (e.g. after motion/preempt/frozen frame)."""
        cnt = 0
        with self._lock:
            self._min_valid_frame_id = max(self._min_valid_frame_id, int(min_frame_id))
            for k in list(self._entries.keys()):
                e = self._entries[k]
                if e.frame_id < self._min_valid_frame_id:
                    e.invalidated = True
                    e.future.cancel()
                    self._entries.pop(k, None)
                    cnt += 1
            self._stats["invalidated"] += cnt
        return cnt

    def prefetch_perception(self, req: PrefetchRequest) -> bool:
        """Launch non-blocking background prefetch for `find`/`measure` detected in streaming AST."""
        q_norm = " ".join(str(req.query or "").strip().lower().split())
        if not q_norm or q_norm in _CAMERA_NAME_TOKENS:
            with self._lock:
                self._stats["rejected_cam_query"] += 1
            return False
        k = self._key(req.op_kind, req.cam, req.query)
        with self._lock:
            if req.frame_id < self._min_valid_frame_id:
                self._stats["rejected_stale_frame"] += 1
                return False
            existing = self._entries.get(k)
            if existing is not None and not existing.invalidated and existing.frame_id >= req.frame_id:
                return False
            fut = self._pool.submit(self._worker_fn, req)
            self._entries[k] = PrefetchEntry(
                req_id=req.req_id,
                query=req.query,
                op_kind=req.op_kind,
                cam=req.cam,
                frame_id=req.frame_id,
                mono_ts=req.mono_ts,
                future=fut,
            )
            self._stats["submitted"] += 1
            return True

    def consume_prefetched(
        self,
        query: str,
        *,
        min_frame_id: int,
        op_kind: str = "find",
        cam: str = "head",
        timeout_s: float = 0.25,
    ) -> Optional[Any]:
        """Consume a fresh, non-invalidated prefetched result matching `frame_id >= min_frame_id`."""
        k = self._key(op_kind, cam, query)
        with self._lock:
            entry = self._entries.get(k)
            if (
                entry is None
                or entry.invalidated
                or entry.frame_id < max(int(min_frame_id), self._min_valid_frame_id)
                or (time.monotonic() - entry.mono_ts) > self._max_age_s
            ):
                self._stats["misses"] += 1
                return None
            # Consume once so stale copies aren't reused across future mutations
            self._entries.pop(k, None)
        try:
            res = entry.future.result(timeout=max(0.0, float(timeout_s)))
            with self._lock:
                if entry.invalidated or entry.frame_id < self._min_valid_frame_id:
                    self._stats["misses"] += 1
                    return None
                self._stats["hits"] += 1
            return res
        except Exception:
            with self._lock:
                self._stats["misses"] += 1
            return None

    def stats_snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._stats)
