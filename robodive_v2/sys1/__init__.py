"""RoboDive v2 System-1: Asynchronous JEV / Doppio Verification & Pure-RGB Motion Monitoring."""

from .client import (
    RawTransportResult,
    Sys1TransportClient,
    TransportFn,
    build_jev_batch_corroboration_payload,
    build_jev_subgoal_payload,
    parse_strict_klink_verdict,
    sanitize_error_text,
    validate_endpoint_url,
)
from .config import (
    DEFAULT_JEV_BRIDGE_URL,
    DEFAULT_JEV_MODEL,
    DEFAULT_KLINK_URL,
    DEFAULT_LUNA_MODEL,
    DEFAULT_TERRA_MODEL,
    Sys1Config,
)
from .crops import (
    MIN_JEV_IMAGE_SIDE_PX,
    TargetDetailComposite,
    build_target_detail_composite,
    encode_rgb_jpeg_safe,
    render_contact_zoom_rgb,
)
from .frame_tracker import SameTimestampFrameTracker
from .live_hook import LiveSimSys1Hook
from .motion_monitor import (
    FrameValidityGate,
    FrameValidityReport,
    PureRGBMotionMonitor,
    TrackedTargetSpec,
    compute_residual_lag_flow,
    restore_degraded_rgb_zero_tax,
)
from .stall_guard import (
    FailureDedupeResult,
    FailureDeduplicator,
    ObjectAgnosticStallGuard,
    compute_rgb_delta_l1,
    normalize_failure_cause,
)
from .types import (
    ALLOWED_PURE_RGB_PROVENANCE,
    ActionCandidate,
    BatchCorroborateRequest,
    FrameEnvelope,
    JevVerdict,
    PreemptSignal,
    StallVerdict,
    SubgoalVerifyRequest,
    TargetPlanItem,
)
from .verifier import AsyncSys1Verifier

__all__ = [
    "ALLOWED_PURE_RGB_PROVENANCE",
    "ActionCandidate",
    "AsyncSys1Verifier",
    "BatchCorroborateRequest",
    "DEFAULT_JEV_BRIDGE_URL",
    "DEFAULT_JEV_MODEL",
    "DEFAULT_KLINK_URL",
    "DEFAULT_LUNA_MODEL",
    "DEFAULT_TERRA_MODEL",
    "FailureDedupeResult",
    "FailureDeduplicator",
    "FrameEnvelope",
    "FrameValidityGate",
    "FrameValidityReport",
    "JevVerdict",
    "LiveSimSys1Hook",
    "MIN_JEV_IMAGE_SIDE_PX",
    "ObjectAgnosticStallGuard",
    "PreemptSignal",
    "PureRGBMotionMonitor",
    "RawTransportResult",
    "SameTimestampFrameTracker",
    "StallVerdict",
    "SubgoalVerifyRequest",
    "Sys1Config",
    "Sys1TransportClient",
    "TargetDetailComposite",
    "TargetPlanItem",
    "TrackedTargetSpec",
    "TransportFn",
    "build_jev_batch_corroboration_payload",
    "build_jev_subgoal_payload",
    "build_target_detail_composite",
    "compute_residual_lag_flow",
    "compute_rgb_delta_l1",
    "encode_rgb_jpeg_safe",
    "normalize_failure_cause",
    "parse_strict_klink_verdict",
    "render_contact_zoom_rgb",
    "restore_degraded_rgb_zero_tax",
    "sanitize_error_text",
    "validate_endpoint_url",
]
