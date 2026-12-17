"""RoboDive v2 Pure-RGB 3D Perception (Zero Simulator Depth, Analytic Multi-View Primary)."""

from .active_look import ActiveLookFromPlanner, ActiveLookPose
from .adapter import RoboDivePerceptionFacade
from .config import PerceptionConfig
from .depth_guard import (
    SimDepthLeakError,
    ZeroSimDepthEnvWrapper,
    assert_hexashell_pure_rgb,
    assert_zero_sim_depth_obs,
    is_forbidden_sim_depth_key,
    scan_source_for_sim_depth_leaks,
    strip_sim_depth_obs,
)
from .geometry_t3j import (
    CalibratedRGBView,
    RobustCircleFit,
    TriangulationResult,
    compute_fundamental_matrix,
    cv_camera_to_hexashell_pose,
    extract_projective_mask_center_uv,
    fit_robust_circle_lmeds_tukey,
    hexashell_camera_to_cv,
    intersect_ray_with_plane_z,
    pixel_to_ray_cv,
    project_point_cv,
    refine_hexashell_shape_with_t3j,
    sampson_epipolar_distance,
    triangulate_mask_centroid_pair,
    triangulate_observations,
)
from .pre_descend import PreDescendRefiner, PreDescendResult
from .thing_cache import (
    CachedThingGeom,
    EpisodeThingCache,
    PrefetchEntry,
    PrefetchRequest,
    SpeculativePerceptionPrefetcher,
)

__all__ = [
    "ActiveLookFromPlanner",
    "ActiveLookPose",
    "CachedThingGeom",
    "CalibratedRGBView",
    "EpisodeThingCache",
    "PerceptionConfig",
    "PreDescendRefiner",
    "PreDescendResult",
    "PrefetchEntry",
    "PrefetchRequest",
    "RoboDivePerceptionFacade",
    "RobustCircleFit",
    "SimDepthLeakError",
    "SpeculativePerceptionPrefetcher",
    "TriangulationResult",
    "ZeroSimDepthEnvWrapper",
    "assert_hexashell_pure_rgb",
    "assert_zero_sim_depth_obs",
    "compute_fundamental_matrix",
    "cv_camera_to_hexashell_pose",
    "extract_projective_mask_center_uv",
    "fit_robust_circle_lmeds_tukey",
    "hexashell_camera_to_cv",
    "intersect_ray_with_plane_z",
    "is_forbidden_sim_depth_key",
    "pixel_to_ray_cv",
    "project_point_cv",
    "refine_hexashell_shape_with_t3j",
    "sampson_epipolar_distance",
    "scan_source_for_sim_depth_leaks",
    "strip_sim_depth_obs",
    "triangulate_mask_centroid_pair",
    "triangulate_observations",
]
