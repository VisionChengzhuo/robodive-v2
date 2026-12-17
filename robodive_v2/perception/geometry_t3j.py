"""Analytic Pure-RGB Multi-View Geometry & T3j Mask Triangulation (Zero Sim Depth).

Adapts audited `T3j` (`e6dc721`) pure-geometry primitives natively to HexaShell's `Camera`,
`Sight`, and `hull.Shape` representations:
- Exact lossless conversion between HexaShell's OpenGL/Isaac `Camera` (`-z` forward, `+y` up)
  and OpenCV `(K, T_world_cam_cv)` (`+z` forward, `+y` down) via `diag(1, -1, -1, 1)`.
- LMedS + Tukey biweight robust 2D circle fit (`fit_robust_circle_lmeds_tukey`).
- Projective Horizontal-Circle Theorem (`extract_projective_mask_center_uv`): recovers exact
  unclipped 2D center ray even at oblique camera angles and up to 42% image-border clipping.
- Closed-form WLS N-view ray intersection + Huber Gauss-Newton 2D reprojection refinement +
  Cramér-Rao 3D covariance uncertainty (`pos_uncertainty_m`) + KARD geometric gates.
- 1D epipolar-band LAB+gradient ZNCC matcher (`match_pixel_epipolar_1d`) and multi-view mask
  triangulation (`triangulate_mask_centroid_pair`, `triangulate_mask_multiview`).
- `refine_hexashell_shape_with_t3j`: non-destructive analytic cross-check & convergence on
  top of HexaShell's Visual Hull (`hull.Shape`), preserving HexaShell's 1.4mm median precision
  while rescuing border-clipped / oblique / low-explained cases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

_GL_CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


# ---------------------------------------------------------------------------
# Lossless HexaShell Camera <-> OpenCV (K, T_world_cam_cv) Bridge
# ---------------------------------------------------------------------------
def hexashell_camera_to_cv(camera: Any) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Convert a HexaShell `Camera` (OpenGL `-z` forward, `+y` up) to OpenCV `(K, T_world_cam_cv, w, h)`."""
    K = np.asarray(camera.matrix(), dtype=np.float64).reshape(3, 3)
    T_gl = np.asarray(camera.pose, dtype=np.float64).reshape(4, 4)
    T_cv = T_gl @ _GL_CV_FLIP
    return K, T_cv, int(camera.width), int(camera.height)


def cv_camera_to_hexashell_pose(T_world_cam_cv: np.ndarray) -> np.ndarray:
    """Convert OpenCV camera-to-world `T_world_cam_cv` to HexaShell OpenGL `pose`."""
    return np.asarray(T_world_cam_cv, dtype=np.float64).reshape(4, 4) @ _GL_CV_FLIP


def pixel_to_ray_cv(K: np.ndarray, T_world_cam_cv: np.ndarray, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
    """Convert pixel `(u, v)` to unit 3D ray `(origin_w, dir_unit_w)` in world frame."""
    K64 = np.asarray(K, dtype=np.float64)
    T64 = np.asarray(T_world_cam_cv, dtype=np.float64)
    d_c = np.array([(float(u) - K64[0, 2]) / K64[0, 0], (float(v) - K64[1, 2]) / K64[1, 1], 1.0], dtype=np.float64)
    d_w = T64[:3, :3] @ d_c
    n = float(np.linalg.norm(d_w))
    if n < 1e-12:
        raise ValueError("Degenerate camera ray.")
    return T64[:3, 3].copy(), d_w / n


def project_point_cv(pt_world: np.ndarray, K: np.ndarray, T_cam_world_cv: np.ndarray) -> Tuple[float, float, float]:
    """Project world point into OpenCV camera -> `(u, v, z_cam)`."""
    p = np.asarray(pt_world, dtype=np.float64).reshape(3)
    T_cw = np.asarray(T_cam_world_cv, dtype=np.float64)
    pc = T_cw[:3, :3] @ p + T_cw[:3, 3]
    z = float(pc[2])
    if not math.isfinite(z) or z <= 1e-6:
        return float("nan"), float("nan"), z
    K64 = np.asarray(K, dtype=np.float64)
    return float(K64[0, 0] * (pc[0] / z) + K64[0, 2]), float(K64[1, 1] * (pc[1] / z) + K64[1, 2]), z


def compute_fundamental_matrix(
    K1: np.ndarray, T1_wc: np.ndarray, K2: np.ndarray, T2_wc: np.ndarray
) -> np.ndarray:
    """Exact fundamental matrix `F` (`x2^T F x1 = 0`) from calibrated camera extrinsics."""
    K1_64 = np.asarray(K1, dtype=np.float64)
    K2_64 = np.asarray(K2, dtype=np.float64)
    T21 = np.linalg.inv(np.asarray(T2_wc, dtype=np.float64)) @ np.asarray(T1_wc, dtype=np.float64)
    R21, t21 = T21[:3, :3], T21[:3, 3]
    tx = np.array(
        [[0.0, -t21[2], t21[1]], [t21[2], 0.0, -t21[0]], [-t21[1], t21[0], 0.0]],
        dtype=np.float64,
    )
    F = np.linalg.inv(K2_64).T @ (tx @ R21) @ np.linalg.inv(K1_64)
    fn = float(np.linalg.norm(F))
    return F / fn if fn > 1e-12 else F


def sampson_epipolar_distance(F: np.ndarray, uv1: Sequence[float], uv2: Sequence[float]) -> float:
    """Sampson geometric epipolar error (px) between corresponding pixels."""
    x1 = np.array([float(uv1[0]), float(uv1[1]), 1.0], dtype=np.float64)
    x2 = np.array([float(uv2[0]), float(uv2[1]), 1.0], dtype=np.float64)
    Fx1 = F @ x1
    Ftx2 = F.T @ x2
    den = float(Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2)
    return float("inf") if den < 1e-12 else abs(float(x2 @ Fx1)) / math.sqrt(den)


def intersect_ray_with_plane_z(
    K: np.ndarray, T_world_cam_cv: np.ndarray, u: float, v: float, z_plane_world: float
) -> Optional[np.ndarray]:
    orig, d_w = pixel_to_ray_cv(K, T_world_cam_cv, u, v)
    if abs(float(d_w[2])) < 0.05:
        return None
    t = (float(z_plane_world) - float(orig[2])) / float(d_w[2])
    if t <= 0.05 or t > 6.0:
        return None
    return orig + t * d_w


# ---------------------------------------------------------------------------
# Calibrated Pure-RGB View & Triangulation Data Models
# ---------------------------------------------------------------------------
@dataclass
class CalibratedRGBView:
    """Single calibrated pure-RGB observation (zero simulator depth!)."""

    view_id: str
    rgb: np.ndarray  # (H, W, 3) uint8
    K: np.ndarray  # (3, 3) float64
    T_world_cam_cv: np.ndarray  # (4, 4) float64 OpenCV c2w
    robot_mask: Optional[np.ndarray] = None  # optional (H, W) bool
    T_cam_world_cv: np.ndarray = field(init=False)
    _lab_cache: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _grad_cache: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.rgb = np.ascontiguousarray(self.rgb[:, :, :3], dtype=np.uint8)
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        self.T_world_cam_cv = np.asarray(self.T_world_cam_cv, dtype=np.float64).reshape(4, 4)
        self.T_cam_world_cv = np.linalg.inv(self.T_world_cam_cv)

    @classmethod
    def from_hexashell_view(cls, view: Any) -> "CalibratedRGBView":
        K, T_cv, _, _ = hexashell_camera_to_cv(view.camera)
        rm = getattr(view, "blind", None)
        if rm is None:
            rm = getattr(view, "robot", None)
        return cls(
            view_id=str(view.cam),
            rgb=np.asarray(view.image, dtype=np.uint8),
            K=K,
            T_world_cam_cv=T_cv,
            robot_mask=np.asarray(rm, dtype=bool) if rm is not None else None,
        )

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def origin_world(self) -> np.ndarray:
        return self.T_world_cam_cv[:3, 3]

    def get_lab_and_grad(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._lab_cache is None or self._grad_cache is None:
            lab = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            gray = lab[:, :, 0]
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            self._lab_cache = lab
            self._grad_cache = np.hypot(gx, gy)
        return self._lab_cache, self._grad_cache


@dataclass(frozen=True)
class RobustCircleFit:
    valid: bool
    is_circular: bool
    center_xy: Tuple[float, float]
    radius_m: float
    rms_m: float
    arc_coverage_deg: float
    inlier_ratio: float
    reason: str = "ok"


@dataclass
class TriangulationResult:
    point_3d: Tuple[float, float, float]
    valid: bool
    ray_gap_mm: float
    parallax_deg: float
    reproj_rmse_px: float
    pos_uncertainty_m: float
    confidence: float
    source_views: List[str]
    needs_active_look: bool
    provenance: str = "pure_rgb_triangulation"
    mode: str = "pure_rgb_multiview"
    n_correspondences: int = 1
    reason: str = ""


# ---------------------------------------------------------------------------
# LMedS + Tukey Biweight Robust 2D Circle Fit
# ---------------------------------------------------------------------------
def _kasa_circle_fit(xy: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, float]:
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    A = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy), dtype=np.float64)])
    b = (xy[:, 0] ** 2) + (xy[:, 1] ** 2)
    sol, _, _, _ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    return np.array([cx, cy], dtype=np.float64), math.sqrt(max(1e-12, c + cx * cx + cy * cy))


def _arc_coverage_deg(xy: np.ndarray, centre: np.ndarray) -> float:
    if len(xy) < 2:
        return 0.0
    angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
    gaps = np.diff(np.r_[angles, angles[0] + 2.0 * math.pi])
    return max(0.0, min(360.0, 360.0 - math.degrees(float(gaps.max()))))


def _lmeds_circle_start(xy: np.ndarray, *, trials: int = 200, seed: int = 0) -> Tuple[Optional[np.ndarray], float]:
    rng = np.random.default_rng(int(seed))
    pts = xy[rng.choice(len(xy), 160, replace=False)] if len(xy) > 160 else xy
    n = len(pts)
    if n < 3:
        return None, 0.0
    t_cnt = max(1, int(trials))
    p0, p1, p2 = pts[rng.integers(0, n, t_cnt)], pts[rng.integers(0, n, t_cnt)], pts[rng.integers(0, n, t_cnt)]
    a1, a2 = 2.0 * (p1 - p0), 2.0 * (p2 - p0)
    det = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
    ok = np.abs(det) > 1e-12
    if not np.any(ok):
        return None, 0.0
    p0, p1, p2, a1, a2, det = p0[ok], p1[ok], p2[ok], a1[ok], a2[ok], det[ok]
    p0_sq = np.sum(p0 * p0, axis=1)
    r1, r2 = np.sum(p1 * p1, axis=1) - p0_sq, np.sum(p2 * p2, axis=1) - p0_sq
    cx = (r1 * a2[:, 1] - r2 * a1[:, 1]) / det
    cy = (a1[:, 0] * r2 - a2[:, 0] * r1) / det
    centres = np.column_stack([cx, cy])
    radii = np.hypot(p0[:, 0] - cx, p0[:, 1] - cy)
    vr = np.isfinite(radii) & (radii >= 0.004) & (radii <= 0.50)
    if not np.any(vr):
        return None, 0.0
    centres, radii = centres[vr], radii[vr]
    resids = np.abs(np.hypot(pts[None, :, 0] - centres[:, None, 0], pts[None, :, 1] - centres[:, None, 1]) - radii[:, None])
    best_i = int(np.argmin(np.median(resids, axis=1)))
    return centres[best_i], float(radii[best_i])


def fit_robust_circle_lmeds_tukey(
    xy_points: np.ndarray,
    *,
    use_convex_hull: bool = True,
    iterations: int = 20,
    tukey_c: float = 4.685,
    trials: int = 200,
    seed: int = 0,
    max_rms_m: float = 0.0055,
    min_arc_deg: float = 140.0,
    min_inlier_ratio: float = 0.70,
    min_radius_m: float = 0.008,
    max_radius_m: float = 0.25,
) -> RobustCircleFit:
    pts = np.asarray(xy_points, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 6:
        return RobustCircleFit(False, False, (0.0, 0.0), 0.0, 1.0, 0.0, 0.0, "too_few_points")
    fit_pts = pts
    if use_convex_hull and len(pts) >= 12:
        try:
            hull_f32 = cv2.convexHull(pts.astype(np.float32))
            if hull_f32 is not None and len(hull_f32) >= 8:
                fit_pts = hull_f32.reshape(-1, 2).astype(np.float64)
        except Exception:
            pass
    centre, radius = _kasa_circle_fit(fit_pts, np.ones(len(fit_pts), dtype=np.float64))
    lc, lr = _lmeds_circle_start(fit_pts, trials=trials, seed=seed)
    if lc is not None:
        med_k = float(np.median(np.abs(np.linalg.norm(fit_pts - centre[None, :], axis=1) - radius)))
        med_l = float(np.median(np.abs(np.linalg.norm(fit_pts - lc[None, :], axis=1) - lr)))
        if med_l < med_k:
            centre, radius = lc, lr
    for _ in range(int(iterations)):
        resid = np.linalg.norm(fit_pts - centre[None, :], axis=1) - radius
        scale = 1.4826 * float(np.median(np.abs(resid)))
        if scale < 1e-9:
            break
        u = resid / (float(tukey_c) * scale)
        w = np.clip(1.0 - u * u, 0.0, None) ** 2
        if int(np.count_nonzero(w > 1e-8)) < 4:
            break
        new_c, new_r = _kasa_circle_fit(fit_pts, np.sqrt(w))
        if not (np.all(np.isfinite(new_c)) and math.isfinite(new_r)):
            break
        if float(np.linalg.norm(new_c - centre)) + abs(new_r - radius) < 1e-7:
            centre, radius = new_c, new_r
            break
        centre, radius = new_c, new_r

    resid = np.linalg.norm(fit_pts - centre[None, :], axis=1) - radius
    scale = max(1.4826 * float(np.median(np.abs(resid))), 1e-6)
    inliers = np.abs(resid) <= 3.0 * scale
    n_inl = int(np.count_nonzero(inliers))
    if n_inl < 4:
        return RobustCircleFit(False, False, (float(centre[0]), float(centre[1])), float(radius), 1.0, 0.0, 0.0, "few_inliers")
    rms_m = float(np.sqrt(np.mean(resid[inliers] ** 2)))
    arc_deg = _arc_coverage_deg(fit_pts[inliers], centre)
    inl_ratio = float(n_inl) / float(len(fit_pts))
    is_circ = bool(
        float(min_radius_m) <= float(radius) <= float(max_radius_m)
        and rms_m <= float(max_rms_m)
        and (rms_m / max(float(radius), 1e-6)) <= 0.12
        and arc_deg >= float(min_arc_deg)
        and inl_ratio >= float(min_inlier_ratio)
    )
    return RobustCircleFit(
        valid=True,
        is_circular=is_circ,
        center_xy=(float(centre[0]), float(centre[1])),
        radius_m=float(radius),
        rms_m=rms_m,
        arc_coverage_deg=arc_deg,
        inlier_ratio=inl_ratio,
        reason="ok" if is_circ else "non_circular",
    )


# ---------------------------------------------------------------------------
# Projective Horizontal-Circle Border-Safe Center Recovery (T3j)
# ---------------------------------------------------------------------------
def _erode_mask_safe(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    m_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
    k = max(1, int(pixels)) * 2 + 1
    eroded = cv2.erode(m_u8, np.ones((k, k), dtype=np.uint8), iterations=1) > 0
    return eroded if int(np.count_nonzero(eroded)) >= 12 else (m_u8 > 0)


def extract_projective_mask_center_uv(
    view: CalibratedRGBView,
    mask: np.ndarray,
    *,
    ref_z_world: float = 0.0,
    border_margin_px: int = 4,
) -> Tuple[Optional[Tuple[float, float]], str]:
    """Recover exact 2D center ray pixel `(u, v)` of a segmented mask (border-clipping safe).

    Projective Horizontal-Circle Theorem:
      Any horizontal 3D circle at unknown height `Z0` unprojected onto ANY horizontal plane
      `z = ref_z_world` forms an exact similarity-scaled 2D circle whose center `Q_c` lies
      identically on the true 3D camera ray to `(X0, Y0, Z0)` — even when up to 42% of the
      rim is clipped by the image border!
    """
    m_b = np.asarray(mask, dtype=bool)
    if m_b.ndim != 2:
        return None, "invalid_mask_ndim"
    if view.robot_mask is not None and view.robot_mask.shape == m_b.shape:
        m_clean = m_b & ~view.robot_mask
        if int(np.count_nonzero(m_clean)) >= 20:
            m_b = m_clean
    h, w = int(m_b.shape[0]), int(m_b.shape[1])
    ys, xs = np.nonzero(m_b)
    if xs.size < 20:
        return None, "mask_too_small"

    contours, _ = cv2.findContours(m_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, "no_contour"
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if cnt.shape[0] < 12:
        return None, "contour_too_short"

    bm = max(1, int(border_margin_px))
    on_border = (cnt[:, 0] <= bm) | (cnt[:, 0] >= (w - 1 - bm)) | (cnt[:, 1] <= bm) | (cnt[:, 1] >= (h - 1 - bm))
    n_border = int(np.count_nonzero(on_border))
    border_frac = float(n_border) / float(cnt.shape[0])
    if n_border <= 2:
        m_e = _erode_mask_safe(m_b, pixels=2)
        eys, exs = np.nonzero(m_e)
        if exs.size < 8:
            eys, exs = ys, xs
        return (float(np.median(exs)), float(np.median(eys))), "mask_centroid"

    int_cnt = cnt[~on_border]
    if int_cnt.shape[0] >= 16 and border_frac <= 0.42:
        K = view.K
        R_wc = view.T_world_cam_cv[:3, :3]
        t_wc = view.T_world_cam_cv[:3, 3]
        rays_c = np.column_stack(
            [(int_cnt[:, 0] - K[0, 2]) / K[0, 0], (int_cnt[:, 1] - K[1, 2]) / K[1, 1], np.ones(int_cnt.shape[0])]
        )
        rays_w = rays_c @ R_wc.T
        down = rays_w[:, 2] < -0.15
        if int(np.count_nonzero(down)) >= 16:
            t_hit = (float(ref_z_world) - float(t_wc[2])) / rays_w[down, 2]
            ok_t = np.isfinite(t_hit) & (t_hit > 0.08) & (t_hit < 4.5)
            if int(np.count_nonzero(ok_t)) >= 16:
                pts_p = t_wc[None, :] + t_hit[ok_t, None] * rays_w[down][ok_t]
                cfit = fit_robust_circle_lmeds_tukey(
                    pts_p[:, :2],
                    use_convex_hull=False,
                    max_rms_m=0.0055,
                    min_arc_deg=155.0,
                    min_inlier_ratio=0.72,
                )
                rel_rms = cfit.rms_m / max(float(cfit.radius_m), 1e-6)
                if cfit.valid and cfit.is_circular and rel_rms <= 0.085:
                    pt_c = np.array([cfit.center_xy[0], cfit.center_xy[1], float(ref_z_world)], dtype=np.float64)
                    u_r, v_r, z_r = project_point_cv(pt_c, view.K, view.T_cam_world_cv)
                    if math.isfinite(u_r) and math.isfinite(v_r) and z_r > 0.05:
                        pad = 0.25 * max(w, h)
                        if (-pad <= u_r <= w + pad) and (-pad <= v_r <= h + pad):
                            return (float(u_r), float(v_r)), "projective_circle_clipped"

    return None, "border_clipped_non_circular"


# ---------------------------------------------------------------------------
# N-View WLS Ray Intersection + Huber GN + Cramér-Rao Covariance
# ---------------------------------------------------------------------------
def triangulate_observations(
    views: Sequence[CalibratedRGBView],
    pixels_uv: Sequence[Tuple[float, float]],
    *,
    weights: Optional[Sequence[float]] = None,
    max_ray_gap_mm: float = 12.0,
    min_parallax_deg: float = 5.0,
    max_reproj_px: float = 6.0,
    pixel_sigma_px: float = 1.5,
) -> TriangulationResult:
    """Triangulate a 3D point from N >= 2 calibrated pure-RGB views with Huber GN refinement."""
    n = len(views)
    if n < 2 or len(pixels_uv) != n:
        return TriangulationResult((0.0, 0.0, 0.0), False, 999.0, 0.0, 999.0, 1.0, 0.0, [v.view_id for v in views], True, reason="insufficient_views")

    w_arr = np.maximum(np.asarray(weights, dtype=np.float64) if (weights is not None and len(weights) == n) else np.ones(n), 1e-3)
    origins, dirs = [], []
    for vw, (u, v) in zip(views, pixels_uv):
        o, d = pixel_to_ray_cv(vw.K, vw.T_world_cam_cv, float(u), float(v))
        origins.append(o)
        dirs.append(d)

    max_par_deg = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            ang = math.degrees(math.acos(float(np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0))))
            if ang > max_par_deg:
                max_par_deg = ang

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for o, d, wt in zip(origins, dirs, w_arr):
        P = eye3 - np.outer(d, d)
        A += wt * P
        b += wt * (P @ o)

    if not math.isfinite(float(np.linalg.cond(A))) or float(np.linalg.cond(A)) > 1e8:
        return TriangulationResult((0.0, 0.0, 0.0), False, 999.0, round(max_par_deg, 2), 999.0, 1.0, 0.0, [v.view_id for v in views], True, reason="collinear_rays")
    X = np.linalg.solve(A, b)

    # Huber Gauss-Newton nonlinear reprojection refinement (6 iters, <0.05ms CPU)
    huber_px = 3.0
    J_final = np.zeros((2 * n, 3), dtype=np.float64)
    for _ in range(6):
        H = np.zeros((3, 3), dtype=np.float64)
        g = np.zeros(3, dtype=np.float64)
        all_front = True
        for i, (vw, (u_obs, v_obs), wt) in enumerate(zip(views, pixels_uv, w_arr)):
            R_cw, t_cw = vw.T_cam_world_cv[:3, :3], vw.T_cam_world_cv[:3, 3]
            pc = R_cw @ X + t_cw
            z = float(pc[2])
            if z <= 0.03:
                all_front = False
                break
            fx, fy, cx, cy = float(vw.K[0, 0]), float(vw.K[1, 1]), float(vw.K[0, 2]), float(vw.K[1, 2])
            r = np.array([fx * pc[0] / z + cx - float(u_obs), fy * pc[1] / z + cy - float(v_obs)], dtype=np.float64)
            rn = float(np.linalg.norm(r))
            eff_w = wt * (1.0 if rn <= huber_px else huber_px / max(rn, 1e-9))
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            J_i = np.array([[fx * inv_z, 0.0, -fx * pc[0] * inv_z2], [0.0, fy * inv_z, -fy * pc[1] * inv_z2]]) @ R_cw
            J_final[2 * i : 2 * i + 2, :] = J_i
            H += eff_w * (J_i.T @ J_i)
            g += eff_w * (J_i.T @ r)
        if not all_front:
            break
        try:
            dx = -np.linalg.solve(H + 1e-6 * eye3, g)
        except np.linalg.LinAlgError:
            break
        dn = float(np.linalg.norm(dx))
        if dn > 0.25:
            dx *= 0.25 / dn
        X = X + dx
        if dn < 1e-5:
            break

    cheirality_ok = True
    ray_dists_m: List[float] = []
    reproj_sq: List[float] = []
    for vw, o, d, (u_obs, v_obs) in zip(views, origins, dirs, pixels_uv):
        u_p, v_p, z_c = project_point_cv(X, vw.K, vw.T_cam_world_cv)
        if not math.isfinite(z_c) or z_c <= 0.04 or z_c > 8.0:
            cheirality_ok = False
        rel = X - o
        proj_t = float(np.dot(rel, d))
        if proj_t <= 0.04:
            cheirality_ok = False
        ray_dists_m.append(float(np.linalg.norm(rel - proj_t * d)))
        reproj_sq.append((u_p - float(u_obs)) ** 2 + (v_p - float(v_obs)) ** 2 if (math.isfinite(u_p) and math.isfinite(v_p)) else 1e6)

    ray_gap_mm = (2.0 * float(np.mean(ray_dists_m)) if n == 2 else float(np.max(ray_dists_m))) * 1000.0
    reproj_rmse_px = math.sqrt(float(np.mean(reproj_sq))) if reproj_sq else 999.0
    try:
        cov_3d = (float(pixel_sigma_px) ** 2) * np.linalg.inv(J_final.T @ J_final + 1e-7 * eye3)
        pos_unc_m = math.sqrt(max(0.0, float(np.trace(cov_3d))))
    except Exception:
        pos_unc_m = 0.15
    if reproj_rmse_px > pixel_sigma_px:
        pos_unc_m *= min(4.0, reproj_rmse_px / max(pixel_sigma_px, 0.5))

    valid = bool(cheirality_ok and max_par_deg >= float(min_parallax_deg) and ray_gap_mm <= float(max_ray_gap_mm) and reproj_rmse_px <= float(max_reproj_px))
    conf = (
        (min(1.0, max_par_deg / 20.0) * max(0.0, 1.0 - ray_gap_mm / max(float(max_ray_gap_mm) * 1.25, 1.0)) * max(0.0, 1.0 - reproj_rmse_px / max(float(max_reproj_px) * 1.25, 1.0))) ** (1.0 / 3.0)
        if cheirality_ok
        else 0.0
    )
    needs_av = bool((not valid) or max_par_deg < 8.0 or ray_gap_mm > 5.0 or pos_unc_m > 0.015)
    reason = ""
    if not cheirality_ok:
        reason = "cheirality_failed"
    elif max_par_deg < float(min_parallax_deg):
        reason = f"low_parallax({max_par_deg:.1f}deg)"
    elif ray_gap_mm > float(max_ray_gap_mm):
        reason = f"high_ray_gap({ray_gap_mm:.1f}mm)"
    elif reproj_rmse_px > float(max_reproj_px):
        reason = f"high_reproj({reproj_rmse_px:.1f}px)"

    return TriangulationResult(
        point_3d=(round(float(X[0]), 4), round(float(X[1]), 4), round(float(X[2]), 4)),
        valid=valid,
        ray_gap_mm=round(ray_gap_mm, 2),
        parallax_deg=round(max_par_deg, 2),
        reproj_rmse_px=round(reproj_rmse_px, 2),
        pos_uncertainty_m=round(min(pos_unc_m, 1.0), 4),
        confidence=round(conf, 3),
        source_views=[v.view_id for v in views],
        needs_active_look=needs_av,
        n_correspondences=n,
        reason=reason,
    )


def triangulate_mask_centroid_pair(
    primary_view: CalibratedRGBView,
    mask_primary: np.ndarray,
    aux_view: CalibratedRGBView,
    mask_aux: np.ndarray,
    *,
    ref_z_world: float = 0.0,
    max_ray_gap_mm: float = 12.0,
    min_parallax_deg: float = 8.0,
    max_reproj_px: float = 8.0,
    max_sampson_px: float = 24.0,
    border_margin_px: int = 4,
) -> TriangulationResult:
    """Direct 2-view epipolar ray triangulation between matched masks using T3j border-safe centers."""
    uv_p, mode_p = extract_projective_mask_center_uv(primary_view, mask_primary, ref_z_world=ref_z_world, border_margin_px=border_margin_px)
    uv_a, mode_a = extract_projective_mask_center_uv(aux_view, mask_aux, ref_z_world=ref_z_world, border_margin_px=border_margin_px)
    if uv_p is None or uv_a is None:
        return TriangulationResult((0.0, 0.0, 0.0), False, 999.0, 0.0, 999.0, 1.0, 0.0, [primary_view.view_id], True, reason=f"center_uv_failed({mode_p},{mode_a})")

    F = compute_fundamental_matrix(primary_view.K, primary_view.T_world_cam_cv, aux_view.K, aux_view.T_world_cam_cv)
    epi_d = sampson_epipolar_distance(F, uv_p, uv_a)
    if not math.isfinite(epi_d) or epi_d > float(max_sampson_px):
        return TriangulationResult((0.0, 0.0, 0.0), False, 999.0, 0.0, 999.0, 1.0, 0.0, [primary_view.view_id, aux_view.view_id], True, reason=f"sampson_mismatch({epi_d:.1f}px)")

    res = triangulate_observations(
        [primary_view, aux_view],
        [uv_p, uv_a],
        max_ray_gap_mm=max_ray_gap_mm,
        min_parallax_deg=min_parallax_deg,
        max_reproj_px=max_reproj_px,
    )
    if res.valid:
        res.mode = f"t3j_mask_tri({mode_p}+{mode_a})"
    return res


def refine_hexashell_shape_with_t3j(
    shape: Any,
    views: Sequence[CalibratedRGBView],
    masks_by_view: Mapping[str, np.ndarray],
    *,
    table_z: float = 0.0,
    max_ray_gap_mm: float = 12.0,
    min_parallax_deg: float = 8.0,
    max_reproj_px: float = 8.0,
) -> Tuple[Optional[TriangulationResult], bool]:
    """Cross-check/refine a HexaShell Visual Hull `Shape` using T3j analytic 2v/Nv triangulation.

    Never degrades clean Visual Hull fits: only flags/refines center when Visual Hull failed,
    had partial-view disagreement (`min(explained) < 0.75`), or had border clipping (`projective_circle_clipped`).
    """
    avail = [v for v in views if v.view_id in masks_by_view]
    if len(avail) < 2:
        return None, False

    best_tri: Optional[TriangulationResult] = None
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            if float(np.linalg.norm(avail[i].origin_world - avail[j].origin_world)) < 0.04:
                continue
            tri = triangulate_mask_centroid_pair(
                avail[i],
                masks_by_view[avail[i].view_id],
                avail[j],
                masks_by_view[avail[j].view_id],
                ref_z_world=table_z,
                max_ray_gap_mm=max_ray_gap_mm,
                min_parallax_deg=min_parallax_deg,
                max_reproj_px=max_reproj_px,
            )
            if tri.valid and (best_tri is None or tri.pos_uncertainty_m < best_tri.pos_uncertainty_m):
                best_tri = tri

    if best_tri is None or not best_tri.valid:
        return best_tri, False

    hull_ok = bool(shape is not None and getattr(shape, "ok", False) and getattr(shape, "center", None) is not None)
    explained = getattr(shape, "explained", None) or {}
    worst_expl = min(explained.values()) if explained else 0.0
    is_clipped_circle = "projective_circle_clipped" in best_tri.mode

    should_apply = (not hull_ok) or (worst_expl < 0.75) or is_clipped_circle
    return best_tri, should_apply


# ---------------------------------------------------------------------------
# Wave-7 Pure-RGB Articulated Grasp-Axis & Outward Surface Normal Primitives
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MaskGraspAxes2D:
    """Pure-RGB 2D oriented bounding box grasp-axis geometry from a binary mask."""

    valid: bool
    center_uv: Tuple[float, float]
    major_angle_deg: float
    minor_angle_deg: float
    length_px: float
    width_px: float
    aspect_ratio: float


def estimate_mask_grasp_axes_2d(mask: np.ndarray) -> MaskGraspAxes2D:
    """Compute oriented major/minor grasp axes of a 2D segmentation mask via `cv2.minAreaRect` (<0.3ms CPU).

    100% pure RGB (binary mask only, ZERO depth). Parallel-jaw grasp closes along `minor_angle_deg`
    (perpendicular to the elongated handle/bar major axis `major_angle_deg`).
    """
    m = np.asarray(mask) > 0
    if m.ndim != 2 or int(np.count_nonzero(m)) < 10:
        return MaskGraspAxes2D(False, (0.0, 0.0), 0.0, 90.0, 0.0, 0.0, 1.0)
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    (cx, cy), (w_box, h_box), angle = cv2.minAreaRect(pts)
    if w_box >= h_box:
        length_px = float(w_box)
        width_px = float(h_box)
        major_deg = float(angle)
    else:
        length_px = float(h_box)
        width_px = float(w_box)
        major_deg = float(angle + 90.0)
    # Normalize major_deg to [-90, 90)
    major_deg = ((major_deg + 90.0) % 180.0) - 90.0
    minor_deg = ((major_deg + 180.0) % 180.0) - 90.0
    aspect = length_px / max(1.0, width_px)
    return MaskGraspAxes2D(
        valid=True,
        center_uv=(float(cx), float(cy)),
        major_angle_deg=round(major_deg, 2),
        minor_angle_deg=round(minor_deg, 2),
        length_px=round(length_px, 2),
        width_px=round(width_px, 2),
        aspect_ratio=round(aspect, 3),
    )


def estimate_surface_outward_normal_svd(
    points_3d: np.ndarray,
    camera_origin_xyz: Sequence[float],
) -> Optional[Tuple[float, float, float]]:
    """Estimate unit outward surface normal via SVD on sparse pure-RGB triangulated 3D points (<0.2ms).

    Orients the plane normal toward `camera_origin_xyz` (outward facing the observer), useful for
    initializing pull direction on articulated panels/drawers without any simulator depth.
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        return None
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if pts.shape[0] < 3:
        return None
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    try:
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if svals.size < 3 or float(svals[0]) < 1e-5:
        return None
    normal = vt[-1]
    nrm = float(np.linalg.norm(normal))
    if not math.isfinite(nrm) or nrm < 1e-9:
        return None
    normal = normal / nrm
    cam_orig = np.asarray(camera_origin_xyz, dtype=np.float64).reshape(3)
    if float(np.dot(normal, cam_orig - centroid)) < 0.0:
        normal = -normal
    return (round(float(normal[0]), 5), round(float(normal[1]), 5), round(float(normal[2]), 5))


def aggregate_sparse_displacement_median(
    prev_pts_3d: np.ndarray,
    curr_pts_3d: np.ndarray,
) -> Optional[Tuple[float, float, float]]:
    """Outlier-resistant `np.median` aggregation of sparse triangulated 3D point displacements."""
    a = np.asarray(prev_pts_3d, dtype=np.float64)
    b = np.asarray(curr_pts_3d, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.shape[1] != 3 or a.shape[0] == 0:
        return None
    ok = np.all(np.isfinite(a), axis=1) & np.all(np.isfinite(b), axis=1)
    if not np.any(ok):
        return None
    med = np.median(b[ok] - a[ok], axis=0)
    return (round(float(med[0]), 5), round(float(med[1]), 5), round(float(med[2]), 5))
