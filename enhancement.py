"""Off-the-shelf coronary DSA vessel enhancement toolkit.

Combines simple, battle-tested classical image & vessel enhancement operators
from OpenCV (cv2) and scikit-image (skimage):
  1. Bilateral denoising + CLAHE + mild unsharp masking
  2. Rolling-ball background flattening + multi-scale morphological white top-hat
     (isotropic elliptical + 8-orientation 1D directional line kernels)
  3. scikit-image multi-scale ridge filter ensemble (Frangi + Sato + Meijering)
     with `black_ridges=True, mode='reflect'` and smooth border tapering

Zero neural networks or pretrained segmentation weights are used.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_laplace
from skimage.filters import frangi, meijering, sato, unsharp_mask
from skimage.restoration import rolling_ball


def _make_line_kernel(length: int, angle_rad: float) -> np.ndarray:
    """Build a thin binary 1D line structuring element centered in a square mask."""
    length = max(3, int(length))
    if length % 2 == 0:
        length += 1
    half = length // 2
    kernel = np.zeros((length, length), dtype=np.uint8)
    dx = math.cos(angle_rad) * half
    dy = math.sin(angle_rad) * half
    p1 = (int(round(half - dx)), int(round(half - dy)))
    p2 = (int(round(half + dx)), int(round(half + dy)))
    cv2.line(kernel, p1, p2, 1, thickness=1, lineType=cv2.LINE_8)
    # Guarantee at least center pixel is active
    kernel[half, half] = 1
    return kernel


def build_directional_kernels(
    lengths: Sequence[int] = (5, 9, 15, 21),
    n_angles: int = 8,
) -> Dict[int, list[np.ndarray]]:
    """Precompute multi-scale 1D line kernels across orientations in [0, pi)."""
    kernels: Dict[int, list[np.ndarray]] = {}
    for length in lengths:
        kernels[int(length)] = [
            _make_line_kernel(int(length), k * math.pi / n_angles)
            for k in range(n_angles)
        ]
    return kernels


_DEFAULT_DIR_KERNELS = build_directional_kernels((5, 9, 15, 21), n_angles=8)
_DEFAULT_ELLIPSE_KERNELS = {
    k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in (7, 13, 21)
}


def make_border_taper(height: int, width: int, margin: int = 5, floor: float = 0.25) -> np.ndarray:
    """Smoothly taper outer frame margin to eliminate reflection-edge artifacts.

    Preserves a gentle floor on the left/top inflow strip (x < 20, y in [20, 80])
    so upstream catheter entry tracking remains intact.
    """
    yy = np.arange(height, dtype=np.float32)
    xx = np.arange(width, dtype=np.float32)
    dist_y = np.minimum(yy, (height - 1) - yy)
    dist_x = np.minimum(xx, (width - 1) - xx)
    dist = np.minimum(dist_y[:, None], dist_x[None, :])
    taper = np.clip(dist / float(max(1, margin)), 0.0, 1.0)
    weight = floor + (1.0 - floor) * taper
    # Keep inflow catheter region visible near left boundary
    inflow_y0, inflow_y1 = max(0, int(0.04 * height)), min(height, int(0.18 * height))
    inflow_x1 = min(width, int(0.04 * width))
    weight[inflow_y0:inflow_y1, :inflow_x1] = np.maximum(
        weight[inflow_y0:inflow_y1, :inflow_x1], 0.72
    )
    return weight.astype(np.float32)


def enhance_contrast_clahe(frame_f32: np.ndarray) -> np.ndarray:
    """Enhance local coronary vessel contrast using Bilateral + CLAHE + Unsharp Mask.

    Parameters
    ----------
    frame_f32:
        2D grayscale DSA frame in [0, 255].

    Returns
    -------
    np.ndarray
        Enhanced float32 image normalized to [0, 1] (vessels remain dark).
    """
    frame_u8 = np.clip(np.round(frame_f32), 0, 255).astype(np.uint8)
    denoised = cv2.bilateralFilter(frame_u8, d=5, sigmaColor=12, sigmaSpace=2.5)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(denoised)
    sharp = unsharp_mask(
        clahe.astype(np.float32),
        radius=1.5,
        amount=0.6,
        preserve_range=True,
    )
    return np.clip(sharp / 255.0, 0.0, 1.0).astype(np.float32)


def directional_tophat(
    img_pos: np.ndarray,
    lengths: Sequence[int] = (5, 9, 15, 21),
    n_angles: int = 8,
    kernels: Dict[int, list[np.ndarray]] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-scale 8-orientation 1D directional white top-hat on positive ridges.

    Key geometric property: 1D monotone step edges (diaphragm, heart border,
    spine plateau) are invariant to grayscale opening along every 1D line,
    yielding zero false response on step edges while preserving full wall-to-wall
    vessel lumen widths and Y-bifurcation / X-crossover connectivity.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (lumen_tophat, dir_full_max, dir_aniso_boost)
    """
    img = np.asarray(img_pos, dtype=np.float32)
    if kernels is None:
        if tuple(lengths) == (5, 9, 15, 21) and n_angles == 8:
            kernels = _DEFAULT_DIR_KERNELS
        else:
            kernels = build_directional_kernels(lengths, n_angles)

    dir_full_max = np.zeros_like(img, dtype=np.float32)
    dir_aniso = np.zeros_like(img, dtype=np.float32)

    for length in lengths:
        klist = kernels[int(length)]
        scale_max = np.zeros_like(img, dtype=np.float32)
        scale_min = np.full_like(img, np.inf, dtype=np.float32)
        for kernel in klist:
            opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
            res = np.maximum(0.0, img - opened)
            scale_max = np.maximum(scale_max, res)
            scale_min = np.minimum(scale_min, res)
        dir_full_max = np.maximum(dir_full_max, scale_max)
        aniso_l = np.maximum(0.0, scale_max - 0.50 * scale_min)
        dir_aniso = np.maximum(dir_aniso, aniso_l)

    lumen_tophat = 0.55 * dir_full_max + 0.45 * dir_aniso
    return lumen_tophat.astype(np.float32), dir_full_max, dir_aniso


def suppress_background_tophat(
    img_att: np.ndarray,
    compute_rolling_ball: bool = True,
    rb_radius_half: int = 12,
) -> Dict[str, np.ndarray]:
    """Suppress smooth anatomical background & isolate positive vessel lumens.

    Uses scikit-image `rolling_ball` (on 2x downsampled image for speed) and
    OpenCV multi-scale morphological white top-hat (both elliptical kernels and
    8-orientation 1D directional line kernels).
    """
    img = np.asarray(img_att, dtype=np.float32)
    h, w = img.shape

    lumen_tophat, dir_full, dir_aniso = directional_tophat(img)

    # Isotropic elliptical white top-hat across vessel calibers
    iso_tophat = np.zeros_like(img, dtype=np.float32)
    for k, ek in _DEFAULT_ELLIPSE_KERNELS.items():
        res = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, ek)
        iso_tophat = np.maximum(iso_tophat, np.maximum(0.0, res))

    out: Dict[str, np.ndarray] = {
        "lumen_tophat": lumen_tophat,
        "dir_full": dir_full,
        "dir_aniso": dir_aniso,
        "iso_tophat": iso_tophat,
    }

    if compute_rolling_ball:
        small = cv2.resize(img, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
        bg_small = rolling_ball(small.astype(np.float64), radius=int(rb_radius_half)).astype(np.float32)
        bg_rb = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        rb_res = np.maximum(0.0, img - bg_rb)
        out["rolling_ball_bg"] = bg_rb
        out["rolling_ball_res"] = rb_res
    else:
        out["rolling_ball_res"] = np.zeros_like(img, dtype=np.float32)

    return out


def _hill_normalize(
    response: np.ndarray,
    scale_ref: float | None = None,
    floor_quantile: float = 50.0,
    ref_quantile: float = 98.5,
    ref_factor: float = 0.28,
    min_ref: float = 1e-4,
) -> np.ndarray:
    """Monotone Hill scaling into [0, 1] anchored to robust response magnitude."""
    r = np.maximum(0.0, np.asarray(response, dtype=np.float32))
    if scale_ref is None:
        pos = r[r > 0]
        if pos.size < 32:
            return np.zeros_like(r, dtype=np.float32)
        q_hi = float(np.percentile(r, ref_quantile))
        q_lo = float(np.percentile(r, floor_quantile))
        scale_ref = max(min_ref, ref_factor * max(q_hi - q_lo, 0.0))
    else:
        scale_ref = max(min_ref, float(scale_ref))
    r_sq = r * r
    s_sq = scale_ref * scale_ref
    return (r_sq / (r_sq + s_sq)).astype(np.float32)


def clean_background_normalize(
    v: np.ndarray,
    bg_quantile: float = 86.0,
    hi_quantile: float = 99.4,
    bg_mult: float = 1.10,
    half_sat: float = 0.40,
    anchors: Tuple[float, float] | None = None,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Subtract upper background quantile so >85% myocardial noise maps strictly to 0.

    Returns
    -------
    tuple[np.ndarray, tuple[float, float]]
        (normalized_01, (bg_q, hi_q)) so anchors computed on keyframe t* can be
        reused verbatim when calibrating the pre-contrast empirical null frame.
    """
    arr = np.asarray(v, dtype=np.float32)
    if anchors is None:
        bg_q = float(np.percentile(arr, bg_quantile))
        hi_q = float(np.percentile(arr, hi_quantile))
    else:
        bg_q, hi_q = float(anchors[0]), float(anchors[1])
    denom = max(hi_q - bg_q, 1e-6)
    x = np.maximum(0.0, arr - bg_mult * bg_q) / denom
    out = np.clip(x / (x + half_sat), 0.0, 1.0).astype(np.float32)
    return out, (bg_q, hi_q)


def estimate_local_radius(
    img_dark_vessels: np.ndarray,
    sigmas: Sequence[float] = (0.8, 1.2, 1.7, 2.4, 3.3, 4.5, 5.8),
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate optimal local vessel scale sigma_opt and lumen radius r_opt (px).

    Uses scale-normalized positive Laplacian-of-Gaussian response on dark ridges
    (positive LoG response corresponds to dark vessels on brighter background).
    """
    img = np.asarray(img_dark_vessels, dtype=np.float32)
    h, w = img.shape
    best_resp = np.full((h, w), -np.inf, dtype=np.float32)
    best_sigma = np.full((h, w), float(sigmas[0]), dtype=np.float32)

    for s in sigmas:
        s_f = float(s)
        # Positive peak for dark tubular structures
        resp = (s_f * s_f) * gaussian_laplace(img, sigma=s_f, mode="reflect")
        better = resp > best_resp
        best_resp[better] = resp[better]
        best_sigma[better] = s_f

    r_opt = np.clip(1.35 * best_sigma, 1.0, 8.0).astype(np.float32)
    return best_sigma, r_opt


def apply_skimage_ridge_ensemble(
    img_dark_vessels: np.ndarray,
    sigmas: Sequence[float] = (0.8, 1.2, 1.7, 2.4, 3.3, 4.5, 5.8),
    estimate_radius: bool = True,
    scale_refs: Dict[str, float] | None = None,
) -> Dict[str, np.ndarray]:
    """Run scikit-image Frangi + Sato + Meijering vessel enhancement ensemble.

    Always sets `black_ridges=True, mode='reflect'` so dark angiographic vessels
    are positively enhanced without creating artificial dark border-frame ridges.
    """
    img = np.clip(np.asarray(img_dark_vessels, dtype=np.float32), 0.0, 1.0)
    h, w = img.shape
    sigmas_tuple = tuple(float(s) for s in sigmas)

    v_frangi_raw = frangi(
        img,
        sigmas=sigmas_tuple,
        alpha=0.5,
        beta=0.5,
        black_ridges=True,
        mode="reflect",
    ).astype(np.float32)
    v_sato_raw = sato(
        img,
        sigmas=sigmas_tuple,
        black_ridges=True,
        mode="reflect",
    ).astype(np.float32)
    v_meijering_raw = meijering(
        img,
        sigmas=sigmas_tuple,
        black_ridges=True,
        mode="reflect",
    ).astype(np.float32)

    border_w = make_border_taper(h, w, margin=5, floor=0.25)
    v_frangi_raw *= border_w
    v_sato_raw *= border_w
    v_meijering_raw *= border_w

    refs = scale_refs or {}
    v_frangi_n = _hill_normalize(
        v_frangi_raw,
        scale_ref=refs.get("frangi"),
        ref_quantile=98.8,
        ref_factor=0.30,
        min_ref=1e-4,
    )
    v_sato_n = _hill_normalize(
        v_sato_raw,
        scale_ref=refs.get("sato"),
        ref_quantile=98.5,
        ref_factor=0.28,
        min_ref=1e-4,
    )
    v_meijering_n = _hill_normalize(
        v_meijering_raw,
        scale_ref=refs.get("meijering"),
        ref_quantile=98.2,
        ref_factor=0.32,
        min_ref=1e-4,
    )

    v_ensemble = np.clip(
        0.40 * v_sato_n + 0.35 * v_frangi_n + 0.25 * v_meijering_n,
        0.0,
        1.0,
    ).astype(np.float32)

    out: Dict[str, np.ndarray] = {
        "frangi_raw": v_frangi_raw,
        "sato_raw": v_sato_raw,
        "meijering_raw": v_meijering_raw,
        "frangi": v_frangi_n,
        "sato": v_sato_n,
        "meijering": v_meijering_n,
        "v_ensemble": v_ensemble,
    }
    if estimate_radius:
        sigma_opt, r_opt = estimate_local_radius(img, sigmas=sigmas_tuple)
        out["sigma_opt"] = sigma_opt
        out["r_opt"] = r_opt
    return out
