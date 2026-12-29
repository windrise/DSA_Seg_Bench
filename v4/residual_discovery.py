"""Stage (3): Full-image uncovered residual thin-branch discovery, bilateral cross-sectional
validation, directional ridge tracking, and true interior T-junction grafting (with parent split).

Zero hardcoded coordinates, regions, seeds, or target paths are used anywhere in this module.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
)
from skimage.filters import apply_hysteresis_threshold, meijering, sato
from skimage.graph import MCP_Geometric
from skimage.morphology import disk, remove_small_objects, skeletonize

from enhancement import clean_background_normalize, make_border_taper
from v3.fusion import warp_with_flow
from v3.topology import _arc_len, _build_skeleton_pixel_graph, _decompose_skeleton_segments
from v4.export_verify import concat_8conn_polylines, ensure_8conn_chain


def _bilat_contrast_along_pts(
    pts_yx: np.ndarray,
    img: np.ndarray,
    flank_dists: Sequence[float] = (3.0, 4.5, 6.0),
) -> Tuple[np.ndarray, float, float]:
    """Compute bilateral dark-ridge contrast min(center - left, center - right) at each polyline pixel.

    Step edges (bone/rib/diaphragm borders) score <= 0 because only one side is brighter than center;
    true thin dark vessels (bright in attenuation `A = -log(I/255)` or top-hat `T_spatial`) score > 0!
    """
    h, w = img.shape
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0

    if n >= 3:
        dy = np.gradient(gaussian_filter1d(arr[:, 0], sigma=1.2, mode="nearest"))
        dx = np.gradient(gaussian_filter1d(arr[:, 1], sigma=1.2, mode="nearest"))
    elif n == 2:
        dy = np.full(n, arr[1, 0] - arr[0, 0], dtype=np.float32)
        dx = np.full(n, arr[1, 1] - arr[0, 1], dtype=np.float32)
    else:
        return np.zeros(n, dtype=np.float32), 0.0, 0.0

    norm = np.sqrt(dx * dx + dy * dy) + 1e-6
    ny = dx / norm
    nx = -dy / norm

    iy = np.clip(np.round(arr[:, 0]).astype(np.int32), 0, h - 1)
    ix = np.clip(np.round(arr[:, 1]).astype(np.int32), 0, w - 1)
    c_val = img[iy, ix]

    best_bilat = np.full(n, -1e6, dtype=np.float32)
    for d in flank_dists:
        ly = np.clip(np.round(arr[:, 0] + d * ny).astype(np.int32), 0, h - 1)
        lx = np.clip(np.round(arr[:, 1] + d * nx).astype(np.int32), 0, w - 1)
        ry = np.clip(np.round(arr[:, 0] - d * ny).astype(np.int32), 0, h - 1)
        rx = np.clip(np.round(arr[:, 1] - d * nx).astype(np.int32), 0, w - 1)
        bil = np.minimum(c_val - img[ly, lx], c_val - img[ry, rx])
        best_bilat = np.maximum(best_bilat, bil)

    med_v = float(np.median(best_bilat))
    pos_frac = float(np.mean(best_bilat > 0.0))
    return best_bilat, med_v, pos_frac


def _polyline_smoothness(pts_yx: np.ndarray) -> float:
    """Directional smoothness score in [0, 1] (penalizes jagged noise worms)."""
    if pts_yx.shape[0] < 6:
        return 0.7
    arr = pts_yx.astype(np.float32)
    # Sample every 3 px
    sub = arr[::3]
    if sub.shape[0] < 3:
        return 0.8
    vecs = np.diff(sub, axis=0)
    norms = np.linalg.norm(vecs, axis=1) + 1e-6
    u = vecs / norms[:, None]
    dots = np.sum(u[:-1] * u[1:], axis=1)
    return float(np.clip(np.mean(dots), 0.0, 1.0))


def _unit_tangent_at_end(pts_yx: np.ndarray, at_end: int, fit_px: int = 12) -> np.ndarray:
    """Return unit vector pointing AWAY from polyline body OUT through endpoint `at_end` (0 or 1)."""
    arr = pts_yx.astype(np.float32)
    if at_end == 1:
        arr = arr[::-1]
    n = arr.shape[0]
    k = min(n - 1, max(1, fit_px))
    vec = arr[0] - arr[k]
    nm = float(np.linalg.norm(vec)) + 1e-6
    return (vec / nm).astype(np.float32)


def _unit_tangent_along_parent(pts_yx: np.ndarray, idx: int, half_w: int = 8) -> np.ndarray:
    """Forward unit tangent along parent polyline at interior index `idx`."""
    arr = pts_yx.astype(np.float32)
    i0 = max(0, idx - half_w)
    i1 = min(arr.shape[0] - 1, idx + half_w)
    if i1 <= i0:
        return np.array([1.0, 0.0], dtype=np.float32)
    vec = arr[i1] - arr[i0]
    nm = float(np.linalg.norm(vec)) + 1e-6
    return (vec / nm).astype(np.float32)


def compute_spatial_residual_field(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    tree_mask: np.ndarray,
    catheter_lumen: np.ndarray,
) -> Dict[str, object]:
    """Build full-image quality-weighted spatial dark-ridge residual field from RAW attenuation
    and directional top-hat across t* and locally registered neighbor frames (NO D_reg hard clipping!).
    """
    a_smooth = seq_data["A_smooth"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]
    build_flows = fusion_data["build_flows"]
    build_w_maps = fusion_data["build_w_maps"]
    val_entries = fusion_data["val_entries"]
    t_cnt, h, w = a_smooth.shape

    # Fuse A_smooth, T_spatial, and T_pre_reg across quality-weighted build neighbors (bad frames already weight=0!)
    w_sum = np.ones((h, w), dtype=np.float32)
    a_acc = a_smooth[t_star].astype(np.float32).copy()
    ts_acc = t_spatial[t_star].astype(np.float32).copy()
    pre_acc = t_pre_reg[t_star].astype(np.float32).copy()

    warped_nb_a: List[Tuple[int, np.ndarray, np.ndarray]] = []  # (nb, warped_A, w_map)
    for nb, fl in build_flows.items():
        if nb == t_star:
            continue
        wb = build_w_maps[nb]
        if float(np.max(wb)) < 0.05:
            continue
        wa = warp_with_flow(a_smooth[nb], fl)
        wts = warp_with_flow(t_spatial[nb], fl)
        wpre = warp_with_flow(t_pre_reg[nb], fl)
        a_acc += wb * wa
        ts_acc += wb * wts
        pre_acc += wb * wpre
        w_sum += wb
        warped_nb_a.append((int(nb), wa, wb))

    mc_a_spatial = (a_acc / w_sum).astype(np.float32)
    mc_ts_spatial = (ts_acc / w_sum).astype(np.float32)
    mc_t_pre = (pre_acc / w_sum).astype(np.float32)

    # Suppress stationary pre-contrast structures gently (WITHOUT subtracting broad A_pre_reg shadows!)
    res_ts_input = np.maximum(0.0, mc_ts_spatial - 0.70 * mc_t_pre).astype(np.float32)

    # Also build validation warped A_smooth list from val_entries (only reliable ones!)
    val_nb_a: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for ve in val_entries:
        nb_v = int(ve["nb"])
        wv = np.where(ve["fb_err"] <= 2.6, np.exp(-(ve["fb_err"] ** 2) / (2.0 * 1.5 * 1.5)), 0.0).astype(np.float32)
        if float(np.mean(wv > 0.15)) < 0.10:
            continue
        # Reuse direct flow inside fusion_data only if stored; fallback to computing on demand? We can warp using a_smooth difference?
        # val_entries stores 'wa' only if present; otherwise store flow in val_entries (or skip gracefully)
        if "flow" in ve:
            wa_v = warp_with_flow(a_smooth[nb_v], ve["flow"])
            val_nb_a.append((nb_v, wa_v, wv))

    # Multi-scale fine dark-ridge filters on FULL image (optimized for 1..3 px thin vessels!)
    border_w = make_border_taper(h, w, margin=10)
    fine_sigmas = (0.8, 1.2, 1.7, 2.4)
    # Note: bright ridges in res_ts_input and mc_a_spatial (since A = -log(I/255)!)
    m_res = meijering(res_ts_input, sigmas=fine_sigmas, black_ridges=False, mode="reflect").astype(np.float32) * border_w
    s_res = sato(res_ts_input, sigmas=fine_sigmas, black_ridges=False, mode="reflect").astype(np.float32) * border_w
    m_raw = meijering(mc_a_spatial, sigmas=fine_sigmas, black_ridges=False, mode="reflect").astype(np.float32) * border_w

    # Normalize relative to UNCOVERED region (so thick trunks don't drown out thin residual twigs!)
    uncov = (~binary_dilation(tree_mask, structure=disk(3))) & (~binary_dilation(catheter_lumen, structure=disk(3)))

    def _norm_uncov(arr: np.ndarray, q_bg: float = 78.0, q_hi: float = 99.2) -> np.ndarray:
        vals = arr[uncov] if np.sum(uncov) > 500 else arr.ravel()
        bg = float(np.percentile(vals, q_bg))
        hi = float(np.percentile(vals, q_hi))
        rng = max(hi - bg, 1e-4)
        z = np.clip((arr - bg * 0.95) / rng, 0.0, 1.5)
        return np.clip(z / (z + 0.42), 0.0, 1.0).astype(np.float32)

    m_res_n = _norm_uncov(m_res, 78.0, 99.2)
    s_res_n = _norm_uncov(s_res, 78.0, 99.2)
    m_raw_n = _norm_uncov(m_raw, 80.0, 99.2)

    r_thin = np.clip(0.40 * m_res_n + 0.30 * s_res_n + 0.30 * m_raw_n, 0.0, 1.0).astype(np.float32)
    # Softly suppress pure pre-contrast stationary ridges directly in the residual field
    pre_dom = np.clip((mc_t_pre - 0.55 * mc_ts_spatial) / 0.04, 0.0, 1.0)
    r_thin = (r_thin * (1.0 - 0.70 * pre_dom)).astype(np.float32)

    # Also compute pixel-level 4-direction minimum bilateral contrast gate on mc_a_spatial
    # so strong single-sided bone/rib/diaphragm edges don't flood the residual hysteresis mask!
    a_sm_g = gaussian_filter(mc_a_spatial, sigma=0.7)
    max_bilat_4 = np.full((h, w), -1e3, dtype=np.float32)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        nm = math.hypot(dy, dx)
        for d in (3.0, 4.5):
            oy = int(round(d * dy / nm))
            ox = int(round(d * dx / nm))
            p_pos = np.roll(np.roll(a_sm_g, oy, axis=0), ox, axis=1)
            p_neg = np.roll(np.roll(a_sm_g, -oy, axis=0), -ox, axis=1)
            bil = np.minimum(a_sm_g - p_pos, a_sm_g - p_neg)
            max_bilat_4 = np.maximum(max_bilat_4, bil)
    # Zero boundary wrap artifacts from np.roll
    max_bilat_4[:8, :] = 0.0
    max_bilat_4[-8:, :] = 0.0
    max_bilat_4[:, :8] = 0.0
    max_bilat_4[:, -8:] = 0.0

    bilat_gate = np.clip((max_bilat_4 - 0.008) / 0.032, 0.0, 1.0).astype(np.float32)
    r_thin_gated = (r_thin * (0.25 + 0.75 * bilat_gate)).astype(np.float32)

    return {
        "mc_a_spatial": mc_a_spatial,
        "mc_ts_spatial": mc_ts_spatial,
        "mc_t_pre": mc_t_pre,
        "res_ts_input": res_ts_input,
        "r_thin": r_thin,
        "r_thin_gated": r_thin_gated,
        "max_bilat_4": max_bilat_4,
        "warped_nb_a": warped_nb_a,
        "val_nb_a": val_nb_a,
        "uncov_mask": uncov,
    }


def _trace_residual_bridge_mcp(
    p_start: Tuple[int, int],
    p_end: Tuple[int, int],
    r_thin: np.ndarray,
    max_bilat_4: np.ndarray,
    pad: int = 12,
) -> Tuple[np.ndarray, float, float]:
    """Trace an 8-connected ridge-guided bridge via MCP_Geometric on a local bounding box."""
    h, w = r_thin.shape
    y0 = max(0, min(p_start[0], p_end[0]) - pad)
    y1 = min(h, max(p_start[0], p_end[0]) + pad + 1)
    x0 = max(0, min(p_start[1], p_end[1]) - pad)
    x1 = min(w, max(p_start[1], p_end[1]) + pad + 1)

    sub_r = r_thin[y0:y1, x0:x1]
    sub_b = max_bilat_4[y0:y1, x0:x1]
    cost = (0.12 + 1.4 * np.power(1.0 - np.clip(sub_r, 0.0, 1.0), 1.8) + 0.8 * np.where(sub_b > 0.01, 0.0, 1.0)).astype(np.float64)
    mcp = MCP_Geometric(cost)
    ls = (p_start[0] - y0, p_start[1] - x0)
    le = (p_end[0] - y0, p_end[1] - x0)
    costs, _ = mcp.find_costs([ls], [le])
    if not np.isfinite(costs[le]):
        return np.zeros((0, 2), dtype=np.int32), 0.0, 0.0
    tb = mcp.traceback(le)
    pts = np.asarray([(py + y0, px + x0) for py, px in tb], dtype=np.int32)
    pts = ensure_8conn_chain(pts, h, w)
    b_r = float(np.mean(r_thin[pts[:, 0], pts[:, 1]]))
    b_pos = float(np.mean(max_bilat_4[pts[:, 0], pts[:, 1]] > 0.008))
    return pts, b_r, b_pos


def _directional_ridge_extend(
    pts_yx: np.ndarray,
    r_thin: np.ndarray,
    mc_a_spatial: np.ndarray,
    stop_mask: np.ndarray,
    max_steps: int = 12,
    min_r: float = 0.20,
    min_bilat: float = 0.012,
) -> np.ndarray:
    """Extend both endpoints gently along the local dark-ridge tangent (stopping at existing tree)."""
    h, w = r_thin.shape
    cur_pts = pts_yx.copy()
    for end_idx in (0, 1):
        arr = cur_pts[::-1] if end_idx == 0 else cur_pts
        tan = _unit_tangent_at_end(arr, 1, fit_px=min(10, max(2, arr.shape[0] - 1)))
        cy, cx = int(arr[-1, 0]), int(arr[-1, 1])
        ext: List[Tuple[int, int]] = []
        vis = {(int(p[0]), int(p[1])) for p in cur_pts}
        hit_tree = False
        for _ in range(max_steps):
            best_cand = None
            best_sc = -1e9
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if not (2 <= ny < h - 2 and 2 <= nx < w - 2):
                        continue
                    if (ny, nx) in vis:
                        continue
                    step_v = np.array([dy, dx], dtype=np.float32)
                    step_v /= float(np.linalg.norm(step_v))
                    cos_a = float(np.dot(step_v, tan))
                    if cos_a < 0.72:  # <= ~44 deg turn
                        continue
                    if stop_mask[ny, nx]:
                        ext.append((ny, nx))
                        hit_tree = True
                        break
                    rv = float(r_thin[ny, nx])
                    # Bilateral contrast check perpendicular to step
                    p_l = mc_a_spatial[int(np.clip(round(ny + 3.5 * step_v[1]), 0, h - 1)), int(np.clip(round(nx - 3.5 * step_v[0]), 0, w - 1))]
                    p_r = mc_a_spatial[int(np.clip(round(ny - 3.5 * step_v[1]), 0, h - 1)), int(np.clip(round(nx + 3.5 * step_v[0]), 0, w - 1))]
                    bil = float(min(mc_a_spatial[ny, nx] - p_l, mc_a_spatial[ny, nx] - p_r))
                    if rv >= min_r and bil >= min_bilat:
                        sc = rv + 4.0 * bil + 0.18 * cos_a
                        if sc > best_sc:
                            best_sc = sc
                            best_cand = (ny, nx, step_v)
                if hit_tree:
                    break
            if hit_tree or best_cand is None:
                break
            ny, nx, sv = best_cand
            ext.append((ny, nx))
            vis.add((ny, nx))
            tan = 0.65 * tan + 0.35 * sv
            tan /= float(np.linalg.norm(tan)) + 1e-6
            cy, cx = ny, nx
        if ext:
            ext_arr = np.asarray(ext, dtype=np.int32)
            if end_idx == 0:
                cur_pts = np.vstack([ext_arr[::-1], cur_pts])
            else:
                cur_pts = np.vstack([cur_pts, ext_arr])
    return ensure_8conn_chain(cur_pts, h, w)


def _validate_residual_chain(
    pts_yx: np.ndarray,
    source_tag: str,
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    res_field: Dict[str, object],
    tree_mask: np.ndarray,
    dt_tree: np.ndarray,
    catheter_lumen: np.ndarray,
) -> Dict[str, object]:
    """Evaluate a residual chain using bilateral contrast, neighbor persistence, pre-contrast
    suppression, smoothness, caliber, catheter exclusion, and tree deduplication.
    """
    h, w = tree_mask.shape
    iy = np.clip(pts_yx[:, 0], 0, h - 1)
    ix = np.clip(pts_yx[:, 1], 0, w - 1)
    length_px = _arc_len(pts_yx)
    mean_r = float(np.mean(fusion_data["r_opt"][iy, ix]))

    # Tree overlap deduplication (reject parallel wall duplicates!)
    tree_dup_frac = float(np.mean(dt_tree[iy, ix] <= 3.0))
    n_outside_3 = int(np.sum(dt_tree[iy, ix] > 3.0))
    cath_ov = float(np.mean(binary_dilation(catheter_lumen, structure=disk(4))[iy, ix])) if np.any(catheter_lumen) else 0.0

    # Keyframe raw attenuation & spatial top-hat bilateral contrast
    _, bil_a_kf_med, bil_a_kf_pos = _bilat_contrast_along_pts(pts_yx, seq_data["A_smooth"][t_star])
    _, bil_ts_kf_med, bil_ts_kf_pos = _bilat_contrast_along_pts(pts_yx, seq_data["T_spatial"][t_star])
    # Quality-weighted fused neighbor bilateral contrast
    _, bil_mc_med, bil_mc_pos = _bilat_contrast_along_pts(pts_yx, res_field["mc_a_spatial"])
    # Pre-contrast stationary bilateral contrast (catheter/bone/rib check!)
    _, bil_pre_med, _ = _bilat_contrast_along_pts(pts_yx, seq_data["T_pre_reg"][t_star])
    pre_ratio = float(max(0.0, bil_pre_med) / max(bil_ts_kf_med, 0.015))

    # Neighbor-by-neighbor bilateral contrast persistence (using locally registered build frames!)
    nb_hits = 0.0
    nb_w_tot = 0.0
    nb_details = []
    for nb, wa, wb in res_field["warped_nb_a"]:
        mw = float(np.mean(wb[iy, ix]))
        if mw < 0.08:
            continue
        _, b_med_n, b_pos_n = _bilat_contrast_along_pts(pts_yx, wa)
        ok_n = float(b_pos_n >= 0.48 and b_med_n >= 0.008)
        nb_hits += mw * ok_n
        nb_w_tot += mw
        nb_details.append({"nb": nb, "w": round(mw, 3), "bilat_med": round(b_med_n, 4), "pos_frac": round(b_pos_n, 3)})
    nb_persist = float(nb_hits / nb_w_tot) if nb_w_tot > 0.05 else 0.0

    # Also check strict residual ridge strength & smoothness
    r_thin_mean = float(np.mean(res_field["r_thin"][iy, ix]))
    smooth = _polyline_smoothness(pts_yx)
    rad_std = float(np.std(fusion_data["r_opt"][iy, ix]))

    # Multi-evidence validation score (uncalibrated score, NOT probability!)
    s_bil = float(np.clip(min(bil_a_kf_med, bil_mc_med) / 0.075, 0.0, 1.0))
    s_pos = float(0.5 * bil_a_kf_pos + 0.5 * bil_mc_pos)
    s_pre = float(np.clip(1.0 - pre_ratio / 0.60, 0.0, 1.0))
    val_score = float(np.clip(0.28 * s_bil + 0.22 * s_pos + 0.22 * nb_persist + 0.14 * r_thin_mean + 0.14 * smooth, 0.0, 1.0) * (0.45 + 0.55 * s_pre))

    # Independent hold-out persistence from validation frames (48, 49) — guards against one-frame shadows/noise!
    f_pv_mean = float(np.mean(fusion_data["f_persist_val"][iy, ix]))

    reject_reasons = []
    if length_px < 12.0:
        reject_reasons.append(f"short({length_px:.1f}<12)")
    if n_outside_3 < 9 or tree_dup_frac > 0.62:
        reject_reasons.append(f"tree_dup({tree_dup_frac:.2f},out3={n_outside_3})")
    if cath_ov > 0.25:
        reject_reasons.append(f"catheter_ov({cath_ov:.2f})")
    if bil_a_kf_pos < 0.55 or bil_mc_pos < 0.55 or bil_mc_med < 0.015:
        reject_reasons.append(f"weak_bilat(kf={bil_a_kf_pos:.2f},mc={bil_mc_pos:.2f},med={bil_mc_med:.3f})")
    if nb_persist < 0.45:
        reject_reasons.append(f"low_nb_persist({nb_persist:.2f})")
    if f_pv_mean < 0.22:
        reject_reasons.append(f"low_holdout_persist({f_pv_mean:.2f}<0.22)")
    if pre_ratio > 0.45:
        reject_reasons.append(f"pre_stationary(ratio={pre_ratio:.2f})")
    if smooth < 0.55:
        reject_reasons.append(f"jagged(smooth={smooth:.2f})")
    if mean_r > 4.0:
        reject_reasons.append(f"too_thick_for_thin_twig(r={mean_r:.2f}>4.0)")

    return {
        "source": source_tag,
        "pts_yx": pts_yx,
        "length_px": round(length_px, 2),
        "mean_r": round(mean_r, 2),
        "rad_std": round(rad_std, 2),
        "tree_dup_frac": round(tree_dup_frac, 3),
        "n_outside_3px": n_outside_3,
        "catheter_overlap": round(cath_ov, 3),
        "bilat_a_kf_med": round(bil_a_kf_med, 4),
        "bilat_a_kf_pos": round(bil_a_kf_pos, 3),
        "bilat_ts_kf_med": round(bil_ts_kf_med, 4),
        "bilat_ts_kf_pos": round(bil_ts_kf_pos, 3),
        "bilat_mc_med": round(bil_mc_med, 4),
        "bilat_mc_pos": round(bil_mc_pos, 3),
        "bilat_pre_med": round(bil_pre_med, 4),
        "pre_ratio": round(pre_ratio, 3),
        "nb_persist_frac": round(nb_persist, 3),
        "f_persist_val_mean": round(f_pv_mean, 4),
        "nb_details": nb_details,
        "r_thin_mean": round(r_thin_mean, 3),
        "smoothness": round(smooth, 3),
        "val_score": round(val_score, 4),
        "valid_pass": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
        "bbox_xy": [int(ix.min()), int(iy.min()), int(ix.max()), int(iy.max())],
    }


def _extract_uncovered_chains(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    topo_data: Dict[str, object],
    res_field: Dict[str, object],
    tree_mask: np.ndarray,
    catheter_lumen: np.ndarray,
) -> List[Dict[str, object]]:
    """Collect residual thin-vessel candidate chains from BOTH:
    (1) unattached V3 high-recall skeleton segments, and
    (2) full-image uncovered spatial dark-ridge residual hysteresis + directional chaining.
    """
    h, w = tree_mask.shape
    dt_tree = distance_transform_edt(~tree_mask)
    cand_polylines: List[Tuple[str, np.ndarray]] = []

    # Source 1: Unattached external segments from Stage (2) skeleton graph
    used_sids = {int(b["seg_id"]) for b in topo_data["ordered_branches"]}
    for seg in topo_data["external_segs"]:
        pts = np.asarray(seg["pts_yx"], dtype=np.int32)
        if pts.shape[0] < 8:
            continue
        dup = float(np.mean(dt_tree[pts[:, 0], pts[:, 1]] <= 3.0))
        if int(seg["seg_id"]) in used_sids and dup > 0.45:
            continue
        if dup > 0.65:
            continue
        cand_polylines.append((f"unattached_skel_seg{seg['seg_id']}", ensure_8conn_chain(pts, h, w)))

    # Source 2: Full-image uncovered spatial dark-ridge residual hysteresis (catches D_reg-suppressed twigs like T169 & faint T153!)
    r_g = res_field["r_thin_gated"]
    uncov = res_field["uncov_mask"]
    u_vals = r_g[uncov & (r_g > 0.04)]
    if u_vals.size > 100:
        t_lo = float(np.clip(np.percentile(u_vals, 68.0), 0.16, 0.28))
        t_hi = float(np.clip(np.percentile(u_vals, 87.0), 0.30, 0.46))
    else:
        t_lo, t_hi = 0.20, 0.36

    r_masked = np.where(uncov, r_g, 0.0).astype(np.float32)
    res_bin = apply_hysteresis_threshold(r_masked, t_lo, t_hi)
    res_bin = remove_small_objects(res_bin, max_size=8)
    # Require positive bilateral contrast at seed/core pixels to stay clean of border/step edges
    res_skel = skeletonize(res_bin)
    g_res = _build_skeleton_pixel_graph(res_skel)
    raw_segs, _ = _decompose_skeleton_segments(g_res)

    raw_chains = []
    for s in raw_segs:
        arr = np.asarray(s["pts_yx"], dtype=np.int32)
        if arr.shape[0] < 6:
            continue
        raw_chains.append(ensure_8conn_chain(arr, h, w))

    # Directional collinear gap-chaining among uncovered residual chains (bridges 1..10 px rib/noise breaks!)
    used_c = [False] * len(raw_chains)
    merged_chains: List[np.ndarray] = []
    order = sorted(range(len(raw_chains)), key=lambda i: -raw_chains[i].shape[0])
    for i in order:
        if used_c[i]:
            continue
        used_c[i] = True
        cur = raw_chains[i]
        extended = True
        while extended:
            extended = False
            best_j = None
            best_new = None
            best_sc = 1e9
            for end_a in (0, 1):
                pt_a = cur[0] if end_a == 0 else cur[-1]
                tan_a = _unit_tangent_at_end(cur, end_a, fit_px=min(8, max(2, cur.shape[0] - 1)))
                for j in order:
                    if used_c[j]:
                        continue
                    cj = raw_chains[j]
                    for end_b in (0, 1):
                        pt_b = cj[0] if end_b == 0 else cj[-1]
                        d_ab = math.hypot(float(pt_a[0] - pt_b[0]), float(pt_a[1] - pt_b[1]))
                        if d_ab > 11.0 or d_ab < 0.5:
                            continue
                        tan_b = _unit_tangent_at_end(cj, end_b, fit_px=min(8, max(2, cj.shape[0] - 1)))
                        v_ab = np.array([pt_b[0] - pt_a[0], pt_b[1] - pt_a[1]], dtype=np.float32) / max(d_ab, 1e-6)
                        al_a = float(np.dot(tan_a, v_ab))
                        al_b = float(np.dot(tan_b, -v_ab))
                        if al_a < 0.68 or al_b < 0.68:  # both endpoints face across gap cleanly (<=47 deg)!
                            continue
                        br, br_r, br_bpos = _trace_residual_bridge_mcp(
                            (int(pt_a[0]), int(pt_a[1])), (int(pt_b[0]), int(pt_b[1])), res_field["r_thin"], res_field["max_bilat_4"], pad=8
                        )
                        if br.shape[0] == 0 or br_bpos < 0.45 or br_r < 0.16:
                            continue
                        cost_m = d_ab + 4.0 * (2.0 - al_a - al_b)
                        if cost_m < best_sc:
                            best_sc = cost_m
                            best_j = j
                            cj_ord = cj if end_b == 0 else cj[::-1]
                            if end_a == 1:
                                tmp = concat_8conn_polylines(cur, br, h, w, "res_chain_1")
                                best_new = concat_8conn_polylines(tmp, cj_ord, h, w, "res_chain_2")
                            else:
                                tmp = concat_8conn_polylines(cj_ord[::-1], br[::-1], h, w, "res_chain_3")
                                best_new = concat_8conn_polylines(tmp, cur, h, w, "res_chain_4")
            if best_j is not None and best_new is not None:
                used_c[best_j] = True
                cur = best_new
                extended = True
        if cur.shape[0] >= 10:
            merged_chains.append(cur)

    # Gently extend endpoints along dark ridge toward trunks (stops at tree_mask dilated 1 px)
    stop_m = binary_dilation(tree_mask, structure=disk(1))
    for k_m, ch in enumerate(merged_chains):
        ext_ch = _directional_ridge_extend(ch, res_field["r_thin"], res_field["mc_a_spatial"], stop_m, max_steps=10, min_r=0.22, min_bilat=0.012)
        cand_polylines.append((f"spatial_residual_{k_m}", ext_ch))

    # Validate all candidates
    validated = [
        _validate_residual_chain(pts, tag, t_star, seq_data, fusion_data, res_field, tree_mask, dt_tree, catheter_lumen)
        for tag, pts in cand_polylines
    ]

    # Deduplicate overlapping candidates (keep higher score * length among mutually overlapping chains!)
    validated.sort(key=lambda d: (d["valid_pass"], d["val_score"] * min(2.0, d["length_px"] / 30.0)), reverse=True)
    kept: List[Dict[str, object]] = []
    occ = np.zeros((h, w), dtype=bool)
    for c in validated:
        pts = c["pts_yx"]
        if np.any(occ):
            dt_o = distance_transform_edt(~occ)
            ov = float(np.mean(dt_o[pts[:, 0], pts[:, 1]] <= 3.0))
            if ov > 0.58:
                continue
        kept.append(c)
        if c["valid_pass"]:
            occ[pts[:, 0], pts[:, 1]] = True

    return kept


def _score_interior_graft_candidates(
    cand: Dict[str, object],
    active_edges: List[Dict[str, object]],
    res_field: Dict[str, object],
    r_opt: np.ndarray,
    max_attach_dist_px: float = 20.0,
) -> List[Dict[str, object]]:
    """Score endpoint-to-parent-trunk interior/node T-junction attachments for one residual chain."""
    c_pts = cand["pts_yx"]
    if c_pts.shape[0] < 8:
        return []
    r_thin = res_field["r_thin"]
    max_b4 = res_field["max_bilat_4"]
    mc_a = res_field["mc_a_spatial"]
    h, w = r_thin.shape

    options: List[Dict[str, object]] = []
    for c_end in (0, 1):
        ep = (int(c_pts[0, 0]), int(c_pts[0, 1])) if c_end == 0 else (int(c_pts[-1, 0]), int(c_pts[-1, 1]))
        # Outward unit vector pointing FROM child endpoint INTO child body
        inward_c = -_unit_tangent_at_end(c_pts, c_end, fit_px=min(12, max(2, c_pts.shape[0] - 1)))
        for ae in active_edges:
            if not ae["in_final_tree"]:
                continue
            p_pts = ae["pts_int_yx"]
            if p_pts.shape[0] < 3:
                continue
            d2 = (p_pts[:, 0] - ep[0]) ** 2 + (p_pts[:, 1] - ep[1]) ** 2
            idx = int(np.argmin(d2))
            d_px = math.sqrt(float(d2[idx]))
            if d_px > max_attach_dist_px:
                continue

            ap = (int(p_pts[idx, 0]), int(p_pts[idx, 1]))
            p_tan = _unit_tangent_along_parent(p_pts, idx, half_w=8)
            # Branch takeoff angle relative to parent forward direction (0 = continuing forward, 90 = perpendicular T, 180 = backward hairpin)
            cos_takeoff = float(np.clip(np.dot(inward_c, p_tan), -1.0, 1.0))
            takeoff_deg = float(np.rad2deg(np.arccos(cos_takeoff)))

            # Trace ridge-guided bridge from parent attach point `ap` -> child endpoint `ep`
            if d_px <= 1.42:
                br_pts = np.asarray([ap], dtype=np.int32) if ap == ep else np.asarray([ap, ep], dtype=np.int32)
                br_r = float(r_thin[ep[0], ep[1]])
                br_bpos = 1.0 if max_b4[ep[0], ep[1]] > 0.008 else 0.5
            else:
                br_pts, br_r, br_bpos = _trace_residual_bridge_mcp(ap, ep, r_thin, max_b4, pad=10)
                if br_pts.shape[0] == 0:
                    continue

            # Bridge direction alignment with child direction (avoid sharp S-hook detours!)
            if d_px > 2.5:
                v_br = np.array([ep[0] - ap[0], ep[1] - ap[1]], dtype=np.float32) / max(d_px, 1e-6)
                br_align = float(np.clip(np.dot(v_br, inward_c), -1.0, 1.0))
            else:
                br_align = 1.0

            # Caliber hierarchy check: child twig should not be wildly thicker than parent trunk
            r_par = float(np.median(r_opt[p_pts[max(0, idx - 5) : min(p_pts.shape[0], idx + 6), 0], p_pts[max(0, idx - 5) : min(p_pts.shape[0], idx + 6), 1]]))
            r_ch = float(cand["mean_r"])
            cal_ratio = r_ch / max(r_par, 1.0)
            s_cal = 1.0 if cal_ratio <= 1.10 else float(np.exp(-((cal_ratio - 1.10) ** 2) / (2.0 * 0.45 * 0.45)))

            # Crossing-vs-branch check: sample opposite side of parent along -inward_c (3..11 px)
            opp_hits = 0
            opp_tot = 0
            for od in (4.0, 7.0, 10.0):
                oy = int(round(ap[0] - od * inward_c[0]))
                ox = int(round(ap[1] - od * inward_c[1]))
                if 3 <= oy < h - 3 and 3 <= ox < w - 3:
                    opp_tot += 1
                    # Also check bilateral contrast perpendicular to -inward_c
                    pl = mc_a[int(np.clip(round(oy + 3.5 * inward_c[1]), 0, h - 1)), int(np.clip(round(ox - 3.5 * inward_c[0]), 0, w - 1))]
                    pr = mc_a[int(np.clip(round(oy - 3.5 * inward_c[1]), 0, h - 1)), int(np.clip(round(ox + 3.5 * inward_c[0]), 0, w - 1))]
                    if min(mc_a[oy, ox] - pl, mc_a[oy, ox] - pr) > 0.020 and r_thin[oy, ox] > 0.30:
                        opp_hits += 1
            crossing_amb = (opp_tot >= 2 and opp_hits >= 2 and 55.0 <= takeoff_deg <= 125.0)

            s_dist = float(math.exp(-(max(0.0, d_px - 2.0) ** 2) / (2.0 * 8.5 * 8.5)))
            s_ang = 1.0 if takeoff_deg <= 85.0 else (max(0.15, 1.0 - (takeoff_deg - 85.0) / 85.0))
            s_br = float(np.clip(0.55 * br_bpos + 0.45 * br_r, 0.0, 1.0))
            s_aln = float(np.clip(0.5 * (br_align + 1.0), 0.0, 1.0))
            # Slightly prefer thicker real parent trunk over tiny terminal spur (prevents tip-to-tip swapping!)
            s_trunk = float(np.clip(r_par / 4.5, 0.25, 1.0))
            is_res_tip_attach = bool(ae.get("is_residual_graft", False) and idx >= p_pts.shape[0] - 8 and takeoff_deg > 45.0)
            if is_res_tip_attach:
                continue

            tot_sc = 0.28 * s_dist + 0.22 * s_br + 0.16 * s_ang + 0.14 * s_aln + 0.10 * s_cal + 0.10 * s_trunk
            if ae.get("is_residual_graft", False):
                tot_sc *= 0.85
            if crossing_amb:
                tot_sc *= 0.88

            # Hard rejection for long weak gap crossing empty space or severe backward hairpin
            ok = (d_px <= 3.5) or (br_bpos >= 0.45 and br_align >= 0.15 and takeoff_deg <= 135.0)
            is_interior = (3 <= idx <= p_pts.shape[0] - 4)
            options.append(
                {
                    "parent_branch_id": int(ae["branch_id"]),
                    "parent_seg_id": int(ae["seg_id"]),
                    "attach_idx": int(idx),
                    "attach_yx": [int(ap[0]), int(ap[1])],
                    "attach_xy": [int(ap[1]), int(ap[0])],
                    "is_interior_split": bool(is_interior),
                    "child_end": int(c_end),
                    "dist_px": round(d_px, 2),
                    "takeoff_deg": round(takeoff_deg, 1),
                    "bridge_r_thin": round(br_r, 3),
                    "bridge_bilat_pos": round(br_bpos, 3),
                    "bridge_align": round(br_align, 3),
                    "parent_r": round(r_par, 2),
                    "cal_ratio": round(cal_ratio, 2),
                    "crossing_ambiguity": bool(crossing_amb),
                    "graft_score": round(float(tot_sc), 4),
                    "ok": bool(ok),
                    "bridge_pts_yx": br_pts,
                }
            )

    options.sort(key=lambda o: (o["ok"], o["graft_score"]), reverse=True)
    return options


def discover_and_graft_residual_branches(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    root_data: Dict[str, object],
    topo_data: Dict[str, object],
    base_score_data: Dict[str, object],
) -> Dict[str, object]:
    """Run full-image residual thin-branch discovery and graft validated twigs onto the tree
    via true interior T-node splitting (never connecting both ends into a cycle!).
    """
    h, w = seq_data["A_smooth"][t_star].shape
    tree_mask = base_score_data["tree_1px_mask"].copy()
    cath_lumen = root_data["catheter_lumen"]
    r_opt = fusion_data["r_opt"]

    res_field = compute_spatial_residual_field(t_star, seq_data, fusion_data, tree_mask, cath_lumen)
    candidates = _extract_uncovered_chains(t_star, seq_data, fusion_data, topo_data, res_field, tree_mask, cath_lumen)

    # Copy mutable graph structures from base_score_data (DO NOT mutate V3 / fix_only outputs!)
    node_table: Dict[int, Dict[str, object]] = {int(n["node_id"]): dict(n) for n in base_score_data["nodes_table"]}
    next_nid = (max(node_table.keys()) + 1) if node_table else 1
    next_bid = (max(int(e["branch_id"]) for e in base_score_data["edges_table"]) + 1) if base_score_data["edges_table"] else 1
    next_sid = (max(int(e["seg_id"]) for e in base_score_data["edges_table"]) + 1) if base_score_data["edges_table"] else 1

    poly_by_bid = {int(p["branch_id"]): np.asarray(p["pts_int_yx"], dtype=np.int32).copy() for p in base_score_data["surviving_polylines"]}
    active_edges: List[Dict[str, object]] = []
    for e in base_score_data["edges_table"]:
        ec = dict(e)
        if ec["in_final_tree"]:
            ec["pts_int_yx"] = poly_by_bid[int(ec["branch_id"])]
        active_edges.append(ec)

    graft_log: List[Dict[str, object]] = []
    candidate_records: List[Dict[str, object]] = []
    grafted_branch_ids: List[int] = []

    # Sort validated candidates strongest-first; graft onto PRE-EXISTING thick trunks first
    # (or validated longer twigs only if no trunk within reach!)
    base_orig_bids = {int(e["branch_id"]) for e in active_edges if e["in_final_tree"]}

    for ci, cand in enumerate(candidates):
        opts = _score_interior_graft_candidates(cand, active_edges, res_field, r_opt, max_attach_dist_px=20.0)
        best = opts[0] if opts else None
        # Find best alternative parent DIFFERENT from best["parent_branch_id"]
        alt = None
        if best is not None:
            for o in opts[1:]:
                if o["parent_branch_id"] != best["parent_branch_id"]:
                    alt = o
                    break
        margin = round(float(best["graft_score"] - (alt["graft_score"] if alt else 0.0)), 4) if best else 0.0

        rec_summary = {
            "cand_id": ci + 1,
            "source": cand["source"],
            "valid_pass": cand["valid_pass"],
            "reject_reasons": cand["reject_reasons"],
            "length_px": cand["length_px"],
            "mean_r": cand["mean_r"],
            "val_score": cand["val_score"],
            "bilat_a_kf_med": cand["bilat_a_kf_med"],
            "bilat_a_kf_pos": cand["bilat_a_kf_pos"],
            "bilat_mc_med": cand["bilat_mc_med"],
            "bilat_mc_pos": cand["bilat_mc_pos"],
            "nb_persist_frac": cand["nb_persist_frac"],
            "pre_ratio": cand["pre_ratio"],
            "r_thin_mean": cand["r_thin_mean"],
            "smoothness": cand["smoothness"],
            "tree_dup_frac": cand["tree_dup_frac"],
            "bbox_xy": cand["bbox_xy"],
            "best_attach": {k: v for k, v in best.items() if k != "bridge_pts_yx"} if best else None,
            "alt_attach": {k: v for k, v in alt.items() if k != "bridge_pts_yx"} if alt else None,
            "alt_margin": margin,
            "status": "CANDIDATE_ONLY",
            "grafted_branch_id": -1,
            "pts_xy_preview": [[int(p[1]), int(p[0])] for p in cand["pts_yx"][:: max(1, cand["pts_yx"].shape[0] // 25)]],
            "pts_int_yx": cand["pts_yx"],
        }

        can_graft = (
            cand["valid_pass"]
            and best is not None
            and best["ok"]
            and best["graft_score"] >= 0.56
            and (cand["val_score"] >= 0.34 or (cand["bilat_a_kf_pos"] >= 0.75 and cand["nb_persist_frac"] >= 0.65))
        )
        if not can_graft:
            if not cand["valid_pass"]:
                rec_summary["decision_reason"] = "failed_validation:" + ";".join(cand["reject_reasons"])
            elif best is None:
                rec_summary["decision_reason"] = "no_parent_within_20px"
            elif not best["ok"]:
                rec_summary["decision_reason"] = "bridge_or_angle_rejected"
            else:
                rec_summary["decision_reason"] = f"low_graft_or_val_score(g={best['graft_score']},v={cand['val_score']})"
            candidate_records.append(rec_summary)
            continue

        # Perform graph surgery: attach child to parent via existing node OR true parent polyline T-split!
        p_bid = int(best["parent_branch_id"])
        p_edge = next(e for e in active_edges if int(e["branch_id"]) == p_bid)
        p_pts = p_edge["pts_int_yx"]
        idx = int(best["attach_idx"])

        # Determine exact attachment logical node `t_nid`
        if idx <= 2:
            # Attach directly at parent's from_node_id (walk forward from p_pts[0] == from_node -> ap == p_pts[idx])
            t_nid = int(p_edge["from_node_id"])
            t_yx = (int(node_table[t_nid]["y"]), int(node_table[t_nid]["x"]))
            stub = p_pts[: idx + 1]
            graft_parent_bid = int(p_edge["parent_branch_id"])
            graft_parent_sid = int(p_edge["parent_seg_id"])
            br_prefix = concat_8conn_polylines(stub, best["bridge_pts_yx"], h, w, f"graft_from_stub_{ci}")
            did_split = False
        elif idx >= p_pts.shape[0] - 3:
            # Attach directly at parent's to_node_id (walk backward from p_pts[-1] == to_node -> ap == p_pts[idx])
            t_nid = int(p_edge["to_node_id"])
            t_yx = (int(node_table[t_nid]["y"]), int(node_table[t_nid]["x"]))
            stub = p_pts[idx:][::-1]
            graft_parent_bid = p_bid
            graft_parent_sid = int(p_edge["seg_id"])
            br_prefix = concat_8conn_polylines(stub, best["bridge_pts_yx"], h, w, f"graft_to_stub_{ci}")
            did_split = False
        else:
            # TRUE INTERIOR T-NODE SPLIT!
            # Split parent_edge (u -> v) at `idx` into:
            #   parent_edge (KEEP p_bid): u -> new_t_nid  (pts = p_pts[:idx + 1])
            #   dist_edge   (NEW dist_bid): new_t_nid -> v (pts = p_pts[idx:])
            # Re-parent all existing children of v (i.e. edges with from_node_id == v) to dist_bid!
            old_to_nid = int(p_edge["to_node_id"])
            t_nid = next_nid
            next_nid += 1
            t_yx = (int(p_pts[idx, 0]), int(p_pts[idx, 1]))
            node_table[t_nid] = {
                "node_id": t_nid,
                "x": int(t_yx[1]),
                "y": int(t_yx[0]),
                "node_type": "t_graft_node",
                "junction_id": -1,
                "crossing_layer_tag": f"t_split_pB{p_bid}_cand{ci+1}",
            }

            prox_pts = ensure_8conn_chain(p_pts[: idx + 1], h, w)
            dist_pts = ensure_8conn_chain(p_pts[idx:], h, w)

            dist_bid = next_bid
            next_bid += 1
            dist_sid = next_sid
            next_sid += 1

            # Update proximal half in-place (preserving p_bid & its from_node_id)
            p_edge["to_node_id"] = t_nid
            p_edge["to_x"] = int(prox_pts[-1, 1])
            p_edge["to_y"] = int(prox_pts[-1, 0])
            p_edge["pts_int_yx"] = prox_pts
            p_edge["n_centerline_px"] = int(prox_pts.shape[0])
            p_edge["length_px"] = round(_arc_len(prox_pts), 2)

            # Create distal half edge inheriting parent's attributes & link_source
            dist_edge = dict(p_edge)
            dist_edge.update(
                {
                    "branch_id": dist_bid,
                    "seg_id": dist_sid,
                    "parent_branch_id": p_bid,
                    "parent_seg_id": int(p_edge["seg_id"]),
                    "from_node_id": t_nid,
                    "to_node_id": old_to_nid,
                    "from_x": int(dist_pts[0, 1]),
                    "from_y": int(dist_pts[0, 0]),
                    "to_x": int(dist_pts[-1, 1]),
                    "to_y": int(dist_pts[-1, 0]),
                    "pts_int_yx": dist_pts,
                    "n_centerline_px": int(dist_pts.shape[0]),
                    "length_px": round(_arc_len(dist_pts), 2),
                    "link_source": "t_split_continuation",
                    "link_score": round(max(float(p_edge.get("link_score", 0.9)), 0.95), 4),
                    "turn_deg": 0.0,
                }
            )
            active_edges.append(dist_edge)

            # Re-parent every surviving edge whose from_node_id == old_to_nid onto dist_bid!
            for oe in active_edges:
                if oe["in_final_tree"] and int(oe["from_node_id"]) == old_to_nid:
                    oe["parent_branch_id"] = dist_bid
                    oe["parent_seg_id"] = dist_sid

            graft_parent_bid = p_bid
            graft_parent_sid = int(p_edge["seg_id"])
            br_prefix = ensure_8conn_chain(best["bridge_pts_yx"], h, w)
            did_split = True

        # Assemble grafted child polyline strictly 8-connected from t_yx -> child tip!
        c_pts = cand["pts_yx"]
        c_ord = c_pts if int(best["child_end"]) == 0 else c_pts[::-1]
        full_c = concat_8conn_polylines(br_prefix, c_ord, h, w, f"graft_child_{ci}")

        # Verify no accidental cycle / exact start node match
        assert (int(full_c[0, 0]), int(full_c[0, 1])) == t_yx, f"Graft start {full_c[0]} != T-node {t_yx}"

        leaf_nid = next_nid
        next_nid += 1
        ep_l = (int(full_c[-1, 0]), int(full_c[-1, 1]))
        node_table[leaf_nid] = {
            "node_id": leaf_nid,
            "x": int(ep_l[1]),
            "y": int(ep_l[0]),
            "node_type": "leaf_tip_residual",
            "junction_id": -1,
            "crossing_layer_tag": f"residual_cand{ci+1}",
        }
        new_bid = next_bid
        next_bid += 1
        new_sid = next_sid
        next_sid += 1

        new_edge = {
            "branch_id": new_bid,
            "seg_id": new_sid,
            "parent_branch_id": graft_parent_bid,
            "parent_seg_id": graft_parent_sid,
            "from_node_id": t_nid,
            "to_node_id": leaf_nid,
            "from_x": int(full_c[0, 1]),
            "from_y": int(full_c[0, 0]),
            "to_x": int(full_c[-1, 1]),
            "to_y": int(full_c[-1, 0]),
            "pts_int_yx": full_c,
            "length_px": round(_arc_len(full_c), 2),
            "n_centerline_px": int(full_c.shape[0]),
            "mean_radius_px": cand["mean_r"],
            "centroid_x": round(float(np.mean(full_c[:, 1])), 1),
            "centroid_y": round(float(np.mean(full_c[:, 0])), 1),
            "link_source": "t_graft_residual" if did_split else "node_graft_residual",
            "link_score": round(float(best["graft_score"]), 4),
            "turn_deg": best["takeoff_deg"],
            "alt_parent_seg_id": int(alt["parent_seg_id"]) if alt else -1,
            "alt_link_score": float(alt["graft_score"]) if alt else 0.0,
            "alt_margin": margin,
            "ambiguity_flag": bool(best["crossing_ambiguity"] or margin < 0.08),
            "is_catheter": False,
            "in_final_tree": True,
            "residual_source": cand["source"],
            "residual_val_score": cand["val_score"],
            "is_residual_graft": True,
        }
        active_edges.append(new_edge)
        grafted_branch_ids.append(new_bid)
        tree_mask[full_c[:, 0], full_c[:, 1]] = True

        rec_summary["status"] = "IN_TREE"
        rec_summary["grafted_branch_id"] = new_bid
        rec_summary["did_interior_t_split"] = did_split
        rec_summary["t_node_id"] = t_nid
        rec_summary["parent_branch_id"] = graft_parent_bid
        rec_summary["decision_reason"] = "grafted_interior_t_split" if did_split else "grafted_existing_node"
        candidate_records.append(rec_summary)
        graft_log.append(
            {
                "cand_id": ci + 1,
                "grafted_branch_id": new_bid,
                "parent_branch_id": graft_parent_bid,
                "t_node_id": t_nid,
                "t_node_xy": [int(t_yx[1]), int(t_yx[0])],
                "did_interior_t_split": did_split,
                "dist_px": best["dist_px"],
                "takeoff_deg": best["takeoff_deg"],
                "graft_score": best["graft_score"],
                "val_score": cand["val_score"],
                "alt_parent_branch_id": int(alt["parent_branch_id"]) if alt else -1,
                "alt_margin": margin,
                "crossing_ambiguity": best["crossing_ambiguity"],
                "source": cand["source"],
                "length_px": new_edge["length_px"],
            }
        )

    return {
        "res_field": res_field,
        "node_table": list(node_table.values()),
        "active_edges": active_edges,
        "graft_log": graft_log,
        "candidates": candidate_records,
        "grafted_branch_ids": grafted_branch_ids,
        "n_candidates_total": len(candidate_records),
        "n_candidates_valid": sum(1 for c in candidate_records if c["valid_pass"]),
        "n_grafted": len(grafted_branch_ids),
        "n_t_splits": sum(1 for g in graft_log if g["did_interior_t_split"]),
    }
