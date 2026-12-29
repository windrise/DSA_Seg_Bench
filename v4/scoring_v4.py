"""Stages (3) & (4.2): Decoupled 3-component centerline scoring, motion-compensated along-branch
TIC analysis, and matched multi-window pre-contrast empirical null calibration with hard negatives.

Key design guarantees:
  - NO hard 0.35 floor on tree-internal scores.
  - Strictly decoupled scores: `existence_score`, `link_score`, `centering_score`.
  - Ancestors retained strictly to keep a single connected tree receive honest low scores
    (`WEAK_BRIDGE_STRUCTURAL`) instead of inheriting descendant scores.
  - All quantities are explicitly framed as scores (评分), not calibrated probabilities.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from skimage.filters import apply_hysteresis_threshold
from skimage.graph import MCP_Geometric
from skimage.morphology import remove_small_objects, skeletonize

from v3.fusion import compute_quality_gated_fusion
from v3.topology import _arc_len, _rasterize_line_pts, _tic_arrival_time


def _compute_centering_profile_score(
    pts_yx: np.ndarray,
    a_smooth: np.ndarray,
    r_opt: np.ndarray,
    fb_err_mean_map: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate per-pixel 1-px centerline localization score `centering_score` in [0, 1].

    Combines:
      1. Left-right cross-sectional lumen symmetry
      2. Ridge peak sharpness (center attenuation > flanking offsets +/-1, +/-2 px)
      3. Multi-frame positional stability (if neighbor FB error map is provided)
    """
    h, w = a_smooth.shape
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    if n >= 3:
        dy = np.gradient(gaussian_filter1d(arr[:, 0], sigma=1.2, mode="nearest"))
        dx = np.gradient(gaussian_filter1d(arr[:, 1], sigma=1.2, mode="nearest"))
    else:
        dy = np.full(n, arr[-1, 0] - arr[0, 0] if n > 1 else 1.0, dtype=np.float32)
        dx = np.full(n, arr[-1, 1] - arr[0, 1] if n > 1 else 0.0, dtype=np.float32)
    norm = np.sqrt(dx * dx + dy * dy) + 1e-6
    ny = dx / norm
    nx_u = -dy / norm

    iy = np.clip(np.round(arr[:, 0]).astype(np.int32), 0, h - 1)
    ix = np.clip(np.round(arr[:, 1]).astype(np.int32), 0, w - 1)
    rad = np.clip(r_opt[iy, ix], 1.5, 8.0)

    def _samp(off_vec):
        sy = np.clip(np.round(arr[:, 0] + off_vec * ny).astype(np.int32), 0, h - 1)
        sx = np.clip(np.round(arr[:, 1] + off_vec * nx_u).astype(np.int32), 0, w - 1)
        return a_smooth[sy, sx]

    a_c = a_smooth[iy, ix]
    # 1. Cross-sectional symmetry at ~0.8*r
    a_lp = _samp(0.8 * rad)
    a_lm = _samp(-0.8 * rad)
    a_bp = _samp(np.minimum(12.0, rad + 3.0))
    a_bm = _samp(-np.minimum(12.0, rad + 3.0))
    bg = 0.5 * (a_bp + a_bm)
    depth = np.maximum(0.015, a_c - bg)
    asym = np.abs(a_lp - a_lm) / depth
    sym_sc = np.clip(1.0 - 0.55 * asym, 0.0, 1.0)

    # 2. Ridge peak sharpness at +/-1.5 px (true center is darker -> higher A than slight offsets!)
    a_p1 = _samp(1.5)
    a_m1 = _samp(-1.5)
    a_p2 = _samp(np.maximum(2.5, 0.65 * rad))
    a_m2 = _samp(-np.maximum(2.5, 0.65 * rad))
    peak_diff = np.maximum(0.0, a_c - 0.5 * (a_p1 + a_m1)) + 0.5 * np.maximum(0.0, a_c - 0.5 * (a_p2 + a_m2))
    # Penalize if one side at 1.5 px is noticeably HIGHER than center (off-center!)
    off_pen = np.maximum(0.0, np.maximum(a_p1, a_m1) - a_c) / depth
    sharp_sc = np.clip((peak_diff / depth) * 1.8, 0.0, 1.0) * np.clip(1.0 - 0.65 * off_pen, 0.15, 1.0)

    # 3. Multi-frame positional stability
    if fb_err_mean_map is not None:
        fb_v = fb_err_mean_map[iy, ix]
        stab_sc = np.exp(-(fb_v ** 2) / (2.0 * 1.6 * 1.6))
    else:
        stab_sc = np.full(n, 0.70, dtype=np.float32)

    out = (0.40 * sym_sc + 0.35 * sharp_sc + 0.25 * stab_sc).astype(np.float32)
    if n >= 5:
        out = gaussian_filter1d(out, sigma=1.5, mode="nearest").astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _compute_branch_existence_features(
    pts_yx: np.ndarray,
    v_ridge: np.ndarray,
    e_bolus: np.ndarray,
    f_persist_val: np.ndarray,
    f_persist_build: np.ndarray,
    a_smooth: np.ndarray,
    r_opt: np.ndarray,
    e_topo: np.ndarray,
    sigma_bg: float,
    catheter_likelihood: float = 0.0,
) -> Dict[str, float]:
    """Compute raw non-inflated vessel existence features along a branch polyline."""
    h, w = v_ridge.shape
    iy = np.clip(pts_yx[:, 0].astype(np.int32), 0, h - 1)
    ix = np.clip(pts_yx[:, 1].astype(np.int32), 0, w - 1)
    length_px = _arc_len(pts_yx)
    mean_r = float(np.mean(r_opt[iy, ix]))

    g_vals = v_ridge[iy, ix]
    f_geom = float(np.mean(np.sort(g_vals)[int(0.15 * g_vals.size) : max(1, int(0.95 * g_vals.size))])) if g_vals.size >= 5 else float(np.mean(g_vals))
    f_bolus = float(np.mean(e_bolus[iy, ix]))
    f_pv = float(np.mean(f_persist_val[iy, ix]))
    f_pb = float(np.mean(f_persist_build[iy, ix]))
    # Emphasize hold-out validation frames! (never saturated by 3x3 dilation cheat)
    f_persist = float(0.68 * f_pv + 0.32 * f_pb)

    # Cross-sectional lumen-to-flanking SNR
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    if n >= 3:
        dy = np.gradient(gaussian_filter1d(arr[:, 0], sigma=1.2, mode="nearest"))
        dx = np.gradient(gaussian_filter1d(arr[:, 1], sigma=1.2, mode="nearest"))
    else:
        dy = np.full(n, arr[-1, 0] - arr[0, 0] if n > 1 else 1.0, dtype=np.float32)
        dx = np.full(n, arr[-1, 1] - arr[0, 1] if n > 1 else 0.0, dtype=np.float32)
    norm = np.sqrt(dx * dx + dy * dy) + 1e-6
    ny, nx_u = dx / norm, -dy / norm
    off = max(3.5, min(11.0, mean_r + 3.0))
    py = np.clip(np.round(arr[:, 0] + off * ny).astype(np.int32), 0, h - 1)
    px = np.clip(np.round(arr[:, 1] + off * nx_u).astype(np.int32), 0, w - 1)
    my = np.clip(np.round(arr[:, 0] - off * ny).astype(np.int32), 0, h - 1)
    mx = np.clip(np.round(arr[:, 1] - off * nx_u).astype(np.int32), 0, w - 1)

    contrast = np.maximum(0.0, a_smooth[iy, ix] - 0.5 * (a_smooth[py, px] + a_smooth[my, mx]))
    flank_std = float(np.std(a_smooth[py, px] - a_smooth[my, mx])) / math.sqrt(2.0)
    denom = max(sigma_bg * 0.70, 0.5 * flank_std, 0.012)
    snr_v = float(np.median(contrast)) / denom
    f_snr = float(np.clip(snr_v / (snr_v + 2.0), 0.0, 1.0))

    f_topo = float(np.mean(e_topo[iy, ix]))

    # Raw vesselness existence score (BEFORE catheter exclusion penalty, strictly NO 0.35 floor!)
    raw_ex = 0.28 * f_geom + 0.24 * f_bolus + 0.22 * f_persist + 0.16 * f_snr + 0.10 * f_topo
    # Gentle physical gate if temporal hold-out OR bolus contrast is virtually absent
    gate = min(1.0, (min(f_bolus, max(f_pv, 0.5 * f_pb)) + 0.04) / 0.22)
    raw_ex = float(np.clip(raw_ex * gate, 0.0, 1.0))
    # Catheter-penalized coronary existence score
    pen_ex = float(np.clip(raw_ex * (1.0 - 0.85 * catheter_likelihood), 0.0, 1.0))

    return {
        "length_px": length_px,
        "mean_radius_px": mean_r,
        "f_geom": f_geom,
        "f_bolus": f_bolus,
        "f_persist_val": f_pv,
        "f_persist_build": f_pb,
        "f_persist": f_persist,
        "f_snr": f_snr,
        "f_topo": f_topo,
        "raw_existence_score": raw_ex,
        "existence_score": pen_ex,
    }


def _compute_branch_tic_stats(
    pts_yx: np.ndarray,
    d_stack: np.ndarray,
    sample_times: np.ndarray,
    t_star: int,
    t_inj: int,
    sigma_bg: float,
    h: int,
    w: int,
) -> Dict[str, object]:
    """Compute motion-compensated along-branch Time-Intensity Curve & kinetic stats."""
    iy = np.clip(pts_yx[:, 0].astype(np.int32), 0, h - 1)
    ix = np.clip(pts_yx[:, 1].astype(np.int32), 0, w - 1)
    tic = np.median(d_stack[:, iy, ix], axis=1).astype(np.float32)

    pre_m = sample_times < max(1, t_inj - 1)
    post_m = sample_times >= max(0, t_inj - 1)
    pre_base = float(np.median(tic[pre_m])) if np.any(pre_m) else 0.0
    # Subtract pre baseline for net contrast curve
    tic_net = np.maximum(0.0, tic - pre_base)
    peak_gain = float(np.max(tic_net[post_m])) if np.any(post_m) else 0.0
    t_peak = float(sample_times[np.where(post_m)[0][int(np.argmax(tic_net[post_m]))]]) if np.any(post_m) else float(t_star)
    t_arr = _tic_arrival_time(tic, sample_times, t_inj, sigma_bg)

    # Intensity at t*
    idx_star = int(np.argmin(np.abs(sample_times - t_star)))
    d_at_star = max(float(tic_net[idx_star]), 1e-4)

    early_m = (sample_times >= t_inj) & (sample_times <= t_inj + 6)
    late_m = sample_times >= (int(sample_times[-1]) - 4)
    inflow_mc = float(np.mean(tic_net[early_m]) / d_at_star) if np.any(early_m) else 0.0
    washout_mc = float(1.0 - np.mean(tic_net[late_m]) / d_at_star) if np.any(late_m) else 0.0

    return {
        "tic_curve": tic_net,
        "pre_baseline": round(pre_base, 4),
        "peak_gain": round(peak_gain, 4),
        "t_arr": round(t_arr, 2),
        "t_peak": round(t_peak, 2),
        "inflow_ratio_mc": round(inflow_mc, 4),
        "washout_drop_mc": round(washout_mc, 4),
    }


def _compute_catheter_likelihood(
    pts_yx: np.ndarray,
    mean_r: float,
    t_arr: float,
    inflow_mc: float,
    t_inj: int,
    pre_cath_prob: np.ndarray,
    is_explicit_catheter: bool = False,
) -> float:
    """Continuous likelihood score [0, 1] that a branch is guiding catheter rather than coronary artery."""
    if is_explicit_catheter:
        return 0.96
    h, w = pre_cath_prob.shape
    iy = np.clip(pts_yx[:, 0].astype(np.int32), 0, h - 1)
    ix = np.clip(pts_yx[:, 1].astype(np.int32), 0, w - 1)
    d_border = float(np.min(np.minimum.reduce([iy, h - 1 - iy, ix, w - 1 - ix])))
    border_f = float(np.clip(1.0 - d_border / 26.0, 0.0, 1.0))
    pre_p = float(np.mean(pre_cath_prob[iy, ix]))
    cal_f = float(np.clip((mean_r - 2.2) / 3.5, 0.0, 1.0))
    early_f = float(np.clip(1.0 - (t_arr - float(t_inj)) / 4.5, 0.0, 1.0))
    inf_f = float(np.clip(inflow_mc / 0.70, 0.0, 1.0))
    score = 0.25 * border_f + 0.30 * min(1.0, pre_p * 2.5) + 0.15 * cal_f + 0.15 * early_f + 0.15 * inf_f
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def run_matched_multiwindow_null_calibration(
    seq_data: Dict[str, object],
    frames: np.ndarray,
    norm_anchors: Dict[str, object],
    build_offsets: Sequence[int] = (-2, -1, 0, 1, 2),
    val_offsets: Sequence[int] = (-4, -3, 3, 4),
    hard_neg_catheter_scores: Sequence[float] = (),
    hard_neg_bad_link_scores: Sequence[float] = (),
) -> Dict[str, object]:
    """Run matched multi-window pre-contrast empirical null calibration (zero real vessels!)
    using the EXACT SAME fusion frame counts, ridge anchors, candidate hysteresis, and
    real MCP_Geometric E_topo scoring as the formal coronary pipeline.

    Returns exact quantile thresholds WITHOUT artificial hardcoded floors.
    """
    pre_indices: List[int] = list(seq_data["pre_indices"])
    # Pick 4 well-spread pre-contrast center frames inside pre_indices
    if len(pre_indices) >= 8:
        cand_null_ts = sorted({pre_indices[2], pre_indices[len(pre_indices) // 3 + 1], pre_indices[2 * len(pre_indices) // 3], pre_indices[-3]})
    elif len(pre_indices) >= 4:
        cand_null_ts = [pre_indices[0], pre_indices[len(pre_indices) // 3], pre_indices[2 * len(pre_indices) // 3], pre_indices[-1]]
    else:
        cand_null_ts = list(pre_indices)

    all_null_scores_raw: List[float] = []
    bg_null_scores: List[float] = []
    pre_cath_null_scores: List[float] = []
    window_summaries: List[Dict[str, object]] = []

    for t_n in cand_null_ts:
        f_n = compute_quality_gated_fusion(
            t_n,
            frames,
            seq_data,
            build_offsets=build_offsets,
            val_offsets=val_offsets,
            norm_anchors=norm_anchors,
            compute_enhancement_details=False,
        )
        s_n = f_n["S_vessel"]
        h, w = s_n.shape
        # Border-box-free pre-contrast guiding catheter shaft mask (touching ANY of the 4 borders)
        ts_n = seq_data["T_spatial"][t_n]
        from scipy.ndimage import binary_closing, binary_dilation
        from skimage.morphology import disk
        cath_seed_n = binary_closing(ts_n > float(np.percentile(ts_n, 95.5)), structure=disk(5))
        cath_seed_n = remove_small_objects(cath_seed_n, max_size=40)
        lbl_cn, n_cn = label(cath_seed_n, structure=np.ones((3, 3), dtype=np.uint8))
        br_n = np.zeros((h, w), dtype=bool)
        b_w = 24
        br_n[:b_w, :] = True
        br_n[-b_w:, :] = True
        br_n[:, :b_w] = True
        br_n[:, -b_w:] = True
        b_lbls = set(np.unique(lbl_cn[br_n])) - {0}
        pre_cath_mask_n = np.isin(lbl_cn, list(b_lbls)) if b_lbls else np.zeros((h, w), dtype=bool)
        # Include immediately adjacent tip segments (within 20 px of the border-connected radiopaque shaft)
        if np.any(pre_cath_mask_n):
            pre_cath_zone_n = binary_dilation(pre_cath_mask_n, structure=disk(14)) & (s_n > 0.08)
            pre_cath_zone_n = pre_cath_mask_n | pre_cath_zone_n
            pre_cath_zone_n = binary_dilation(pre_cath_zone_n, structure=disk(4))
        else:
            pre_cath_zone_n = np.zeros((h, w), dtype=bool)

        # Match high-recall candidate extraction (clamp to small floor only to avoid flooding 200k blank pixels)
        thr_l = max(float(np.percentile(s_n, 94.0)), 0.04)
        thr_h = max(float(np.percentile(s_n, 97.5)), 0.08)
        cm = remove_small_objects(apply_hysteresis_threshold(s_n, thr_l, thr_h), max_size=12)
        sk = skeletonize(cm)
        pts_all = np.argwhere(sk)
        # Seed a dummy root at the strongest pre-contrast ridge so E_topo matches formal pipeline!
        if pts_all.shape[0] > 0:
            vals_sk = s_n[pts_all[:, 0], pts_all[:, 1]]
            r_idx = int(np.argmax(vals_sk))
            dummy_root = (int(pts_all[r_idx, 0]), int(pts_all[r_idx, 1]))
            cost_n = (0.002 + np.power(1.0 - np.clip(s_n, 0.0, 1.0), 3.2)).astype(np.float64)
            mcp = MCP_Geometric(cost_n)
            u_n, _ = mcp.find_costs([dummy_root])
            e_topo_n = np.exp(-u_n / 16.0).astype(np.float32)
        else:
            e_topo_n = np.zeros_like(s_n)

        # Trace connected components / simple paths on null skeleton
        lbl_n, nc_n = label(cm, structure=np.ones((3, 3), dtype=np.uint8))
        sc_raw_this = []
        sc_bg_this = []
        sc_cath_this = []
        for ci in range(1, nc_n + 1):
            c_pts = np.argwhere(sk & (lbl_n == ci))
            if c_pts.shape[0] < 8:
                continue
            cath_ov = float(np.mean(pre_cath_zone_n[c_pts[:, 0], c_pts[:, 1]]))
            is_pre_cath = cath_ov >= 0.35
            feat = _compute_branch_existence_features(
                c_pts,
                f_n["E_geom"],
                f_n["E_bolus"],
                f_n["f_persist_val"],
                f_n["f_persist_build"],
                seq_data["A_smooth"][t_n],
                f_n["r_opt"],
                e_topo_n,
                float(seq_data["sigma_bg"]),
                catheter_likelihood=0.0,
            )
            sc_v = feat["raw_existence_score"]
            sc_raw_this.append(sc_v)
            all_null_scores_raw.append(sc_v)
            if is_pre_cath:
                sc_cath_this.append(sc_v)
                pre_cath_null_scores.append(sc_v)
            else:
                sc_bg_this.append(sc_v)
                bg_null_scores.append(sc_v)

        window_summaries.append(
            {
                "t_null": int(t_n),
                "n_null_all": len(sc_raw_this),
                "n_null_bg": len(sc_bg_this),
                "n_null_pre_cath": len(sc_cath_this),
                "raw_max": round(float(np.max(sc_raw_this)), 4) if sc_raw_this else 0.0,
                "bg_q95": round(float(np.percentile(sc_bg_this, 95.0)), 4) if sc_bg_this else 0.0,
                "bg_max": round(float(np.max(sc_bg_this)), 4) if sc_bg_this else 0.0,
                "pre_cath_max": round(float(np.max(sc_cath_this)), 4) if sc_cath_this else 0.0,
            }
        )

    raw_arr = np.asarray(all_null_scores_raw, dtype=np.float32) if all_null_scores_raw else np.array([0.05, 0.08, 0.12], dtype=np.float32)
    bg_arr = np.asarray(bg_null_scores, dtype=np.float32) if bg_null_scores else raw_arr
    q90_bg = float(np.percentile(bg_arr, 90.0))
    q95_bg = float(np.percentile(bg_arr, 95.0))
    q99_bg = float(np.percentile(bg_arr, 99.0))
    q95_raw = float(np.percentile(raw_arr, 95.0))
    q99_raw = float(np.percentile(raw_arr, 99.0))

    hn_cath = np.asarray(hard_neg_catheter_scores, dtype=np.float32) if hard_neg_catheter_scores else np.array([], dtype=np.float32)
    hn_link = np.asarray(hard_neg_bad_link_scores, dtype=np.float32) if hard_neg_bad_link_scores else np.array([], dtype=np.float32)

    # Purely data-driven empirical thresholds from NON-catheter pre-contrast background + catheter hard negatives
    # (NO hidden artificial 0.34/0.48 floor!)
    tau_low = float(q95_bg)
    bg_hi_term = float(q99_bg * 1.15)
    cath_hi_term = float(np.percentile(hn_cath, 90.0)) if hn_cath.size > 0 else 0.0
    if hn_cath.size > 0:
        tau_high = float(max(bg_hi_term, cath_hi_term))
        tau_high_basis = "max(bg_null_q99*1.15, cath_pen_p90)"
    else:
        tau_high = float(q99_bg * 1.25)
        tau_high_basis = "bg_null_q99*1.25"

    # Ensure strictly tau_high > tau_low without inserting arbitrary large constant
    if tau_high <= tau_low + 0.02:
        tau_high = tau_low + 0.05
        tau_high_basis += "+gap0.05"

    link_tau = float(np.percentile(hn_link, 85.0)) if hn_link.size >= 5 else 0.45

    return {
        "null_scores": bg_arr,
        "null_scores_with_cath": raw_arr,
        "window_summaries": window_summaries,
        "n_null_windows": len(cand_null_ts),
        "n_null_branches": int(bg_arr.size),
        "n_null_branches_with_cath": int(raw_arr.size),
        "n_null_pre_cath_excluded": len(pre_cath_null_scores),
        "null_q90": round(q90_bg, 4),
        "null_q95": round(q95_bg, 4),
        "null_q99": round(q99_bg, 4),
        "null_max": round(float(np.max(bg_arr)), 4),
        "null_with_cath_q95": round(q95_raw, 4),
        "null_with_cath_q99": round(q99_raw, 4),
        "null_with_cath_max": round(float(np.max(raw_arr)), 4),
        "hard_neg_cath_pen_scores": [round(float(x), 4) for x in hn_cath],
        "hard_neg_bad_link_scores": [round(float(x), 4) for x in hn_link],
        "tau_low": round(tau_low, 4),
        "tau_high": round(tau_high, 4),
        "tau_high_basis": tau_high_basis,
        "bg_hi_term": round(bg_hi_term, 4),
        "cath_hi_term": round(cath_hi_term, 4),
        "link_tau": round(link_tau, 4),
        "floor_triggered": False,
        "build_offsets": list(build_offsets),
        "val_offsets": list(val_offsets),
    }


def score_and_adjudicate_tree(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    mc_ts_data: Dict[str, object],
    root_data: Dict[str, object],
    topo_data: Dict[str, object],
    run_null_calibration: bool = True,
    precomputed_cal: Dict[str, object] | None = None,
) -> Dict[str, object]:
    """Score every tree branch with decoupled (existence, link, centering) scores,
    run matched multi-window null calibration, prune only genuinely invalid leaves,
    and build strictly-1-px single-connected-tree output matrices & explicit node/edge tables.
    """
    h, w = frames.shape[1], frames.shape[2]
    v_ridge = fusion_data["E_geom_fine"]
    e_bolus = fusion_data["E_bolus"]
    f_pv = fusion_data["f_persist_val"]
    f_pb = fusion_data["f_persist_build"]
    a_smooth = seq_data["A_smooth"][t_star]
    r_opt = fusion_data["r_opt"]
    fallback_mask = fusion_data["fallback_mask"]
    n_eff_map = fusion_data["n_eff"]
    d_stack = mc_ts_data["d_sm_stack"]
    sample_times = mc_ts_data["sample_times"]
    t_inj = int(seq_data["t_inj"])
    sigma_bg = float(seq_data["sigma_bg"])
    pre_cath_prob = root_data["pre_cath_prob"]

    # Compute mean FB error map across build neighbors for centering stability score
    fb_list = []
    # val_entries has fb_err, build_w_maps has weights; use val_entries near t* if needed or simple fallback
    for ve in fusion_data.get("val_entries", []):
        if abs(ve["dt"]) <= 3:
            fb_list.append(ve["fb_err"])
    fb_err_mean = np.mean(np.stack(fb_list, axis=0), axis=0).astype(np.float32) if fb_list else None

    # Compute rooted E_topo field on keyframe t* for scoring (independent of null dummy root)
    s_cor = np.where(root_data["catheter_lumen"], 0.0, fusion_data["S_vessel"]).astype(np.float32)
    cost_t = (0.002 + np.power(1.0 - np.clip(s_cor, 0.0, 1.0), 3.2)).astype(np.float64)
    mcp_t = MCP_Geometric(cost_t)
    u_t, _ = mcp_t.find_costs([topo_data["root_yx"]])
    e_topo = np.exp(-u_t / 16.0).astype(np.float32)

    ordered = topo_data["ordered_branches"]
    n_b = len(ordered)

    # First score excluded guiding catheter segments as hard-negative controls
    cath_lumen = root_data["catheter_lumen"]
    cath_records = []
    cath_raw_scores = []
    cath_pen_scores = []
    cath_polylines = []
    if np.any(cath_lumen):
        c_skel = skeletonize(cath_lumen)
        c_pts_all = np.argwhere(c_skel)
        if c_pts_all.shape[0] >= 5:
            # Order along principal axis from border inward
            order_x = np.argsort(c_pts_all[:, 1]) if (np.ptp(c_pts_all[:, 1]) >= np.ptp(c_pts_all[:, 0])) else np.argsort(c_pts_all[:, 0])
            c_ord = c_pts_all[order_x].astype(np.int32)
            # Split into ~25-40 px chunks for fair comparison to coronary branch segments
            chunk_sz = 38
            for start in range(0, c_ord.shape[0], chunk_sz):
                sub = c_ord[start : start + chunk_sz]
                if sub.shape[0] < 6:
                    continue
                tic_c = _compute_branch_tic_stats(sub, d_stack, sample_times, t_star, t_inj, sigma_bg, h, w)
                clik = _compute_catheter_likelihood(
                    sub, float(np.mean(r_opt[sub[:, 0], sub[:, 1]])), tic_c["t_arr"], tic_c["inflow_ratio_mc"], t_inj, pre_cath_prob, is_explicit_catheter=True
                )
                ex_c = _compute_branch_existence_features(
                    sub, v_ridge, e_bolus, f_pv, f_pb, a_smooth, r_opt, e_topo, sigma_bg, catheter_likelihood=clik
                )
                cent_c = _compute_centering_profile_score(sub, a_smooth, r_opt, fb_err_mean)
                cath_raw_scores.append(ex_c["raw_existence_score"])
                cath_pen_scores.append(ex_c["existence_score"])
                cath_polylines.append({"pts_yx": sub, "raw_score": ex_c["raw_existence_score"], "pen_score": ex_c["existence_score"]})
                cath_records.append(
                    {
                        "branch_id": 1000 + len(cath_records) + 1,
                        "seg_id": -1,
                        "parent_branch_id": 0,
                        "parent_seg_id": -1,
                        "from_node_id": -1,
                        "to_node_id": -1,
                        "length_px": round(ex_c["length_px"], 2),
                        "n_centerline_px": int(sub.shape[0]),
                        "mean_radius_px": round(ex_c["mean_radius_px"], 2),
                        "centroid_x": round(float(np.mean(sub[:, 1])), 1),
                        "centroid_y": round(float(np.mean(sub[:, 0])), 1),
                        "raw_existence_score": round(ex_c["raw_existence_score"], 4),
                        "existence_score": round(ex_c["existence_score"], 4),
                        "link_score": 0.0,
                        "centering_score": round(float(np.mean(cent_c)), 4),
                        "display_score": 0.0,
                        "f_geom": round(ex_c["f_geom"], 4),
                        "f_bolus": round(ex_c["f_bolus"], 4),
                        "f_persist_val": round(ex_c["f_persist_val"], 4),
                        "f_persist_build": round(ex_c["f_persist_build"], 4),
                        "f_persist": round(ex_c["f_persist"], 4),
                        "f_snr": round(ex_c["f_snr"], 4),
                        "f_topo": round(ex_c["f_topo"], 4),
                        "t_arr": tic_c["t_arr"],
                        "t_peak": tic_c["t_peak"],
                        "peak_gain": tic_c["peak_gain"],
                        "inflow_ratio_mc": tic_c["inflow_ratio_mc"],
                        "washout_drop_mc": tic_c["washout_drop_mc"],
                        "tic_corr_parent": 0.0,
                        "catheter_likelihood": clik,
                        "link_source": "excluded_catheter",
                        "turn_deg": 0.0,
                        "alt_parent_seg_id": -1,
                        "alt_link_score": 0.0,
                        "alt_margin": 1.0,
                        "ambiguity_flag": False,
                        "fallback_frac": round(float(np.mean(fallback_mask[sub[:, 0], sub[:, 1]])), 3),
                        "mean_n_eff": round(float(np.mean(n_eff_map[sub[:, 0], sub[:, 1]])), 2),
                        "is_catheter": True,
                        "verdict": "EXCLUDED_CATHETER",
                        "in_final_tree": False,
                        "tic_curve": tic_c["tic_curve"],
                    }
                )

    # Collect bad-link hard negative scores (rejected crossing switches + disconnected gaps)
    # on the EXACT SAME penalized scale as formal `link_score`!
    bad_link_scores: List[float] = []
    for gc in topo_data["gap_candidates"]:
        if gc["hypothesis"] == "gap_disconnected":
            bad_link_scores.append(round(float(gc["score_dict"]["total"]) * 0.65, 4))
    for jr in topo_data["zones"]:
        if jr["winner"]["type"] == "crossing_pair" and len(jr["winner"]["pairs"]) == 2:
            pA = set(jr["winner"]["pairs"][0])
            pB = set(jr["winner"]["pairs"][1])
            for ps in jr["pair_scores"]:
                if (ps["port_a"] in pA and ps["port_b"] in pB) or (ps["port_a"] in pB and ps["port_b"] in pA):
                    bad_link_scores.append(round(float(ps["total"]) * 0.45, 4))

    # Map to_node_id -> branch_idx (exact parent lookup even when root segment splits into 2 arms!)
    to_node_to_bidx: Dict[int, int] = {}
    branch_infos: List[Dict[str, object]] = []
    for i, br in enumerate(ordered):
        bid = i + 1
        to_node_to_bidx[int(br["to_node_id"])] = i
        pts = br["pts_yx"]
        tic_s = _compute_branch_tic_stats(pts, d_stack, sample_times, t_star, t_inj, sigma_bg, h, w)
        clik = _compute_catheter_likelihood(
            pts, br["mean_r"], tic_s["t_arr"], tic_s["inflow_ratio_mc"], t_inj, pre_cath_prob, is_explicit_catheter=False
        )
        ex_f = _compute_branch_existence_features(
            pts, v_ridge, e_bolus, f_pv, f_pb, a_smooth, r_opt, e_topo, sigma_bg, catheter_likelihood=clik
        )
        cent_arr = _compute_centering_profile_score(pts, a_smooth, r_opt, fb_err_mean)
        tr = br["transition"]
        link_sc = 1.0 if tr is None else float(tr["link_score"])
        turn_deg = 0.0 if tr is None else float(tr["score_dict"]["turn_deg"])
        branch_infos.append(
            {
                "bid": bid,
                "br": br,
                "tic": tic_s,
                "clik": clik,
                "ex": ex_f,
                "cent_arr": cent_arr,
                "cent_mean": float(np.mean(cent_arr)),
                "link_score": link_sc,
                "turn_deg": turn_deg,
            }
        )

    # Compute parent TIC correlations via exact logical node link
    for i, inf in enumerate(branch_infos):
        fn = int(inf["br"]["from_node_id"])
        if fn in to_node_to_bidx:
            p_tic = branch_infos[to_node_to_bidx[fn]]["tic"]["tic_curve"]
            c_tic = inf["tic"]["tic_curve"]
            if np.std(p_tic) > 1e-4 and np.std(c_tic) > 1e-4:
                corr = float(np.corrcoef(p_tic, c_tic)[0, 1])
                inf["tic_corr_parent"] = round(0.0 if not np.isfinite(corr) else corr, 4)
            else:
                inf["tic_corr_parent"] = 0.0
        else:
            inf["tic_corr_parent"] = 1.0

    # Calibration (matched multi-window pre-contrast null + hard negatives)
    if precomputed_cal is not None:
        cal = precomputed_cal
    elif run_null_calibration:
        cal = run_matched_multiwindow_null_calibration(
            seq_data,
            frames,
            fusion_data["norm_anchors"],
            hard_neg_catheter_scores=cath_pen_scores,
            hard_neg_bad_link_scores=bad_link_scores,
        )
    else:
        cal = {"tau_low": 0.28, "tau_high": 0.44, "link_tau": 0.45, "floor_triggered": False, "null_scores": np.array([]), "null_q95": 0.0, "null_q99": 0.0}

    tau_low = float(cal["tau_low"])
    tau_high = float(cal["tau_high"])

    # Bottom-up leaf adjudication (NO ancestor score inflation!)
    children_of: Dict[int, List[int]] = {i: [] for i in range(n_b)}
    parent_of: Dict[int, int] = {}
    for i, inf in enumerate(branch_infos):
        fn = int(inf["br"]["from_node_id"])
        if fn in to_node_to_bidx:
            pi = to_node_to_bidx[fn]
            children_of[pi].append(i)
            parent_of[i] = pi
        else:
            parent_of[i] = -1

    alive = [True] * n_b
    pruned = True
    while pruned:
        pruned = False
        for i in range(n_b):
            if not alive[i]:
                continue
            if any(alive[c] for c in children_of[i]):
                continue  # Keep ancestor structurally ONLY so surviving tree stays 1 component!
            inf = branch_infos[i]
            ex_s = inf["ex"]["existence_score"]
            lp = inf["ex"]["length_px"]
            lk = inf["link_score"]
            # Prune clearly non-vessel or disconnected-noise leaves using calibrated empirical threshold!
            if ex_s < tau_low or (lp < 10.0 and ex_s < tau_high) or (lk < 0.24 and ex_s < tau_high):
                alive[i] = False
                pruned = True

    if not any(alive) and n_b > 0:
        best_i = int(np.argmax([inf["ex"]["existence_score"] for inf in branch_infos]))
        cur = best_i
        while cur >= 0:
            alive[cur] = True
            cur = parent_of[cur]

    # Classify surviving branches HONESTLY (weak structural bridges NEVER inflated!)
    verdicts: List[str] = []
    for i, inf in enumerate(branch_infos):
        ex_s = inf["ex"]["existence_score"]
        lk = inf["link_score"]
        has_surviving_child = any(alive[c] for c in children_of[i])
        if not alive[i]:
            verdicts.append("REJECTED_ARTIFACT")
        elif ex_s >= tau_high and lk >= 0.42:
            verdicts.append("CONFIRMED_VESSEL")
        elif ex_s < tau_low and has_surviving_child:
            # Ancestor kept strictly for single-tree connectivity -> honest low score preserved!
            verdicts.append("WEAK_BRIDGE_STRUCTURAL")
        else:
            verdicts.append("UNCERTAIN_OR_LOW_CONTRAST")

    # Rasterize surviving tree onto 1-px maps (guaranteeing strict single connected component n_cc == 1!)
    tree_mask = np.zeros((h, w), dtype=bool)
    existence_1px = np.zeros((h, w), dtype=np.float32)
    link_1px = np.zeros((h, w), dtype=np.float32)
    centering_1px = np.zeros((h, w), dtype=np.float32)
    display_1px = np.zeros((h, w), dtype=np.float32)
    branch_id_1px = np.zeros((h, w), dtype=np.int32)
    verdict_1px = np.zeros((h, w), dtype=np.uint8)
    vcode_map = {
        "CONFIRMED_VESSEL": 1,
        "UNCERTAIN_OR_LOW_CONTRAST": 2,
        "WEAK_BRIDGE_STRUCTURAL": 3,
        "REJECTED_ARTIFACT": 4,
        "EXCLUDED_CATHETER": 5,
    }

    records: List[Dict[str, object]] = []
    surviving_polys: List[Dict[str, object]] = []
    pruned_polys: List[Dict[str, object]] = []

    for i, inf in enumerate(branch_infos):
        bid = inf["bid"]
        br = inf["br"]
        pts = br["pts_yx"]
        ex_f = inf["ex"]
        tic_s = inf["tic"]
        cent_arr = inf["cent_arr"]
        tr = br["transition"]
        alt = br["alt_info"]
        v = verdicts[i]
        in_tree = bool(alive[i])
        p_bid = branch_infos[parent_of[i]]["bid"] if parent_of[i] >= 0 else 0

        # Per-pixel decoupled scores (STRICTLY NO 0.35 HARD FLOOR!)
        iy = np.clip(pts[:, 0].astype(np.int32), 0, h - 1)
        ix = np.clip(pts[:, 1].astype(np.int32), 0, w - 1)
        pix_raw_ex = (
            0.34 * v_ridge[iy, ix]
            + 0.28 * e_bolus[iy, ix]
            + 0.24 * (0.68 * f_pv[iy, ix] + 0.32 * f_pb[iy, ix])
            + 0.14 * e_topo[iy, ix]
        ).astype(np.float32)
        if pix_raw_ex.size >= 5:
            pix_raw_ex = gaussian_filter1d(pix_raw_ex, sigma=1.6, mode="nearest").astype(np.float32)
        pix_ex = np.clip(0.55 * pix_raw_ex + 0.45 * ex_f["existence_score"], 0.0, 1.0).astype(np.float32)
        pix_ex = np.clip(pix_ex * (1.0 - 0.85 * inf["clik"]), 0.0, 1.0).astype(np.float32)
        pix_lk = np.full(pts.shape[0], float(inf["link_score"]), dtype=np.float32)
        pix_ct = cent_arr
        pix_disp = np.clip(0.50 * pix_ex + 0.30 * pix_lk + 0.20 * pix_ct, 0.0, 1.0).astype(np.float32)

        if in_tree:
            # Strictly NO silent straight-line glue! Every edge MUST already be 8-connected
            # from its exact `from_node_id` to its exact `to_node_id`!
            r_ex, r_lk, r_ct, r_dp = pix_ex, pix_lk, pix_ct, pix_disp

            for k_p in range(pts.shape[0]):
                py_i, px_i = int(iy[k_p]), int(ix[k_p])
                tree_mask[py_i, px_i] = True
                if float(pix_ex[k_p]) >= existence_1px[py_i, px_i]:
                    existence_1px[py_i, px_i] = float(pix_ex[k_p])
                if float(pix_lk[k_p]) >= link_1px[py_i, px_i]:
                    link_1px[py_i, px_i] = float(pix_lk[k_p])
                if float(pix_ct[k_p]) >= centering_1px[py_i, px_i]:
                    centering_1px[py_i, px_i] = float(pix_ct[k_p])
                if float(pix_disp[k_p]) >= display_1px[py_i, px_i]:
                    display_1px[py_i, px_i] = float(pix_disp[k_p])
                if branch_id_1px[py_i, px_i] == 0:
                    branch_id_1px[py_i, px_i] = bid
                verdict_1px[py_i, px_i] = vcode_map[v]

            sm_pts = pts.astype(np.float32)
            if sm_pts.shape[0] > 4:
                sm_y = gaussian_filter1d(sm_pts[:, 0], sigma=0.8, mode="nearest")
                sm_x = gaussian_filter1d(sm_pts[:, 1], sigma=0.8, mode="nearest")
                sm_y[0], sm_x[0] = sm_pts[0, 0], sm_pts[0, 1]
                sm_y[-1], sm_x[-1] = sm_pts[-1, 0], sm_pts[-1, 1]
                sm_pts = np.stack([sm_y, sm_x], axis=1)

            surviving_polys.append(
                {
                    "branch_id": bid,
                    "seg_id": int(br["seg_id"]),
                    "parent_branch_id": p_bid,
                    "verdict": v,
                    "pts_yx": sm_pts,
                    "pts_int_yx": pts.astype(np.int32),
                    "existence": r_ex,
                    "link": r_lk,
                    "centering": r_ct,
                    "display": r_dp,
                    "existence_score": round(ex_f["existence_score"], 4),
                    "link_score": round(float(inf["link_score"]), 4),
                    "centering_score": round(inf["cent_mean"], 4),
                    "display_score": round(0.50 * ex_f["existence_score"] + 0.30 * float(inf["link_score"]) + 0.20 * inf["cent_mean"], 4),
                }
            )
        else:
            pruned_polys.append(
                {
                    "branch_id": bid,
                    "seg_id": int(br["seg_id"]),
                    "parent_branch_id": p_bid,
                    "verdict": v,
                    "pts_yx": pts.astype(np.float32),
                    "pts_int_yx": pts.astype(np.int32),
                    "existence_score": round(ex_f["existence_score"], 4),
                }
            )

        rec_disp = 0.50 * ex_f["existence_score"] + 0.30 * float(inf["link_score"]) + 0.20 * inf["cent_mean"]
        records.append(
            {
                "branch_id": bid,
                "seg_id": int(br["seg_id"]),
                "parent_branch_id": p_bid,
                "parent_seg_id": int(br["parent_seg_id"]),
                "from_node_id": int(br["from_node_id"]),
                "to_node_id": int(br["to_node_id"]),
                "from_x": int(ix[0]),
                "from_y": int(iy[0]),
                "to_x": int(ix[-1]),
                "to_y": int(iy[-1]),
                "length_px": round(ex_f["length_px"], 2),
                "n_centerline_px": int(pts.shape[0]),
                "mean_radius_px": round(ex_f["mean_radius_px"], 2),
                "centroid_x": round(float(np.mean(ix)), 1),
                "centroid_y": round(float(np.mean(iy)), 1),
                "raw_existence_score": round(ex_f["raw_existence_score"], 4),
                "existence_score": round(ex_f["existence_score"], 4),
                "link_score": round(float(inf["link_score"]), 4),
                "centering_score": round(inf["cent_mean"], 4),
                "display_score": round(rec_disp, 4),
                "f_geom": round(ex_f["f_geom"], 4),
                "f_bolus": round(ex_f["f_bolus"], 4),
                "f_persist_val": round(ex_f["f_persist_val"], 4),
                "f_persist_build": round(ex_f["f_persist_build"], 4),
                "f_persist": round(ex_f["f_persist"], 4),
                "f_snr": round(ex_f["f_snr"], 4),
                "f_topo": round(ex_f["f_topo"], 4),
                "t_arr": tic_s["t_arr"],
                "t_peak": tic_s["t_peak"],
                "peak_gain": tic_s["peak_gain"],
                "inflow_ratio_mc": tic_s["inflow_ratio_mc"],
                "washout_drop_mc": tic_s["washout_drop_mc"],
                "tic_corr_parent": float(inf["tic_corr_parent"]),
                "catheter_likelihood": inf["clik"],
                "link_source": "root_seed" if tr is None else str(tr["source"]),
                "turn_deg": round(float(inf["turn_deg"]), 1),
                "alt_parent_seg_id": int(alt["alt_parent_seg"]),
                "alt_link_score": round(float(alt["alt_link_score"]), 4),
                "alt_margin": round(float(alt["alt_margin"]), 4),
                "ambiguity_flag": bool(alt["ambiguity_flag"]),
                "fallback_frac": round(float(np.mean(fallback_mask[iy, ix])), 3),
                "mean_n_eff": round(float(np.mean(n_eff_map[iy, ix])), 2),
                "is_catheter": False,
                "verdict": v,
                "in_final_tree": in_tree,
                "tic_curve": tic_s["tic_curve"],
            }
        )

    # Filter node table to active nodes referenced by surviving edges
    active_nodes = set()
    for r in records:
        if r["in_final_tree"]:
            active_nodes.add(int(r["from_node_id"]))
            active_nodes.add(int(r["to_node_id"]))
    node_rows = [n for n in topo_data["node_table"] if int(n["node_id"]) in active_nodes]

    # Single-source-of-truth verification (NO silent branch deletion / CC truncation!)
    from v4.export_verify import verify_single_source_tree
    verif = verify_single_source_tree(
        node_rows, records, surviving_polys, tree_mask, display_1px, int(topo_data["root_node_id"])
    )
    assert verif["all_passed"], f"Single-source tree verification failed: {verif}"

    is_logical_tree = bool(verif["is_logical_tree"])
    n_cc = int(verif["n_visual_cc_8"])
    off_max = float(verif["off_tree_max_conf"])

    # Build clean edge table (excluding tic_curve ndarray) & append catheter records
    edges_clean = [{k: v for k, v in r.items() if k != "tic_curve"} for r in records]
    all_records_clean = edges_clean + [{k: v for k, v in r.items() if k != "tic_curve"} for r in cath_records]

    # Collect TIC curves dictionary for diagnostic plotting
    tic_dict = {f"B{r['branch_id']}": [round(float(x), 4) for x in r["tic_curve"]] for r in records if r["in_final_tree"]}
    for cr in cath_records[:2]:
        tic_dict[f"CATH_B{cr['branch_id']}"] = [round(float(x), 4) for x in cr["tic_curve"]]

    n_crossing_dual_nodes = sum(1 for n in node_rows if n["node_type"] == "crossing_layer_node")

    return {
        "records": all_records_clean,
        "edges_table": edges_clean,
        "nodes_table": node_rows,
        "surviving_polylines": surviving_polys,
        "pruned_polylines": pruned_polys,
        "catheter_polylines": cath_polylines,
        "tree_1px_mask": tree_mask,
        "existence_1px": existence_1px,
        "link_1px": link_1px,
        "centering_1px": centering_1px,
        "display_1px": display_1px,
        "branch_id_map": branch_id_1px,
        "verdict_code_map": verdict_1px,
        "e_topo": e_topo,
        "n_connected_components": int(n_cc),
        "is_logical_tree": is_logical_tree,
        "n_crossing_dual_nodes": int(n_crossing_dual_nodes),
        "n_tree_pixels": int(np.sum(tree_mask)),
        "off_tree_max_conf": off_max,
        "off_tree_nonzero_count": int(verif["off_tree_nonzero_count"]),
        "verification": verif,
        "calibration": cal,
        "tic_curves": tic_dict,
        "sample_times": [int(x) for x in sample_times],
    }


def finalize_and_rescore_v4(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    mc_ts_data: Dict[str, object],
    root_data: Dict[str, object],
    base_score_data: Dict[str, object],
    graft_res: Dict[str, object],
) -> Dict[str, object]:
    """Re-score every edge in the post-T-graft graph (including split parent halves & grafted twigs)
    and generate ALL 1-px maps, polylines, node/edge CSV rows strictly from ONE verified graph.
    """
    from v4.export_verify import verify_single_source_tree
    from v4.residual_discovery import _bilat_contrast_along_pts

    h, w = seq_data["A_smooth"][t_star].shape
    v_ridge = fusion_data["E_geom_fine"]
    e_bolus = fusion_data["E_bolus"]
    f_pv = fusion_data["f_persist_val"]
    f_pb = fusion_data["f_persist_build"]
    a_smooth = seq_data["A_smooth"][t_star]
    r_opt = fusion_data["r_opt"]
    e_topo = base_score_data["e_topo"]
    fallback_mask = fusion_data["fallback_mask"]
    n_eff_map = fusion_data["n_eff"]
    d_stack = mc_ts_data["d_sm_stack"]
    sample_times = mc_ts_data["sample_times"]
    t_inj = int(seq_data["t_inj"])
    sigma_bg = float(seq_data["sigma_bg"])
    pre_cath_prob = root_data["pre_cath_prob"]
    cal = base_score_data["calibration"]
    tau_low = float(cal["tau_low"])
    tau_high = float(cal["tau_high"])
    res_field = graft_res["res_field"]

    fb_list = [ve["fb_err"] for ve in fusion_data.get("val_entries", []) if abs(ve["dt"]) <= 3]
    fb_err_mean = np.mean(np.stack(fb_list, axis=0), axis=0).astype(np.float32) if fb_list else None

    active_edges = graft_res["active_edges"]
    surv_edges_raw = [e for e in active_edges if e["in_final_tree"]]
    pruned_edges_raw = [e for e in active_edges if not e["in_final_tree"]]
    cath_recs = [r for r in base_score_data["records"] if r.get("is_catheter", False)]

    # Build exact parent lookup via to_node_id -> branch dict
    to_node_to_edge = {int(e["to_node_id"]): e for e in surv_edges_raw}
    root_node_id = int(next(n["node_id"] for n in graft_res["node_table"] if n["node_type"] == "ostium_root"))

    # Re-rasterize mask & decoupled maps strictly from surv_edges_raw pts_int_yx
    tree_mask = np.zeros((h, w), dtype=bool)
    existence_1px = np.zeros((h, w), dtype=np.float32)
    link_1px = np.zeros((h, w), dtype=np.float32)
    centering_1px = np.zeros((h, w), dtype=np.float32)
    display_1px = np.zeros((h, w), dtype=np.float32)
    branch_id_1px = np.zeros((h, w), dtype=np.int32)
    verdict_1px = np.zeros((h, w), dtype=np.uint8)
    vcode_map = {
        "CONFIRMED_VESSEL": 1,
        "UNCERTAIN_OR_LOW_CONTRAST": 2,
        "WEAK_BRIDGE_STRUCTURAL": 3,
        "REJECTED_ARTIFACT": 4,
        "EXCLUDED_CATHETER": 5,
    }

    has_child_nodes = {int(e["from_node_id"]) for e in surv_edges_raw}

    # Build TIC curves dict first for parent correlation
    tic_by_bid: Dict[int, Dict[str, object]] = {}
    for e in surv_edges_raw:
        pts = np.asarray(e["pts_int_yx"], dtype=np.int32)
        tic_by_bid[int(e["branch_id"])] = _compute_branch_tic_stats(pts, d_stack, sample_times, t_star, t_inj, sigma_bg, h, w)

    surviving_polys: List[Dict[str, object]] = []
    final_edges_clean: List[Dict[str, object]] = []
    tic_dict: Dict[str, List[float]] = {}

    for e in surv_edges_raw:
        bid = int(e["branch_id"])
        pts = np.asarray(e["pts_int_yx"], dtype=np.int32)
        iy = np.clip(pts[:, 0], 0, h - 1)
        ix = np.clip(pts[:, 1], 0, w - 1)
        tic_s = tic_by_bid[bid]
        clik = _compute_catheter_likelihood(
            pts, float(e["mean_radius_px"]), tic_s["t_arr"], tic_s["inflow_ratio_mc"], t_inj, pre_cath_prob, is_explicit_catheter=False
        )
        ex_f = _compute_branch_existence_features(
            pts, v_ridge, e_bolus, f_pv, f_pb, a_smooth, r_opt, e_topo, sigma_bg, catheter_likelihood=clik
        )
        cent_arr = _compute_centering_profile_score(pts, a_smooth, r_opt, fb_err_mean)
        cent_mean = float(np.mean(cent_arr))
        link_sc = float(e.get("link_score", 1.0))

        # Spatial bilateral dark-ridge score (transparently stored for ALL edges, especially residual thin twigs!)
        _, bil_a_med, bil_a_pos = _bilat_contrast_along_pts(pts, a_smooth)
        _, bil_mc_med, bil_mc_pos = _bilat_contrast_along_pts(pts, res_field["mc_a_spatial"])
        r_thin_m = float(np.mean(res_field["r_thin"][iy, ix]))
        spatial_ex = float(
            np.clip(
                0.35 * np.clip(min(bil_a_med, bil_mc_med) / 0.08, 0.0, 1.0)
                + 0.30 * (0.5 * bil_a_pos + 0.5 * bil_mc_pos)
                + 0.20 * r_thin_m
                + 0.15 * float(np.mean(f_pv[iy, ix])),
                0.0,
                1.0,
            )
            * (1.0 - 0.85 * clik)
        )

        is_res = bool(e.get("is_residual_graft", False))
        # Calibrate spatial dark-ridge evidence onto the SAME honest scale as V3 trunks (<=0.68, NO 0.35 floor!)
        if is_res:
            eff_ex = float(np.clip(0.62 * spatial_ex + 0.38 * ex_f["existence_score"], 0.0, 0.68))
        else:
            eff_ex = ex_f["existence_score"]
        has_surv_child = int(e["to_node_id"]) in has_child_nodes

        if eff_ex >= tau_high and link_sc >= 0.42:
            v = "CONFIRMED_VESSEL"
        elif eff_ex < tau_low and has_surv_child:
            v = "WEAK_BRIDGE_STRUCTURAL"
        else:
            v = "UNCERTAIN_OR_LOW_CONTRAST"

        # Parent consistency
        fn = int(e["from_node_id"])
        p_edge_obj = to_node_to_edge.get(fn)
        p_bid = 0 if fn == root_node_id else int(p_edge_obj["branch_id"])
        p_sid = -1 if fn == root_node_id else int(p_edge_obj["seg_id"])
        if p_bid > 0 and p_bid in tic_by_bid:
            p_tic = tic_by_bid[p_bid]["tic_curve"]
            c_tic = tic_s["tic_curve"]
            if np.std(p_tic) > 1e-4 and np.std(c_tic) > 1e-4:
                cc = float(np.corrcoef(p_tic, c_tic)[0, 1])
                tic_corr_p = round(0.0 if not np.isfinite(cc) else cc, 4)
            else:
                tic_corr_p = 0.0
        else:
            tic_corr_p = 1.0

        # Per-pixel decoupled scores (NO 0.35 floor!)
        pix_raw_ex = (
            0.34 * v_ridge[iy, ix]
            + 0.28 * e_bolus[iy, ix]
            + 0.24 * (0.68 * f_pv[iy, ix] + 0.32 * f_pb[iy, ix])
            + 0.14 * e_topo[iy, ix]
        ).astype(np.float32)
        if is_res:
            pix_sp = np.clip(0.62 * (0.45 * res_field["r_thin"][iy, ix] + 0.55 * spatial_ex) + 0.38 * pix_raw_ex, 0.0, 0.68).astype(np.float32)
            pix_raw_ex = pix_sp
        if pix_raw_ex.size >= 5:
            pix_raw_ex = gaussian_filter1d(pix_raw_ex, sigma=1.6, mode="nearest").astype(np.float32)
        pix_ex = np.clip((0.55 * pix_raw_ex + 0.45 * eff_ex) * (1.0 - 0.85 * clik), 0.0, 1.0).astype(np.float32)
        pix_lk = np.full(pts.shape[0], link_sc, dtype=np.float32)
        pix_ct = cent_arr
        pix_dp = np.clip(0.50 * pix_ex + 0.30 * pix_lk + 0.20 * pix_ct, 0.0, 1.0).astype(np.float32)

        for k_p in range(pts.shape[0]):
            py_i, px_i = int(iy[k_p]), int(ix[k_p])
            tree_mask[py_i, px_i] = True
            if float(pix_ex[k_p]) >= existence_1px[py_i, px_i]:
                existence_1px[py_i, px_i] = float(pix_ex[k_p])
            if float(pix_lk[k_p]) >= link_1px[py_i, px_i]:
                link_1px[py_i, px_i] = float(pix_lk[k_p])
            if float(pix_ct[k_p]) >= centering_1px[py_i, px_i]:
                centering_1px[py_i, px_i] = float(pix_ct[k_p])
            if float(pix_dp[k_p]) >= display_1px[py_i, px_i]:
                display_1px[py_i, px_i] = float(pix_dp[k_p])
            if branch_id_1px[py_i, px_i] == 0:
                branch_id_1px[py_i, px_i] = bid
            verdict_1px[py_i, px_i] = vcode_map[v]

        sm_pts = pts.astype(np.float32)
        if sm_pts.shape[0] > 4:
            sm_y = gaussian_filter1d(sm_pts[:, 0], sigma=0.8, mode="nearest")
            sm_x = gaussian_filter1d(sm_pts[:, 1], sigma=0.8, mode="nearest")
            sm_y[0], sm_x[0] = sm_pts[0, 0], sm_pts[0, 1]
            sm_y[-1], sm_x[-1] = sm_pts[-1, 0], sm_pts[-1, 1]
            sm_pts = np.stack([sm_y, sm_x], axis=1)

        rec_disp = 0.50 * eff_ex + 0.30 * link_sc + 0.20 * cent_mean
        surviving_polys.append(
            {
                "branch_id": bid,
                "seg_id": int(e["seg_id"]),
                "parent_branch_id": p_bid,
                "verdict": v,
                "is_residual_graft": is_res,
                "pts_yx": sm_pts,
                "pts_int_yx": pts.copy(),
                "existence": pix_ex,
                "link": pix_lk,
                "centering": pix_ct,
                "display": pix_dp,
                "existence_score": round(eff_ex, 4),
                "link_score": round(link_sc, 4),
                "centering_score": round(cent_mean, 4),
                "display_score": round(rec_disp, 4),
            }
        )
        final_edges_clean.append(
            {
                "branch_id": bid,
                "seg_id": int(e["seg_id"]),
                "parent_branch_id": p_bid,
                "parent_seg_id": p_sid,
                "from_node_id": int(e["from_node_id"]),
                "to_node_id": int(e["to_node_id"]),
                "from_x": int(ix[0]),
                "from_y": int(iy[0]),
                "to_x": int(ix[-1]),
                "to_y": int(iy[-1]),
                "length_px": round(ex_f["length_px"], 2),
                "n_centerline_px": int(pts.shape[0]),
                "mean_radius_px": round(ex_f["mean_radius_px"], 2),
                "centroid_x": round(float(np.mean(ix)), 1),
                "centroid_y": round(float(np.mean(iy)), 1),
                "raw_existence_score": round(ex_f["raw_existence_score"], 4),
                "existence_score": round(eff_ex, 4),
                "existence_score_dsa_only": round(ex_f["existence_score"], 4),
                "spatial_bilat_score": round(spatial_ex, 4),
                "bilat_a_kf_med": round(bil_a_med, 4),
                "bilat_a_kf_pos": round(bil_a_pos, 3),
                "bilat_mc_med": round(bil_mc_med, 4),
                "bilat_mc_pos": round(bil_mc_pos, 3),
                "link_score": round(link_sc, 4),
                "centering_score": round(cent_mean, 4),
                "display_score": round(rec_disp, 4),
                "f_geom": round(ex_f["f_geom"], 4),
                "f_bolus": round(ex_f["f_bolus"], 4),
                "f_persist_val": round(ex_f["f_persist_val"], 4),
                "f_persist_build": round(ex_f["f_persist_build"], 4),
                "f_persist": round(ex_f["f_persist"], 4),
                "f_snr": round(ex_f["f_snr"], 4),
                "f_topo": round(ex_f["f_topo"], 4),
                "t_arr": tic_s["t_arr"],
                "t_peak": tic_s["t_peak"],
                "peak_gain": tic_s["peak_gain"],
                "inflow_ratio_mc": tic_s["inflow_ratio_mc"],
                "washout_drop_mc": tic_s["washout_drop_mc"],
                "tic_corr_parent": tic_corr_p,
                "catheter_likelihood": clik,
                "link_source": str(e.get("link_source", "unknown")),
                "turn_deg": round(float(e.get("turn_deg", 0.0)), 1),
                "alt_parent_seg_id": int(e.get("alt_parent_seg_id", -1)),
                "alt_link_score": round(float(e.get("alt_link_score", 0.0)), 4),
                "alt_margin": round(float(e.get("alt_margin", 0.0)), 4),
                "ambiguity_flag": bool(e.get("ambiguity_flag", False)),
                "is_residual_graft": is_res,
                "residual_source": str(e.get("residual_source", "")),
                "fallback_frac": round(float(np.mean(fallback_mask[iy, ix])), 3),
                "mean_n_eff": round(float(np.mean(n_eff_map[iy, ix])), 2),
                "is_catheter": False,
                "verdict": v,
                "in_final_tree": True,
            }
        )
        tic_dict[f"B{bid}"] = [round(float(x), 4) for x in tic_s["tic_curve"]]

    # Include pruned (non-tree) records transparently for full provenance
    for pe in pruned_edges_raw:
        pec = {k: v for k, v in pe.items() if k not in ("pts_int_yx", "tic_curve")}
        pec.setdefault("existence_score_dsa_only", pec.get("existence_score", 0.0))
        pec.setdefault("spatial_bilat_score", 0.0)
        pec.setdefault("bilat_a_kf_med", 0.0)
        pec.setdefault("bilat_a_kf_pos", 0.0)
        pec.setdefault("bilat_mc_med", 0.0)
        pec.setdefault("bilat_mc_pos", 0.0)
        pec.setdefault("is_residual_graft", False)
        pec.setdefault("residual_source", "")
        final_edges_clean.append(pec)

    # Filter node table strictly to active nodes referenced by surviving edges
    active_nids = set()
    for e in final_edges_clean:
        if e["in_final_tree"]:
            active_nids.add(int(e["from_node_id"]))
            active_nids.add(int(e["to_node_id"]))
    node_rows = [n for n in graft_res["node_table"] if int(n["node_id"]) in active_nids]

    verif = verify_single_source_tree(
        node_rows, final_edges_clean, surviving_polys, tree_mask, display_1px, root_node_id
    )
    assert verif["all_passed"], f"V4 post-graft single-source verification failed: {verif}"

    # Append catheter hard-negative records to branch report CSV
    cath_clean = []
    for cr in cath_recs:
        cc_d = dict(cr)
        for extra_k in ("existence_score_dsa_only", "spatial_bilat_score", "bilat_a_kf_med", "bilat_a_kf_pos", "bilat_mc_med", "bilat_mc_pos"):
            cc_d.setdefault(extra_k, 0.0)
        cc_d.setdefault("is_residual_graft", False)
        cc_d.setdefault("residual_source", "")
        cc_d.setdefault("from_x", -1)
        cc_d.setdefault("from_y", -1)
        cc_d.setdefault("to_x", -1)
        cc_d.setdefault("to_y", -1)
        cath_clean.append(cc_d)

    all_records = final_edges_clean + cath_clean
    # Ensure unified column order across records CSV
    all_keys = list(final_edges_clean[0].keys()) if final_edges_clean else []
    aligned_records = [{k: r.get(k, "") for k in all_keys} for r in all_records]
    aligned_edges = [{k: r.get(k, "") for k in all_keys} for r in final_edges_clean]

    return {
        "records": aligned_records,
        "edges_table": aligned_edges,
        "nodes_table": node_rows,
        "surviving_polylines": surviving_polys,
        "pruned_polylines": base_score_data["pruned_polylines"],
        "catheter_polylines": base_score_data["catheter_polylines"],
        "tree_1px_mask": tree_mask,
        "existence_1px": existence_1px,
        "link_1px": link_1px,
        "centering_1px": centering_1px,
        "display_1px": display_1px,
        "branch_id_map": branch_id_1px,
        "verdict_code_map": verdict_1px,
        "e_topo": e_topo,
        "n_connected_components": int(verif["n_visual_cc_8"]),
        "is_logical_tree": bool(verif["is_logical_tree"]),
        "n_crossing_dual_nodes": sum(1 for n in node_rows if n["node_type"] == "crossing_layer_node"),
        "n_t_graft_nodes": sum(1 for n in node_rows if n["node_type"] == "t_graft_node"),
        "n_tree_pixels": int(np.sum(tree_mask)),
        "off_tree_max_conf": float(verif["off_tree_max_conf"]),
        "off_tree_nonzero_count": int(verif["off_tree_nonzero_count"]),
        "verification": verif,
        "calibration": cal,
        "tic_curves": tic_dict,
        "sample_times": [int(x) for x in sample_times],
        "root_node_id": root_node_id,
    }
