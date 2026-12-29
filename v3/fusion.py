"""Stage (1): Coarse-to-fine registration and quality-gated robust multi-frame fusion.

Replaces unweighted 7-frame median fusion with per-pixel neighbor quality weighting:
  - forward-backward optical flow error (hard zero above threshold)
  - local registration residual (hard zero above threshold)
  - local vessel orientation consistency (from Hessian principal eigenvector)
  - local vessel radius/scale consistency (from LoG optimal sigma)
  - temporal proximity decay
Uses weighted IRLS (Tukey biweight) fusion with strict keyframe fallback and an
explicit uncertainty/support mask when effective neighbor support N_eff is low.

Also splits construction frames (`build_offsets`) from hold-out validation frames
(`val_offsets`) so tree construction and temporal verification stay independent.
"""

from __future__ import annotations

import sys
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

# Reuse baseline read-only enhancement & sequence loader helpers without modifying them
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from enhancement import (
    clean_background_normalize,
    directional_tophat,
    enhance_contrast_clahe,
    estimate_local_radius,
    make_border_taper,
)
from pipeline import load_dsa_sequence  # strict frames/*.png filter only
from skimage.filters import frangi, meijering, sato


def warp_with_flow(src: np.ndarray, flow: np.ndarray, border_mode: int = cv2.BORDER_REPLICATE) -> np.ndarray:
    """Warp `src` using dense flow `(dx, dy)` defined in destination coordinates."""
    h, w = src.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = (gx + flow[..., 0]).astype(np.float32)
    my = (gy + flow[..., 1]).astype(np.float32)
    return cv2.remap(src.astype(np.float32), mx, my, interpolation=cv2.INTER_LINEAR, borderMode=border_mode)


def compose_flows(flow_a: np.ndarray, flow_b: np.ndarray) -> np.ndarray:
    """Compose flow_a (t0 -> t1) with flow_b (t1 -> t2) to obtain flow (t0 -> t2)."""
    h, w = flow_a.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = (gx + flow_a[..., 0]).astype(np.float32)
    my = (gy + flow_a[..., 1]).astype(np.float32)
    bx = cv2.remap(flow_b[..., 0], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    by = cv2.remap(flow_b[..., 1], mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([flow_a[..., 0] + bx, flow_a[..., 1] + by], axis=-1).astype(np.float32)


def _dog_image(a_smooth: np.ndarray, s_small: float = 2.5, s_large: float = 16.0) -> np.ndarray:
    return (cv2.GaussianBlur(a_smooth, (0, 0), s_small) - cv2.GaussianBlur(a_smooth, (0, 0), s_large)).astype(
        np.float32
    )


def estimate_coarse_shift(target_dog: np.ndarray, source_dog: np.ndarray, max_shift: float = 85.0) -> Tuple[float, float]:
    """Estimate coarse global translation (dx, dy) mapping target coords -> source coords via DoG phaseCorrelate."""
    h, w = target_dog.shape
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(target_dog, source_dog, hann)
    if not (np.isfinite(dx) and np.isfinite(dy)) or abs(dx) > max_shift or abs(dy) > max_shift:
        return 0.0, 0.0
    m = min(64, h // 6, w // 6)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    err0 = float(np.mean(np.abs(target_dog[m : h - m, m : w - m] - source_dog[m : h - m, m : w - m])))
    sh = cv2.remap(source_dog, gx + float(dx), gy + float(dy), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err1 = float(np.mean(np.abs(target_dog[m : h - m, m : w - m] - sh[m : h - m, m : w - m])))
    if err1 < err0 * 0.995 and resp > 0.02:
        return float(dx), float(dy)
    return 0.0, 0.0


def compute_coarse_to_fine_flow(
    target_feat: np.ndarray,
    source_feat: np.ndarray,
    target_dog: np.ndarray | None = None,
    source_dog: np.ndarray | None = None,
    winsize: int = 19,
    levels: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
    use_coarse_shift: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dense Farneback flow mapping target coords -> source coords with optional DoG pan initialization."""
    h, w = target_feat.shape
    dx0, dy0 = 0.0, 0.0
    if use_coarse_shift and target_dog is not None and source_dog is not None:
        dx0, dy0 = estimate_coarse_shift(target_dog, source_dog)

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    if dx0 != 0.0 or dy0 != 0.0:
        src_init = cv2.remap(source_feat, gx + dx0, gy + dy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        src_init = source_feat

    lo = float(min(target_feat.min(), src_init.min()))
    hi = float(max(target_feat.max(), src_init.max()))
    scale = 255.0 / max(hi - lo, 1e-4)
    t_n = np.clip((target_feat - lo) * scale, 0, 255).astype(np.float32)
    s_n = np.clip((src_init - lo) * scale, 0, 255).astype(np.float32)

    dflow = cv2.calcOpticalFlowFarneback(
        t_n,
        s_n,
        None,
        pyr_scale=0.5,
        levels=levels,
        winsize=winsize,
        iterations=3,
        poly_n=poly_n,
        poly_sigma=poly_sigma,
        flags=0,
    ).astype(np.float32)

    base_err = float(np.mean(np.abs(target_feat - src_init)))
    w_pos = warp_with_flow(src_init, dflow)
    err_pos = float(np.mean(np.abs(target_feat - w_pos)))
    if err_pos > base_err:
        w_neg = warp_with_flow(src_init, -dflow)
        err_neg = float(np.mean(np.abs(target_feat - w_neg)))
        if err_neg < err_pos:
            dflow = -dflow
        else:
            dflow = np.zeros_like(dflow)

    full_flow = np.stack([dflow[..., 0] + dx0, dflow[..., 1] + dy0], axis=-1).astype(np.float32)
    warped = warp_with_flow(source_feat, full_flow)
    return full_flow, warped


def preprocess_sequence_v3(frames: np.ndarray) -> Dict[str, object]:
    """Beer-Lambert attenuation, CLAHE, directional top-hat, auto pre-contrast detection,
    and coarse-to-fine respiratory/pan-compensated background subtraction.
    """
    t_cnt, h, w = frames.shape
    A = -np.log(np.clip(frames, 1.0, 255.0) / 255.0).astype(np.float32)

    A_smooth = np.empty_like(A)
    A_dog = np.empty_like(A)
    I_clahe = np.empty_like(A)
    T_spatial = np.empty_like(A)
    A_low_half = np.empty((t_cnt, h // 2, w // 2), dtype=np.float32)
    A_dog_half = np.empty((t_cnt, h // 2, w // 2), dtype=np.float32)

    for t in range(t_cnt):
        A_smooth[t] = cv2.bilateralFilter(A[t], d=5, sigmaColor=0.035, sigmaSpace=2.0)
        A_dog[t] = _dog_image(A_smooth[t])
        I_clahe[t] = enhance_contrast_clahe(frames[t])
        t_lum, _, _ = directional_tophat(A_smooth[t])
        T_spatial[t] = t_lum
        low_full = cv2.GaussianBlur(A_smooth[t], (0, 0), 10.0)
        A_low_half[t] = cv2.resize(low_full, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        A_dog_half[t] = cv2.resize(A_dog[t], (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    # Automatic pre-contrast baseline frame detection using q98.5 of T_spatial
    q98 = np.array([float(np.percentile(T_spatial[t], 98.5)) for t in range(t_cnt)], dtype=np.float32)
    q995 = np.array([float(np.percentile(T_spatial[t], 99.5)) for t in range(t_cnt)], dtype=np.float32)
    n_init = max(6, int(0.12 * t_cnt))
    init_vals = q98[:n_init]
    m0 = float(np.median(init_vals))
    mad0 = float(1.4826 * np.median(np.abs(init_vals - m0)))
    rise_thresh = m0 + max(3.5 * mad0, 0.015)

    t_inj = None
    for t in range(4, t_cnt - 2):
        if q98[t] > rise_thresh and q98[t + 1] > rise_thresh and q98[t + 2] > rise_thresh:
            t_inj = t
            break

    has_clear_baseline = (
        t_inj is not None
        and float(np.max(q98)) > 1.25 * max(m0, 1e-4)
        and t_inj >= 6
    )
    if has_clear_baseline:
        # Leave 1 safety buffer frame before onset so t=t_inj-1 early dye leakage stays out of baseline
        pre_indices = list(range(0, max(5, t_inj - 1)))
    else:
        order = np.argsort(q98)
        n_ref = max(3, int(round(0.10 * t_cnt)))
        pre_indices = sorted(int(i) for i in order[:n_ref])
        t_inj = int(min(max(pre_indices) + 1, t_cnt - 1))

    pre_vals = T_spatial[pre_indices]
    med_pre = float(np.median(pre_vals))
    mad_pre = float(1.4826 * np.median(np.abs(pre_vals - med_pre)))
    p95_pre = float(np.percentile(pre_vals, 95.0))
    sigma_bg = float(max(0.010, min(0.032, max(mad_pre, 0.45 * (p95_pre - med_pre)))))

    # Coarse-to-fine respiratory-phase-matched background subtraction
    D_reg = np.empty_like(A)
    T_pre_reg = np.empty_like(A)
    matched_refs: List[List[int]] = []
    pre_arr = np.asarray(pre_indices, dtype=np.int32)

    for t in range(t_cnt):
        dists = np.array(
            [float(np.mean(np.abs(A_low_half[t] - A_low_half[p]))) for p in pre_indices],
            dtype=np.float32,
        )
        if t in pre_indices and len(pre_indices) >= 4:
            dists[pre_indices.index(t)] = np.inf
        k_match = min(2, len(pre_indices))
        chosen_frames = [int(pre_arr[idx]) for idx in np.argsort(dists)[:k_match]]
        matched_refs.append(chosen_frames)

        a_ref_acc = np.zeros((h, w), dtype=np.float32)
        t_ref_acc = np.zeros((h, w), dtype=np.float32)
        for p in chosen_frames:
            flow_half, _ = compute_coarse_to_fine_flow(
                A_low_half[t],
                A_low_half[p],
                target_dog=A_dog_half[t],
                source_dog=A_dog_half[p],
                winsize=35,
                levels=4,
                poly_n=7,
                poly_sigma=1.5,
                use_coarse_shift=True,
            )
            flow_full = cv2.resize(flow_half, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
            a_ref_acc += warp_with_flow(A_smooth[p], flow_full)
            t_ref_acc += warp_with_flow(T_spatial[p], flow_full)

        a_pre_reg = a_ref_acc / float(k_match)
        t_pre_reg = t_ref_acc / float(k_match)
        raw_diff = A_smooth[t] - a_pre_reg
        bias = cv2.GaussianBlur(raw_diff, (0, 0), 18.0)
        D_reg[t] = np.maximum(0.0, raw_diff - bias)
        T_pre_reg[t] = t_pre_reg

    post_indices = [t for t in range(t_cnt) if t not in pre_indices] or list(range(t_cnt))
    d_p99 = float(np.percentile(D_reg[post_indices], 99.0))
    d_norm_scale = max(d_p99, 6.0 * sigma_bg, 0.15)
    D_reg_norm = np.clip(D_reg / d_norm_scale, 0.0, 1.0).astype(np.float32)

    # Also build flow feature stack once for fast neighborhood/TIC tracking
    flow_feats = np.empty_like(A)
    for t in range(t_cnt):
        ts = T_spatial[t]
        ts_n = ts / (float(np.percentile(ts, 99.5)) + 1e-5)
        a = A_smooth[t]
        a_n = (a - float(np.min(a))) / (float(np.max(a) - np.min(a)) + 1e-5)
        flow_feats[t] = np.clip(0.75 * ts_n + 0.25 * a_n, 0.0, 1.0).astype(np.float32)

    return {
        "A": A,
        "A_smooth": A_smooth,
        "A_dog": A_dog,
        "I_clahe": I_clahe,
        "T_spatial": T_spatial,
        "D_reg": D_reg,
        "D_reg_norm": D_reg_norm,
        "T_pre_reg": T_pre_reg,
        "flow_feats": flow_feats,
        "pre_indices": pre_indices,
        "t_inj": int(t_inj),
        "has_clear_baseline": bool(has_clear_baseline),
        "sigma_bg": sigma_bg,
        "d_norm_scale": d_norm_scale,
        "q98": q98,
        "q995": q995,
        "matched_refs": matched_refs,
    }


def _hessian_orientation_and_scale(img_att_pos: np.ndarray, sigmas: Sequence[float] = (1.0, 1.8, 3.0, 4.5)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate principal vessel tangent angle theta in [0, pi), coherence, and optimal sigma."""
    img = np.asarray(img_att_pos, dtype=np.float32)
    h, w = img.shape
    best_curv = np.full((h, w), -1.0, dtype=np.float32)
    best_theta = np.zeros((h, w), dtype=np.float32)
    best_coh = np.zeros((h, w), dtype=np.float32)
    best_sigma = np.full((h, w), float(sigmas[0]), dtype=np.float32)

    for s in sigmas:
        sf = float(s)
        sm = gaussian_filter(img, sigma=sf, mode="reflect")
        hyy = gaussian_filter(sm, sigma=0.5, order=(2, 0), mode="reflect") * (sf * sf)
        hxy = gaussian_filter(sm, sigma=0.5, order=(1, 1), mode="reflect") * (sf * sf)
        hxx = gaussian_filter(sm, sigma=0.5, order=(0, 2), mode="reflect") * (sf * sf)
        # Eigenvalues of -H (positive across bright positive-attenuation vessel ridges)
        tr = -(hxx + hyy)
        disc = np.sqrt((hxx - hyy) ** 2 + 4.0 * hxy * hxy)
        lam2 = 0.5 * (tr + disc)  # largest cross-vessel curvature
        lam1 = 0.5 * (tr - disc)  # along-vessel curvature
        # Eigenvector of lam1 (tangent direction) is perpendicular to normal of lam2
        # For matrix [[-hxx, -hxy], [-hxy, -hyy]], angle of lam2 eigenvector is 0.5*atan2(-2*hxy, -hxx+hyy)
        normal_ang = 0.5 * np.arctan2(-2.0 * hxy, -(hxx - hyy))
        tan_ang = np.mod(normal_ang + 0.5 * np.pi, np.pi).astype(np.float32)
        coh = np.clip((np.maximum(0.0, lam2) - np.abs(lam1)) / (np.maximum(0.0, lam2) + np.abs(lam1) + 1e-6), 0.0, 1.0)
        better = lam2 > best_curv
        best_curv[better] = lam2[better]
        best_theta[better] = tan_ang[better]
        best_coh[better] = coh[better]
        best_sigma[better] = sf

    return best_theta, best_coh, best_sigma


def _weighted_tukey_fusion(stack: np.ndarray, weights: np.ndarray, keyframe_idx: int = 0) -> np.ndarray:
    """Robust weighted average with 1-step Tukey biweight outlier rejection (keeps bad frames at 0)."""
    # stack: (K, H, W), weights: (K, H, W) with keyframe already having w=1.0
    w = np.maximum(weights, 0.0).astype(np.float32)
    w_sum = np.sum(w, axis=0)
    mu = np.sum(w * stack, axis=0) / np.maximum(w_sum, 1e-6)

    # Compute weighted residual MAD for outlier protection when >=2 effective samples exist
    res = np.abs(stack - mu[None, :, :])
    scale = np.sqrt(np.sum(w * res * res, axis=0) / np.maximum(w_sum, 1e-6))
    scale = np.maximum(scale, 0.025)
    # Tukey biweight cutoff c = 3.2 * scale (protect keyframe index with minimum weight 0.5)
    u = res / (3.2 * scale[None, :, :])
    tukey = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0).astype(np.float32)
    w_rob = w * tukey
    w_rob[keyframe_idx] = np.maximum(w_rob[keyframe_idx], 0.50)

    w_rob_sum = np.sum(w_rob, axis=0)
    fused = np.sum(w_rob * stack, axis=0) / np.maximum(w_rob_sum, 1e-6)
    return fused.astype(np.float32)


def _compute_pair_registration_and_weights(
    t_star: int,
    nb: int,
    seq_data: Dict[str, object],
    ori_star: np.ndarray,
    coh_star: np.ndarray,
    sig_star: np.ndarray,
    ts_star_norm: np.ndarray,
    step_cache: Dict[Tuple[int, int], np.ndarray],
) -> Dict[str, object]:
    """Register frame `nb` onto `t_star` (picking lower-error of direct vs chained flow)
    and compute per-pixel quality weight `w_nb(y, x)` allowing hard zeroing of bad frames.
    """
    flow_feats = seq_data["flow_feats"]
    a_dog = seq_data["A_dog"]
    d_reg = seq_data["D_reg"]
    i_clahe = seq_data["I_clahe"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]
    h, w = flow_feats[t_star].shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dt = nb - t_star

    # Direct coarse-to-fine flow t* -> nb and backward nb -> t*
    u_fwd, _ = compute_coarse_to_fine_flow(
        flow_feats[t_star],
        flow_feats[nb],
        target_dog=a_dog[t_star],
        source_dog=a_dog[nb],
        winsize=17,
        levels=3,
        poly_n=5,
        poly_sigma=1.2,
    )
    u_bwd, _ = compute_coarse_to_fine_flow(
        flow_feats[nb],
        flow_feats[t_star],
        target_dog=a_dog[nb],
        source_dog=a_dog[t_star],
        winsize=17,
        levels=3,
        poly_n=5,
        poly_sigma=1.2,
    )

    # Also test chained step-by-step flow for |dt| >= 2
    flow_source = "direct"
    if abs(dt) >= 2:
        step = 1 if dt > 0 else -1
        cur_f = None
        for k in range(t_star, nb, step):
            nxt = k + step
            if (k, nxt) not in step_cache:
                fk, _ = compute_coarse_to_fine_flow(
                    flow_feats[k],
                    flow_feats[nxt],
                    target_dog=a_dog[k],
                    source_dog=a_dog[nxt],
                    winsize=17,
                    levels=3,
                    poly_n=5,
                    poly_sigma=1.2,
                )
                step_cache[(k, nxt)] = fk
            cur_f = step_cache[(k, nxt)] if cur_f is None else compose_flows(cur_f, step_cache[(k, nxt)])

        w_dir = warp_with_flow(flow_feats[nb], u_fwd)
        w_ch = warp_with_flow(flow_feats[nb], cur_f)
        if float(np.mean(np.abs(flow_feats[t_star] - w_ch))) < float(np.mean(np.abs(flow_feats[t_star] - w_dir))) * 0.97:
            u_fwd = cur_f
            flow_source = "chained"
            # Also chain backward for fair FB error
            cur_b = None
            for k in range(nb, t_star, -step):
                nxt = k - step
                if (k, nxt) not in step_cache:
                    fk, _ = compute_coarse_to_fine_flow(
                        flow_feats[k],
                        flow_feats[nxt],
                        target_dog=a_dog[k],
                        source_dog=a_dog[nxt],
                        winsize=17,
                        levels=3,
                        poly_n=5,
                        poly_sigma=1.2,
                    )
                    step_cache[(k, nxt)] = fk
                cur_b = step_cache[(k, nxt)] if cur_b is None else compose_flows(cur_b, step_cache[(k, nxt)])
            u_bwd = cur_b

    # 1. Forward-backward error
    ubx = cv2.remap(u_bwd[..., 0], gx + u_fwd[..., 0], gy + u_fwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    uby = cv2.remap(u_bwd[..., 1], gx + u_fwd[..., 0], gy + u_fwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.sqrt((u_fwd[..., 0] + ubx) ** 2 + (u_fwd[..., 1] + uby) ** 2).astype(np.float32)
    w_fb = np.where(fb_err <= 3.0, np.exp(-(fb_err ** 2) / (2.0 * 1.35 * 1.35)), 0.0).astype(np.float32)

    # 2. Local registration residual (7x7 box mean)
    w_feat = warp_with_flow(flow_feats[nb], u_fwd)
    res_raw = np.abs(flow_feats[t_star] - w_feat)
    res_loc = cv2.blur(res_raw, (7, 7)).astype(np.float32)
    w_res = np.where(res_loc <= 0.145, np.exp(-(np.maximum(0.0, res_loc - 0.038) ** 2) / (2.0 * 0.052 * 0.052)), 0.0).astype(
        np.float32
    )

    # 3. Local vessel orientation & radius consistency on strong ridge pixels
    ts_nb = np.maximum(0.0, t_spatial[nb] - 0.65 * t_pre_reg[nb]).astype(np.float32)
    ori_nb, coh_nb, sig_nb = _hessian_orientation_and_scale(ts_nb)
    w_ori_nb = warp_with_flow(ori_nb, u_fwd)
    w_coh_nb = warp_with_flow(coh_nb, u_fwd)
    w_sig_nb = warp_with_flow(sig_nb, u_fwd)
    w_ts_nb_norm = warp_with_flow(ts_nb / (float(np.percentile(ts_nb, 99.5)) + 1e-5), u_fwd)

    # Orientation difference modulo pi in [0, pi/2]
    d_ang = np.abs(ori_star - w_ori_nb)
    d_ang = np.minimum(d_ang, np.pi - d_ang)
    vessel_both = (ts_star_norm > 0.18) & (w_ts_nb_norm > 0.18) & (coh_star > 0.25) & (w_coh_nb > 0.25)
    cos_sq = np.cos(d_ang) ** 2
    # Hard zero when orientation diverges > 38 deg on clear co-located vessels
    w_ori = np.where(vessel_both, np.where(d_ang <= np.deg2rad(38.0), cos_sq, 0.0), 1.0).astype(np.float32)

    # Radius ratio consistency
    log_rr = np.abs(np.log((sig_star + 0.6) / (w_sig_nb + 0.6)))
    w_rad = np.where(
        vessel_both,
        np.where(log_rr <= np.log(2.0), np.exp(-(log_rr ** 2) / (2.0 * 0.45 * 0.45)), 0.0),
        1.0,
    ).astype(np.float32)

    # 4. Global motion-snap damping (penalize huge systolic snap frames where local warps stretch vessels)
    disp_mag = np.sqrt(u_fwd[..., 0] ** 2 + u_fwd[..., 1] ** 2)
    disp_p90 = float(np.percentile(disp_mag, 90.0))
    w_disp = float(np.where(disp_p90 <= 22.0, np.exp(-(max(0.0, disp_p90 - 8.0) ** 2) / (2.0 * 11.0 * 11.0)), 0.0))

    # 5. Temporal proximity
    w_dt = float(np.exp(-(dt * dt) / (2.0 * 2.1 * 2.1)))

    w_nb = (w_dt * w_disp * w_fb * w_res * w_ori * w_rad).astype(np.float32)
    # Hard zero tiny noisy weights so bad frames truly contribute ZERO
    w_nb = np.where(w_nb >= 0.08, w_nb, 0.0).astype(np.float32)

    # Warp data layers
    wd = warp_with_flow(d_reg[nb], u_fwd)
    wcl = warp_with_flow(i_clahe[nb], u_fwd)
    wts = warp_with_flow(ts_nb, u_fwd)

    # Mask valid frame interior (prevent border-replicated padding from counting as real support)
    in_bounds = (
        (gx + u_fwd[..., 0] >= 1.0)
        & (gx + u_fwd[..., 0] <= w - 2.0)
        & (gy + u_fwd[..., 1] >= 1.0)
        & (gy + u_fwd[..., 1] <= h - 2.0)
    )
    w_nb = np.where(in_bounds, w_nb, 0.0).astype(np.float32)

    vessel_mask = ts_star_norm > 0.22
    stats = {
        "nb": int(nb),
        "dt": int(dt),
        "flow_source": flow_source,
        "disp_med": round(float(np.median(disp_mag)), 2),
        "disp_p90": round(disp_p90, 2),
        "fb_med": round(float(np.median(fb_err)), 3),
        "fb_p90": round(float(np.percentile(fb_err, 90.0)), 3),
        "res_mean": round(float(np.mean(res_loc)), 4),
        "w_disp_factor": round(w_disp, 3),
        "mean_w_all": round(float(np.mean(w_nb)), 4),
        "mean_w_vessel": round(float(np.mean(w_nb[vessel_mask])) if np.any(vessel_mask) else 0.0, 4),
        "pct_zeroed_all": round(float(np.mean(w_nb == 0.0) * 100.0), 1),
        "pct_zeroed_vessel": round(float(np.mean(w_nb[vessel_mask] == 0.0) * 100.0) if np.any(vessel_mask) else 100.0, 1),
    }

    return {
        "nb": int(nb),
        "dt": int(dt),
        "flow": u_fwd,
        "fb_err": fb_err,
        "res_loc": res_loc,
        "w_nb": w_nb,
        "wd": wd,
        "wcl": wcl,
        "wts": wts,
        "stats": stats,
    }


def compute_quality_gated_fusion(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    build_offsets: Sequence[int] = (-2, -1, 0, 1, 2),
    val_offsets: Sequence[int] = (-4, -3, 3, 4),
    norm_anchors: Dict[str, object] | None = None,
    min_eff_support: float = 0.60,
    compute_enhancement_details: bool = True,
) -> Dict[str, object]:
    """Compute quality-gated robust fusion on `build_offsets` and independent hold-out
    evidence on `val_offsets` (never mixed into the construction fused images).
    """
    t_cnt, h, w = frames.shape
    full_sigmas = (0.8, 1.15, 1.6, 2.2, 3.0, 4.0, 5.2)
    sigma_bg = float(seq_data["sigma_bg"])
    d_reg = seq_data["D_reg"]
    i_clahe = seq_data["I_clahe"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]

    ts_star = np.maximum(0.0, t_spatial[t_star] - 0.65 * t_pre_reg[t_star]).astype(np.float32)
    ts_star_norm = ts_star / (float(np.percentile(ts_star, 99.5)) + 1e-5)
    ori_star, coh_star, sig_star = _hessian_orientation_and_scale(ts_star)

    step_cache: Dict[Tuple[int, int], np.ndarray] = {}
    build_stack_d = [d_reg[t_star]]
    build_stack_cl = [i_clahe[t_star]]
    build_stack_ts = [ts_star]
    build_weights = [np.ones((h, w), dtype=np.float32)]

    build_stats: List[Dict[str, object]] = [
        {
            "nb": int(t_star),
            "dt": 0,
            "role": "keyframe",
            "flow_source": "identity",
            "disp_med": 0.0,
            "disp_p90": 0.0,
            "fb_med": 0.0,
            "fb_p90": 0.0,
            "res_mean": 0.0,
            "w_disp_factor": 1.0,
            "mean_w_all": 1.0,
            "mean_w_vessel": 1.0,
            "pct_zeroed_all": 0.0,
            "pct_zeroed_vessel": 0.0,
        }
    ]
    val_stats: List[Dict[str, object]] = []
    val_entries: List[Dict[str, object]] = []
    build_flows: Dict[int, np.ndarray] = {}
    build_w_maps: Dict[int, np.ndarray] = {}

    for dt in build_offsets:
        nb = t_star + int(dt)
        if dt == 0 or not (0 <= nb < t_cnt):
            continue
        pack = _compute_pair_registration_and_weights(
            t_star, nb, seq_data, ori_star, coh_star, sig_star, ts_star_norm, step_cache
        )
        st = dict(pack["stats"])
        st["role"] = "build"
        build_stats.append(st)
        build_stack_d.append(pack["wd"])
        build_stack_cl.append(pack["wcl"])
        build_stack_ts.append(pack["wts"])
        build_weights.append(pack["w_nb"])
        build_flows[int(nb)] = pack["flow"]
        build_w_maps[int(nb)] = pack["w_nb"]

    for dt in val_offsets:
        nb = t_star + int(dt)
        if dt == 0 or not (0 <= nb < t_cnt):
            continue
        pack = _compute_pair_registration_and_weights(
            t_star, nb, seq_data, ori_star, coh_star, sig_star, ts_star_norm, step_cache
        )
        st = dict(pack["stats"])
        st["role"] = "holdout_val"
        val_stats.append(st)
        val_entries.append(pack)

    # Effective neighbor support (excluding keyframe itself!)
    nbr_weights_arr = np.stack(build_weights[1:], axis=0) if len(build_weights) > 1 else np.zeros((1, h, w), dtype=np.float32)
    n_eff = np.sum(nbr_weights_arr, axis=0).astype(np.float32)
    fallback_mask = n_eff < float(min_eff_support)

    # Robust Tukey-biweight weighted fusion across build frames
    w_arr = np.stack(build_weights, axis=0)
    fused_d = _weighted_tukey_fusion(np.stack(build_stack_d, axis=0), w_arr, keyframe_idx=0)
    fused_cl = _weighted_tukey_fusion(np.stack(build_stack_cl, axis=0), w_arr, keyframe_idx=0)
    fused_ts = _weighted_tukey_fusion(np.stack(build_stack_ts, axis=0), w_arr, keyframe_idx=0)

    # Strict fallback to keyframe t* where effective neighbor support is insufficient
    mc_d = np.where(fallback_mask, d_reg[t_star], fused_d).astype(np.float32)
    mc_cl = np.where(fallback_mask, i_clahe[t_star], fused_cl).astype(np.float32)
    mc_ts = np.where(fallback_mask, ts_star, fused_ts).astype(np.float32)

    # Also compute single-frame keyframe-only ridge response so brief/thin twigs are never erased by fusion!
    border_w = make_border_taper(h, w, margin=6, floor=0.05)
    if norm_anchors is None:
        d_scale = max(float(np.percentile(mc_d, 99.2)), 5.0 * sigma_bg, 0.12)
    else:
        d_scale = float(norm_anchors["d_scale"])

    d_n = np.clip(mc_d / d_scale, 0.0, 1.0).astype(np.float32)
    img_dark = np.clip(0.60 * (1.0 - d_n) + 0.40 * mc_cl, 0.0, 1.0).astype(np.float32)

    d_kf_n = np.clip(d_reg[t_star] / d_scale, 0.0, 1.0).astype(np.float32)
    img_dark_kf = np.clip(0.60 * (1.0 - d_kf_n) + 0.40 * i_clahe[t_star], 0.0, 1.0).astype(np.float32)

    vf_raw = frangi(img_dark, sigmas=full_sigmas, alpha=0.5, beta=0.5, black_ridges=True, mode="reflect").astype(np.float32) * border_w
    vs_raw = sato(img_dark, sigmas=full_sigmas, black_ridges=True, mode="reflect").astype(np.float32) * border_w
    vm_raw = meijering(img_dark, sigmas=full_sigmas, black_ridges=True, mode="reflect").astype(np.float32) * border_w

    # Fine-scale keyframe-only Meijering boost preserves briefly opacified crisp 1-2 px twigs
    vm_kf_fine = meijering(img_dark_kf, sigmas=(0.7, 1.1, 1.6), black_ridges=True, mode="reflect").astype(np.float32) * border_w
    sigma_opt, r_opt = estimate_local_radius(img_dark, sigmas=full_sigmas)

    a_f = norm_anchors["frangi"] if norm_anchors is not None else None
    a_s = norm_anchors["sato"] if norm_anchors is not None else None
    a_m = norm_anchors["meijering"] if norm_anchors is not None else None
    a_mkf = norm_anchors["meijering_kf"] if norm_anchors is not None else None
    a_b = norm_anchors["bolus"] if norm_anchors is not None else None
    a_bkf = norm_anchors["bolus_kf"] if norm_anchors is not None else None

    vf_n, anc_f = clean_background_normalize(vf_raw, bg_quantile=86.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_f)
    vs_n, anc_s = clean_background_normalize(vs_raw, bg_quantile=86.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_s)
    vm_n, anc_m = clean_background_normalize(vm_raw, bg_quantile=86.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_m)
    vm_kf_n, anc_mkf = clean_background_normalize(vm_kf_fine, bg_quantile=88.0, hi_quantile=99.5, bg_mult=1.15, half_sat=0.45, anchors=a_mkf)

    v_ridge = np.clip(0.42 * vs_n + 0.35 * vf_n + 0.23 * vm_n, 0.0, 1.0).astype(np.float32)

    bolus_raw = (0.65 * mc_d + 0.35 * mc_ts).astype(np.float32)
    e_bolus, anc_b = clean_background_normalize(bolus_raw, bg_quantile=84.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_b)
    bolus_kf_raw = (0.65 * d_reg[t_star] + 0.35 * ts_star).astype(np.float32)
    e_bolus_kf, anc_bkf = clean_background_normalize(bolus_kf_raw, bg_quantile=85.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.42, anchors=a_bkf)

    # Independent hold-out temporal persistence score (STRICTER contrast-relative threshold so it doesn't saturate at 1.0!)
    # Check both: (a) build-window soft consistency (only for baseline ablation parity) and
    # (b) strict hold-out validation frames `val_entries` (relative to local keyframe peak contrast!)
    val_w_sum = np.zeros((h, w), dtype=np.float32)
    val_hit_sum = np.zeros((h, w), dtype=np.float32)
    val_corr_sum = np.zeros((h, w), dtype=np.float32)
    local_d_ref = np.maximum(d_reg[t_star], 0.05)
    local_ts_ref = np.maximum(ts_star, 0.035)
    # Use soft validation weight (only FB+res, without crushing valid fading frames)
    for pack in val_entries:
        wv = np.where(pack["fb_err"] <= 3.0, np.exp(-(pack["fb_err"] ** 2) / (2.0 * 1.6 * 1.6)), 0.0).astype(np.float32)
        wv *= np.where(pack["res_loc"] <= 0.16, np.exp(-(np.maximum(0.0, pack["res_loc"] - 0.04) ** 2) / (2.0 * 0.06 * 0.06)), 0.0).astype(np.float32)
        wv = np.where(wv >= 0.08, wv, 0.0).astype(np.float32)
        # Strict relative persistence: neighbor retains >= 55% of keyframe contrast (no 3x3 max dilation cheat!)
        wd_r = np.clip(pack["wd"] / local_d_ref, 0.0, 1.3)
        wts_r = np.clip(pack["wts"] / local_ts_ref, 0.0, 1.3)
        # Require BOTH signal strength AND presence above background noise floor
        snr_ok = (pack["wd"] > max(0.045, 1.8 * sigma_bg)) & (pack["wts"] > max(0.030, 1.2 * sigma_bg))
        rel_sc = np.minimum(wd_r, wts_r)
        hit = np.where(snr_ok, np.clip((rel_sc - 0.25) / 0.70, 0.0, 1.0), 0.0).astype(np.float32)
        val_w_sum += wv
        val_hit_sum += wv * hit
        val_corr_sum += wv * np.clip(rel_sc, 0.0, 1.0)

    n_eff_val = val_w_sum.astype(np.float32)
    f_persist_val = np.where(n_eff_val >= 0.20, val_hit_sum / np.maximum(val_w_sum, 1e-6), 0.0).astype(np.float32)

    # Also compute unweighted/tight build-window persistence (for fine-branch support)
    b_w_sum = np.zeros((h, w), dtype=np.float32)
    b_hit_sum = np.zeros((h, w), dtype=np.float32)
    for k_idx in range(1, len(build_weights)):
        wb = build_weights[k_idx]
        wd_r = np.clip(build_stack_d[k_idx] / local_d_ref, 0.0, 1.25)
        wts_r = np.clip(build_stack_ts[k_idx] / local_ts_ref, 0.0, 1.25)
        snr_ok = (build_stack_d[k_idx] > max(0.045, 1.8 * sigma_bg)) & (build_stack_ts[k_idx] > max(0.030, 1.2 * sigma_bg))
        hit = np.where(snr_ok, np.clip((np.minimum(wd_r, wts_r) - 0.25) / 0.70, 0.0, 1.0), 0.0).astype(np.float32)
        b_w_sum += wb
        b_hit_sum += wb * hit
    f_persist_build = np.where(b_w_sum >= 0.15, b_hit_sum / np.maximum(b_w_sum, 1e-6), 0.0).astype(np.float32)

    # Blended hold-out-heavy persistence for scoring (explicitly tracked separately!)
    e_temp_strict = np.where(
        n_eff_val >= 0.25,
        0.70 * f_persist_val + 0.30 * f_persist_build,
        0.55 * f_persist_build,
    ).astype(np.float32)

    # Clean vesselness for construction (preserves crisp thin twigs via keyframe boost where support is low)
    support_conf = np.clip(n_eff / 1.8, 0.0, 1.0).astype(np.float32)
    # In construction field, keep fused SNR on trunks AND preserve sharp transient thin twigs from keyframe
    v_fine_preserve = np.clip(np.maximum(v_ridge, 0.72 * vm_kf_n * np.sqrt(e_bolus_kf)), 0.0, 1.0).astype(np.float32)
    s_raw = (np.sqrt(np.clip(v_fine_preserve * np.maximum(e_bolus, 0.75 * e_bolus_kf), 0.0, 1.0)) * (0.45 + 0.55 * np.maximum(f_persist_build, support_conf * 0.4))).astype(np.float32)
    if norm_anchors is None:
        pos_s = s_raw[s_raw > 0.05]
        s_scale = max(float(np.percentile(pos_s, 98.8)) if pos_s.size > 32 else 0.75, 0.25)
    else:
        s_scale = float(norm_anchors["s_scale"])
    s_vessel = np.clip(s_raw / s_scale, 0.0, 1.0).astype(np.float32)

    # Also compute a baseline-comparable fused vesselness (without fine boost) for Stage A ablation
    s_raw_a = (np.sqrt(np.clip(v_ridge * e_bolus, 0.0, 1.0)) * (0.35 + 0.65 * e_temp_strict)).astype(np.float32)
    s_vessel_fused_only = np.clip(s_raw_a / max(s_scale, 0.25), 0.0, 1.0).astype(np.float32)

    # Compute local motion vector field from immediate reliable neighbors (t*-1, t*+1) for junction motion coherence
    vx_acc = np.zeros((h, w), dtype=np.float32)
    vy_acc = np.zeros((h, w), dtype=np.float32)
    vw_acc = np.zeros((h, w), dtype=np.float32)
    for dt_m in (-1, 1):
        nb_m = t_star + dt_m
        if nb_m in build_flows:
            fm = build_flows[nb_m] * float(dt_m)  # consistent temporal velocity sign d(pos)/dt
            wm = build_w_maps[nb_m]
            vx_acc += wm * fm[..., 0]
            vy_acc += wm * fm[..., 1]
            vw_acc += wm
    local_vel = np.stack(
        [vx_acc / np.maximum(vw_acc, 1e-6), vy_acc / np.maximum(vw_acc, 1e-6)],
        axis=-1,
    ).astype(np.float32)
    local_vel_valid = (vw_acc >= 0.15)

    out_anchors = {
        "d_scale": d_scale,
        "s_scale": s_scale,
        "frangi": anc_f,
        "sato": anc_s,
        "meijering": anc_m,
        "meijering_kf": anc_mkf,
        "bolus": anc_b,
        "bolus_kf": anc_bkf,
    }

    enh_details = {}
    if compute_enhancement_details:
        # Also store baseline unweighted median over [-3..+3] for direct side-by-side visual comparison!
        raw_d_list, raw_cl_list, raw_ts_list = [], [], []
        for dt_u in range(-3, 4):
            nb_u = t_star + dt_u
            if not (0 <= nb_u < t_cnt):
                continue
            if dt_u == 0:
                raw_d_list.append(d_reg[nb_u])
                raw_cl_list.append(i_clahe[nb_u])
                raw_ts_list.append(ts_star)
            else:
                uf_u, _ = compute_coarse_to_fine_flow(
                    seq_data["flow_feats"][t_star], seq_data["flow_feats"][nb_u], winsize=17, levels=3, use_coarse_shift=False
                )
                raw_d_list.append(warp_with_flow(d_reg[nb_u], uf_u))
                raw_cl_list.append(warp_with_flow(i_clahe[nb_u], uf_u))
                raw_ts_list.append(warp_with_flow(np.maximum(0.0, t_spatial[nb_u] - 0.65 * t_pre_reg[nb_u]), uf_u))
        enh_details = {
            "frangi": vf_n,
            "sato": vs_n,
            "meijering": vm_n,
            "meijering_kf_fine": vm_kf_n,
            "v_ensemble": v_ridge,
            "v_fine_preserve": v_fine_preserve,
            "mc_d": mc_d,
            "mc_cl": mc_cl,
            "mc_ts": mc_ts,
            "img_dark": img_dark,
            "unweighted_med_d": np.median(np.stack(raw_d_list, axis=0), axis=0).astype(np.float32),
            "unweighted_med_cl": np.median(np.stack(raw_cl_list, axis=0), axis=0).astype(np.float32),
            "unweighted_med_ts": np.median(np.stack(raw_ts_list, axis=0), axis=0).astype(np.float32),
        }

    return {
        "E_geom": v_ridge,
        "E_geom_fine": v_fine_preserve,
        "E_bolus": e_bolus,
        "E_bolus_kf": e_bolus_kf,
        "E_temp": e_temp_strict,
        "f_persist_val": f_persist_val,
        "f_persist_build": f_persist_build,
        "S_vessel": s_vessel,
        "S_vessel_fused_only": s_vessel_fused_only,
        "mc_d": mc_d,
        "mc_clahe": mc_cl,
        "mc_ts": mc_ts,
        "n_eff": n_eff,
        "n_eff_val": n_eff_val,
        "fallback_mask": fallback_mask,
        "support_conf": support_conf,
        "ori_star": ori_star,
        "coh_star": coh_star,
        "r_opt": r_opt,
        "sigma_opt": sigma_opt,
        "local_vel": local_vel,
        "local_vel_valid": local_vel_valid,
        "build_stats": build_stats,
        "val_stats": val_stats,
        "build_w_maps": build_w_maps,
        "build_flows": build_flows,
        "val_entries": val_entries,
        "norm_anchors": out_anchors,
        "enhancement_details": enh_details,
    }
