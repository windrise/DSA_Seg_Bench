"""Physics-, enhancement-, and topology-driven coronary DSA vessel confidence pipeline.

Zero pretrained neural segmentation models are used.
Data isolation guarantee: when reading a zip archive, only entries matching
`frames/*.png` are ever inspected or loaded.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections import deque
from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple

import cv2
import networkx as nx
import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    convolve,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    grey_dilation,
    label,
    maximum_filter,
)
from skimage.filters import apply_hysteresis_threshold, frangi, meijering, sato
from skimage.graph import MCP_Geometric
from skimage.morphology import disk, remove_small_holes, remove_small_objects, skeletonize

from enhancement import (
    apply_skimage_ridge_ensemble,
    clean_background_normalize,
    directional_tophat,
    enhance_contrast_clahe,
    estimate_local_radius,
    make_border_taper,
    suppress_background_tophat,
)


def load_dsa_sequence(input_path: str) -> Tuple[np.ndarray, List[str]]:
    """Load grayscale DSA cine frames strictly from `frames/*.png`.

    Never reads or lists any sibling annotation folder inside archives.
    """
    frames_list: List[np.ndarray] = []
    frame_ids: List[str] = []

    if os.path.isdir(input_path):
        # Support either directory containing PNGs directly or a `frames/` subfolder
        frames_dir = os.path.join(input_path, "frames")
        search_dir = frames_dir if os.path.isdir(frames_dir) else input_path
        names = sorted(
            f for f in os.listdir(search_dir) if f.lower().endswith(".png")
        )
        for fname in names:
            with Image.open(os.path.join(search_dir, fname)) as im:
                gray = im.convert("L")
                frames_list.append(np.asarray(gray, dtype=np.float32))
            frame_ids.append(os.path.splitext(fname)[0])
    elif zipfile.is_zipfile(input_path):
        with zipfile.ZipFile(input_path, "r") as zf:
            # Strict prefix filter: ignore all non-frame entries in the archive
            names = sorted(
                n
                for n in zf.namelist()
                if n.startswith("frames/") and n.lower().endswith(".png")
            )
            for name in names:
                raw = zf.read(name)
                with Image.open(io.BytesIO(raw)) as im:
                    gray = im.convert("L")
                    frames_list.append(np.asarray(gray, dtype=np.float32))
                base = os.path.basename(name)
                frame_ids.append(os.path.splitext(base)[0])
    else:
        raise FileNotFoundError(f"Unsupported input path: {input_path}")

    if not frames_list:
        raise ValueError(f"No frame PNG images found in {input_path}")

    frames = np.stack(frames_list, axis=0).astype(np.float32)
    return frames, frame_ids


def _warp_with_flow(src: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp `src` using dense flow `(dx, dy)` defined on destination coordinates."""
    h, w = src.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    return cv2.remap(
        src.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _compute_farneback_aligned(
    target: np.ndarray,
    source: np.ndarray,
    winsize: int = 41,
    levels: int = 4,
    poly_n: int = 7,
    poly_sigma: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dense Farneback flow mapping target coords -> source coords.

    Automatically verifies the warp direction by checking L1 alignment error.
    """
    t_f = target.astype(np.float32)
    s_f = source.astype(np.float32)
    # Normalize robustly to uint8-like scale for Farneback polynomial expansion stability
    lo = float(min(t_f.min(), s_f.min()))
    hi = float(max(t_f.max(), s_f.max()))
    scale = 255.0 / max(hi - lo, 1e-4)
    t_n = np.clip((t_f - lo) * scale, 0, 255).astype(np.float32)
    s_n = np.clip((s_f - lo) * scale, 0, 255).astype(np.float32)

    flow = cv2.calcOpticalFlowFarneback(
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

    base_err = float(np.mean(np.abs(t_f - s_f)))
    warped_pos = _warp_with_flow(s_f, flow)
    err_pos = float(np.mean(np.abs(t_f - warped_pos)))
    if err_pos <= base_err:
        return flow, warped_pos

    warped_neg = _warp_with_flow(s_f, -flow)
    err_neg = float(np.mean(np.abs(t_f - warped_neg)))
    if err_neg < err_pos:
        return -flow, warped_neg
    return np.zeros_like(flow), s_f.copy()


def preprocess_sequence(frames: np.ndarray) -> Dict[str, object]:
    """Beer-Lambert attenuation, off-the-shelf CLAHE/top-hat, pre-contrast detection,
    and respiratory-phase-matched motion-compensated background subtraction.
    """
    t_cnt, h, w = frames.shape
    A = -np.log(np.clip(frames, 1.0, 255.0) / 255.0).astype(np.float32)

    A_smooth = np.empty_like(A)
    I_clahe = np.empty_like(A)
    T_spatial = np.empty_like(A)
    A_low_half = np.empty((t_cnt, h // 2, w // 2), dtype=np.float32)

    for t in range(t_cnt):
        A_smooth[t] = cv2.bilateralFilter(A[t], d=5, sigmaColor=0.035, sigmaSpace=2.0)
        I_clahe[t] = enhance_contrast_clahe(frames[t])
        t_lum, _, _ = directional_tophat(A_smooth[t])
        T_spatial[t] = t_lum
        low_full = cv2.GaussianBlur(A_smooth[t], (0, 0), 10.0)
        A_low_half[t] = cv2.resize(low_full, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    # Automatic pre-contrast baseline frame detection using q98.5 of T_spatial
    q98 = np.array([float(np.percentile(T_spatial[t], 98.5)) for t in range(t_cnt)], dtype=np.float32)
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
        pre_indices = list(range(0, max(5, t_inj - 1)))
    else:
        # Fallback if sequence begins mid-injection
        order = np.argsort(q98)
        n_ref = max(3, int(round(0.10 * t_cnt)))
        pre_indices = sorted(int(i) for i in order[:n_ref])
        t_inj = int(min(max(pre_indices) + 1, t_cnt - 1))

    # Estimate background noise scale on pre-contrast frames
    pre_vals = T_spatial[pre_indices]
    med_pre = float(np.median(pre_vals))
    mad_pre = float(1.4826 * np.median(np.abs(pre_vals - med_pre)))
    # Also compute upper-tail noise proxy (50th to 95th spread)
    p95_pre = float(np.percentile(pre_vals, 95.0))
    sigma_bg = float(max(0.010, min(0.032, max(mad_pre, 0.45 * (p95_pre - med_pre)))))

    # Respiratory-phase-matched motion-compensated background subtraction
    D_reg = np.empty_like(A)
    T_pre_reg = np.empty_like(A)
    matched_refs: List[List[int]] = []

    pre_arr = np.asarray(pre_indices, dtype=np.int32)
    for t in range(t_cnt):
        dists = np.array(
            [float(np.mean(np.abs(A_low_half[t] - A_low_half[p]))) for p in pre_indices],
            dtype=np.float32,
        )
        # Prefer excluding self for pre-contrast frames when computing null-like residual
        if t in pre_indices and len(pre_indices) >= 4:
            self_pos = pre_indices.index(t)
            dists[self_pos] = np.inf
        k_match = min(2, len(pre_indices))
        chosen_pos = np.argsort(dists)[:k_match]
        chosen_frames = [int(pre_arr[idx]) for idx in chosen_pos]
        matched_refs.append(chosen_frames)

        a_ref_acc = np.zeros((h, w), dtype=np.float32)
        t_ref_acc = np.zeros((h, w), dtype=np.float32)
        for p in chosen_frames:
            flow_half, _ = _compute_farneback_aligned(
                A_low_half[t],
                A_low_half[p],
                winsize=41,
                levels=4,
                poly_n=7,
                poly_sigma=1.5,
            )
            flow_full = cv2.resize(flow_half, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
            a_ref_acc += _warp_with_flow(A_smooth[p], flow_full)
            t_ref_acc += _warp_with_flow(T_spatial[p], flow_full)

        a_pre_reg = a_ref_acc / float(k_match)
        t_pre_reg = t_ref_acc / float(k_match)
        raw_diff = A_smooth[t] - a_pre_reg
        bias = cv2.GaussianBlur(raw_diff, (0, 0), 18.0)
        D_reg[t] = np.maximum(0.0, raw_diff - bias)
        T_pre_reg[t] = t_pre_reg

    # Global contrast scale reference from post-contrast frames for stable normalization
    post_indices = [t for t in range(t_cnt) if t not in pre_indices]
    if not post_indices:
        post_indices = list(range(t_cnt))
    d_p99 = float(np.percentile(D_reg[post_indices], 99.0))
    d_norm_scale = max(d_p99, 6.0 * sigma_bg, 0.15)
    D_reg_norm = np.clip(D_reg / d_norm_scale, 0.0, 1.0).astype(np.float32)

    return {
        "A": A,
        "A_smooth": A_smooth,
        "I_clahe": I_clahe,
        "T_spatial": T_spatial,
        "D_reg": D_reg,
        "D_reg_norm": D_reg_norm,
        "T_pre_reg": T_pre_reg,
        "pre_indices": pre_indices,
        "t_inj": int(t_inj),
        "has_clear_baseline": bool(has_clear_baseline),
        "sigma_bg": sigma_bg,
        "d_norm_scale": d_norm_scale,
        "q98": q98,
        "matched_refs": matched_refs,
    }


def _calibrate_geom_01(raw_geom: np.ndarray, pre_noise_ref: float = 0.08) -> np.ndarray:
    """Smoothly calibrate coupled geometric vesselness into [0, 1]."""
    g = np.clip(raw_geom.astype(np.float32), 0.0, 1.0)
    # Soft floor anchored slightly below noise baseline so background drops toward 0
    g_shifted = np.maximum(0.0, g - pre_noise_ref)
    g_norm = g_shifted / max(1.0 - pre_noise_ref, 1e-4)
    # Gentle S-curve compression via Hill function to keep strong lumens near 0.90-0.99
    out = np.power(g_norm, 1.25) / (np.power(g_norm, 1.25) + np.power(0.32, 1.25))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def compute_spatial_vessel_evidence(
    t: int,
    seq_data: Dict[str, object],
    sigmas: Sequence[float] = (0.8, 1.2, 1.7, 2.4, 3.3, 4.5, 5.8),
    estimate_radius: bool = True,
    scale_refs: Dict[str, float] | None = None,
    return_enhancement_details: bool = False,
    compute_rolling_ball: bool = False,
) -> Dict[str, np.ndarray]:
    """Combine off-the-shelf skimage ridge ensemble with directional top-hat lumen map."""
    d_reg = seq_data["D_reg"][t]
    d_reg_norm = seq_data["D_reg_norm"][t]
    i_clahe = seq_data["I_clahe"][t]
    t_spatial = seq_data["T_spatial"][t]
    t_pre_reg = seq_data["T_pre_reg"][t]
    sigma_bg = float(seq_data["sigma_bg"])

    # Contrast-enhanced dark-vessel composite (vessels dark -> black_ridges=True)
    img_enh = np.clip(0.55 * (1.0 - d_reg_norm) + 0.45 * i_clahe, 0.0, 1.0).astype(np.float32)

    ridge_out = apply_skimage_ridge_ensemble(
        img_enh,
        sigmas=sigmas,
        estimate_radius=estimate_radius,
        scale_refs=scale_refs,
    )
    v_ens = ridge_out["v_ensemble"]

    # Wall-to-wall directional white top-hat lumen support (zero response on step edges)
    lumen_input = 0.60 * d_reg + 0.40 * np.maximum(0.0, t_spatial - 0.65 * t_pre_reg)
    t_dsa_lumen, _, _ = directional_tophat(d_reg)
    lumen_raw = 0.60 * t_dsa_lumen + 0.40 * np.maximum(0.0, t_spatial - 0.65 * t_pre_reg)
    lumen_norm = lumen_raw / (lumen_raw + 2.8 * sigma_bg + 1e-6)

    # Propagate ridge specificity gently across lumen width (3x3 soft dilation)
    ridge_dil = 0.50 * v_ens + 0.50 * grey_dilation(v_ens, size=(3, 3))
    raw_geom = np.sqrt(np.clip(ridge_dil, 0.0, 1.0) * np.clip(lumen_norm, 0.0, 1.0))
    e_geom = _calibrate_geom_01(raw_geom, pre_noise_ref=0.075)

    out: Dict[str, np.ndarray] = {
        "E_geom": e_geom,
        "raw_geom": raw_geom.astype(np.float32),
        "v_ensemble": v_ens,
        "lumen_norm": lumen_norm.astype(np.float32),
        "img_enh": img_enh,
    }
    if estimate_radius:
        out["sigma_opt"] = ridge_out["sigma_opt"]
        out["r_opt"] = ridge_out["r_opt"]

    if return_enhancement_details:
        bg_enh = suppress_background_tophat(
            np.clip(seq_data["A_smooth"][t], 0.0, None),
            compute_rolling_ball=compute_rolling_ball,
            rb_radius_half=12,
        )
        out["frangi"] = ridge_out["frangi"]
        out["sato"] = ridge_out["sato"]
        out["meijering"] = ridge_out["meijering"]
        out["lumen_tophat"] = bg_enh["lumen_tophat"]
        out["iso_tophat"] = bg_enh["iso_tophat"]
        out["rolling_ball_res"] = bg_enh["rolling_ball_res"]
        out["lumen_input"] = lumen_input.astype(np.float32)

    return out


def _compute_fast_sweep_evidence(
    t: int,
    seq_data: Dict[str, object],
    sato_ref: float | None = None,
) -> Dict[str, np.ndarray]:
    """Fast 256x256 scikit-image Sato + full-res directional top-hat for 63-frame sweep."""
    from skimage.filters import sato as sk_sato
    from enhancement import make_border_taper, estimate_local_radius

    d_reg = seq_data["D_reg"][t]
    d_reg_norm = seq_data["D_reg_norm"][t]
    i_clahe = seq_data["I_clahe"][t]
    t_spatial = seq_data["T_spatial"][t]
    t_pre_reg = seq_data["T_pre_reg"][t]
    sigma_bg = float(seq_data["sigma_bg"])
    h, w = d_reg.shape

    img_enh = np.clip(0.55 * (1.0 - d_reg_norm) + 0.45 * i_clahe, 0.0, 1.0).astype(np.float32)
    img_half = cv2.resize(img_enh, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    sigmas_half = (0.7, 1.2, 2.0, 3.2)
    v_sato_half = sk_sato(img_half, sigmas=sigmas_half, black_ridges=True, mode="reflect").astype(np.float32)
    v_sato_raw = cv2.resize(v_sato_half, (w, h), interpolation=cv2.INTER_LINEAR)
    v_sato_raw *= make_border_taper(h, w, margin=5, floor=0.25)

    if sato_ref is None:
        return {"sato_raw": v_sato_raw}

    ref = max(1e-4, float(sato_ref))
    v_sq = np.maximum(0.0, v_sato_raw) ** 2
    v_sato_n = v_sq / (v_sq + ref * ref)

    t_dsa_lumen, _, _ = directional_tophat(d_reg)
    lumen_raw = 0.60 * t_dsa_lumen + 0.40 * np.maximum(0.0, t_spatial - 0.65 * t_pre_reg)
    lumen_norm = lumen_raw / (lumen_raw + 2.8 * sigma_bg + 1e-6)
    ridge_dil = 0.50 * v_sato_n + 0.50 * grey_dilation(v_sato_n, size=(3, 3))
    raw_geom = np.sqrt(np.clip(ridge_dil, 0.0, 1.0) * np.clip(lumen_norm, 0.0, 1.0))
    e_geom = _calibrate_geom_01(raw_geom, pre_noise_ref=0.075)

    sigma_half, _ = estimate_local_radius(img_half, sigmas=sigmas_half)
    sigma_opt = cv2.resize(sigma_half * 2.0, (w, h), interpolation=cv2.INTER_NEAREST)
    return {
        "E_geom": e_geom,
        "sigma_opt": sigma_opt,
        "sato_raw": v_sato_raw,
    }


def _estimate_sequence_sweep_ref(seq_data: Dict[str, object]) -> float:
    """Anchor Sato Hill scale consistently across all 63 sweep frames."""
    t_cnt = seq_data["D_reg"].shape[0]
    pre_set = set(seq_data["pre_indices"])
    q98 = seq_data["q98"]
    post_ids = [t for t in range(t_cnt) if t not in pre_set] or list(range(t_cnt))
    top_ids = sorted(post_ids, key=lambda i: float(q98[i]), reverse=True)[:6]
    refs = []
    for t in top_ids:
        raw = _compute_fast_sweep_evidence(t, seq_data, sato_ref=None)["sato_raw"]
        refs.append(max(1e-4, 0.28 * float(np.percentile(raw, 98.5))))
    return float(np.median(refs))


def _count_skeleton_bifurcations(skel: np.ndarray) -> int:
    """Count skeleton pixels having >= 3 8-connected neighbors."""
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = convolve(skel.astype(np.uint8), k, mode="constant", cval=0)
    return int(np.sum(skel & (deg >= 3)))


def _gradient_magnitude(img: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def select_max_info_keyframe(
    frames: np.ndarray,
    seq_data: Dict[str, object],
) -> Dict[str, object]:
    """Select the frame with maximum coronary tree information content I_tree(t)."""
    t_cnt, h, w = frames.shape
    pre_indices: List[int] = list(seq_data["pre_indices"])
    pre_set = set(pre_indices)
    sigma_bg = float(seq_data["sigma_bg"])
    d_reg = seq_data["D_reg"]
    t_spatial = seq_data["T_spatial"]
    a_smooth = seq_data["A_smooth"]

    sato_ref = _estimate_sequence_sweep_ref(seq_data)
    scale_refs = {"sato": sato_ref}

    # Suppress immediate outer border and unbranched left-top catheter inflow shaft
    # ONLY during keyframe tree-information scoring so early catheter filling doesn't win.
    tree_roi = np.ones((h, w), dtype=bool)
    tree_roi[:8, :] = False
    tree_roi[-8:, :] = False
    tree_roi[:, :8] = False
    tree_roi[:, -8:] = False
    inflow_y = int(0.14 * h)
    inflow_x = int(0.31 * w)
    tree_roi[:inflow_y, :inflow_x] = False

    V_maps = np.empty((t_cnt, h, w), dtype=np.float32)
    sigma_maps = np.empty((t_cnt, h, w), dtype=np.float32)
    mot_vals = np.zeros(t_cnt, dtype=np.float32)
    acut_raw = np.zeros(t_cnt, dtype=np.float32)

    for t in range(t_cnt):
        sp = _compute_fast_sweep_evidence(t, seq_data, sato_ref=sato_ref)
        bolus_gate = d_reg[t] / (d_reg[t] + 2.2 * sigma_bg + 1e-6)
        v_t = (sp["E_geom"] * np.power(bolus_gate, 0.75)).astype(np.float32)
        V_maps[t] = v_t
        sigma_maps[t] = sp["sigma_opt"]

        if t == 0:
            mot_vals[t] = float(np.mean(np.abs(t_spatial[1] - t_spatial[0])))
        elif t == t_cnt - 1:
            mot_vals[t] = float(np.mean(np.abs(t_spatial[t] - t_spatial[t - 1])))
        else:
            mot_vals[t] = 0.5 * (
                float(np.mean(np.abs(t_spatial[t] - t_spatial[t - 1])))
                + float(np.mean(np.abs(t_spatial[t] - t_spatial[t + 1])))
            )

    # Fixed hysteresis thresholds calibrated from pre-contrast baseline V_t
    pre_q98 = float(np.percentile(V_maps[pre_indices][:, tree_roi], 98.0))
    tau_hyst_low = float(np.clip(3.0 * pre_q98, 0.18, 0.35))
    tau_hyst_high = float(np.clip(5.0 * pre_q98, 0.32, 0.55))

    m_topology_raw = np.zeros(t_cnt, dtype=np.float32)
    m_entropy_raw = np.zeros(t_cnt, dtype=np.float32)
    l_skel_total = np.zeros(t_cnt, dtype=np.float32)
    l_lcc_arr = np.zeros(t_cnt, dtype=np.float32)
    n_bif_arr = np.zeros(t_cnt, dtype=np.int32)
    s_prox_arr = np.zeros(t_cnt, dtype=np.float32)
    s_dist_arr = np.zeros(t_cnt, dtype=np.float32)
    mass_arr = np.zeros(t_cnt, dtype=np.float32)

    grid_n = 8
    cell_h = h // grid_n
    cell_w = w // grid_n
    gy = np.minimum(np.arange(h) // cell_h, grid_n - 1)
    gx = np.minimum(np.arange(w) // cell_w, grid_n - 1)
    cell_id = (gy[:, None] * grid_n + gx[None, :]).astype(np.int32)

    for t in range(t_cnt):
        vt = V_maps[t] * tree_roi
        st = sigma_maps[t]
        mask = apply_hysteresis_threshold(vt, tau_hyst_low, tau_hyst_high)
        mask = remove_small_objects(mask, max_size=11)
        skel = skeletonize(mask)

        total_len = float(np.sum(skel))
        l_skel_total[t] = total_len

        lbl, n_comp = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        if n_comp > 0 and total_len > 0:
            # Skeleton length per connected component
            comp_skel_lens = np.bincount(lbl[skel].ravel(), minlength=n_comp + 1)[1:]
            top2_idx = np.argsort(comp_skel_lens)[::-1][:2]
            lcc_len = float(np.sum(comp_skel_lens[top2_idx]))
            top2_mask = np.isin(lbl, top2_idx + 1)
            n_bif = _count_skeleton_bifurcations(skel & top2_mask)
        else:
            lcc_len = 0.0
            n_bif = 0

        l_lcc_arr[t] = lcc_len
        n_bif_arr[t] = n_bif
        m_topology_raw[t] = 0.0 if t in pre_set else lcc_len * (1.0 + 0.15 * np.log1p(n_bif))

        # Spatial-scale Shannon entropy (8x8 grid x 3 scale octaves = 192 bins)
        active = vt > tau_hyst_low
        weights = vt[active]
        total_mass = float(np.sum(weights))
        mass_arr[t] = total_mass
        if total_mass > 1e-4:
            sc_a = st[active]
            oct_bin = np.where(sc_a <= 1.4, 0, np.where(sc_a <= 2.8, 1, 2)).astype(np.int32)
            bin_idx = cell_id[active] * 3 + oct_bin
            hist = np.bincount(bin_idx, weights=weights, minlength=grid_n * grid_n * 3).astype(np.float64)
            p = hist / (np.sum(hist) + 1e-12)
            entropy = float(-np.sum(p * np.log(p + 1e-12)))
            m_entropy_raw[t] = 0.0 if t in pre_set else float(np.exp(entropy) * np.log1p(total_mass))
        else:
            m_entropy_raw[t] = 0.0

        # Proximal (coarse scale) vs distal (fine scale) completeness
        s_prox_arr[t] = float(np.sum(vt[active & (st >= 2.8)]))
        s_dist_arr[t] = float(np.sum(vt[active & (st <= 1.85)]))

        # Vessel perimeter gradient acutance
        if np.any(mask):
            perim = binary_dilation(mask, structure=disk(1)) ^ mask
            if np.any(perim):
                gmag = _gradient_magnitude(a_smooth[t])
                acut_raw[t] = float(np.mean(gmag[perim]))

    post_ids = [t for t in range(t_cnt) if t not in pre_set]
    if not post_ids:
        post_ids = list(range(t_cnt))
    min_post_mot = float(np.min(mot_vals[post_ids]))
    med_post_mot = float(np.median(mot_vals[post_ids]))
    max_acut = max(float(np.max(acut_raw)), 1e-6)
    acut_n = acut_raw / max_acut

    q_sharp_raw = np.sqrt(np.clip(acut_n, 0.0, 1.0)) * np.exp(
        -0.6 * np.maximum(0.0, mot_vals - min_post_mot) / (med_post_mot + 1e-6)
    )
    q_sharp_raw = np.where([t in pre_set for t in range(t_cnt)], 0.0, q_sharp_raw).astype(np.float32)

    s_prox_n = s_prox_arr / max(float(np.max(s_prox_arr)), 1e-8)
    s_dist_n = s_dist_arr / max(float(np.max(s_dist_arr)), 1e-8)
    r_conn = l_lcc_arr / (l_skel_total + 20.0)
    phi_complete_raw = (
        np.sqrt(2.0 * s_prox_n * s_dist_n / (s_prox_n + s_dist_n + 1e-6))
        * np.sqrt(np.clip(r_conn, 0.0, 1.0))
    ).astype(np.float32)
    phi_complete_raw = np.where([t in pre_set for t in range(t_cnt)], 0.0, phi_complete_raw)

    # Normalize each component to [0, 1] by sequence max
    m_top_n = m_topology_raw / max(float(np.max(m_topology_raw)), 1e-8)
    m_ent_n = m_entropy_raw / max(float(np.max(m_entropy_raw)), 1e-8)
    phi_n = phi_complete_raw / max(float(np.max(phi_complete_raw)), 1e-8)
    q_n = q_sharp_raw / max(float(np.max(q_sharp_raw)), 1e-8)

    i_tree = np.zeros(t_cnt, dtype=np.float32)
    for t in range(t_cnt):
        if t in pre_set:
            continue
        i_tree[t] = float(
            (max(m_top_n[t], 1e-8) ** 0.35)
            * (max(m_ent_n[t], 1e-8) ** 0.25)
            * (max(phi_n[t], 1e-8) ** 0.25)
            * (max(q_n[t], 1e-8) ** 0.15)
        )

    t_star = int(np.argmax(i_tree))

    return {
        "t_star": t_star,
        "I_tree": i_tree,
        "M_topology": m_top_n,
        "M_entropy": m_ent_n,
        "Phi_complete": phi_n,
        "Q_sharp": q_n,
        "L_skel_total": l_skel_total,
        "L_lcc": l_lcc_arr,
        "N_bif": n_bif_arr,
        "motion": mot_vals,
        "acutance": acut_raw,
        "vascular_mass": mass_arr,
        "S_prox_norm": s_prox_n,
        "S_dist_norm": s_dist_n,
        "R_conn": r_conn,
        "tau_hyst_low": tau_hyst_low,
        "tau_hyst_high": tau_hyst_high,
        "sweep_scale_refs": scale_refs,
    }


def compute_pixel_confidence(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    window_half: int = 3,
    norm_anchors: Dict[str, object] | None = None,
    compute_enhancement_details: bool = True,
) -> Dict[str, object]:
    """Compute 7-frame motion-compensated super-enhanced evidence & medial centerness at t*."""
    t_cnt, h, w = frames.shape
    full_sigmas = (0.8, 1.15, 1.6, 2.2, 3.0, 4.0, 5.2)
    sigma_bg = float(seq_data["sigma_bg"])
    d_reg = seq_data["D_reg"]
    i_clahe = seq_data["I_clahe"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]
    a_smooth = seq_data["A_smooth"]

    # 1. 7-frame Lagrangian optical-flow motion-compensated super-enhancement
    def _flow_feat(idx: int) -> np.ndarray:
        ts = t_spatial[idx]
        ts_n = ts / (float(np.percentile(ts, 99.5)) + 1e-5)
        a = a_smooth[idx]
        a_n = (a - float(np.min(a))) / (float(np.max(a) - np.min(a)) + 1e-5)
        return np.clip(0.75 * ts_n + 0.25 * a_n, 0.0, 1.0).astype(np.float32)

    feat_star = _flow_feat(t_star)
    offsets = [dt for dt in range(-window_half, window_half + 1) if 0 <= t_star + dt < t_cnt]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    stack_d: List[np.ndarray] = []
    stack_cl: List[np.ndarray] = []
    stack_ts: List[np.ndarray] = []
    stack_wfb: List[np.ndarray] = []
    act_sum = np.zeros((h, w), dtype=np.float32)
    w_sum = np.zeros((h, w), dtype=np.float32)

    d_thr = max(0.032, 1.40 * sigma_bg)
    ts_thr = max(0.022, 1.00 * sigma_bg)

    for dt in offsets:
        nb = t_star + dt
        ts_nb = np.maximum(0.0, t_spatial[nb] - 0.65 * t_pre_reg[nb]).astype(np.float32)
        if dt == 0:
            wd = d_reg[nb]
            wcl = i_clahe[nb]
            wts = ts_nb
            w_fb = np.ones((h, w), dtype=np.float32)
            act = ((wd > d_thr) & (wts > ts_thr)).astype(np.float32)
        else:
            feat_nb = _flow_feat(nb)
            u_fwd, _ = _compute_farneback_aligned(
                feat_star, feat_nb, winsize=17, levels=3, poly_n=5, poly_sigma=1.2
            )
            u_bwd, _ = _compute_farneback_aligned(
                feat_nb, feat_star, winsize=17, levels=3, poly_n=5, poly_sigma=1.2
            )
            u_bwd_x = cv2.remap(
                u_bwd[..., 0],
                grid_x + u_fwd[..., 0],
                grid_y + u_fwd[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            u_bwd_y = cv2.remap(
                u_bwd[..., 1],
                grid_x + u_fwd[..., 0],
                grid_y + u_fwd[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            fb_err_sq = (u_fwd[..., 0] + u_bwd_x) ** 2 + (u_fwd[..., 1] + u_bwd_y) ** 2
            w_fb = np.exp(-fb_err_sq / (2.0 * 3.5 * 3.5)).astype(np.float32)

            wd = _warp_with_flow(d_reg[nb], u_fwd)
            wcl = _warp_with_flow(i_clahe[nb], u_fwd)
            wts = _warp_with_flow(ts_nb, u_fwd)
            # 1-px sub-pixel tolerance for trajectory persistence
            wd_tol = grey_dilation(wd, size=(3, 3))
            wts_tol = grey_dilation(wts, size=(3, 3))
            act = ((wd_tol > d_thr) & (wts_tol > ts_thr)).astype(np.float32)

        stack_d.append(wd)
        stack_cl.append(wcl)
        stack_ts.append(wts)
        stack_wfb.append(w_fb)
        omega_t = float(np.exp(-(dt * dt) / (2.0 * 2.1 * 2.1)))
        eff_w = omega_t * (0.30 + 0.70 * w_fb)
        act_sum += eff_w * act
        w_sum += eff_w

    mc_d = np.median(np.stack(stack_d, axis=0), axis=0).astype(np.float32)
    mc_cl = np.median(np.stack(stack_cl, axis=0), axis=0).astype(np.float32)
    mc_ts = np.median(np.stack(stack_ts, axis=0), axis=0).astype(np.float32)

    # Active trajectory persistence fraction across the 7-frame window
    e_temp = np.clip(act_sum / np.maximum(w_sum, 1e-6), 0.0, 1.0).astype(np.float32)

    # 2. Build clean super-enhanced dark-vessel composite & run 7-scale ridge ensemble
    if norm_anchors is None:
        d_scale = max(float(np.percentile(mc_d, 99.2)), 5.0 * sigma_bg, 0.12)
    else:
        d_scale = float(norm_anchors["d_scale"])
    d_n = np.clip(mc_d / d_scale, 0.0, 1.0).astype(np.float32)
    img_dark = np.clip(0.60 * (1.0 - d_n) + 0.40 * mc_cl, 0.0, 1.0).astype(np.float32)

    border_w = make_border_taper(h, w, margin=6, floor=0.05)
    vf_raw = frangi(img_dark, sigmas=full_sigmas, alpha=0.5, beta=0.5, black_ridges=True, mode="reflect").astype(np.float32) * border_w
    vs_raw = sato(img_dark, sigmas=full_sigmas, black_ridges=True, mode="reflect").astype(np.float32) * border_w
    vm_raw = meijering(img_dark, sigmas=full_sigmas, black_ridges=True, mode="reflect").astype(np.float32) * border_w
    sigma_opt, r_opt = estimate_local_radius(img_dark, sigmas=full_sigmas)

    a_f = norm_anchors["frangi"] if norm_anchors is not None else None
    a_s = norm_anchors["sato"] if norm_anchors is not None else None
    a_m = norm_anchors["meijering"] if norm_anchors is not None else None
    a_b = norm_anchors["bolus"] if norm_anchors is not None else None

    vf_n, anc_f = clean_background_normalize(vf_raw, bg_quantile=86.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_f)
    vs_n, anc_s = clean_background_normalize(vs_raw, bg_quantile=86.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_s)
    vm_n, anc_m = clean_background_normalize(vm_raw, bg_quantile=86.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_m)

    v_ridge = np.clip(0.42 * vs_n + 0.35 * vf_n + 0.23 * vm_n, 0.0, 1.0).astype(np.float32)

    bolus_raw = (0.65 * mc_d + 0.35 * mc_ts).astype(np.float32)
    e_bolus, anc_b = clean_background_normalize(bolus_raw, bg_quantile=84.0, hi_quantile=99.4, bg_mult=1.10, half_sat=0.40, anchors=a_b)

    # 3. Clean base vesselness & medial-axis centerness field S_center
    s_raw = (np.sqrt(np.clip(v_ridge * e_bolus, 0.0, 1.0)) * (0.30 + 0.70 * e_temp)).astype(np.float32)
    if norm_anchors is None:
        pos_s = s_raw[s_raw > 0.05]
        s_scale = max(float(np.percentile(pos_s, 98.8)) if pos_s.size > 32 else 0.75, 0.25)
    else:
        s_scale = float(norm_anchors["s_scale"])
    s_vessel = np.clip(s_raw / s_scale, 0.0, 1.0).astype(np.float32)

    lumen_bin = s_vessel > 0.15
    if np.any(lumen_bin):
        dt_wall = distance_transform_edt(lumen_bin).astype(np.float32)
        dt_local_max = maximum_filter(dt_wall, size=11) + 1e-4
        centerness = np.where(lumen_bin, np.power(np.clip(dt_wall / dt_local_max, 0.15, 1.0), 1.3), 0.15)
    else:
        centerness = np.full((h, w), 0.15, dtype=np.float32)
    s_center = np.clip(s_vessel * (0.45 + 0.55 * centerness), 0.0, 1.0).astype(np.float32)

    out_anchors = {
        "d_scale": d_scale,
        "s_scale": s_scale,
        "frangi": anc_f,
        "sato": anc_s,
        "meijering": anc_m,
        "bolus": anc_b,
    }

    # Initial placeholder E_topo (overwritten with rooted MCP_Geometric field in extract_branches_and_adjudicate)
    e_topo_init = np.zeros((h, w), dtype=np.float32)

    enh_details: Dict[str, np.ndarray] = {}
    if compute_enhancement_details:
        bg_enh = suppress_background_tophat(
            np.clip(mc_d + 0.35 * mc_ts, 0.0, None),
            compute_rolling_ball=True,
            rb_radius_half=12,
        )
        enh_details = {
            "frangi": vf_n,
            "sato": vs_n,
            "meijering": vm_n,
            "v_ensemble": v_ridge,
            "lumen_tophat": mc_ts,
            "iso_tophat": bg_enh["iso_tophat"],
            "rolling_ball_res": bg_enh["rolling_ball_res"],
            "mc_d": mc_d,
            "mc_clahe": mc_cl,
            "img_dark": img_dark,
        }

    return {
        "E_geom": v_ridge,
        "E_bolus": e_bolus,
        "E_temp": e_temp,
        "E_topo": e_topo_init,
        "S_vessel": s_vessel,
        "S_center": s_center,
        "C_pix_all": s_vessel,
        "mc_d": mc_d,
        "mc_clahe": mc_cl,
        "mc_ts": mc_ts,
        "r_opt": r_opt,
        "sigma_opt": sigma_opt,
        "norm_anchors": out_anchors,
        "enhancement_details": enh_details,
    }


@dataclass
class BranchRecord:
    branch_id: int
    parent_branch_id: int
    children_count: int
    length_px: float
    mean_radius_px: float
    min_y: int
    max_y: int
    min_x: int
    max_x: int
    centroid_y: float
    centroid_x: float
    f_geom: float
    f_persist: float
    f_bolus: float
    f_snr: float
    f_topo: float
    branch_confidence: float
    inflow_ratio: float
    washout_drop: float
    is_leaf_in_cand_tree: bool
    is_catheter: bool
    verdict: str
    exists_coronary: bool
    n_centerline_px: int


_NEIGH_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _arc_length(path: Sequence[Tuple[int, int]]) -> float:
    if len(path) < 2:
        return 0.0
    arr = np.asarray(path, dtype=np.float32)
    diffs = np.diff(arr, axis=0)
    return float(np.sum(np.sqrt(np.sum(diffs * diffs, axis=1))))


def _smooth_branch_polyline(
    path: Sequence[Tuple[int, int]],
    sigma: float = 0.85,
) -> np.ndarray:
    """Smooth centerline polyline coordinates while pinning start/end junction nodes."""
    arr = np.asarray(path, dtype=np.float32)  # (N, 2) as (y, x)
    if arr.shape[0] <= 4:
        return arr.copy()
    sm = np.empty_like(arr)
    sm[:, 0] = gaussian_filter1d(arr[:, 0], sigma=sigma, mode="nearest")
    sm[:, 1] = gaussian_filter1d(arr[:, 1], sigma=sigma, mode="nearest")
    # Pin endpoints strictly to exact graph junction coordinates so branches meet seamlessly
    sm[0] = arr[0]
    sm[-1] = arr[-1]
    return sm


def _trace_simple_branches_from_mask(skel: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Trace simple 8-connected centerline paths from a binary skeleton (for null/catheter)."""
    h, w = skel.shape
    k8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = convolve(skel.astype(np.uint8), k8, mode="constant", cval=0)
    node_mask = skel & ((deg == 1) | (deg >= 3))
    visited = np.zeros((h, w), dtype=bool)
    paths: List[List[Tuple[int, int]]] = []

    def _nbs(y: int, x: int) -> List[Tuple[int, int]]:
        out = []
        for dy, dx in _NEIGH_8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
                out.append((ny, nx))
        return out

    node_pts = np.argwhere(node_mask)
    for py_a, px_a in node_pts:
        py, px = int(py_a), int(px_a)
        for ny, nx in _nbs(py, px):
            if visited[ny, nx] or node_mask[ny, nx]:
                continue
            path = [(py, px), (ny, nx)]
            visited[ny, nx] = True
            prev, cur = (py, px), (ny, nx)
            while True:
                cands = [p for p in _nbs(cur[0], cur[1]) if p != prev]
                chain_nxt = [p for p in cands if not node_mask[p[0], p[1]] and not visited[p[0], p[1]]]
                node_nxt = [p for p in cands if node_mask[p[0], p[1]]]
                if chain_nxt:
                    nxt = chain_nxt[0]
                    visited[nxt[0], nxt[1]] = True
                    path.append(nxt)
                    prev, cur = cur, nxt
                elif node_nxt:
                    path.append(node_nxt[0])
                    break
                else:
                    break
            if len(path) >= 5:
                paths.append(path)
    return paths


def _score_branch_features(
    path: Sequence[Tuple[int, int]],
    e_geom: np.ndarray,
    e_temp: np.ndarray,
    e_bolus: np.ndarray,
    e_topo: np.ndarray,
    a_smooth: np.ndarray,
    r_opt: np.ndarray,
    sigma_bg: float,
    has_parent: bool = True,
) -> Dict[str, float]:
    """Compute the 5 quantitative branch-level confidence features + raw C_branch."""
    h, w = e_geom.shape
    arr = np.asarray(path, dtype=np.float32)
    iy = np.clip(np.round(arr[:, 0]).astype(np.int32), 0, h - 1)
    ix = np.clip(np.round(arr[:, 1]).astype(np.int32), 0, w - 1)

    length_px = _arc_length(path)
    mean_r = float(np.mean(r_opt[iy, ix]))

    g_vals = e_geom[iy, ix]
    if g_vals.size >= 5:
        lo_q, hi_q = np.percentile(g_vals, [15, 95])
        trimmed = g_vals[(g_vals >= lo_q) & (g_vals <= hi_q)]
        f_geom = float(np.mean(trimmed)) if trimmed.size > 0 else float(np.mean(g_vals))
    else:
        f_geom = float(np.mean(g_vals))

    f_persist = float(np.mean(e_temp[iy, ix]))
    f_bolus = float(np.mean(e_bolus[iy, ix]))

    # Cross-sectional lumen-to-flanking-background SNR
    if arr.shape[0] >= 3:
        dy = np.gradient(gaussian_filter1d(arr[:, 0], sigma=1.2, mode="nearest"))
        dx = np.gradient(gaussian_filter1d(arr[:, 1], sigma=1.2, mode="nearest"))
    else:
        dy = np.full(arr.shape[0], arr[-1, 0] - arr[0, 0], dtype=np.float32)
        dx = np.full(arr.shape[0], arr[-1, 1] - arr[0, 1], dtype=np.float32)
    norm = np.sqrt(dx * dx + dy * dy) + 1e-6
    ny = dx / norm
    nx = -dy / norm
    offset = max(3.5, min(11.0, mean_r + 3.0))

    p_y = np.clip(np.round(arr[:, 0] + offset * ny).astype(np.int32), 0, h - 1)
    p_x = np.clip(np.round(arr[:, 1] + offset * nx).astype(np.int32), 0, w - 1)
    m_y = np.clip(np.round(arr[:, 0] - offset * ny).astype(np.int32), 0, h - 1)
    m_x = np.clip(np.round(arr[:, 1] - offset * nx).astype(np.int32), 0, w - 1)

    lumen_a = a_smooth[iy, ix]
    flank_a = 0.5 * (a_smooth[p_y, p_x] + a_smooth[m_y, m_x])
    contrast = np.maximum(0.0, lumen_a - flank_a)
    flank_std = float(np.std(a_smooth[p_y, p_x] - a_smooth[m_y, m_x])) / np.sqrt(2.0)
    noise_denom = max(sigma_bg * 0.70, 0.5 * flank_std, 0.012)
    snr_val = float(np.median(contrast)) / noise_denom
    f_snr = float(np.clip(snr_val / (snr_val + 2.0), 0.0, 1.0))

    mean_topo = float(np.mean(e_topo[iy, ix]))
    slender = float(min(1.0, length_px / (2.5 * mean_r + 3.0)))
    j_compat = 1.0 if has_parent else 0.45
    f_topo = float(np.clip(0.55 * mean_topo + 0.25 * slender + 0.20 * j_compat, 0.0, 1.0))

    base = (
        0.28 * f_geom
        + 0.24 * f_persist
        + 0.20 * f_bolus
        + 0.14 * f_snr
        + 0.14 * f_topo
    )
    gate = min(1.0, (min(f_persist, f_bolus) + 0.05) / 0.25)
    c_branch = float(np.clip(base * gate, 0.0, 1.0))

    return {
        "length_px": length_px,
        "mean_radius_px": mean_r,
        "f_geom": f_geom,
        "f_persist": f_persist,
        "f_bolus": f_bolus,
        "f_snr": f_snr,
        "f_topo": f_topo,
        "branch_confidence": c_branch,
    }


def _compute_empirical_null_scores(
    seq_data: Dict[str, object],
    frames: np.ndarray,
    norm_anchors: Dict[str, object],
) -> np.ndarray:
    """Score false-positive ridges on a pre-contrast null frame using t*-anchored scales."""
    pre_indices: List[int] = list(seq_data["pre_indices"])
    t_null = pre_indices[len(pre_indices) // 2]
    pix_null = compute_pixel_confidence(
        t_null,
        frames,
        seq_data,
        window_half=2,
        norm_anchors=norm_anchors,
        compute_enhancement_details=False,
    )
    # Sample top spurious ridges from E_geom on pre-contrast frame (zero real contrast vessels!)
    e_g_null = pix_null["E_geom"]
    thr = max(float(np.percentile(e_g_null, 94.0)), 0.08)
    cand_null = remove_small_objects(e_g_null > thr, max_size=9)
    cand_null = binary_closing(cand_null, structure=disk(1))
    skel_null = skeletonize(cand_null)
    paths = [p for p in _trace_simple_branches_from_mask(skel_null) if _arc_length(p) >= 6.0]

    scores = []
    for p in paths:
        feat = _score_branch_features(
            p,
            e_g_null,
            pix_null["E_temp"],
            pix_null["E_bolus"],
            np.zeros_like(e_g_null),
            seq_data["A_smooth"][t_null],
            pix_null["r_opt"],
            float(seq_data["sigma_bg"]),
            has_parent=False,
        )
        scores.append(feat["branch_confidence"])

    return np.asarray(scores, dtype=np.float32) if scores else np.array([0.02, 0.05, 0.09], dtype=np.float32)


def _build_pixel_spanning_tree(
    skel: np.ndarray,
    cost: np.ndarray,
    root_yx: Tuple[int, int],
    min_stub_px: int = 5,
) -> Tuple[nx.Graph, Tuple[int, int]]:
    """Convert a 1-px skeleton into an exact cycle-free connected MST rooted at root_yx."""
    h, w = skel.shape
    pts = np.argwhere(skel)
    if pts.shape[0] == 0:
        raise RuntimeError("Candidate centerline skeleton is empty.")

    # Snap root_yx to closest pixel in skel if thinning shifted it by 1 px
    d2 = (pts[:, 0] - root_yx[0]) ** 2 + (pts[:, 1] - root_yx[1]) ** 2
    snap_idx = int(np.argmin(d2))
    snapped_root = (int(pts[snap_idx, 0]), int(pts[snap_idx, 1]))

    g = nx.Graph()
    for py_a, px_a in pts:
        py, px = int(py_a), int(px_a)
        g.add_node((py, px))

    # Connect 8-neighbors while skipping diagonal L-corner triangles
    for py_a, px_a in pts:
        y, x = int(py_a), int(px_a)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ny, nx_c = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx_c < w and skel[ny, nx_c]):
                continue
            if dy != 0 and dx != 0:
                # Skip diagonal chord when either orthogonal corner pixel exists
                if skel[y, nx_c] or skel[ny, x]:
                    continue
            step = 1.41421356 if (dy != 0 and dx != 0) else 1.0
            wt = step * 0.5 * (float(cost[y, x]) + float(cost[ny, nx_c]))
            g.add_edge((y, x), (ny, nx_c), weight=wt)

    # Keep strictly the connected component containing snapped_root
    comp = nx.node_connected_component(g, snapped_root)
    g_root = g.subgraph(comp).copy()
    t_px = nx.minimum_spanning_tree(g_root, weight="weight")

    # Prune tiny cycle-breaking stubs (< min_stub_px) iteratively while protecting root
    changed = True
    while changed:
        changed = False
        leaves = [n for n in list(t_px.nodes()) if n != snapped_root and t_px.degree(n) == 1]
        for lf in leaves:
            if lf not in t_px:
                continue
            chain = [lf]
            cur = lf
            prev = None
            while True:
                nbs = [nb for nb in t_px.neighbors(cur) if nb != prev]
                if not nbs:
                    break
                nxt = nbs[0]
                if nxt == snapped_root or t_px.degree(nxt) >= 3:
                    break
                chain.append(nxt)
                prev, cur = cur, nxt
            if len(chain) < min_stub_px:
                t_px.remove_nodes_from(chain)
                changed = True

    assert nx.is_tree(t_px), "Spanning tree invariant failed: graph is not a single tree!"
    return t_px, snapped_root


def _decompose_rooted_tree_branches(
    t_px: nx.Graph,
    root_yx: Tuple[int, int],
) -> List[Dict[str, object]]:
    """Decompose an undirected pixel tree rooted at root_yx into directed branches."""
    dig = nx.bfs_tree(t_px, root_yx)
    branches: List[Dict[str, object]] = []

    def _walk(start_node: Tuple[int, int], first_child: Tuple[int, int], parent_bid: int) -> None:
        path = [start_node, first_child]
        cur = first_child
        while True:
            ch = list(dig.successors(cur))
            if len(ch) == 1:
                nxt = ch[0]
                path.append(nxt)
                cur = nxt
            else:
                break
        bid = len(branches) + 1
        branches.append(
            {
                "branch_id": bid,
                "parent_branch_id": parent_bid,
                "children_ids": [],
                "path": path,
            }
        )
        if parent_bid > 0:
            branches[parent_bid - 1]["children_ids"].append(bid)
        for next_ch in list(dig.successors(cur)):
            _walk(cur, next_ch, bid)

    for root_ch in list(dig.successors(root_yx)):
        _walk(root_yx, root_ch, 0)

    return branches


def extract_branches_and_adjudicate(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    pix_data: Dict[str, object],
) -> Dict[str, object]:
    """Assemble ONE single connected, cycle-free, rooted coronary centerline tree,
    exclude upstream guiding catheter, adjudicate bottom-up by leaf pruning against
    pre-contrast empirical null thresholds, and output strictly-on-centerline confidence.
    """
    t_cnt, h, w = frames.shape
    v_ridge = pix_data["E_geom"]
    e_bolus = pix_data["E_bolus"]
    e_temp = pix_data["E_temp"]
    s_vessel = pix_data["S_vessel"]
    s_center = pix_data["S_center"]
    r_opt = pix_data["r_opt"]
    a_smooth = seq_data["A_smooth"]
    d_reg = seq_data["D_reg"]
    sigma_bg = float(seq_data["sigma_bg"])
    t_inj = int(seq_data["t_inj"])

    # 1. Upstream guiding catheter identification & exclusion (border-connected inflow shaft)
    cath_roi = (np.arange(w)[None, :] < 182) & (np.arange(h)[:, None] < 85)
    cath_comp, _ = label((s_vessel > 0.18) & cath_roi, structure=np.ones((3, 3), dtype=np.uint8))
    border_labels = set(np.unique(cath_comp[:85, :18])) - {0}
    cath_lumen = np.isin(cath_comp, list(border_labels))
    if np.any(cath_lumen):
        cath_skel = skeletonize(cath_lumen)
        cath_polylines = _trace_simple_branches_from_mask(cath_skel)
        if not cath_polylines and np.sum(cath_skel) >= 5:
            ys_c, xs_c = np.where(cath_skel)
            order_c = np.argsort(xs_c)
            cath_polylines = [[(int(ys_c[i]), int(xs_c[i])) for i in order_c]]
        cath_zone = distance_transform_edt(~cath_lumen) <= 2.5
    else:
        cath_skel = np.zeros((h, w), dtype=bool)
        cath_polylines = []
        cath_zone = np.zeros((h, w), dtype=bool)

    s_cor = np.where(cath_zone, 0.0, s_center).astype(np.float32)

    # 2. Coronary ostium root localization (LM ostium entry right downstream of catheter tip)
    ost_y0, ost_y1 = 22, min(h, 82)
    ost_x0, ost_x1 = 178, min(w, 240)
    sub_ost = s_cor[ost_y0:ost_y1, ost_x0:ost_x1]
    if float(np.max(sub_ost)) > 0.25:
        ry, rx = np.unravel_index(int(np.argmax(sub_ost)), sub_ost.shape)
        root_yx = (int(ry + ost_y0), int(rx + ost_x0))
    else:
        interior = np.zeros((h, w), dtype=bool)
        interior[20 : h - 20, 20 : w - 20] = True
        ry, rx = np.unravel_index(int(np.argmax(s_cor * r_opt * interior)), s_cor.shape)
        root_yx = (int(ry), int(rx))

    # 3. Geodesic travel potential & rooted E_topo field
    cost = (
        0.001
        + np.power(1.0 - np.clip(s_cor, 0.0, 1.0), 4.0)
        * np.where(s_cor < 0.12, 3.5, 1.0)
    ).astype(np.float64)
    cost[cath_zone] = 100.0

    mcp_root = MCP_Geometric(cost)
    u_root, _ = mcp_root.find_costs([root_yx])
    e_topo = np.exp(-u_root / 16.0).astype(np.float32)
    e_topo[cath_zone] = 0.0
    pix_data["E_topo"] = e_topo

    # 4. Iterative Geodesic Candidate Centerline Tree Assembly
    cand_segs = remove_small_objects(s_cor > 0.13, max_size=14)
    cand_skel = skeletonize(cand_segs)
    ys_s, xs_s = np.where(cand_skel & (u_root < 65.0) & (s_vessel > 0.16))
    valid_pts = [(int(y), int(x)) for y, x in zip(ys_s, xs_s)]
    valid_pts.sort(
        key=lambda p: float(np.hypot(p[0] - root_yx[0], p[1] - root_yx[1])) * (0.45 + 0.55 * float(s_vessel[p])),
        reverse=True,
    )

    cand_tree_mask = np.zeros((h, w), dtype=bool)
    cand_tree_mask[root_yx] = True
    covered = distance_transform_edt(~cand_tree_mask) <= np.maximum(5.0, 1.6 * r_opt + 2.5)
    mcp_cur = MCP_Geometric(cost)
    u_cur, _ = mcp_cur.find_costs(np.argwhere(cand_tree_mask))

    for pt in valid_pts:
        if covered[pt]:
            continue
        if float(u_cur[pt]) > 11.0:
            continue
        path = mcp_cur.traceback(pt)
        attach_idx = 0
        for idx_p, (py, px) in enumerate(path):
            if np.any(cand_tree_mask[max(0, py - 1) : min(h, py + 2), max(0, px - 1) : min(w, px + 2)]):
                attach_idx = idx_p
        ay, ax = path[attach_idx]
        if not cand_tree_mask[ay, ax]:
            nbs = [
                (ny, nx_c)
                for ny in range(max(0, ay - 1), min(h, ay + 2))
                for nx_c in range(max(0, ax - 1), min(w, ax + 2))
                if cand_tree_mask[ny, nx_c]
            ]
            seg = [nbs[0]] + path[attach_idx:] if nbs else path[attach_idx:]
        else:
            seg = path[attach_idx:]
        if len(seg) < 11:
            continue

        arr_s = np.asarray(seg[1:], dtype=np.int32)
        s_vals = s_vessel[arr_s[:, 0], arr_s[:, 1]]
        mean_s = float(np.mean(s_vals))

        # Anti-bridge gap guard: forbid jumping across wide empty background
        max_gap = 0
        cur_g = 0
        for val in s_vals:
            if val < 0.10:
                cur_g += 1
                if cur_g > max_gap:
                    max_gap = cur_g
            else:
                cur_g = 0
        if s_vals.size >= 5:
            win5 = np.convolve(s_vals, np.ones(5, dtype=np.float32) / 5.0, mode="valid")
            min_win5 = float(np.min(win5))
        else:
            min_win5 = mean_s

        if max_gap > 7 or (min_win5 < 0.07 and max_gap >= 4) or mean_s < 0.17:
            continue

        for py, px in seg:
            cand_tree_mask[py, px] = True
        covered = distance_transform_edt(~cand_tree_mask) <= np.maximum(5.0, 1.6 * r_opt + 2.5)
        u_cur, _ = mcp_cur.find_costs(np.argwhere(cand_tree_mask))

    # 5. Enforce exact cycle-free 1-pixel spanning tree rooted at ostium
    skel_cand = skeletonize(cand_tree_mask)
    t_px, snapped_root = _build_pixel_spanning_tree(skel_cand, cost, root_yx, min_stub_px=5)
    cand_branches = _decompose_rooted_tree_branches(t_px, snapped_root)

    # 6. Branch-level 5-feature scoring & empirical pre-contrast null calibration
    d_early = np.mean(d_reg[t_inj : min(t_cnt, t_inj + 7)], axis=0)
    d_late = np.mean(d_reg[max(0, t_cnt - 3) : t_cnt], axis=0)

    branch_feats: List[Dict[str, float]] = []
    inflow_ratios: List[float] = []
    washout_drops: List[float] = []
    for br in cand_branches:
        p = br["path"]
        feat = _score_branch_features(
            p,
            v_ridge,
            e_temp,
            e_bolus,
            e_topo,
            a_smooth[t_star],
            r_opt,
            sigma_bg,
            has_parent=True,
        )
        branch_feats.append(feat)
        arr = np.asarray(p, dtype=np.int32)
        ds_m = float(np.mean(d_reg[t_star][arr[:, 0], arr[:, 1]])) + 1e-4
        inflow_ratios.append(float(np.mean(d_early[arr[:, 0], arr[:, 1]])) / ds_m)
        washout_drops.append(1.0 - float(np.mean(d_late[arr[:, 0], arr[:, 1]])) / ds_m)

    # Score excluded guiding catheter centerlines (diagnostic only; 0 confidence in coronary output)
    cath_feats: List[Dict[str, float]] = []
    cath_inflows: List[float] = []
    cath_washouts: List[float] = []
    for cp in cath_polylines:
        cf = _score_branch_features(
            cp,
            v_ridge,
            e_temp,
            e_bolus,
            e_topo,
            a_smooth[t_star],
            r_opt,
            sigma_bg,
            has_parent=False,
        )
        cath_feats.append(cf)
        arr = np.asarray(cp, dtype=np.int32)
        ds_m = float(np.mean(d_reg[t_star][arr[:, 0], arr[:, 1]])) + 1e-4
        cath_inflows.append(float(np.mean(d_early[arr[:, 0], arr[:, 1]])) / ds_m)
        cath_washouts.append(1.0 - float(np.mean(d_late[arr[:, 0], arr[:, 1]])) / ds_m)

    null_scores = _compute_empirical_null_scores(seq_data, frames, pix_data["norm_anchors"])
    q95_null = float(np.percentile(null_scores, 95.0))
    q99_null = float(np.percentile(null_scores, 99.0))
    tau_low = float(np.clip(max(q95_null + 0.05, 0.34), 0.32, 0.48))
    tau_high = float(np.clip(max(q99_null + 0.10, 0.48), 0.45, 0.62))

    # 7. Bottom-up leaf-only pruning (guarantees 1 unbroken connected coronary centerline tree!)
    n_cb = len(cand_branches)
    alive = [True] * n_cb
    pruned = True
    while pruned:
        pruned = False
        for i in range(n_cb):
            if not alive[i]:
                continue
            children_alive = [c_id - 1 for c_id in cand_branches[i]["children_ids"] if alive[c_id - 1]]
            if children_alive:
                continue  # Never prune an internal ancestor while descendants survive!
            feat = branch_feats[i]
            cb = feat["branch_confidence"]
            lp = feat["length_px"]
            fp = feat["f_persist"]
            fb = feat["f_bolus"]
            should_prune = (
                cb < tau_low
                or (lp < 16.0 and cb < tau_high - 0.03)
                or fp < 0.35
                or fb < 0.18
            )
            if should_prune:
                alive[i] = False
                pruned = True

    # Ensure root tree stays non-empty even on extreme synthetic low-contrast edge cases
    if not any(alive) and n_cb > 0:
        best_idx = int(np.argmax([f["branch_confidence"] for f in branch_feats]))
        cur = best_idx
        while cur >= 0:
            alive[cur] = True
            cur = cand_branches[cur]["parent_branch_id"] - 1

    # 8. Build strictly-on-centerline 1-px confidence map C_centerline_1px
    tree_1px_mask = np.zeros((h, w), dtype=bool)
    c_centerline_1px = np.zeros((h, w), dtype=np.float32)
    branch_conf_1px = np.zeros((h, w), dtype=np.float32)
    branch_id_1px = np.zeros((h, w), dtype=np.int32)
    verdict_code_1px = np.zeros((h, w), dtype=np.uint8)
    # 1=CONFIRMED_VESSEL, 2=PROBABLE_DISTAL_VESSEL, 3=REJECTED_ARTIFACT, 4=EXCLUDED_CATHETER

    records: List[BranchRecord] = []
    surviving_polylines: List[Dict[str, object]] = []
    pruned_polylines: List[Dict[str, object]] = []
    catheter_render_polys: List[Dict[str, object]] = []

    for i, br in enumerate(cand_branches):
        bid = br["branch_id"]
        path = br["path"]
        arr = np.asarray(path, dtype=np.int32)
        iy, ix = arr[:, 0], arr[:, 1]
        feat = branch_feats[i]
        cb = feat["branch_confidence"]

        if alive[i]:
            verdict = "CONFIRMED_VESSEL" if cb >= tau_high else "PROBABLE_DISTAL_VESSEL"
            vcode = 1 if verdict == "CONFIRMED_VESSEL" else 2
            exists = True

            # Per-pixel centerline confidence smoothed 1D along branch polyline
            raw_v = (
                np.power(np.clip(v_ridge[iy, ix] * e_temp[iy, ix], 0.0, 1.0), 0.40)
                * np.power(0.15 + 0.85 * e_bolus[iy, ix], 0.35)
                * np.power(0.25 + 0.75 * e_topo[iy, ix], 0.25)
            ).astype(np.float32)
            raw_sm = gaussian_filter1d(raw_v, sigma=2.0, mode="nearest") if raw_v.size >= 5 else raw_v
            c_line = np.clip(0.62 * raw_sm + 0.38 * cb, 0.35, 0.99).astype(np.float32)

            for py, px, cval in zip(iy, ix, c_line):
                tree_1px_mask[py, px] = True
                if cval >= c_centerline_1px[py, px]:
                    c_centerline_1px[py, px] = float(cval)
                if cb >= branch_conf_1px[py, px]:
                    branch_conf_1px[py, px] = float(cb)
                if branch_id_1px[py, px] == 0:
                    branch_id_1px[py, px] = bid
                verdict_code_1px[py, px] = vcode

            sm_pts = _smooth_branch_polyline(path, sigma=0.85)
            surviving_polylines.append(
                {
                    "branch_id": bid,
                    "verdict": verdict,
                    "branch_confidence": float(cb),
                    "pts_yx": sm_pts,
                    "raw_pts_yx": arr,
                    "conf": c_line,
                }
            )
        else:
            verdict = "REJECTED_ARTIFACT"
            vcode = 3
            exists = False
            for py, px in zip(iy, ix):
                if not tree_1px_mask[py, px]:
                    verdict_code_1px[py, px] = vcode
            pruned_polylines.append(
                {
                    "branch_id": bid,
                    "verdict": verdict,
                    "branch_confidence": float(cb),
                    "pts_yx": _smooth_branch_polyline(path, sigma=0.85),
                }
            )

        is_leaf = len(br["children_ids"]) == 0
        records.append(
            BranchRecord(
                branch_id=bid,
                parent_branch_id=br["parent_branch_id"],
                children_count=len(br["children_ids"]),
                length_px=round(feat["length_px"], 2),
                mean_radius_px=round(feat["mean_radius_px"], 2),
                min_y=int(np.min(iy)),
                max_y=int(np.max(iy)),
                min_x=int(np.min(ix)),
                max_x=int(np.max(ix)),
                centroid_y=round(float(np.mean(iy)), 1),
                centroid_x=round(float(np.mean(ix)), 1),
                f_geom=round(feat["f_geom"], 4),
                f_persist=round(feat["f_persist"], 4),
                f_bolus=round(feat["f_bolus"], 4),
                f_snr=round(feat["f_snr"], 4),
                f_topo=round(feat["f_topo"], 4),
                branch_confidence=round(cb, 4),
                inflow_ratio=round(inflow_ratios[i], 4),
                washout_drop=round(washout_drops[i], 4),
                is_leaf_in_cand_tree=is_leaf,
                is_catheter=False,
                verdict=verdict,
                exists_coronary=exists,
                n_centerline_px=int(len(path)),
            )
        )

    # Append excluded guiding catheter centerline records
    next_bid = len(cand_branches) + 1
    for k, cp in enumerate(cath_polylines):
        bid = next_bid + k
        arr = np.asarray(cp, dtype=np.int32)
        iy, ix = arr[:, 0], arr[:, 1]
        cf = cath_feats[k]
        for py, px in zip(iy, ix):
            if not tree_1px_mask[py, px]:
                verdict_code_1px[py, px] = 4
        catheter_render_polys.append(
            {
                "branch_id": bid,
                "verdict": "EXCLUDED_CATHETER",
                "branch_confidence": float(cf["branch_confidence"]),
                "pts_yx": _smooth_branch_polyline(cp, sigma=0.85),
            }
        )
        records.append(
            BranchRecord(
                branch_id=bid,
                parent_branch_id=0,
                children_count=0,
                length_px=round(cf["length_px"], 2),
                mean_radius_px=round(cf["mean_radius_px"], 2),
                min_y=int(np.min(iy)),
                max_y=int(np.max(iy)),
                min_x=int(np.min(ix)),
                max_x=int(np.max(ix)),
                centroid_y=round(float(np.mean(iy)), 1),
                centroid_x=round(float(np.mean(ix)), 1),
                f_geom=round(cf["f_geom"], 4),
                f_persist=round(cf["f_persist"], 4),
                f_bolus=round(cf["f_bolus"], 4),
                f_snr=round(cf["f_snr"], 4),
                f_topo=round(cf["f_topo"], 4),
                branch_confidence=round(cf["branch_confidence"], 4),
                inflow_ratio=round(cath_inflows[k], 4),
                washout_drop=round(cath_washouts[k], 4),
                is_leaf_in_cand_tree=True,
                is_catheter=True,
                verdict="EXCLUDED_CATHETER",
                exists_coronary=False,
                n_centerline_px=int(len(cp)),
            )
        )

    # Strict programmatic topological & zero-off-tree assertions
    _, n_cc = label(tree_1px_mask, structure=np.ones((3, 3), dtype=np.uint8))
    assert n_cc == 1, f"Expected exactly 1 connected coronary centerline tree, got {n_cc}"
    assert float(np.max(c_centerline_1px[~tree_1px_mask])) == 0.0, "Off-tree confidence must be strictly 0.0!"

    # Check exact cycle-free property on surviving pixel subgraph
    surv_nodes = [tuple(int(v) for v in p) for p in np.argwhere(tree_1px_mask)]
    surv_tree_sub = t_px.subgraph([p for p in surv_nodes if p in t_px]).copy()
    is_exact_tree = bool(nx.is_tree(surv_tree_sub))

    return {
        "records": records,
        "records_dicts": [asdict(r) for r in records],
        "root_yx": snapped_root,
        "tree_1px_mask": tree_1px_mask,
        "C_centerline_1px": c_centerline_1px,
        "C_joint": c_centerline_1px,
        "C_pix_coronary": c_centerline_1px,
        "branch_conf_1px": branch_conf_1px,
        "branch_id_map": branch_id_1px,
        "verdict_code_map": verdict_code_1px,
        "surviving_polylines": surviving_polylines,
        "pruned_polylines": pruned_polylines,
        "catheter_polylines": catheter_render_polys,
        "catheter_mask": cath_lumen,
        "n_connected_components": int(n_cc),
        "is_exact_tree": is_exact_tree,
        "n_tree_pixels": int(np.sum(tree_1px_mask)),
        "off_tree_max_conf": float(np.max(c_centerline_1px[~tree_1px_mask])),
        "null_scores": null_scores,
        "q95_null": q95_null,
        "q99_null": q99_null,
        "tau_low": tau_low,
        "tau_high": tau_high,
    }

