"""Stage C: Border-box-free automatic max-information keyframe selector with motion-snap awareness."""

from __future__ import annotations

import sys
from typing import Dict, List

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, convolve, grey_dilation, label
from skimage.filters import apply_hysteresis_threshold, sato as sk_sato
from skimage.morphology import disk, remove_small_objects, skeletonize

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from enhancement import directional_tophat, estimate_local_radius, make_border_taper


def _count_bif(skel: np.ndarray) -> int:
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = convolve(skel.astype(np.uint8), k, mode="constant", cval=0)
    return int(np.sum(skel & (deg >= 3)))


def _grad_mag(img: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def select_max_info_keyframe_v3(frames: np.ndarray, seq_data: Dict[str, object]) -> Dict[str, object]:
    """Select keyframe maximizing coronary tree completeness, fine distal visibility,
    spatial-scale entropy, and neighbor diastolic motion stability (no fixed corner box).
    """
    t_cnt, h, w = frames.shape
    pre_indices: List[int] = list(seq_data["pre_indices"])
    pre_set = set(pre_indices)
    sigma_bg = float(seq_data["sigma_bg"])
    d_reg = seq_data["D_reg"]
    d_reg_norm = seq_data["D_reg_norm"]
    i_clahe = seq_data["I_clahe"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]
    a_smooth = seq_data["A_smooth"]
    q98 = seq_data["q98"]

    # Anchor Sato scale on top post-contrast frames
    sigmas_half = (0.65, 1.15, 1.9, 3.0)
    post_ids = [t for t in range(t_cnt) if t not in pre_set] or list(range(t_cnt))
    top_ids = sorted(post_ids, key=lambda i: float(q98[i]), reverse=True)[:6]
    refs = []
    bw = make_border_taper(h, w, margin=5, floor=0.25)
    for t in top_ids:
        img_enh = np.clip(0.55 * (1.0 - d_reg_norm[t]) + 0.45 * i_clahe[t], 0.0, 1.0).astype(np.float32)
        half = cv2.resize(img_enh, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        vs = cv2.resize(sk_sato(half, sigmas=sigmas_half, black_ridges=True, mode="reflect").astype(np.float32), (w, h)) * bw
        refs.append(max(1e-4, 0.28 * float(np.percentile(vs, 98.5))))
    sato_ref = float(np.median(refs))

    # Only exclude thin outer 8-px margin (NO fixed left-top catheter coordinate box!)
    tree_roi = np.ones((h, w), dtype=bool)
    tree_roi[:8, :] = False
    tree_roi[-8:, :] = False
    tree_roi[:, :8] = False
    tree_roi[:, -8:] = False

    V_maps = np.empty((t_cnt, h, w), dtype=np.float32)
    sigma_maps = np.empty((t_cnt, h, w), dtype=np.float32)
    mot_vals = np.zeros(t_cnt, dtype=np.float32)
    acut_raw = np.zeros(t_cnt, dtype=np.float32)

    for t in range(t_cnt):
        img_enh = np.clip(0.55 * (1.0 - d_reg_norm[t]) + 0.45 * i_clahe[t], 0.0, 1.0).astype(np.float32)
        half = cv2.resize(img_enh, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        vs = cv2.resize(sk_sato(half, sigmas=sigmas_half, black_ridges=True, mode="reflect").astype(np.float32), (w, h)) * bw
        v_sq = np.maximum(0.0, vs) ** 2
        v_n = v_sq / (v_sq + sato_ref * sato_ref)
        t_dsa, _, _ = directional_tophat(d_reg[t])
        lum = 0.60 * t_dsa + 0.40 * np.maximum(0.0, t_spatial[t] - 0.65 * t_pre_reg[t])
        lum_n = lum / (lum + 2.8 * sigma_bg + 1e-6)
        raw_g = np.sqrt(np.clip(0.5 * v_n + 0.5 * grey_dilation(v_n, size=(3, 3)), 0.0, 1.0) * np.clip(lum_n, 0.0, 1.0))
        g_sh = np.maximum(0.0, raw_g - 0.075) / 0.925
        e_g = np.power(g_sh, 1.25) / (np.power(g_sh, 1.25) + np.power(0.32, 1.25))
        bolus_g = d_reg[t] / (d_reg[t] + 2.2 * sigma_bg + 1e-6)
        V_maps[t] = (e_g * np.power(bolus_g, 0.75)).astype(np.float32)

        sig_h, _ = estimate_local_radius(half, sigmas=sigmas_half)
        sigma_maps[t] = cv2.resize(sig_h * 2.0, (w, h), interpolation=cv2.INTER_NEAREST)

        # Motion metric considers +/-1 and +/-2 so frames next to a massive systolic snap are slightly penalized
        diffs = []
        for dt, wt in ((-1, 1.0), (1, 1.0), (-2, 0.35), (2, 0.35)):
            nb = t + dt
            if 0 <= nb < t_cnt:
                diffs.append((wt, float(np.mean(np.abs(t_spatial[t] - t_spatial[nb])))))
        mot_vals[t] = sum(wt * d for wt, d in diffs) / max(sum(wt for wt, _ in diffs), 1e-6)

    pre_q98 = float(np.percentile(V_maps[pre_indices][:, tree_roi], 98.0))
    tau_l = float(np.clip(3.0 * pre_q98, 0.18, 0.35))
    tau_h = float(np.clip(5.0 * pre_q98, 0.32, 0.55))

    m_top = np.zeros(t_cnt, dtype=np.float32)
    m_ent = np.zeros(t_cnt, dtype=np.float32)
    l_tot = np.zeros(t_cnt, dtype=np.float32)
    l_lcc = np.zeros(t_cnt, dtype=np.float32)
    n_bif = np.zeros(t_cnt, dtype=np.int32)
    s_prox = np.zeros(t_cnt, dtype=np.float32)
    s_dist = np.zeros(t_cnt, dtype=np.float32)

    grid_n = 8
    gy = np.minimum(np.arange(h) // (h // grid_n), grid_n - 1)
    gx = np.minimum(np.arange(w) // (w // grid_n), grid_n - 1)
    cell_id = (gy[:, None] * grid_n + gx[None, :]).astype(np.int32)

    for t in range(t_cnt):
        vt = V_maps[t] * tree_roi
        st = sigma_maps[t]
        mask = remove_small_objects(apply_hysteresis_threshold(vt, tau_l, tau_h), max_size=11)
        skel = skeletonize(mask)
        tot_len = float(np.sum(skel))
        l_tot[t] = tot_len

        lbl, nc = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        if nc > 0 and tot_len > 0:
            clens = np.bincount(lbl[skel].ravel(), minlength=nc + 1)[1:]
            top2 = np.argsort(clens)[::-1][:2]
            lcc_len = float(np.sum(clens[top2]))
            nbif = _count_bif(skel & np.isin(lbl, top2 + 1))
        else:
            lcc_len = 0.0
            nbif = 0
        l_lcc[t] = lcc_len
        n_bif[t] = nbif

        # Require branching complexity >= 2 so an unbranched early catheter frame scores near 0
        branch_gate = min(1.0, float(nbif) / 25.0)
        m_top[t] = 0.0 if t in pre_set else lcc_len * (1.0 + 0.16 * np.log1p(nbif)) * (0.25 + 0.75 * branch_gate)

        active = vt > tau_l
        wts = vt[active]
        tmass = float(np.sum(wts))
        if tmass > 1e-4 and t not in pre_set:
            oct_b = np.where(st[active] <= 1.5, 0, np.where(st[active] <= 2.9, 1, 2)).astype(np.int32)
            hist = np.bincount(cell_id[active] * 3 + oct_b, weights=wts, minlength=grid_n * grid_n * 3).astype(np.float64)
            p = hist / (np.sum(hist) + 1e-12)
            H = float(-np.sum(p * np.log(p + 1e-12)))
            m_ent[t] = float(np.exp(H) * np.log1p(tmass))

        s_prox[t] = float(np.sum(vt[active & (st >= 2.8)]))
        s_dist[t] = float(np.sum(vt[active & (st <= 2.0)]))

        if np.any(mask):
            perim = binary_dilation(mask, structure=disk(1)) ^ mask
            if np.any(perim):
                acut_raw[t] = float(np.mean(_grad_mag(a_smooth[t])[perim]))

    min_m = float(np.min(mot_vals[post_ids]))
    med_m = float(np.median(mot_vals[post_ids]))
    acut_n = acut_raw / max(float(np.max(acut_raw)), 1e-6)
    q_sharp = np.where(
        [t in pre_set for t in range(t_cnt)],
        0.0,
        np.sqrt(np.clip(acut_n, 0.0, 1.0)) * np.exp(-0.85 * np.maximum(0.0, mot_vals - min_m) / (med_m + 1e-6)),
    ).astype(np.float32)

    sp_n = s_prox / max(float(np.max(s_prox)), 1e-8)
    sd_n = s_dist / max(float(np.max(s_dist)), 1e-8)
    r_conn = l_lcc / (l_tot + 20.0)
    phi_c = np.where(
        [t in pre_set for t in range(t_cnt)],
        0.0,
        np.sqrt(2.0 * sp_n * sd_n / (sp_n + sd_n + 1e-6)) * np.sqrt(np.clip(r_conn, 0.0, 1.0)),
    ).astype(np.float32)

    mt_n = m_top / max(float(np.max(m_top)), 1e-8)
    me_n = m_ent / max(float(np.max(m_ent)), 1e-8)
    ph_n = phi_c / max(float(np.max(phi_c)), 1e-8)
    qs_n = q_sharp / max(float(np.max(q_sharp)), 1e-8)

    i_tree = np.zeros(t_cnt, dtype=np.float32)
    for t in range(t_cnt):
        if t in pre_set:
            continue
        i_tree[t] = float(
            (max(mt_n[t], 1e-8) ** 0.30)
            * (max(me_n[t], 1e-8) ** 0.25)
            * (max(ph_n[t], 1e-8) ** 0.25)
            * (max(qs_n[t], 1e-8) ** 0.20)
        )

    t_star = int(np.argmax(i_tree))
    return {
        "t_star": t_star,
        "I_tree": i_tree,
        "M_topology": mt_n,
        "M_entropy": me_n,
        "Phi_complete": ph_n,
        "Q_sharp": qs_n,
        "L_skel_total": l_tot,
        "L_lcc": l_lcc,
        "N_bif": n_bif,
        "motion": mot_vals,
        "acutance": acut_raw,
        "S_prox_norm": sp_n,
        "S_dist_norm": sd_n,
        "R_conn": r_conn,
    }
