"""V5 Module (3): Global artifact / guiding-catheter / aortic-sinus-edge triage.

Evaluates ALL surviving tree edges uniformly across the full image using physics-based cues:
  1. Early pre-contrast static shadow presence (T_pre_reg ratio & pre-contrast bilateral contrast)
  2. Guiding-catheter proximity, tangent parallelism, and flat/double-edge wall profile
  3. Cross-sectional bilateral dark-lumen contrast vs one-sided step-edge asymmetry
  4. Local optical-flow motion coherence vs neighboring tree branches
  5. Contrast kinetics (pre-injection arrival, low bolus gain, hold-out persistence)
  6. Branching / subtree protection (never cascade-deletes a branch with surviving children!)

Decouples `existence_status` from `link_status`. Only high-confidence leaf artifacts with
multiple corroborating cues and weak bilateral lumen exit the final tree (saved separately
in `removed_artifacts.json`); suspected artifacts stay inside the complete inspectable tree
with explicit `SUSPECTED_ARTIFACT` flags. Zero hardcoded coordinates, regions, or branch IDs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from v3.fusion import warp_with_flow


def _polyline_normals_and_tangents(pts_yx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    if n >= 3:
        dy = np.gradient(gaussian_filter1d(arr[:, 0], sigma=1.2, mode="nearest"))
        dx = np.gradient(gaussian_filter1d(arr[:, 1], sigma=1.2, mode="nearest"))
    elif n == 2:
        dy = np.full(n, arr[1, 0] - arr[0, 0], dtype=np.float32)
        dx = np.full(n, arr[1, 1] - arr[0, 1], dtype=np.float32)
    else:
        return (
            np.array([1.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
        )
    nm = np.sqrt(dx * dx + dy * dy) + 1e-6
    ty = dy / nm
    tx = dx / nm
    ny = tx
    nx = -ty
    return ty.astype(np.float32), tx.astype(np.float32), ny.astype(np.float32), nx.astype(np.float32)


def _bilat_and_step_profile(
    pts_yx: np.ndarray,
    img: np.ndarray,
    flank_dists: Sequence[float] = (3.0, 4.5, 6.0),
) -> Dict[str, float]:
    """Measure bilateral dark-lumen contrast (bright peak in A/T) and one-sided step asymmetry."""
    h, w = img.shape
    n = pts_yx.shape[0]
    if n < 2:
        return {"min_med": 0.0, "min_pos": 0.0, "max_med": 0.0, "asym_med": 0.0, "unimodal_frac": 0.0}
    _, _, ny, nx = _polyline_normals_and_tangents(pts_yx)
    arr = pts_yx.astype(np.float32)
    iy = np.clip(np.round(arr[:, 0]).astype(np.int32), 0, h - 1)
    ix = np.clip(np.round(arr[:, 1]).astype(np.int32), 0, w - 1)
    c_val = img[iy, ix]

    best_min = np.full(n, -1e6, dtype=np.float32)
    best_max = np.full(n, -1e6, dtype=np.float32)
    best_asym = np.zeros(n, dtype=np.float32)
    for d in flank_dists:
        ly = np.clip(np.round(arr[:, 0] + d * ny).astype(np.int32), 0, h - 1)
        lx = np.clip(np.round(arr[:, 1] + d * nx).astype(np.int32), 0, w - 1)
        ry = np.clip(np.round(arr[:, 0] - d * ny).astype(np.int32), 0, h - 1)
        rx = np.clip(np.round(arr[:, 1] - d * nx).astype(np.int32), 0, w - 1)
        ld = c_val - img[ly, lx]
        rd = c_val - img[ry, rx]
        mn = np.minimum(ld, rd)
        mx = np.maximum(ld, rd)
        imp = mn > best_min
        best_min = np.where(imp, mn, best_min)
        best_max = np.where(imp, mx, best_max)
        asym = np.where(mx > 0.02, np.clip((mx - np.maximum(0.0, mn)) / np.maximum(np.abs(mx), 0.03), 0.0, 1.0), 0.0)
        best_asym = np.where(imp, asym, best_asym)

    # Check unimodal profile vs flat-plate / double-edge (compare center vs +-1.5 px vs +-4.5 px)
    hy1 = np.clip(np.round(arr[:, 0] + 1.5 * ny).astype(np.int32), 0, h - 1)
    hx1 = np.clip(np.round(arr[:, 1] + 1.5 * nx).astype(np.int32), 0, w - 1)
    hy2 = np.clip(np.round(arr[:, 0] - 1.5 * ny).astype(np.int32), 0, h - 1)
    hx2 = np.clip(np.round(arr[:, 1] - 1.5 * nx).astype(np.int32), 0, w - 1)
    mid_avg = 0.5 * (img[hy1, hx1] + img[hy2, hx2])
    fy1 = np.clip(np.round(arr[:, 0] + 5.0 * ny).astype(np.int32), 0, h - 1)
    fx1 = np.clip(np.round(arr[:, 1] + 5.0 * nx).astype(np.int32), 0, w - 1)
    fy2 = np.clip(np.round(arr[:, 0] - 5.0 * ny).astype(np.int32), 0, h - 1)
    fx2 = np.clip(np.round(arr[:, 1] - 5.0 * nx).astype(np.int32), 0, w - 1)
    outer_avg = 0.5 * (img[fy1, fx1] + img[fy2, fx2])
    unimodal = (c_val >= mid_avg - 0.01) & (mid_avg > outer_avg + 0.005)

    return {
        "min_med": float(np.median(best_min)),
        "min_pos": float(np.mean(best_min > 0.0)),
        "max_med": float(np.median(best_max)),
        "asym_med": float(np.median(best_asym)),
        "unimodal_frac": float(np.mean(unimodal)),
    }


def _double_edge_wall_score(pts_yx: np.ndarray, a_img: np.ndarray) -> float:
    """Detect equidistant parallel double-edge / flat radiopaque plate profile along normals."""
    h, w = a_img.shape
    if pts_yx.shape[0] < 3:
        return 0.0
    _, _, ny, nx = _polyline_normals_and_tangents(pts_yx)
    arr = pts_yx.astype(np.float32)
    gx = cv2.Sobel(a_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a_img, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    # Sample cross-section gradient at distances -7..+7 px
    ds = np.array([-7.0, -5.5, -4.0, -2.5, -1.0, 0.0, 1.0, 2.5, 4.0, 5.5, 7.0], dtype=np.float32)
    hits = 0
    for i in range(arr.shape[0]):
        ys = np.clip(np.round(arr[i, 0] + ds * ny[i]).astype(np.int32), 0, h - 1)
        xs = np.clip(np.round(arr[i, 1] + ds * nx[i]).astype(np.int32), 0, w - 1)
        prof_a = a_img[ys, xs]
        prof_g = gmag[ys, xs]
        left_g = float(np.max(prof_g[:3]))   # -7..-4 px
        right_g = float(np.max(prof_g[-3:])) # +4..+7 px
        mid_dip = float(np.mean(prof_a[4:7])) < float(np.mean([prof_a[2], prof_a[8]])) - 0.015
        flat_plate = (left_g > 0.16 and right_g > 0.16 and float(np.std(prof_a[3:8])) < 0.035)
        if (left_g > 0.18 and right_g > 0.18 and mid_dip) or flat_plate:
            hits += 1
    return float(hits / max(1, arr.shape[0]))


def _precompute_catheter_geom(catheter_mask: np.ndarray) -> Dict[str, object]:
    h, w = catheter_mask.shape
    c_bool = catheter_mask.astype(bool)
    if not np.any(c_bool):
        return {"has_cath": False, "dt": np.full((h, w), 999.0, dtype=np.float32), "ty": np.zeros((h, w)), "tx": np.zeros((h, w))}
    dt, idxs = distance_transform_edt(~c_bool, return_indices=True)
    # Approximate tangent of catheter mask via smoothed structure tensor on binary/blurred mask
    sm = cv2.GaussianBlur(c_bool.astype(np.float32), (0, 0), 2.5)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    # Tangent is perpendicular to gradient
    ty = gx
    tx = -gy
    nm = np.sqrt(tx * tx + ty * ty) + 1e-6
    ty = (ty / nm).astype(np.float32)
    tx = (tx / nm).astype(np.float32)
    return {"has_cath": True, "dt": dt.astype(np.float32), "idxs": idxs, "ty": ty, "tx": tx}


def _subtree_sizes(edges: List[Dict[str, object]]) -> Dict[int, int]:
    ch: Dict[int, List[int]] = defaultdict(list)
    for e in edges:
        if e["in_final_tree"]:
            p = int(e["parent_branch_id"])
            if p > 0:
                ch[p].append(int(e["branch_id"]))
    memo: Dict[int, int] = {}

    def _dfs(bid: int) -> int:
        if bid in memo:
            return memo[bid]
        tot = 0
        for c in ch.get(bid, []):
            tot += 1 + _dfs(c)
        memo[bid] = tot
        return tot

    for e in edges:
        if e["in_final_tree"]:
            _dfs(int(e["branch_id"]))
    return memo


def triage_artifacts_globally(
    t_star: int,
    nodes_in: List[Dict[str, object]],
    edges_in: List[Dict[str, object]],
    polys_in: Dict[int, np.ndarray],
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    mc_ts: Dict[str, object],
    root_data: Dict[str, object],
    allow_removals: bool = True,
) -> Dict[str, object]:
    """Run global multi-cue artifact/catheter/sinus-edge triage across every surviving edge."""
    node_map: Dict[int, Dict[str, object]] = {int(n["node_id"]): dict(n) for n in nodes_in}
    edges: List[Dict[str, object]] = [dict(e) for e in edges_in]
    polys: Dict[int, np.ndarray] = {int(k): np.asarray(v, dtype=np.int32).copy() for k, v in polys_in.items()}

    a_kf = seq_data["A_smooth"][t_star].astype(np.float32)
    t_kf = seq_data["T_spatial"][t_star].astype(np.float32)
    t_pre_kf = seq_data["T_pre_reg"][t_star].astype(np.float32)
    t_res_kf = np.maximum(0.0, t_kf - 0.65 * t_pre_kf).astype(np.float32)
    t_inj = int(seq_data["t_inj"])
    h, w = a_kf.shape

    # Gather registered pre-contrast frame(s) from mc_ts to verify true static shadow presence
    sample_times = [int(x) for x in mc_ts.get("sample_times", [])]
    a_stack = mc_ts.get("a_stack")
    pre_s_idxs = [i for i, tt in enumerate(sample_times) if tt < max(1, t_inj - 1)]
    if a_stack is not None and pre_s_idxs:
        a_pre_mc = np.median(a_stack[pre_s_idxs], axis=0).astype(np.float32)
    else:
        pre_indices = [int(x) for x in seq_data.get("pre_indices", [0, 1, 2])]
        a_pre_mc = np.median(seq_data["A_smooth"][pre_indices], axis=0).astype(np.float32)

    # Catheter mask from border-box-free V3 detector
    cath_mask = np.asarray(root_data.get("catheter_lumen", np.zeros((h, w), dtype=bool)), dtype=bool)
    cath_geom = _precompute_catheter_geom(cath_mask)

    # Reliable build neighbor flows for local motion-outlier comparison
    build_flows = fusion_data.get("build_flows", {})
    build_fb = fusion_data.get("build_fb_errs", {})
    flow_list = []
    for nb, fl in sorted(build_flows.items()):
        if int(nb) == t_star:
            continue
        fe = build_fb.get(nb)
        flow_list.append((int(nb), fl, fe))

    # Precompute median flow vector per surviving edge for neighbor comparison
    edge_flow_vecs: Dict[int, Dict[int, np.ndarray]] = {}
    edge_centroids: Dict[int, Tuple[float, float]] = {}
    for e in edges:
        if not e["in_final_tree"]:
            continue
        bid = int(e["branch_id"])
        pts = polys[bid]
        edge_centroids[bid] = (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))
        edge_flow_vecs[bid] = {}
        iy = np.clip(pts[:, 0], 0, h - 1)
        ix = np.clip(pts[:, 1], 0, w - 1)
        for nb, fl, fe in flow_list:
            if fe is not None:
                ok = fe[iy, ix] <= 2.8
                if np.sum(ok) >= max(2, iy.size // 4):
                    edge_flow_vecs[bid][nb] = np.median(fl[iy[ok], ix[ok]], axis=0).astype(np.float32)
            else:
                edge_flow_vecs[bid][nb] = np.median(fl[iy, ix], axis=0).astype(np.float32)

    sub_sizes = _subtree_sizes(edges)
    triage_records: List[Dict[str, object]] = []
    removed_records: List[Dict[str, object]] = []

    surv = [e for e in edges if e["in_final_tree"]]
    for e in surv:
        bid = int(e["branch_id"])
        pts = polys[bid]
        iy = np.clip(pts[:, 0], 0, h - 1)
        ix = np.clip(pts[:, 1], 0, w - 1)
        length_px = float(e.get("length_px", 0.0))
        mean_r = float(e.get("mean_radius_px", 3.0))
        f_pv = float(e.get("f_persist_val", 0.5))
        f_bol = float(e.get("f_bolus", 0.5))
        t_arr = float(e.get("t_arr", t_inj + 5.0))
        peak_gain = float(e.get("peak_gain", 0.2))
        cat_lik_v4 = float(e.get("catheter_likelihood", 0.0))
        ex_score = float(e.get("existence_score", 0.5))
        is_root_seed = (str(e.get("link_source", "")) == "root_seed")
        n_desc = int(sub_sizes.get(bid, 0))
        is_leaf = (n_desc == 0)

        # Cue 1: Pre-contrast static shadow presence
        t_kf_med = float(np.median(t_kf[iy, ix]))
        t_pre_med = float(np.median(t_pre_kf[iy, ix]))
        t_static_ratio = float(np.clip(t_pre_med / max(t_kf_med, 0.015), 0.0, 1.5))

        pa_kf = _bilat_and_step_profile(pts, a_kf)
        pa_pre = _bilat_and_step_profile(pts, a_pre_mc)
        pt_res = _bilat_and_step_profile(pts, t_res_kf)

        pre_bilat_ratio = 0.0
        if pa_pre["min_med"] > 0.01:
            pre_bilat_ratio = float(np.clip(pa_pre["min_med"] / max(pa_kf["min_med"], 0.025), 0.0, 1.5))
        pre_static_score = float(
            np.clip(
                0.45 * np.clip((t_static_ratio - 0.30) / 0.55, 0.0, 1.0)
                + 0.40 * np.clip((pre_bilat_ratio - 0.25) / 0.55, 0.0, 1.0)
                + 0.15 * np.clip((pa_pre["min_pos"] - 0.45) / 0.40, 0.0, 1.0),
                0.0,
                1.0,
            )
        )

        # Cue 2: Catheter proximity, parallelism, and flat/double-edge wall profile
        if cath_geom["has_cath"]:
            d_cath = cath_geom["dt"][iy, ix]
            cath_prox_frac = float(np.mean(d_cath <= 12.0))
            cath_dist_med = float(np.median(d_cath))
            ty_e, tx_e, _, _ = _polyline_normals_and_tangents(pts)
            n_y_idx = cath_geom["idxs"][0][iy, ix]
            n_x_idx = cath_geom["idxs"][1][iy, ix]
            c_ty = cath_geom["ty"][n_y_idx, n_x_idx]
            c_tx = cath_geom["tx"][n_y_idx, n_x_idx]
            par_cos = np.abs(ty_e * c_ty + tx_e * c_tx)
            near_mask = d_cath <= 14.0
            cath_parallel_frac = float(np.mean(par_cos[near_mask] >= 0.80)) if np.any(near_mask) else 0.0
        else:
            cath_prox_frac = 0.0
            cath_dist_med = 999.0
            cath_parallel_frac = 0.0
        dbl_edge_score = _double_edge_wall_score(pts, a_kf)
        # Parallel to catheter counts strongly; perpendicular offshoots (like proximal branches) do NOT!
        cath_align_term = cath_prox_frac * cath_parallel_frac
        cath_double_edge_score = float(
            np.clip(
                0.42 * cath_align_term
                + 0.30 * dbl_edge_score
                + 0.28 * np.clip((cat_lik_v4 - 0.25) / 0.55, 0.0, 1.0),
                0.0,
                1.0,
            )
        )

        # Cue 3: Bilateral dark-lumen contrast vs one-sided step edge
        weak_a_bilat = float(np.clip((0.55 - pa_kf["min_pos"]) / 0.55, 0.0, 1.0))
        weak_t_res_bilat = float(np.clip((0.55 - pt_res["min_pos"]) / 0.55, 0.0, 1.0))
        step_asym = max(pa_kf["asym_med"], pt_res["asym_med"])
        thick_short_pen = float(np.clip((mean_r - 4.2) / 2.2, 0.0, 1.0)) * float(np.clip((25.0 - length_px) / 15.0, 0.0, 1.0))
        step_weak_bilat_score = float(
            np.clip(
                0.35 * weak_a_bilat
                + 0.25 * weak_t_res_bilat
                + 0.25 * step_asym
                + 0.15 * thick_short_pen,
                0.0,
                1.0,
            )
        )

        # Cue 4: Local optical-flow motion coherence vs neighboring tree edges
        cy, cx = edge_centroids[bid]
        vel_devs = []
        for nb, _, _ in flow_list:
            if nb not in edge_flow_vecs[bid]:
                continue
            v_self = edge_flow_vecs[bid][nb]
            nb_vs = []
            for obid, (oy, ox) in edge_centroids.items():
                if obid == bid or nb not in edge_flow_vecs[obid]:
                    continue
                if math.hypot(oy - cy, ox - cx) <= 45.0:
                    nb_vs.append(edge_flow_vecs[obid][nb])
            if len(nb_vs) >= 2:
                v_med = np.median(np.stack(nb_vs, axis=0), axis=0)
                vel_devs.append(float(np.linalg.norm(v_self - v_med)))
        vel_dev_med = float(np.median(vel_devs)) if vel_devs else 0.0
        motion_outlier_score = float(np.clip((vel_dev_med - 1.2) / 3.0, 0.0, 1.0))

        # Cue 5: Contrast kinetics (pre-injection arrival, weak gain, poor hold-out persistence)
        early_arr_pen = float(np.clip(((t_inj - 1.0) - t_arr) / 5.0, 0.0, 1.0))
        low_fpv_pen = float(np.clip((0.36 - f_pv) / 0.28, 0.0, 1.0))
        low_gain_pen = float(np.clip((0.18 - peak_gain) / 0.14, 0.0, 1.0))
        kinetics_artifact_score = float(np.clip(0.35 * early_arr_pen + 0.45 * low_fpv_pen + 0.20 * low_gain_pen, 0.0, 1.0))

        cues = {
            "pre_static": pre_static_score,
            "cath_double_edge": cath_double_edge_score,
            "step_weak_bilat": step_weak_bilat_score,
            "motion_outlier": motion_outlier_score,
            "kinetics_artifact": kinetics_artifact_score,
        }
        n_strong_cues = sum(1 for v in cues.values() if v >= 0.55)
        artifact_score = float(
            0.28 * pre_static_score
            + 0.22 * cath_double_edge_score
            + 0.24 * step_weak_bilat_score
            + 0.12 * motion_outlier_score
            + 0.14 * kinetics_artifact_score
        )

        # Conservative protections:
        #   - NEVER remove a branch that anchors a surviving subtree (n_desc > 0)
        #   - NEVER remove a root_seed edge
        #   - NEVER remove a branch with strong bilateral dark lumen in keyframe (pa_kf["min_pos"] >= 0.48 and pa_kf["min_med"] >= 0.015)
        #   - NEVER remove a long persistent branch (length >= 25 and f_pv >= 0.40)
        has_clear_bilat_lumen = (pa_kf["min_pos"] >= 0.48 and pa_kf["min_med"] >= 0.015) or (
            pt_res["min_pos"] >= 0.55 and pt_res["min_med"] >= 0.010
        )
        protected_long = (length_px >= 25.0 and f_pv >= 0.40)
        strong_cath_parallel_static = (
            cath_prox_frac >= 0.65 and cath_parallel_frac >= 0.60 and pre_static_score >= 0.55
        )

        # Decision decoupled from link_status!
        reasons = []
        if pre_static_score >= 0.50:
            reasons.append(f"pre_static={pre_static_score:.2f}(t_rat={t_static_ratio:.2f},preB_rat={pre_bilat_ratio:.2f})")
        if cath_double_edge_score >= 0.50:
            reasons.append(f"cath_dbl={cath_double_edge_score:.2f}(prox={cath_prox_frac:.2f},par={cath_parallel_frac:.2f},dbl={dbl_edge_score:.2f})")
        if step_weak_bilat_score >= 0.50:
            reasons.append(f"step_weak={step_weak_bilat_score:.2f}(a_pos={pa_kf['min_pos']:.2f},asym={step_asym:.2f},r={mean_r:.2f})")
        if motion_outlier_score >= 0.50:
            reasons.append(f"mot_out={motion_outlier_score:.2f}(dev={vel_dev_med:.2f}px)")
        if kinetics_artifact_score >= 0.50:
            reasons.append(f"kin={kinetics_artifact_score:.2f}(t_arr={t_arr:.1f},fpv={f_pv:.2f},gain={peak_gain:.2f})")

        cath_par_step = (
            cath_prox_frac >= 0.70 and cath_parallel_frac >= 0.70 and step_weak_bilat_score >= 0.65 and length_px >= 5.0
        )
        static_low_persist = (
            t_static_ratio >= 0.43 and f_pv < 0.30 and length_px >= 5.0
        )
        thick_short_stub = (
            mean_r >= 5.2 and length_px <= 18.0 and f_pv < 0.25 and pa_pre["min_med"] > 0.0
        )

        if cath_par_step:
            reasons.append(f"cath_parallel_step(prox={cath_prox_frac:.2f},par={cath_parallel_frac:.2f},a_pos={pa_kf['min_pos']:.2f},asym={step_asym:.2f})")
        if static_low_persist:
            reasons.append(f"static_low_persist(t_stat={t_static_ratio:.2f},fpv={f_pv:.2f},t_arr={t_arr:.1f})")
        if thick_short_stub:
            reasons.append(f"thick_short_stub(r={mean_r:.2f},L={length_px:.1f},fpv={f_pv:.2f},preA={pa_pre['min_med']:.4f})")

        can_remove = (
            allow_removals
            and is_leaf
            and (not is_root_seed)
            and (not protected_long)
            and (not has_clear_bilat_lumen)
            and (
                (artifact_score >= 0.64 and n_strong_cues >= 3)
                or (strong_cath_parallel_static and not has_clear_bilat_lumen and f_pv < 0.30)
            )
        )
        is_suspected = (
            (artifact_score >= 0.42 and n_strong_cues >= 2)
            or (pre_static_score >= 0.58 and pt_res["min_med"] <= 0.015)
            or (step_weak_bilat_score >= 0.65 and mean_r >= 4.5 and f_pv < 0.32 and length_px >= 5.0)
            or (cat_lik_v4 >= 0.52 and cath_parallel_frac >= 0.50 and length_px >= 5.0)
            or cath_par_step
            or static_low_persist
            or thick_short_stub
        )

        if can_remove:
            triage_status = "REMOVED_HIGH_CONF_ARTIFACT"
            existence_status = "REJECTED_ARTIFACT"
            e["in_final_tree"] = False
            e["verdict"] = "REMOVED_HIGH_CONF_ARTIFACT"
        elif is_suspected:
            triage_status = "SUSPECTED_ARTIFACT_FLAGGED"
            existence_status = "SUSPECTED_ARTIFACT"
            e["verdict"] = "SUSPECTED_ARTIFACT"
        elif ex_score < 0.34 or (f_pv < 0.24 and pt_res["min_pos"] < 0.50):
            triage_status = "KEEP_UNCERTAIN_LOW_CONTRAST"
            existence_status = "UNCERTAIN_LOW_CONTRAST"
            e["verdict"] = "UNCERTAIN_OR_LOW_CONTRAST"
        else:
            triage_status = "KEEP_CONFIRMED"
            existence_status = "CONFIRMED_VESSEL"
            e["verdict"] = "CONFIRMED_VESSEL"

        # Record transparent metrics on edge dict
        e["artifact_score"] = round(artifact_score, 4)
        e["artifact_triage"] = triage_status
        e["existence_status"] = existence_status
        e["n_artifact_strong_cues"] = int(n_strong_cues)
        e["pre_static_score"] = round(pre_static_score, 4)
        e["cath_double_edge_score"] = round(cath_double_edge_score, 4)
        e["cath_parallel_frac"] = round(cath_parallel_frac, 4)
        e["step_weak_bilat_score"] = round(step_weak_bilat_score, 4)
        e["motion_outlier_score"] = round(motion_outlier_score, 4)
        e["kinetics_artifact_score"] = round(kinetics_artifact_score, 4)
        e["artifact_reasons"] = ";".join(reasons) if reasons else "clean"
        e["subtree_desc_count"] = int(n_desc)
        e["t_static_ratio"] = round(t_static_ratio, 3)
        e["bilat_a_kf_pos_v5"] = round(pa_kf["min_pos"], 3)
        e["bilat_a_kf_med_v5"] = round(pa_kf["min_med"], 4)
        e["bilat_a_pre_med_v5"] = round(pa_pre["min_med"], 4)
        e["bilat_t_res_pos_v5"] = round(pt_res["min_pos"], 3)
        e["bilat_t_res_med_v5"] = round(pt_res["min_med"], 4)
        e["step_asym_v5"] = round(step_asym, 3)
        e["double_edge_wall_v5"] = round(dbl_edge_score, 3)

        rec = {
            "branch_id": bid,
            "v4_branch_id": str(e.get("v4_branch_id", bid)),
            "parent_branch_id": int(e["parent_branch_id"]),
            "from_xy": [int(e["from_x"]), int(e["from_y"])],
            "to_xy": [int(e["to_x"]), int(e["to_y"])],
            "length_px": round(length_px, 2),
            "mean_radius_px": round(mean_r, 2),
            "is_leaf": is_leaf,
            "subtree_desc_count": int(n_desc),
            "existence_score": round(ex_score, 4),
            "link_score": round(float(e.get("link_score", 0.0)), 4),
            "existence_status": existence_status,
            "link_status": str(e.get("link_status", "STABLE_LINK")),
            "artifact_triage": triage_status,
            "artifact_score": round(artifact_score, 4),
            "n_strong_cues": int(n_strong_cues),
            "cues": {k: round(v, 4) for k, v in cues.items()},
            "details": {
                "t_static_ratio": round(t_static_ratio, 3),
                "pre_bilat_ratio": round(pre_bilat_ratio, 3),
                "bilat_a_kf_med": round(pa_kf["min_med"], 4),
                "bilat_a_kf_pos": round(pa_kf["min_pos"], 3),
                "bilat_a_pre_med": round(pa_pre["min_med"], 4),
                "bilat_t_res_med": round(pt_res["min_med"], 4),
                "bilat_t_res_pos": round(pt_res["min_pos"], 3),
                "step_asym": round(step_asym, 3),
                "unimodal_frac_a": round(pa_kf["unimodal_frac"], 3),
                "cath_dist_med_px": round(cath_dist_med, 1),
                "cath_prox_frac": round(cath_prox_frac, 3),
                "cath_parallel_frac": round(cath_parallel_frac, 3),
                "double_edge_wall": round(dbl_edge_score, 3),
                "catheter_likelihood_v4": round(cat_lik_v4, 3),
                "vel_dev_med_px": round(vel_dev_med, 2),
                "f_persist_val": round(f_pv, 4),
                "f_bolus": round(f_bol, 4),
                "t_arr": round(t_arr, 2),
                "peak_gain": round(peak_gain, 3),
                "has_clear_bilat_lumen": bool(has_clear_bilat_lumen),
                "protected_long": bool(protected_long),
            },
            "reasons": reasons,
        }
        triage_records.append(rec)
        if can_remove:
            removed_records.append({**rec, "poly_xy": [[int(p[1]), int(p[0])] for p in pts]})

    # Clean up unused nodes left by removed leaf artifacts
    active_nids = set()
    for e in edges:
        if e["in_final_tree"]:
            active_nids.add(int(e["from_node_id"]))
            active_nids.add(int(e["to_node_id"]))
    node_rows = [n for nid, n in node_map.items() if nid in active_nids]

    counts: Dict[str, int] = defaultdict(int)
    for r in triage_records:
        counts[r["artifact_triage"]] += 1

    return {
        "nodes_table": node_rows,
        "edges_table": edges,
        "polys": polys,
        "triage_records": triage_records,
        "removed_artifacts": removed_records,
        "counts": dict(counts),
    }
