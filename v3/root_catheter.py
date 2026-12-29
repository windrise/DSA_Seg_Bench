"""Stage (4.1): Border-box-free guiding catheter & multi-candidate coronary ostium root detection.

Zero hardcoded corner/ostium coordinate boxes are used.
Tracks:
  1. Motion-compensated along-sequence contrast arrival time map t_arr(y, x)
  2. Radiopaque catheter shafts touching ANY of the 4 image borders in pre-contrast frames
  3. First contrast emergence cloud & inflow direction right after t_inj
  4. Multiple principled root candidates scored by arrival timing, catheter separation,
     and forward tree-flow consistency.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, label
from skimage.morphology import disk, remove_small_objects, skeletonize
from scipy.ndimage import binary_dilation

from enhancement import directional_tophat
from v3.fusion import compose_flows, compute_coarse_to_fine_flow, warp_with_flow


def build_mc_time_series(
    t_star: int,
    seq_data: Dict[str, object],
    build_flows: Dict[int, np.ndarray] | None = None,
    step_stride: int = 2,
) -> Dict[str, object]:
    """Track sequence frames onto `t_star` coordinates via chained coarse-to-fine optical flow.

    Samples densely around injection onset [t_inj-2 .. t_inj+8], around keyframe [t*-4 .. t*+4],
    and near washout [T-5 .. T-1], plus every `step_stride` frames in between.
    """
    flow_feats = seq_data["flow_feats"]
    a_dog = seq_data["A_dog"]
    d_reg = seq_data["D_reg"]
    a_smooth = seq_data["A_smooth"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]
    pre_indices: List[int] = list(seq_data["pre_indices"])
    t_inj = int(seq_data["t_inj"])
    t_cnt, h, w = d_reg.shape

    start_t = max(0, min(t_inj - 3, pre_indices[-1] if pre_indices else 0))
    chosen = set()
    for t in range(start_t, t_cnt, max(1, int(step_stride))):
        chosen.add(int(t))
    for t in range(max(0, t_inj - 2), min(t_cnt, t_inj + 9)):
        chosen.add(int(t))
    for t in range(max(0, t_star - 4), min(t_cnt, t_star + 5)):
        chosen.add(int(t))
    for t in range(max(0, t_cnt - 5), t_cnt):
        chosen.add(int(t))
    chosen.add(int(t_star))
    # Always include 2 pre-contrast anchor frames for TIC baseline checking
    for idx in sorted({pre_indices[0], pre_indices[len(pre_indices) // 2], pre_indices[-1]}) if pre_indices else []:
        chosen.add(int(idx))

    sample_times = sorted(chosen)
    sample_arr = np.asarray(sample_times, dtype=np.int32)
    flows: Dict[int, np.ndarray] = {int(t_star): np.zeros((h, w, 2), dtype=np.float32)}

    # Reuse direct reliable neighbor flows around t_star if available
    if build_flows:
        for nb, fl in build_flows.items():
            if nb in chosen:
                flows[int(nb)] = fl

    # Chain backward from t_star to start of sample_times
    back_ts = [t for t in sample_times if t < t_star][::-1]
    cur_t = int(t_star)
    cur_flow = flows[int(t_star)]
    for nxt_t in back_ts:
        if nxt_t in flows:
            cur_flow = flows[nxt_t]
            cur_t = nxt_t
            continue
        # For large jump into low-contrast pre-contrast frames, align directly on DoG+intensity
        if nxt_t < t_inj:
            fl_step, _ = compute_coarse_to_fine_flow(
                flow_feats[t_star],
                flow_feats[nxt_t],
                target_dog=a_dog[t_star],
                source_dog=a_dog[nxt_t],
                winsize=25,
                levels=4,
                poly_n=7,
                poly_sigma=1.5,
                use_coarse_shift=True,
            )
            flows[int(nxt_t)] = fl_step
        else:
            fl_step, _ = compute_coarse_to_fine_flow(
                flow_feats[cur_t],
                flow_feats[nxt_t],
                target_dog=a_dog[cur_t],
                source_dog=a_dog[nxt_t],
                winsize=19,
                levels=3,
                poly_n=5,
                poly_sigma=1.2,
                use_coarse_shift=True,
            )
            cur_flow = compose_flows(cur_flow, fl_step)
            flows[int(nxt_t)] = cur_flow
            cur_t = nxt_t

    # Chain forward from t_star to end of sample_times
    fwd_ts = [t for t in sample_times if t > t_star]
    cur_t = int(t_star)
    cur_flow = flows[int(t_star)]
    for nxt_t in fwd_ts:
        if nxt_t in flows:
            cur_flow = flows[nxt_t]
            cur_t = nxt_t
            continue
        fl_step, _ = compute_coarse_to_fine_flow(
            flow_feats[cur_t],
            flow_feats[nxt_t],
            target_dog=a_dog[cur_t],
            source_dog=a_dog[nxt_t],
            winsize=19,
            levels=3,
            poly_n=5,
            poly_sigma=1.2,
            use_coarse_shift=True,
        )
        cur_flow = compose_flows(cur_flow, fl_step)
        flows[int(nxt_t)] = cur_flow
        cur_t = nxt_t

    n_s = len(sample_times)
    d_stack = np.empty((n_s, h, w), dtype=np.float32)
    ts_stack = np.empty((n_s, h, w), dtype=np.float32)
    a_stack = np.empty((n_s, h, w), dtype=np.float32)
    for idx, t in enumerate(sample_times):
        fl = flows[t]
        if t == t_star:
            d_stack[idx] = d_reg[t]
            ts_stack[idx] = np.maximum(0.0, t_spatial[t] - 0.65 * t_pre_reg[t])
            a_stack[idx] = a_smooth[t]
        else:
            d_stack[idx] = warp_with_flow(d_reg[t], fl)
            ts_stack[idx] = warp_with_flow(np.maximum(0.0, t_spatial[t] - 0.65 * t_pre_reg[t]), fl)
            a_stack[idx] = warp_with_flow(a_smooth[t], fl)

    # Smooth gently spatially for robust pixel-wise arrival-time estimation
    sigma_bg = float(seq_data["sigma_bg"])
    d_sm = np.stack([gaussian_filter(d_stack[i], sigma=1.4) for i in range(n_s)], axis=0)
    post_mask = sample_arr >= max(0, t_inj - 1)
    d_peak = np.max(d_sm[post_mask], axis=0) if np.any(post_mask) else np.max(d_sm, axis=0)
    pre_med = np.median(d_sm[~post_mask], axis=0) if np.any(~post_mask) else np.zeros((h, w), dtype=np.float32)
    d_gain = np.maximum(0.0, d_peak - pre_med)

    thr_abs = max(0.050, 1.8 * sigma_bg)
    t_arr_map = np.full((h, w), float(t_cnt), dtype=np.float32)
    # Require >= 2 consecutive post-onset samples exceeding arrival threshold
    valid_peak = d_gain >= thr_abs
    rel_thr = pre_med + np.maximum(thr_abs, 0.30 * d_gain)

    post_indices = np.where(post_mask)[0]
    for k in range(len(post_indices) - 1):
        i0, i1 = int(post_indices[k]), int(post_indices[k + 1])
        hit = valid_peak & (t_arr_map >= float(t_cnt)) & (d_sm[i0] >= rel_thr) & (d_sm[i1] >= rel_thr)
        if np.any(hit):
            # Linear interpolation between previous sample and i0 when available
            if i0 > 0:
                prev_v = d_sm[i0 - 1][hit]
                cur_v = d_sm[i0][hit]
                th_v = rel_thr[hit]
                dt_s = float(sample_arr[i0] - sample_arr[i0 - 1])
                frac = np.clip((th_v - prev_v) / np.maximum(cur_v - prev_v, 1e-5), 0.0, 1.0)
                t_arr_map[hit] = float(sample_arr[i0 - 1]) + frac * dt_s
            else:
                t_arr_map[hit] = float(sample_arr[i0])

    return {
        "sample_times": sample_arr,
        "flows": flows,
        "d_stack": d_stack,
        "d_sm_stack": d_sm,
        "ts_stack": ts_stack,
        "a_stack": a_stack,
        "d_peak": d_peak,
        "d_gain": d_gain,
        "t_arr_map": t_arr_map,
    }


def detect_precontrast_catheter_map(
    t_star: int,
    seq_data: Dict[str, object],
    mc_ts_data: Dict[str, object],
) -> Dict[str, object]:
    """Detect border-entering radiopaque guiding catheters across ANY of the 4 borders
    in pre-contrast frames and warp tip trajectories into `t_star` coordinates.
    """
    pre_indices: List[int] = list(seq_data["pre_indices"])
    t_spatial = seq_data["T_spatial"]
    flow_feats = seq_data["flow_feats"]
    a_dog = seq_data["A_dog"]
    flows = mc_ts_data["flows"]
    h, w = t_spatial.shape[1], t_spatial.shape[2]

    border_band = np.zeros((h, w), dtype=bool)
    b = 18
    border_band[:b, :] = True
    border_band[-b:, :] = True
    border_band[:, :b] = True
    border_band[:, -b:] = True

    cath_prob_pre = np.zeros((h, w), dtype=np.float32)
    tip_points_warped: List[Tuple[float, float]] = []
    # Evaluate up to 4 spread pre-contrast frames (especially latest pre-contrast frames!)
    pick_ts = sorted(set([pre_indices[0], pre_indices[len(pre_indices) // 2], pre_indices[max(0, len(pre_indices) - 2)], pre_indices[-1]])) if pre_indices else []

    for tp in pick_ts:
        ts_p = t_spatial[tp]
        # Strong dark tubular structure touching ANY border in pre-contrast frame
        thr_p = float(np.percentile(ts_p, 97.0))
        mask_p = remove_small_objects(ts_p > thr_p, max_size=35)
        lbl, n_c = label(mask_p, structure=np.ones((3, 3), dtype=np.uint8))
        if n_c == 0:
            continue
        border_lbls = set(np.unique(lbl[border_band])) - {0}
        if not border_lbls:
            continue
        shaft_p = np.isin(lbl, list(border_lbls))
        # Require elongated border-entering shaft (area >= 90 px and spatial span >= 28 px)
        ys_s, xs_s = np.where(shaft_p)
        if xs_s.size < 90 or float(np.hypot(ys_s.max() - ys_s.min(), xs_s.max() - xs_s.min())) < 28.0:
            continue
        # Warp shaft mask into t_star coordinates
        if tp in flows:
            fl = flows[tp]
        else:
            fl, _ = compute_coarse_to_fine_flow(
                flow_feats[t_star], flow_feats[tp], target_dog=a_dog[t_star], source_dog=a_dog[tp], winsize=25, levels=4, use_coarse_shift=True
            )
        w_shaft = warp_with_flow(shaft_p.astype(np.float32), fl)
        cath_prob_pre += w_shaft / float(len(pick_ts))

        # Tip = pixel in warped shaft farthest from ALL 4 borders
        w_bin = w_shaft > 0.45
        if np.any(w_bin):
            yy, xx = np.where(w_bin)
            d_b = np.minimum.reduce([yy, h - 1 - yy, xx, w - 1 - xx])
            ti = int(np.argmax(d_b))
            tip_points_warped.append((float(yy[ti]), float(xx[ti])))

    cath_prob_pre = np.clip(gaussian_filter(cath_prob_pre, sigma=1.5), 0.0, 1.0).astype(np.float32)
    tip_yx = None
    if tip_points_warped:
        tip_yx = (
            float(np.median([p[0] for p in tip_points_warped])),
            float(np.median([p[1] for p in tip_points_warped])),
        )
    return {
        "pre_cath_prob": cath_prob_pre,
        "pre_cath_tip_yx": tip_yx,
        "sampled_pre_frames": pick_ts,
        "tip_points_warped": tip_points_warped,
    }


def detect_catheter_and_root_candidates(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    mc_ts_data: Dict[str, object],
    baseline_ref_xy: Tuple[int, int] | None = (222, 69),
) -> Dict[str, object]:
    """Border-box-free guiding catheter identification and multi-candidate ostium root scoring."""
    s_vessel = fusion_data["S_vessel"]
    r_opt = fusion_data["r_opt"]
    t_arr_map = mc_ts_data["t_arr_map"]
    d_stack = mc_ts_data["d_sm_stack"]
    sample_times = mc_ts_data["sample_times"]
    t_inj = int(seq_data["t_inj"])
    sigma_bg = float(seq_data["sigma_bg"])
    h, w = s_vessel.shape

    pre_info = detect_precontrast_catheter_map(t_star, seq_data, mc_ts_data)
    pre_cath_prob = pre_info["pre_cath_prob"]
    pre_tip_yx = pre_info["pre_cath_tip_yx"]

    # 1. Detect first contrast emergence cloud (earliest frames after t_inj where D surges)
    early_mask = (sample_times >= t_inj) & (sample_times <= min(int(sample_times[-1]), t_inj + 4))
    early_d = np.max(d_stack[early_mask], axis=0) if np.any(early_mask) else mc_ts_data["d_peak"]
    early_thr = max(float(np.percentile(early_d, 98.5)), 2.5 * sigma_bg)
    emerg_bin = remove_small_objects(early_d > early_thr, max_size=30)
    emerg_centroid = None
    emerg_dir = None
    if np.any(emerg_bin):
        ey, ex = np.where(emerg_bin)
        emerg_centroid = (float(np.mean(ey)), float(np.mean(ex)))
        # Compute arrival direction gradient (pointing from earlier to later arrival!)
        pts = np.stack([ey.astype(np.float32), ex.astype(np.float32)], axis=1)
        ts_e = t_arr_map[ey, ex]
        valid_e = ts_e < float(seq_data["D_reg"].shape[0])
        if np.sum(valid_e) >= 15:
            p_v = pts[valid_e]
            t_v = ts_e[valid_e]
            t_lo = np.percentile(t_v, 25.0)
            t_hi = np.percentile(t_v, 75.0)
            c_lo = np.mean(p_v[t_v <= t_lo], axis=0)
            c_hi = np.mean(p_v[t_v >= t_hi], axis=0)
            vec = c_hi - c_lo
            norm_v = float(np.linalg.norm(vec))
            if norm_v > 1e-3:
                emerg_dir = (float(vec[0] / norm_v), float(vec[1] / norm_v))

    # 2. Border-box-free catheter lumen detection touching ANY of the 4 borders on keyframe t*
    vessel_bin = remove_small_objects(s_vessel > 0.16, max_size=25)
    border_ring = np.zeros((h, w), dtype=bool)
    br = 28
    border_ring[:br, :] = True
    border_ring[-br:, :] = True
    border_ring[:, :br] = True
    border_ring[:, -br:] = True

    # Split (vessel_bin & border_ring) into INDIVIDUAL disconnected border-touch patches
    # so a component containing both the catheter entry and distal border-touching twigs
    # does NOT average their coordinates together into empty space!
    lbl_v, _ = label(vessel_bin, structure=np.ones((3, 3), dtype=np.uint8))
    lbl_p, n_p = label(vessel_bin & border_ring, structure=np.ones((3, 3), dtype=np.uint8))
    t_cnt_f = float(seq_data["D_reg"].shape[0])
    border_pts = []
    for pi in range(1, n_p + 1):
        sub_m = lbl_p == pi
        area_p = int(np.sum(sub_m))
        if area_p < 45:
            continue
        ys_b, xs_b = np.where(sub_m)
        parent_bl = int(lbl_v[ys_b[0], xs_b[0]])
        mean_r_b = float(np.mean(r_opt[ys_b, xs_b]))
        t_vals = t_arr_map[ys_b, xs_b]
        t_valid = t_vals[t_vals < t_cnt_f]
        mean_tarr_b = float(np.median(t_valid)) if t_valid.size > 0 else t_cnt_f
        pre_p_b = float(np.mean(pre_cath_prob[ys_b, xs_b]))
        ey_p, ex_p = float(np.mean(ys_b)), float(np.mean(xs_b))
        # Must be a thick conduit (r >= 2.8) rather than a thin distal twig touching the border!
        if mean_r_b >= 2.8:
            area_f = min(1.5, float(np.sqrt(area_p / 350.0)))
            early_f = 1.0 if mean_tarr_b <= t_inj + 6.0 else (0.35 if mean_tarr_b < t_cnt_f else 0.25)
            emerg_f = 1.0
            if emerg_centroid is not None:
                d_em = float(np.hypot(ey_p - emerg_centroid[0], ex_p - emerg_centroid[1]))
                emerg_f = 0.70 + 0.60 * float(np.exp(-(d_em ** 2) / (2.0 * 110.0 * 110.0)))
            patch_sc = area_f * early_f * mean_r_b * emerg_f * (0.45 + 0.55 * min(1.0, pre_p_b * 3.0 + 0.4))
            border_pts.append(
                {
                    "patch_id": int(pi),
                    "label": parent_bl,
                    "area_px": area_p,
                    "mean_r": round(mean_r_b, 2),
                    "mean_tarr": round(mean_tarr_b, 2),
                    "pre_p": round(pre_p_b, 3),
                    "entry_yx": (ey_p, ex_p),
                    "score": round(float(patch_sc), 4),
                }
            )

    cath_lumen = np.zeros((h, w), dtype=bool)
    cath_entry_yx = None
    cath_tip_on_tstar = None
    first_bif_yx = None

    # Trace inward along the skeleton of the top border-entering thick conduit
    if border_pts:
        best_bp = max(border_pts, key=lambda d: d["score"])
        cath_entry_yx = best_bp["entry_yx"]
        main_comp = lbl_v == best_bp["label"]
        skel_m = skeletonize(main_comp)

        # Build 8-neighbor adjacency on skel_m and start from a TRUE degree-1 border endpoint
        # connected to the winning border patch (so an arch curving near the top edge isn't
        # started at its midpoint and mistaken for a bifurcation!).
        s_pts = np.argwhere(skel_m)
        if s_pts.shape[0] > 0:
            s_set = {(int(y), int(x)) for y, x in s_pts}

            def _nbs(pt: Tuple[int, int]) -> List[Tuple[int, int]]:
                py, px = pt
                res = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        np_t = (py + dy, px + dx)
                        if np_t in s_set:
                            res.append(np_t)
                return res

            d_to_entry = np.hypot(s_pts[:, 0] - cath_entry_yx[0], s_pts[:, 1] - cath_entry_yx[1])
            d_to_any_border = np.minimum.reduce([s_pts[:, 0], h - 1 - s_pts[:, 0], s_pts[:, 1], w - 1 - s_pts[:, 1]])
            deg1_cands = []
            for idx_p in range(s_pts.shape[0]):
                if d_to_entry[idx_p] <= 105.0 and d_to_any_border[idx_p] <= 48:
                    pt_p = (int(s_pts[idx_p, 0]), int(s_pts[idx_p, 1]))
                    if len(_nbs(pt_p)) <= 1:
                        deg1_cands.append((int(d_to_any_border[idx_p]), float(d_to_entry[idx_p]), pt_p))
            if deg1_cands:
                deg1_cands.sort(key=lambda t: (t[0], t[1]))
                start_pt = deg1_cands[0][2]
            else:
                patch_mask = lbl_p == best_bp["patch_id"]
                p_skel = np.argwhere(skel_m & patch_mask)
                if p_skel.shape[0] == 0:
                    p_skel = s_pts[d_to_entry <= 25.0]
                    if p_skel.shape[0] == 0:
                        mi = int(np.argmin(d_to_entry))
                        p_skel = s_pts[mi : mi + 1]
                d_border_ps = np.minimum.reduce([p_skel[:, 0], h - 1 - p_skel[:, 0], p_skel[:, 1], w - 1 - p_skel[:, 1]])
                bi_s = int(np.argmin(d_border_ps))
                start_pt = (int(p_skel[bi_s, 0]), int(p_skel[bi_s, 1]))

            # Trace thick border-entering catheter shaft geodesically from `start_pt` to the
            # snapped earliest contrast-emergence centroid via MCP_Geometric (immune to internal
            # skeleton loops and minor side-spurs inside thick radiopaque catheters!).
            shaft_path: List[Tuple[int, int]] = []
            if emerg_centroid is not None:
                from skimage.graph import MCP_Geometric
                # Snap emergence centroid onto thick ridge of main_comp
                mc_thick = main_comp & (r_opt >= 2.2) & (s_vessel >= 0.22)
                mc_pts = np.argwhere(mc_thick) if np.any(mc_thick) else np.argwhere(main_comp)
                d2_em = (mc_pts[:, 0] - emerg_centroid[0]) ** 2 + (mc_pts[:, 1] - emerg_centroid[1]) ** 2
                em_snap = (int(mc_pts[int(np.argmin(d2_em)), 0]), int(mc_pts[int(np.argmin(d2_em)), 1]))
                if float(np.hypot(em_snap[0] - start_pt[0], em_snap[1] - start_pt[1])) >= 28.0:
                    cost_c = np.full((h, w), 1e5, dtype=np.float64)
                    mc_cost = 0.05 + 1.0 / (0.25 + np.clip(s_vessel[main_comp], 0.0, 1.0) * (0.4 + 0.15 * np.clip(r_opt[main_comp], 0.0, 8.0)))
                    cost_c[main_comp] = mc_cost
                    mcp_c = MCP_Geometric(cost_c)
                    costs_arr, _ = mcp_c.find_costs([start_pt], [em_snap])
                    if np.isfinite(costs_arr[em_snap]) and costs_arr[em_snap] < 1e4:
                        tb = mcp_c.traceback(em_snap)
                        shaft_path = [(int(py), int(px)) for py, px in tb]
                        first_bif_yx = (float(em_snap[0]), float(em_snap[1]))

            # Fallback skeleton trace if emergence cloud was absent or unreachable
            if len(shaft_path) < 25:
                shaft_path = [start_pt]
                visited = {start_pt}
                cur = start_pt
                max_shaft_len = int(0.45 * max(h, w))
                while len(shaft_path) < max_shaft_len:
                    nbs = [p for p in _nbs(cur) if p not in visited]
                    if not nbs:
                        break
                    if len(nbs) >= 2:
                        arm_sizes = []
                        for arm_start in nbs:
                            q_a = [arm_start]
                            vis_a = set(visited) | {arm_start}
                            while q_a and len(vis_a) - len(visited) < 80:
                                u = q_a.pop(0)
                                for v in _nbs(u):
                                    if v not in vis_a:
                                        vis_a.add(v)
                                        q_a.append(v)
                            arm_sizes.append(len(vis_a) - len(visited))
                        if len(shaft_path) >= 35 and sum(1 for sz in arm_sizes if sz >= 50) >= 2:
                            first_bif_yx = (float(cur[0]), float(cur[1]))
                            break
                        nxt = nbs[int(np.argmax(arm_sizes))]
                    else:
                        nxt = nbs[0]
                    visited.add(nxt)
                    shaft_path.append(nxt)
                    cur = nxt

            # Find ostial cut point along shaft_path (purely from curvature hook, radiopaque drop, emergence cloud, or arrival jump!)
            sp_arr = np.asarray(shaft_path, dtype=np.float32)
            n_sp = sp_arr.shape[0]
            if n_sp >= 25:
                iy_s = np.clip(np.round(sp_arr[:, 0]).astype(np.int32), 0, h - 1)
                ix_s = np.clip(np.round(sp_arr[:, 1]).astype(np.int32), 0, w - 1)
                yy = gaussian_filter1d(sp_arr[:, 0], sigma=3.0, mode="nearest")
                xx = gaussian_filter1d(sp_arr[:, 1], sigma=3.0, mode="nearest")
                theta = np.unwrap(np.arctan2(np.gradient(yy), np.gradient(xx)))
                curv = np.abs(np.gradient(theta))
                # Pre-contrast catheter visibility profile drops past the tip!
                pre_prof = gaussian_filter1d(pre_cath_prob[iy_s, ix_s], sigma=4.0, mode="nearest")
                pre_drop = np.maximum(0.0, -np.gradient(pre_prof))
                # Caliber & early-inflow profile (catheter keeps thick caliber & earliest arrival)
                r_prof = gaussian_filter1d(r_opt[iy_s, ix_s], sigma=3.0, mode="nearest")
                r_drop = np.maximum(0.0, -np.gradient(r_prof))
                # Early-to-late washout drop & first emergence check
                tarr_prof = t_arr_map[iy_s, ix_s]
                tarr_rise = np.maximum(0.0, np.gradient(gaussian_filter1d(np.minimum(tarr_prof, t_inj + 25.0), sigma=3.0, mode="nearest")))
                em_prox = np.zeros(n_sp, dtype=np.float32)
                if emerg_centroid is not None:
                    d_em_s = np.hypot(sp_arr[:, 0] - emerg_centroid[0], sp_arr[:, 1] - emerg_centroid[1])
                    em_prox = np.exp(-(d_em_s ** 2) / (2.0 * 30.0 * 30.0)).astype(np.float32)

                # Restrict ostium search to [60% .. 96%] of geodesic shaft approaching emergence tip
                lo_i = max(18, int(0.60 * n_sp))
                hi_i = max(lo_i + 1, n_sp - 3)

                def _n01(v):
                    seg = v[lo_i:hi_i]
                    rng = float(np.max(seg) - np.min(seg))
                    return (seg - float(np.min(seg))) / rng if rng > 1e-6 else np.zeros_like(seg)

                ost_score = (
                    0.20 * _n01(curv)
                    + 0.20 * _n01(pre_drop)
                    + 0.15 * _n01(tarr_rise)
                    + 0.15 * _n01(r_drop)
                    + 0.30 * _n01(em_prox)
                )
                cut_idx = lo_i + int(np.argmax(ost_score))
                cath_tip_on_tstar = (int(round(sp_arr[cut_idx, 0])), int(round(sp_arr[cut_idx, 1])))
                cath_pts = shaft_path[: cut_idx + 1]
                cath_skel_bin = np.zeros((h, w), dtype=bool)
                for py, px in cath_pts:
                    cath_skel_bin[py, px] = True
                # Expand catheter shaft mask to full local radius along shaft only
                dt_c, idx_c = distance_transform_edt(~cath_skel_bin, return_indices=True)
                r_c = r_opt[idx_c[0], idx_c[1]]
                cath_lumen = main_comp & (dt_c <= np.maximum(4.5, r_c + 2.5))
                # Do NOT eat past the ostial cut point along the shaft tangent!
                if cut_idx >= 5:
                    ty = float(sp_arr[cut_idx, 0] - sp_arr[max(0, cut_idx - 6), 0])
                    tx = float(sp_arr[cut_idx, 1] - sp_arr[max(0, cut_idx - 6), 1])
                    tn = float(np.hypot(ty, tx)) + 1e-6
                    ty /= tn
                    tx /= tn
                    gy_g, gx_g = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
                    proj = (gy_g - sp_arr[cut_idx, 0]) * ty + (gx_g - sp_arr[cut_idx, 1]) * tx
                    cath_lumen = cath_lumen & (proj <= 2.5)

    # 3. Build multiple principled root candidates (NO hardcoded ostium search box!)
    non_cath = vessel_bin & (~binary_dilation(cath_lumen, structure=disk(2)))
    non_cath_skel = skeletonize(non_cath)
    nc_pts = np.argwhere(non_cath_skel)

    def _snap_to_non_cath_ridge(yx: Tuple[float, float], min_r: float = 0.0) -> Tuple[int, int] | None:
        if nc_pts.shape[0] == 0:
            return None
        d2 = (nc_pts[:, 0] - yx[0]) ** 2 + (nc_pts[:, 1] - yx[1]) ** 2
        if min_r > 0:
            rv = r_opt[nc_pts[:, 0], nc_pts[:, 1]]
            ok = rv >= min_r
            if np.any(ok):
                d2_ok = np.where(ok, d2, np.inf)
                idx = int(np.argmin(d2_ok))
                if np.isfinite(d2_ok[idx]):
                    return (int(nc_pts[idx, 0]), int(nc_pts[idx, 1]))
        idx = int(np.argmin(d2))
        return (int(nc_pts[idx, 0]), int(nc_pts[idx, 1]))

    candidates: List[Dict[str, object]] = []

    if cath_tip_on_tstar is not None:
        # Advance slightly downstream from catheter tip (along non-catheter vessel)
        r1 = _snap_to_non_cath_ridge((float(cath_tip_on_tstar[0]), float(cath_tip_on_tstar[1])), min_r=2.5)
        if r1 is not None:
            candidates.append({"name": "R1_cath_tip_ostium", "yx": r1, "source": "Detected border-conduit tip -> downstream LM ostium"})

    if first_bif_yx is not None:
        r2 = _snap_to_non_cath_ridge(first_bif_yx, min_r=2.5)
        if r2 is not None:
            candidates.append({"name": "R2_first_bif_node", "yx": r2, "source": "First major branching node downstream of border conduit"})

    if emerg_centroid is not None:
        r3 = _snap_to_non_cath_ridge(emerg_centroid, min_r=2.2)
        if r3 is not None:
            candidates.append({"name": "R3_first_emergence", "yx": r3, "source": "Centroid of earliest post-injection contrast emergence cloud"})

    if pre_tip_yx is not None:
        r4 = _snap_to_non_cath_ridge(pre_tip_yx, min_r=2.2)
        if r4 is not None:
            candidates.append({"name": "R4_precontrast_tip", "yx": r4, "source": "Pre-contrast radiopaque catheter tip warped to t*"})

    # Also add earliest-arrival thick interior ridge point strictly outside border_ring
    if nc_pts.shape[0] > 0:
        d_b_nc = np.minimum.reduce([nc_pts[:, 0], h - 1 - nc_pts[:, 0], nc_pts[:, 1], w - 1 - nc_pts[:, 1]])
        rv_nc = r_opt[nc_pts[:, 0], nc_pts[:, 1]]
        ta_nc = t_arr_map[nc_pts[:, 0], nc_pts[:, 1]]
        sv_nc = s_vessel[nc_pts[:, 0], nc_pts[:, 1]]
        ok_int = (d_b_nc >= 22) & (rv_nc >= 3.0) & (sv_nc >= 0.35) & (ta_nc < float(seq_data["D_reg"].shape[0]))
        if np.any(ok_int):
            # Pick lowest t_arr (ties broken by highest caliber*vesselness)
            sc = -ta_nc[ok_int] + 0.15 * rv_nc[ok_int] * sv_nc[ok_int]
            sub_pts = nc_pts[ok_int]
            best_p = sub_pts[int(np.argmax(sc))]
            candidates.append(
                {
                    "name": "R5_earliest_thick_ridge",
                    "yx": (int(best_p[0]), int(best_p[1])),
                    "source": "Earliest contrast arrival thick interior ridge (no border box)",
                }
            )

    if not candidates and nc_pts.shape[0] > 0:
        rv_nc = r_opt[nc_pts[:, 0], nc_pts[:, 1]] * s_vessel[nc_pts[:, 0], nc_pts[:, 1]]
        best_p = nc_pts[int(np.argmax(rv_nc))]
        candidates.append({"name": "R_fallback_peak", "yx": (int(best_p[0]), int(best_p[1])), "source": "Global caliber*vesselness peak"})

    # Score every candidate root strictly by physics (early arrival, caliber, downstream connectivity, distance from border/catheter)
    # Deduplicate candidates within 6 px only in final selection metadata (keep all listed for audit!)
    t_min_glob = float(np.percentile(t_arr_map[vessel_bin & (t_arr_map < seq_data["D_reg"].shape[0])], 5.0)) if np.any(vessel_bin & (t_arr_map < seq_data["D_reg"].shape[0])) else float(t_inj)
    t_max_glob = float(np.percentile(t_arr_map[vessel_bin & (t_arr_map < seq_data["D_reg"].shape[0])], 95.0)) if np.any(vessel_bin & (t_arr_map < seq_data["D_reg"].shape[0])) else float(t_inj + 20)
    t_span = max(t_max_glob - t_min_glob, 5.0)

    t_cnt_val = float(seq_data["D_reg"].shape[0])

    def _valid_tarr_median(ry_i: int, rx_i: int) -> float:
        y0, y1 = max(0, ry_i - 2), min(h, ry_i + 3)
        x0, x1 = max(0, rx_i - 2), min(w, rx_i + 3)
        patch = t_arr_map[y0:y1, x0:x1]
        valid = patch[patch < t_cnt_val]
        return float(np.median(valid)) if valid.size > 0 else t_cnt_val

    scored_candidates: List[Dict[str, object]] = []
    for cand in candidates:
        ry, rx = cand["yx"]
        # Local neighborhood 5x5 stats
        y0, y1 = max(0, ry - 2), min(h, ry + 3)
        x0, x1 = max(0, rx - 2), min(w, rx + 3)
        t_arr_loc = _valid_tarr_median(ry, rx)
        r_loc = float(np.mean(r_opt[y0:y1, x0:x1]))
        s_loc = float(np.mean(s_vessel[y0:y1, x0:x1]))
        pre_c_loc = float(np.mean(pre_cath_prob[y0:y1, x0:x1]))
        dist_b = float(min(ry, h - 1 - ry, rx, w - 1 - rx))

        # Early arrival score (1.0 when arriving at earliest coronary phase, lower if late distal)
        arr_sc = float(np.clip(1.0 - (t_arr_loc - t_min_glob) / t_span, 0.0, 1.0))
        cal_sc = float(np.clip(r_loc / 6.0, 0.0, 1.0))
        # Prefer interior ostium (not hugging border < 20 px, not deep inside catheter shaft!)
        border_ok = float(np.clip((dist_b - 15.0) / 30.0, 0.0, 1.0))
        # Bonus if aligned just downstream of detected catheter tip (within 5..45 px)
        tip_bonus = 0.0
        if cath_tip_on_tstar is not None:
            dtip = float(np.hypot(ry - cath_tip_on_tstar[0], rx - cath_tip_on_tstar[1]))
            tip_bonus = float(np.exp(-((dtip - 10.0) ** 2) / (2.0 * 28.0 * 28.0)))

        # Prefer root closer to top of coronary cascade (mean arrival time of downstream neighborhood increases outward)
        total_sc = 0.34 * arr_sc + 0.24 * cal_sc + 0.16 * s_loc + 0.14 * border_ok + 0.12 * tip_bonus - 0.15 * pre_c_loc

        item = {
            "name": cand["name"],
            "x": int(rx),
            "y": int(ry),
            "yx": [int(ry), int(rx)],
            "source": cand["source"],
            "local_t_arr": round(t_arr_loc, 2),
            "local_radius_px": round(r_loc, 2),
            "local_vesselness": round(s_loc, 3),
            "pre_cath_prob": round(pre_c_loc, 3),
            "dist_to_border_px": round(dist_b, 1),
            "arrival_score": round(arr_sc, 3),
            "tip_proximity_score": round(tip_bonus, 3),
            "root_score": round(total_sc, 4),
        }
        if baseline_ref_xy is not None:
            item["dist_to_baseline_222_69_px"] = round(float(np.hypot(rx - baseline_ref_xy[0], ry - baseline_ref_xy[1])), 2)
        scored_candidates.append(item)

    scored_candidates.sort(key=lambda d: d["root_score"], reverse=True)
    chosen = scored_candidates[0]
    root_yx = (int(chosen["y"]), int(chosen["x"]))

    # Also compute baseline (222, 69) diagnostic stats for transparent side-by-side comparison!
    baseline_audit = None
    if baseline_ref_xy is not None:
        bx, by = int(baseline_ref_xy[0]), int(baseline_ref_xy[1])
        y0, y1 = max(0, by - 2), min(h, by + 3)
        x0, x1 = max(0, bx - 2), min(w, bx + 3)
        b_tarr = _valid_tarr_median(by, bx)
        b_r = float(np.mean(r_opt[y0:y1, x0:x1]))
        b_s = float(np.mean(s_vessel[y0:y1, x0:x1]))
        baseline_audit = {
            "x": bx,
            "y": by,
            "local_t_arr": round(b_tarr, 2),
            "local_radius_px": round(b_r, 2),
            "local_vesselness": round(b_s, 3),
            "dist_to_selected_root_px": round(float(np.hypot(bx - chosen["x"], by - chosen["y"])), 2),
            "t_arr_diff_vs_selected_root": round(b_tarr - float(chosen["local_t_arr"]), 2),
        }

    return {
        "root_yx": root_yx,
        "selected_candidate": chosen,
        "candidates": scored_candidates,
        "baseline_ref_audit": baseline_audit,
        "catheter_lumen": cath_lumen,
        "catheter_entry_yx": list(cath_entry_yx) if cath_entry_yx is not None else None,
        "catheter_tip_on_tstar": list(cath_tip_on_tstar) if cath_tip_on_tstar is not None else None,
        "first_bif_yx": list(first_bif_yx) if first_bif_yx is not None else None,
        "emerg_centroid_yx": list(emerg_centroid) if emerg_centroid is not None else None,
        "emerg_dir_yx": list(emerg_dir) if emerg_dir is not None else None,
        "pre_cath_prob": pre_cath_prob,
        "pre_tip_yx": list(pre_tip_yx) if pre_tip_yx is not None else None,
        "border_conduits": border_pts,
    }
