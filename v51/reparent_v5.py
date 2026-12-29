"""V5 Module (1): Uniform ambiguous-parent re-evaluation with cross-frame stability.

Re-evaluates ALL suspicious/ambiguous/low-margin/gap/crossing/graft connections across the tree
with fixed branch bodies and distal ends. Strictly forbids self-loops, descendant cycles,
cross-branch tip switching, and reversed entry-port exits.

Uses non-shared segment evidence:
  - Multi-scale outward tangents (fit_px in 6, 12, 20)
  - Caliber / radius ratio compatibility
  - Seam bending / curvature continuity
  - Bridge bilateral dark-ridge contrast (A_smooth and top-hat residual)
  - Independent neighbor-frame registered persistence & winner stability
  - Local motion-vector coherence across registered neighbors
  - SNR-weighted arrival-time ordering (down-weighted to 0 at low SNR)
  - Explicit crossing-non-connecting hypothesis logging

Only re-parents when a valid rival wins by a clear margin AND across >= 2/3 of reliable neighbor
frames (and crosses real dark lumen if bridged). Otherwise preserves the original parent and
marks the link honestly as UNCERTAIN_LINK with competing alternatives preserved.
Zero hardcoded coordinates or branch IDs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from v3.fusion import warp_with_flow
from v4.export_verify import bresenham_8conn, concat_8conn_polylines
from v4.residual_discovery import _bilat_contrast_along_pts, _unit_tangent_along_parent


def _arc_len(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    d = np.diff(pts.astype(np.float32), axis=0)
    return float(np.sum(np.sqrt(np.sum(d * d, axis=1))))


def _sync_edge_geom(e: Dict[str, object], pts: np.ndarray) -> None:
    e["from_x"] = int(pts[0, 1])
    e["from_y"] = int(pts[0, 0])
    e["to_x"] = int(pts[-1, 1])
    e["to_y"] = int(pts[-1, 0])
    e["n_centerline_px"] = int(pts.shape[0])
    e["length_px"] = round(_arc_len(pts), 2)
    e["centroid_x"] = round(float(np.mean(pts[:, 1])), 1)
    e["centroid_y"] = round(float(np.mean(pts[:, 0])), 1)


def _norm_vec(v: np.ndarray) -> np.ndarray:
    nm = float(np.linalg.norm(v))
    if nm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float32)
    return (v / nm).astype(np.float32)


def _child_forward_tangent(pts_yx: np.ndarray, fit_px: int, skip_prox: int = 2) -> np.ndarray:
    """Outward unit vector along child moving distally, skipping `skip_prox` shared-seam pixels."""
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    if n < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    s = min(skip_prox, max(0, n - 3))
    e = min(n - 1, s + max(2, fit_px))
    if e <= s:
        s, e = 0, n - 1
    return _norm_vec(arr[e] - arr[s])


def _parent_forward_tangent(pts_yx: np.ndarray, idx: int, fit_px: int, skip_end: int = 1) -> np.ndarray:
    """Forward unit vector along parent moving distally at index `idx`."""
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    if n < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    idx = int(np.clip(idx, 0, n - 1))
    if idx >= n - 2:
        e = max(0, n - 1 - min(skip_end, max(0, n - 3)))
        s = max(0, e - max(2, fit_px))
        if e <= s:
            s, e = 0, n - 1
        return _norm_vec(arr[e] - arr[s])
    if idx <= 1:
        s = min(skip_end, max(0, n - 3))
        e = min(n - 1, s + max(2, fit_px))
        if e <= s:
            s, e = 0, n - 1
        return _norm_vec(arr[e] - arr[s])
    half = max(2, fit_px // 2)
    s = max(0, idx - half)
    e = min(n - 1, idx + half)
    return _norm_vec(arr[e] - arr[s])


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def _bifurcation_tan_score(ang_deg: float) -> float:
    """Smooth score in [0, 1] favoring forward continuation & acute-to-right-angle bifurcations,
    while strongly penalizing backward U-turn reversals (> 105 deg).
    """
    if ang_deg <= 38.0:
        return 1.0
    if ang_deg <= 95.0:
        return float(1.0 - 0.50 * (ang_deg - 38.0) / 57.0)
    if ang_deg <= 140.0:
        return float(0.50 - 0.48 * (ang_deg - 95.0) / 45.0)
    return 0.0


def _caliber_score(r_parent: float, r_child: float) -> float:
    ratio = float(r_child) / max(float(r_parent), 1.2)
    if 0.22 <= ratio <= 1.20:
        return 1.0
    diff = (0.22 - ratio) if ratio < 0.22 else (ratio - 1.20)
    return float(math.exp(-((diff / 0.65) ** 2)))


def _sample_flow_vec(flow: np.ndarray, fb_err: Optional[np.ndarray], pts_yx: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = flow.shape[:2]
    iy = np.clip(pts_yx[:, 0].astype(np.int32), 0, h - 1)
    ix = np.clip(pts_yx[:, 1].astype(np.int32), 0, w - 1)
    if fb_err is not None:
        fe = fb_err[iy, ix]
        good = fe <= 2.8
        if np.sum(good) >= max(1, min(3, iy.size)):
            v = np.median(flow[iy[good], ix[good]], axis=0)
            return v.astype(np.float32), float(np.median(fe[good]))
        return np.median(flow[iy, ix], axis=0).astype(np.float32), float(np.median(fe))
    return np.median(flow[iy, ix], axis=0).astype(np.float32), 0.5


def _local_seam_bilat(
    p_pts: np.ndarray,
    p_idx: int,
    c_pts: np.ndarray,
    gap_d: float,
    a_img: np.ndarray,
    t_img: np.ndarray,
) -> Tuple[float, float, float]:
    """Compute bilateral dark-ridge contrast across bridge (if gap_d > 1) or seam neighborhood (gap_d <= 1)."""
    h, w = a_img.shape
    if gap_d > 1.0:
        bridge = np.asarray(
            bresenham_8conn((int(p_pts[p_idx, 0]), int(p_pts[p_idx, 1])), (int(c_pts[0, 0]), int(c_pts[0, 1]))),
            dtype=np.int32,
        )
        probe = bridge
    else:
        p_lo = max(0, p_idx - 4)
        p_hi = min(p_pts.shape[0], p_idx + 5)
        seg_p = p_pts[p_lo:p_hi]
        seg_c = c_pts[: min(5, c_pts.shape[0])]
        # Avoid degenerate 1-px probe
        if seg_c.shape[0] >= 2 and seg_p.shape[0] >= 2:
            # Measure along smooth seam entering child
            p_tail = p_pts[max(0, p_idx - 4) : p_idx + 1]
            probe = np.vstack([p_tail, seg_c[1:]]) if (p_tail[-1] == seg_c[0]).all() else np.vstack([p_tail, seg_c])
        else:
            probe = np.vstack([seg_p, seg_c])
    if probe.shape[0] < 2:
        return 0.0, 0.0, 0.0
    probe[:, 0] = np.clip(probe[:, 0], 0, h - 1)
    probe[:, 1] = np.clip(probe[:, 1], 0, w - 1)
    _, a_med, a_pos = _bilat_contrast_along_pts(probe, a_img, flank_dists=(2.5, 4.0, 5.5))
    _, t_med, t_pos = _bilat_contrast_along_pts(probe, t_img, flank_dists=(2.5, 4.0, 5.5))
    # Map bilateral ridge contrast gently to [0, 1]
    a_norm = float(np.clip((a_med + 0.01) / 0.14, 0.0, 1.0))
    t_norm = float(np.clip((t_med + 0.005) / 0.08, 0.0, 1.0))
    comb = float(np.clip(0.55 * a_norm + 0.45 * t_norm, 0.0, 1.0))
    # For real gap bridges, penalize negative bilateral median strongly (crossing empty background)
    if gap_d > 1.5 and a_med < 0.0:
        comb *= 0.25
    return comb, float(a_med), float(t_med)


def _get_descendants(bid: int, children_map: Dict[int, List[int]]) -> set:
    desc = set()
    stack = list(children_map.get(bid, []))
    while stack:
        cur = stack.pop()
        if cur in desc:
            continue
        desc.add(cur)
        stack.extend(children_map.get(cur, []))
    return desc


def _build_neighbor_frames(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
) -> List[Dict[str, object]]:
    """Gather reliable independent neighbor frames (both build & hold-out val) with warped A/T and flow."""
    a_smooth = seq_data["A_smooth"]
    t_spatial = seq_data["T_spatial"]
    t_pre_reg = seq_data["T_pre_reg"]
    build_flows = fusion_data.get("build_flows", {})
    build_fb = fusion_data.get("build_fb_errs", {})
    build_w = fusion_data.get("build_w_maps", {})
    val_entries = fusion_data.get("val_entries", [])

    seen_t = set()
    nb_frames: List[Dict[str, object]] = []

    def _add(nb: int, flow: np.ndarray, fb_err: Optional[np.ndarray], src: str) -> None:
        if nb == t_star or nb in seen_t or flow is None:
            return
        seen_t.add(int(nb))
        t_res = np.maximum(0.0, t_spatial[nb] - 0.65 * t_pre_reg[nb]).astype(np.float32)
        nb_frames.append(
            {
                "nb": int(nb),
                "src": src,
                "flow": flow,
                "fb_err": fb_err,
                "warped_a": warp_with_flow(a_smooth[nb], flow),
                "warped_t": warp_with_flow(t_res, flow),
            }
        )

    for nb, fl in sorted(build_flows.items()):
        if int(nb) == t_star:
            continue
        wb = build_w.get(nb)
        if wb is not None and float(np.mean(wb > 0.10)) < 0.08:
            continue
        fe = build_fb.get(nb)
        _add(int(nb), fl, fe, "build")

    for ve in val_entries:
        nb = int(ve["nb"])
        fl = ve.get("flow")
        fe = ve.get("fb_err")
        if fl is None:
            continue
        if fe is not None and float(np.mean(fe <= 2.8)) < 0.15:
            continue
        _add(nb, fl, fe, "val")

    return nb_frames


def _eval_candidate(
    child_edge: Dict[str, object],
    child_pts: np.ndarray,
    parent_edge: Dict[str, object],
    parent_pts: np.ndarray,
    p_idx: int,
    is_current: bool,
    a_kf: np.ndarray,
    t_res_kf: np.ndarray,
    nb_frames: List[Dict[str, object]],
    mc_ts_t_arr: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute transparent multi-cue score for connecting `child` to `parent` at `p_idx`."""
    p_pt = parent_pts[p_idx].astype(np.float32)
    c_pt = child_pts[0].astype(np.float32)
    gap_d = float(np.linalg.norm(p_pt - c_pt))

    # Multi-scale tangent alignment (non-shared segments)
    angs = []
    tan_scores = []
    for fit_px in (6, 12, 20):
        tc = _child_forward_tangent(child_pts, fit_px=fit_px, skip_prox=2)
        tp = _parent_forward_tangent(parent_pts, p_idx, fit_px=fit_px, skip_end=1)
        ang = _angle_deg(tp, tc)
        angs.append(ang)
        tan_scores.append(_bifurcation_tan_score(ang))
    ang_med = float(np.median(angs))
    tan_score = float(np.mean(tan_scores))

    # Bending across gap bridge (when gap_d > 1.0)
    if gap_d > 1.0:
        u_gap = _norm_vec(c_pt - p_pt)
        tp12 = _parent_forward_tangent(parent_pts, p_idx, fit_px=12, skip_end=1)
        tc12 = _child_forward_tangent(child_pts, fit_px=12, skip_prox=2)
        ang_enter = _angle_deg(tp12, u_gap)
        ang_exit = _angle_deg(u_gap, tc12)
        bend_score = 0.5 * (_bifurcation_tan_score(ang_enter) + _bifurcation_tan_score(ang_exit))
        # Soft blend of parent-child angle and bridge smoothness
        tan_comb = 0.45 * tan_score + 0.55 * bend_score
    else:
        ang_enter = ang_med
        ang_exit = ang_med
        bend_score = tan_score
        tan_comb = tan_score

    # Caliber compatibility
    r_p = float(parent_edge.get("mean_radius_px", 3.0))
    r_c = float(child_edge.get("mean_radius_px", 2.5))
    cal_score = _caliber_score(r_p, r_c)

    # Gap prior (direct node/interior contact = 1.0)
    gap_prior = float(math.exp(-max(0.0, gap_d - 0.5) / 6.5))

    # Keyframe bilateral dark-ridge contrast on seam/bridge
    kf_bilat_s, kf_a_med, kf_t_med = _local_seam_bilat(parent_pts, p_idx, child_pts, gap_d, a_kf, t_res_kf)

    # Timing soft evidence (down-weighted to 0 at low SNR!)
    snr_p = float(parent_edge.get("f_snr", 0.5))
    snr_c = float(child_edge.get("f_snr", 0.5))
    min_snr = min(snr_p, snr_c)
    w_time = 0.08 * float(np.clip((min_snr - 0.30) / 0.40, 0.0, 1.0))
    ta_p = float(parent_edge.get("t_arr", 30.0))
    ta_c = float(child_edge.get("t_arr", 30.0))
    dt_arr = ta_c - ta_p
    if dt_arr >= -2.0 and dt_arr <= 20.0:
        time_score = 1.0
    elif dt_arr < -2.0:
        time_score = float(math.exp(-((abs(dt_arr + 2.0) / 7.0) ** 2)))
    else:
        time_score = float(math.exp(-(((dt_arr - 20.0) / 14.0) ** 2)))

    # Cross-frame registered neighbor persistence & motion coherence
    p_loc = parent_pts[max(0, p_idx - 5) : min(parent_pts.shape[0], p_idx + 6)]
    c_loc = child_pts[: min(10, child_pts.shape[0])]
    frame_scores: Dict[int, float] = {}
    mot_scores: List[float] = []
    bilat_nbs: List[float] = []
    reliable_nbs = 0

    for nf in nb_frames:
        nb = int(nf["nb"])
        vp, fp = _sample_flow_vec(nf["flow"], nf["fb_err"], p_loc)
        vc, fc = _sample_flow_vec(nf["flow"], nf["fb_err"], c_loc)
        if max(fp, fc) > 2.8:
            continue
        reliable_nbs += 1
        vel_diff = float(np.linalg.norm(vp - vc))
        mot_s = float(math.exp(-((vel_diff / 2.5) ** 2)))
        bs_nb, _, _ = _local_seam_bilat(parent_pts, p_idx, child_pts, gap_d, nf["warped_a"], nf["warped_t"])
        mot_scores.append(mot_s)
        bilat_nbs.append(bs_nb)
        # Per-frame score combines fixed geometric compatibility with neighbor image/motion evidence
        base_geom = 0.30 * tan_comb + 0.12 * cal_score + 0.12 * gap_prior
        f_s = base_geom + 0.28 * bs_nb + 0.18 * mot_s
        frame_scores[nb] = float(np.clip(f_s, 0.0, 1.0))

    nb_bilat_mean = float(np.mean(bilat_nbs)) if bilat_nbs else kf_bilat_s
    mot_mean = float(np.mean(mot_scores)) if mot_scores else 0.50

    # Overall transparent score (strictly normalized to [0, 1], with soft time weight)
    w_geom = 0.30
    w_cal = 0.10
    w_gap = 0.12
    w_kf_b = 0.18
    w_nb_b = 0.18
    w_mot = 0.12
    w_tot = w_geom + w_cal + w_gap + w_kf_b + w_nb_b + w_mot + w_time
    overall = (
        w_geom * tan_comb
        + w_cal * cal_score
        + w_gap * gap_prior
        + w_kf_b * kf_bilat_s
        + w_nb_b * nb_bilat_mean
        + w_mot * mot_mean
        + w_time * time_score
    ) / w_tot

    attach_is_interior = bool(0 < p_idx < parent_pts.shape[0] - 1)
    # Check hard reversal validity
    valid_orient = bool(ang_med <= 145.0 and (gap_d <= 1.5 or (ang_enter <= 135.0 and ang_exit <= 135.0)))

    return {
        "cand_parent_bid": int(parent_edge["branch_id"]),
        "cand_parent_v4": str(parent_edge.get("v4_branch_id", parent_edge["branch_id"])),
        "cand_parent_seg_id": int(parent_edge["seg_id"]),
        "is_current": bool(is_current),
        "attach_idx": int(p_idx),
        "attach_xy": [int(parent_pts[p_idx, 1]), int(parent_pts[p_idx, 0])],
        "attach_is_interior": attach_is_interior,
        "gap_px": round(gap_d, 2),
        "ang_ms_deg": round(ang_med, 1),
        "ang_scales_deg": [round(a, 1) for a in angs],
        "ang_enter_deg": round(ang_enter, 1),
        "ang_exit_deg": round(ang_exit, 1),
        "valid_orient": valid_orient,
        "tan_comb_score": round(tan_comb, 4),
        "bend_score": round(bend_score, 4),
        "caliber_score": round(cal_score, 4),
        "gap_prior": round(gap_prior, 4),
        "kf_bilat_score": round(kf_bilat_s, 4),
        "kf_bilat_a_med": round(kf_a_med, 4),
        "kf_bilat_t_med": round(kf_t_med, 4),
        "nb_bilat_mean": round(nb_bilat_mean, 4),
        "mot_coherence_mean": round(mot_mean, 4),
        "time_score": round(time_score, 4),
        "time_weight_eff": round(w_time, 4),
        "dt_arr_frames": round(dt_arr, 2),
        "n_reliable_nbs": int(reliable_nbs),
        "overall_score": round(float(np.clip(overall, 0.0, 1.0)), 4),
        "frame_scores": {str(k): round(v, 4) for k, v in sorted(frame_scores.items())},
    }


def _crossing_non_connecting_check(
    child_edge: Dict[str, object],
    child_pts: np.ndarray,
    cur_p_edge: Dict[str, object],
    cur_p_pts: np.ndarray,
    other_edges_at_node: List[Tuple[Dict[str, object], np.ndarray, int]],
) -> Dict[str, object]:
    """Check if child looks collinear with a DIFFERENT edge across the junction (projection crossing hypothesis)."""
    tc = _child_forward_tangent(child_pts, fit_px=12, skip_prox=2)
    tp_cur = _parent_forward_tangent(cur_p_pts, cur_p_pts.shape[0] - 1, fit_px=12, skip_end=1)
    ang_cur = _angle_deg(tp_cur, tc)
    best_cross = None
    for oe, opts, is_incoming in other_edges_at_node:
        if int(oe["branch_id"]) == int(child_edge["branch_id"]) or int(oe["branch_id"]) == int(cur_p_edge["branch_id"]):
            continue
        if is_incoming:
            to = _parent_forward_tangent(opts, opts.shape[0] - 1, fit_px=12, skip_end=1)
        else:
            # Opposite direction of sibling moving outward through the junction
            to = -_child_forward_tangent(opts, fit_px=12, skip_prox=1)
        ang_o = _angle_deg(to, tc)
        if best_cross is None or ang_o < best_cross["collinear_ang_deg"]:
            best_cross = {
                "crossing_partner_bid": int(oe["branch_id"]),
                "crossing_partner_v4": str(oe.get("v4_branch_id", oe["branch_id"])),
                "collinear_ang_deg": round(ang_o, 1),
                "cur_parent_ang_deg": round(ang_cur, 1),
            }
    if best_cross is not None and best_cross["collinear_ang_deg"] <= 28.0 and ang_cur >= 58.0:
        best_cross["crossing_hypothesis_plausible"] = True
    elif best_cross is not None:
        best_cross["crossing_hypothesis_plausible"] = False
    else:
        return {"crossing_hypothesis_plausible": False}
    return best_cross


def reevaluate_ambiguous_parents(
    t_star: int,
    nodes_in: List[Dict[str, object]],
    edges_in: List[Dict[str, object]],
    polys_in: Dict[int, np.ndarray],
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    mc_ts: Dict[str, object],
    root_node_id: int,
    search_radius_px: float = 22.0,
    min_swap_margin: float = 0.08,
    min_frame_win_frac: float = 0.67,
    max_bridge_gap_px: float = 10.0,
    min_bridge_bilat_a: float = 0.015,
    uncertain_margin_thr: float = 0.08,
    allow_swaps: bool = True,
) -> Dict[str, object]:
    """Uniformly re-evaluate all suspicious connections and perform conservative verified swaps only."""
    node_map: Dict[int, Dict[str, object]] = {int(n["node_id"]): dict(n) for n in nodes_in}
    edges: List[Dict[str, object]] = [dict(e) for e in edges_in]
    polys: Dict[int, np.ndarray] = {int(k): np.asarray(v, dtype=np.int32).copy() for k, v in polys_in.items()}

    a_kf = seq_data["A_smooth"][t_star].astype(np.float32)
    t_res_kf = np.maximum(0.0, seq_data["T_spatial"][t_star] - 0.65 * seq_data["T_pre_reg"][t_star]).astype(np.float32)
    h, w = a_kf.shape
    nb_frames = _build_neighbor_frames(t_star, seq_data, fusion_data)

    from v51.review51 import vote
    holdout={str(n["nb"]) for n in nb_frames if n["src"]=="val"}
    # Preserve V4 link metadata for audit comparison
    for e in edges:
        if e["in_final_tree"]:
            e.setdefault("v4_parent_branch_id", int(e["parent_branch_id"]))
            e.setdefault("v4_link_score", float(e.get("link_score", 0.0)))
            e.setdefault("v4_ambiguity_flag", bool(e.get("ambiguity_flag", False)))
            e.setdefault("link_status", "STABLE_LINK")
            e.setdefault("reparent_action", "UNCHANGED")
            e.setdefault("alt_parent_branch_id", -1)
            e.update(frame_stability=None, comparison_frames=0, holdout_frames=0,
                     tied_frames=0, comparison_status="NOT_EVALUATED")
            if e.get("link_status")=="STABLE_LINK":e["link_status"]="NOT_EVALUATED"

    next_nid = (max(node_map.keys()) + 1) if node_map else 1
    next_bid = (max(int(e["branch_id"]) for e in edges) + 1) if edges else 1
    next_sid = (max(int(e["seg_id"]) for e in edges) + 1) if edges else 1

    def _children_map() -> Dict[int, List[int]]:
        cm: Dict[int, List[int]] = defaultdict(list)
        for oe in edges:
            if oe["in_final_tree"]:
                p = int(oe["parent_branch_id"])
                if p > 0:
                    cm[p].append(int(oe["branch_id"]))
        return cm

    # Snapshot suspicious edges to re-evaluate uniformly (no hardcoded IDs!)
    suspicious_bids: List[int] = []
    for e in edges:
        if not e["in_final_tree"]:
            continue
        bid = int(e["branch_id"])
        pbid = int(e["parent_branch_id"])
        ls = str(e.get("link_source", ""))
        if pbid == 0 or ls == "root_seed":
            continue
        if ls in ("factored_parent_stub", "factored_shared_prefix") and float(e.get("length_px", 0.0)) <= 6.0 and not e.get("ambiguity_flag", False):
            continue
        if (
            bool(e.get("ambiguity_flag", False))
            or float(e.get("alt_margin", 1.0)) < 0.15
            or ls in ("gap_reattached", "gap_disconnected", "crossing_switch", "crossing_same_layer", "t_graft_residual", "node_graft_residual", "t_split_continuation")
        ):
            suspicious_bids.append(bid)

    evidence_log: List[Dict[str, object]] = []
    reparent_swaps: List[Dict[str, object]] = []

    for bid in suspicious_bids:
        by_bid = {int(oe["branch_id"]): oe for oe in edges if oe["in_final_tree"]}
        if bid not in by_bid:
            continue
        c_edge = by_bid[bid]
        cur_pbid = int(c_edge["parent_branch_id"])
        if cur_pbid == 0 or cur_pbid not in by_bid:
            continue
        cur_p_edge = by_bid[cur_pbid]
        c_pts = polys[bid]
        cur_p_pts = polys[cur_pbid]
        if c_pts.shape[0] < 2 or cur_p_pts.shape[0] < 2:
            continue

        ch_map = _children_map()
        forbidden = _get_descendants(bid, ch_map)
        forbidden.add(bid)

        # Evaluate CURRENT parent at exact attachment endpoint (len - 1)
        cur_ev = _eval_candidate(
            c_edge, c_pts, cur_p_edge, cur_p_pts, cur_p_pts.shape[0] - 1, True, a_kf, t_res_kf, nb_frames
        )

        # Search ALL valid non-forbidden alternative parents within search_radius_px
        c_start = c_pts[0].astype(np.float32)
        cands: List[Dict[str, object]] = [cur_ev]

        for pbid, p_edge in by_bid.items():
            if pbid in forbidden or pbid == cur_pbid:
                continue
            p_pts = polys[pbid]
            if p_pts.shape[0] < 2:
                continue
            dists = np.linalg.norm(p_pts.astype(np.float32) - c_start[None, :], axis=1)
            min_d = float(np.min(dists))
            if min_d > search_radius_px:
                continue
            # Check best interior/endpoint index (evaluate nearest + closest endpoint if within radius)
            cand_idxs = {int(np.argmin(dists))}
            if float(dists[0]) <= search_radius_px:
                cand_idxs.add(0)
            if float(dists[-1]) <= search_radius_px:
                cand_idxs.add(p_pts.shape[0] - 1)
            best_p_ev = None
            for pidx in sorted(cand_idxs):
                ev = _eval_candidate(
                    c_edge, c_pts, p_edge, p_pts, pidx, False, a_kf, t_res_kf, nb_frames
                )
                if not ev["valid_orient"]:
                    continue
                if best_p_ev is None or ev["overall_score"] > best_p_ev["overall_score"]:
                    best_p_ev = ev
            if best_p_ev is not None:
                cands.append(best_p_ev)

        # Sort valid candidates by overall_score descending
        cands_sorted = sorted(cands, key=lambda d: d["overall_score"], reverse=True)
        rivals = [d for d in cands_sorted if not d["is_current"]]
        best_rival = rivals[0] if rivals else None

        # Per-frame winner stability between best_rival and current
        curr=cur_ev["frame_scores"]
        alt=best_rival["frame_scores"] if best_rival is not None else {}
        votes,held=vote(curr,alt,holdout)
        n_shared_frames=sum(votes)
        cur_win_frac=votes[0]/max(1,n_shared_frames)
        rival_win_frac=votes[1]/max(1,n_shared_frames)
        reason_type=("NO_RIVAL" if best_rival is None else
                     "NO_COMMON_FRAME" if not n_shared_frames else
                     "LIMITED" if sum(held)<2 else "COMPARED")
        c_edge.update(comparison_frames=n_shared_frames, tied_frames=votes[2],
                      holdout_frames=sum(held), comparison_status=reason_type)
        # Crossing non-connecting check at current from_node_id
        from_nid = int(c_edge["from_node_id"])
        others_at_node: List[Tuple[Dict[str, object], np.ndarray, int]] = []
        for obid, oe in by_bid.items():
            if int(oe["to_node_id"]) == from_nid:
                others_at_node.append((oe, polys[obid], 1))
            elif int(oe["from_node_id"]) == from_nid:
                others_at_node.append((oe, polys[obid], 0))
        crossing_info = _crossing_non_connecting_check(c_edge, c_pts, cur_p_edge, cur_p_pts, others_at_node)

        # Margin relative to runner-up
        if best_rival is not None:
            rival_gain = float(best_rival["overall_score"] - cur_ev["overall_score"])
            cur_margin = float(cur_ev["overall_score"] - best_rival["overall_score"])
        else:
            rival_gain = -1.0
            cur_margin = 1.0

        # Conservative swap decision!
        do_swap = False
        reason = ""
        if best_rival is not None and allow_swaps:
            # Guard against bridging straight back over the current parent stub (which would relocate
            # a factored parent-child stub into a sibling shared-prefix overlap!)
            bridge_overlaps_cur_parent = False
            rp_bid_chk = int(best_rival["cand_parent_bid"])
            rp_pts_chk = polys[rp_bid_chk]
            rp_pt_chk = (int(rp_pts_chk[int(best_rival["attach_idx"]), 0]), int(rp_pts_chk[int(best_rival["attach_idx"]), 1]))
            c_head_chk = (int(c_pts[0, 0]), int(c_pts[0, 1]))
            if rp_pt_chk != c_head_chk:
                br_chk = bresenham_8conn(rp_pt_chk, c_head_chk)
                cur_p_set = {(int(p[0]), int(p[1])) for p in cur_p_pts}
                if any(pt in cur_p_set for pt in br_chk[:-1]):
                    bridge_overlaps_cur_parent = True
                # Also reject when rival attaches to the exact start of cur_p_pts (skipping a factored stub!)
                if rp_pt_chk == (int(cur_p_pts[0, 0]), int(cur_p_pts[0, 1])) or (
                    int(best_rival["attach_idx"]) == int(rp_pts_chk.shape[0] - 1)
                    and int(rp_edge_from := by_bid[rp_bid_chk]["to_node_id"]) == int(cur_p_edge["from_node_id"])
                ):
                    bridge_overlaps_cur_parent = True

            bridge_ok = (
                not bridge_overlaps_cur_parent
                and (
                    best_rival["gap_px"] <= 1.5
                    or (
                        best_rival["gap_px"] <= max_bridge_gap_px
                        and best_rival["kf_bilat_a_med"] >= min_bridge_bilat_a
                    )
                )
            )
            if (
                rival_gain >= min_swap_margin
                and rival_win_frac >= min_frame_win_frac
                and n_shared_frames >= 2
                and sum(held)>=2 and held[1]*3>=2*sum(held)
                and bridge_ok
                and best_rival["valid_orient"]
            ):
                do_swap = True
                reason = (
                    f"reparented_gain={rival_gain:+.4f}>={min_swap_margin},"
                    f"win_frac={rival_win_frac:.2f}({n_shared_frames}f),"
                    f"gap={best_rival['gap_px']}px,bilatA={best_rival['kf_bilat_a_med']}"
                )
            elif rival_gain > 0:
                fails = []
                if bridge_overlaps_cur_parent:
                    fails.append("bridge_retraces_current_parent_stub")
                if rival_gain < min_swap_margin:
                    fails.append(f"gain={rival_gain:+.4f}<{min_swap_margin}")
                if rival_win_frac < min_frame_win_frac or n_shared_frames < 2:
                    fails.append(f"win_frac={rival_win_frac:.2f}({n_shared_frames}f)")
                if sum(held)<2 or held[1]*3<2*sum(held):
                    fails.append("insufficient_holdout_support")
                if not bridge_ok and not bridge_overlaps_cur_parent:
                    fails.append(f"bridge_gap={best_rival['gap_px']}_bilatA={best_rival['kf_bilat_a_med']}")
                reason = "kept_original_insufficient_swap_evidence(" + ";".join(fails) + ")"
            else:
                reason = f"kept_original_ahead_by={cur_margin:+.4f}_cur_win_frac={cur_win_frac:.2f}"
        elif best_rival is not None:
            reason = f"swaps_disabled_margin={cur_margin:+.4f}"
        else:
            reason = "no_valid_alternative_parent_within_radius"

        # Apply swap cleanly (with interior T-split if needed!) OR keep and mark uncertainty honestly
        action = "KEEP_ORIGINAL"
        new_pbid = cur_pbid
        if do_swap and best_rival is not None:
            rp_bid = int(best_rival["cand_parent_bid"])
            rp_edge = by_bid[rp_bid]
            rp_pts = polys[rp_bid]
            p_idx = int(best_rival["attach_idx"])

            # Attach node: reuse existing endpoint if at 0 or len-1, else split rp_edge!
            if p_idx == rp_pts.shape[0] - 1:
                attach_nid = int(rp_edge["to_node_id"])
                attach_pbid = rp_bid
                attach_psid = int(rp_edge["seg_id"])
                split_info = None
            elif p_idx == 0:
                attach_nid = int(rp_edge["from_node_id"])
                attach_pbid = int(rp_edge["parent_branch_id"])
                attach_psid = int(rp_edge["parent_seg_id"])
                split_info = None
            else:
                # Split rp_edge cleanly at p_idx!
                old_v = int(rp_edge["to_node_id"])
                sep_pt = (int(rp_pts[p_idx, 0]), int(rp_pts[p_idx, 1]))
                attach_nid = next_nid
                next_nid += 1
                node_map[attach_nid] = {
                    "node_id": attach_nid,
                    "x": sep_pt[1],
                    "y": sep_pt[0],
                    "node_type": "bif_reparent_t",
                    "junction_id": -1,
                    "crossing_layer_tag": f"reparent_split_pB{rp_bid}_for_B{bid}",
                }
                p_prox = rp_pts[: p_idx + 1].copy()
                p_tail = rp_pts[p_idx:].copy()
                tail_bid = next_bid
                next_bid += 1
                tail_sid = next_sid
                next_sid += 1

                rp_edge["to_node_id"] = attach_nid
                polys[rp_bid] = p_prox
                _sync_edge_geom(rp_edge, p_prox)

                tail_edge = dict(rp_edge)
                tail_edge.update(
                    {
                        "branch_id": tail_bid,
                        "seg_id": tail_sid,
                        "parent_branch_id": rp_bid,
                        "parent_seg_id": int(rp_edge["seg_id"]),
                        "from_node_id": attach_nid,
                        "to_node_id": old_v,
                        "link_source": "reparent_split_tail",
                        "turn_deg": 0.0,
                        "v4_branch_id": str(rp_edge.get("v4_branch_id", rp_bid)),
                        "factor_note": f"reparent_tail_from_B{rp_bid}",
                    }
                )
                edges.append(tail_edge)
                polys[tail_bid] = p_tail
                _sync_edge_geom(tail_edge, p_tail)

                for oe in edges:
                    if oe["in_final_tree"] and int(oe["branch_id"]) != bid and int(oe["from_node_id"]) == old_v:
                        oe["parent_branch_id"] = tail_bid
                        oe["parent_seg_id"] = tail_sid

                attach_pbid = rp_bid
                attach_psid = int(rp_edge["seg_id"])
                split_info = {"split_parent_bid": rp_bid, "tail_bid": tail_bid, "new_bif_nid": attach_nid, "xy": [sep_pt[1], sep_pt[0]]}

            # Bridge seamlessly via Bresenham 8-conn if gap > 0 (verified above to cross real dark lumen!)
            attach_pt = (int(node_map[attach_nid]["y"]), int(node_map[attach_nid]["x"]))
            c_head = (int(c_pts[0, 0]), int(c_pts[0, 1]))
            if attach_pt != c_head:
                bridge = np.asarray(bresenham_8conn(attach_pt, c_head), dtype=np.int32)
                new_c_pts = concat_8conn_polylines(bridge, c_pts, h, w, f"reparent_B{bid}_to_B{attach_pbid}")
            else:
                new_c_pts = c_pts.copy()

            c_edge["from_node_id"] = attach_nid
            c_edge["parent_branch_id"] = attach_pbid
            c_edge["parent_seg_id"] = attach_psid
            c_edge["link_source"] = "reparented_v5"
            c_edge["reparent_action"] = f"REPARENTED_B{cur_pbid}_TO_B{attach_pbid}"
            c_edge["link_score"] = round(float(best_rival["overall_score"]), 4)
            c_edge["alt_parent_branch_id"] = int(cur_pbid)
            c_edge["alt_parent_seg_id"] = int(cur_p_edge["seg_id"])
            c_edge["alt_link_score"] = round(float(cur_ev["overall_score"]), 4)
            c_edge["alt_margin"] = round(float(rival_gain), 4)
            c_edge["frame_stability"] = round(float(rival_win_frac), 4)
            c_edge["ambiguity_flag"] = bool(rival_gain < uncertain_margin_thr)
            c_edge["link_status"] = "REPARENTED_STABLE" if rival_gain >= uncertain_margin_thr else "REPARENTED_UNCERTAIN"
            polys[bid] = new_c_pts
            _sync_edge_geom(c_edge, new_c_pts)
            action = "REPARENTED"
            new_pbid = attach_pbid
            reparent_swaps.append(
                {
                    "branch_id": bid,
                    "v4_branch_id": str(c_edge.get("v4_branch_id", bid)),
                    "old_parent_bid": cur_pbid,
                    "new_parent_bid": attach_pbid,
                    "rival_gain": round(rival_gain, 4),
                    "rival_win_frac": round(rival_win_frac, 4),
                    "n_shared_frames": n_shared_frames,
                    "gap_px": best_rival["gap_px"],
                    "split_info": split_info,
                    "reason": reason,
                }
            )
        else:
            # KEEP original parent; honestly set ambiguity_flag & link_status!
            is_unc = bool(
                (best_rival is None or sum(held)<2 or held[0]*2<=sum(held))
                or (best_rival is not None and abs(cur_margin) < uncertain_margin_thr)
                or (best_rival is not None and rival_gain > 0)
                or (best_rival is not None and cur_win_frac < 0.60 and n_shared_frames >= 2)
                or bool(crossing_info.get("crossing_hypothesis_plausible", False))
            )
            c_edge["link_score"] = round(float(cur_ev["overall_score"]), 4)
            c_edge["alt_margin"] = round(float(cur_margin), 4)
            c_edge["frame_stability"] = round(float(cur_win_frac), 4)
            c_edge["ambiguity_flag"] = is_unc
            c_edge["link_status"] = "UNCERTAIN_LINK" if is_unc else "CONFIRMED_LINK"
            if best_rival is not None:
                c_edge["alt_parent_branch_id"] = int(best_rival["cand_parent_bid"])
                c_edge["alt_parent_seg_id"] = int(best_rival["cand_parent_seg_id"])
                c_edge["alt_link_score"] = round(float(best_rival["overall_score"]), 4)
            else:
                c_edge["alt_parent_branch_id"] = -1
                c_edge["alt_parent_seg_id"] = -1
                c_edge["alt_link_score"] = 0.0

        if not n_shared_frames:
            c_edge["frame_stability"]=None
            if best_rival is None:
                c_edge["alt_margin"]=None
                reason="no_valid_competitor"
        # Build clean top-3 competing alternatives record (without giant frame_scores cluttering summary)
        top3 = []
        for d in cands_sorted[:4]:
            top3.append({k: v for k, v in d.items() if k != "frame_scores"})

        evidence_log.append(
            {
                "branch_id": bid,
                "v4_branch_id": str(c_edge.get("v4_branch_id", bid)),
                "action": action,
                "old_parent_bid": cur_pbid,
                "old_parent_v4": str(cur_p_edge.get("v4_branch_id", cur_pbid)),
                "new_parent_bid": new_pbid,
                "link_status": c_edge["link_status"],
                "ambiguity_flag": bool(c_edge["ambiguity_flag"]),
                "cur_score": cur_ev["overall_score"],
                "best_rival_score": best_rival["overall_score"] if best_rival else None,
                "cur_minus_rival_margin": round(cur_margin, 4) if best_rival else None,
                "cur_win_frac": round(cur_win_frac, 4) if n_shared_frames else None,
                "comparison_status":reason_type, "votes_current_other_tie":votes, "held_votes_current_other_tie":held,
                "n_reliable_frames_compared": n_shared_frames,
                "crossing_hypothesis": crossing_info,
                "reason": reason,
                "cur_eval": cur_ev,
                "top_candidates": top3,
                "n_candidates_considered": len(cands_sorted),
            }
        )

    for e in edges:
        if int(e.get("alt_parent_branch_id",-1))<0:
            e["alt_margin"]=None
            e["frame_stability"]=None
    # Remove unused nodes left over if any swap moved away from an old junction (never drops active edges)
    active_nids = set()
    for e in edges:
        if e["in_final_tree"]:
            active_nids.add(int(e["from_node_id"]))
            active_nids.add(int(e["to_node_id"]))
    node_rows = [n for nid, n in node_map.items() if nid in active_nids]

    return {
        "nodes_table": node_rows,
        "edges_table": edges,
        "polys": polys,
        "n_evaluated": len(evidence_log),
        "n_swaps": len(reparent_swaps),
        "n_uncertain_links": sum(1 for r in evidence_log if r["ambiguity_flag"]),
        "n_neighbor_frames": len(nb_frames),
        "neighbor_frame_ids": [int(f["nb"]) for f in nb_frames],
        "reparent_swaps": reparent_swaps,
        "evidence_log": evidence_log,
    }
