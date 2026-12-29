"""Stage (2): High-recall candidate graph, junction zone clustering, explicit multi-hypothesis
crossing/bifurcation/adhesion/gap scoring, and global rooted tree optimization (with SPR swaps).

Supports non-planar projection crossings: two vessels crossing at the same 2D (x, y)
coordinate may keep DISTINCT logical node identities in `nodes_table` while projecting
to a single connected visual 1-px centerline tree mask.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence, Tuple

import cv2
import networkx as nx
import numpy as np
from scipy.ndimage import binary_closing, convolve, distance_transform_edt, gaussian_filter1d, label
from skimage.filters import apply_hysteresis_threshold
from skimage.graph import MCP_Geometric
from skimage.morphology import disk, remove_small_holes, remove_small_objects, skeletonize

from v4.export_verify import concat_8conn_polylines, ensure_8conn_chain

_NEIGH_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _arc_len(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    d = np.diff(pts.astype(np.float32), axis=0)
    return float(np.sum(np.sqrt(np.sum(d * d, axis=1))))


def _rasterize_line_pts(p0: Tuple[int, int], p1: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Bresenham 8-connected line between (y0, x0) and (y1, x1)."""
    y0, x0 = int(p0[0]), int(p0[1])
    y1, x1 = int(p1[0]), int(p1[1])
    dy = abs(y1 - y0)
    dx = abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    err = dx - dy
    pts = []
    cy, cx = y0, x0
    while True:
        pts.append((cy, cx))
        if cy == y1 and cx == x1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
    return pts


def _smooth_cubic_bezier_pts(
    p0: Tuple[float, float],
    t_out0: np.ndarray,
    p1: Tuple[float, float],
    t_out1: np.ndarray,
    h: int,
    w: int,
) -> List[Tuple[int, int]]:
    """Sample a smooth cubic Hermite/Bezier bridge from p0 (leaving along -t_out0) to p1 (entering along t_out1)."""
    a0 = np.asarray(p0, dtype=np.float32)
    a1 = np.asarray(p1, dtype=np.float32)
    dist = float(np.linalg.norm(a1 - a0))
    if dist <= 1.5:
        return [(int(round(a0[0])), int(round(a0[1]))), (int(round(a1[0])), int(round(a1[1])))]
    handle = min(dist * 0.42, 8.0)
    # Curve leaves p0 going INTO junction (-t_out0) and arrives at p1 from junction (+t_out1)
    c0 = a0 - handle * t_out0
    c1 = a1 - handle * t_out1
    n_steps = max(4, int(math.ceil(dist * 2.0)))
    ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)[:, None]
    omt = 1.0 - ts
    curve = (omt ** 3) * a0 + 3.0 * (omt ** 2) * ts * c0 + 3.0 * omt * (ts ** 2) * c1 + (ts ** 3) * a1
    raw = [(int(np.clip(round(p[0]), 0, h - 1)), int(np.clip(round(p[1]), 0, w - 1))) for p in curve]
    # Connect consecutive points cleanly via Bresenham so bridge is 8-connected without gaps
    out = [raw[0]]
    for q in raw[1:]:
        if q != out[-1]:
            if max(abs(q[0] - out[-1][0]), abs(q[1] - out[-1][1])) > 1:
                out.extend(_rasterize_line_pts(out[-1], q)[1:])
            else:
                out.append(q)
    return out


def _estimate_port_tangent(pts_yx: np.ndarray, from_start: bool = True, skip_px: int = 2, fit_px: int = 16) -> np.ndarray:
    """Estimate unit outward tangent vector (pointing INTO the branch, away from the port endpoint)."""
    arr = pts_yx.astype(np.float32)
    if not from_start:
        arr = arr[::-1]
    n = arr.shape[0]
    i0 = min(skip_px, max(0, n - 2))
    i1 = min(n, i0 + fit_px)
    if i1 - i0 < 2:
        i0, i1 = 0, n
    seg = arr[i0:i1]
    if seg.shape[0] < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    # Weighted direction from anchor point toward outer points (robust against jitter)
    deltas = seg[1:] - seg[0]
    wts = np.linspace(1.0, 0.5, deltas.shape[0], dtype=np.float32)[:, None]
    vec = np.sum(deltas * wts, axis=0)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-4:
        vec = arr[-1] - arr[0]
        norm = float(np.linalg.norm(vec)) + 1e-6
    return (vec / norm).astype(np.float32)


def _sample_branch_tic(
    pts_yx: np.ndarray,
    d_stack: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray:
    """Sample median motion-compensated contrast curve TIC(t) along a branch polyline."""
    iy = np.clip(np.round(pts_yx[:, 0]).astype(np.int32), 0, h - 1)
    ix = np.clip(np.round(pts_yx[:, 1]).astype(np.int32), 0, w - 1)
    vals = d_stack[:, iy, ix]
    return np.median(vals, axis=1).astype(np.float32)


def _tic_arrival_time(tic: np.ndarray, sample_times: np.ndarray, t_inj: int, sigma_bg: float) -> float:
    """Estimate sub-frame bolus arrival time from branch TIC(t)."""
    post = sample_times >= max(0, t_inj - 1)
    if not np.any(post):
        return float(sample_times[-1])
    pre_v = float(np.median(tic[~post])) if np.any(~post) else 0.0
    peak_v = float(np.max(tic[post]))
    gain = max(0.0, peak_v - pre_v)
    if gain < max(0.035, 1.4 * sigma_bg):
        return float(sample_times[-1] + 5.0)
    thr = pre_v + max(0.035, 1.4 * sigma_bg, 0.30 * gain)
    p_idxs = np.where(post)[0]
    for k in range(len(p_idxs) - 1):
        i0, i1 = int(p_idxs[k]), int(p_idxs[k + 1])
        if tic[i0] >= thr and tic[i1] >= thr:
            if i0 > 0:
                p0, p1 = float(tic[i0 - 1]), float(tic[i0])
                dt = float(sample_times[i0] - sample_times[i0 - 1])
                frac = float(np.clip((thr - p0) / max(p1 - p0, 1e-5), 0.0, 1.0))
                return float(sample_times[i0 - 1]) + frac * dt
            return float(sample_times[i0])
    return float(sample_times[int(p_idxs[int(np.argmax(tic[post]))])])


def _build_skeleton_pixel_graph(skel: np.ndarray) -> nx.Graph:
    """Build 8-connected skeleton pixel graph skipping L-corner diagonal triangles."""
    h, w = skel.shape
    pts = np.argwhere(skel)
    g = nx.Graph()
    for py_a, px_a in pts:
        g.add_node((int(py_a), int(px_a)))
    for py_a, px_a in pts:
        y, x = int(py_a), int(px_a)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ny, nx_c = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx_c < w and skel[ny, nx_c]):
                continue
            if dy != 0 and dx != 0 and (skel[y, nx_c] or skel[ny, x]):
                continue
            g.add_edge((y, x), (ny, nx_c), length=1.41421356 if (dy != 0 and dx != 0) else 1.0)
    return g


def _decompose_skeleton_segments(g_px: nx.Graph) -> Tuple[List[Dict[str, object]], List[Tuple[int, int]]]:
    """Decompose skeleton graph into maximal chains between degree!=2 nodes."""
    key_nodes = [n for n in g_px.nodes() if g_px.degree(n) != 2]
    key_set = set(key_nodes)
    visited_edges = set()
    segments: List[Dict[str, object]] = []

    def _ekey(a, b):
        return (a, b) if a <= b else (b, a)

    for kn in key_nodes:
        for nb in g_px.neighbors(kn):
            ek = _ekey(kn, nb)
            if ek in visited_edges:
                continue
            path = [kn, nb]
            visited_edges.add(ek)
            prev, cur = kn, nb
            while cur not in key_set:
                nxt_list = [u for u in g_px.neighbors(cur) if u != prev]
                if not nxt_list:
                    break
                nxt = nxt_list[0]
                ek2 = _ekey(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                prev, cur = cur, nxt
            arr = np.asarray(path, dtype=np.int32)
            segments.append(
                {
                    "seg_id": len(segments),
                    "node_a": path[0],
                    "node_b": path[-1],
                    "path": path,
                    "pts_yx": arr,
                    "length_px": _arc_len(arr),
                }
            )

    # Pure closed cycles (all nodes degree == 2)
    for comp in nx.connected_components(g_px):
        sub_nodes = list(comp)
        if any(n in key_set for n in sub_nodes):
            continue
        if len(sub_nodes) < 6:
            continue
        start = sub_nodes[0]
        path = [start]
        cur = start
        prev = None
        while True:
            nbs = [u for u in g_px.neighbors(cur) if u != prev]
            if not nbs:
                break
            nxt = nbs[0]
            if nxt == start:
                break
            path.append(nxt)
            prev, cur = cur, nxt
        # Split closed cycle into two halves so graph representation stays simple
        if len(path) >= 12:
            mid = len(path) // 2
            for p_sub in (path[: mid + 1], path[mid:] + [path[0]]):
                arr = np.asarray(p_sub, dtype=np.int32)
                segments.append(
                    {
                        "seg_id": len(segments),
                        "node_a": p_sub[0],
                        "node_b": p_sub[-1],
                        "path": p_sub,
                        "pts_yx": arr,
                        "length_px": _arc_len(arr),
                    }
                )

    return segments, key_nodes


def _pair_transition_score(
    p_a: Dict[str, object],
    p_b: Dict[str, object],
    is_same_junction: bool,
    bridge_ridge_mean: float,
    gap_dist_px: float,
    sigma_bg: float,
) -> Dict[str, float]:
    """Score smooth physical continuation from port p_a <-> port p_b."""
    ta = p_a["tangent_out"]  # points OUT of junction along branch A
    tb = p_b["tangent_out"]  # points OUT of junction along branch B
    # For straight pass-through across a junction: ta ≈ -tb -> dot ≈ -1 -> S_tan ≈ 1
    cos_val = float(np.clip(np.dot(ta, tb), -1.0, 1.0))
    turn_deg = float(np.rad2deg(np.arccos(np.clip(-cos_val, -1.0, 1.0))))  # 0 deg = straight through!
    s_tan = float(0.5 * (1.0 - cos_val))

    # Radius continuity
    ra, rb = float(p_a["radius_px"]), float(p_b["radius_px"])
    log_rr = abs(math.log((ra + 0.5) / (rb + 0.5)))
    s_rad = float(math.exp(-(log_rr ** 2) / (2.0 * 0.45 * 0.45)))

    # Cross-frame motion coherence (helps distinguish overlapping vessels moving differently!)
    if p_a["vel_valid"] and p_b["vel_valid"]:
        dv = float(np.linalg.norm(p_a["vel"] - p_b["vel"]))
        s_mot = float(math.exp(-(dv ** 2) / (2.0 * 2.6 * 2.6)))
    else:
        s_mot = 0.65

    # Contrast bolus TIC similarity + arrival time closeness
    dt_arr = abs(float(p_a["t_arr"]) - float(p_b["t_arr"]))
    tic_a, tic_b = p_a["tic"], p_b["tic"]
    sa, sb = float(np.std(tic_a)), float(np.std(tic_b))
    if sa > 1e-4 and sb > 1e-4:
        corr = float(np.corrcoef(tic_a, tic_b)[0, 1])
        corr = 0.0 if not np.isfinite(corr) else max(0.0, corr)
    else:
        corr = 0.5
    s_arr = float(math.exp(-(dt_arr ** 2) / (2.0 * 3.0 * 3.0)))
    s_tic = float(0.55 * s_arr + 0.45 * corr)

    # Gap/bridge geometry score
    if is_same_junction:
        s_gap = float(np.clip(0.55 + 0.45 * bridge_ridge_mean, 0.0, 1.0))
        geom_align = 1.0
    else:
        # For a gap bridge, check vector from endpoint A -> endpoint B aligns with -ta and +tb!
        pa_yx = np.asarray(p_a["anchor_yx"], dtype=np.float32)
        pb_yx = np.asarray(p_b["anchor_yx"], dtype=np.float32)
        v_ab = pb_yx - pa_yx
        d_ab = float(np.linalg.norm(v_ab)) + 1e-6
        u_ab = v_ab / d_ab
        # ta points AWAY from gap into A, so -ta points toward B; tb points AWAY from gap into B, so +tb points along A->B
        al_a = float(np.clip(np.dot(-ta, u_ab), -1.0, 1.0))
        al_b = float(np.clip(np.dot(tb, u_ab), -1.0, 1.0))
        geom_align = float(math.sqrt(max(0.0, al_a) * max(0.0, al_b)))
        dist_pen = math.exp(-(max(0.0, gap_dist_px - 2.0) ** 2) / (2.0 * 7.5 * 7.5))
        s_gap = float(np.clip(dist_pen * (0.30 + 0.70 * bridge_ridge_mean) * (0.20 + 0.80 * geom_align), 0.0, 1.0))

    total = (
        0.34 * s_tan
        + 0.18 * s_rad
        + 0.14 * s_mot
        + 0.18 * s_tic
        + 0.16 * s_gap
    )
    return {
        "total": round(float(np.clip(total, 0.0, 1.0)), 4),
        "turn_deg": round(turn_deg, 1),
        "s_tan": round(s_tan, 4),
        "s_rad": round(s_rad, 4),
        "s_mot": round(s_mot, 4),
        "s_tic": round(s_tic, 4),
        "s_gap": round(s_gap, 4),
        "geom_align": round(geom_align, 4),
        "dt_arr": round(dt_arr, 2),
        "bridge_ridge": round(float(bridge_ridge_mean), 4),
        "gap_dist_px": round(float(gap_dist_px), 2),
    }


def _evaluate_junction_hypotheses(
    j_id: int,
    ports: List[Dict[str, object]],
    s_vessel: np.ndarray,
    sigma_bg: float,
    h: int,
    w: int,
) -> Dict[str, object]:
    """Explicitly compare crossing (non-connecting), true bifurcation, adhesion/detach,
    and continuation hypotheses at a clustered junction zone.
    """
    d = len(ports)
    pair_scores: Dict[Tuple[int, int], Dict[str, float]] = {}
    for i in range(d):
        for j in range(i + 1, d):
            pi, pj = ports[i], ports[j]
            curve = _smooth_cubic_bezier_pts(pi["anchor_yx"], pi["tangent_out"], pj["anchor_yx"], pj["tangent_out"], h, w)
            carr = np.asarray(curve, dtype=np.int32)
            br_ridge = float(np.mean(s_vessel[carr[:, 0], carr[:, 1]]))
            dist_p = float(np.hypot(pi["anchor_yx"][0] - pj["anchor_yx"][0], pi["anchor_yx"][1] - pj["anchor_yx"][1]))
            pair_scores[(i, j)] = _pair_transition_score(pi, pj, True, br_ridge, dist_p, sigma_bg)

    hypotheses: List[Dict[str, object]] = []

    if d <= 1:
        hypotheses.append({"type": "dead_end", "score": 0.50, "pairs": [], "bif_parent": None, "detail": "Single port"})
    elif d == 2:
        sc = pair_scores[(0, 1)]
        hypotheses.append(
            {
                "type": "continuation",
                "score": round(sc["total"], 4),
                "pairs": [[0, 1]],
                "bif_parent": None,
                "detail": f"turn={sc['turn_deg']}deg, s_rad={sc['s_rad']}, s_mot={sc['s_mot']}",
            }
        )
        hypotheses.append(
            {
                "type": "disconnected",
                "score": round(max(0.0, 0.55 - 0.50 * sc["total"]), 4),
                "pairs": [],
                "bif_parent": None,
                "detail": "Disconnect two ports",
            }
        )
    elif d == 3:
        # Compare: (a) true Y-bifurcation for each choice of parent p vs
        #          (b) adhesion / kissing (one smooth pass-through pair + 3rd port detached!)
        for parent_idx in range(3):
            cs = [k for k in range(3) if k != parent_idx]
            c1, c2 = cs[0], cs[1]
            rp = float(ports[parent_idx]["radius_px"])
            r1, r2 = float(ports[c1]["radius_px"]), float(ports[c2]["radius_px"])
            # Murray's law soft check: r_p^2.7 ~ r1^2.7 + r2^2.7 (plus parent shouldn't be tiny compared to children)
            murray_exp = (r1 ** 2.7 + r2 ** 2.7) ** (1.0 / 2.7)
            s_murray = float(math.exp(-((math.log((rp + 0.5) / (murray_exp + 0.5))) ** 2) / (2.0 * 0.45 * 0.45)))
            s_p1 = pair_scores[(min(parent_idx, c1), max(parent_idx, c1))]
            s_p2 = pair_scores[(min(parent_idx, c2), max(parent_idx, c2))]
            # Both children should leave roughly forward from parent (turn_deg < 105)
            fwd_ok = 1.0 if (s_p1["turn_deg"] < 98.0 and s_p2["turn_deg"] < 98.0) else 0.35
            bif_sc = (0.34 * s_p1["total"] + 0.34 * s_p2["total"] + 0.20 * s_murray + 0.12 * s_p1["s_mot"] * s_p2["s_mot"]) * (0.45 + 0.55 * fwd_ok)
            hypotheses.append(
                {
                    "type": "true_bifurcation",
                    "score": round(float(bif_sc), 4),
                    "pairs": [[parent_idx, c1], [parent_idx, c2]],
                    "bif_parent": int(parent_idx),
                    "detail": f"parent=p{parent_idx}->(p{c1},p{c2}), turns=({s_p1['turn_deg']},{s_p2['turn_deg']}), murray={s_murray:.2f}",
                }
            )
            # Adhesion hypothesis: pass-through pair (parent, c1) vs detached c2, etc.
            for pass_pair, det in [((min(parent_idx, c1), max(parent_idx, c1)), c2)]:
                ps = pair_scores[pass_pair]
                c_det_ps = pair_scores[(min(parent_idx, det), max(parent_idx, det))]
                # Favor adhesion only if detached branch meets at awkward obtuse/low-continuity angle & poor TIC/motion match
                bad_det = max(0.0, 1.0 - c_det_ps["s_tic"]) * 0.35 + max(0.0, 1.0 - c_det_ps["s_mot"]) * 0.35 + (0.25 if c_det_ps["turn_deg"] > 102 else 0.0)
                adh_sc = 0.65 * ps["total"] + 0.35 * min(1.0, bad_det + 0.12)
                hypotheses.append(
                    {
                        "type": "adhesion_detached",
                        "score": round(float(adh_sc), 4),
                        "pairs": [list(pass_pair)],
                        "detached_port": int(det),
                        "bif_parent": None,
                        "detail": f"pass=p{pass_pair[0]}<->p{pass_pair[1]}, detach=p{det} (turn={c_det_ps['turn_deg']}, dt_arr={c_det_ps['dt_arr']})",
                    }
                )
    else:
        # d >= 4 (e.g., X-crossing, overlapping bifurcations, multi-node cluster!)
        # 1. Enumerate disjoint 2-pair crossing hypotheses (non-connecting pass-through pairs!)
        # For d > 6, limit to top 4 strongest ports for crossing pairs + remaining attached greedily
        eval_ports = list(range(min(d, 6)))
        best_crossings = []
        for combo in itertools.combinations(eval_ports, 4):
            a, b, c, e = combo
            for pair1, pair2 in [((a, b), (c, e)), ((a, c), (b, e)), ((a, e), (b, c))]:
                s1 = pair_scores[pair1]
                s2 = pair_scores[pair2]
                # Cross-pair dissimilarity (different motion or radius or arrival strengthens non-connecting crossing!)
                diff_r = abs(math.log((ports[pair1[0]]["radius_px"] + 0.5) / (ports[pair2[0]]["radius_px"] + 0.5)))
                diff_t = abs(float(ports[pair1[0]]["t_arr"]) - float(ports[pair2[0]]["t_arr"]))
                sep_bonus = min(0.18, 0.08 * diff_r + 0.03 * diff_t)
                cross_sc = 0.45 * s1["total"] + 0.45 * s2["total"] + sep_bonus
                # Strongly reward when BOTH pairs are straight (< 50 deg turn!)
                if s1["turn_deg"] < 52.0 and s2["turn_deg"] < 52.0:
                    cross_sc += 0.12
                best_crossings.append(
                    {
                        "type": "crossing_pair",
                        "score": round(float(min(1.0, cross_sc)), 4),
                        "pairs": [list(pair1), list(pair2)],
                        "bif_parent": None,
                        "detail": f"cross A=p{pair1[0]}<->p{pair1[1]}({s1['turn_deg']}deg) || B=p{pair2[0]}<->p{pair2[1]}({s2['turn_deg']}deg)",
                    }
                )
        best_crossings.sort(key=lambda h_d: h_d["score"], reverse=True)
        hypotheses.extend(best_crossings[:4])

        # 2. Also evaluate multi-way bifurcation (1 parent fanning to children)
        for p_idx in range(d):
            children = [k for k in range(d) if k != p_idx]
            child_scs = [pair_scores[(min(p_idx, c), max(p_idx, c))]["total"] for c in children]
            hypotheses.append(
                {
                    "type": "multi_bifurcation",
                    "score": round(float(np.mean(child_scs) * 0.88), 4),
                    "pairs": [[p_idx, c] for c in children],
                    "bif_parent": int(p_idx),
                    "detail": f"hub parent=p{p_idx} -> {len(children)} ports",
                }
            )

    hypotheses.sort(key=lambda x: x["score"], reverse=True)
    winner = hypotheses[0]
    runner_up = hypotheses[1] if len(hypotheses) > 1 else None
    margin = round(float(winner["score"] - (runner_up["score"] if runner_up else 0.0)), 4)

    # Convert pair_scores dict to serializable list
    pair_list = []
    for (i, j), sc in pair_scores.items():
        pair_list.append(
            {
                "port_a": int(i),
                "port_b": int(j),
                "seg_a": int(ports[i]["seg_id"]),
                "seg_b": int(ports[j]["seg_id"]),
                **sc,
            }
        )

    # Build crossing-switch penalty lookup: inside a crossing_pair winner, switching between layer A and layer B is heavily penalized!
    crossing_same_layer = set()
    crossing_cross_layer = set()
    if winner["type"] == "crossing_pair" and len(winner["pairs"]) == 2:
        pA = set(winner["pairs"][0])
        pB = set(winner["pairs"][1])
        crossing_same_layer.add(tuple(sorted(winner["pairs"][0])))
        crossing_same_layer.add(tuple(sorted(winner["pairs"][1])))
        for u in pA:
            for v in pB:
                crossing_cross_layer.add((min(u, v), max(u, v)))

    return {
        "junction_id": int(j_id),
        "n_ports": int(d),
        "winner": winner,
        "runner_up": runner_up,
        "margin": margin,
        "ambiguity_flag": bool(margin < 0.10 and d >= 3),
        "pair_scores": pair_list,
        "pair_scores_map": pair_scores,
        "crossing_same_layer": crossing_same_layer,
        "crossing_cross_layer": crossing_cross_layer,
    }


def build_and_optimize_centerline_tree(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    mc_ts_data: Dict[str, object],
    root_data: Dict[str, object],
    use_fine_recall: bool = True,
    max_gap_bridge_px: float = 20.0,
) -> Dict[str, object]:
    """Build high-recall pre-MST candidate graph, cluster junction zones, evaluate crossing/
    bifurcation/adhesion/gap hypotheses, and globally optimize a single acyclic rooted tree
    via directed minimum-cost arborescence + SPR local edge-swaps.
    """
    s_vessel = fusion_data["S_vessel"] if use_fine_recall else fusion_data["S_vessel_fused_only"]
    r_opt = fusion_data["r_opt"]
    local_vel = fusion_data["local_vel"]
    local_vel_valid = fusion_data["local_vel_valid"]
    cath_lumen = root_data["catheter_lumen"]
    root_yx = root_data["root_yx"]
    d_stack = mc_ts_data["d_sm_stack"]
    sample_times = mc_ts_data["sample_times"]
    t_inj = int(seq_data["t_inj"])
    sigma_bg = float(seq_data["sigma_bg"])
    h, w = s_vessel.shape

    # Exclude detected catheter lumen cleanly from coronary candidate construction
    cath_zone = distance_transform_edt(~cath_lumen) <= 2.0 if np.any(cath_lumen) else np.zeros((h, w), dtype=bool)
    s_cor = np.where(cath_zone, 0.0, s_vessel).astype(np.float32)

    # 1. High-recall hysteresis candidate mask (preserves fine septal, diagonal, apical & OM twigs!)
    pos_vals = s_cor[s_cor > 0.02]
    if pos_vals.size > 100:
        tau_rec_low = float(np.clip(np.percentile(pos_vals, 18.0), 0.08, 0.14))
        tau_rec_high = float(np.clip(np.percentile(pos_vals, 52.0), 0.22, 0.34))
    else:
        tau_rec_low, tau_rec_high = 0.10, 0.24

    cand_mask = apply_hysteresis_threshold(s_cor, tau_rec_low, tau_rec_high)
    cand_mask = remove_small_holes(cand_mask, max_size=6)
    cand_mask = remove_small_objects(cand_mask, max_size=12)
    cand_mask = binary_closing(cand_mask, structure=disk(1))
    skel = skeletonize(cand_mask)

    # Build skeleton pixel graph & decompose into raw segments
    g_px = _build_skeleton_pixel_graph(skel)
    raw_segs, key_nodes = _decompose_skeleton_segments(g_px)

    # Drop isolated tiny dust components (< 8 px total) unrelated to junctions
    deg_map = dict(g_px.degree())
    kept_segs = []
    for seg in raw_segs:
        na, nb = seg["node_a"], seg["node_b"]
        da, db = deg_map.get(na, 0), deg_map.get(nb, 0)
        if seg["length_px"] < 7.0 and da == 1 and db == 1:
            continue
        kept_segs.append(seg)

    # 2. Junction Zone Clustering (groups multi-nodes AND short inter-bifurcation micro-stems like B4!)
    j_node_set = {n for n in key_nodes if deg_map.get(n, 0) >= 3}
    # Union-Find over junction pixels + endpoints of absorbed short internal stems
    parent_uf: Dict[Tuple[int, int], Tuple[int, int]] = {n: n for n in j_node_set}

    def _find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent_uf[rb] = ra

    # Merge nearby junction pixels (<= 5 px)
    j_list = list(j_node_set)
    for i in range(len(j_list)):
        ya, xa = j_list[i]
        for j in range(i + 1, len(j_list)):
            yb, xb = j_list[j]
            if (ya - yb) ** 2 + (xa - xb) ** 2 <= 25:
                _union(j_list[i], j_list[j])

    absorbed_microstems: List[Dict[str, object]] = []
    external_segs: List[Dict[str, object]] = []
    for seg in kept_segs:
        na, nb = seg["node_a"], seg["node_b"]
        da, db = deg_map.get(na, 0), deg_map.get(nb, 0)
        pts = seg["pts_yx"]
        mean_r = float(np.mean(r_opt[pts[:, 0], pts[:, 1]]))
        seg["mean_r"] = mean_r
        # Absorb short internal stems connecting two junctions (e.g., B4: L=2 px, r=7.02 px!)
        if da >= 3 and db >= 3 and (seg["length_px"] <= 14.0 or seg["length_px"] <= 2.2 * mean_r):
            _union(na, nb)
            seg["absorbed_reason"] = f"short_internal_stem(L={seg['length_px']:.1f}px <= max(14, 2.2*r={2.2*mean_r:.1f}))"
            absorbed_microstems.append(seg)
        # Drop tiny terminal fuzz spurs attached to a junction inside the parent trunk's radius
        elif (da >= 3 and db == 1 or db >= 3 and da == 1) and seg["length_px"] < max(6.5, 1.1 * mean_r):
            seg["absorbed_reason"] = f"terminal_micro_spur(L={seg['length_px']:.1f}px, r={mean_r:.1f})"
            absorbed_microstems.append(seg)
        else:
            external_segs.append(seg)

    # Re-index external segments 0..M-1
    for new_id, seg in enumerate(external_segs):
        seg["seg_id"] = new_id
        pts = seg["pts_yx"]
        seg["mean_s"] = float(np.mean(s_cor[pts[:, 0], pts[:, 1]]))
        seg["tic"] = _sample_branch_tic(pts, d_stack, h, w)
        seg["t_arr"] = _tic_arrival_time(seg["tic"], sample_times, t_inj, sigma_bg)

    # Build discrete Junction Zone clusters
    j_clusters: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for n in j_node_set:
        rn = _find(n)
        j_clusters.setdefault(rn, []).append(n)

    zone_map: Dict[Tuple[int, int], int] = {}
    zones: List[Dict[str, object]] = []
    for z_idx, (rn, nodes_in) in enumerate(j_clusters.items()):
        arr_z = np.asarray(nodes_in, dtype=np.float32)
        cy, cx = float(np.mean(arr_z[:, 0])), float(np.mean(arr_z[:, 1]))
        max_r_z = float(np.max(r_opt[arr_z[:, 0].astype(np.int32), arr_z[:, 1].astype(np.int32)]))
        # Zone radius encloses the junction overlap so port tangents/radii are measured cleanly OUTSIDE!
        spread = float(np.max(np.hypot(arr_z[:, 0] - cy, arr_z[:, 1] - cx))) if len(nodes_in) > 1 else 0.0
        r_zone = float(np.clip(max(spread + 2.5, max_r_z * 1.15, 5.0), 5.0, 12.0))
        for n in nodes_in:
            zone_map[n] = z_idx
        zones.append(
            {
                "junction_id": z_idx,
                "centroid_yx": (cy, cx),
                "radius_px": round(r_zone, 2),
                "raw_nodes": [[int(n[0]), int(n[1])] for n in nodes_in],
                "ports": [],
            }
        )

    # 3. Create external ports (2 per segment: end 0 at node_a, end 1 at node_b) & measure strictly OUTSIDE junction zones
    ports_by_seg: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    all_ports: List[Dict[str, object]] = []
    degree1_ports: List[Dict[str, object]] = []

    for seg in external_segs:
        sid = int(seg["seg_id"])
        pts = seg["pts_yx"]
        n_pts = pts.shape[0]
        pair_p = []
        for end_idx, (node_pt, from_start) in enumerate(((seg["node_a"], True), (seg["node_b"], False))):
            z_id = zone_map.get(node_pt, -1)
            # Walk outward past zone radius to estimate clean tangent, radius, motion & local TIC
            ordered = pts if from_start else pts[::-1]
            if z_id >= 0:
                cy, cx = zones[z_id]["centroid_yx"]
                rz = zones[z_id]["radius_px"]
                d_out = np.hypot(ordered[:, 0] - cy, ordered[:, 1] - cx)
                outside = np.where(d_out >= max(3.5, rz * 0.78))[0]
                skip_i = int(outside[0]) if outside.size > 0 else min(3, max(0, n_pts - 2))
            else:
                skip_i = 0

            skip_i = min(skip_i, max(0, n_pts - 3))
            anchor_yx = (float(ordered[skip_i, 0]), float(ordered[skip_i, 1]))
            raw_end_yx = (float(node_pt[0]), float(node_pt[1]))
            tan_out = _estimate_port_tangent(pts, from_start=from_start, skip_px=skip_i, fit_px=18)

            # Local radius, motion, and TIC sampled over [skip_i .. skip_i + 16] strictly outside the junction!
            s1 = min(n_pts, skip_i + 16)
            sub_pts = ordered[skip_i:s1]
            if sub_pts.shape[0] == 0:
                sub_pts = ordered[-1:]
            loc_r = float(np.median(r_opt[sub_pts[:, 0], sub_pts[:, 1]]))
            v_ok = local_vel_valid[sub_pts[:, 0], sub_pts[:, 1]]
            if np.any(v_ok):
                vel = np.median(local_vel[sub_pts[v_ok, 0], sub_pts[v_ok, 1]], axis=0).astype(np.float32)
                vel_valid = True
            else:
                vel = np.zeros(2, dtype=np.float32)
                vel_valid = False
            loc_tic = _sample_branch_tic(sub_pts, d_stack, h, w)
            loc_tarr = _tic_arrival_time(loc_tic, sample_times, t_inj, sigma_bg)

            port = {
                "port_id": len(all_ports),
                "seg_id": sid,
                "end_idx": end_idx,  # 0=node_a, 1=node_b
                "zone_id": int(z_id),
                "raw_end_yx": raw_end_yx,
                "anchor_yx": anchor_yx,
                "skip_idx": int(skip_i),
                "tangent_out": tan_out,
                "radius_px": loc_r,
                "vel": vel,
                "vel_valid": vel_valid,
                "tic": loc_tic,
                "t_arr": loc_tarr,
            }
            all_ports.append(port)
            pair_p.append(port)
            if z_id >= 0:
                zones[z_id]["ports"].append(port)
            else:
                degree1_ports.append(port)
        ports_by_seg.append((pair_p[0], pair_p[1]))

    # 4. Evaluate multi-hypothesis decisions at every Junction Zone
    junction_reports: List[Dict[str, object]] = []
    zone_lookup_res: Dict[int, Dict[str, object]] = {}
    for z in zones:
        j_res = _evaluate_junction_hypotheses(z["junction_id"], z["ports"], s_cor, sigma_bg, h, w)
        # Store serializable summary
        clean_rep = {
            "junction_id": int(z["junction_id"]),
            "centroid_xy": [round(float(z["centroid_yx"][1]), 1), round(float(z["centroid_yx"][0]), 1)],
            "radius_px": z["radius_px"],
            "n_ports": j_res["n_ports"],
            "ports": [
                {
                    "port_idx": k,
                    "seg_id": int(p["seg_id"]),
                    "end_idx": int(p["end_idx"]),
                    "anchor_xy": [round(p["anchor_yx"][1], 1), round(p["anchor_yx"][0], 1)],
                    "tangent_out_xy": [round(float(p["tangent_out"][1]), 3), round(float(p["tangent_out"][0]), 3)],
                    "radius_px": round(float(p["radius_px"]), 2),
                    "t_arr": round(float(p["t_arr"]), 2),
                    "vel_xy": [round(float(p["vel"][1]), 2), round(float(p["vel"][0]), 2)],
                }
                for k, p in enumerate(z["ports"])
            ],
            "winner": j_res["winner"],
            "runner_up": j_res["runner_up"],
            "margin": j_res["margin"],
            "ambiguity_flag": j_res["ambiguity_flag"],
            "pair_scores": j_res["pair_scores"],
        }
        junction_reports.append(clean_rep)
        zone_lookup_res[int(z["junction_id"])] = j_res

    # 5. Discover Gap-Bridge Candidate Edges (degree-1 endpoint pairs <= max_gap_bridge_px)
    # Also check degree-1 endpoint -> nearby junction zone or segment body!
    gap_candidates: List[Dict[str, object]] = []
    # (a) degree-1 <-> degree-1
    for i in range(len(degree1_ports)):
        pa = degree1_ports[i]
        for j in range(i + 1, len(degree1_ports)):
            pb = degree1_ports[j]
            if pa["seg_id"] == pb["seg_id"]:
                continue
            d_px = float(np.hypot(pa["raw_end_yx"][0] - pb["raw_end_yx"][0], pa["raw_end_yx"][1] - pb["raw_end_yx"][1]))
            if d_px <= max_gap_bridge_px:
                curve = _smooth_cubic_bezier_pts(pa["raw_end_yx"], pa["tangent_out"], pb["raw_end_yx"], pb["tangent_out"], h, w)
                carr = np.asarray(curve, dtype=np.int32)
                br_ridge = float(np.mean(s_cor[carr[:, 0], carr[:, 1]]))
                br_min = float(np.min(s_cor[carr[:, 0], carr[:, 1]]))
                sc = _pair_transition_score(pa, pb, False, br_ridge, d_px, sigma_bg)
                # Explicit gap hypothesis comparison: reattach vs keep disconnected
                reattach_ok = (sc["turn_deg"] <= 95.0) and (
                    (sc["total"] >= 0.42 and sc["geom_align"] >= 0.42)
                    or (d_px <= 11.0 and br_ridge >= 0.14 and sc["s_tan"] >= 0.55)
                )
                gap_candidates.append(
                    {
                        "type": "gap_d1_d1",
                        "port_a_id": int(pa["port_id"]),
                        "port_b_id": int(pb["port_id"]),
                        "seg_a": int(pa["seg_id"]),
                        "seg_b": int(pb["seg_id"]),
                        "a_xy": [round(pa["raw_end_yx"][1], 1), round(pa["raw_end_yx"][0], 1)],
                        "b_xy": [round(pb["raw_end_yx"][1], 1), round(pb["raw_end_yx"][0], 1)],
                        "dist_px": round(d_px, 2),
                        "bridge_min_ridge": round(br_min, 4),
                        "hypothesis": "gap_reattached" if reattach_ok else "gap_disconnected",
                        "ambiguity_flag": bool(0.36 <= sc["total"] <= 0.50),
                        "score_dict": sc,
                        "bridge_pts": curve,
                    }
                )

    # (b) degree-1 endpoint -> nearby junction zone port (<= 16 px) or mid-branch T-gap (<= 13 px)
    for pa in degree1_ports:
        for z in zones:
            d_z = float(np.hypot(pa["raw_end_yx"][0] - z["centroid_yx"][0], pa["raw_end_yx"][1] - z["centroid_yx"][1]))
            if d_z <= 16.0:
                if any(p["seg_id"] == pa["seg_id"] for p in z["ports"]):
                    continue
                # Find best compatible port in zone z
                best_pz = None
                best_sc = None
                best_c = None
                for pz in z["ports"]:
                    curve = _smooth_cubic_bezier_pts(pa["raw_end_yx"], pa["tangent_out"], pz["anchor_yx"], pz["tangent_out"], h, w)
                    carr = np.asarray(curve, dtype=np.int32)
                    br_r = float(np.mean(s_cor[carr[:, 0], carr[:, 1]]))
                    sc = _pair_transition_score(pa, pz, False, br_r, d_z, sigma_bg)
                    if best_sc is None or sc["total"] > best_sc["total"]:
                        best_sc = sc
                        best_pz = pz
                        best_c = curve
                if best_pz is not None and best_sc["total"] >= 0.44:
                    z_reattach_ok = (best_sc["turn_deg"] <= 95.0) and (best_sc["geom_align"] >= 0.30)
                    gap_candidates.append(
                        {
                            "type": "gap_d1_zone",
                            "port_a_id": int(pa["port_id"]),
                            "port_b_id": int(best_pz["port_id"]),
                            "seg_a": int(pa["seg_id"]),
                            "seg_b": int(best_pz["seg_id"]),
                            "a_xy": [round(pa["anchor_yx"][1], 1), round(pa["anchor_yx"][0], 1)],
                            "b_xy": [round(best_pz["anchor_yx"][1], 1), round(best_pz["anchor_yx"][0], 1)],
                            "dist_px": round(d_z, 2),
                            "hypothesis": "gap_reattached" if z_reattach_ok else "gap_disconnected",
                            "ambiguity_flag": bool(best_sc["total"] < 0.54),
                            "score_dict": best_sc,
                            "bridge_pts": best_c,
                        }
                    )

    # 6. Build Directed Segment-Connection Multigraph & Run Rooted Optimal Tree Search + SPR Edge Swaps
    if not external_segs:
        raise RuntimeError("No candidate external vessel segments extracted.")

    # Locate root segment closest to root_yx
    best_root_sid = 0
    best_root_dist = 1e9
    best_root_pt_idx = 0
    for seg in external_segs:
        pts = seg["pts_yx"]
        d2 = (pts[:, 0] - root_yx[0]) ** 2 + (pts[:, 1] - root_yx[1]) ** 2
        idx = int(np.argmin(d2))
        if float(d2[idx]) < best_root_dist:
            best_root_dist = float(d2[idx])
            best_root_sid = int(seg["seg_id"])
            best_root_pt_idx = idx

    # Build lookup of legal port-to-port transitions with explicit costs & metadata
    # transitions[port_from_id] -> list of dicts describing edge to port_to_id (entering seg_to!)
    transitions: Dict[int, List[Dict[str, object]]] = {p["port_id"]: [] for p in all_ports}

    # (a) Same-junction transitions (with crossing-layer switch penalty!)
    for z in zones:
        j_res = zone_lookup_res[z["junction_id"]]
        ps_map = j_res["pair_scores_map"]
        same_l = j_res["crossing_same_layer"]
        cross_l = j_res["crossing_cross_layer"]
        z_ports = z["ports"]
        for i in range(len(z_ports)):
            for j in range(len(z_ports)):
                if i == j:
                    continue
                pi, pj = z_ports[i], z_ports[j]
                if pi["seg_id"] == pj["seg_id"]:
                    continue
                key = (min(i, j), max(i, j))
                sc = ps_map[key]
                is_cross_same = key in same_l
                is_cross_switch = key in cross_l
                # Cost formula: lower = preferred parent -> child link!
                cross_pen = 1.65 if is_cross_switch else (-0.28 if is_cross_same else 0.0)
                # Penalize hairpin U-turns strongly (>105 deg)
                hairpin_pen = 1.25 if sc["turn_deg"] > 105.0 else (0.35 if sc["turn_deg"] > 80.0 else 0.0)
                # Soft backflow penalty if child clearly arrives BEFORE parent
                backflow_s = max(0.0, float(pi["t_arr"]) - float(pj["t_arr"]) - 2.0)
                backflow_pen = min(0.85, 0.14 * backflow_s)
                edge_cost = (
                    1.0 * (1.0 - sc["total"])
                    + 0.45 * (1.0 - sc["s_tan"])
                    + cross_pen
                    + hairpin_pen
                    + backflow_pen
                )
                transitions[pi["port_id"]].append(
                    {
                        "from_port_id": int(pi["port_id"]),
                        "to_port_id": int(pj["port_id"]),
                        "from_seg": int(pi["seg_id"]),
                        "to_seg": int(pj["seg_id"]),
                        "source": "crossing_same_layer" if is_cross_same else ("crossing_switch" if is_cross_switch else "junction"),
                        "junction_id": int(z["junction_id"]),
                        "cost": float(edge_cost),
                        "link_score": float(sc["total"] * (0.45 if is_cross_switch else 1.0)),
                        "score_dict": sc,
                        "is_crossing_switch": bool(is_cross_switch),
                        "is_gap_bridge": False,
                        "bridge_pts": None,
                        "ambiguity_flag": bool(j_res["ambiguity_flag"]),
                    }
                )

    # (b) Gap-bridge transitions (ONLY add plausible bridges, penalizing long weak gaps!)
    for gc in gap_candidates:
        sc = gc["score_dict"]
        # Add gap bridge to transition graph if not totally disconnected noise
        if gc["hypothesis"] != "gap_reattached" and sc["total"] < 0.36:
            continue
        pa = all_ports[gc["port_a_id"]]
        pb = all_ports[gc["port_b_id"]]
        for pf, pt in ((pa, pb), (pb, pa)):
            backflow_s = max(0.0, float(pf["t_arr"]) - float(pt["t_arr"]) - 2.0)
            # Strong collinear gap with close distance (like B24->B10 8.6 px!) gets LOW cost;
            # awkward sharp-angle gap (like B39<->B44 9.4 px!) gets HIGH cost!
            gap_pen = 0.25 + 0.045 * float(gc["dist_px"]) + (0.95 if sc["turn_deg"] > 75.0 else 0.0) + (0.65 if gc["hypothesis"] != "gap_reattached" else 0.0)
            edge_cost = 1.0 * (1.0 - sc["total"]) + gap_pen + min(0.85, 0.14 * backflow_s)
            transitions[pf["port_id"]].append(
                {
                    "from_port_id": int(pf["port_id"]),
                    "to_port_id": int(pt["port_id"]),
                    "from_seg": int(pf["seg_id"]),
                    "to_seg": int(pt["seg_id"]),
                    "source": gc["hypothesis"],
                    "junction_id": -1,
                    "cost": float(edge_cost),
                    "link_score": float(sc["total"] * (0.65 if gc["hypothesis"] != "gap_reattached" else 1.0)),
                    "score_dict": sc,
                    "is_crossing_switch": False,
                    "is_gap_bridge": True,
                    "bridge_pts": gc["bridge_pts"] if pf["port_id"] == pa["port_id"] else list(reversed(gc["bridge_pts"])),
                    "ambiguity_flag": bool(gc["ambiguity_flag"]),
                }
            )

    # Also allow root initialization out of BOTH ends of the root segment (super-root -> S_root)
    super_root = "SUPER_ROOT"
    g_dir = nx.DiGraph()
    g_dir.add_node(super_root)
    p_ra, p_rb = ports_by_seg[best_root_sid]
    g_dir.add_node((best_root_sid, 0))  # exiting at end 0 (node_a)
    g_dir.add_node((best_root_sid, 1))  # exiting at end 1 (node_b)
    g_dir.add_edge(super_root, (best_root_sid, 0), weight=0.0, meta={"source": "root_seed"})
    g_dir.add_edge(super_root, (best_root_sid, 1), weight=0.0, meta={"source": "root_seed"})

    # Dijkstra / shortest-path oriented tree over segment orientations:
    # A segment S_k entered at port `end_in` exits at port `end_out = 1 - end_in`!
    import heapq
    seg_cost: Dict[int, float] = {}
    seg_parent: Dict[int, Dict[str, object] | None] = {}
    seg_enter_end: Dict[int, int] = {}

    # Seed root segment (special: both ends can serve as exit ports!)
    seg_cost[best_root_sid] = 0.0
    seg_parent[best_root_sid] = None
    seg_enter_end[best_root_sid] = -1

    pq: List[Tuple[float, int, int]] = []  # (accum_cost, seg_id, exit_end)
    heapq.heappush(pq, (0.0, best_root_sid, 0))
    heapq.heappush(pq, (0.0, best_root_sid, 1))

    expanded_exits = set()
    # We use direct local attachment cost (NOT accumulated path length!) in Prim-style MST
    # so distal real branches smoothly choose their BEST local parent regardless of hop depth!
    while pq:
        c_edge, u_sid, u_exit_end = heapq.heappop(pq)
        if (u_sid, u_exit_end) in expanded_exits:
            continue
        expanded_exits.add((u_sid, u_exit_end))
        u_port = ports_by_seg[u_sid][u_exit_end]
        for tr in transitions[u_port["port_id"]]:
            v_sid = tr["to_seg"]
            if v_sid == u_sid:
                continue
            v_enter_port = all_ports[tr["to_port_id"]]
            v_enter_end = int(v_enter_port["end_idx"])
            v_exit_end = 1 - v_enter_end
            # Slight tie-break using arrival time consistency & local cost (Prim's arborescence!)
            if v_sid not in seg_cost:
                seg_cost[v_sid] = float(tr["cost"])
                seg_parent[v_sid] = tr
                seg_enter_end[v_sid] = v_enter_end
                heapq.heappush(pq, (float(tr["cost"]), v_sid, v_exit_end))

    # 7. Iterative Subtree-Prune-and-Regraft (SPR) Edge-Swap Optimization
    # Allows re-parenting ANY segment (including internal subtrees!) to a strictly lower-cost
    # legal non-descendant parent AND records runner-up alternatives & margins!
    def _build_children_map(par_map):
        ch: Dict[int, List[int]] = {s: [] for s in par_map}
        for s, tr in par_map.items():
            if tr is not None:
                ch[tr["from_seg"]].append(s)
        return ch

    def _descendants(root_s: int, ch_map: Dict[int, List[int]]) -> set:
        desc = {root_s}
        q = [root_s]
        while q:
            u = q.pop()
            for v in ch_map.get(u, []):
                if v not in desc:
                    desc.add(v)
                    q.append(v)
        return desc

    swaps_log: List[Dict[str, object]] = []
    # Also compute ALL candidate parent transitions for each segment for SPR + runner-up audit
    incoming_by_seg: Dict[int, List[Dict[str, object]]] = {s["seg_id"]: [] for s in external_segs}
    for pf_id, tr_list in transitions.items():
        for tr in tr_list:
            incoming_by_seg[tr["to_seg"]].append(tr)

    # First ensure disconnected high-recall fragments that are reachable via a tight gap <= 18 px
    # from any tree segment (even if blocked earlier) get added if cost is reasonable
    for _pass in range(2):
        ch_map = _build_children_map(seg_parent)
        changed = False
        for s_obj in external_segs:
            v_sid = s_obj["seg_id"]
            if v_sid in seg_parent:
                continue
            best_tr = None
            for tr in incoming_by_seg[v_sid]:
                u_sid = tr["from_seg"]
                if u_sid not in seg_parent:
                    continue
                if u_sid != best_root_sid:
                    u_exit_end = int(all_ports[tr["from_port_id"]]["end_idx"])
                    if u_exit_end == seg_enter_end[u_sid]:
                        continue
                if tr["cost"] <= 1.85:
                    if best_tr is None or tr["cost"] < best_tr["cost"]:
                        best_tr = tr
            if best_tr is not None:
                seg_parent[v_sid] = best_tr
                seg_cost[v_sid] = float(best_tr["cost"])
                seg_enter_end[v_sid] = int(all_ports[best_tr["to_port_id"]]["end_idx"])
                changed = True
        if not changed:
            break

    # Now run SPR edge-swaps!
    for it in range(10):
        swapped = False
        ch_map = _build_children_map(seg_parent)
        for v_sid in list(seg_parent.keys()):
            if v_sid == best_root_sid or seg_parent[v_sid] is None:
                continue
            cur_tr = seg_parent[v_sid]
            cur_enter = seg_enter_end[v_sid]
            desc = _descendants(v_sid, ch_map)
            best_alt = cur_tr
            for tr in incoming_by_seg[v_sid]:
                u_sid = tr["from_seg"]
                if u_sid not in seg_parent or u_sid in desc:
                    continue
                # Do not reverse v_sid in-place if it already has children attached to its opposite exit port
                cand_enter = int(all_ports[tr["to_port_id"]]["end_idx"])
                if cand_enter != cur_enter and len(ch_map.get(v_sid, [])) > 0:
                    continue
                # Also verify u_sid is NOT exiting from its own entry port (unless u_sid is root!)
                if u_sid != best_root_sid:
                    u_exit_end = int(all_ports[tr["from_port_id"]]["end_idx"])
                    if u_exit_end == seg_enter_end[u_sid]:
                        continue
                if tr["cost"] < best_alt["cost"] - 0.05:
                    best_alt = tr
            if best_alt is not cur_tr:
                swaps_log.append(
                    {
                        "iter": it,
                        "seg_id": int(v_sid),
                        "old_parent": int(cur_tr["from_seg"]),
                        "new_parent": int(best_alt["from_seg"]),
                        "old_source": cur_tr["source"],
                        "new_source": best_alt["source"],
                        "old_cost": round(float(cur_tr["cost"]), 4),
                        "new_cost": round(float(best_alt["cost"]), 4),
                        "delta": round(float(best_alt["cost"] - cur_tr["cost"]), 4),
                    }
                )
                seg_parent[v_sid] = best_alt
                seg_cost[v_sid] = float(best_alt["cost"])
                seg_enter_end[v_sid] = int(all_ports[best_alt["to_port_id"]]["end_idx"])
                swapped = True
                break
        if not swapped:
            break

    # Compute runner-up alternative parent & margin for every connected non-root segment
    ch_map = _build_children_map(seg_parent)
    alt_info: Dict[int, Dict[str, object]] = {}
    for v_sid, cur_tr in seg_parent.items():
        if cur_tr is None:
            alt_info[v_sid] = {"alt_parent_seg": -1, "alt_link_score": 0.0, "alt_margin": 1.0, "ambiguity_flag": False}
            continue
        desc = _descendants(v_sid, ch_map)
        alts = [
            tr
            for tr in incoming_by_seg[v_sid]
            if tr["from_seg"] in seg_parent
            and tr["from_seg"] not in desc
            and tr["from_seg"] != cur_tr["from_seg"]
        ]
        if alts:
            alts.sort(key=lambda t: t["cost"])
            top_a = alts[0]
            margin = float(top_a["cost"] - cur_tr["cost"])
            alt_info[v_sid] = {
                "alt_parent_seg": int(top_a["from_seg"]),
                "alt_link_score": round(float(top_a["link_score"]), 4),
                "alt_cost": round(float(top_a["cost"]), 4),
                "alt_margin": round(margin, 4),
                "alt_source": top_a["source"],
                "ambiguity_flag": bool(cur_tr["ambiguity_flag"] or margin < 0.14),
            }
        else:
            alt_info[v_sid] = {
                "alt_parent_seg": -1,
                "alt_link_score": 0.0,
                "alt_cost": 99.0,
                "alt_margin": 1.0,
                "alt_source": "none",
                "ambiguity_flag": bool(cur_tr["ambiguity_flag"]),
            }

    # 8. Assemble explicit oriented branch records (including exact bridge geometry inside junctions!)
    # Note: every branch edge in the tree has unique logical `parent_seg_id` and explicit logical `from_node_id`/`to_node_id`
    # so crossing vessels have DISTINCT logical node identities even when projecting onto the same (x, y)!
    ordered_branches: List[Dict[str, object]] = []
    node_table: Dict[int, Dict[str, object]] = {}
    next_nid = 1

    # Root segment splits conceptually at root_pt_idx into root_node -> exit_a and root_node -> exit_b
    root_seg_pts = external_segs[best_root_sid]["pts_yx"]
    r_pt = (int(root_seg_pts[best_root_pt_idx, 0]), int(root_seg_pts[best_root_pt_idx, 1]))
    root_node_id = next_nid
    next_nid += 1
    node_table[root_node_id] = {
        "node_id": root_node_id,
        "x": r_pt[1],
        "y": r_pt[0],
        "node_type": "ostium_root",
        "junction_id": -1,
        "crossing_layer_tag": "root",
    }

    # Map (seg_id, end_idx) -> logical node_id (shared ONLY when truly joined in the logical tree,
    # NEVER shared across non-connecting crossing layers!)
    exit_node_map: Dict[Tuple[int, int], int] = {}
    exit_poly_map: Dict[Tuple[int, int], np.ndarray] = {}

    # BFS order from best_root_sid
    bfs_order: List[int] = [best_root_sid]
    q_b = [best_root_sid]
    while q_b:
        u = q_b.pop(0)
        for v in ch_map.get(u, []):
            bfs_order.append(v)
            q_b.append(v)

    for sid in bfs_order:
        seg = external_segs[sid]
        tr = seg_parent[sid]
        pts = seg["pts_yx"]
        if tr is None:
            # Split root segment into 1 or 2 directed branches from root_pt_idx (skip tiny < 4 px side if childless)
            for end_idx, raw_sub in ((0, pts[: best_root_pt_idx + 1][::-1]), (1, pts[best_root_pt_idx:])):
                if raw_sub.shape[0] < 2:
                    continue
                if raw_sub.shape[0] < 4 and len(ch_map.get(sid, [])) == 0:
                    continue
                clean_sub = ensure_8conn_chain(raw_sub, h, w)
                en_id = next_nid
                next_nid += 1
                ep = clean_sub[-1]
                exit_node_map[(sid, end_idx)] = en_id
                exit_poly_map[(sid, end_idx)] = clean_sub
                z_id = zone_map.get((int(ep[0]), int(ep[1])), -1)
                node_table[en_id] = {
                    "node_id": en_id,
                    "x": int(ep[1]),
                    "y": int(ep[0]),
                    "node_type": "junction_port" if z_id >= 0 else "leaf_tip",
                    "junction_id": int(z_id),
                    "crossing_layer_tag": f"root_arm_{end_idx}",
                }
                ordered_branches.append(
                    {
                        "seg_id": sid,
                        "root_arm": end_idx,
                        "parent_seg_id": -1,
                        "from_node_id": root_node_id,
                        "to_node_id": en_id,
                        "pts_yx": clean_sub,
                        "bridge_pts_yx": None,
                        "transition": None,
                        "alt_info": alt_info[sid],
                        "mean_r": float(seg["mean_r"]),
                    }
                )
        else:
            p_sid = int(tr["from_seg"])
            p_port = all_ports[tr["from_port_id"]]
            c_port = all_ports[tr["to_port_id"]]
            c_enter_end = int(c_port["end_idx"])
            c_exit_end = 1 - c_enter_end

            p_exit_key = (p_sid, int(p_port["end_idx"]))
            if p_exit_key not in exit_node_map:
                if p_sid == best_root_sid:
                    exit_node_map[p_exit_key] = root_node_id
                    exit_poly_map[p_exit_key] = np.asarray([r_pt], dtype=np.int32)
                else:
                    raise RuntimeError(
                        f"Missing parent exit node for {p_exit_key} while attaching child seg {sid}; refusing orphan node creation."
                    )
            src_nid = exit_node_map[p_exit_key]
            src_yx = (int(node_table[src_nid]["y"]), int(node_table[src_nid]["x"]))
            if tr["source"] in ("crossing_same_layer", "crossing_switch"):
                node_table[src_nid]["node_type"] = "crossing_layer_node"
                node_table[src_nid]["junction_id"] = int(tr["junction_id"])
                prev_tag = str(node_table[src_nid].get("crossing_layer_tag", "standard"))
                new_tag = f"{tr['source']}_p{p_sid}_c{sid}"
                node_table[src_nid]["crossing_layer_tag"] = new_tag if prev_tag == "standard" else f"{prev_tag}|{new_tag}"

            # Build smooth bridge from parent anchor -> child anchor, STRICTLY preserving endpoints!
            if tr["is_gap_bridge"] and tr["bridge_pts"] is not None:
                br_pts = ensure_8conn_chain(np.asarray(tr["bridge_pts"], dtype=np.int32), h, w)
            else:
                br_list = _smooth_cubic_bezier_pts(
                    p_port["anchor_yx"], p_port["tangent_out"], c_port["anchor_yx"], c_port["tangent_out"], h, w
                )
                br_pts = ensure_8conn_chain(np.asarray(br_list, dtype=np.int32), h, w)

            # Ensure bridge starts EXACTLY at parent's exported logical node `src_yx`:
            # when p_port['anchor_yx'] was offset inside a junction zone, walk BACK along the
            # parent's OWN actual centerline polyline (NO invented straight-line glue!).
            b_start = (int(br_pts[0, 0]), int(br_pts[0, 1]))
            if b_start != src_yx:
                p_poly = exit_poly_map.get(p_exit_key)
                if p_poly is not None and p_poly.shape[0] >= 2:
                    d2_b = (p_poly[:, 0] - b_start[0]) ** 2 + (p_poly[:, 1] - b_start[1]) ** 2
                    idx_near = int(np.argmin(d2_b))
                    d_near = math.hypot(float(p_poly[idx_near, 0] - b_start[0]), float(p_poly[idx_near, 1] - b_start[1]))
                    if d_near <= 1.5:
                        stub_rev = p_poly[idx_near:][::-1]
                        br_pts = concat_8conn_polylines(stub_rev, br_pts, h, w, label_ctx=f"p{p_sid}_stub_to_c{sid}")
                    else:
                        # Re-anchor bridge directly from exact src_yx using smooth Hermite curve (short junction radius only)
                        p_d_src = math.hypot(float(src_yx[0] - b_start[0]), float(src_yx[1] - b_start[1]))
                        if p_d_src > 18.0:
                            raise RuntimeError(f"Bridge start {b_start} unexpectedly far ({p_d_src:.1f} px) from parent node {src_yx} on p{p_sid}->c{sid}")
                        br_list2 = _smooth_cubic_bezier_pts(
                            (float(src_yx[0]), float(src_yx[1])),
                            p_port["tangent_out"],
                            c_port["anchor_yx"],
                            c_port["tangent_out"],
                            h,
                            w,
                        )
                        br_pts = ensure_8conn_chain(np.asarray(br_list2, dtype=np.int32), h, w)
                else:
                    br_list2 = _smooth_cubic_bezier_pts(
                        (float(src_yx[0]), float(src_yx[1])),
                        p_port["tangent_out"],
                        c_port["anchor_yx"],
                        c_port["tangent_out"],
                        h,
                        w,
                    )
                    br_pts = ensure_8conn_chain(np.asarray(br_list2, dtype=np.int32), h, w)

            # Trim child segment from c_port["skip_idx"] outward (for degree-1 gap ports, skip_idx is 0!).
            # Align bridge end strictly with body_c[0] — deduplicate ONLY when identical!
            ordered_c = pts if c_enter_end == 0 else pts[::-1]
            c_skip = 0 if (tr["is_gap_bridge"] and c_port["zone_id"] < 0) else min(int(c_port["skip_idx"]), max(0, ordered_c.shape[0] - 2))
            body_c = ensure_8conn_chain(ordered_c[c_skip:], h, w)
            b_end = (int(br_pts[-1, 0]), int(br_pts[-1, 1]))
            c_start = (int(body_c[0, 0]), int(body_c[0, 1]))
            if b_end != c_start:
                # Re-verify bridge end against c_start (sub-pixel rounding or zone anchor mismatch)
                d_seam = math.hypot(float(b_end[0] - c_start[0]), float(b_end[1] - c_start[1]))
                if d_seam <= 1.42:
                    # 8-adjacent or diagonal: keep both endpoints! concat_8conn_polylines will preserve them!
                    pass
                elif d_seam <= 3.5:
                    # Small sub-pixel anchor rounding difference: close strictly with Bresenham step
                    br_pts = ensure_8conn_chain(np.vstack([br_pts, np.asarray([[c_start[0], c_start[1]]], dtype=np.int32)]), h, w, max_allowed_step=4.0)
                else:
                    raise RuntimeError(
                        f"Gap bridge end {b_end} disagrees with child start {c_start} by {d_seam:.2f} px (seg {p_sid}->{sid}, src={tr['source']})"
                    )
            full_pts = concat_8conn_polylines(br_pts, body_c, h, w, label_ctx=f"p{p_sid}_c{sid}_{tr['source']}")

            dst_nid = next_nid
            next_nid += 1
            exit_node_map[(sid, c_exit_end)] = dst_nid
            exit_poly_map[(sid, c_exit_end)] = full_pts
            ep = full_pts[-1]
            c_exit_port = ports_by_seg[sid][c_exit_end]
            node_table[dst_nid] = {
                "node_id": dst_nid,
                "x": int(ep[1]),
                "y": int(ep[0]),
                "node_type": "junction_port" if c_exit_port["zone_id"] >= 0 else "leaf_tip",
                "junction_id": int(c_exit_port["zone_id"]),
                "crossing_layer_tag": "standard",
            }
            ordered_branches.append(
                {
                    "seg_id": sid,
                    "root_arm": -1,
                    "parent_seg_id": p_sid,
                    "from_node_id": src_nid,
                    "to_node_id": dst_nid,
                    "pts_yx": full_pts,
                    "bridge_pts_yx": br_pts,
                    "transition": tr,
                    "alt_info": alt_info[sid],
                    "mean_r": float(seg["mean_r"]),
                }
            )

    # Note: connect exact pixel bridge from root_node or parent segment pixel to br_pts[0] during 1-px rasterization
    # so the 2D mask is ALWAYS strictly 1 connected component even when ports were anchored outside R_zone!
    return {
        "root_yx": r_pt,
        "root_seg_id": int(best_root_sid),
        "root_node_id": int(root_node_id),
        "cand_mask": cand_mask,
        "skel": skel,
        "external_segs": external_segs,
        "absorbed_microstems": absorbed_microstems,
        "zones": junction_reports,
        "gap_candidates": [
            {k: v for k, v in gc.items() if k != "bridge_pts"} for gc in gap_candidates
        ],
        "ordered_branches": ordered_branches,
        "node_table": list(node_table.values()),
        "swaps_log": swaps_log,
        "tau_rec_low": tau_rec_low,
        "tau_rec_high": tau_rec_high,
        "ports_by_seg": ports_by_seg,
    }
