"""Single-source-of-truth 8-connectivity, logical-tree, endpoint, and re-rasterization verifier for V4."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt, label


def bresenham_8conn(p0: Tuple[int, int], p1: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Bresenham 8-connected pixel line between (y0, x0) and (y1, x1)."""
    y0, x0 = int(p0[0]), int(p0[1])
    y1, x1 = int(p1[0]), int(p1[1])
    dy, dx = abs(y1 - y0), abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    err = dx - dy
    pts: List[Tuple[int, int]] = []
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


def ensure_8conn_chain(pts_yx: np.ndarray, h: int, w: int, max_allowed_step: float = 3.0) -> np.ndarray:
    """Validate and minimally repair sub-pixel rounding jumps (<= max_allowed_step) into strict 8-connected chain.

    Raises RuntimeError if a genuine gap (> max_allowed_step) is encountered, forbidding silent straight-line bridging!
    """
    arr = np.asarray(pts_yx, dtype=np.int32)
    if arr.shape[0] == 0:
        return arr
    arr = arr.copy()
    arr[:, 0] = np.clip(arr[:, 0], 0, h - 1)
    arr[:, 1] = np.clip(arr[:, 1], 0, w - 1)
    out: List[Tuple[int, int]] = [(int(arr[0, 0]), int(arr[0, 1]))]
    for i in range(1, arr.shape[0]):
        q = (int(arr[i, 0]), int(arr[i, 1]))
        prev = out[-1]
        if q == prev:
            continue
        dy = abs(q[0] - prev[0])
        dx = abs(q[1] - prev[1])
        if max(dy, dx) > 1:
            step_d = math.hypot(float(dy), float(dx))
            if step_d > max_allowed_step:
                raise RuntimeError(
                    f"Illegal discontinuity of {step_d:.2f} px inside edge polyline: {prev} -> {q} (max_allowed={max_allowed_step})"
                )
            out.extend(bresenham_8conn(prev, q)[1:])
        else:
            out.append(q)
    return np.asarray(out, dtype=np.int32)


def concat_8conn_polylines(a_yx: np.ndarray, b_yx: np.ndarray, h: int, w: int, label_ctx: str = "") -> np.ndarray:
    """Concatenate two 8-connected polylines, deduplicating ONLY when a[-1] == b[0].

    Fails loudly if the seam is not 8-adjacent (never drops endpoints silently!).
    """
    a = np.asarray(a_yx, dtype=np.int32)
    b = np.asarray(b_yx, dtype=np.int32)
    if a.shape[0] == 0:
        return ensure_8conn_chain(b, h, w)
    if b.shape[0] == 0:
        return ensure_8conn_chain(a, h, w)
    ay, ax = int(a[-1, 0]), int(a[-1, 1])
    by, bx = int(b[0, 0]), int(b[0, 1])
    if (ay, ax) == (by, bx):
        merged = np.vstack([a, b[1:]]) if b.shape[0] > 1 else a.copy()
    else:
        cheb = max(abs(ay - by), abs(ax - bx))
        if cheb > 1:
            raise RuntimeError(
                f"Polyline seam mismatch ({label_ctx}): bridge end {(ay, ax)} vs child start {(by, bx)} (cheb={cheb})"
            )
        merged = np.vstack([a, b])
    return ensure_8conn_chain(merged, h, w)


def rasterize_from_final_edges(
    surviving_edges: List[Dict[str, object]],
    h: int,
    w: int,
) -> np.ndarray:
    """Re-rasterize strict 1-px tree mask solely from the final surviving edges' integer pts_yx arrays."""
    mask = np.zeros((h, w), dtype=bool)
    for e in surviving_edges:
        pts = np.asarray(e["pts_yx"], dtype=np.int32)
        if pts.shape[0] == 0:
            continue
        iy = np.clip(pts[:, 0], 0, h - 1)
        ix = np.clip(pts[:, 1], 0, w - 1)
        mask[iy, ix] = True
    return mask


def verify_single_source_tree(
    nodes_table: List[Dict[str, object]],
    edges_table: List[Dict[str, object]],
    surviving_polylines: List[Dict[str, object]],
    tree_mask: np.ndarray,
    display_1px: np.ndarray,
    root_node_id: int,
) -> Dict[str, object]:
    """Exhaustive mathematical audit ensuring CSV, NPY, PNG, and HTML derive from one verified tree."""
    h, w = tree_mask.shape
    node_map = {int(n["node_id"]): n for n in nodes_table}
    surv_edges = [e for e in edges_table if e["in_final_tree"]]
    poly_map = {int(p["branch_id"]): p for p in surviving_polylines}

    # 1. Logical graph: single rooted acyclic tree
    g_dir = nx.DiGraph()
    edge_by_to: Dict[int, int] = {}
    for e in surv_edges:
        fn, tn, bid = int(e["from_node_id"]), int(e["to_node_id"]), int(e["branch_id"])
        assert fn in node_map and tn in node_map, f"B{bid} references missing node ({fn}, {tn})"
        assert not g_dir.has_edge(fn, tn), f"Duplicate edge {fn}->{tn} on B{bid}"
        assert tn not in edge_by_to, f"Node {tn} has multiple parents (B{edge_by_to[tn]} and B{bid})"
        g_dir.add_edge(fn, tn, branch_id=bid)
        edge_by_to[tn] = bid

    g_und = g_dir.to_undirected()
    n_v = g_und.number_of_nodes()
    n_e = g_und.number_of_edges()
    n_log_cc = nx.number_connected_components(g_und) if n_v > 0 else 0
    n_cycles = len(nx.cycle_basis(g_und)) if n_v > 0 else 0
    is_tree = bool(n_v > 0 and nx.is_tree(g_und))

    # 2. parent_branch_id consistency & root traceability
    parent_mismatch = []
    untraceable = []
    for e in surv_edges:
        bid = int(e["branch_id"])
        fn = int(e["from_node_id"])
        p_bid = int(e["parent_branch_id"])
        if fn == root_node_id:
            if p_bid != 0:
                parent_mismatch.append((bid, p_bid, 0))
        else:
            exp_p = edge_by_to.get(fn, -1)
            if p_bid != exp_p:
                parent_mismatch.append((bid, p_bid, exp_p))
        # Trace upward to root_node_id
        cur = fn
        hops = 0
        ok_root = False
        while hops <= n_e + 2:
            if cur == root_node_id:
                ok_root = True
                break
            pe = edge_by_to.get(cur)
            if pe is None:
                break
            par_row = next(r for r in surv_edges if int(r["branch_id"]) == pe)
            cur = int(par_row["from_node_id"])
            hops += 1
        if not ok_root:
            untraceable.append(bid)

    # 3. Within-edge 8-connectivity & endpoint hit distance vs tree_mask
    dt = distance_transform_edt(~tree_mask) if np.any(tree_mask) else np.full((h, w), 999.0)
    internal_gaps = []
    endpoint_misses = []
    for e in surv_edges:
        bid = int(e["branch_id"])
        assert bid in poly_map, f"Missing surviving polyline for B{bid}"
        pts = np.asarray(poly_map[bid]["pts_int_yx"], dtype=np.int32)
        if pts.shape[0] >= 2:
            steps = np.abs(np.diff(pts, axis=0))
            max_step = int(np.max(steps))
            if max_step > 1:
                bad_i = np.where(np.max(steps, axis=1) > 1)[0]
                internal_gaps.append((bid, max_step, int(bad_i.size)))
        fn_n = node_map[int(e["from_node_id"])]
        tn_n = node_map[int(e["to_node_id"])]
        df_mask = float(dt[int(fn_n["y"]), int(fn_n["x"])])
        dt_mask = float(dt[int(tn_n["y"]), int(tn_n["x"])])
        df_poly = float(math.hypot(pts[0, 0] - fn_n["y"], pts[0, 1] - fn_n["x"])) if pts.shape[0] else 999.0
        dt_poly = float(math.hypot(pts[-1, 0] - tn_n["y"], pts[-1, 1] - tn_n["x"])) if pts.shape[0] else 999.0
        if max(df_mask, dt_mask, df_poly, dt_poly) > 0.0:
            endpoint_misses.append(
                {
                    "branch_id": bid,
                    "from_dist_mask": round(df_mask, 3),
                    "to_dist_mask": round(dt_mask, 3),
                    "from_dist_poly": round(df_poly, 3),
                    "to_dist_poly": round(dt_poly, 3),
                }
            )

    # 4. Re-rasterization XOR check
    re_mask = rasterize_from_final_edges(
        [{"pts_yx": poly_map[int(e["branch_id"])]["pts_int_yx"]} for e in surv_edges], h, w
    )
    xor_px = int(np.sum(re_mask ^ tree_mask))
    _, n_cc_mask = label(tree_mask, structure=np.ones((3, 3), dtype=np.uint8))
    off_max = float(np.max(display_1px[~tree_mask])) if np.any(~tree_mask) else 0.0
    off_nz = int(np.sum(display_1px[~tree_mask] > 0.0))

    # 5. Also verify node table contains NO orphan nodes
    used_nodes = set()
    for e in surv_edges:
        used_nodes.add(int(e["from_node_id"]))
        used_nodes.add(int(e["to_node_id"]))
    orphan_nodes = sorted(set(node_map.keys()) - used_nodes)

    report = {
        "n_nodes_V": int(n_v),
        "n_edges_E": int(n_e),
        "n_logical_cc": int(n_log_cc),
        "n_cycles": int(n_cycles),
        "is_logical_tree": is_tree,
        "parent_branch_id_mismatches": parent_mismatch,
        "untraceable_edges": untraceable,
        "orphan_nodes": orphan_nodes,
        "internal_8conn_gaps": internal_gaps,
        "endpoint_misses": endpoint_misses,
        "max_endpoint_dist_mask": max([max(m["from_dist_mask"], m["to_dist_mask"]) for m in endpoint_misses], default=0.0),
        "n_visual_cc_8": int(n_cc_mask),
        "rerasterize_xor_px": xor_px,
        "off_tree_max_conf": off_max,
        "off_tree_nonzero_count": off_nz,
        "n_tree_pixels": int(np.sum(tree_mask)),
        "all_passed": bool(
            is_tree
            and not parent_mismatch
            and not untraceable
            and not orphan_nodes
            and not internal_gaps
            and not endpoint_misses
            and n_cc_mask == 1
            and xor_px == 0
            and off_max == 0.0
            and off_nz == 0
        ),
    }
    return report
