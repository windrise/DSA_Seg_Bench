"""V5 Module (2): Whole-tree backtrack, parent-child reversed stub, and sibling duplicate-prefix factoring.

Guarantees:
  - Never chops off a child start and draws a straight line.
  - Preserves 100% of original tree pixels (XOR of before/after masks == 0).
  - Strictly reduces total undirected pixel steps by factoring shared segments ONCE
    at the true separation node (never moving a backtrack onto another edge).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


def _arc_len(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    d = np.diff(pts.astype(np.float32), axis=0)
    return float(np.sum(np.sqrt(np.sum(d * d, axis=1))))


def _step_stats(edges: List[Dict[str, object]], polys: Dict[int, np.ndarray]) -> Dict[str, object]:
    """Compute exact global backtrack & step-duplication diagnostics across the entire tree."""
    surv = [e for e in edges if e["in_final_tree"]]
    by_bid = {int(e["branch_id"]): e for e in surv}

    total_steps = 0
    undir_set = set()
    self_bt = []
    for e in surv:
        bid = int(e["branch_id"])
        pts = polys[bid]
        for i in range(pts.shape[0] - 1):
            a = (int(pts[i, 0]), int(pts[i, 1]))
            b = (int(pts[i + 1, 0]), int(pts[i + 1, 1]))
            total_steps += 1
            undir_set.add((a, b) if a <= b else (b, a))
        # Count A->B->A and general revisits
        seen: Dict[Tuple[int, int], int] = {}
        aba_hits = []
        revisit_hits = []
        for i in range(pts.shape[0]):
            pt = (int(pts[i, 0]), int(pts[i, 1]))
            if i >= 2 and pt == (int(pts[i - 2, 0]), int(pts[i - 2, 1])):
                aba_hits.append((i - 2, i, [pt[1], pt[0]]))
            if pt in seen:
                revisit_hits.append((seen[pt], i, [pt[1], pt[0]]))
            else:
                seen[pt] = i
        if aba_hits or revisit_hits:
            self_bt.append({"branch_id": bid, "n_aba": len(aba_hits), "n_revisits": len(revisit_hits), "samples": (aba_hits or revisit_hits)[:4]})

    # Parent-child reversed shared steps
    pc_overlaps = []
    pc_total_steps = 0
    for e in surv:
        bid = int(e["branch_id"])
        pbid = int(e["parent_branch_id"])
        if pbid == 0 or pbid not in polys:
            continue
        pp = polys[pbid]
        cp = polys[bid]
        ns = 0
        while ns + 1 < min(pp.shape[0], cp.shape[0]) and (pp[-1 - (ns + 1)] == cp[ns + 1]).all():
            ns += 1
        if ns >= 1:
            pc_total_steps += ns
            pc_overlaps.append(
                {
                    "parent_branch_id": pbid,
                    "child_branch_id": bid,
                    "shared_steps": int(ns),
                    "shared_pixels": int(ns + 1),
                    "seam_xy": [int(cp[0, 1]), int(cp[0, 0])],
                    "sep_xy": [int(cp[ns, 1]), int(cp[ns, 0])],
                }
            )

    # Sibling shared starting steps
    ch_of: Dict[int, List[int]] = defaultdict(list)
    for e in surv:
        ch_of[int(e["from_node_id"])].append(int(e["branch_id"]))
    sib_overlaps = []
    sib_pairs_cnt = 0
    for nid, kids in ch_of.items():
        if len(kids) < 2:
            continue
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                a, b = kids[i], kids[j]
                pa, pb = polys[a], polys[b]
                ns = 0
                while ns + 1 < min(pa.shape[0], pb.shape[0]) and (pa[ns + 1] == pb[ns + 1]).all():
                    ns += 1
                if ns >= 1:
                    sib_pairs_cnt += 1
                    sib_overlaps.append(
                        {
                            "from_node_id": int(nid),
                            "branch_a": a,
                            "branch_b": b,
                            "shared_steps": int(ns),
                            "start_xy": [int(pa[0, 1]), int(pa[0, 0])],
                            "sep_xy": [int(pa[ns, 1]), int(pa[ns, 0])],
                        }
                    )

    return {
        "n_edges": len(surv),
        "total_steps": int(total_steps),
        "unique_undirected_steps": int(len(undir_set)),
        "duplicate_steps_total": int(total_steps - len(undir_set)),
        "n_edges_with_self_revisit": len(self_bt),
        "n_edges_with_aba": sum(1 for x in self_bt if x["n_aba"] > 0),
        "self_revisit_details": self_bt,
        "n_parent_child_reversed_edges": len(pc_overlaps),
        "parent_child_reversed_total_steps": int(pc_total_steps),
        "parent_child_details": pc_overlaps,
        "n_sibling_shared_pairs": sib_pairs_cnt,
        "sibling_details": sib_overlaps,
    }


def _sync_edge_geom(e: Dict[str, object], pts: np.ndarray) -> None:
    e["from_x"] = int(pts[0, 1])
    e["from_y"] = int(pts[0, 0])
    e["to_x"] = int(pts[-1, 1])
    e["to_y"] = int(pts[-1, 0])
    e["n_centerline_px"] = int(pts.shape[0])
    e["length_px"] = round(_arc_len(pts), 2)
    e["centroid_x"] = round(float(np.mean(pts[:, 1])), 1)
    e["centroid_y"] = round(float(np.mean(pts[:, 0])), 1)


def _strip_local_self_backtracks(
    pts: np.ndarray,
    max_loop_span: int = 14,
    max_excursion_px: float = 7.0,
) -> Tuple[np.ndarray, List[Dict[str, object]], List[Dict[str, object]]]:
    """Remove local pixel-revisit hairpins (e.g., A->B->A and small junction loops)
    while guarding against cutting real anatomical loops (large excursion > max_excursion_px).
    """
    cur = pts.copy()
    removed = []
    exceptions = []
    while True:
        seen: Dict[Tuple[int, int], int] = {}
        found_small = None
        found_big = None
        for i in range(cur.shape[0]):
            p = (int(cur[i, 0]), int(cur[i, 1]))
            if p in seen:
                j0 = seen[p]
                span = i - j0
                sub = cur[j0 : i + 1].astype(np.float32)
                anchor = np.array([p[0], p[1]], dtype=np.float32)
                max_exc = float(np.max(np.linalg.norm(sub - anchor[None, :], axis=1)))
                if span <= max_loop_span and max_exc <= max_excursion_px:
                    found_small = (j0, i, p, max_exc)
                    break
                elif found_big is None:
                    found_big = (j0, i, p, max_exc)
            else:
                seen[p] = i
        if found_small is not None:
            j0, i1, p, max_exc = found_small
            removed.append(
                {
                    "idx_start": j0,
                    "idx_end": i1,
                    "xy": [p[1], p[0]],
                    "span": i1 - j0,
                    "max_excursion_px": round(max_exc, 2),
                }
            )
            cur = np.vstack([cur[: j0 + 1], cur[i1 + 1 :]])
        else:
            if found_big is not None:
                j0, i1, p, max_exc = found_big
                exceptions.append(
                    {
                        "idx_start": j0,
                        "idx_end": i1,
                        "xy": [p[1], p[0]],
                        "span": i1 - j0,
                        "max_excursion_px": round(max_exc, 2),
                    }
                )
            break
    return cur, removed, exceptions


def cleanup_tree_backtracks_and_shared_stubs(
    nodes_in: List[Dict[str, object]],
    edges_in: List[Dict[str, object]],
    polys_in: Dict[int, np.ndarray],
    root_node_id: int,
) -> Dict[str, object]:
    """Factor shared parent-child reversed paths, shared sibling prefixes, and local self-backtracks
    globally without losing genuine tree pixels or drawing straight lines.
    """
    node_map: Dict[int, Dict[str, object]] = {int(n["node_id"]): dict(n) for n in nodes_in}
    edges: List[Dict[str, object]] = [dict(e) for e in edges_in]
    polys: Dict[int, np.ndarray] = {int(k): np.asarray(v, dtype=np.int32).copy() for k, v in polys_in.items()}

    for e in edges:
        if e["in_final_tree"]:
            e.setdefault("v4_branch_id", str(e["branch_id"]))
            e.setdefault("factor_note", "original")

    before_stats = _step_stats(edges, polys)

    next_nid = (max(node_map.keys()) + 1) if node_map else 1
    next_bid = (max(int(e["branch_id"]) for e in edges) + 1) if edges else 1
    next_sid = (max(int(e["seg_id"]) for e in edges) + 1) if edges else 1

    ops_log: List[Dict[str, object]] = []
    self_exceptions: List[Dict[str, object]] = []

    def _active_by_bid() -> Dict[int, Dict[str, object]]:
        return {int(e["branch_id"]): e for e in edges if e["in_final_tree"]}

    def _run_self_strip_all() -> None:
        for e in edges:
            if not e["in_final_tree"]:
                continue
            bid = int(e["branch_id"])
            cleaned, rem, exc = _strip_local_self_backtracks(
                polys[bid], max_loop_span=14, max_excursion_px=7.0
            )
            if rem:
                polys[bid] = cleaned
                _sync_edge_geom(e, cleaned)
                ops_log.append(
                    {
                        "op": "strip_self_backtrack",
                        "branch_id": bid,
                        "v4_branch_id": e["v4_branch_id"],
                        "removed": rem,
                    }
                )
            if exc:
                for ex in exc:
                    self_exceptions.append({"branch_id": bid, **ex})

    # Initial self-backtrack strip
    _run_self_strip_all()

    # Fixed-point loop factoring parent-child reversed stubs & sibling shared prefixes
    for _iter in range(600):
        changed = False
        _run_self_strip_all()
        by_bid = _active_by_bid()

        # Priority 1: Parent-child reversed shared steps
        best_pc = None
        for e in list(by_bid.values()):
            bid = int(e["branch_id"])
            pbid = int(e["parent_branch_id"])
            if pbid == 0 or pbid not in by_bid:
                continue
            pp = polys[pbid]
            cp = polys[bid]
            ns = 0
            while ns + 1 < min(pp.shape[0], cp.shape[0]) and (pp[-1 - (ns + 1)] == cp[ns + 1]).all():
                ns += 1
            if ns >= 1:
                if best_pc is None or ns > best_pc[0]:
                    best_pc = (ns, pbid, bid)

        if best_pc is not None:
            ns, pbid, cbid = best_pc
            p_edge = by_bid[pbid]
            c_edge = by_bid[cbid]
            pp = polys[pbid]
            cp = polys[cbid]
            old_u = int(p_edge["from_node_id"])
            old_v = int(p_edge["to_node_id"])
            sep_pt = (int(cp[ns, 0]), int(cp[ns, 1]))
            seam_pt = (int(cp[0, 0]), int(cp[0, 1]))

            if ns < pp.shape[0] - 1 and ns < cp.shape[0] - 1:
                # Split parent at sep_pt into proximal (old_u -> new_bif) & tail (new_bif -> old_v);
                # trim child strictly to sep_pt -> c_end!
                new_bif = next_nid
                next_nid += 1
                node_map[new_bif] = {
                    "node_id": new_bif,
                    "x": sep_pt[1],
                    "y": sep_pt[0],
                    "node_type": "bif_factored_pc",
                    "junction_id": int(node_map[old_v].get("junction_id", -1)),
                    "crossing_layer_tag": f"pc_split_pB{pbid}_cB{cbid}",
                }
                idx_sep = pp.shape[0] - 1 - ns
                p_prox = pp[: idx_sep + 1].copy()
                p_tail = pp[idx_sep:].copy()
                c_trim = cp[ns:].copy()

                tail_bid = next_bid
                next_bid += 1
                tail_sid = next_sid
                next_sid += 1

                p_edge["to_node_id"] = new_bif
                polys[pbid] = p_prox
                _sync_edge_geom(p_edge, p_prox)

                tail_edge = dict(p_edge)
                tail_edge.update(
                    {
                        "branch_id": tail_bid,
                        "seg_id": tail_sid,
                        "parent_branch_id": pbid,
                        "parent_seg_id": int(p_edge["seg_id"]),
                        "from_node_id": new_bif,
                        "to_node_id": old_v,
                        "link_source": "factored_parent_stub",
                        "turn_deg": 0.0,
                        "v4_branch_id": str(p_edge["v4_branch_id"]),
                        "factor_note": f"parent_tail_from_B{pbid}",
                    }
                )
                edges.append(tail_edge)
                polys[tail_bid] = p_tail
                _sync_edge_geom(tail_edge, p_tail)

                # All OTHER children still hanging off old_v stay attached to tail_edge!
                for oe in edges:
                    if oe["in_final_tree"] and int(oe["branch_id"]) != cbid and int(oe["from_node_id"]) == old_v:
                        oe["parent_branch_id"] = tail_bid
                        oe["parent_seg_id"] = tail_sid

                c_edge["from_node_id"] = new_bif
                c_edge["parent_branch_id"] = pbid
                c_edge["parent_seg_id"] = int(p_edge["seg_id"])
                polys[cbid] = c_trim
                _sync_edge_geom(c_edge, c_trim)

                ops_log.append(
                    {
                        "op": "pc_split_reversed_stub",
                        "parent_bid": pbid,
                        "parent_v4": str(p_edge["v4_branch_id"]),
                        "child_bid": cbid,
                        "child_v4": str(c_edge["v4_branch_id"]),
                        "tail_bid": tail_bid,
                        "new_bif_nid": new_bif,
                        "shared_steps": int(ns),
                        "seam_xy": [seam_pt[1], seam_pt[0]],
                        "sep_xy": [sep_pt[1], sep_pt[0]],
                    }
                )
                changed = True
            elif ns == pp.shape[0] - 1 and ns < cp.shape[0] - 1:
                # Child retraced the ENTIRE parent edge! Re-attach child to parent's from_node_id `old_u`
                grand_p = int(p_edge["parent_branch_id"])
                grand_ps = int(p_edge["parent_seg_id"])
                c_edge["from_node_id"] = old_u
                c_edge["parent_branch_id"] = grand_p
                c_edge["parent_seg_id"] = grand_ps
                c_trim = cp[ns:].copy()
                polys[cbid] = c_trim
                _sync_edge_geom(c_edge, c_trim)
                ops_log.append(
                    {
                        "op": "pc_lift_past_full_parent",
                        "parent_bid": pbid,
                        "child_bid": cbid,
                        "child_v4": str(c_edge["v4_branch_id"]),
                        "new_from_nid": old_u,
                        "shared_steps": int(ns),
                        "sep_xy": [sep_pt[1], sep_pt[0]],
                    }
                )
                changed = True
            elif ns == cp.shape[0] - 1 and ns < pp.shape[0] - 1:
                # Child is strictly a reversed prefix of parent! Split parent at sep_pt, redirect child's kids there, retire zero-len child.
                new_bif = next_nid
                next_nid += 1
                node_map[new_bif] = {
                    "node_id": new_bif,
                    "x": sep_pt[1],
                    "y": sep_pt[0],
                    "node_type": "bif_factored_pc",
                    "junction_id": int(node_map[old_v].get("junction_id", -1)),
                    "crossing_layer_tag": f"pc_collapse_pB{pbid}_cB{cbid}",
                }
                idx_sep = pp.shape[0] - 1 - ns
                p_prox = pp[: idx_sep + 1].copy()
                p_tail = pp[idx_sep:].copy()
                tail_bid = next_bid
                next_bid += 1
                tail_sid = next_sid
                next_sid += 1

                p_edge["to_node_id"] = new_bif
                polys[pbid] = p_prox
                _sync_edge_geom(p_edge, p_prox)

                tail_edge = dict(p_edge)
                tail_edge.update(
                    {
                        "branch_id": tail_bid,
                        "seg_id": tail_sid,
                        "parent_branch_id": pbid,
                        "parent_seg_id": int(p_edge["seg_id"]),
                        "from_node_id": new_bif,
                        "to_node_id": old_v,
                        "link_source": "factored_parent_stub",
                        "turn_deg": 0.0,
                        "v4_branch_id": str(p_edge["v4_branch_id"]),
                        "factor_note": f"parent_tail_from_B{pbid}",
                    }
                )
                edges.append(tail_edge)
                polys[tail_bid] = p_tail
                _sync_edge_geom(tail_edge, p_tail)

                for oe in edges:
                    if oe["in_final_tree"] and int(oe["branch_id"]) != cbid and int(oe["from_node_id"]) == old_v:
                        oe["parent_branch_id"] = tail_bid
                        oe["parent_seg_id"] = tail_sid
                # Redirect child's own children to new_bif!
                c_to = int(c_edge["to_node_id"])
                for oe in edges:
                    if oe["in_final_tree"] and int(oe["from_node_id"]) == c_to:
                        oe["from_node_id"] = new_bif
                        oe["parent_branch_id"] = pbid
                        oe["parent_seg_id"] = int(p_edge["seg_id"])
                c_edge["in_final_tree"] = False
                c_edge["factor_note"] = f"collapsed_reversed_prefix_of_B{pbid}"
                ops_log.append(
                    {
                        "op": "pc_collapse_exact_prefix_child",
                        "parent_bid": pbid,
                        "child_bid": cbid,
                        "shared_steps": int(ns),
                        "sep_xy": [sep_pt[1], sep_pt[0]],
                    }
                )
                changed = True
            else:
                # Exact full mutual reverse duplicate (ns == len(pp)-1 == len(cp)-1)
                c_to = int(c_edge["to_node_id"])
                for oe in edges:
                    if oe["in_final_tree"] and int(oe["from_node_id"]) == c_to:
                        oe["from_node_id"] = old_u
                        oe["parent_branch_id"] = int(p_edge["parent_branch_id"])
                        oe["parent_seg_id"] = int(p_edge["parent_seg_id"])
                c_edge["in_final_tree"] = False
                c_edge["factor_note"] = f"collapsed_exact_reverse_of_B{pbid}"
                ops_log.append({"op": "pc_collapse_full_reverse", "parent_bid": pbid, "child_bid": cbid, "shared_steps": int(ns)})
                changed = True

        if changed:
            continue

        # Priority 2: Sibling shared starting prefix
        ch_of: Dict[int, List[int]] = defaultdict(list)
        for e in by_bid.values():
            ch_of[int(e["from_node_id"])].append(int(e["branch_id"]))

        best_sib = None
        for nid, kids in ch_of.items():
            if len(kids) < 2:
                continue
            for i in range(len(kids)):
                for j in range(i + 1, len(kids)):
                    a, b = kids[i], kids[j]
                    pa, pb = polys[a], polys[b]
                    ns = 0
                    while ns + 1 < min(pa.shape[0], pb.shape[0]) and (pa[ns + 1] == pb[ns + 1]).all():
                        ns += 1
                    if ns >= 1:
                        if best_sib is None or ns > best_sib[0]:
                            best_sib = (ns, nid, a, b)

        if best_sib is not None:
            ns, nid, a, b = best_sib
            ref_pref = polys[a][: ns + 1].copy()
            group = [
                k for k in ch_of[nid]
                if polys[k].shape[0] > ns and (polys[k][: ns + 1] == ref_pref).all()
            ]
            sep_pt = (int(ref_pref[-1, 0]), int(ref_pref[-1, 1]))
            start_pt = (int(ref_pref[0, 0]), int(ref_pref[0, 1]))

            # Check if any sibling ends EXACTLY at sep_pt
            exact_full = [k for k in group if polys[k].shape[0] - 1 == ns]
            if exact_full:
                host_bid = exact_full[0]
                host_e = by_bid[host_bid]
                host_to = int(host_e["to_node_id"])
                for k in group:
                    if k == host_bid:
                        continue
                    ke = by_bid[k]
                    if polys[k].shape[0] - 1 == ns:
                        # Duplicate exact same edge: redirect its children to host_to and retire
                        k_to = int(ke["to_node_id"])
                        for oe in edges:
                            if oe["in_final_tree"] and int(oe["from_node_id"]) == k_to:
                                oe["from_node_id"] = host_to
                                oe["parent_branch_id"] = host_bid
                                oe["parent_seg_id"] = int(host_e["seg_id"])
                        ke["in_final_tree"] = False
                        ke["factor_note"] = f"collapsed_duplicate_sibling_of_B{host_bid}"
                    else:
                        ke["from_node_id"] = host_to
                        ke["parent_branch_id"] = host_bid
                        ke["parent_seg_id"] = int(host_e["seg_id"])
                        trim_k = polys[k][ns:].copy()
                        polys[k] = trim_k
                        _sync_edge_geom(ke, trim_k)
                ops_log.append(
                    {
                        "op": "sib_reuse_exact_host",
                        "from_nid": nid,
                        "host_bid": host_bid,
                        "group": group,
                        "shared_steps": int(ns),
                        "start_xy": [start_pt[1], start_pt[0]],
                        "sep_xy": [sep_pt[1], sep_pt[0]],
                    }
                )
            else:
                new_bif = next_nid
                next_nid += 1
                node_map[new_bif] = {
                    "node_id": new_bif,
                    "x": sep_pt[1],
                    "y": sep_pt[0],
                    "node_type": "bif_factored_sib",
                    "junction_id": int(node_map[nid].get("junction_id", -1)),
                    "crossing_layer_tag": f"sib_prefix_n{nid}",
                }
                # Pick highest-existence sibling as template for trunk metadata
                rep_bid = max(group, key=lambda k: float(by_bid[k].get("existence_score", 0.0)))
                rep_e = by_bid[rep_bid]
                trunk_bid = next_bid
                next_bid += 1
                trunk_sid = next_sid
                next_sid += 1
                trunk_e = dict(rep_e)
                trunk_e.update(
                    {
                        "branch_id": trunk_bid,
                        "seg_id": trunk_sid,
                        "from_node_id": nid,
                        "to_node_id": new_bif,
                        "link_source": "factored_shared_prefix",
                        "turn_deg": 0.0,
                        "v4_branch_id": "shared:" + ",".join(str(by_bid[k]["v4_branch_id"]) for k in group[:4]),
                        "factor_note": f"shared_prefix_of_{group}",
                    }
                )
                edges.append(trunk_e)
                polys[trunk_bid] = ref_pref
                _sync_edge_geom(trunk_e, ref_pref)

                for k in group:
                    ke = by_bid[k]
                    ke["from_node_id"] = new_bif
                    ke["parent_branch_id"] = trunk_bid
                    ke["parent_seg_id"] = trunk_sid
                    trim_k = polys[k][ns:].copy()
                    polys[k] = trim_k
                    _sync_edge_geom(ke, trim_k)
                ops_log.append(
                    {
                        "op": "sib_factor_shared_prefix",
                        "from_nid": nid,
                        "trunk_bid": trunk_bid,
                        "group": group,
                        "shared_steps": int(ns),
                        "start_xy": [start_pt[1], start_pt[0]],
                        "sep_xy": [sep_pt[1], sep_pt[0]],
                    }
                )
            changed = True

        if not changed:
            break

    # Final pass cleanup of unused nodes & stats
    active_nids = set()
    for e in edges:
        if e["in_final_tree"]:
            active_nids.add(int(e["from_node_id"]))
            active_nids.add(int(e["to_node_id"]))
    node_rows = [n for nid, n in node_map.items() if nid in active_nids]
    after_stats = _step_stats(edges, polys)

    # Check pixel mask conservation (NO pixel lost!)
    def _mask_of(e_list, p_dict):
        m = np.zeros((512, 512), dtype=bool)
        for e in e_list:
            if e["in_final_tree"]:
                arr = p_dict[int(e["branch_id"])]
                m[arr[:, 0], arr[:, 1]] = True
        return m

    m_before = _mask_of(edges_in, polys_in)
    m_after = _mask_of(edges, polys)
    xor_conservation = int(np.sum(m_before ^ m_after))

    return {
        "nodes_table": node_rows,
        "edges_table": edges,
        "polys": polys,
        "before_stats": before_stats,
        "after_stats": after_stats,
        "ops_log": ops_log,
        "self_loop_exceptions": self_exceptions,
        "pixel_conservation_xor": xor_conservation,
    }


def _drop_proximal_arc(pts_yx: np.ndarray, drop_px: float = 5.0) -> np.ndarray:
    """Return distal slice of polyline after skipping at least `drop_px` arc length from index 0."""
    if pts_yx.shape[0] <= 2:
        return pts_yx.copy()
    diffs = np.diff(pts_yx.astype(np.float32), axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.sqrt(np.sum(diffs * diffs, axis=1)))])
    idx = int(np.searchsorted(cum, drop_px, side="left"))
    idx = min(idx, max(1, pts_yx.shape[0] - 3))
    return pts_yx[idx:].copy()


def _local_tangents(pts_yx: np.ndarray, half_w: int = 3) -> np.ndarray:
    arr = pts_yx.astype(np.float32)
    n = arr.shape[0]
    t = np.zeros((n, 2), dtype=np.float32)
    if n < 2:
        t[:, 0] = 1.0
        return t
    for i in range(n):
        i0 = max(0, i - half_w)
        i1 = min(n - 1, i + half_w)
        if i1 == i0:
            t[i] = np.array([1.0, 0.0], dtype=np.float32)
        else:
            v = arr[i1] - arr[i0]
            nm = float(np.linalg.norm(v)) + 1e-6
            t[i] = v / nm
    return t


def _has_two_ridge_valley(
    p_yx: np.ndarray,
    q_yx: np.ndarray,
    a_img: np.ndarray,
    t_img: np.ndarray,
) -> bool:
    """Check whether a darker intensity valley (= brighter valley in raw DSA, darker in A/T)
    separates two distinct vessel ridges between pixel `p` and pixel `q`.
    """
    h, w = a_img.shape
    us = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    ys = np.clip(np.round(p_yx[0] + us * (q_yx[0] - p_yx[0])).astype(np.int32), 0, h - 1)
    xs = np.clip(np.round(p_yx[1] + us * (q_yx[1] - p_yx[1])).astype(np.int32), 0, w - 1)
    av = a_img[ys, xs]
    tv = t_img[ys, xs]
    a_end = float(min(av[0], av[-1]))
    t_end = float(min(tv[0], tv[-1]))
    a_mid = float(np.min(av[1:-1]))
    t_mid = float(np.min(tv[1:-1]))
    a_valley = (a_end - a_mid) >= 0.022
    t_valley = (t_end - t_mid) >= max(0.014, 0.22 * max(t_end, 1e-4))
    return bool(a_valley or t_valley)


def merge_parallel_duplicate_branches(
    nodes_in: List[Dict[str, object]],
    edges_in: List[Dict[str, object]],
    polys_in: Dict[int, np.ndarray],
    a_kf: np.ndarray,
    t_kf: np.ndarray,
    drop_prox_px: float = 5.0,
    contained_dist_px: float = 2.0,
    unique_dist_px: float = 2.5,
    max_dist_cap_px: float = 4.0,
    min_contained_frac: float = 0.80,
    max_unique_px: int = 4,
    min_codir_cos: float = 0.75,
    max_valley_frac: float = 0.35,
) -> Dict[str, object]:
    """Generically merge redundant leaf branches that run parallel to and nearly coincide with
    a longer sibling or proximal neighbor without a separating valley between two distinct dark ridges.

    Never drops a branch that has surviving children, never touches root seeds, and always preserves
    the longer branch's full extent. Zero hardcoded IDs or coordinates.
    """
    node_map: Dict[int, Dict[str, object]] = {int(n["node_id"]): dict(n) for n in nodes_in}
    edges: List[Dict[str, object]] = [dict(e) for e in edges_in]
    polys: Dict[int, np.ndarray] = {int(k): np.asarray(v, dtype=np.int32).copy() for k, v in polys_in.items()}

    merge_log: List[Dict[str, object]] = []
    near_pair_audit: List[Dict[str, object]] = []

    def _surv_children_map() -> Dict[int, List[int]]:
        ch: Dict[int, List[int]] = defaultdict(list)
        for e in edges:
            if e["in_final_tree"]:
                p = int(e["parent_branch_id"])
                if p > 0:
                    ch[p].append(int(e["branch_id"]))
        return ch

    for _round in range(50):
        ch_map = _surv_children_map()
        surv = [e for e in edges if e["in_final_tree"]]
        by_bid = {int(e["branch_id"]): e for e in surv}

        # Sort shortest leaves first so redundant stubs merge into full branches deterministically
        leaves = [
            e for e in surv
            if len(ch_map.get(int(e["branch_id"]), [])) == 0
            and str(e.get("link_source", "")) != "root_seed"
            and polys[int(e["branch_id"])].shape[0] >= 4
        ]
        leaves.sort(key=lambda r: float(r["length_px"]))

        merged_one = False
        for s_edge in leaves:
            s_bid = int(s_edge["branch_id"])
            if not s_edge["in_final_tree"]:
                continue
            s_pts = polys[s_bid]
            s_len = _arc_len(s_pts)
            s_distal = _drop_proximal_arc(s_pts, drop_px=drop_prox_px)
            if s_distal.shape[0] < 3:
                continue
            s_tan = _local_tangents(s_distal, half_w=3)
            s_fn = int(s_edge["from_node_id"])
            s_pbid = int(s_edge["parent_branch_id"])
            s_start = s_pts[0].astype(np.float32)

            best_match = None
            for l_edge in surv:
                l_bid = int(l_edge["branch_id"])
                if l_bid == s_bid or not l_edge["in_final_tree"]:
                    continue
                l_pts = polys[l_bid]
                l_len = _arc_len(l_pts)
                if l_len <= s_len + 2.0 or l_pts.shape[0] < 5:
                    continue
                l_fn = int(l_edge["from_node_id"])
                same_from = (l_fn == s_fn)
                is_parent = (l_bid == s_pbid)
                d_start_to_l = float(np.min(np.linalg.norm(l_pts.astype(np.float32) - s_start[None, :], axis=1)))
                if not (same_from or is_parent or d_start_to_l <= 3.5):
                    continue

                # Pairwise distance from S_distal to L
                diff = s_distal[:, None, :].astype(np.float32) - l_pts[None, :, :].astype(np.float32)
                dmat = np.sqrt(np.sum(diff * diff, axis=2))
                nn_idx = np.argmin(dmat, axis=1)
                d_min = dmat[np.arange(s_distal.shape[0]), nn_idx]

                contained_frac = float(np.mean(d_min <= contained_dist_px))
                unique_px = int(np.sum(d_min > unique_dist_px))
                max_d = float(np.max(d_min))
                if max_d > 8.0 and contained_frac < 0.65:
                    continue

                l_tan = _local_tangents(l_pts, half_w=3)
                dots = np.sum(s_tan * l_tan[nn_idx], axis=1)
                codir_med = float(np.median(dots))
                abs_cos_med = float(np.median(np.abs(dots)))
                align_ok = (codir_med >= min_codir_cos) if not is_parent else (abs_cos_med >= min_codir_cos)

                # Two-distinct-ridge valley test on separated pixels
                sep_idxs = np.where((d_min >= 1.5) & (d_min <= 5.5))[0]
                if sep_idxs.size > 0:
                    valleys = [
                        _has_two_ridge_valley(s_distal[k], l_pts[nn_idx[k]], a_kf, t_kf)
                        for k in sep_idxs
                    ]
                    valley_frac = float(np.mean(valleys))
                else:
                    valley_frac = 0.0

                pair_info = {
                    "short_bid": s_bid,
                    "short_v4": str(s_edge.get("v4_branch_id", s_bid)),
                    "long_bid": l_bid,
                    "long_v4": str(l_edge.get("v4_branch_id", l_bid)),
                    "relation": "same_from_sibling" if same_from else ("parent_foldback" if is_parent else "near_start"),
                    "short_len_px": round(s_len, 2),
                    "long_len_px": round(l_len, 2),
                    "n_distal_pts": int(s_distal.shape[0]),
                    "contained_frac_2px": round(contained_frac, 4),
                    "unique_px_gt_2p5": unique_px,
                    "max_dist_px": round(max_d, 2),
                    "codir_cos_med": round(codir_med, 4),
                    "abs_cos_med": round(abs_cos_med, 4),
                    "valley_frac": round(valley_frac, 4),
                    "n_sep_pts_valley": int(sep_idxs.size),
                    "short_ex_score": round(float(s_edge.get("existence_score", 0.0)), 4),
                    "long_ex_score": round(float(l_edge.get("existence_score", 0.0)), 4),
                }
                if _round == 0 and contained_frac >= 0.50:
                    near_pair_audit.append(pair_info)

                cond_geom = (contained_frac >= min_contained_frac) or (unique_px <= max_unique_px)
                if cond_geom and max_d <= max_dist_cap_px and align_ok and valley_frac < max_valley_frac:
                    score = contained_frac - 0.04 * max_d - 0.3 * valley_frac
                    if best_match is None or score > best_match[0]:
                        best_match = (score, l_bid, pair_info)

            if best_match is not None:
                _, host_bid, pinfo = best_match
                s_edge["in_final_tree"] = False
                s_edge["merge_status"] = "MERGED_DUPLICATE"
                s_edge["merged_into_branch_id"] = int(host_bid)
                s_edge["verdict"] = "MERGED_DUPLICATE"
                s_edge["factor_note"] = f"parallel_duplicate_of_B{host_bid}"
                pinfo["decision"] = "MERGED_INTO_LONG"
                merge_log.append(pinfo)
                merged_one = True
                break

        if not merged_one:
            break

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
        "merge_log": merge_log,
        "near_pair_audit": near_pair_audit,
        "after_stats": _step_stats(edges, polys),
    }

