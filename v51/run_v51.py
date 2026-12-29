"""CLI runner for V5 coronary DSA centerline tree optimization on fixed frame 52.

Reads V4 (`outputs_v4/`) strictly read-only — NEVER modifies baseline, V3, or V4.
Writes all V5 results to a staging directory before publication.

Independent regression targets (T019/T153/T169, 11 V3 endpoints, top-left audit IDs)
are ONLY referenced in the read-only audit section below — NEVER passed into any
algorithm module.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from pipeline import load_dsa_sequence
from v51.review51 import factor_support,run_checks
from pathlib import Path
import tempfile
from v3.fusion import compute_quality_gated_fusion, preprocess_sequence_v3
from v3.root_catheter import build_mc_time_series, detect_catheter_and_root_candidates
from v4.export_verify import rasterize_from_final_edges, verify_single_source_tree
from v51.artifact_triage import triage_artifacts_globally
from v51.backtrack_cleanup import (
    _step_stats,
    cleanup_tree_backtracks_and_shared_stubs,
    merge_parallel_duplicate_branches,
)
from v51.reparent_v5 import reevaluate_ambiguous_parents
from v51.visualize_v5 import (
    generate_interactive_viewer_v5,
    generate_v5_audit_rois_figure,
    generate_v5_overview_figure,
)

from project_config import INPUT as INPUT_ZIP
OUT_V4 = str(PROJECT_ROOT / 'outputs_v4')
ROOT=Path(__file__).resolve().parents[1]
OUT_V5=None
T_STAR = 52

# READ-ONLY independent regression references (NEVER passed into any algorithm function!)
from project_config import require_field
AUDIT_REFS_XY = require_field('anchors')
from project_config import require_field
AUDIT_11_ENDPOINTS_V3 = require_field('tips')
AUDIT_WATCH_V4_IDS = ("3", "92", "94", "98", "97", "107", "108", "112", "128", "129")


def _load_v4_inputs(out_v4: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[int, np.ndarray], int]:
    nodes_in: List[Dict[str, object]] = []
    with open(os.path.join(out_v4, "nodes_table.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            nodes_in.append(
                {
                    "node_id": int(r["node_id"]),
                    "x": int(r["x"]),
                    "y": int(r["y"]),
                    "node_type": str(r["node_type"]),
                    "junction_id": int(r["junction_id"]),
                    "crossing_layer_tag": str(r["crossing_layer_tag"]),
                }
            )
    int_keys = (
        "branch_id", "seg_id", "parent_branch_id", "parent_seg_id",
        "from_node_id", "to_node_id", "from_x", "from_y", "to_x", "to_y",
        "n_centerline_px", "alt_parent_seg_id",
    )
    flt_keys = (
        "length_px", "mean_radius_px", "centroid_x", "centroid_y",
        "raw_existence_score", "existence_score", "existence_score_dsa_only",
        "spatial_bilat_score", "bilat_a_kf_med", "bilat_a_kf_pos",
        "bilat_mc_med", "bilat_mc_pos", "link_score", "centering_score",
        "display_score", "f_geom", "f_bolus", "f_persist_val",
        "f_persist_build", "f_persist", "f_snr", "f_topo", "t_arr", "t_peak",
        "peak_gain", "inflow_ratio_mc", "washout_drop_mc", "tic_corr_parent",
        "catheter_likelihood", "turn_deg", "alt_link_score", "alt_margin",
        "fallback_frac", "mean_n_eff",
    )
    bool_keys = ("ambiguity_flag", "is_residual_graft", "is_catheter", "in_final_tree")
    edges_in: List[Dict[str, object]] = []
    with open(os.path.join(out_v4, "edges_table.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            e: Dict[str, object] = dict(r)
            for k in int_keys:
                e[k] = int(e[k])
            for k in flt_keys:
                e[k] = float(e[k])
            for k in bool_keys:
                e[k] = (str(e[k]) == "True")
            e["v4_branch_id"] = str(e["branch_id"])
            e["v4_parent_branch_id"] = int(e["parent_branch_id"])
            e["v4_link_score"] = float(e["link_score"])
            e["v4_ambiguity_flag"] = bool(e["ambiguity_flag"])
            e["factor_note"] = "original"
            e["merge_status"] = "ACTIVE"
            e["merged_into_branch_id"] = -1
            e["link_status"] = "STABLE_LINK"
            e["reparent_action"] = "UNCHANGED"
            e["alt_parent_branch_id"] = -1
            e["frame_stability"] = 1.0
            e["artifact_score"] = 0.0
            e["artifact_triage"] = "KEEP_CONFIRMED"
            e["existence_status"] = "CONFIRMED_VESSEL"
            e["n_artifact_strong_cues"] = 0
            e["pre_static_score"] = 0.0
            e["cath_double_edge_score"] = 0.0
            e["cath_parallel_frac"] = 0.0
            e["step_weak_bilat_score"] = 0.0
            e["motion_outlier_score"] = 0.0
            e["kinetics_artifact_score"] = 0.0
            e["artifact_reasons"] = "not_evaluated"
            e["subtree_desc_count"] = 0
            e["t_static_ratio"] = 0.0
            e["bilat_a_kf_pos_v5"] = 0.0
            e["bilat_a_kf_med_v5"] = 0.0
            e["bilat_a_pre_med_v5"] = 0.0
            e["bilat_t_res_pos_v5"] = 0.0
            e["bilat_t_res_med_v5"] = 0.0
            e["step_asym_v5"] = 0.0
            e["double_edge_wall_v5"] = 0.0
            edges_in.append(e)

    ep = json.load(open(os.path.join(out_v4, "edge_polylines_v4.json"), encoding="utf-8"))
    polys_in = {int(k): np.asarray([[pt[1], pt[0]] for pt in v], dtype=np.int32) for k, v in ep.items()}
    root_nid = next(int(n["node_id"]) for n in nodes_in if n["node_type"] == "ostium_root")
    return nodes_in, edges_in, polys_in, root_nid


def _write_csv(rows: List[Dict[str, object]], path: str) -> None:
    if not rows:
        return
    # Union of keys in stable order so all V4 + V5 columns persist across active & retired rows
    fieldnames: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _sample_polyline_1px(poly_xy: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    pts: List[Tuple[int, int]] = []
    for (x0, y0), (x1, y1) in zip(poly_xy[:-1], poly_xy[1:]):
        steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0))))
        for k in range(steps):
            u = k / steps
            p = (int(round(x0 + u * (x1 - x0))), int(round(y0 + u * (y1 - y0))))
            if not pts or pts[-1] != p:
                pts.append(p)
    if pts[-1] != poly_xy[-1]:
        pts.append(poly_xy[-1])
    return pts


def _eval_ref_on_mask(
    name: str,
    poly_xy: List[Tuple[int, int]],
    mask: np.ndarray,
    bid_map: np.ndarray,
    edges_list: List[Dict[str, object]],
) -> Dict[str, object]:
    dt = distance_transform_edt(~mask)
    sp = _sample_polyline_1px(poly_xy)
    ds = [float(dt[y, x]) for x, y in sp]
    n = len(sp)
    cov2 = sum(d <= 2.0 for d in ds)
    cov4 = sum(d <= 4.0 for d in ds)
    miss = [d > 4.0 for d in ds]
    longest = cur = 0
    for m in miss:
        cur = cur + 1 if m else 0
        longest = max(longest, cur)

    hits: Dict[int, int] = {}
    for x, y in sp[5:]:
        sub = bid_map[max(0, y - 3) : min(512, y + 4), max(0, x - 3) : min(512, x + 4)]
        nz = sub[sub > 0]
        if nz.size > 0:
            vals, cnts = np.unique(nz, return_counts=True)
            best_b = int(vals[int(np.argmax(cnts))])
            hits[best_b] = hits.get(best_b, 0) + 1
    matched_bid = matched_pbid = -1
    matched_v4 = matched_src = matched_art = matched_link_st = ""
    status = "NOT_FOUND"
    if hits:
        top_b = max(hits.items(), key=lambda kv: kv[1])[0]
        if hits[top_b] >= max(5, int(0.15 * len(sp[5:]))):
            matched_bid = top_b
            row = next((e for e in edges_list if int(e["branch_id"]) == top_b), None)
            if row is not None:
                matched_pbid = int(row["parent_branch_id"])
                matched_v4 = str(row.get("v4_branch_id", top_b))
                matched_src = str(row.get("link_source", ""))
                matched_art = str(row.get("artifact_triage", ""))
                matched_link_st = str(row.get("link_status", ""))
                status = "IN_TREE"

    return {
        "ref_name": name,
        "n_samples_1px": n,
        "cov_2px": cov2,
        "cov_2px_pct": round(100.0 * cov2 / n, 1),
        "cov_4px": cov4,
        "cov_4px_pct": round(100.0 * cov4 / n, 1),
        "out_gt_4px": sum(miss),
        "longest_miss_px": longest,
        "distal_dist_px": round(ds[-1], 2),
        "matched_branch_id": matched_bid,
        "matched_v4_branch_id": matched_v4,
        "parent_branch_id": matched_pbid,
        "link_source": matched_src,
        "artifact_triage": matched_art,
        "link_status": matched_link_st,
        "status": status,
    }


def _build_score_maps(
    surv_edges: List[Dict[str, object]],
    polys: Dict[int, np.ndarray],
    h: int = 512,
    w: int = 512,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, Dict[int, List[float]]]]:
    tree_mask = np.zeros((h, w), dtype=bool)
    ex_map = np.zeros((h, w), dtype=np.float32)
    lk_map = np.zeros((h, w), dtype=np.float32)
    ct_map = np.zeros((h, w), dtype=np.float32)
    dp_map = np.zeros((h, w), dtype=np.float32)
    bid_map = np.zeros((h, w), dtype=np.int32)
    px_arrays: Dict[str, Dict[int, List[float]]] = {"display": {}, "existence": {}, "link": {}, "centering": {}}

    for e in surv_edges:
        bid = int(e["branch_id"])
        pts = polys[bid]
        ex = float(np.clip(e.get("existence_score", 0.0), 0.0, 1.0))
        lk = float(np.clip(e.get("link_score", 0.0), 0.0, 1.0))
        ct = float(np.clip(e.get("centering_score", 0.0), 0.0, 1.0))
        dp = float(np.clip(0.50 * ex + 0.30 * lk + 0.20 * ct, 0.0, 1.0))
        e["display_score"] = round(dp, 4)

        iy = np.clip(pts[:, 0], 0, h - 1)
        ix = np.clip(pts[:, 1], 0, w - 1)
        tree_mask[iy, ix] = True
        ex_map[iy, ix] = np.maximum(ex_map[iy, ix], ex)
        lk_map[iy, ix] = np.maximum(lk_map[iy, ix], lk)
        ct_map[iy, ix] = np.maximum(ct_map[iy, ix], ct)
        dp_map[iy, ix] = np.maximum(dp_map[iy, ix], dp)
        # Prefer longer/higher-existence non-junction overwrite deterministically
        bid_map[iy, ix] = bid

        n = pts.shape[0]
        px_arrays["display"][bid] = [round(dp, 4)] * n
        px_arrays["existence"][bid] = [round(ex, 4)] * n
        px_arrays["link"][bid] = [round(lk, 4)] * n
        px_arrays["centering"][bid] = [round(ct, 4)] * n

    # Strictly enforce off-tree == 0.0
    for mp in (ex_map, lk_map, ct_map, dp_map):
        mp[~tree_mask] = 0.0
    bid_map[~tree_mask] = 0

    return tree_mask, {"display": dp_map, "existence": ex_map, "link": lk_map, "centering": ct_map}, bid_map, px_arrays


def _compute_v4_to_v5_diff(
    v4_edges: List[Dict[str, object]],
    v4_polys: Dict[int, np.ndarray],
    v4_mask: np.ndarray,
    v5_edges: List[Dict[str, object]],
    v5_polys: Dict[int, np.ndarray],
    v5_mask: np.ndarray,
) -> Dict[str, object]:
    """Match all 141 V4 surviving edges and all 5,003 V4 pixels against final V5 tree."""
    dt_v5 = distance_transform_edt(~v5_mask)
    dt_v4 = distance_transform_edt(~v4_mask)
    surv_v4 = [e for e in v4_edges if e["in_final_tree"]]
    surv_v5 = [e for e in v5_edges if e["in_final_tree"]]
    all_v5_by_v4 = {}
    for e in v5_edges:
        tag = str(e.get("v4_branch_id", ""))
        all_v5_by_v4.setdefault(tag, []).append(e)

    # Also match exact V4-to-V5 pixel loss
    v4_ys, v4_xs = np.where(v4_mask)
    lost_gt1_mask = dt_v5[v4_ys, v4_xs] > 1.0
    lost_gt2_mask = dt_v5[v4_ys, v4_xs] > 2.0
    lost_gt1_xy = [[int(x), int(y)] for y, x in zip(v4_ys[lost_gt1_mask], v4_xs[lost_gt1_mask])]
    lost_gt2_xy = [[int(x), int(y)] for y, x in zip(v4_ys[lost_gt2_mask], v4_xs[lost_gt2_mask])]
    v5_ys, v5_xs = np.where(v5_mask)
    new_gt1_cnt = int(np.sum(dt_v4[v5_ys, v5_xs] > 1.0))

    edge_diffs = []
    n_reparented = n_downgraded = n_removed = n_merged = n_split = n_intact = 0
    for ve in surv_v4:
        v4_bid = int(ve["branch_id"])
        v4_pts = v4_polys[v4_bid]
        d_on_v5 = dt_v5[v4_pts[:, 0], v4_pts[:, 1]]
        cov_1px = float(np.mean(d_on_v5 <= 1.0))
        cov_2px = float(np.mean(d_on_v5 <= 2.0))
        lost_pts_xy = [[int(p[1]), int(p[0])] for p, d in zip(v4_pts, d_on_v5) if d > 2.0]

        # Track matching V5 records carrying this v4_branch_id (exact + split tails)
        mapped_rows = all_v5_by_v4.get(str(v4_bid), [])
        active_rows = [r for r in mapped_rows if r["in_final_tree"]]
        merged_rows = [r for r in mapped_rows if r.get("merge_status") == "MERGED_DUPLICATE"]
        removed_rows = [r for r in mapped_rows if r.get("artifact_triage") == "REMOVED_HIGH_CONF_ARTIFACT"]

        # Start/end deviation across mapped active V5 pixels (guards against silent shift!)
        if active_rows:
            all_act_pts = np.vstack([v5_polys[int(r["branch_id"])] for r in active_rows])
            start_dev = float(np.min(np.linalg.norm(all_act_pts.astype(np.float32) - v4_pts[0].astype(np.float32)[None, :], axis=1)))
            end_dev = float(np.min(np.linalg.norm(all_act_pts.astype(np.float32) - v4_pts[-1].astype(np.float32)[None, :], axis=1)))
        else:
            start_dev = float(dt_v5[v4_pts[0, 0], v4_pts[0, 1]])
            end_dev = float(dt_v5[v4_pts[-1, 0], v4_pts[-1, 1]])

        # Categorize change
        status_tags = []
        if not active_rows:
            if merged_rows:
                status_tags.append("MERGED_DUPLICATE")
                n_merged += 1
            elif removed_rows:
                status_tags.append("REMOVED_ARTIFACT")
                n_removed += 1
            else:
                status_tags.append("COLLAPSED_EXACT_DUPLICATE")
        else:
            if len(active_rows) > 1:
                status_tags.append(f"SPLIT_{len(active_rows)}")
                n_split += 1
            if any(str(r.get("reparent_action", "UNCHANGED")).startswith("REPARENTED") for r in active_rows):
                status_tags.append("REPARENTED")
                n_reparented += 1
            if any(r.get("artifact_triage") in ("SUSPECTED_ARTIFACT_FLAGGED", "KEEP_UNCERTAIN_LOW_CONTRAST") for r in active_rows):
                status_tags.append("DOWNGRADED_OR_FLAGGED")
                n_downgraded += 1
            if not status_tags:
                status_tags.append("INTACT")
                n_intact += 1

        edge_diffs.append(
            {
                "v4_branch_id": v4_bid,
                "v4_parent_branch_id": int(ve["parent_branch_id"]),
                "v4_length_px": float(ve["length_px"]),
                "v4_is_residual_graft": bool(ve["is_residual_graft"]),
                "v5_active_branch_ids": [int(r["branch_id"]) for r in active_rows],
                "v5_statuses": status_tags,
                "v5_cov_1px_pct": round(100.0 * cov_1px, 1),
                "v5_cov_2px_pct": round(100.0 * cov_2px, 1),
                "start_dev_px": round(start_dev, 2),
                "end_dev_px": round(end_dev, 2),
                "n_lost_gt_2px": len(lost_pts_xy),
                "lost_gt_2px_sample_xy": lost_pts_xy[:12],
            }
        )

    # Check residual twigs specifically
    res_diffs = [d for d in edge_diffs if d["v4_is_residual_graft"]]
    res_missing = [d for d in res_diffs if not d["v5_active_branch_ids"]]

    return {
        "n_v4_surviving_edges": len(surv_v4),
        "n_v4_tree_pixels": int(v4_mask.sum()),
        "n_v5_surviving_edges": len(surv_v5),
        "n_v5_tree_pixels": int(v5_mask.sum()),
        "v4_px_lost_gt_1px": len(lost_gt1_xy),
        "v4_px_lost_gt_2px": len(lost_gt2_xy),
        "v4_px_lost_gt_1px_xy": lost_gt1_xy[:120],
        "v4_px_lost_gt_2px_xy": lost_gt2_xy,
        "v5_new_px_gt_1px_from_v4": new_gt1_cnt,
        "summary_counts": {
            "intact": n_intact,
            "split_factored": n_split,
            "reparented": n_reparented,
            "downgraded_or_flagged": n_downgraded,
            "merged_duplicate": n_merged,
            "removed_artifact": n_removed,
        },
        "n_v4_residual_twigs": len(res_diffs),
        "v4_residual_twigs_no_active_edge": res_missing,
        "edges": edge_diffs,
    }


def _extract_catheter_polylines_xy(root_data: Dict[str, object]) -> List[List[List[int]]]:
    polys = []
    for item in root_data.get("border_conduits", []):
        pts = item.get("pts_yx")
        if pts is not None and len(pts) >= 2:
            polys.append([[int(p[1]), int(p[0])] for p in pts])
    return polys


def main() -> None:
    os.makedirs(OUT_V5, exist_ok=True)
    t0 = time.perf_counter()

    print("[1/7] Loading V4 outputs (read-only) and frame-52 sequence (frames/*.png only)...")
    v4_nodes, v4_edges, v4_polys, root_nid = _load_v4_inputs(OUT_V4)
    v4_mask = np.array(Image.open(os.path.join(OUT_V4, "centerline_tree_mask_1px.png"))) > 0
    v4_disp = np.load(os.path.join(OUT_V4, "centerline_tree_confidence_1px.npy"))
    v4_bid_map = np.load(os.path.join(OUT_V4, "branch_id_map.npy"))
    v4_surv = [e for e in v4_edges if e["in_final_tree"]]

    frames, _ = load_dsa_sequence(INPUT_ZIP)
    seq_data = preprocess_sequence_v3(frames)
    fusion_52 = compute_quality_gated_fusion(T_STAR, frames, seq_data, build_offsets=(-2, -1, 0, 1, 2), val_offsets=(-4, -3, 3, 4))
    mc_ts_52 = build_mc_time_series(T_STAR, seq_data, build_flows=fusion_52["build_flows"], step_stride=2)
    root_52 = detect_catheter_and_root_candidates(T_STAR, seq_data, fusion_52, mc_ts_52, baseline_ref_xy=(222, 69))

    print("[2/7] Whole-tree backtrack, reversed parent-child stub, and sibling prefix factoring...")
    bt_res = cleanup_tree_backtracks_and_shared_stubs(v4_nodes, v4_edges, v4_polys, root_nid)
    print(
        f"      Before: PC={bt_res['before_stats']['n_parent_child_reversed_edges']} ({bt_res['before_stats']['parent_child_reversed_total_steps']} steps), "
        f"Sib={bt_res['before_stats']['n_sibling_shared_pairs']}, ABA={bt_res['before_stats']['n_edges_with_aba']}, "
        f"Steps={bt_res['before_stats']['total_steps']}/{bt_res['before_stats']['unique_undirected_steps']}"
    )
    print(
        f"      After : PC={bt_res['after_stats']['n_parent_child_reversed_edges']}, "
        f"Sib={bt_res['after_stats']['n_sibling_shared_pairs']}, ABA={bt_res['after_stats']['n_edges_with_aba']}, "
        f"Steps={bt_res['after_stats']['total_steps']}/{bt_res['after_stats']['unique_undirected_steps']}, "
        f"XOR_hairpin={bt_res['pixel_conservation_xor']}"
    )

    print("[3/7] General parallel-duplicate sibling/near-branch merge (two-ridge valley check)...")
    mg_res = merge_parallel_duplicate_branches(
        bt_res["nodes_table"],
        bt_res["edges_table"],
        bt_res["polys"],
        seq_data["A_smooth"][T_STAR],
        seq_data["T_spatial"][T_STAR],
    )
    print(f"      Merged duplicates: {len(mg_res['merge_log'])}, Remaining dup steps: {mg_res['after_stats']['duplicate_steps_total']}")

    print("[4/7] Uniform ambiguous-parent re-evaluation with cross-frame registered stability...")
    support=factor_support(mg_res,v4_edges,OUT_V5)
    rp_res = reevaluate_ambiguous_parents(
        T_STAR,
        mg_res["nodes_table"],
        mg_res["edges_table"],
        mg_res["polys"],
        seq_data,
        fusion_52,
        mc_ts_52,
        root_nid,
    )
    print(f"      Evaluated={rp_res['n_evaluated']}, Swaps={rp_res['n_swaps']}, Uncertain={rp_res['n_uncertain_links']}, Neighbors={rp_res['neighbor_frame_ids']}")

    print("[5/7] Global multi-cue artifact / catheter / sinus-edge triage (decoupled from link status)...")
    tr_res = triage_artifacts_globally(
        T_STAR,
        rp_res["nodes_table"],
        rp_res["edges_table"],
        rp_res["polys"],
        seq_data,
        fusion_52,
        mc_ts_52,
        root_52,
        allow_removals=True,
    )
    print(f"      Triage counts: {tr_res['counts']}, Removed high-conf artifacts: {len(tr_res['removed_artifacts'])}")

    final_nodes = tr_res["nodes_table"]
    final_edges = tr_res["edges_table"]
    final_polys = tr_res["polys"]
    surv_edges = [e for e in final_edges if e["in_final_tree"]]

    # Recompute exact final backtrack/duplicate stats after reparent & triage!
    final_step_stats = _step_stats(final_edges, final_polys)
    # Build pixel-exact duplicate undirected step list for remaining exceptions audit
    from collections import defaultdict
    step_edges = defaultdict(list)
    for e in surv_edges:
        bid = int(e["branch_id"])
        pts = final_polys[bid]
        for i in range(pts.shape[0] - 1):
            a = (int(pts[i, 0]), int(pts[i, 1]))
            b = (int(pts[i + 1, 0]), int(pts[i + 1, 1]))
            key = (a, b) if a <= b else (b, a)
            step_edges[key].append(bid)
    remaining_dup_steps = [
        {"p0_xy": [k[0][1], k[0][0]], "p1_xy": [k[1][1], k[1][0]], "branch_ids": v}
        for k, v in step_edges.items() if len(v) > 1
    ]

    # Single-source-of-truth score maps & verification
    tree_mask, score_maps, bid_map, px_arrays = _build_score_maps(surv_edges, final_polys, 512, 512)
    surv_poly_objs = [{"branch_id": int(e["branch_id"]), "pts_int_yx": final_polys[int(e["branch_id"])]} for e in surv_edges]
    verification = verify_single_source_tree(final_nodes, final_edges, surv_poly_objs, tree_mask, score_maps["display"], root_nid)
    print(f"[6/7] Single-source verification: all_passed={verification['all_passed']}, V={verification['n_nodes_V']}, E={verification['n_edges_E']}, px={verification['n_tree_pixels']}, XOR={verification['rerasterize_xor_px']}, CC={verification['n_visual_cc_8']}, max_ep_d={verification['max_endpoint_dist_mask']}")
    if not verification["all_passed"]:raise RuntimeError(str(verification))

    # Read-only independent regressions & V4->V5 diff
    v4_regs = {k: _eval_ref_on_mask(k, v, v4_mask, v4_bid_map, v4_surv) for k, v in AUDIT_REFS_XY.items()}
    v5_regs = {k: _eval_ref_on_mask(k, v, tree_mask, bid_map, surv_edges) for k, v in AUDIT_REFS_XY.items()}

    b153, b169 = int(v5_regs["T153"]["matched_branch_id"]), int(v5_regs["T169"]["matched_branch_id"])
    p153, p169 = int(v5_regs["T153"]["parent_branch_id"]), int(v5_regs["T169"]["parent_branch_id"])
    right_sep = {
        "t153_bid": b153, "t153_parent": p153,
        "t169_bid": b169, "t169_parent": p169,
        "clean_separation": bool(b153 > 0 and b169 > 0 and b153 != b169 and p153 != b169 and p169 != b153),
    }

    # Check 11 original V3 endpoints
    dt_v4 = distance_transform_edt(~v4_mask)
    dt_v5 = distance_transform_edt(~tree_mask)
    ep11 = [
        {"v3_label": lbl, "xy": [x, y], "v4_dist_px": round(float(dt_v4[y, x]), 2), "v5_dist_px": round(float(dt_v5[y, x]), 2)}
        for lbl, x, y in AUDIT_11_ENDPOINTS_V3
    ]

    # Full V4 -> V5 edge-by-edge diff
    diff_res = _compute_v4_to_v5_diff(v4_edges, v4_polys, v4_mask, final_edges, final_polys, tree_mask)

    # Mandatory regression assertion guard
    reg_failures = []
    for k in ("T019", "T153", "T169"):
        if v5_regs[k]["status"] != "IN_TREE":
            reg_failures.append(f"{k}_NOT_IN_TREE")
        if v5_regs[k]["cov_2px_pct"] < v4_regs[k]["cov_2px_pct"]:
            reg_failures.append(f"{k}_COV2_DROP({v4_regs[k]['cov_2px_pct']}->{v5_regs[k]['cov_2px_pct']})")
    if not right_sep["clean_separation"]:
        reg_failures.append("RIGHT_TWIGS_NOT_SEPARATED")
    for item in ep11:
        if item["v5_dist_px"] > 0.0:
            reg_failures.append(f"EP11_{item['v3_label']}_DIST_{item['v5_dist_px']}")
    if reg_failures:
        raise RuntimeError(f"Regression checks failed {reg_failures}")

    # Export all single-source-of-truth files
    print("[7/7] Writing outputs_v51/ deliverables & visualizations...")
    Image.fromarray((tree_mask.astype(np.uint8)) * 255, mode="L").save(os.path.join(OUT_V5, "centerline_tree_mask_1px.png"))
    np.save(os.path.join(OUT_V5, "centerline_tree_confidence_1px.npy"), score_maps["display"])
    np.save(os.path.join(OUT_V5, "display_1px.npy"), score_maps["display"])
    np.save(os.path.join(OUT_V5, "existence_1px.npy"), score_maps["existence"])
    np.save(os.path.join(OUT_V5, "link_1px.npy"), score_maps["link"])
    np.save(os.path.join(OUT_V5, "centering_1px.npy"), score_maps["centering"])
    np.save(os.path.join(OUT_V5, "branch_id_map.npy"), bid_map)

    edge_polylines_v5 = {
        str(int(e["branch_id"])): [[int(p[1]), int(p[0])] for p in final_polys[int(e["branch_id"])]]
        for e in surv_edges
    }
    with open(os.path.join(OUT_V5, "edge_polylines_v5.json"), "w", encoding="utf-8") as f:
        json.dump(edge_polylines_v5, f, ensure_ascii=False)

    _write_csv(final_nodes, os.path.join(OUT_V5, "nodes_table.csv"))
    _write_csv(final_edges, os.path.join(OUT_V5, "edges_table.csv"))
    _write_csv(surv_edges, os.path.join(OUT_V5, "branch_confidence_report_v5.csv"))

    # Write detailed logs
    bt_log = {
        "before_stats": bt_res["before_stats"],
        "after_factored_stats": bt_res["after_stats"],
        "after_merge_stats": mg_res["after_stats"],
        "final_after_reparent_triage_stats": final_step_stats,
        "pixel_conservation_xor_after_factored": bt_res["pixel_conservation_xor"],
        "n_ops": len(bt_res["ops_log"]),
        "self_loop_exceptions": bt_res["self_loop_exceptions"],
        "remaining_duplicate_undirected_steps": remaining_dup_steps,
        "merge_log": mg_res["merge_log"],
        "near_pair_audit": mg_res["near_pair_audit"],
        "ops_log": bt_res["ops_log"],
    }
    with open(os.path.join(OUT_V5, "backtrack_cleanup_log.json"), "w", encoding="utf-8") as f:
        json.dump(bt_log, f, indent=2, ensure_ascii=False)

    with open(os.path.join(OUT_V5, "reparent_evidence.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_evaluated": rp_res["n_evaluated"],
                "n_swaps": rp_res["n_swaps"],
                "n_uncertain_links": rp_res["n_uncertain_links"],
                "neighbor_frame_ids": rp_res["neighbor_frame_ids"],
                "reparent_swaps": rp_res["reparent_swaps"],
                "evidence_log": rp_res["evidence_log"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(os.path.join(OUT_V5, "artifact_triage.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "counts": tr_res["counts"],
                "n_removed": len(tr_res["removed_artifacts"]),
                "records": tr_res["triage_records"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(os.path.join(OUT_V5, "removed_artifacts.json"), "w", encoding="utf-8") as f:
        json.dump(tr_res["removed_artifacts"], f, indent=2, ensure_ascii=False)

    with open(os.path.join(OUT_V5, "v4_to_v5_edge_diff.json"), "w", encoding="utf-8") as f:
        json.dump(diff_res, f, indent=2, ensure_ascii=False)

    # Merged duplicate polylines for viewer overlay
    merged_polys_vis = []
    for m in mg_res["merge_log"]:
        sb = int(m["short_bid"])
        if sb in bt_res["polys"]:
            merged_polys_vis.append({**m, "pts": [[int(p[1]), int(p[0])] for p in bt_res["polys"][sb]]})
        elif sb in v4_polys:
            merged_polys_vis.append({**m, "pts": [[int(p[1]), int(p[0])] for p in v4_polys[sb]]})

    # Figures + HTML5 viewer
    fig1 = os.path.join(OUT_V5, "01_v4_vs_v5_overview.png")
    fig2 = os.path.join(OUT_V5, "02_v5_audit_rois.png")
    html_p = os.path.join(OUT_V5, "interactive_confidence_viewer_v51.html")
    generate_v5_overview_figure(
        T_STAR, seq_data, v4_mask, v4_disp, tree_mask, score_maps["display"], score_maps["link"],
        final_nodes, final_edges, final_polys, bt_res["before_stats"], final_step_stats,
        len(tr_res["removed_artifacts"]), len(mg_res["merge_log"]), rp_res["n_swaps"], fig1,
    )
    generate_v5_audit_rois_figure(
        T_STAR, seq_data, v4_edges, v4_polys, final_nodes, final_edges, final_polys,
        tr_res["removed_artifacts"], mg_res["merge_log"], fig2,
    )
    generate_interactive_viewer_v5(
        T_STAR, seq_data, root_52, v4_mask, final_nodes, final_edges, final_polys, px_arrays,
        tr_res["removed_artifacts"], merged_polys_vis, _extract_catheter_polylines_xy(root_52),
        verification, bt_res["before_stats"], final_step_stats, rp_res["n_swaps"], html_p,
    )

    elapsed = time.perf_counter() - t0
    ex_vals = [float(e["existence_score"]) for e in surv_edges]
    lk_vals = [float(e["link_score"]) for e in surv_edges]
    ct_vals = [float(e["centering_score"]) for e in surv_edges]
    summary = {
        "frame": T_STAR,
        "elapsed_sec": round(elapsed, 2),
        "note": "All scores are heuristic evidence scores in [0,1], NOT calibrated probabilities. No ground truth is used; no FPR claim is made.",
        "verification": verification,
        "backtrack_before": {k: bt_res["before_stats"][k] for k in ("n_edges","total_steps","unique_undirected_steps","duplicate_steps_total","n_edges_with_self_revisit","n_edges_with_aba","n_parent_child_reversed_edges","parent_child_reversed_total_steps","n_sibling_shared_pairs")},
        "backtrack_after": {k: final_step_stats[k] for k in ("n_edges","total_steps","unique_undirected_steps","duplicate_steps_total","n_edges_with_self_revisit","n_edges_with_aba","n_parent_child_reversed_edges","parent_child_reversed_total_steps","n_sibling_shared_pairs")},
        "n_merged_duplicates": len(mg_res["merge_log"]),
        "n_reparent_evaluated": rp_res["n_evaluated"],
        "n_reparent_swaps": rp_res["n_swaps"],
        "n_uncertain_links": rp_res["n_uncertain_links"],
        "triage_counts": tr_res["counts"],
        "n_removed_high_conf_artifacts": len(tr_res["removed_artifacts"]),
        "score_ranges_min_med_max": {
            "existence": [round(float(np.min(ex_vals)), 4), round(float(np.median(ex_vals)), 4), round(float(np.max(ex_vals)), 4)],
            "link": [round(float(np.min(lk_vals)), 4), round(float(np.median(lk_vals)), 4), round(float(np.max(lk_vals)), 4)],
            "centering": [round(float(np.min(ct_vals)), 4), round(float(np.median(ct_vals)), 4), round(float(np.max(ct_vals)), 4)],
        },
        "v4_regressions": v4_regs,
        "v5_regressions": v5_regs,
        "right_twigs_separation": right_sep,
        "endpoints_11": ep11,
        "diff_summary": {k: diff_res[k] for k in ("n_v4_surviving_edges","n_v4_tree_pixels","n_v5_surviving_edges","n_v5_tree_pixels","v4_px_lost_gt_1px","v4_px_lost_gt_2px","v5_new_px_gt_1px_from_v4","summary_counts","n_v4_residual_twigs")},
        "regression_failures": reg_failures,
    }
    with open(os.path.join(OUT_V5, "summary_metrics_v5.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Concise audit.txt
    lines = [
        "=== V5.1 Coronary DSA Centerline Tree Audit (Fixed Frame 52) ===",
        "NOTE: Heuristic evidence scores only (NOT probabilities). No GT used; no FPR claim.",
        f"Elapsed: {elapsed:.2f}s",
        f"Single-Source Verification: all_passed={verification['all_passed']}, V={verification['n_nodes_V']}, E={verification['n_edges_E']}, CC={verification['n_visual_cc_8']}, is_tree={verification['is_logical_tree']}, px={verification['n_tree_pixels']}, XOR={verification['rerasterize_xor_px']}, max_ep_d={verification['max_endpoint_dist_mask']}, off_max={verification['off_tree_max_conf']}, off_nz={verification['off_tree_nonzero_count']}",
        "",
        "--- Backtrack & Overlap Cleanup ---",
        f"BEFORE: E={bt_res['before_stats']['n_edges']}, steps={bt_res['before_stats']['total_steps']}, unique_undir={bt_res['before_stats']['unique_undirected_steps']}, dup={bt_res['before_stats']['duplicate_steps_total']}, pc_rev={bt_res['before_stats']['n_parent_child_reversed_edges']} ({bt_res['before_stats']['parent_child_reversed_total_steps']} steps), sib_shared={bt_res['before_stats']['n_sibling_shared_pairs']}, self_revisit={bt_res['before_stats']['n_edges_with_self_revisit']}, aba={bt_res['before_stats']['n_edges_with_aba']}",
        f"AFTER : E={final_step_stats['n_edges']}, steps={final_step_stats['total_steps']}, unique_undir={final_step_stats['unique_undirected_steps']}, dup={final_step_stats['duplicate_steps_total']}, pc_rev={final_step_stats['n_parent_child_reversed_edges']} ({final_step_stats['parent_child_reversed_total_steps']} steps), sib_shared={final_step_stats['n_sibling_shared_pairs']}, self_revisit={final_step_stats['n_edges_with_self_revisit']}, aba={final_step_stats['n_edges_with_aba']}",
        f"Hairpin strip XOR={bt_res['pixel_conservation_xor']}, Self-loop exceptions={len(bt_res['self_loop_exceptions'])}, Remaining dup steps={len(remaining_dup_steps)}",
        f"Merged parallel duplicates: {len(mg_res['merge_log'])}",
    ]
    for m in mg_res["merge_log"]:
        lines.append(f"  MERGED B{m['short_bid']}(v4={m['short_v4']}) -> B{m['long_bid']}(v4={m['long_v4']}): L={m['short_len_px']}->{m['long_len_px']}, cont2px={m['contained_frac_2px']}, uniq={m['unique_px_gt_2p5']}px, cos={m['codir_cos_med']}, valley={m['valley_frac']}")
    b98_ops = [op for op in bt_res["ops_log"] if op.get("child_v4") == "98" or op.get("parent_v4") == "32"]
    for op in b98_ops:
        lines.append(f"  B32/B98 op: {op}")
    lines += [
        "",
        "--- Parent Re-evaluation ---",
        f"Evaluated={rp_res['n_evaluated']}, Swaps={rp_res['n_swaps']}, Uncertain_links={rp_res['n_uncertain_links']}, Neighbors={rp_res['neighbor_frame_ids']}",
    ]
    for sw in rp_res["reparent_swaps"]:
        lines.append(f"  SWAP B{sw['branch_id']}(v4={sw['v4_branch_id']}): B{sw['old_parent_bid']} -> B{sw['new_parent_bid']} ({sw['reason']})")
    for rec in rp_res["evidence_log"]:
        if rec["v4_branch_id"] in ("92", "94", "98", "112", "128"):
            lines.append(f"  AUD B{rec['branch_id']}(v4={rec['v4_branch_id']}): {rec['action']} p=B{rec['old_parent_bid']}->B{rec['new_parent_bid']} [{rec['link_status']}] cur={rec['cur_score']} rival={rec['best_rival_score']} m={rec['cur_minus_rival_margin']} wf={rec['cur_win_frac']}({rec['n_reliable_frames_compared']}f) | {rec['reason']}")
    lines += [
        "",
        "--- Global Artifact Triage ---",
        f"Counts: {tr_res['counts']}, Removed={len(tr_res['removed_artifacts'])}",
    ]
    for r in tr_res["removed_artifacts"]:
        lines.append(f"  REMOVED B{r['branch_id']}(v4={r['v4_branch_id']}): art={r['artifact_score']} {r['reasons']}")
    for r in tr_res["triage_records"]:
        if r["v4_branch_id"] in AUDIT_WATCH_V4_IDS or r["artifact_triage"] == "SUSPECTED_ARTIFACT_FLAGGED":
            lines.append(f"  TRIAGE B{r['branch_id']}(v4={r['v4_branch_id']}): {r['artifact_triage']} | ex={r['existence_score']} lk={r['link_score']} art={r['artifact_score']} leaf={r['is_leaf']} desc={r['subtree_desc_count']} tStat={r['details']['t_static_ratio']} aPos={r['details']['bilat_a_kf_pos']} cPar={r['details']['cath_parallel_frac']} fpv={r['details']['f_persist_val']} | {';'.join(r['reasons'])}")
    lines += [
        "",
        "--- Mandatory Regressions (T019 / T153 / T169) ---",
    ]
    for k in ("T019", "T153", "T169"):
        v4r, v5r = v4_regs[k], v5_regs[k]
        lines.append(f"  {k}: V4={v4r['cov_2px_pct']}%/{v4r['cov_4px_pct']}% (B{v4r['matched_branch_id']}->B{v4r['parent_branch_id']}) -> V5={v5r['cov_2px_pct']}%/{v5r['cov_4px_pct']}% longest_miss={v5r['longest_miss_px']} distal={v5r['distal_dist_px']}px B{v5r['matched_branch_id']}(v4={v5r['matched_v4_branch_id']})->B{v5r['parent_branch_id']} [{v5r['status']}|{v5r['artifact_triage']}|{v5r['link_status']}]")
    lines.append(f"  Right twigs clean separation: {right_sep}")
    lines.append("  11 Original V3 endpoints: " + ", ".join(f"{e['v3_label']}({e['v4_dist_px']}->{e['v5_dist_px']})" for e in ep11))
    lines.append(f"  V4->V5 diff: {diff_res['summary_counts']}, v4_lost_gt1={diff_res['v4_px_lost_gt_1px']}, v4_lost_gt2={diff_res['v4_px_lost_gt_2px']}, v4_residual_missing={len(diff_res['v4_residual_twigs_no_active_edge'])}")
    lines.append(f"  Regression failures: {reg_failures}")
    lines.append(f"  Scores [min, med, max]: ex={summary['score_ranges_min_med_max']['existence']}, lk={summary['score_ranges_min_med_max']['link']}, ct={summary['score_ranges_min_med_max']['centering']}")

    with open(os.path.join(OUT_V5, "audit.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))



def publish():
    global OUT_V5
    target=ROOT/'outputs_v51'
    if target.exists():
        target=ROOT/("outputs_v51_"+str(time.time_ns()))
    stage=Path(tempfile.mkdtemp(prefix=".v51-work-",dir=ROOT))
    OUT_V5=str(stage)
    try:
        main()
        run_checks(OUT_V4,stage)
        if target.exists():raise FileExistsError(target)
        stage.rename(target)
        print("PUBLISHED",target)
    except Exception:
        import traceback
        (stage/"FAILED.txt").write_text(traceback.format_exc())
        print("Unpublished diagnostics",stage)
        raise

if __name__=="__main__":
    publish()
