"""CLI runner for V4 coronary DSA centerline tree on fixed frame 52 (same data as V3).

Preserves baseline (`outputs/`) and V3 (`outputs_v3/`) completely untouched.
Writes all V4 results strictly to `outputs_v4/` including:
  - Straight-line gap-bridge bug reproduction unit test
  - Fix-Only export-consistency ablation (auditing all 11 V3 mismatched endpoints)
  - Full V4 residual thin-branch discovery & true interior T-node grafting
  - Independent regression audit on T019, T153, T169 (NEVER used inside algorithm!)
  - Single-source-of-truth CSV/JSON/NPY/PNG/HTML exports + concise `audit.txt`.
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
from v3.fusion import compute_quality_gated_fusion, preprocess_sequence_v3
from v3.root_catheter import build_mc_time_series, detect_catheter_and_root_candidates
from v4.export_verify import bresenham_8conn, concat_8conn_polylines
from v4.residual_discovery import discover_and_graft_residual_branches
from v4.scoring_v4 import finalize_and_rescore_v4, score_and_adjudicate_tree
from v4.topology_v4 import build_and_optimize_centerline_tree
from v4.visualize_v4 import (
    generate_interactive_viewer_v4,
    generate_v4_ablation_figure,
    generate_v4_regression_zoom_figure,
)

from project_config import INPUT as INPUT_ZIP
OUT_V3 = str(PROJECT_ROOT / 'outputs_v3')
OUT_V4 = str(PROJECT_ROOT / 'outputs_v4')
ARTIFACT_DIR = ''

# READ-ONLY independent regression references (NEVER passed into any algorithm function!)
from project_config import require_field
AUDIT_REFS_XY = require_field('anchors')
from project_config import require_field
AUDIT_11_ENDPOINTS_V3 = require_field('tips')


def _write_csv(rows: List[Dict[str, object]], path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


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
    bid_map: np.ndarray | None = None,
    edges_list: List[Dict[str, object]] | None = None,
    candidates: List[Dict[str, object]] | None = None,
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

    matched_bid = -1
    matched_pbid = -1
    matched_src = ""
    status = "NOT_FOUND"
    if bid_map is not None and edges_list is not None:
        # Find majority branch ID inside 3 px of reference path (skipping first 4 px takeoff on parent!)
        hits: Dict[int, int] = {}
        from scipy.ndimage import distance_transform_edt as _dt
        for x, y in sp[5:]:
            sub = bid_map[max(0, y - 3) : min(512, y + 4), max(0, x - 3) : min(512, x + 4)]
            nz = sub[sub > 0]
            if nz.size > 0:
                vals, cnts = np.unique(nz, return_counts=True)
                best_b = int(vals[int(np.argmax(cnts))])
                hits[best_b] = hits.get(best_b, 0) + 1
        if hits:
            top_b = max(hits.items(), key=lambda kv: kv[1])[0]
            if hits[top_b] >= max(5, int(0.15 * len(sp[5:]))):
                matched_bid = top_b
                row = next((e for e in edges_list if int(e["branch_id"]) == top_b), None)
                if row is not None:
                    matched_pbid = int(row["parent_branch_id"])
                    matched_src = str(row["link_source"])
                    status = "IN_TREE"

    cand_info = None
    if candidates is not None and status != "IN_TREE":
        best_cov = 0.0
        for c in candidates:
            pts = np.asarray(c["pts_int_yx"], dtype=np.int32)
            cm = np.zeros((512, 512), dtype=bool)
            cm[pts[:, 0], pts[:, 1]] = True
            dtc = distance_transform_edt(~cm)
            ccov = float(np.mean([dtc[y, x] <= 4.0 for x, y in sp]))
            if ccov > best_cov:
                best_cov = ccov
                cand_info = {"cand_id": c["cand_id"], "status": c["status"], "cov4": round(ccov, 3), "reason": c.get("decision_reason", "")}
        if cand_info and cand_info["cov4"] >= 0.25:
            status = "CANDIDATE_ONLY"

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
        "parent_branch_id": matched_pbid,
        "link_source": matched_src,
        "status": status,
        "best_candidate_match": cand_info,
    }


def _check_right_twigs_not_merged(t153_res: Dict[str, object], t169_res: Dict[str, object], v4_data: Dict[str, object]) -> Dict[str, object]:
    b153 = int(t153_res["matched_branch_id"])
    b169 = int(t169_res["matched_branch_id"])
    same_branch = (b153 > 0 and b153 == b169)
    # Also check parent-child relation (neither should be direct parent/child of the other via tip switching!)
    p153 = int(t153_res["parent_branch_id"])
    p169 = int(t169_res["parent_branch_id"])
    direct_switched = (b153 > 0 and b169 > 0 and (p153 == b169 or p169 == b153))
    return {
        "t153_branch_id": b153,
        "t153_parent_id": p153,
        "t169_branch_id": b169,
        "t169_parent_id": p169,
        "merged_same_branch": same_branch,
        "direct_parent_child_switch": direct_switched,
        "clean_separation": bool(not same_branch and not direct_switched),
    }


def _check_regressions(v3_mask: np.ndarray, fix_mask: np.ndarray, v4_mask: np.ndarray) -> Dict[str, object]:
    """Check whether any V3/Fix-Only tree pixel was lost in V4."""
    dt_v4 = distance_transform_edt(~v4_mask)
    dt_fix = distance_transform_edt(~fix_mask)
    v3_ys, v3_xs = np.where(v3_mask)
    fix_ys, fix_xs = np.where(fix_mask)
    v3_lost_gt1 = int(np.sum(dt_v4[v3_ys, v3_xs] > 1.0))
    fix_lost_gt1 = int(np.sum(dt_v4[fix_ys, fix_xs] > 1.0))
    v4_ys, v4_xs = np.where(v4_mask)
    new_far_gt3 = int(np.sum(dt_fix[v4_ys, v4_xs] > 3.0))
    return {
        "v3_px": int(v3_mask.sum()),
        "fix_only_px": int(fix_mask.sum()),
        "v4_px": int(v4_mask.sum()),
        "v3_px_lost_gt_1px_in_v4": v3_lost_gt1,
        "fix_px_lost_gt_1px_in_v4": fix_lost_gt1,
        "v4_new_px_gt_3px_from_fix": new_far_gt3,
    }


def main() -> None:
    os.makedirs(OUT_V4, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Straight-line gap-bridge bug reproduction unit test
    br_t = np.asarray(bresenham_8conn((10, 10), (10, 20)), dtype=np.int32)
    ch_t = np.asarray(bresenham_8conn((10, 20), (10, 35)), dtype=np.int32)
    v3_bug_arr = np.vstack([br_t[:-1], ch_t[1:]])
    v3_bug_step = int(np.max(np.abs(np.diff(v3_bug_arr, axis=0))))
    v4_fix_arr = concat_8conn_polylines(br_t, ch_t, 512, 512, "straight_line_unit_test")
    v4_fix_step = int(np.max(np.abs(np.diff(v4_fix_arr, axis=0))))
    unit_test_res = {
        "v3_br_drop_max_step": v3_bug_step,
        "v3_bug_reproduced": bool(v3_bug_step == 2),
        "v4_concat_max_step": v4_fix_step,
        "v4_len": int(len(v4_fix_arr)),
        "v4_passed": bool(v4_fix_step == 1 and len(v4_fix_arr) == 26),
    }
    assert unit_test_res["v4_passed"], f"Unit test failed: {unit_test_res}"
    print(f"[1/6] Straight-line gap unit test: {unit_test_res}")

    # Load same 63-frame v2 sequence (frames/*.png ONLY) & V3 read-only mask for comparison
    print("[2/6] Loading sequence (frames/*.png only) & running V3-identical fusion/root @ fixed frame 52...")
    frames, _ = load_dsa_sequence(INPUT_ZIP)
    seq_data = preprocess_sequence_v3(frames)
    fusion_52 = compute_quality_gated_fusion(52, frames, seq_data, build_offsets=(-2, -1, 0, 1, 2), val_offsets=(-4, -3, 3, 4))
    mc_ts_52 = build_mc_time_series(52, seq_data, build_flows=fusion_52["build_flows"], step_stride=2)
    root_52 = detect_catheter_and_root_candidates(52, seq_data, fusion_52, mc_ts_52, baseline_ref_xy=(222, 69))

    v3_mask = np.array(Image.open(os.path.join(OUT_V3, "centerline_tree_mask_1px.png"))) > 0
    v3_conf = np.load(os.path.join(OUT_V3, "centerline_tree_confidence_1px.npy"))
    v3_bid = np.load(os.path.join(OUT_V3, "branch_id_map.npy"))
    v3_edges = list(csv.DictReader(open(os.path.join(OUT_V3, "edges_table.csv"))))

    # 2. FIX-ONLY Ablation (same topology & scoring parameters as V3, ONLY export/anchor/CC bugs fixed!)
    print("[3/6] Running Stage Fix-Only ablation (unified anchors, 8-conn concat, zero silent CC drop)...")
    topo_fix = build_and_optimize_centerline_tree(52, seq_data, fusion_52, mc_ts_52, root_52, use_fine_recall=True)
    score_fix = score_and_adjudicate_tree(52, frames, seq_data, fusion_52, mc_ts_52, root_52, topo_fix, run_null_calibration=True)
    print(f"      Fix-Only verified: {score_fix['verification']['all_passed']}, px={score_fix['n_tree_pixels']}, V={score_fix['verification']['n_nodes_V']}, E={score_fix['verification']['n_edges_E']}, XOR={score_fix['verification']['rerasterize_xor_px']}, max_ep_d={score_fix['verification']['max_endpoint_dist_mask']}")

    # 3. Full V4: General full-image residual thin-branch discovery + true interior T-node grafting
    print("[4/6] Running Full V4 residual thin-branch discovery & true interior T-node grafting...")
    graft_res = discover_and_graft_residual_branches(52, seq_data, fusion_52, root_52, topo_fix, score_fix)
    print(f"      Residual candidates: total={graft_res['n_candidates_total']}, valid={graft_res['n_candidates_valid']}, grafted={graft_res['n_grafted']}, interior_T_splits={graft_res['n_t_splits']}")
    score_v4 = finalize_and_rescore_v4(52, seq_data, fusion_52, mc_ts_52, root_52, score_fix, graft_res)
    print(f"      V4 verified: {score_v4['verification']['all_passed']}, px={score_v4['n_tree_pixels']}, V={score_v4['verification']['n_nodes_V']}, E={score_v4['verification']['n_edges_E']}, XOR={score_v4['verification']['rerasterize_xor_px']}, T_nodes={score_v4['n_t_graft_nodes']}")

    # 4. Audits: 11 V3 endpoints + 3 independent reference paths + regressions + right-twig separation
    print("[5/6] Running independent audits (11 endpoints, T019/T153/T169, right-twig separation, regressions)...")
    dt_v3 = distance_transform_edt(~v3_mask)
    dt_fix = distance_transform_edt(~score_fix["tree_1px_mask"])
    dt_v4 = distance_transform_edt(~score_v4["tree_1px_mask"])
    ep11_audit = []
    for lbl, x, y in AUDIT_11_ENDPOINTS_V3:
        ep11_audit.append(
            {
                "v3_branch": lbl,
                "x": x,
                "y": y,
                "v3_dist_px": round(float(dt_v3[y, x]), 2),
                "fix_only_dist_px": round(float(dt_fix[y, x]), 2),
                "v4_dist_px": round(float(dt_v4[y, x]), 2),
            }
        )

    reg_table = {}
    for rname, rpoly in AUDIT_REFS_XY.items():
        reg_table[rname] = {
            "v3": _eval_ref_on_mask(rname, rpoly, v3_mask, v3_bid, v3_edges),
            "fix_only": _eval_ref_on_mask(rname, rpoly, score_fix["tree_1px_mask"], score_fix["branch_id_map"], score_fix["edges_table"]),
            "v4": _eval_ref_on_mask(rname, rpoly, score_v4["tree_1px_mask"], score_v4["branch_id_map"], score_v4["edges_table"], graft_res["candidates"]),
        }

    sep_check = _check_right_twigs_not_merged(reg_table["T153"]["v4"], reg_table["T169"]["v4"], score_v4)
    regr_check = _check_regressions(v3_mask, score_fix["tree_1px_mask"], score_v4["tree_1px_mask"])

    # 5. Export ALL required files strictly from verified V4 single-source graph
    print("[6/6] Exporting V4 masks, tables, JSONs, HTML viewer, figures, and audit.txt...")
    tmask = score_v4["tree_1px_mask"]
    Image.fromarray((tmask.astype(np.uint8) * 255), mode="L").save(os.path.join(OUT_V4, "centerline_tree_mask_1px.png"))
    np.save(os.path.join(OUT_V4, "centerline_tree_mask_1px.npy"), tmask)
    np.save(os.path.join(OUT_V4, "centerline_tree_confidence_1px.npy"), score_v4["display_1px"])
    np.save(os.path.join(OUT_V4, "existence_score_1px.npy"), score_v4["existence_1px"])
    np.save(os.path.join(OUT_V4, "link_score_1px.npy"), score_v4["link_1px"])
    np.save(os.path.join(OUT_V4, "centering_score_1px.npy"), score_v4["centering_1px"])
    np.save(os.path.join(OUT_V4, "branch_id_map.npy"), score_v4["branch_id_map"])

    _write_csv(score_v4["nodes_table"], os.path.join(OUT_V4, "nodes_table.csv"))
    _write_csv(score_v4["edges_table"], os.path.join(OUT_V4, "edges_table.csv"))
    _write_csv(score_v4["records"], os.path.join(OUT_V4, "branch_confidence_report_v4.csv"))

    # Save exact integer edge polylines so anyone can independently verify XOR == 0!
    edge_polys_json = {
        str(p["branch_id"]): [[int(pt[1]), int(pt[0])] for pt in p["pts_int_yx"]]
        for p in score_v4["surviving_polylines"]
    }
    with open(os.path.join(OUT_V4, "edge_polylines_v4.json"), "w", encoding="utf-8") as f:
        json.dump(edge_polys_json, f, ensure_ascii=False)

    # Save residual candidates (strip ndarray)
    cands_clean = [{k: v for k, v in c.items() if k != "pts_int_yx"} for c in graft_res["candidates"]]
    with open(os.path.join(OUT_V4, "residual_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(cands_clean, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT_V4, "graft_log.json"), "w", encoding="utf-8") as f:
        json.dump(graft_res["graft_log"], f, indent=2, ensure_ascii=False)

    ablation_v4 = {
        "unit_test_straight_line_gap": unit_test_res,
        "fix_only_verification": score_fix["verification"],
        "v4_verification": score_v4["verification"],
        "endpoints_11_audit": ep11_audit,
        "regression_3_refs": reg_table,
        "right_twigs_separation": sep_check,
        "pixel_regressions": regr_check,
        "graft_summary": {
            "n_candidates_total": graft_res["n_candidates_total"],
            "n_candidates_valid": graft_res["n_candidates_valid"],
            "n_grafted": graft_res["n_grafted"],
            "n_interior_t_splits": graft_res["n_t_splits"],
        },
        "v4_verdict_counts": {},
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    for r in score_v4["records"]:
        vk = str(r["verdict"])
        ablation_v4["v4_verdict_counts"][vk] = ablation_v4["v4_verdict_counts"].get(vk, 0) + 1
    with open(os.path.join(OUT_V4, "ablation_v4.json"), "w", encoding="utf-8") as f:
        json.dump(ablation_v4, f, indent=2, ensure_ascii=False)

    # Save Fix-Only mask as well for transparent audit
    Image.fromarray((score_fix["tree_1px_mask"].astype(np.uint8) * 255), mode="L").save(os.path.join(OUT_V4, "centerline_tree_mask_fix_only_1px.png"))

    f_abl = os.path.join(OUT_V4, "01_v3_vs_fix_vs_v4.png")
    f_roi = os.path.join(OUT_V4, "02_regression_rois_zoom.png")
    f_html = os.path.join(OUT_V4, "interactive_confidence_viewer_v4.html")
    generate_v4_ablation_figure(seq_data, v3_mask, v3_conf, score_fix, score_v4, f_abl)
    generate_v4_regression_zoom_figure(seq_data, graft_res["res_field"], v3_mask, score_fix["tree_1px_mask"], score_v4, graft_res, AUDIT_REFS_XY, f_roi)
    generate_interactive_viewer_v4(52, seq_data, root_52, v3_mask, score_fix["tree_1px_mask"], score_v4, graft_res, f_html)

    if os.path.isdir(ARTIFACT_DIR):
        shutil.copy2(f_abl, os.path.join(ARTIFACT_DIR, "v4_01_v3_vs_fix_vs_v4.png"))
        shutil.copy2(f_roi, os.path.join(ARTIFACT_DIR, "v4_02_regression_rois_zoom.png"))

    # Write concise audit.txt
    lines = [
        "=== Coronary DSA Centerline Tree V4 Audit (Fixed Frame 52, Zero GT/Model/Hardcoding) ===",
        f"Runtime: {ablation_v4['runtime_sec']}s",
        f"Unit test (straight-line gap): V3 br[:-1]+child[1:] max_step={unit_test_res['v3_br_drop_max_step']} (reproduced={unit_test_res['v3_bug_reproduced']}) | V4 concat max_step={unit_test_res['v4_concat_max_step']} len={unit_test_res['v4_len']} (pass={unit_test_res['v4_passed']})",
        "",
        "[1] Single-Source-of-Truth Graph & Mask Verification",
        f"Fix-Only: V={score_fix['verification']['n_nodes_V']} E={score_fix['verification']['n_edges_E']} CC={score_fix['verification']['n_visual_cc_8']} tree={score_fix['verification']['is_logical_tree']} XOR={score_fix['verification']['rerasterize_xor_px']} max_ep_d={score_fix['verification']['max_endpoint_dist_mask']} px={score_fix['n_tree_pixels']} all_passed={score_fix['verification']['all_passed']}",
        f"V4 Final: V={score_v4['verification']['n_nodes_V']} E={score_v4['verification']['n_edges_E']} CC={score_v4['verification']['n_visual_cc_8']} tree={score_v4['verification']['is_logical_tree']} XOR={score_v4['verification']['rerasterize_xor_px']} max_ep_d={score_v4['verification']['max_endpoint_dist_mask']} px={score_v4['n_tree_pixels']} T_nodes={score_v4['n_t_graft_nodes']} off_max={score_v4['off_tree_max_conf']} off_nz={score_v4['off_tree_nonzero_count']} all_passed={score_v4['verification']['all_passed']}",
        f"parent_branch_id_mismatches={score_v4['verification']['parent_branch_id_mismatches']} untraceable={score_v4['verification']['untraceable_edges']} orphan_nodes={score_v4['verification']['orphan_nodes']}",
        f"Verdicts: {ablation_v4['v4_verdict_counts']}",
        "",
        "[2] 11 Previously Mismatched V3 Endpoints (dist to 1px mask in px)",
    ]
    for it in ep11_audit:
        lines.append(f"  {it['v3_branch']:4s} ({it['x']:3d},{it['y']:3d}): V3={it['v3_dist_px']:5.2f} -> FixOnly={it['fix_only_dist_px']:4.2f} -> V4={it['v4_dist_px']:4.2f}")
    lines.append("")
    lines.append("[3] Independent Regression Paths (read-only audit, 1px sampling)")
    for rname in ("T019", "T153", "T169"):
        lines.append(f"  {rname}:")
        for st in ("v3", "fix_only", "v4"):
            d = reg_table[rname][st]
            lines.append(
                f"    {st:8s}: cov2={d['cov_2px']}/{d['n_samples_1px']} ({d['cov_2px_pct']:5.1f}%) "
                f"cov4={d['cov_4px']}/{d['n_samples_1px']} ({d['cov_4px_pct']:5.1f}%) "
                f"longest_miss={d['longest_miss_px']:2d} distal_d={d['distal_dist_px']:5.2f} "
                f"B={d['matched_branch_id']} parent=B{d['parent_branch_id']} src={d['link_source']} status={d['status']} cand={d['best_candidate_match']}"
            )
    lines.append("")
    lines.append(f"[4] Right-twig separation (T153 vs T169): {sep_check}")
    lines.append(f"[5] Residual grafting: total_cands={graft_res['n_candidates_total']} valid={graft_res['n_candidates_valid']} grafted={graft_res['n_grafted']} interior_T_splits={graft_res['n_t_splits']}")
    lines.append(f"[6] Pixel regressions: {regr_check}")
    lines.append("")
    lines.append("[7] Key Code Paths")
    lines.append("  v4/export_verify.py      (8-conn concat, endpoint hit, parent_branch_id, XOR==0 verifier)")
    lines.append("  v4/topology_v4.py        (skip_i=0 for d1, unified anchors, gap_d1_zone guard, parent stub walk)")
    lines.append("  v4/residual_discovery.py (full-image raw-attenuation bilateral dark-ridge residual + T-split grafting)")
    lines.append("  v4/scoring_v4.py         (no silent CC amputation, to_node_id parent map, finalize_and_rescore_v4)")
    lines.append("  v4/run_v4.py             (fixed-52 V3/FixOnly/V4 ablation + independent audits)")

    with open(os.path.join(OUT_V4, "audit.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
