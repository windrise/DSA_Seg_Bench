"""CLI runner for coronary DSA centerline tree v3: ablations, suspicious-site audit, and outputs_v3/.

Keeps original baseline source files and `outputs/` completely untouched.
Strictly loads `frames/*.png` only (zero annotation access, zero pretrained segmentation models).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from typing import Dict, List

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# Read-only import of baseline modules for Stage A (fusion-only) apples-to-apples ablation
from pipeline import extract_branches_and_adjudicate as baseline_extract_and_adjudicate
from pipeline import load_dsa_sequence

from v3.auto_keyframe import select_max_info_keyframe_v3
from v3.fusion import compute_quality_gated_fusion, preprocess_sequence_v3
from v3.root_catheter import build_mc_time_series, detect_catheter_and_root_candidates
from v3.scoring import score_and_adjudicate_tree
from v3.topology import build_and_optimize_centerline_tree
from v3.visualize_v3 import (
    generate_ablation_comparison,
    generate_fusion_quality_figure,
    generate_hero_v3_figure,
    generate_interactive_viewer_v3,
    generate_root_and_calibration_figure,
    generate_suspicious_sites_figure,
    generate_tic_curves_figure,
)

from project_config import INPUT as INPUT_ZIP
BASE_OUT = str(PROJECT_ROOT / 'outputs')
OUT_V3 = str(PROJECT_ROOT / 'outputs_v3')
ARTIFACT_DIR = ''


def _write_csv(rows: List[Dict[str, object]], path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _summarize_stage(name: str, t_idx: int, recs: List[Dict[str, object]], mask: np.ndarray, disp: np.ndarray, extra: Dict[str, object]) -> Dict[str, object]:
    in_tree = [r for r in recs if r.get("in_final_tree", r.get("exists_coronary", False))]
    ex_vals = [float(r.get("existence_score", r.get("branch_confidence", 0.0))) for r in in_tree]
    lk_vals = [float(r.get("link_score", 0.0)) for r in in_tree]
    ct_vals = [float(r.get("centering_score", 0.0)) for r in in_tree]
    pv_vals = [float(r.get("f_persist_val", r.get("f_persist", 0.0))) for r in in_tree]
    cath = [r for r in recs if r.get("is_catheter", False)]
    cath_raw = [float(r.get("raw_existence_score", r.get("branch_confidence", 0.0))) for r in cath]
    cath_pen = [float(r.get("existence_score", r.get("branch_confidence", 0.0))) for r in cath]

    v_counts = {}
    for r in recs:
        vk = str(r["verdict"])
        v_counts[vk] = v_counts.get(vk, 0) + 1

    on_px = disp[mask]
    return {
        "stage": name,
        "keyframe_idx": int(t_idx),
        "geometric_invariants": {
            "n_centerline_px_1px": int(np.sum(mask)),
            "off_tree_max": float(np.max(disp[~mask])) if np.any(~mask) else 0.0,
            "off_tree_nonzero": int(np.sum(disp[~mask] > 0.0)),
            **extra,
        },
        "scoring_evidence_non_probability": {
            "verdict_counts": v_counts,
            "branch_existence_min_med_max": [
                round(min(ex_vals), 4) if ex_vals else 0.0,
                round(float(np.median(ex_vals)), 4) if ex_vals else 0.0,
                round(max(ex_vals), 4) if ex_vals else 0.0,
            ],
            "branch_link_min_med_max": [
                round(min(lk_vals), 4) if lk_vals else 0.0,
                round(float(np.median(lk_vals)), 4) if lk_vals else 0.0,
                round(max(lk_vals), 4) if lk_vals else 0.0,
            ],
            "branch_centering_min_med_max": [
                round(min(ct_vals), 4) if ct_vals else 0.0,
                round(float(np.median(ct_vals)), 4) if ct_vals else 0.0,
                round(max(ct_vals), 4) if ct_vals else 0.0,
            ],
            "pixel_display_min_med_max": [
                round(float(np.min(on_px)), 4) if on_px.size else 0.0,
                round(float(np.median(on_px)), 4) if on_px.size else 0.0,
                round(float(np.max(on_px)), 4) if on_px.size else 0.0,
            ],
            "f_persist_val_min_med_count_eq_1": [
                round(min(pv_vals), 4) if pv_vals else 0.0,
                round(float(np.median(pv_vals)), 4) if pv_vals else 0.0,
                int(sum(1 for v in pv_vals if v >= 0.9999)),
            ],
            "catheter_raw_ge_tau_high_or_048": f"{sum(1 for v in cath_raw if v >= 0.48)}/{len(cath_raw)}",
            "catheter_pen_min_med_max": [
                round(min(cath_pen), 4) if cath_pen else 0.0,
                round(float(np.median(cath_pen)), 4) if cath_pen else 0.0,
                round(max(cath_pen), 4) if cath_pen else 0.0,
            ],
        },
    }


def _audit_suspicious_sites(topo_data: Dict[str, object], score_data: Dict[str, object], root_data: Dict[str, object]) -> Dict[str, object]:
    """Extract quantitative v3 decisions around every user-flagged coordinate site."""
    recs = score_data["records"]
    zones = topo_data["zones"]
    gaps = topo_data["gap_candidates"]

    def _near_zones(x: float, y: float, r: float = 20.0):
        return [z for z in zones if np.hypot(z["centroid_xy"][0] - x, z["centroid_xy"][1] - y) <= r]

    def _near_branches(x: float, y: float, r: float = 16.0):
        hits = []
        for it in score_data["surviving_polylines"]:
            pts = np.asarray(it["pts_yx"], dtype=np.float32)
            d = float(np.min(np.hypot(pts[:, 1] - x, pts[:, 0] - y)))
            if d <= r:
                rec = next(rc for rc in recs if rc["branch_id"] == it["branch_id"])
                hits.append(
                    {
                        "branch_id": rec["branch_id"],
                        "seg_id": rec["seg_id"],
                        "parent_seg_id": rec["parent_seg_id"],
                        "link_source": rec["link_source"],
                        "turn_deg": rec["turn_deg"],
                        "length_px": rec["length_px"],
                        "mean_radius_px": rec["mean_radius_px"],
                        "existence_score": rec["existence_score"],
                        "link_score": rec["link_score"],
                        "centering_score": rec["centering_score"],
                        "alt_parent_seg_id": rec["alt_parent_seg_id"],
                        "alt_margin": rec["alt_margin"],
                        "ambiguity_flag": rec["ambiguity_flag"],
                        "verdict": rec["verdict"],
                        "dist_px": round(d, 2),
                    }
                )
        return sorted(hits, key=lambda d: d["dist_px"])

    def _near_gaps(x: float, y: float, r: float = 24.0):
        out = []
        for g in gaps:
            da = float(np.hypot(g["a_xy"][0] - x, g["a_xy"][1] - y))
            db = float(np.hypot(g["b_xy"][0] - x, g["b_xy"][1] - y))
            if min(da, db) <= r:
                out.append(g)
        return out

    return {
        "site_1a_B10_B24_208_80_and_201_75": {
            "branches_near_204_77": _near_branches(204, 77, 16.0),
            "zones_near_204_77": _near_zones(204, 77, 22.0),
            "gaps_near_204_77": _near_gaps(204, 77, 25.0),
            "root_comparison": {
                "selected_root": root_data["selected_candidate"],
                "baseline_222_69": root_data["baseline_ref_audit"],
            },
        },
        "site_1b_junction_354_194_and_325_177": {
            "zones_near_354_194": _near_zones(354, 194, 24.0),
            "branches_near_354_194": _near_branches(354, 194, 16.0),
            "zones_near_325_177": _near_zones(325, 177, 24.0),
            "branches_near_325_177": _near_branches(325, 177, 16.0),
        },
        "site_1c_proximity_control_39_44_116_407_and_108_412": {
            "branches_near_112_410": _near_branches(112, 410, 18.0),
            "zones_near_112_410": _near_zones(112, 410, 22.0),
            "gaps_near_112_410": _near_gaps(112, 410, 26.0),
        },
        "site_2_B4_short_stem_242_27": {
            "zones_near_242_27": _near_zones(242, 27, 22.0),
            "absorbed_microstems_near_242_27": [
                {
                    "length_px": round(float(s["length_px"]), 2),
                    "mean_radius_px": round(float(s["mean_r"]), 2),
                    "reason": s.get("absorbed_reason", ""),
                    "node_a_xy": [int(s["node_a"][1]), int(s["node_a"][0])],
                    "node_b_xy": [int(s["node_b"][1]), int(s["node_b"][0])],
                }
                for s in topo_data["absorbed_microstems"]
                if np.hypot(s["pts_yx"][:, 1].mean() - 242.0, s["pts_yx"][:, 0].mean() - 27.0) <= 22.0
            ],
            "branches_near_242_27": _near_branches(242, 27, 16.0),
        },
        "spr_swaps_performed": topo_data["swaps_log"],
    }


def main() -> None:
    os.makedirs(OUT_V3, exist_ok=True)
    t0 = time.perf_counter()

    print("[1/7] Loading 63 DSA frames (strict frames/*.png isolation) & running v3 coarse-to-fine preprocessing...")
    frames, frame_ids = load_dsa_sequence(INPUT_ZIP)
    seq_data = preprocess_sequence_v3(frames)
    print(f"      Pre-contrast: {seq_data['pre_indices'][0]}..{seq_data['pre_indices'][-1]}, t_inj={seq_data['t_inj']}, sigma_bg={seq_data['sigma_bg']:.4f} [{time.perf_counter()-t0:.1f}s]")

    # Load baseline outputs (READ-ONLY) for comparison
    with open(os.path.join(BASE_OUT, "summary_metrics.json")) as f:
        base_summary = json.load(f)
    with open(os.path.join(BASE_OUT, "branch_confidence_report.csv")) as f:
        base_records = list(csv.DictReader(f))
    base_mask = np.load(os.path.join(BASE_OUT, "centerline_tree_mask_1px.npy"))
    base_conf = np.load(os.path.join(BASE_OUT, "centerline_tree_confidence_1px.npy"))
    base_bid = np.load(os.path.join(BASE_OUT, "branch_id_map.npy"))

    # STAGE A: Fixed t=52, Fusion-only (plug v3 quality-gated fusion into baseline tree/scoring code!)
    print("[2/7] Stage A: Fixed t=52, Fusion-only ablation (replacing plain median with quality-gated Tukey fusion)...")
    t_a0 = time.perf_counter()
    fusion_52 = compute_quality_gated_fusion(52, frames, seq_data, build_offsets=(-2, -1, 0, 1, 2), val_offsets=(-4, -3, 3, 4))
    # Build S_center compatible with baseline extract_branches_and_adjudicate
    s_v_a = fusion_52["S_vessel_fused_only"]
    lumen_a = s_v_a > 0.15
    if np.any(lumen_a):
        dtw = distance_transform_edt(lumen_a).astype(np.float32)
        dtmax = maximum_filter(dtw, size=11) + 1e-4
        cent_a = np.where(lumen_a, np.power(np.clip(dtw / dtmax, 0.15, 1.0), 1.3), 0.15)
    else:
        cent_a = np.full(s_v_a.shape, 0.15, dtype=np.float32)
    s_center_a = np.clip(s_v_a * (0.45 + 0.55 * cent_a), 0.0, 1.0).astype(np.float32)

    pix_a_compat = {
        "E_geom": fusion_52["E_geom"],
        "E_bolus": fusion_52["E_bolus"],
        "E_temp": fusion_52["E_temp"],
        "S_vessel": s_v_a,
        "S_center": s_center_a,
        "r_opt": fusion_52["r_opt"],
        "norm_anchors": fusion_52["norm_anchors"],
    }
    stage_a_res = baseline_extract_and_adjudicate(52, frames, seq_data, pix_a_compat)
    print(f"      Stage A done [{time.perf_counter()-t_a0:.1f}s]: 1px={stage_a_res['n_tree_pixels']}, CC={stage_a_res['n_connected_components']}, tau=({stage_a_res['tau_low']:.3f},{stage_a_res['tau_high']:.3f})")
    print("      Build neighbor weights @52:", [(s["nb"], s["mean_w_vessel"], f"zero={s['pct_zeroed_vessel']}%", s["flow_source"]) for s in fusion_52["build_stats"]])
    print("      Holdout val weights @52:   ", [(s["nb"], s["mean_w_vessel"], f"zero={s['pct_zeroed_vessel']}%", s["flow_source"]) for s in fusion_52["val_stats"]])

    # STAGE B: Fixed t=52, FULL v3 (Fusion + Border-free Root/Catheter + Pre-MST Junction Topology/SPR + Decoupled Scoring + Matched Null)
    print("[3/7] Stage B: Fixed t=52, Full v3 (MC TIC, border-free root, junction hypotheses, SPR swaps, decoupled scoring, matched 4-window null)...")
    t_b0 = time.perf_counter()
    mc_ts_52 = build_mc_time_series(52, seq_data, build_flows=fusion_52["build_flows"], step_stride=2)
    root_52 = detect_catheter_and_root_candidates(52, seq_data, fusion_52, mc_ts_52, baseline_ref_xy=(222, 69))
    topo_52 = build_and_optimize_centerline_tree(52, seq_data, fusion_52, mc_ts_52, root_52, use_fine_recall=True)
    score_52 = score_and_adjudicate_tree(52, frames, seq_data, fusion_52, mc_ts_52, root_52, topo_52, run_null_calibration=True)
    print(
        f"      Stage B done [{time.perf_counter()-t_b0:.1f}s]: root=({root_52['root_yx'][1]},{root_52['root_yx'][0]}) [{root_52['selected_candidate']['name']}], "
        f"1px={score_52['n_tree_pixels']}, CC={score_52['n_connected_components']}, logical_tree={score_52['is_logical_tree']}, "
        f"cross_dual={score_52['n_crossing_dual_nodes']}, swaps={len(topo_52['swaps_log'])}, "
        f"tau=({score_52['calibration']['tau_low']:.3f},{score_52['calibration']['tau_high']:.3f})"
    )

    # STAGE C: New Border-free Auto-Selected Keyframe (Stage C Full v3)
    print("[4/7] Stage C: Running v3 border-box-free motion-aware auto keyframe selection...")
    t_c0 = time.perf_counter()
    kf_v3 = select_max_info_keyframe_v3(frames, seq_data)
    t_auto = int(kf_v3["t_star"])
    top5_v3 = [(int(i), round(float(kf_v3["I_tree"][i]), 4)) for i in np.argsort(kf_v3["I_tree"])[::-1][:5]]
    print(f"      Auto-selected t*_v3={t_auto:02d}, top5={top5_v3}")

    if t_auto == 52:
        fusion_c, mc_ts_c, root_c, topo_c, score_c = fusion_52, mc_ts_52, root_52, topo_52, score_52
        print("      t*_v3 == 52: reusing exact Stage B computation for Stage C.")
    else:
        fusion_c = compute_quality_gated_fusion(t_auto, frames, seq_data, build_offsets=(-2, -1, 0, 1, 2), val_offsets=(-4, -3, 3, 4))
        mc_ts_c = build_mc_time_series(t_auto, seq_data, build_flows=fusion_c["build_flows"], step_stride=2)
        root_c = detect_catheter_and_root_candidates(t_auto, seq_data, fusion_c, mc_ts_c, baseline_ref_xy=(222, 69))
        topo_c = build_and_optimize_centerline_tree(t_auto, seq_data, fusion_c, mc_ts_c, root_c, use_fine_recall=True)
        score_c = score_and_adjudicate_tree(t_auto, frames, seq_data, fusion_c, mc_ts_c, root_c, topo_c, run_null_calibration=True)
        print(
            f"      Stage C @ t*={t_auto:02d} done [{time.perf_counter()-t_c0:.1f}s]: "
            f"root=({root_c['root_yx'][1]},{root_c['root_yx'][0]}), 1px={score_c['n_tree_pixels']}, "
            f"CC={score_c['n_connected_components']}, logical_tree={score_c['is_logical_tree']}"
        )

    # Save structured tables & JSONs for Stage B (primary fixed-52 v3) and Stage C summary
    print("[5/7] Writing explicit node/edge tables, branch CSV, junction hypotheses, root audit, suspicious-site audit, and ablation JSON...")
    audit_sites = _audit_suspicious_sites(topo_52, score_52, root_52)
    _write_csv(score_52["nodes_table"], os.path.join(OUT_V3, "nodes_table.csv"))
    _write_csv(score_52["edges_table"], os.path.join(OUT_V3, "edges_table.csv"))
    _write_csv(score_52["records"], os.path.join(OUT_V3, "branch_confidence_report_v3.csv"))
    if t_auto != 52:
        _write_csv(score_c["nodes_table"], os.path.join(OUT_V3, f"nodes_table_auto_t{t_auto:02d}.csv"))
        _write_csv(score_c["edges_table"], os.path.join(OUT_V3, f"edges_table_auto_t{t_auto:02d}.csv"))
        _write_csv(score_c["records"], os.path.join(OUT_V3, f"branch_confidence_report_auto_t{t_auto:02d}.csv"))

    with open(os.path.join(OUT_V3, "junction_hypotheses.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_zones": len(topo_52["zones"]),
                "n_absorbed_microstems": len(topo_52["absorbed_microstems"]),
                "swaps_log": topo_52["swaps_log"],
                "gap_candidates": topo_52["gap_candidates"],
                "zones": topo_52["zones"],
            },
            f, indent=2, ensure_ascii=False
        )

    with open(os.path.join(OUT_V3, "root_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected": root_52["selected_candidate"],
                "candidates": root_52["candidates"],
                "baseline_222_69_audit": root_52["baseline_ref_audit"],
                "catheter_entry_yx": root_52["catheter_entry_yx"],
                "catheter_tip_on_tstar": root_52["catheter_tip_on_tstar"],
                "first_bif_yx": root_52["first_bif_yx"],
                "emerg_centroid_yx": root_52["emerg_centroid_yx"],
                "emerg_dir_yx": root_52["emerg_dir_yx"],
                "pre_tip_yx": root_52["pre_tip_yx"],
            },
            f, indent=2, ensure_ascii=False
        )

    with open(os.path.join(OUT_V3, "suspicious_sites_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit_sites, f, indent=2, ensure_ascii=False)

    # Save exact 1-px NPY arrays (tree outside strictly 0.0!)
    np.save(os.path.join(OUT_V3, "centerline_tree_mask_1px.npy"), score_52["tree_1px_mask"])
    np.save(os.path.join(OUT_V3, "centerline_tree_confidence_1px.npy"), score_52["display_1px"])
    np.save(os.path.join(OUT_V3, "existence_score_1px.npy"), score_52["existence_1px"])
    np.save(os.path.join(OUT_V3, "link_score_1px.npy"), score_52["link_1px"])
    np.save(os.path.join(OUT_V3, "centering_score_1px.npy"), score_52["centering_1px"])
    np.save(os.path.join(OUT_V3, "branch_id_map.npy"), score_52["branch_id_map"])

    # Clean calibration dict for JSON (remove ndarrays)
    cal_52_json = {k: v for k, v in score_52["calibration"].items() if k not in ("null_scores", "null_scores_with_cath")}
    cal_c_json = {k: v for k, v in score_c["calibration"].items() if k not in ("null_scores", "null_scores_with_cath")}

    ablation = {
        "note": "Without independent ground truth, all scores are uncalibrated algorithmic scores (评分), NOT probabilities. Geometric invariants are separated strictly from authenticity evidence.",
        "baseline_f52": _summarize_stage(
            "Baseline (outputs/, t=52)", 52, base_records, base_mask, base_conf,
            {"n_connected_components": 1, "is_exact_acyclic_tree": True, "root_xy": [222, 69], "tau_low": base_summary["branch_adjudication"]["tau_low"], "tau_high": base_summary["branch_adjudication"]["tau_high"], "hard_floor_035": True}
        ),
        "stage_a_fusion_only_f52": _summarize_stage(
            "Stage A: Fusion-only (1) (t=52)", 52, stage_a_res["records_dicts"], stage_a_res["tree_1px_mask"], stage_a_res["C_centerline_1px"],
            {"n_connected_components": stage_a_res["n_connected_components"], "is_exact_acyclic_tree": stage_a_res["is_exact_tree"], "root_xy": [stage_a_res["root_yx"][1], stage_a_res["root_yx"][0]], "tau_low": stage_a_res["tau_low"], "tau_high": stage_a_res["tau_high"], "hard_floor_035": True}
        ),
        "stage_b_full_v3_f52": _summarize_stage(
            "Stage B: Full v3 (1+2+3+4) (t=52)", 52, score_52["records"], score_52["tree_1px_mask"], score_52["display_1px"],
            {"n_connected_components": score_52["n_connected_components"], "is_logical_acyclic_tree": score_52["is_logical_tree"], "n_crossing_dual_nodes": score_52["n_crossing_dual_nodes"], "root_xy": [root_52["root_yx"][1], root_52["root_yx"][0]], "n_spr_swaps": len(topo_52["swaps_log"]), "n_absorbed_microstems": len(topo_52["absorbed_microstems"]), "hard_floor_035": False, "calibration": cal_52_json}
        ),
        "stage_c_auto_keyframe_v3": _summarize_stage(
            f"Stage C: Full v3 Auto-Keyframe (t*={t_auto:02d})", t_auto, score_c["records"], score_c["tree_1px_mask"], score_c["display_1px"],
            {"n_connected_components": score_c["n_connected_components"], "is_logical_acyclic_tree": score_c["is_logical_tree"], "n_crossing_dual_nodes": score_c["n_crossing_dual_nodes"], "root_xy": [root_c["root_yx"][1], root_c["root_yx"][0]], "top5_auto_frames": top5_v3, "n_spr_swaps": len(topo_c["swaps_log"]), "hard_floor_035": False, "calibration": cal_c_json}
        ),
        "fusion_52_build_stats": fusion_52["build_stats"],
        "fusion_52_val_stats": fusion_52["val_stats"],
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(OUT_V3, "ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2, ensure_ascii=False)

    print("[6/7] Rendering v3 diagnostic figures & upgraded interactive HTML5 viewer...")
    f1 = os.path.join(OUT_V3, "01_ablation_f52_comparison.png")
    f2 = os.path.join(OUT_V3, "02_fusion_quality_and_weights.png")
    f3 = os.path.join(OUT_V3, "03_suspicious_sites_before_after.png")
    f4 = os.path.join(OUT_V3, "04_hero_centerline_tree_v3.png")
    f5 = os.path.join(OUT_V3, "05_root_and_calibration_diagnostics.png")
    f6 = os.path.join(OUT_V3, "06_evidence_and_tic_curves.png")
    html_v3 = os.path.join(OUT_V3, "interactive_confidence_viewer_v3.html")

    generate_ablation_comparison(frames, seq_data, base_mask, base_conf, stage_a_res["tree_1px_mask"], stage_a_res["C_centerline_1px"], score_52, score_c, t_auto, f1)
    generate_fusion_quality_figure(52, frames, seq_data, fusion_52, f2)
    generate_suspicious_sites_figure(frames, seq_data, base_mask, base_bid, base_records, score_52, topo_52, root_52, f3)
    generate_hero_v3_figure(52, seq_data, root_52, score_52, f4, OUT_V3, suffix="")
    if t_auto != 52:
        f4b = os.path.join(OUT_V3, f"04b_hero_auto_t{t_auto:02d}_v3.png")
        generate_hero_v3_figure(t_auto, seq_data, root_c, score_c, f4b, OUT_V3, suffix=f"Auto t*={t_auto:02d}")
    generate_root_and_calibration_figure(52, seq_data, root_52, score_52, f5)
    generate_tic_curves_figure(52, seq_data, score_52, f6)
    generate_interactive_viewer_v3(52, seq_data, fusion_52, root_52, topo_52, score_52, base_mask, html_v3)

    if os.path.isdir(ARTIFACT_DIR):
        for p in (f1, f2, f3, f4, f5, f6):
            shutil.copy2(p, os.path.join(ARTIFACT_DIR, "v3_" + os.path.basename(p)))

    print(f"[7/7] Complete in {time.perf_counter()-t0:.2f}s! Summary:")
    print(json.dumps(ablation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
