"""CLI runner for the zero-segmentation-model coronary DSA vessel confidence system."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from typing import Dict

import numpy as np

from pipeline import (
    compute_pixel_confidence,
    extract_branches_and_adjudicate,
    load_dsa_sequence,
    preprocess_sequence,
    select_max_info_keyframe,
)
from visualize import (
    generate_enhancement_comparison,
    generate_evidence_and_branch_adjudication,
    generate_hero_progressive_overlay,
    generate_interactive_html_viewer,
    generate_keyframe_selection_analysis,
)

DEFAULT_ARTIFACT_DIR = ''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DSA vessel enhancement & confidence pipeline.")
    parser.add_argument("--input", required=True, help="Path to DSA zip archive or frames directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for output data and figures.")
    parser.add_argument(
        "--artifact-dir",
        default=DEFAULT_ARTIFACT_DIR,
        help="Optional conversation artifact directory to copy report PNG figures into.",
    )
    return parser.parse_args()


def _write_frame_scores_csv(kf_data: Dict[str, object], frame_ids, out_path: str) -> None:
    fields = [
        "frame_idx",
        "frame_id",
        "I_tree",
        "M_topology",
        "M_entropy",
        "Phi_complete",
        "Q_sharp",
        "L_skel_total",
        "L_lcc",
        "N_bif",
        "motion",
        "acutance",
        "vascular_mass",
        "S_prox_norm",
        "S_dist_norm",
        "R_conn",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for t, fid in enumerate(frame_ids):
            writer.writerow(
                [
                    t,
                    fid,
                    f"{float(kf_data['I_tree'][t]):.5f}",
                    f"{float(kf_data['M_topology'][t]):.5f}",
                    f"{float(kf_data['M_entropy'][t]):.5f}",
                    f"{float(kf_data['Phi_complete'][t]):.5f}",
                    f"{float(kf_data['Q_sharp'][t]):.5f}",
                    f"{float(kf_data['L_skel_total'][t]):.1f}",
                    f"{float(kf_data['L_lcc'][t]):.1f}",
                    int(kf_data["N_bif"][t]),
                    f"{float(kf_data['motion'][t]):.5f}",
                    f"{float(kf_data['acutance'][t]):.5f}",
                    f"{float(kf_data['vascular_mass'][t]):.2f}",
                    f"{float(kf_data['S_prox_norm'][t]):.5f}",
                    f"{float(kf_data['S_dist_norm'][t]):.5f}",
                    f"{float(kf_data['R_conn'][t]):.5f}",
                ]
            )


def _write_branch_csv(records_dicts, out_path: str) -> None:
    if not records_dicts:
        return
    fieldnames = list(records_dicts[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records_dicts)


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.perf_counter()

    print(f"[1/6] Loading DSA frames from: {args.input}")
    frames, frame_ids = load_dsa_sequence(args.input)
    print(f"      Loaded {frames.shape[0]} frames, shape={frames.shape[1:]}, dtype={frames.dtype}")

    print("[2/6] Running Beer-Lambert log-attenuation, Bilateral+CLAHE+Unsharp, top-hat & respiratory-matched subtraction...")
    seq_data = preprocess_sequence(frames)
    t_bg = time.perf_counter()
    print(
        f"      Pre-contrast baseline: {seq_data['pre_indices'][0]}..{seq_data['pre_indices'][-1]} "
        f"(t_inj={seq_data['t_inj']}, sigma_bg={seq_data['sigma_bg']:.4f}, clear={seq_data['has_clear_baseline']}) "
        f"[{t_bg - t0:.1f}s]"
    )

    print("[3/6] Evaluating 63-frame coronary tree information content I_tree(t)...")
    kf_data = select_max_info_keyframe(frames, seq_data)
    t_star = int(kf_data["t_star"])
    t_kf = time.perf_counter()
    top5 = np.argsort(kf_data["I_tree"])[::-1][:5]
    print(
        f"      Selected keyframe t*={t_star:02d} (id={frame_ids[t_star]}), I_tree={kf_data['I_tree'][t_star]:.4f}, "
        f"L_lcc={kf_data['L_lcc'][t_star]:.0f} px, N_bif={kf_data['N_bif'][t_star]} [{t_kf - t_bg:.1f}s]"
    )
    print("      Top-5 frames:", [(int(i), round(float(kf_data["I_tree"][i]), 4)) for i in top5])

    print("[4/6] Computing 7-frame MC super-enhanced vesselness & medial-axis centerness...")
    pix_data = compute_pixel_confidence(t_star, frames, seq_data, window_half=3)
    t_px = time.perf_counter()
    print(f"      Super-enhanced evidence computed [{t_px - t_kf:.1f}s]")

    print("[5/6] Assembling single connected rooted coronary centerline tree & bottom-up leaf adjudication...")
    branch_data = extract_branches_and_adjudicate(t_star, frames, seq_data, pix_data)
    t_br = time.perf_counter()

    recs = branch_data["records"]
    counts = {
        "CONFIRMED_VESSEL": sum(1 for r in recs if r.verdict == "CONFIRMED_VESSEL"),
        "PROBABLE_DISTAL_VESSEL": sum(1 for r in recs if r.verdict == "PROBABLE_DISTAL_VESSEL"),
        "REJECTED_ARTIFACT": sum(1 for r in recs if r.verdict == "REJECTED_ARTIFACT"),
        "EXCLUDED_CATHETER": sum(1 for r in recs if r.verdict == "EXCLUDED_CATHETER"),
    }
    print(
        f"      Tree invariants: CC={branch_data['n_connected_components']}, exact_tree={branch_data['is_exact_tree']}, "
        f"tree_1px={branch_data['n_tree_pixels']} px, off_tree_max={branch_data['off_tree_max_conf']:.6f}, "
        f"root={branch_data['root_yx']}"
    )
    print(
        f"      Total branches: {len(recs)} | {counts} | "
        f"null q95={branch_data['q95_null']:.3f}, q99={branch_data['q99_null']:.3f} -> "
        f"tau_low={branch_data['tau_low']:.3f}, tau_high={branch_data['tau_high']:.3f} [{t_br - t_px:.1f}s]"
    )

    # Save numerical artifacts
    _write_frame_scores_csv(kf_data, frame_ids, os.path.join(args.output_dir, "frame_information_scores.csv"))
    _write_branch_csv(branch_data["records_dicts"], os.path.join(args.output_dir, "branch_confidence_report.csv"))
    c_tree = branch_data["C_centerline_1px"]
    tree_mask = branch_data["tree_1px_mask"]
    np.save(os.path.join(args.output_dir, "centerline_tree_confidence_1px.npy"), c_tree)
    np.save(os.path.join(args.output_dir, "pixel_confidence.npy"), c_tree)
    np.save(os.path.join(args.output_dir, "joint_adjudicated_confidence.npy"), c_tree)
    np.save(os.path.join(args.output_dir, "branch_id_map.npy"), branch_data["branch_id_map"])
    np.save(os.path.join(args.output_dir, "centerline_tree_mask_1px.npy"), tree_mask)

    on_tree_vals = c_tree[tree_mask]
    off_tree_vals = c_tree[~tree_mask]
    summary = {
        "input_path": args.input,
        "num_frames": int(frames.shape[0]),
        "frame_shape": [int(frames.shape[1]), int(frames.shape[2])],
        "pre_contrast_indices": seq_data["pre_indices"],
        "t_injection_onset": int(seq_data["t_inj"]),
        "sigma_bg": round(float(seq_data["sigma_bg"]), 5),
        "selected_keyframe_idx": t_star,
        "selected_keyframe_id": frame_ids[t_star],
        "top5_frames": [{"idx": int(i), "I_tree": round(float(kf_data["I_tree"][i]), 4)} for i in top5],
        "keyframe_metrics": {
            "I_tree": round(float(kf_data["I_tree"][t_star]), 4),
            "M_topology": round(float(kf_data["M_topology"][t_star]), 4),
            "M_entropy": round(float(kf_data["M_entropy"][t_star]), 4),
            "Phi_complete": round(float(kf_data["Phi_complete"][t_star]), 4),
            "Q_sharp": round(float(kf_data["Q_sharp"][t_star]), 4),
            "L_lcc_px": round(float(kf_data["L_lcc"][t_star]), 1),
            "L_skel_total_px": round(float(kf_data["L_skel_total"][t_star]), 1),
            "N_bif": int(kf_data["N_bif"][t_star]),
        },
        "centerline_tree_invariants": {
            "root_yx": [int(branch_data["root_yx"][0]), int(branch_data["root_yx"][1])],
            "n_connected_components": int(branch_data["n_connected_components"]),
            "is_exact_acyclic_tree": bool(branch_data["is_exact_tree"]),
            "n_centerline_pixels_1px": int(branch_data["n_tree_pixels"]),
            "off_tree_max_confidence": float(np.max(off_tree_vals)) if off_tree_vals.size else 0.0,
            "off_tree_nonzero_count": int(np.sum(off_tree_vals > 0.0)),
            "on_tree_min_confidence": round(float(np.min(on_tree_vals)), 4),
            "on_tree_median_confidence": round(float(np.median(on_tree_vals)), 4),
            "on_tree_p95_confidence": round(float(np.percentile(on_tree_vals, 95.0)), 4),
            "on_tree_max_confidence": round(float(np.max(on_tree_vals)), 4),
        },
        "branch_adjudication": {
            "total_candidates": len(recs),
            "counts": counts,
            "confirmed_total_length_px": round(
                sum(r.length_px for r in recs if r.verdict == "CONFIRMED_VESSEL"), 1
            ),
            "probable_distal_total_length_px": round(
                sum(r.length_px for r in recs if r.verdict == "PROBABLE_DISTAL_VESSEL"), 1
            ),
            "rejected_total_length_px": round(
                sum(r.length_px for r in recs if r.verdict == "REJECTED_ARTIFACT"), 1
            ),
            "catheter_total_length_px": round(
                sum(r.length_px for r in recs if r.verdict == "EXCLUDED_CATHETER"), 1
            ),
            "null_branch_count": int(branch_data["null_scores"].size),
            "null_q95": round(float(branch_data["q95_null"]), 4),
            "null_q99": round(float(branch_data["q99_null"]), 4),
            "tau_low": round(float(branch_data["tau_low"]), 4),
            "tau_high": round(float(branch_data["tau_high"]), 4),
        },
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }

    print("[6/6] Rendering high-resolution centerline tree figures & interactive HTML5 viewer...")
    fig1 = os.path.join(args.output_dir, "01_vessel_enhancement_comparison.png")
    fig2 = os.path.join(args.output_dir, "02_keyframe_selection_analysis.png")
    fig3 = os.path.join(args.output_dir, "03_keyframe_progressive_confidence_overlay.png")
    fig4 = os.path.join(args.output_dir, "04_evidence_and_branch_adjudication.png")
    ov512 = os.path.join(args.output_dir, "keyframe_overlay_512.png")
    ov1px512 = os.path.join(args.output_dir, "keyframe_centerline_overlay_1px_512.png")
    mask1px512 = os.path.join(args.output_dir, "centerline_tree_mask_1px.png")
    hm512 = os.path.join(args.output_dir, "pixel_confidence_heatmap_512.png")
    html_out = os.path.join(args.output_dir, "interactive_confidence_viewer.html")

    generate_enhancement_comparison(t_star, frames, seq_data, pix_data, fig1)
    generate_keyframe_selection_analysis(frames, seq_data, kf_data, fig2)
    generate_hero_progressive_overlay(
        t_star, frames, seq_data, branch_data, fig3, ov512, ov1px512, mask1px512, hm512
    )
    generate_evidence_and_branch_adjudication(t_star, frames, seq_data, pix_data, branch_data, fig4)
    generate_interactive_html_viewer(t_star, frames, seq_data, pix_data, branch_data, html_out)

    if args.artifact_dir and os.path.isdir(args.artifact_dir):
        for p in (fig1, fig2, fig3, fig4):
            shutil.copy2(p, os.path.join(args.artifact_dir, os.path.basename(p)))

    summary["total_runtime_sec"] = round(time.perf_counter() - t0, 2)
    with open(os.path.join(args.output_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Done in {summary['total_runtime_sec']:.2f}s. Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
