"""Visualization & interactive HTML5 viewer for v3 coronary centerline tree & ablations."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors, font_manager
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image


def configure_cjk_font() -> str:
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    ):
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            prop = font_manager.FontProperties(fname=path)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    return "sans-serif"


def _prog_cmap():
    base = plt.get_cmap("turbo")
    return colors.LinearSegmentedColormap.from_list("prog_v3", base(np.linspace(0.06, 0.97, 256)))


def _norm_disp(img: np.ndarray, lo_p: float = 0.5, hi_p: float = 99.5) -> np.ndarray:
    lo = float(np.percentile(img, lo_p))
    hi = float(np.percentile(img, hi_p))
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _poly_lc(polys: List[Dict[str, object]], key: str, cmap_obj, lw: float = 2.0, alpha: float = 0.98) -> LineCollection:
    segs, vals = [], []
    for it in polys:
        pts_yx = np.asarray(it["pts_yx"], dtype=np.float32)
        if pts_yx.shape[0] < 2:
            continue
        xy = pts_yx[:, ::-1]
        s = np.stack([xy[:-1], xy[1:]], axis=1)
        arr = np.asarray(it[key], dtype=np.float32)
        if arr.ndim == 0 or arr.size == 1:
            v = np.full(s.shape[0], float(arr), dtype=np.float32)
        else:
            v = 0.5 * (arr[:-1] + arr[1:])
        segs.append(s)
        vals.append(v)
    if not segs:
        return LineCollection([], cmap=cmap_obj, norm=colors.Normalize(vmin=0.0, vmax=1.0))
    lc = LineCollection(
        np.concatenate(segs, axis=0),
        cmap=cmap_obj,
        norm=colors.Normalize(vmin=0.0, vmax=1.0),
        linewidths=lw,
        capstyle="round",
        joinstyle="round",
        alpha=alpha,
        zorder=4,
    )
    lc.set_array(np.concatenate(vals, axis=0))
    return lc


def generate_ablation_comparison(
    frames: np.ndarray,
    seq_data: Dict[str, object],
    base_mask: np.ndarray,
    base_conf: np.ndarray,
    stage_a_mask: np.ndarray,
    stage_a_conf: np.ndarray,
    stage_b: Dict[str, object],
    stage_c: Dict[str, object],
    t_auto: int,
    out_path: str,
) -> None:
    """Figure 1: Side-by-side ablation (Baseline vs Stage A Fusion-only vs Stage B Full v3 @52 vs Stage C Auto)."""
    configure_cjk_font()
    cm_p = _prog_cmap()
    gray52 = _norm_disp(seq_data["I_clahe"][52])
    gray_auto = _norm_disp(seq_data["I_clahe"][t_auto])

    def _overlay_1px_dil(gray, mask, conf):
        rgb = np.stack([gray * 0.85] * 3, axis=-1).astype(np.float32)
        # Slightly thicken 1px purely for small-panel legibility (keeping matrix 1px!)
        import cv2
        m_d = cv2.dilate(mask.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        c_d = cv2.dilate(conf.astype(np.float32), np.ones((2, 2), np.uint8))
        cols = cm_p(np.clip(c_d[m_d], 0.0, 1.0))[..., :3]
        rgb[m_d] = cols
        return rgb

    fig = plt.figure(figsize=(17.6, 5.6), dpi=190, facecolor="#0c1016")
    gs = GridSpec(1, 5, width_ratios=[1, 1, 1, 1, 0.05], wspace=0.06, left=0.02, right=0.94, top=0.73, bottom=0.06)

    panels = [
        (_overlay_1px_dil(gray52, base_mask, base_conf), "基线 Baseline (t=52)", f"px={int(base_mask.sum())} | 硬下限0.35\n全确认46段 | 根(222,69)"),
        (_overlay_1px_dil(gray52, stage_a_mask, stage_a_conf), "Stage A: 仅改融合 ① (t=52)", f"px={int(stage_a_mask.sum())} | 质量加权Tukey\n旧构树/旧评分对照"),
        (_overlay_1px_dil(gray52, stage_b["tree_1px_mask"], stage_b["display_1px"]), "Stage B: 全量v3 ①②③④ (t=52)", f"px={stage_b['n_tree_pixels']} | 无硬下限 | 双重节点={stage_b['n_crossing_dual_nodes']}\n存在中位={np.median([r['existence_score'] for r in stage_b['records'] if r['in_final_tree']]):.3f}"),
        (_overlay_1px_dil(gray_auto, stage_c["tree_1px_mask"], stage_c["display_1px"]), f"Stage C: v3自动选帧 (t*={t_auto:02d})", f"px={stage_c['n_tree_pixels']} | CC={stage_c['n_connected_components']} | 树={stage_c['is_logical_tree']}\n树外最大={stage_c['off_tree_max_conf']:.1f}"),
    ]

    for i, (img, title, sub) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.set_title(title, color="#f8fafc", fontsize=11.0, fontweight="bold", pad=28)
        ax.text(0.5, 1.015, sub, transform=ax.transAxes, ha="center", va="bottom", color="#94a3b8", fontsize=8.0)
        ax.axis("off")

    cax = fig.add_subplot(gs[0, 4])
    sm = cm.ScalarMappable(cmap=cm_p, norm=colors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("中心线综合评分 [0, 1]（树外严格=0）", color="#e2e8f0", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=8.5)
    plt.setp(cb.ax.get_yticklabels(), color="#e2e8f0")
    cb.outline.set_edgecolor("#475569")

    fig.suptitle("消融对比：基线 vs 仅改融合 ① vs 全量 v3 (t=52) vs 新自动选帧", color="#ffffff", fontsize=14.5, fontweight="bold", y=0.94)
    fig.savefig(out_path, dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_fusion_quality_figure(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 2: Per-frame neighbor quality weights, N_eff, fallback mask, and zoom comparison."""
    configure_cjk_font()
    enh = fusion_data["enhancement_details"]
    all_stats = sorted(fusion_data["build_stats"] + fusion_data["val_stats"], key=lambda d: d["nb"])

    fig = plt.figure(figsize=(17.2, 8.8), dpi=190, facecolor="#0e1116")
    gs = GridSpec(2, 4, height_ratios=[1.0, 1.08], hspace=0.30, wspace=0.14, left=0.04, right=0.97, top=0.88, bottom=0.07)

    # Top-left 2 cols: Neighbor frame weight bar chart + FB p90 / disp p90
    ax_w = fig.add_subplot(gs[0, :2])
    ax_w.set_facecolor("#151a22")
    xs = np.arange(len(all_stats))
    lbls = [f"{s['nb']}\n({'KF' if s['role']=='keyframe' else ('B' if s['role']=='build' else 'V')})" for s in all_stats]
    mw_v = [s["mean_w_vessel"] for s in all_stats]
    bar_cols = ["#f43f5e" if s["role"] == "keyframe" else ("#38bdf8" if s["role"] == "build" else "#a78bfa") for s in all_stats]
    bars = ax_w.bar(xs, mw_v, color=bar_cols, alpha=0.88, edgecolor="#e2e8f0", linewidth=0.5)
    for b_rect, s in zip(bars, all_stats):
        ax_w.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            b_rect.get_height() + 0.025,
            f"{s['mean_w_vessel']:.2f}\n(零:{s['pct_zeroed_vessel']:.0f}%)",
            ha="center",
            va="bottom",
            color="#e2e8f0",
            fontsize=6.8,
        )
    ax_w.set_xticks(xs)
    ax_w.set_xticklabels(lbls, color="#cbd5e1", fontsize=8.5)
    ax_w.set_ylim(0.0, 1.25)
    ax_w.set_ylabel("血管区平均质量权重 w_nb", color="#e2e8f0", fontsize=9.5)
    ax_w.set_title("构树窗 (B) 与独立验证窗 (V) 邻帧权重及坏帧归零比例", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    ax_w.grid(True, axis="y", color="#263140", lw=0.6)
    ax_w.tick_params(colors="#cbd5e1", labelsize=8.5)

    # Top-col 2: N_eff spatial support map
    ax_n = fig.add_subplot(gs[0, 2])
    im_n = ax_n.imshow(fusion_data["n_eff"], cmap="viridis", vmin=0.0, vmax=max(2.0, float(np.max(fusion_data["n_eff"]))))
    ax_n.set_title("有效邻帧支持度 N_eff(x, y)", color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    ax_n.axis("off")
    cb = fig.colorbar(im_n, ax=ax_n, fraction=0.045, pad=0.02)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=7.5)

    # Top-col 3: Keyframe fallback uncertain mask
    ax_f = fig.add_subplot(gs[0, 3])
    gray = _norm_disp(seq_data["I_clahe"][t_star])
    rgb_fb = np.stack([gray * 0.72] * 3, axis=-1)
    fb_m = fusion_data["fallback_mask"]
    rgb_fb[fb_m] = rgb_fb[fb_m] * 0.35 + np.array([0.98, 0.45, 0.15]) * 0.65
    ax_f.imshow(rgb_fb)
    pct_fb = float(np.mean(fb_m) * 100.0)
    ax_f.set_title(f"支持不足回退关键帧区 ({pct_fb:.1f}%)", color="#f8fafc", fontsize=10.6, fontweight="bold", pad=8)
    ax_f.axis("off")

    # Bottom row: Zoomed comparison on distal/diagonal crossing region (x:175..345, y:160..325)
    from project_config import require_field
    (x0, x1, y0, y1) = require_field('views')['v3_context']
    zoom_specs = [
        (_norm_disp(seq_data["D_reg"][t_star][y0:y1, x0:x1], 2, 99.5), "gray", f"单帧减影 t={t_star:02d} (含量子噪点)"),
        (_norm_disp(enh["unweighted_med_d"][y0:y1, x0:x1], 2, 99.5), "gray", "基线普通中值 [-3..+3] (错位/拖影)"),
        (_norm_disp(fusion_data["mc_d"][y0:y1, x0:x1], 2, 99.5), "gray", "v3 质量加权 Tukey 融合 (坏帧归零)"),
        (np.clip(fusion_data["E_geom_fine"][y0:y1, x0:x1], 0, 1), "magma", "v3 细支保真脊线增强 (E_geom_fine)"),
    ]
    for col, (zimg, cm_name, ztitle) in enumerate(zoom_specs):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(zimg, cmap=cm_name, vmin=0.0, vmax=1.0)
        ax.set_title(ztitle, color="#f8fafc", fontsize=10.2, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(f"阶段 ① 质量门控多帧稳健融合诊断（关键帧 t*={t_star:02d}，构树与验证分帧）", color="#ffffff", fontsize=14.5, fontweight="bold", y=0.95)
    fig.savefig(out_path, dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


def _draw_directed_arrows(ax, pts_yx: np.ndarray, color: str, lw: float = 1.6, step_px: int = 24):
    """Plot directed centerline with small parent->child orientation arrowheads."""
    if pts_yx.shape[0] < 2:
        return
    ax.plot(pts_yx[:, 1], pts_yx[:, 0], color=color, lw=lw, solid_capstyle="round", alpha=0.95, zorder=4)
    if pts_yx.shape[0] >= 12:
        mid_idxs = list(range(step_px // 2, pts_yx.shape[0] - 4, step_px))
        if not mid_idxs:
            mid_idxs = [pts_yx.shape[0] // 2]
        for idx in mid_idxs[:2]:
            p0 = pts_yx[max(0, idx - 2)]
            p1 = pts_yx[min(pts_yx.shape[0] - 1, idx + 2)]
            dy, dx = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            if abs(dx) + abs(dy) > 0.5:
                ax.annotate(
                    "",
                    xy=(p1[1], p1[0]),
                    xytext=(p0[1], p0[0]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.0, mutation_scale=8.5),
                    zorder=5,
                )


def generate_suspicious_sites_figure(
    frames: np.ndarray,
    seq_data: Dict[str, object],
    base_mask: np.ndarray,
    base_bid: np.ndarray,
    base_records: List[Dict[str, object]],
    v3_score_data: Dict[str, object],
    v3_topo_data: Dict[str, object],
    v3_root_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 3: Zoomed before/after audit of ALL user-flagged suspicious sites across neighbor frames."""
    configure_cjk_font()
    from project_config import require_field
    sites = require_field('views')['v3_sites']
    col_names = ["邻帧 t=51 (t*-1)", "关键帧 t=52", "邻帧 t=53 (t*+1)", "坏帧 t=55 (大位移)", "基线中心线+方向", "v3 中心树+方向+交汇区"]

    fig, axes = plt.subplots(len(sites), len(col_names), figsize=(19.2, 13.0), dpi=175, facecolor="#0e1116")
    plt.subplots_adjust(left=0.045, right=0.985, top=0.91, bottom=0.03, hspace=0.14, wspace=0.05)

    # Palette for distinct visual branch coloring
    pal = ["#38bdf8", "#facc15", "#34d399", "#fb7185", "#c084fc", "#fb923c", "#2dd4bf", "#a3e635"]

    for r_i, (title_r, x0, x1, y0, y1, markers) in enumerate(sites):
        for c_i, cname in enumerate(col_names):
            ax = axes[r_i, c_i]
            if c_i < 4:
                t_idx = [51, 52, 53, 55][c_i]
                img = _norm_disp(seq_data["I_clahe"][t_idx][y0:y1, x0:x1])
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                for mx, my, mlbl in markers:
                    ax.scatter([mx - x0], [my - y0], s=32, facecolors="none", edgecolors="#38bdf8", lw=1.0)
            elif c_i == 4:
                # Baseline overlay + color by branch id
                img = _norm_disp(seq_data["I_clahe"][52][y0:y1, x0:x1])
                rgb = np.stack([img * 0.78] * 3, axis=-1)
                sub_m = base_mask[y0:y1, x0:x1]
                sub_b = base_bid[y0:y1, x0:x1]
                for b_val in np.unique(sub_b[sub_m]):
                    if b_val == 0:
                        continue
                    c_hex = pal[int(b_val) % len(pal)]
                    rgb[sub_b == b_val] = colors.to_rgb(c_hex)
                ax.imshow(rgb, interpolation="nearest")
                for mx, my, mlbl in markers:
                    ax.scatter([mx - x0], [my - y0], s=42, facecolors="none", edgecolors="white", lw=1.1)
                    ax.text(mx - x0 + 3, my - y0 - 3, mlbl, color="white", fontsize=6.5, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.1", facecolor="#000", alpha=0.65, lw=0))
            else:
                # v3 overlay: surviving directed polylines + root + junction zone circles
                img = _norm_disp(seq_data["I_clahe"][52][y0:y1, x0:x1])
                ax.imshow(img * 0.76, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                # Draw junction zones overlapping ROI
                for z in v3_topo_data["zones"]:
                    zx, zy = z["centroid_xy"]
                    if x0 - 10 <= zx <= x1 + 10 and y0 - 10 <= zy <= y1 + 10:
                        wtype = z["winner"]["type"]
                        zc = "#22d3ee" if wtype == "crossing_pair" else ("#facc15" if z["ambiguity_flag"] else "#94a3b8")
                        circ = plt.Circle((zx - x0, zy - y0), z["radius_px"], fill=False, edgecolor=zc, linestyle=":", lw=1.0, alpha=0.85)
                        ax.add_patch(circ)
                        tag = f"J{z['junction_id']}:{'X' if wtype=='crossing_pair' else ('B' if 'bif' in wtype else 'A')}"
                        ax.text(zx - x0, zy - y0 - z["radius_px"] - 1.5, tag, color=zc, fontsize=5.8, ha="center", fontweight="bold")
                # Draw v3 directed branches intersecting ROI
                for it in v3_score_data["surviving_polylines"]:
                    pts = np.asarray(it["pts_yx"], dtype=np.float32)
                    in_roi = (pts[:, 1] >= x0 - 5) & (pts[:, 1] <= x1 + 5) & (pts[:, 0] >= y0 - 5) & (pts[:, 0] <= y1 + 5)
                    if not np.any(in_roi):
                        continue
                    pts_shift = np.stack([pts[:, 0] - y0, pts[:, 1] - x0], axis=1)
                    col_b = pal[int(it["branch_id"]) % len(pal)]
                    _draw_directed_arrows(ax, pts_shift, color=col_b, lw=1.6, step_px=34)
                # Mark v3 root if inside ROI
                ry, rx = v3_root_data["root_yx"]
                if x0 <= rx <= x1 and y0 <= ry <= y1:
                    ax.scatter([rx - x0], [ry - y0], s=60, facecolors="none", edgecolors="#f43f5e", lw=1.8, zorder=7)
                    ax.text(rx - x0 + 4, ry - y0 + 8, "v3根", color="#fb7185", fontsize=6.5, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.1", facecolor="#000", alpha=0.72, lw=0), zorder=8)
                for mx, my, mlbl in markers:
                    ax.scatter([mx - x0], [my - y0], s=32, facecolors="none", edgecolors="white", lw=0.9, alpha=0.8)
                ax.set_xlim(-0.5, (x1 - x0) - 0.5)
                ax.set_ylim((y1 - y0) - 0.5, -0.5)

            if r_i == 0:
                ax.set_title(cname, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
            if c_i == 0:
                ax.set_ylabel(title_r, color="#f8fafc", fontsize=8.8, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("用户指定疑点局部放大对照（原图邻帧 / 坏帧 / 基线中心线 vs v3 交汇区与有向中心树）", color="#ffffff", fontsize=14.5, fontweight="bold", y=0.96)
    fig.savefig(out_path, dpi=175, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_hero_v3_figure(
    t_star: int,
    seq_data: Dict[str, object],
    root_data: Dict[str, object],
    score_data: Dict[str, object],
    out_hero_path: str,
    out_dir: str,
    suffix: str = "",
) -> None:
    """Figure 4: Hero progressive centerline tree + 3 strictly decoupled score mini-panels (NO 0.35 floor)."""
    configure_cjk_font()
    cm_p = _prog_cmap()
    gray = _norm_disp(seq_data["I_clahe"][t_star])
    h, w = gray.shape
    surv = score_data["surviving_polylines"]
    ry, rx = root_data["root_yx"]

    if suffix == "":
        # Save exact 1-px matrices & borderless PNGs (tree outside strictly 0.0!)
        tmask = score_data["tree_1px_mask"]
        d1px = score_data["display_1px"]
        Image.fromarray((tmask.astype(np.uint8) * 255), mode="L").save(os.path.join(out_dir, "centerline_tree_mask_1px.png"))
        base_rgb = np.stack([gray * 0.90] * 3, axis=-1).astype(np.float32)
        heat_rgb = np.zeros((h, w, 3), dtype=np.float32)
        ov1 = base_rgb.copy()
        if np.any(tmask):
            cols = cm_p(np.clip(d1px[tmask], 0.0, 1.0))[..., :3].astype(np.float32)
            heat_rgb[tmask] = cols
            ov1[tmask] = cols
        Image.fromarray(np.round(heat_rgb * 255.0).astype(np.uint8)).save(os.path.join(out_dir, "pixel_confidence_heatmap_512.png"))
        Image.fromarray(np.round(ov1 * 255.0).astype(np.uint8)).save(os.path.join(out_dir, "keyframe_centerline_overlay_1px_512.png"))

        fig_s = plt.figure(figsize=(5.12, 5.12), dpi=100, facecolor="#000")
        ax_s = fig_s.add_axes([0, 0, 1, 1])
        ax_s.imshow(gray * 0.90, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax_s.add_collection(_poly_lc(surv, "display", cm_p, lw=2.0))
        ax_s.set_xlim(-0.5, w - 0.5)
        ax_s.set_ylim(h - 0.5, -0.5)
        ax_s.axis("off")
        fig_s.savefig(os.path.join(out_dir, "keyframe_overlay_512.png"), dpi=100, pad_inches=0)
        plt.close(fig_s)

    fig = plt.figure(figsize=(17.6, 8.2), dpi=190, facecolor="#0b0f14")
    gs = GridSpec(2, 4, width_ratios=[1.55, 1.55, 1.0, 0.08], height_ratios=[1.0, 1.0], wspace=0.06, hspace=0.14, left=0.02, right=0.94, top=0.83, bottom=0.04)

    # Big left: keyframe clean
    ax_l = fig.add_subplot(gs[:, 0])
    ax_l.imshow(gray, cmap="gray", vmin=0, vmax=1)
    ax_l.set_title(f"关键帧增强视图 (t*={t_star:02d})", color="#f8fafc", fontsize=12, fontweight="bold", pad=8)
    ax_l.axis("off")

    # Big mid: hero progressive centerline tree (display_score, no 0.35 floor!)
    ax_m = fig.add_subplot(gs[:, 1])
    ax_m.imshow(gray * 0.88, cmap="gray", vmin=0, vmax=1)
    ax_m.add_collection(_poly_lc(surv, "display", cm_p, lw=2.0))
    ax_m.scatter([rx], [ry], s=60, facecolors="none", edgecolors="#ffffff", lw=1.8, zorder=6)
    ax_m.scatter([rx], [ry], s=18, c="#f43f5e", zorder=7)
    ax_m.annotate(
        f"v3 根 ({rx},{ry})",
        xy=(rx, ry),
        xytext=(max(10, rx - 78), max(16, ry - 20)),
        color="#ffffff",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#fb7185", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#fb7185", lw=1.0),
        zorder=8,
    )
    ax_m.set_xlim(-0.5, w - 0.5)
    ax_m.set_ylim(h - 0.5, -0.5)
    ax_m.set_title("唯一连通有根中心树渐进评分 (树外严格=0)", color="#f8fafc", fontsize=12, fontweight="bold", pad=8)
    ax_m.axis("off")

    # Right stacked 3 decoupled score maps (actually 2 rows + overlay inset — wait put 3 in right column via GridSpec!)
    gs_r = gs[:, 2].subgridspec(3, 1, hspace=0.14)
    for idx_k, (key_name, label_k) in enumerate(
        [("existence", "血管存在评分 (Existence)"), ("link", "父子连接评分 (Link)"), ("centering", "中心定位评分 (Centering)")]
    ):
        ax_k = fig.add_subplot(gs_r[idx_k, 0])
        ax_k.imshow(gray * 0.65, cmap="gray", vmin=0, vmax=1)
        ax_k.add_collection(_poly_lc(surv, key_name, cm_p, lw=1.7))
        ax_k.set_xlim(-0.5, w - 0.5)
        ax_k.set_ylim(h - 0.5, -0.5)
        ax_k.set_title(label_k, color="#e2e8f0", fontsize=9.3, fontweight="bold", pad=4)
        ax_k.axis("off")

    cax = fig.add_subplot(gs[:, 3])
    sm = cm.ScalarMappable(cmap=cm_p, norm=colors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("评分 [0, 1]（无 0.35 硬下限，非概率）", color="#e2e8f0", fontsize=10.5, labelpad=8)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=9)
    plt.setp(cb.ax.get_yticklabels(), color="#e2e8f0")
    cb.outline.set_edgecolor("#475569")

    recs = [r for r in score_data["records"] if r["in_final_tree"]]
    n_c = sum(1 for r in recs if r["verdict"] == "CONFIRMED_VESSEL")
    n_u = sum(1 for r in recs if r["verdict"] == "UNCERTAIN_OR_LOW_CONTRAST")
    n_w = sum(1 for r in recs if r["verdict"] == "WEAK_BRIDGE_STRUCTURAL")
    n_rj = sum(1 for r in score_data["records"] if r["verdict"] == "REJECTED_ARTIFACT")
    fig.suptitle(
        f"冠脉 DSA v3 中心树解耦评分图 (t*={t_star:02d}{(' · ' + suffix) if suffix else ''})",
        color="#ffffff",
        fontsize=15,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.48,
        0.885,
        f"CC={score_data['n_connected_components']} | 逻辑树={score_data['is_logical_tree']} | "
        f"交叉双节点={score_data['n_crossing_dual_nodes']} | 1px像素={score_data['n_tree_pixels']} | "
        f"确认={n_c} / 低分不确定={n_u} / 弱桥保留={n_w} / 剔除={n_rj} | 树外最大=0.0",
        ha="center",
        color="#94a3b8",
        fontsize=9.5,
    )
    fig.savefig(out_hero_path, dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_root_and_calibration_figure(
    t_star: int,
    seq_data: Dict[str, object],
    root_data: Dict[str, object],
    score_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 5: Border-free root candidates vs baseline (222,69) & matched multi-window null calibration."""
    configure_cjk_font()
    gray = _norm_disp(seq_data["I_clahe"][t_star])
    cal = score_data["calibration"]

    fig = plt.figure(figsize=(17.8, 5.9), dpi=190, facecolor="#0e1116")
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.25, left=0.025, right=0.975, top=0.82, bottom=0.12)

    # Panel 1: Pre-contrast radiopaque catheter + arrival time + root candidates
    ax1 = fig.add_subplot(gs[0, 0])
    rgb = np.stack([gray * 0.72] * 3, axis=-1)
    pc = np.clip(root_data["pre_cath_prob"] * 2.2, 0.0, 1.0)
    rgb = rgb * (1.0 - 0.55 * pc[..., None]) + np.array([0.1, 0.85, 0.95]) * (0.55 * pc[..., None])
    cl = root_data["catheter_lumen"]
    rgb[cl] = rgb[cl] * 0.3 + np.array([0.98, 0.3, 0.5]) * 0.7
    ax1.imshow(rgb)
    # Plot all root candidates + baseline (222,69)
    for c_item in root_data["candidates"]:
        is_sel = c_item["name"] == root_data["selected_candidate"]["name"]
        ax1.scatter([c_item["x"]], [c_item["y"]], s=85 if is_sel else 42,
                    facecolors="none", edgecolors="#facc15" if is_sel else "#38bdf8", lw=2.0 if is_sel else 1.2, zorder=6)
        ax1.text(c_item["x"] + 5, c_item["y"] + (10 if is_sel else -6), c_item["name"].split("_")[0] + ("*" if is_sel else ""),
                 color="#facc15" if is_sel else "#bae6fd", fontsize=7.0, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="#000", alpha=0.72, lw=0), zorder=7)
    ax1.scatter([222], [69], s=70, marker="x", c="#f43f5e", lw=2.0, zorder=8)
    ax1.text(226, 82, "旧根(222,69)", color="#fda4af", fontsize=7.0, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="#000", alpha=0.72, lw=0), zorder=8)
    ax1.set_title("无固定框根候选与造影前导管 (蓝) / 检测导管 (红)", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=10)
    ax1.axis("off")

    # Panel 2: Contrast arrival time map (first emergence)
    ax2 = fig.add_subplot(gs[0, 1])
    t_inj = int(seq_data["t_inj"])
    # Display arrival relative to t_inj on vessels
    tarr_map = np.full(gray.shape, np.nan, dtype=np.float32)
    for r in score_data["records"]:
        if r["in_final_tree"] and r["t_arr"] < 62:
            tarr_map[score_data["branch_id_map"] == r["branch_id"]] = float(r["t_arr"])
    ax2.imshow(gray * 0.65, cmap="gray", vmin=0, vmax=1)
    # Draw colored polylines by t_arr
    segs, vals = [], []
    t_arr_map_branch = {int(r["branch_id"]): float(r["t_arr"]) for r in score_data["records"] if r["in_final_tree"]}
    for it in score_data["surviving_polylines"]:
        pts = np.asarray(it["pts_yx"], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        xy = pts[:, ::-1]
        s = np.stack([xy[:-1], xy[1:]], axis=1)
        segs.append(s)
        vals.append(np.full(s.shape[0], t_arr_map_branch.get(int(it["branch_id"]), t_inj + 10), dtype=np.float32))
    if segs:
        lc_t = LineCollection(np.concatenate(segs), cmap="plasma_r", norm=colors.Normalize(vmin=t_inj, vmax=t_inj + 18), linewidths=2.2, capstyle="round")
        lc_t.set_array(np.concatenate(vals))
        ax2.add_collection(lc_t)
        cb2 = fig.colorbar(lc_t, ax=ax2, fraction=0.045, pad=0.02)
        cb2.set_label("到达时间 t_arr (帧)", color="#e2e8f0", fontsize=8.5)
        cb2.ax.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax2.set_title("运动补偿沿支造影剂到达时间 t_arr", color="#f8fafc", fontsize=10.8, fontweight="bold", pad=10)
    ax2.axis("off")

    # Panel 3: Matched multi-window empirical null + hard negatives vs coronary existence scores
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#151a22")
    bins = np.linspace(0.0, 1.0, 26)
    null_sc = np.asarray(cal["null_scores"], dtype=np.float32)
    cath_raw = [r["raw_existence_score"] for r in score_data["records"] if r["is_catheter"]]
    cath_pen = [r["existence_score"] for r in score_data["records"] if r["is_catheter"]]
    cor_ex = [r["existence_score"] for r in score_data["records"] if r["in_final_tree"]]
    cor_rej = [r["existence_score"] for r in score_data["records"] if r["verdict"] == "REJECTED_ARTIFACT"]

    if null_sc.size:
        ax3.hist(null_sc, bins=bins, density=True, color="#64748b", alpha=0.55, edgecolor="#94a3b8", lw=0.5, label=f"4组非导管背景零窗 (n={null_sc.size})")
    if "null_with_cath_max" in cal and cal.get("n_null_pre_cath_excluded", 0) > 0:
        ax3.scatter([cal["null_with_cath_max"]], [0.22], marker="^", c="#fb7185", s=34, zorder=6, label=f"零窗导管极值={cal['null_with_cath_max']:.2f}")
    if cath_pen:
        ax3.hist(cath_pen, bins=bins, density=True, color="#22d3ee", alpha=0.65, edgecolor="#cffafe", lw=0.5, label=f"导管(惩罚后 n={len(cath_pen)})")
    if cath_raw:
        ax3.scatter(cath_raw, np.full(len(cath_raw), 0.35), marker="v", c="#06b6d4", s=26, zorder=6, label="导管(未惩罚原始分)")
    if cor_rej:
        ax3.hist(cor_rej, bins=bins, density=True, color="#f43f5e", alpha=0.65, label=f"剔除分支 (n={len(cor_rej)})")
    if cor_ex:
        ax3.hist(cor_ex, bins=bins, density=True, color="#10b981", alpha=0.72, edgecolor="#a7f3d0", lw=0.5, label=f"树内冠脉 (n={len(cor_ex)})")

    ax3.axvline(cal["tau_low"], color="#facc15", ls="--", lw=1.6, label=f"τ_low={cal['tau_low']:.3f} (背景P95)")
    ax3.axvline(cal["tau_high"], color="#10b981", ls="--", lw=1.6, label=f"τ_high={cal['tau_high']:.3f} (实测)")
    ax3.set_xlim(0.0, 1.0)
    ax3.set_xlabel("血管存在评分 (existence_score，无硬下限)", color="#e2e8f0", fontsize=10)
    ax3.set_ylabel("密度", color="#e2e8f0", fontsize=9.5)
    ax3.set_title("匹配多窗非导管零分布 + 导管对照标定", color="#f8fafc", fontsize=10.8, fontweight="bold", pad=10)
    ax3.grid(True, color="#263140", lw=0.6)
    ax3.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax3.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.3)

    fig.suptitle(f"阶段 ④ 无固定框根候选、造影剂时序与匹配零分布标定 (t*={t_star:02d})", color="#ffffff", fontsize=14.2, fontweight="bold", y=0.95)
    fig.savefig(out_path, dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_tic_curves_figure(
    t_star: int,
    seq_data: Dict[str, object],
    score_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 6: Motion-compensated along-branch Time-Intensity Curves (TIC) for representative vessels & catheter."""
    configure_cjk_font()
    ts = score_data["sample_times"]
    tic_d = score_data["tic_curves"]
    recs_tree = [r for r in score_data["records"] if r["in_final_tree"]]
    recs_tree.sort(key=lambda r: r["length_px"], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=180, facecolor="#0e1116")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.14, wspace=0.18)

    ax1 = axes[0]
    ax1.set_facecolor("#151a22")
    cols_p = ["#f43f5e", "#fb923c", "#facc15", "#34d399", "#38bdf8", "#a78bfa"]
    # Plot top 5 longest tree branches + 1 catheter curve
    for i, r in enumerate(recs_tree[:5]):
        k = f"B{r['branch_id']}"
        if k in tic_d:
            ax1.plot(ts, tic_d[k], color=cols_p[i % len(cols_p)], lw=1.9,
                     label=f"{k} (t_arr={r['t_arr']:.1f}, inf={r['inflow_ratio_mc']:.2f}, wash={r['washout_drop_mc']:.2f})")
    cath_keys = [k for k in tic_d if k.startswith("CATH_")]
    if cath_keys:
        ax1.plot(ts, tic_d[cath_keys[0]], color="#22d3ee", ls="--", lw=2.0, label="已剥离导管 (早期涌入对照)")
    ax1.axvline(t_star, color="#ffffff", ls=":", lw=1.2, alpha=0.8, label=f"关键帧 t*={t_star}")
    ax1.axvline(int(seq_data["t_inj"]), color="#94a3b8", ls="-.", lw=1.0, alpha=0.7, label=f"注入起始 t_inj={seq_data['t_inj']}")
    ax1.set_xlabel("帧序号 (t)", color="#e2e8f0", fontsize=10)
    ax1.set_ylabel("运动补偿净衰减增益 TIC (a.u.)", color="#e2e8f0", fontsize=10)
    ax1.set_title("典型冠脉分支与导管运动补偿时间-密度曲线 (TIC)", color="#f8fafc", fontsize=11.2, fontweight="bold", pad=8)
    ax1.grid(True, color="#263140", lw=0.6)
    ax1.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)

    # Panel 2: Scatter existence_score vs link_score colored by centering_score (showing decoupling!)
    ax2 = axes[1]
    ax2.set_facecolor("#151a22")
    ex_v = [r["existence_score"] for r in recs_tree]
    lk_v = [r["link_score"] for r in recs_tree]
    ct_v = [r["centering_score"] for r in recs_tree]
    sc = ax2.scatter(ex_v, lk_v, c=ct_v, cmap="turbo", vmin=0.0, vmax=1.0, s=48, edgecolor="#ffffff", lw=0.45, alpha=0.92)
    cb = fig.colorbar(sc, ax=ax2, pad=0.02)
    cb.set_label("中心定位评分 centering_score", color="#e2e8f0", fontsize=9)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax2.axvline(score_data["calibration"]["tau_low"], color="#facc15", ls="--", lw=1.2, label="τ_low")
    ax2.axvline(score_data["calibration"]["tau_high"], color="#10b981", ls="--", lw=1.2, label="τ_high")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("血管存在评分 (existence_score)", color="#e2e8f0", fontsize=10)
    ax2.set_ylabel("父子连接评分 (link_score)", color="#e2e8f0", fontsize=10)
    ax2.set_title("解耦三评分分布（验证无硬下限、无虚高饱和）", color="#f8fafc", fontsize=11.2, fontweight="bold", pad=8)
    ax2.grid(True, color="#263140", lw=0.6)
    ax2.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax2.legend(loc="lower left", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    fig.suptitle("沿支运动补偿造影动力学曲线与三评分分布诊断", color="#ffffff", fontsize=14.2, fontweight="bold", y=0.95)
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def _b64_png(arr_u8: np.ndarray, mode: str = "L") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_interactive_viewer_v3(
    t_star: int,
    seq_data: Dict[str, object],
    fusion_data: Dict[str, object],
    root_data: Dict[str, object],
    topo_data: Dict[str, object],
    score_data: Dict[str, object],
    base_mask: np.ndarray,
    out_path: str,
) -> None:
    """Create upgraded self-contained HTML5 Canvas explorer for v3 decoupled scores,
    crossing/junction hypotheses, fallback uncertainty mask, and baseline comparison.
    """
    h, w = seq_data["I_clahe"][t_star].shape
    raw_u8 = np.clip(np.round(_norm_disp(seq_data["A"][t_star], 0.5, 99.5) * 255.0), 0, 255).astype(np.uint8)
    clahe_u8 = np.clip(np.round(_norm_disp(seq_data["I_clahe"][t_star], 0.5, 99.5) * 255.0), 0, 255).astype(np.uint8)
    fb_u8 = (fusion_data["fallback_mask"].astype(np.uint8) * 255)
    base_u8 = (base_mask.astype(np.uint8) * 255)

    surv_j = [
        {
            "branch_id": int(it["branch_id"]),
            "verdict": it["verdict"],
            "pts": [[round(float(p[1]), 1), round(float(p[0]), 1)] for p in it["pts_yx"]],
            "existence": [round(float(v), 3) for v in it["existence"]],
            "link": [round(float(v), 3) for v in it["link"]],
            "centering": [round(float(v), 3) for v in it["centering"]],
            "display": [round(float(v), 3) for v in it["display"]],
        }
        for it in score_data["surviving_polylines"]
    ]
    pruned_j = [
        {
            "branch_id": int(it["branch_id"]),
            "pts": [[round(float(p[1]), 1), round(float(p[0]), 1)] for p in it["pts_yx"]],
        }
        for it in score_data["pruned_polylines"]
    ]
    cath_j = [
        [[round(float(p[1]), 1), round(float(p[0]), 1)] for p in it["pts_yx"]]
        for it in score_data["catheter_polylines"]
    ]
    zones_j = [
        {
            "id": int(z["junction_id"]),
            "xy": z["centroid_xy"],
            "r": float(z["radius_px"]),
            "type": z["winner"]["type"],
            "margin": float(z["margin"]),
            "amb": bool(z["ambiguity_flag"]),
            "detail": z["winner"]["detail"],
            "runner": z["runner_up"]["type"] if z["runner_up"] else "none",
        }
        for z in topo_data["zones"]
    ]

    payload = {
        "w": int(w), "h": int(h), "t_star": int(t_star),
        "root_xy": [int(root_data["root_yx"][1]), int(root_data["root_yx"][0])],
        "n_cc": int(score_data["n_connected_components"]),
        "is_tree": bool(score_data["is_logical_tree"]),
        "n_cross_dual": int(score_data["n_crossing_dual_nodes"]),
        "n_px": int(score_data["n_tree_pixels"]),
        "tau_low": float(score_data["calibration"]["tau_low"]),
        "tau_high": float(score_data["calibration"]["tau_high"]),
        "clahe_b64": _b64_png(clahe_u8, "L"),
        "fb_b64": _b64_png(fb_u8, "L"),
        "base_b64": _b64_png(base_u8, "L"),
        "surviving": surv_j,
        "pruned": pruned_j,
        "catheter": cath_j,
        "zones": zones_j,
        "branches": {str(r["branch_id"]): r for r in score_data["records"]},
    }
    p_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>冠脉 DSA v3 中心树解耦评分交互查看器 (t*={t_star:02d})</title>
<style>
  :root {{ color-scheme: dark; --bg: #0b0f14; --card: #131922; --border: #263142; --text: #e5e7eb; --muted: #94a3b8; --accent: #38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 16px; background: var(--bg); color: var(--text); font-family: "Noto Sans CJK SC", system-ui, sans-serif; }}
  h1 {{ font-size: 17px; margin: 0 0 4px 0; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; }}
  .layout {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: flex-start; }}
  .box {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
  canvas {{ width: 512px; max-width: 92vw; height: auto; border: 1px solid #334155; border-radius: 6px; cursor: crosshair; background: #000; display: block; }}
  .cbar {{ height: 11px; border-radius: 5px; margin-top: 8px; border: 1px solid #334155; }}
  .clbl {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .panel {{ flex: 1; min-width: 280px; max-width: 420px; display: flex; flex-direction: column; gap: 10px; }}
  label {{ font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }}
  select, input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  select {{ background: #0f151d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px; }}
  .row {{ display: flex; gap: 12px; font-size: 12px; color: var(--text); align-items: center; }}
  .info {{ background: #0f151d; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; line-height: 1.5; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; }}
  .badge {{ padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 600; display: inline-block; }}
  .b-CONFIRMED_VESSEL {{ background: #064e3b; color: #34d399; }}
  .b-UNCERTAIN_OR_LOW_CONTRAST {{ background: #422006; color: #facc15; }}
  .b-WEAK_BRIDGE_STRUCTURAL {{ background: #4c1d95; color: #e9d5ff; }}
  .b-REJECTED_ARTIFACT {{ background: #4c0519; color: #fb7185; }}
</style>
</head>
<body>
  <h1>冠脉 DSA v3 中心树解耦评分交互查看器（t* = {t_star:02d}）</h1>
  <div class="sub">CC={score_data["n_connected_components"]} · 逻辑无环树={str(score_data["is_logical_tree"])} · 交叉双节点={score_data["n_crossing_dual_nodes"]} · 1px像素={score_data["n_tree_pixels"]} · 树外严格=0.0 · τ_low={score_data["calibration"]["tau_low"]:.3f} / τ_high={score_data["calibration"]["tau_high"]:.3f}（无0.35硬下限，均为评分非概率）</div>
  <div class="layout">
    <div class="box">
      <canvas id="cv" width="{w}" height="{h}"></canvas>
      <div id="cbar" class="cbar"></div>
      <div class="clbl"><span>0.00 (树外=0)</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.00</span></div>
    </div>
    <div class="box panel">
      <label>评分图层 Score Layer
        <select id="layer">
          <option value="display" selected>综合展示评分 (0.5存在+0.3连接+0.2中心)</option>
          <option value="existence">仅血管存在评分 (Existence)</option>
          <option value="link">仅父子连接评分 (Link)</option>
          <option value="centering">仅中心定位评分 (Centering)</option>
          <option value="adjudication">判定状态 + 剪枝/导管/交汇区</option>
        </select>
      </label>
      <label>线宽 Line Width
        <select id="lw">
          <option value="1">1 px (严格单像素)</option>
          <option value="2.2" selected>2.2 px (清晰抗锯齿)</option>
          <option value="3.2">3.2 px (演示加粗)</option>
        </select>
      </label>
      <label>渐进色 Colormap
        <select id="cmap">
          <option value="turbo" selected>Turbo</option>
          <option value="plasma">Plasma</option>
          <option value="viridis">Viridis</option>
          <option value="inferno">Inferno</option>
        </select>
      </label>
      <label>显示阈值 Cutoff: <span id="thV" class="mono">0.00</span>
        <input id="th" type="range" min="0" max="0.95" step="0.02" value="0" />
      </label>
      <div class="row">
        <label style="flex-direction:row;align-items:center;gap:5px;color:#e5e7eb;"><input id="showZones" type="checkbox" checked /> 交汇区假设</label>
        <label style="flex-direction:row;align-items:center;gap:5px;color:#e5e7eb;"><input id="showFb" type="checkbox" /> 融合回退区</label>
        <label style="flex-direction:row;align-items:center;gap:5px;color:#e5e7eb;"><input id="showBase" type="checkbox" /> 叠基线虚影</label>
      </div>
      <div class="info" id="info">将鼠标移至中心线或交汇区查看节点/边身份、父子备选与边际差、运动补偿 t_arr/inflow/washout 及三评分详情。</div>
    </div>
  </div>
<script>
const D = {p_json};
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const STOPS = {{
  turbo: [[0,[48,18,59]],[0.18,[65,105,225]],[0.38,[28,195,212]],[0.58,[116,225,84]],[0.78,[248,186,36]],[1,[222,42,32]]],
  plasma: [[0,[13,8,135]],[0.25,[126,3,168]],[0.5,[204,71,120]],[0.75,[248,149,64]],[1,[240,249,33]]],
  viridis: [[0,[68,1,84]],[0.25,[59,82,139]],[0.5,[33,145,140]],[0.75,[94,201,98]],[1,[253,231,37]]],
  inferno: [[0,[0,0,4]],[0.25,[87,16,110]],[0.5,[188,55,84]],[0.75,[249,142,9]],[1,[252,255,164]]]
}};
function col(name, t) {{
  const s = STOPS[name]; t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < s.length - 1; i++) {{
    if (t >= s[i][0] && t <= s[i+1][0]) {{
      const u = (t - s[i][0]) / (s[i+1][0] - s[i][0]);
      return `rgb(${{Math.round(s[i][1][0]+u*(s[i+1][1][0]-s[i][1][0]))}},${{Math.round(s[i][1][1]+u*(s[i+1][1][1]-s[i][1][1]))}},${{Math.round(s[i][1][2]+u*(s[i+1][1][2]-s[i][1][2]))}})`;
    }}
  }}
  return 'rgb(222,42,32)';
}}
function load(b) {{ return new Promise(r => {{ const i = new Image(); i.onload = () => r(i); i.src = 'data:image/png;base64,' + b; }}); }}
let IM = {{}};
function draw() {{
  if (!IM.cl) return;
  const layer = document.getElementById('layer').value;
  const lw = parseFloat(document.getElementById('lw').value);
  const cm = document.getElementById('cmap').value;
  const th = parseFloat(document.getElementById('th').value);
  document.getElementById('thV').textContent = th.toFixed(2);
  document.getElementById('cbar').style.background = `linear-gradient(90deg, ${{STOPS[cm].map(p=>`rgb(${{p[1][0]}},${{p[1][1]}},${{p[1][2]}}) ${{Math.round(p[0]*100)}}%`).join(',')}})`;
  ctx.clearRect(0, 0, D.w, D.h);
  ctx.drawImage(IM.cl, 0, 0);
  ctx.fillStyle = 'rgba(0,0,0,0.14)'; ctx.fillRect(0, 0, D.w, D.h);
  if (document.getElementById('showFb').checked) {{ ctx.save(); ctx.globalAlpha = 0.25; ctx.drawImage(IM.fb, 0, 0); ctx.restore(); }}
  if (document.getElementById('showBase').checked) {{ ctx.save(); ctx.globalAlpha = 0.45; ctx.drawImage(IM.base, 0, 0); ctx.restore(); }}

  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  if (layer === 'adjudication') {{
    ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4; ctx.strokeStyle = '#f43f5e';
    for (const b of D.pruned) {{ if (b.pts.length < 2) continue; ctx.beginPath(); ctx.moveTo(b.pts[0][0], b.pts[0][1]); for (const p of b.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke(); }}
    ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 1.8;
    for (const pts of D.catheter) {{ if (pts.length < 2) continue; ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke(); }}
    ctx.setLineDash([]); ctx.lineWidth = lw;
    for (const b of D.surviving) {{
      ctx.strokeStyle = b.verdict === 'CONFIRMED_VESSEL' ? '#10b981' : (b.verdict === 'WEAK_BRIDGE_STRUCTURAL' ? '#c084fc' : '#facc15');
      ctx.beginPath(); ctx.moveTo(b.pts[0][0], b.pts[0][1]); for (const p of b.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke();
    }}
  }} else {{
    ctx.setLineDash([]); ctx.lineWidth = lw;
    for (const b of D.surviving) {{
      const arr = b[layer];
      for (let i = 0; i < b.pts.length - 1; i++) {{
        const v = 0.5 * (arr[i] + arr[i+1]);
        if (v < th) continue;
        ctx.strokeStyle = col(cm, v);
        ctx.beginPath(); ctx.moveTo(b.pts[i][0], b.pts[i][1]); ctx.lineTo(b.pts[i+1][0], b.pts[i+1][1]); ctx.stroke();
      }}
    }}
  }}
  if (document.getElementById('showZones').checked) {{
    ctx.lineWidth = 1.0; ctx.setLineDash([2, 2]);
    for (const z of D.zones) {{
      ctx.strokeStyle = z.type === 'crossing_pair' ? '#22d3ee' : (z.amb ? '#facc15' : 'rgba(148,163,184,0.55)');
      ctx.beginPath(); ctx.arc(z.xy[0], z.xy[1], z.r, 0, Math.PI * 2); ctx.stroke();
    }}
    ctx.setLineDash([]);
  }}
  const [rx, ry] = D.root_xy;
  ctx.beginPath(); ctx.arc(rx, ry, 5, 0, Math.PI * 2); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
  ctx.beginPath(); ctx.arc(rx, ry, 2.2, 0, Math.PI * 2); ctx.fillStyle = '#f43f5e'; ctx.fill();
}}
cv.addEventListener('mousemove', ev => {{
  const rect = cv.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * D.w / rect.width;
  const y = (ev.clientY - rect.top) * D.h / rect.height;
  let best = null, bd2 = 36, bp = 0;
  for (const b of D.surviving) {{
    for (let i = 0; i < b.pts.length; i++) {{
      const d2 = (b.pts[i][0]-x)**2 + (b.pts[i][1]-y)**2;
      if (d2 < bd2) {{ bd2 = d2; best = b; bp = i; }}
    }}
  }}
  let hz = null, zd2 = 144;
  for (const z of D.zones) {{
    const d2 = (z.xy[0]-x)**2 + (z.xy[1]-y)**2;
    if (d2 < Math.max(zd2, z.r*z.r)) {{ zd2 = d2; hz = z; }}
  }}
  let h = '';
  if (best) {{
    const r = D.branches[String(best.branch_id)];
    h += `<div class="mono">(${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | <b>B${{r.branch_id}}</b> (seg ${{r.seg_id}}, node ${{r.from_node_id}}→${{r.to_node_id}}) <span class="badge b-${{r.verdict}}">${{r.verdict}}</span></div>` +
         `<div class="mono">存在=${{r.existence_score}} | 连接=${{r.link_score}} (${{r.link_source}}, 转角${{r.turn_deg}}°) | 中心=${{r.centering_score}}</div>` +
         `<div class="mono">像素点评分: ex=${{best.existence[bp]}} lk=${{best.link[bp]}} ct=${{best.centering[bp]}}</div>` +
         `<div class="mono">备选父seg=${{r.alt_parent_seg_id}} margin=${{r.alt_margin}} 歧义=${{r.ambiguity_flag}}</div>` +
         `<div class="mono">MC动力学: t_arr=${{r.t_arr}} t_peak=${{r.t_peak}} inf=${{r.inflow_ratio_mc}} wash=${{r.washout_drop_mc}}</div>` +
         `<div class="mono">几何=${{r.f_geom}} bolus=${{r.f_bolus}} val持续=${{r.f_persist_val}} N_eff=${{r.mean_n_eff}}</div>`;
  }} else {{
    h += `<div class="mono">(${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | <b>树外像素 → 所有评分严格 = 0.000</b></div>`;
  }}
  if (hz) {{
    h += `<hr style="border:0;border-top:1px solid #263142;margin:6px 0"/>` +
         `<div class="mono"><b>交汇区 J${{hz.id}}</b>: 胜出=${{hz.type}} (备选=${{hz.runner}}, 差=${{hz.margin}}, 歧义=${{hz.amb}})</div>` +
         `<div class="mono">${{hz.detail}}</div>`;
  }}
  document.getElementById('info').innerHTML = h;
}});
['layer','lw','cmap','th','showZones','showFb','showBase'].forEach(id => document.getElementById(id).addEventListener('input', draw));
Promise.all([load(D.clahe_b64), load(D.fb_b64), load(D.base_b64)]).then(([cl, fb, base]) => {{ IM = {{cl, fb, base}}; draw(); }});
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
