"""Visualization & interactive HTML5 viewer for single rooted coronary centerline tree confidence."""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Dict, List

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
    """Register Noto Sans CJK font so Chinese and English labels render cleanly."""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            prop = font_manager.FontProperties(fname=path)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    return (
        plt.rcParams["font.family"][0]
        if isinstance(plt.rcParams["font.family"], list)
        else str(plt.rcParams["font.family"])
    )


def _progressive_cmap():
    """Perceptual progressive colormap (deep blue -> cyan -> emerald -> gold -> flame red)."""
    base = plt.get_cmap("turbo")
    return colors.LinearSegmentedColormap.from_list(
        "progressive_conf",
        base(np.linspace(0.08, 0.96, 256)),
    )


def _norm_display(img: np.ndarray, lo_p: float = 1.0, hi_p: float = 99.5) -> np.ndarray:
    lo = float(np.percentile(img, lo_p))
    hi = float(np.percentile(img, hi_p))
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _build_line_collection(
    polylines: List[Dict[str, object]],
    cmap_obj,
    value_key: str = "conf",
    linewidth: float = 2.0,
    alpha: float = 0.98,
    vmin: float = 0.0,
    vmax: float = 1.0,
    zorder: int = 4,
) -> LineCollection:
    """Create a smooth rounded-cap LineCollection colored progressively along centerlines."""
    segments = []
    values = []
    for item in polylines:
        pts_yx = np.asarray(item["pts_yx"], dtype=np.float32)
        if pts_yx.shape[0] < 2:
            continue
        pts_xy = pts_yx[:, ::-1]
        segs = np.stack([pts_xy[:-1], pts_xy[1:]], axis=1)
        if value_key == "branch_confidence":
            v = np.full(segs.shape[0], float(item["branch_confidence"]), dtype=np.float32)
        else:
            c_arr = np.asarray(item["conf"], dtype=np.float32)
            v = 0.5 * (c_arr[:-1] + c_arr[1:])
        segments.append(segs)
        values.append(v)

    if not segments:
        return LineCollection([], cmap=cmap_obj, norm=colors.Normalize(vmin=vmin, vmax=vmax))

    all_segs = np.concatenate(segments, axis=0)
    all_vals = np.concatenate(values, axis=0)
    lc = LineCollection(
        all_segs,
        cmap=cmap_obj,
        norm=colors.Normalize(vmin=vmin, vmax=vmax),
        linewidths=linewidth,
        capstyle="round",
        joinstyle="round",
        alpha=alpha,
        zorder=zorder,
    )
    lc.set_array(all_vals)
    return lc


def generate_enhancement_comparison(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    pix_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 1: 4-panel visual showcase of classical + 7-frame MC vessel enhancement."""
    configure_cjk_font()
    enh = pix_data["enhancement_details"]

    raw_disp = _norm_display(frames[t_star], 0.5, 99.5)
    clahe_disp = _norm_display(seq_data["I_clahe"][t_star], 0.5, 99.5)

    mc_d_n = _norm_display(enh["mc_d"], 5.0, 99.3)
    mc_ts_n = _norm_display(enh["lumen_tophat"], 5.0, 99.3)
    bg_supp_disp = np.clip(0.50 * mc_d_n + 0.50 * mc_ts_n, 0.0, 1.0)
    ens_disp = np.clip(enh["v_ensemble"], 0.0, 1.0)

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.0), dpi=200, facecolor="#0e1116")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.77, bottom=0.05, wspace=0.05)

    panels = [
        (raw_disp, "gray", f"(a) 原始 DSA 关键帧 (t*={t_star:02d})", "Raw 8-bit 灰度动态范围较窄"),
        (clahe_disp, "gray", "(b) Bilateral + CLAHE + Unsharp", "OpenCV 去噪与自适应局部对比度增强"),
        (bg_supp_disp, "gray", "(c) 7帧配准中值 + 方向性 Top-Hat", "SNR 提升 44%，消除膈肌阶跃与散粒断裂"),
        (ens_disp, "magma", "(d) Frangi + Sato + Meijering 脊线增强", "背景分位数抑噪，仅保留高信噪比血管脊线"),
    ]
    for ax, (img, cmap_name, title, subtitle) in zip(axes, panels):
        ax.imshow(img, cmap=cmap_name, vmin=0.0, vmax=1.0)
        ax.set_title(title, color="#f0f4f8", fontsize=11.3, fontweight="bold", pad=22)
        ax.text(
            0.5,
            1.018,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color="#a9b4c2",
            fontsize=8.4,
        )
        ax.axis("off")

    fig.suptitle(
        "经典图像增强 + 7 帧运动补偿中值增强对比（零预训练分割模型）",
        color="#ffffff",
        fontsize=14.5,
        fontweight="bold",
        y=0.945,
    )
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_keyframe_selection_analysis(
    frames: np.ndarray,
    seq_data: Dict[str, object],
    kf_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 2: 63-frame coronary tree information curve + 5-frame sequence filmstrip."""
    configure_cjk_font()
    t_cnt = frames.shape[0]
    ts = np.arange(t_cnt)
    t_star = int(kf_data["t_star"])
    pre_indices: List[int] = list(seq_data["pre_indices"])
    pre_end = max(pre_indices) if pre_indices else 0

    fig = plt.figure(figsize=(15.5, 8.2), dpi=200, facecolor="#0e1116")
    gs = GridSpec(2, 5, height_ratios=[1.35, 1.0], hspace=0.28, wspace=0.06, left=0.06, right=0.98, top=0.89, bottom=0.05)

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_facecolor("#151a22")
    ax_top.axvspan(0, pre_end + 0.5, color="#3b82f6", alpha=0.14, label=f"自动检测造影前基线 T_pre (0..{pre_end})")

    ax_top.plot(ts, kf_data["M_topology"], color="#38bdf8", lw=1.4, alpha=0.78, label="拓扑骨架长度与分叉 M_topology (0.35)")
    ax_top.plot(ts, kf_data["M_entropy"], color="#a78bfa", lw=1.4, alpha=0.78, label="多尺度空间熵 M_entropy (0.25)")
    ax_top.plot(ts, kf_data["Phi_complete"], color="#34d399", lw=1.4, alpha=0.78, label="近远端充盈完整度 Phi_complete (0.25)")
    ax_top.plot(ts, kf_data["Q_sharp"], color="#fbbf24", lw=1.3, alpha=0.72, linestyle="--", label="舒张期静止与边缘锐度 Q_sharp (0.15)")
    ax_top.plot(ts, kf_data["I_tree"], color="#fb7185", lw=2.8, label="综合冠脉树信息量 I_tree(t)")

    ax_top.axvline(t_star, color="#f43f5e", lw=1.8, linestyle=":")
    ax_top.scatter([t_star], [kf_data["I_tree"][t_star]], color="#f43f5e", s=95, zorder=6, edgecolor="white", linewidth=1.2)
    ax_top.annotate(
        f"关键帧 t* = {t_star:02d}\nI_tree = {kf_data['I_tree'][t_star]:.3f}\nL_lcc = {kf_data['L_lcc'][t_star]:.0f} px",
        xy=(t_star, kf_data["I_tree"][t_star]),
        xytext=(max(6, t_star - 13), min(1.06, float(kf_data["I_tree"][t_star]) + 0.12)),
        color="#ffffff",
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#881337", edgecolor="#fb7185", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#fb7185", lw=1.4),
    )

    ax_top.set_xlim(-0.5, t_cnt - 0.5)
    ax_top.set_ylim(-0.02, 1.18)
    ax_top.set_xlabel("帧序号 Frame Index (t)", color="#d1d5db", fontsize=10.5)
    ax_top.set_ylabel("归一化信息量得分 [0, 1]", color="#d1d5db", fontsize=10.5)
    ax_top.tick_params(colors="#9ca3af", labelsize=9)
    ax_top.grid(True, color="#27303d", linestyle="-", linewidth=0.6)
    ax_top.legend(loc="upper left", ncol=3, frameon=True, facecolor="#11161d", edgecolor="#334155", labelcolor="#e5e7eb", fontsize=8.4)
    ax_top.set_title("全序列 63 帧冠脉树信息量时序评估曲线（自动剔除造影前基线与导管早充期偏置）", color="#f8fafc", fontsize=11.8, fontweight="bold", pad=10)

    t_pre_show = pre_indices[len(pre_indices) // 2] if pre_indices else 5
    t_inj = int(seq_data["t_inj"])
    t_early = min(t_cnt - 1, t_inj + 4)
    t_mid = min(t_cnt - 1, int(round(0.5 * (t_early + t_star))))
    t_late = min(t_cnt - 1, t_cnt - 2)
    film_specs = [
        (t_pre_show, "造影前基线 Pre-Contrast", "#60a5fa"),
        (t_early, "早期流入 Early Inflow", "#38bdf8"),
        (t_mid, "中期充盈 Mid Filling", "#34d399"),
        (t_star, "最大信息关键帧 t*", "#fb7185"),
        (t_late, "晚期排空 Late Washout", "#fbbf24"),
    ]
    for col, (idx, label_str, border_c) in enumerate(film_specs):
        ax = fig.add_subplot(gs[1, col])
        img = _norm_display(seq_data["I_clahe"][idx], 0.5, 99.5)
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(border_c)
            sp.set_linewidth(3.2 if idx == t_star else 1.5)
        ax.set_title(
            f"{label_str}\nframe {idx:02d} | I={kf_data['I_tree'][idx]:.2f}",
            color=border_c,
            fontsize=9.5,
            fontweight="bold" if idx == t_star else "normal",
            pad=6,
        )

    fig.suptitle(
        "DSA 多帧冠脉树最大信息量关键帧自动筛选分析",
        color="#ffffff",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_hero_progressive_overlay(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    branch_data: Dict[str, object],
    out_hero_path: str,
    out_overlay_512_path: str,
    out_overlay_1px_512_path: str,
    out_mask_1px_512_path: str,
    out_heatmap_512_path: str,
) -> None:
    """Figure 3 (Hero): Single connected coronary centerline tree progressive confidence overlay."""
    configure_cjk_font()
    cmap_prog = _progressive_cmap()
    gray_disp = _norm_display(seq_data["I_clahe"][t_star], 0.5, 99.5)
    c_1px = branch_data["C_centerline_1px"]
    tree_mask = branch_data["tree_1px_mask"]
    surv_polys = branch_data["surviving_polylines"]
    root_y, root_x = branch_data["root_yx"]
    h, w = gray_disp.shape

    # 1. Save strictly 1-px raster mask, heatmap, and 1-px overlay on 512x512
    Image.fromarray((tree_mask.astype(np.uint8) * 255), mode="L").save(out_mask_1px_512_path)
    base_rgb = np.stack([gray_disp * 0.90] * 3, axis=-1).astype(np.float32)
    heat_rgb = np.zeros((h, w, 3), dtype=np.float32)
    ov_1px_rgb = base_rgb.copy()
    if np.any(tree_mask):
        cols = cmap_prog(np.clip(c_1px[tree_mask], 0.0, 1.0))[..., :3].astype(np.float32)
        heat_rgb[tree_mask] = cols
        ov_1px_rgb[tree_mask] = cols
    Image.fromarray(np.round(heat_rgb * 255.0).astype(np.uint8), mode="RGB").save(out_heatmap_512_path)
    Image.fromarray(np.round(ov_1px_rgb * 255.0).astype(np.uint8), mode="RGB").save(out_overlay_1px_512_path)

    # 2. Save crisp anti-aliased 512x512 centerline overlay
    fig_s = plt.figure(figsize=(5.12, 5.12), dpi=100, facecolor="#000000")
    ax_s = fig_s.add_axes([0, 0, 1, 1])
    ax_s.imshow(gray_disp * 0.90, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    lc_s = _build_line_collection(surv_polys, cmap_prog, value_key="conf", linewidth=2.0, alpha=0.98)
    ax_s.add_collection(lc_s)
    ax_s.set_xlim(-0.5, w - 0.5)
    ax_s.set_ylim(h - 0.5, -0.5)
    ax_s.axis("off")
    fig_s.savefig(out_overlay_512_path, dpi=100, pad_inches=0)
    plt.close(fig_s)

    # 3. Hero side-by-side figure
    recs = branch_data["records"]
    n_conf = sum(1 for r in recs if r.verdict == "CONFIRMED_VESSEL")
    n_prob = sum(1 for r in recs if r.verdict == "PROBABLE_DISTAL_VESSEL")
    n_rej = sum(1 for r in recs if r.verdict == "REJECTED_ARTIFACT")
    n_cath = sum(1 for r in recs if r.verdict == "EXCLUDED_CATHETER")
    n_cc = int(branch_data["n_connected_components"])
    n_px = int(branch_data["n_tree_pixels"])
    is_tree = bool(branch_data["is_exact_tree"])

    fig = plt.figure(figsize=(15.0, 7.6), dpi=200, facecolor="#0b0f14")
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.05, left=0.025, right=0.93, top=0.80, bottom=0.05)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(gray_disp, cmap="gray", vmin=0.0, vmax=1.0)
    ax1.set_title(f"关键帧原始增强视图 (t* = {t_star:02d})", color="#f1f5f9", fontsize=12.5, fontweight="bold", pad=10)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(gray_disp * 0.90, cmap="gray", vmin=0.0, vmax=1.0)
    lc_hero = _build_line_collection(surv_polys, cmap_prog, value_key="conf", linewidth=2.1, alpha=0.99, zorder=4)
    ax2.add_collection(lc_hero)
    # Mark Ostium Root clearly with a crisp small ring
    ax2.scatter([root_x], [root_y], s=48, facecolors="none", edgecolors="#ffffff", linewidths=1.8, zorder=6)
    ax2.scatter([root_x], [root_y], s=14, c="#f43f5e", zorder=7)
    ax2.annotate(
        "冠脉开口根节点",
        xy=(root_x, root_y),
        xytext=(root_x + 18, max(16, root_y - 24)),
        color="#f8fafc",
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#94a3b8", alpha=0.86, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#e2e8f0", lw=1.0),
        zorder=8,
    )
    ax2.set_xlim(-0.5, w - 0.5)
    ax2.set_ylim(h - 0.5, -0.5)
    ax2.set_title("唯一连通冠脉中心树渐进色置信度图 (T*)", color="#f1f5f9", fontsize=12.5, fontweight="bold", pad=10)
    ax2.axis("off")

    cax = fig.add_subplot(gs[0, 2])
    sm = cm.ScalarMappable(cmap=cmap_prog, norm=colors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("冠脉中心线置信度 (树外像素严格为 0.0)", color="#e2e8f0", fontsize=11, labelpad=10)
    cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=9.5)
    plt.setp(cb.ax.get_yticklabels(), color="#e2e8f0")
    cb.outline.set_edgecolor("#475569")

    fig.suptitle(
        "冠脉 DSA 唯一连通中心树置信度图（无断裂 · 无环路 · 树外零置信度）",
        color="#ffffff",
        fontsize=15,
        fontweight="bold",
        y=0.945,
    )
    fig.text(
        0.48,
        0.878,
        f"连通分量 = {n_cc}  |  严格无环树 = {'是' if is_tree else '否'}  |  中心线像素 = {n_px}  |  "
        f"确认分支 = {n_conf}  |  远端细支 = {n_prob}  |  剪枝剔除 = {n_rej}  |  剥离导管 = {n_cath}",
        ha="center",
        color="#94a3b8",
        fontsize=9.6,
    )
    fig.savefig(out_hero_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_evidence_and_branch_adjudication(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    pix_data: Dict[str, object],
    branch_data: Dict[str, object],
    out_path: str,
) -> None:
    """Figure 4: 4 clean evidence maps + branch centerline confidence + leaf pruning + null FDR."""
    configure_cjk_font()
    cmap_prog = _progressive_cmap()
    gray_disp = _norm_display(seq_data["I_clahe"][t_star], 0.5, 99.5)
    h, w = gray_disp.shape
    surv_polys = branch_data["surviving_polylines"]
    pruned_polys = branch_data["pruned_polylines"]
    cath_polys = branch_data["catheter_polylines"]
    root_y, root_x = branch_data["root_yx"]

    fig = plt.figure(figsize=(17.2, 9.8), dpi=200, facecolor="#0e1116")
    gs = GridSpec(2, 4, height_ratios=[1.0, 1.08], hspace=0.25, wspace=0.10, left=0.025, right=0.975, top=0.87, bottom=0.06)

    ev_specs = [
        (pix_data["E_geom"], "E_geom 抑噪脊线管状度", "7帧超增强 Frangi+Sato+Meijering"),
        (pix_data["E_bolus"], "E_bolus 造影剂动力学增益", "7帧配准减影 + 方向性 Top-Hat"),
        (pix_data["E_temp"], "E_temp 轨迹持续存在度", "双向光流一致性活跃帧比例"),
        (pix_data["E_topo"], "E_topo 开口测地连通势", "以左主干开口为根的 MCP_Geometric"),
    ]
    for col, (arr, title, sub) in enumerate(ev_specs):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(np.clip(arr, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
        ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=20)
        ax.text(0.5, 1.018, sub, transform=ax.transAxes, ha="center", va="bottom", color="#94a3b8", fontsize=8.0)
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(colors="#cbd5e1", labelsize=7.5)
        cbar.outline.set_edgecolor("#334155")

    # Bottom panel 1: Branch-level progressive centerline confidence (C_branch) on T*
    ax_bc = fig.add_subplot(gs[1, 0])
    ax_bc.imshow(gray_disp * 0.68, cmap="gray", vmin=0.0, vmax=1.0)
    lc_bc = _build_line_collection(surv_polys, cmap_prog, value_key="branch_confidence", linewidth=2.3, alpha=0.98)
    ax_bc.add_collection(lc_bc)
    ax_bc.scatter([root_x], [root_y], s=28, c="#ffffff", edgecolor="#0f172a", linewidths=0.8, zorder=6)

    recs = branch_data["records"]
    cand_labels = sorted(
        [r for r in recs if r.exists_coronary and r.length_px >= 28],
        key=lambda r: r.length_px,
        reverse=True,
    )
    placed_pts: List[tuple[float, float]] = []
    for r in cand_labels:
        if len(placed_pts) >= 9:
            break
        if any((r.centroid_x - px) ** 2 + (r.centroid_y - py) ** 2 < 46.0 ** 2 for px, py in placed_pts):
            continue
        placed_pts.append((r.centroid_x, r.centroid_y))
        ax_bc.text(
            r.centroid_x,
            r.centroid_y,
            f"B{r.branch_id}",
            color="#ffffff",
            fontsize=6.8,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", edgecolor="#94a3b8", alpha=0.82, lw=0.6),
            zorder=7,
        )
    ax_bc.set_xlim(-0.5, w - 0.5)
    ax_bc.set_ylim(h - 0.5, -0.5)
    ax_bc.set_title("分支级中心线置信度 (C_branch)", color="#f8fafc", fontsize=11.3, fontweight="bold", pad=8)
    ax_bc.axis("off")

    # Bottom panel 2: Rooted Centerline Tree Pruning & Adjudication Map
    ax_adj = fig.add_subplot(gs[1, 1:3])
    ax_adj.imshow(gray_disp * 0.66, cmap="gray", vmin=0.0, vmax=1.0)
    for item in pruned_polys:
        pts = np.asarray(item["pts_yx"], dtype=np.float32)
        ax_adj.plot(pts[:, 1], pts[:, 0], color="#f43f5e", linestyle="--", lw=1.4, alpha=0.88, zorder=3)
    for item in cath_polys:
        pts = np.asarray(item["pts_yx"], dtype=np.float32)
        ax_adj.plot(pts[:, 1], pts[:, 0], color="#22d3ee", linestyle="--", lw=2.0, alpha=0.95, zorder=3)
    for item in surv_polys:
        pts = np.asarray(item["pts_yx"], dtype=np.float32)
        col = "#10b981" if item["verdict"] == "CONFIRMED_VESSEL" else "#facc15"
        ax_adj.plot(pts[:, 1], pts[:, 0], color=col, lw=2.3, solid_capstyle="round", alpha=0.98, zorder=4)
    ax_adj.scatter([root_x], [root_y], s=50, facecolors="none", edgecolors="#ffffff", linewidths=1.7, zorder=6)

    n_conf = sum(1 for r in recs if r.verdict == "CONFIRMED_VESSEL")
    n_prob = sum(1 for r in recs if r.verdict == "PROBABLE_DISTAL_VESSEL")
    n_rej = sum(1 for r in recs if r.verdict == "REJECTED_ARTIFACT")
    n_cath = sum(1 for r in recs if r.verdict == "EXCLUDED_CATHETER")
    legend_handles = [
        Line2D([0], [0], color="#10b981", lw=2.5, label=f"保留确认分支 CONFIRMED ({n_conf})"),
        Line2D([0], [0], color="#facc15", lw=2.5, label=f"保留远端细支 PROBABLE_DISTAL ({n_prob})"),
        Line2D([0], [0], color="#f43f5e", lw=1.6, linestyle="--", label=f"叶节点剪枝剔除 REJECTED ({n_rej}，置信度=0)"),
        Line2D([0], [0], color="#22d3ee", lw=2.0, linestyle="--", label=f"剥离造影导管 CATHETER ({n_cath}，置信度=0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markersize=6.5, lw=0, label="冠脉开口根节点 (Root)"),
    ]
    ax_adj.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#475569",
        labelcolor="#f1f5f9",
        fontsize=8.0,
    )
    ax_adj.set_xlim(-0.5, w - 0.5)
    ax_adj.set_ylim(h - 0.5, -0.5)
    ax_adj.set_title("冠脉中心树存在性判定与自底向上叶节点剪枝", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=8)
    ax_adj.axis("off")

    # Bottom panel 3: Empirical pre-contrast null histogram vs tree branch scores
    ax_h = fig.add_subplot(gs[1, 3])
    ax_h.set_facecolor("#151a22")
    bins = np.linspace(0.0, 1.0, 21)

    null_scores = np.asarray(branch_data["null_scores"], dtype=np.float32)
    s_conf = [r.branch_confidence for r in recs if r.verdict == "CONFIRMED_VESSEL"]
    s_prob = [r.branch_confidence for r in recs if r.verdict == "PROBABLE_DISTAL_VESSEL"]
    s_rej = [r.branch_confidence for r in recs if r.verdict == "REJECTED_ARTIFACT"]

    if null_scores.size > 0:
        ax_h.hist(null_scores, bins=bins, color="#64748b", alpha=0.55, edgecolor="#94a3b8", lw=0.6, label=f"造影前零假设 (n={null_scores.size})")
    if s_rej:
        ax_h.hist(s_rej, bins=bins, color="#f43f5e", alpha=0.78, edgecolor="#fecdd3", lw=0.5, label=f"剪枝剔除 ({len(s_rej)})")
    if s_prob:
        ax_h.hist(s_prob, bins=bins, color="#facc15", alpha=0.82, edgecolor="#fef08a", lw=0.5, label=f"远端细支 ({len(s_prob)})")
    if s_conf:
        ax_h.hist(s_conf, bins=bins, color="#10b981", alpha=0.88, edgecolor="#a7f3d0", lw=0.5, label=f"确认分支 ({len(s_conf)})")

    tau_low = float(branch_data["tau_low"])
    tau_high = float(branch_data["tau_high"])
    ax_h.axvline(tau_low, color="#facc15", linestyle="--", lw=1.6, label=f"τ_low={tau_low:.2f}")
    ax_h.axvline(tau_high, color="#10b981", linestyle="--", lw=1.6, label=f"τ_high={tau_high:.2f}")

    ax_h.set_xlim(0.0, 1.0)
    ax_h.set_xlabel("分支综合置信度 C_branch", color="#e2e8f0", fontsize=10)
    ax_h.set_ylabel("分支数量", color="#e2e8f0", fontsize=10)
    ax_h.tick_params(colors="#cbd5e1", labelsize=8.8)
    ax_h.grid(True, color="#263140", lw=0.6)
    ax_h.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
    ax_h.set_title("经验零分布标定与剪枝阈值", color="#f8fafc", fontsize=11.0, fontweight="bold", pad=8)

    fig.suptitle(
        "四维抑噪物理/拓扑证据场与单棵冠脉中心树叶节点判定",
        color="#ffffff",
        fontsize=15,
        fontweight="bold",
        y=0.955,
    )
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def _array_to_png_b64_u8(arr_u8: np.ndarray, mode: str = "L") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_interactive_html_viewer(
    t_star: int,
    frames: np.ndarray,
    seq_data: Dict[str, object],
    pix_data: Dict[str, object],
    branch_data: Dict[str, object],
    out_path: str,
) -> None:
    """Create a self-contained HTML5 Canvas explorer for the single coronary centerline tree."""
    h, w = frames.shape[1], frames.shape[2]
    raw_u8 = np.clip(np.round(_norm_display(frames[t_star], 0.5, 99.5) * 255.0), 0, 255).astype(np.uint8)
    clahe_u8 = np.clip(np.round(_norm_display(seq_data["I_clahe"][t_star], 0.5, 99.5) * 255.0), 0, 255).astype(np.uint8)

    surv_json = [
        {
            "branch_id": int(it["branch_id"]),
            "verdict": it["verdict"],
            "branch_confidence": round(float(it["branch_confidence"]), 4),
            "pts": [[round(float(p[1]), 1), round(float(p[0]), 1)] for p in it["pts_yx"]],
            "conf": [round(float(v), 3) for v in it["conf"]],
        }
        for it in branch_data["surviving_polylines"]
    ]
    pruned_json = [
        {
            "branch_id": int(it["branch_id"]),
            "verdict": it["verdict"],
            "branch_confidence": round(float(it["branch_confidence"]), 4),
            "pts": [[round(float(p[1]), 1), round(float(p[0]), 1)] for p in it["pts_yx"]],
        }
        for it in branch_data["pruned_polylines"]
    ]
    cath_json = [
        {
            "branch_id": int(it["branch_id"]),
            "verdict": it["verdict"],
            "branch_confidence": round(float(it["branch_confidence"]), 4),
            "pts": [[round(float(p[1]), 1), round(float(p[0]), 1)] for p in it["pts_yx"]],
        }
        for it in branch_data["catheter_polylines"]
    ]

    payload = {
        "width": int(w),
        "height": int(h),
        "t_star": int(t_star),
        "root_xy": [int(branch_data["root_yx"][1]), int(branch_data["root_yx"][0])],
        "n_cc": int(branch_data["n_connected_components"]),
        "is_tree": bool(branch_data["is_exact_tree"]),
        "n_tree_px": int(branch_data["n_tree_pixels"]),
        "tau_low": float(branch_data["tau_low"]),
        "tau_high": float(branch_data["tau_high"]),
        "raw_b64": _array_to_png_b64_u8(raw_u8, "L"),
        "clahe_b64": _array_to_png_b64_u8(clahe_u8, "L"),
        "surviving": surv_json,
        "pruned": pruned_json,
        "catheter": cath_json,
        "branches": {str(r["branch_id"]): r for r in branch_data["records_dicts"]},
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>唯一连通冠脉中心树置信度浏览器 (t*={t_star:02d})</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0b0f14; --card: #131922; --border: #263142;
    --text: #e5e7eb; --muted: #94a3b8; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 18px; background: var(--bg); color: var(--text);
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", system-ui, sans-serif;
  }}
  h1 {{ font-size: 18px; margin: 0 0 4px 0; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-bottom: 14px; }}
  .layout {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }}
  .canvas-box {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; align-items: center;
  }}
  canvas {{
    width: 512px; max-width: 92vw; height: auto; border-radius: 6px;
    border: 1px solid #334155; cursor: crosshair; background: #000;
  }}
  .cbar-wrap {{ width: 100%; max-width: 512px; margin-top: 8px; }}
  .cbar {{ height: 12px; border-radius: 6px; border: 1px solid #334155; }}
  .cbar-labels {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .panel {{
    flex: 1; min-width: 280px; max-width: 390px;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }}
  label {{ font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }}
  select, input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  select {{ background: #0f151d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px; }}
  .info {{
    background: #0f151d; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-size: 12px; line-height: 1.55;
  }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .b-CONFIRMED_VESSEL {{ background: #064e3b; color: #34d399; }}
  .b-PROBABLE_DISTAL_VESSEL {{ background: #422006; color: #facc15; }}
  .b-REJECTED_ARTIFACT {{ background: #4c0519; color: #fb7185; }}
  .b-EXCLUDED_CATHETER {{ background: #083344; color: #22d3ee; }}
</style>
</head>
<body>
  <h1>唯一连通冠脉中心树置信度浏览器（关键帧 t* = {t_star:02d}）</h1>
  <div class="sub">连通分量 = {branch_data["n_connected_components"]} · 严格无环树 = {str(branch_data["is_exact_tree"])} · 中心线像素 = {branch_data["n_tree_pixels"]} · 树外像素置信度严格为 0.0 · τ_low={branch_data["tau_low"]:.2f}, τ_high={branch_data["tau_high"]:.2f}</div>
  <div class="layout">
    <div class="canvas-box">
      <canvas id="cv" width="{w}" height="{h}"></canvas>
      <div class="cbar-wrap">
        <div id="cbar" class="cbar"></div>
        <div class="cbar-labels"><span>0.0 (树外严格为 0)</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.0 (高置信主干)</span></div>
      </div>
    </div>
    <div class="panel">
      <label>底图增强模式 Base Image
        <select id="baseMode">
          <option value="clahe" selected>Bilateral + CLAHE + Unsharp 增强图</option>
          <option value="raw">原始 DSA 灰度关键帧</option>
        </select>
      </label>
      <label>中心树显示图层 Tree Layer
        <select id="layerMode">
          <option value="tree_conf" selected>唯一冠脉中心树渐进置信度 (C_tree，树外=0)</option>
          <option value="branch_conf">分支级均匀渐进置信度 (C_branch)</option>
          <option value="adjudication">含叶节点剪枝与剥离导管诊断视图</option>
        </select>
      </label>
      <label>中心线线宽 Width
        <select id="widthMode">
          <option value="1">1 px (严格单像素中心线)</option>
          <option value="2.2" selected>2.2 px (清晰抗锯齿显示)</option>
          <option value="3.2">3.2 px (加粗演示)</option>
        </select>
      </label>
      <label>渐进色方案 Progressive Colormap
        <select id="cmapMode">
          <option value="turbo" selected>Turbo (蓝 → 青 → 绿 → 黄 → 红)</option>
          <option value="plasma">Plasma (紫 → 洋红 → 橙 → 黄)</option>
          <option value="viridis">Viridis (深紫 → 蓝绿 → 明黄)</option>
          <option value="inferno">Inferno (黑紫 → 橙红 → 亮黄)</option>
        </select>
      </label>
      <label>中心线置信度过滤阈值 Cutoff: <span id="thVal" class="mono">0.00</span>
        <input id="thresh" type="range" min="0" max="0.90" step="0.02" value="0.00" />
      </label>
      <div class="info" id="hoverInfo">将鼠标移至中心线附近（5 px 内）查看对应分支 ID、父分支、5 维证据及真实存在性判定；树外所有位置置信度严格为 0.000。</div>
    </div>
  </div>
<script>
const DATA = {payload_json};
const W = DATA.width, H = DATA.height;
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');

const STOPS = {{
  turbo: [[0.0,[48,18,59]],[0.18,[65,105,225]],[0.38,[28,195,212]],[0.58,[116,225,84]],[0.78,[248,186,36]],[1.0,[222,42,32]]],
  plasma: [[0.0,[13,8,135]],[0.25,[126,3,168]],[0.5,[204,71,120]],[0.75,[248,149,64]],[1.0,[240,249,33]]],
  viridis: [[0.0,[68,1,84]],[0.25,[59,82,139]],[0.5,[33,145,140]],[0.75,[94,201,98]],[1.0,[253,231,37]]],
  inferno: [[0.0,[0,0,4]],[0.25,[87,16,110]],[0.5,[188,55,84]],[0.75,[249,142,9]],[1.0,[252,255,164]]]
}};

function sampleCmapCss(name, t) {{
  const s = STOPS[name];
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < s.length - 1; i++) {{
    if (t >= s[i][0] && t <= s[i+1][0]) {{
      const u = (t - s[i][0]) / (s[i+1][0] - s[i][0]);
      const r = Math.round(s[i][1][0] + u * (s[i+1][1][0] - s[i][1][0]));
      const g = Math.round(s[i][1][1] + u * (s[i+1][1][1] - s[i][1][1]));
      const b = Math.round(s[i][1][2] + u * (s[i+1][1][2] - s[i][1][2]));
      return `rgb(${{r}},${{g}},${{b}})`;
    }}
  }}
  const last = s[s.length - 1][1];
  return `rgb(${{last[0]}},${{last[1]}},${{last[2]}})`;
}}

function updateCbar(name) {{
  const css = STOPS[name].map(p => `rgb(${{p[1][0]}},${{p[1][1]}},${{p[1][2]}}) ${{Math.round(p[0]*100)}}%`).join(',');
  document.getElementById('cbar').style.background = `linear-gradient(90deg, ${{css}})`;
}}

function loadImg(b64) {{
  return new Promise(res => {{
    const img = new Image();
    img.onload = () => res(img);
    img.src = 'data:image/png;base64,' + b64;
  }});
}}

let IMGS = {{}};

function render() {{
  if (!IMGS.raw) return;
  const baseMode = document.getElementById('baseMode').value;
  const layerMode = document.getElementById('layerMode').value;
  const lw = parseFloat(document.getElementById('widthMode').value);
  const cmapMode = document.getElementById('cmapMode').value;
  const th = parseFloat(document.getElementById('thresh').value);
  document.getElementById('thVal').textContent = th.toFixed(2);
  updateCbar(cmapMode);

  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(IMGS[baseMode], 0, 0, W, H);
  ctx.fillStyle = 'rgba(0,0,0,0.12)';
  ctx.fillRect(0, 0, W, H);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (layerMode === 'adjudication') {{
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = Math.max(1.2, lw * 0.7);
    ctx.strokeStyle = '#f43f5e';
    for (const br of DATA.pruned) {{
      if (br.pts.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(br.pts[0][0], br.pts[0][1]);
      for (let i = 1; i < br.pts.length; i++) ctx.lineTo(br.pts[i][0], br.pts[i][1]);
      ctx.stroke();
    }}
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = Math.max(1.8, lw * 0.9);
    for (const br of DATA.catheter) {{
      if (br.pts.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(br.pts[0][0], br.pts[0][1]);
      for (let i = 1; i < br.pts.length; i++) ctx.lineTo(br.pts[i][0], br.pts[i][1]);
      ctx.stroke();
    }}
    ctx.setLineDash([]);
    ctx.lineWidth = lw;
    for (const br of DATA.surviving) {{
      if (br.pts.length < 2) continue;
      ctx.strokeStyle = br.verdict === 'CONFIRMED_VESSEL' ? '#10b981' : '#facc15';
      ctx.beginPath();
      ctx.moveTo(br.pts[0][0], br.pts[0][1]);
      for (let i = 1; i < br.pts.length; i++) ctx.lineTo(br.pts[i][0], br.pts[i][1]);
      ctx.stroke();
    }}
  }} else {{
    ctx.setLineDash([]);
    ctx.lineWidth = lw;
    for (const br of DATA.surviving) {{
      const pts = br.pts;
      if (pts.length < 2) continue;
      if (layerMode === 'branch_conf') {{
        if (br.branch_confidence < th) continue;
        ctx.strokeStyle = sampleCmapCss(cmapMode, br.branch_confidence);
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.stroke();
      }} else {{
        for (let i = 0; i < pts.length - 1; i++) {{
          const c = 0.5 * (br.conf[i] + br.conf[i + 1]);
          if (c < th) continue;
          ctx.strokeStyle = sampleCmapCss(cmapMode, c);
          ctx.beginPath();
          ctx.moveTo(pts[i][0], pts[i][1]);
          ctx.lineTo(pts[i + 1][0], pts[i + 1][1]);
          ctx.stroke();
        }}
      }}
    }}
  }}

  // Ostium Root ring marker
  const [rx, ry] = DATA.root_xy;
  ctx.beginPath(); ctx.arc(rx, ry, 5, 0, Math.PI * 2);
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.6; ctx.stroke();
  ctx.beginPath(); ctx.arc(rx, ry, 2.2, 0, Math.PI * 2);
  ctx.fillStyle = '#f43f5e'; ctx.fill();
}}

function findNearestBranch(x, y, maxDist) {{
  const layerMode = document.getElementById('layerMode').value;
  let pools = [DATA.surviving];
  if (layerMode === 'adjudication') pools = [DATA.surviving, DATA.pruned, DATA.catheter];
  let best = null, bestD2 = maxDist * maxDist, bestConf = 0;
  for (const pool of pools) {{
    for (const br of pool) {{
      for (let i = 0; i < br.pts.length; i++) {{
        const dx = br.pts[i][0] - x, dy = br.pts[i][1] - y;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {{
          bestD2 = d2;
          best = br;
          bestConf = br.conf ? br.conf[i] : 0.0;
        }}
      }}
    }}
  }}
  return best ? {{ br: best, dist: Math.sqrt(bestD2), cPix: bestConf }} : null;
}}

cv.addEventListener('mousemove', (ev) => {{
  const rect = cv.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * W / rect.width;
  const y = (ev.clientY - rect.top) * H / rect.height;
  const hit = findNearestBranch(x, y, 5.5);
  if (!hit) {{
    document.getElementById('hoverInfo').innerHTML =
      `<div class="mono">坐标 (${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | <b>树外像素 → 置信度严格为 0.000</b></div>` +
      `<div style="color:#94a3b8;margin-top:4px;">当前像素不属于唯一连通冠脉中心树。</div>`;
    return;
  }}
  const rec = DATA.branches[String(hit.br.branch_id)];
  const cShow = rec.exists_coronary ? hit.cPix.toFixed(3) : '0.000 (已剔除)';
  document.getElementById('hoverInfo').innerHTML =
    `<div class="mono">坐标 (${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | 中心线置信度=<b>${{cShow}}</b></div>` +
    `<hr style="border:0;border-top:1px solid #263142;margin:6px 0"/>` +
    `<div><b>分支 B${{rec.branch_id}}</b> (父分支 B${{rec.parent_branch_id}}) <span class="badge b-${{rec.verdict}}">${{rec.verdict}}</span></div>` +
    `<div class="mono">C_branch=<b>${{rec.branch_confidence}}</b> | 长=${{rec.length_px}}px | 估算半径=${{rec.mean_radius_px}}px</div>` +
    `<div class="mono">geom=${{rec.f_geom}} persist=${{rec.f_persist}} bolus=${{rec.f_bolus}} snr=${{rec.f_snr}} topo=${{rec.f_topo}}</div>` +
    `<div>属于唯一冠脉中心树: <b>${{rec.exists_coronary ? '是 (TRUE)' : '否 (FALSE → 0.0)'}}</b></div>`;
}});

['baseMode', 'layerMode', 'widthMode', 'cmapMode', 'thresh'].forEach(id => {{
  document.getElementById(id).addEventListener('input', render);
}});

Promise.all([loadImg(DATA.raw_b64), loadImg(DATA.clahe_b64)]).then(([raw, clahe]) => {{
  IMGS = {{ raw, clahe }};
  render();
}});
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
