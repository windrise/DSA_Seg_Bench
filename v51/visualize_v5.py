"""V5 visualization figures & self-contained interactive HTML5 viewer.

Generates:
  - 01_v4_vs_v5_overview.png (V4 vs V5 progressive score, decoupled Link score, and Artifact/Link triage map)
  - 02_v5_audit_rois.png (Zoomed before/after panels for top-left region, B32/B98 split, T019/B92, T153/B94)
  - interactive_confidence_viewer_v5.html (pixel-exact 1px mode, decoupled layers, V4 overlay, triage/removed layers)
"""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors, font_manager
from matplotlib.gridspec import GridSpec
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
    return colors.LinearSegmentedColormap.from_list("prog_v5", base(np.linspace(0.06, 0.97, 256)))


def _norm_disp(img: np.ndarray, lo_p: float = 0.5, hi_p: float = 99.5) -> np.ndarray:
    lo = float(np.percentile(img, lo_p))
    hi = float(np.percentile(img, hi_p))
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _overlay_mask(gray: np.ndarray, mask: np.ndarray, conf: np.ndarray, cm_obj, dil: bool = True) -> np.ndarray:
    rgb = np.stack([gray * 0.84] * 3, axis=-1).astype(np.float32)
    if dil:
        m_d = cv2.dilate(mask.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        c_d = cv2.dilate(conf.astype(np.float32), np.ones((2, 2), np.uint8))
    else:
        m_d, c_d = mask, conf
    if np.any(m_d):
        rgb[m_d] = cm_obj(np.clip(c_d[m_d], 0.0, 1.0))[..., :3]
    return rgb


def _b64_png(arr_u8: np.ndarray, mode: str = "L") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _triage_color_rgb(e: Dict[str, object]) -> Tuple[float, float, float]:
    at = str(e.get("artifact_triage", "KEEP_CONFIRMED"))
    ls = str(e.get("link_status", "STABLE_LINK"))
    ra = str(e.get("reparent_action", "UNCHANGED"))
    src = str(e.get("link_source", ""))
    if at == "SUSPECTED_ARTIFACT_FLAGGED":
        return (0.98, 0.25, 0.48)  # rose-magenta
    if ra.startswith("REPARENTED"):
        return (0.55, 0.98, 0.20)  # lime
    if ls == "UNCERTAIN_LINK":
        return (0.99, 0.78, 0.14)  # amber
    if at == "KEEP_UNCERTAIN_LOW_CONTRAST":
        return (0.72, 0.48, 0.99)  # violet
    if src in ("factored_parent_stub", "factored_shared_prefix"):
        return (0.22, 0.74, 0.97)  # sky
    return (0.18, 0.88, 0.56)      # emerald


def generate_v5_overview_figure(
    t_star: int,
    seq_data: Dict[str, object],
    v4_mask: np.ndarray,
    v4_disp: np.ndarray,
    v5_mask: np.ndarray,
    v5_disp: np.ndarray,
    v5_link: np.ndarray,
    v5_nodes: List[Dict[str, object]],
    v5_edges: List[Dict[str, object]],
    v5_polys_yx: Dict[int, np.ndarray],
    bt_before: Dict[str, object],
    bt_after: Dict[str, object],
    n_removed: int,
    n_merged: int,
    n_swaps: int,
    out_path: str,
) -> None:
    configure_cjk_font()
    cm_p = _prog_cmap()
    gray = _norm_disp(seq_data["I_clahe"][t_star])

    fig = plt.figure(figsize=(18.6, 5.9), dpi=180, facecolor="#0b0f14")
    gs = GridSpec(1, 5, width_ratios=[1, 1, 1, 1, 0.045], wspace=0.055, left=0.015, right=0.94, top=0.74, bottom=0.05)

    p0 = _overlay_mask(gray, v4_mask, v4_disp, cm_p)
    p1 = _overlay_mask(gray, v5_mask, v5_disp, cm_p)
    p2 = _overlay_mask(gray, v5_mask, v5_link, cm_p)

    # Categorical triage panel
    p3 = np.stack([gray * 0.78] * 3, axis=-1).astype(np.float32)
    surv = [e for e in v5_edges if e["in_final_tree"]]
    for e in surv:
        pts = v5_polys_yx[int(e["branch_id"])]
        col = _triage_color_rgb(e)
        for dy in (0, 1):
            for dx in (0, 1):
                iy = np.clip(pts[:, 0] + dy, 0, 511)
                ix = np.clip(pts[:, 1] + dx, 0, 511)
                p3[iy, ix] = col

    n_sus = sum(1 for e in surv if e.get("artifact_triage") == "SUSPECTED_ARTIFACT_FLAGGED")
    n_unc = sum(1 for e in surv if e.get("link_status") == "UNCERTAIN_LINK")
    n_low = sum(1 for e in surv if e.get("artifact_triage") == "KEEP_UNCERTAIN_LOW_CONTRAST")

    panels = [
        (
            p0,
            "V4 基线 (t=52)",
            f"px={int(v4_mask.sum())} | E={bt_before['n_edges']}\n回走: 父子{bt_before['n_parent_child_reversed_edges']} / 兄弟{bt_before['n_sibling_shared_pairs']} / ABA{bt_before['n_edges_with_aba']}",
        ),
        (
            p1,
            "V5 综合展示评分",
            f"px={int(v5_mask.sum())} | E={len(surv)} | 合并重复={n_merged}\n剔除高置信伪影={n_removed} | 树外严格=0",
        ),
        (
            p2,
            "V5 解耦父子连接评分 (Link)",
            f"重评改父={n_swaps} | 连接不确定={n_unc}\n回走: 父子{bt_after['n_parent_child_reversed_edges']} / 兄弟{bt_after['n_sibling_shared_pairs']} / ABA{bt_after['n_edges_with_aba']}",
        ),
        (
            p3,
            "V5 存在/连接/分叉状态分级",
            f"绿=确认 橙=连接存疑 粉红=疑伪影({n_sus})\n紫=低对比({n_low}) 蓝=拆分主干 柠绿=改父({n_swaps})",
        ),
    ]
    for i, (img, title, sub) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.set_title(title, color="#f8fafc", fontsize=11.0, fontweight="bold", pad=28)
        ax.text(0.5, 1.015, sub, transform=ax.transAxes, ha="center", va="bottom", color="#94a3b8", fontsize=8.0)
        if i == 3:
            for n in v5_nodes:
                if n["node_type"] in ("bif_factored_pc", "bif_factored_sib"):
                    ax.scatter([n["x"]], [n["y"]], s=14, marker="s", facecolors="none", edgecolors="#38bdf8", linewidths=0.9)
                elif n["node_type"] == "bif_reparent_t":
                    ax.scatter([n["x"]], [n["y"]], s=26, marker="D", facecolors="none", edgecolors="#a3e635", linewidths=1.2)
                elif n["node_type"] == "ostium_root":
                    ax.scatter([n["x"]], [n["y"]], s=40, marker="o", facecolors="#f43f5e", edgecolors="#ffffff", linewidths=1.2)
        ax.axis("off")

    cax = fig.add_subplot(gs[0, 4])
    sm = cm.ScalarMappable(cmap=cm_p, norm=colors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("V5 评分 [0, 1]（非概率，树外=0）", color="#e2e8f0", fontsize=9.5)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=8.2)
    plt.setp(cb.ax.get_yticklabels(), color="#e2e8f0")
    cb.outline.set_edgecolor("#475569")

    fig.suptitle(
        "冠脉 DSA t=52 同条件对照：V4 → V5（全局去回走与重复合并 + 父支稳定性重评 + 解耦伪影分级）",
        color="#ffffff", fontsize=13.5, fontweight="bold", y=0.94,
    )
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_v5_audit_rois_figure(
    t_star: int,
    seq_data: Dict[str, object],
    v4_edges: List[Dict[str, object]],
    v4_polys_yx: Dict[int, np.ndarray],
    v5_nodes: List[Dict[str, object]],
    v5_edges: List[Dict[str, object]],
    v5_polys_yx: Dict[int, np.ndarray],
    removed_artifacts: List[Dict[str, object]],
    merged_duplicates: List[Dict[str, object]],
    out_path: str,
) -> None:
    """Plot 4 zoomed audit ROIs comparing raw t=51/52, V4 overlay, and V5 triage/split overlay."""
    configure_cjk_font()
    g51 = _norm_disp(seq_data["I_clahe"][max(0, t_star - 1)])
    g52 = _norm_disp(seq_data["I_clahe"][t_star])
    t_pre_idx = int(seq_data["pre_indices"][min(5, len(seq_data["pre_indices"]) - 1)]) if seq_data.get("pre_indices") else 5
    gpre = _norm_disp(seq_data["I_clahe"][t_pre_idx])

    from project_config import require_field
    rois = require_field('views')['v51_views']

    fig, axes = plt.subplots(4, 4, figsize=(14.4, 13.8), dpi=170, facecolor="#0b0f14")
    col_titles = [f"造影前 t={t_pre_idx:02d}", f"邻帧 t={t_star-1:02d}", f"V4 叠加 (t={t_star:02d})", f"V5 状态叠加 (t={t_star:02d})"]

    surv_v4 = [e for e in v4_edges if e["in_final_tree"]]
    surv_v5 = [e for e in v5_edges if e["in_final_tree"]]
    merged_bids = {int(m["short_bid"]) for m in merged_duplicates}

    for r_idx, (rname, x0, x1, y0, y1) in enumerate(rois):
        # Pre
        axes[r_idx, 0].imshow(gpre[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        # t-1
        axes[r_idx, 1].imshow(g51[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        # V4
        ax_v4 = axes[r_idx, 2]
        ax_v4.imshow(g52[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        for e in surv_v4:
            bid = int(e["branch_id"])
            pts = v4_polys_yx[bid]
            inside = (pts[:, 1] >= x0 - 2) & (pts[:, 1] <= x1 + 2) & (pts[:, 0] >= y0 - 2) & (pts[:, 0] <= y1 + 2)
            if not np.any(inside):
                continue
            c = "#38bdf8" if e.get("is_residual_graft") else "#facc15"
            ax_v4.plot(pts[:, 1] - x0, pts[:, 0] - y0, color=c, linewidth=1.35, alpha=0.92)
            if np.any(inside):
                mid = pts[np.where(inside)[0][len(np.where(inside)[0]) // 2]]
                if 3 <= mid[1] - x0 <= (x1 - x0) - 3 and 3 <= mid[0] - y0 <= (y1 - y0) - 3:
                    ax_v4.text(mid[1] - x0 + 1.5, mid[0] - y0 - 1.5, f"B{bid}", color="#ffffff", fontsize=5.8, fontweight="bold")
        ax_v4.set_xlim(0, x1 - x0 - 1)
        ax_v4.set_ylim(y1 - y0 - 1, 0)

        # V5
        ax_v5 = axes[r_idx, 3]
        ax_v5.imshow(g52[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        # Plot removed/merged dashed first
        for m in merged_duplicates:
            sb = int(m["short_bid"])
            if sb in v4_polys_yx:
                pts = v4_polys_yx[sb]
                if np.any((pts[:, 1] >= x0) & (pts[:, 1] <= x1) & (pts[:, 0] >= y0) & (pts[:, 0] <= y1)):
                    ax_v5.plot(pts[:, 1] - x0, pts[:, 0] - y0, color="#fb923c", linestyle="--", linewidth=1.2, alpha=0.9)
        for rem in removed_artifacts:
            pts = np.asarray([[p[1], p[0]] for p in rem["poly_xy"]], dtype=np.int32)
            if np.any((pts[:, 1] >= x0) & (pts[:, 1] <= x1) & (pts[:, 0] >= y0) & (pts[:, 0] <= y1)):
                ax_v5.plot(pts[:, 1] - x0, pts[:, 0] - y0, color="#ef4444", linestyle=":", linewidth=1.5, alpha=0.95)
        for e in surv_v5:
            bid = int(e["branch_id"])
            pts = v5_polys_yx[bid]
            inside = (pts[:, 1] >= x0 - 2) & (pts[:, 1] <= x1 + 2) & (pts[:, 0] >= y0 - 2) & (pts[:, 0] <= y1 + 2)
            if not np.any(inside):
                continue
            rgb = _triage_color_rgb(e)
            ax_v5.plot(pts[:, 1] - x0, pts[:, 0] - y0, color=rgb, linewidth=1.5, alpha=0.95)
            idx_in = np.where(inside)[0]
            if idx_in.size >= 4:
                mid = pts[idx_in[idx_in.size // 2]]
                if 3 <= mid[1] - x0 <= (x1 - x0) - 3 and 3 <= mid[0] - y0 <= (y1 - y0) - 3:
                    v4id = str(e.get("v4_branch_id", bid))
                    lbl = f"B{bid}" if v4id == str(bid) else f"B{bid}({v4id})"
                    ax_v5.text(mid[1] - x0 + 1.5, mid[0] - y0 - 1.5, lbl, color="#f8fafc", fontsize=5.3, fontweight="bold")
        for n in v5_nodes:
            nx_, ny_ = int(n["x"]), int(n["y"])
            if x0 <= nx_ < x1 and y0 <= ny_ < y1:
                if n["node_type"] in ("bif_factored_pc", "bif_factored_sib"):
                    ax_v5.scatter([nx_ - x0], [ny_ - y0], s=26, marker="s", facecolors="none", edgecolors="#38bdf8", linewidths=1.1, zorder=5)
                elif n["node_type"] == "bif_reparent_t":
                    ax_v5.scatter([nx_ - x0], [ny_ - y0], s=32, marker="D", facecolors="none", edgecolors="#a3e635", linewidths=1.2, zorder=5)
        ax_v5.set_xlim(0, x1 - x0 - 1)
        ax_v5.set_ylim(y1 - y0 - 1, 0)

        axes[r_idx, 0].set_ylabel(rname, color="#f8fafc", fontsize=9.2, fontweight="bold")
        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], color="#e2e8f0", fontsize=10.2, fontweight="bold", pad=8)

    fig.suptitle(
        "V5 重点复核局部放大对照（绿=确认 · 橙=连接存疑 · 粉红=疑伪影保留 · 虚橙=归并重复 · 虚红=高置信剔除 · 蓝框=拆分节点）",
        color="#ffffff", fontsize=11.6, fontweight="bold", y=0.975,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.955])
    fig.savefig(out_path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_interactive_viewer_v5(
    t_star: int,
    seq_data: Dict[str, object],
    root_data: Dict[str, object],
    v4_mask: np.ndarray,
    v5_nodes: List[Dict[str, object]],
    v5_edges: List[Dict[str, object]],
    v5_polys_yx: Dict[int, np.ndarray],
    px_arrays: Dict[str, Dict[int, List[float]]],
    removed_artifacts: List[Dict[str, object]],
    merged_duplicates_polys: List[Dict[str, object]],
    catheter_polylines_xy: List[List[List[int]]],
    verification: Dict[str, object],
    bt_before: Dict[str, object],
    bt_after: Dict[str, object],
    n_swaps: int,
    out_path: str,
) -> None:
    """Create standalone self-contained HTML5 viewer aligned pixel-for-pixel with V5 1px PNG."""
    h, w = v4_mask.shape
    clahe_u8 = (np.clip(_norm_disp(seq_data["I_clahe"][t_star]), 0, 1) * 255).astype(np.uint8)
    v4_u8 = (v4_mask.astype(np.uint8)) * 255

    surv_j = []
    branches_meta: Dict[str, Dict[str, object]] = {}
    for e in v5_edges:
        if not e["in_final_tree"]:
            continue
        bid = int(e["branch_id"])
        pts = v5_polys_yx[bid]
        pts_xy = [[int(p[1]), int(p[0])] for p in pts]
        surv_j.append(
            {
                "branch_id": bid,
                "pts": pts_xy,
                "display": px_arrays["display"][bid],
                "existence": px_arrays["existence"][bid],
                "link": px_arrays["link"][bid],
                "centering": px_arrays["centering"][bid],
                "triage_rgb": [int(round(c * 255)) for c in _triage_color_rgb(e)],
                "artifact_triage": str(e.get("artifact_triage", "KEEP_CONFIRMED")),
                "link_status": str(e.get("link_status", "STABLE_LINK")),
                "reparent_action": str(e.get("reparent_action", "UNCHANGED")),
            }
        )
        branches_meta[str(bid)] = {
            "branch_id": bid,
            "v4_branch_id": str(e.get("v4_branch_id", bid)),
            "parent_branch_id": int(e["parent_branch_id"]),
            "v4_parent_branch_id": int(e.get("v4_parent_branch_id", e["parent_branch_id"])),
            "from_node_id": int(e["from_node_id"]),
            "to_node_id": int(e["to_node_id"]),
            "from_xy": [int(e["from_x"]), int(e["from_y"])],
            "to_xy": [int(e["to_x"]), int(e["to_y"])],
            "length_px": float(e.get("length_px", 0.0)),
            "mean_radius_px": float(e.get("mean_radius_px", 0.0)),
            "link_source": str(e.get("link_source", "")),
            "existence_score": float(e.get("existence_score", 0.0)),
            "link_score": float(e.get("link_score", 0.0)),
            "centering_score": float(e.get("centering_score", 0.0)),
            "existence_status": str(e.get("existence_status", "")),
            "link_status": str(e.get("link_status", "")),
            "artifact_triage": str(e.get("artifact_triage", "")),
            "artifact_score": float(e.get("artifact_score", 0.0)),
            "artifact_reasons": str(e.get("artifact_reasons", "")),
            "alt_parent_branch_id": int(e.get("alt_parent_branch_id", -1)),
            "alt_margin": e.get("alt_margin"),
            "frame_stability": e.get("frame_stability"),
            "ambiguity_flag": bool(e.get("ambiguity_flag", False)),
            "reparent_action": str(e.get("reparent_action", "UNCHANGED")),
            "bilat_a_kf_med": float(e.get("bilat_a_kf_med_v5", 0.0)),
            "bilat_a_kf_pos": float(e.get("bilat_a_kf_pos_v5", 0.0)),
            "bilat_a_pre_med": float(e.get("bilat_a_pre_med_v5", 0.0)),
            "t_static_ratio": float(e.get("t_static_ratio", 0.0)),
            "f_persist_val": float(e.get("f_persist_val", 0.0)),
        }

    nodes_j = [
        {"id": int(n["node_id"]), "x": int(n["x"]), "y": int(n["y"]), "type": str(n["node_type"])}
        for n in v5_nodes
    ]
    rem_j = [
        {"branch_id": int(r["branch_id"]), "v4": str(r["v4_branch_id"]), "art": float(r["artifact_score"]), "reasons": ";".join(r["reasons"]), "pts": r["poly_xy"]}
        for r in removed_artifacts
    ]

    payload = {
        "w": int(w),
        "h": int(h),
        "t_star": int(t_star),
        "clahe_b64": _b64_png(clahe_u8, "L"),
        "v4_b64": _b64_png(v4_u8, "L"),
        "surviving": surv_j,
        "nodes": nodes_j,
        "removed": rem_j,
        "merged": merged_duplicates_polys,
        "catheter": catheter_polylines_xy,
        "branches": branches_meta,
    }
    p_json = json.dumps(payload, ensure_ascii=False)
    v = verification

    n_sus = sum(1 for e in v5_edges if e["in_final_tree"] and e.get("artifact_triage") == "SUSPECTED_ARTIFACT_FLAGGED")
    n_unc = sum(1 for e in v5_edges if e["in_final_tree"] and e.get("link_status") == "UNCERTAIN_LINK")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>冠脉 DSA V5.1 中心树交互查看器 (t={t_star:02d})</title>
<style>
  :root {{ color-scheme: dark; --bg: #0b0f14; --card: #131922; --border: #263142; --text: #e5e7eb; --muted: #94a3b8; --accent: #38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 16px; background: var(--bg); color: var(--text); font-family: "Noto Sans CJK SC", system-ui, sans-serif; }}
  h1 {{ font-size: 17px; margin: 0 0 4px 0; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; line-height: 1.5; }}
  .layout {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: flex-start; }}
  .box {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
  canvas {{ width: 512px; max-width: 92vw; height: auto; border: 1px solid #334155; border-radius: 6px; cursor: crosshair; background: #000; display: block; image-rendering: pixelated; }}
  .cbar {{ height: 11px; border-radius: 5px; margin-top: 8px; border: 1px solid #334155; }}
  .clbl {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .panel {{ flex: 1; min-width: 300px; max-width: 460px; display: flex; flex-direction: column; gap: 10px; }}
  label {{ font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }}
  select, input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  select {{ background: #0f151d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--text); align-items: center; }}
  .info {{ background: #0f151d; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; line-height: 1.55; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.2px; }}
  .legend {{ font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 8px; }}
  .dot {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; margin-right: 3px; vertical-align: middle; }}
  .badge {{ padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 600; display: inline-block; margin-left: 3px; }}
  .b-KEEP_CONFIRMED {{ background: #064e3b; color: #34d399; }}
  .b-SUSPECTED_ARTIFACT_FLAGGED {{ background: #881337; color: #fda4af; }}
  .b-KEEP_UNCERTAIN_LOW_CONTRAST {{ background: #4c1d95; color: #e9d5ff; }}
  .b-UNCERTAIN_LINK {{ background: #78350f; color: #fde047; }}
</style>
</head>
<body>
  <h1>冠脉 DSA V5.1 中心树交互查看器（固定 t = {t_star:02d}，评分非概率，N/A 表示无有效比较）</h1>
  <div class="sub">
    V={v['n_nodes_V']} · E={v['n_edges_E']} · CC={v['n_visual_cc_8']} · 无环树={str(v['is_logical_tree'])} · XOR={v['rerasterize_xor_px']} · 端点距={v['max_endpoint_dist_mask']}px · 1px像素={v['n_tree_pixels']} · 树外=0.0<br/>
    去回走: 父子 {bt_before['n_parent_child_reversed_edges']}→{bt_after['n_parent_child_reversed_edges']} · 兄弟 {bt_before['n_sibling_shared_pairs']}→{bt_after['n_sibling_shared_pairs']} · ABA {bt_before['n_edges_with_aba']}→{bt_after['n_edges_with_aba']} · 合并重复={len(merged_duplicates_polys)} · 改父={n_swaps} · 连接存疑={n_unc} · 疑伪影保留={n_sus} · 高置信剔除={len(removed_artifacts)}
  </div>
  <div class="layout">
    <div class="box">
      <canvas id="cv" width="{w}" height="{h}"></canvas>
      <div id="cbar" class="cbar"></div>
      <div class="clbl"><span>0.00 (树外=0)</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.00</span></div>
    </div>
    <div class="box panel">
      <label>图层 Layer
        <select id="layer">
          <option value="triage" selected>分级状态 (确认/连接存疑/疑伪影/拆分)</option>
          <option value="display">综合展示评分 (Display)</option>
          <option value="existence">存在评分 (Existence - 解耦)</option>
          <option value="link">父子连接评分 (Link - 解耦)</option>
          <option value="centering">中心定位评分 (Centering)</option>
        </select>
      </label>
      <label>线宽 Line Width
        <select id="lw">
          <option value="1" selected>1 px (逐像素与PNG对齐)</option>
          <option value="2">2 px (清晰浏览)</option>
          <option value="3">3 px (演示加粗)</option>
        </select>
      </label>
      <label>渐进色 Colormap
        <select id="cmap">
          <option value="turbo" selected>Turbo</option>
          <option value="plasma">Plasma</option>
          <option value="viridis">Viridis</option>
        </select>
      </label>
      <label>显示阈值 Cutoff: <span id="thV" class="mono">0.00</span>
        <input id="th" type="range" min="0" max="0.95" step="0.02" value="0" />
      </label>
      <div class="row">
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showSus" type="checkbox" checked /> 疑伪影</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showNodes" type="checkbox" checked /> 拆分/改父节点</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showRem" type="checkbox" checked /> 已剔除/归并</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showV4" type="checkbox" /> 叠V4掩码</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showCath" type="checkbox" /> 剥离导管</label>
      </div>
      <div class="legend">
        <span><span class="dot" style="background:#2ee08f"></span>确认</span>
        <span><span class="dot" style="background:#fcc724"></span>连接存疑</span>
        <span><span class="dot" style="background:#fa407a"></span>疑伪影(保留)</span>
        <span><span class="dot" style="background:#b87afc"></span>低对比</span>
        <span><span class="dot" style="background:#38bdf8"></span>拆分主干</span>
        <span><span class="dot" style="background:#8cfa33"></span>改父</span>
      </div>
      <div class="info" id="info">将鼠标移至中心线、虚线剔除或归并分支查看精确 ID、V4 映射、存在/连接解耦评分、备选父支、跨帧稳定性及伪影依据。</div>
    </div>
  </div>
<script>
const D = {p_json};
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const STOPS = {{
  turbo: [[0,[48,18,59]],[0.18,[65,105,225]],[0.38,[28,195,212]],[0.58,[116,225,84]],[0.78,[248,186,36]],[1,[222,42,32]]],
  plasma: [[0,[13,8,135]],[0.25,[126,3,168]],[0.5,[204,71,120]],[0.75,[248,149,64]],[1,[240,249,33]]],
  viridis: [[0,[68,1,84]],[0.25,[59,82,139]],[0.5,[33,145,140]],[0.75,[94,201,98]],[1,[253,231,37]]]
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
  const lw = parseInt(document.getElementById('lw').value, 10);
  const cm = document.getElementById('cmap').value;
  const th = parseFloat(document.getElementById('th').value);
  const showSus = document.getElementById('showSus').checked;
  document.getElementById('thV').textContent = th.toFixed(2);
  document.getElementById('cbar').style.background = `linear-gradient(90deg, ${{STOPS[cm].map(p=>`rgb(${{p[1][0]}},${{p[1][1]}},${{p[1][2]}}) ${{Math.round(p[0]*100)}}%`).join(',')}})`;
  ctx.clearRect(0, 0, D.w, D.h);
  ctx.drawImage(IM.cl, 0, 0);
  ctx.fillStyle = 'rgba(0,0,0,0.18)'; ctx.fillRect(0, 0, D.w, D.h);
  if (document.getElementById('showV4').checked) {{ ctx.save(); ctx.globalAlpha = 0.35; ctx.drawImage(IM.v4, 0, 0); ctx.restore(); }}
  if (document.getElementById('showCath').checked) {{
    ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 1.4;
    for (const pts of D.catheter) {{ if (pts.length < 2) continue; ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke(); }}
  }}
  if (document.getElementById('showRem').checked) {{
    ctx.setLineDash([3, 2]); ctx.lineWidth = 1.2;
    ctx.strokeStyle = 'rgba(251,146,60,0.85)';
    for (const m of D.merged) {{ if (m.pts.length < 2) continue; ctx.beginPath(); ctx.moveTo(m.pts[0][0], m.pts[0][1]); for (const p of m.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke(); }}
    ctx.setLineDash([2, 2]); ctx.strokeStyle = 'rgba(239,68,68,0.92)';
    for (const r of D.removed) {{ if (r.pts.length < 2) continue; ctx.beginPath(); ctx.moveTo(r.pts[0][0], r.pts[0][1]); for (const p of r.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke(); }}
    ctx.setLineDash([]);
  }}
  for (const b of D.surviving) {{
    if (!showSus && b.artifact_triage === 'SUSPECTED_ARTIFACT_FLAGGED') continue;
    if (layer === 'triage') {{
      ctx.fillStyle = `rgb(${{b.triage_rgb[0]}},${{b.triage_rgb[1]}},${{b.triage_rgb[2]}})`;
      if (lw === 1) {{
        for (const p of b.pts) ctx.fillRect(p[0], p[1], 1, 1);
      }} else {{
        ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath(); ctx.moveTo(b.pts[0][0], b.pts[0][1]); for (const p of b.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke();
      }}
    }} else {{
      const arr = b[layer];
      if (lw === 1) {{
        for (let i = 0; i < b.pts.length; i++) {{
          if (arr[i] < th) continue;
          ctx.fillStyle = col(cm, arr[i]);
          ctx.fillRect(b.pts[i][0], b.pts[i][1], 1, 1);
        }}
      }} else {{
        ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        for (let i = 0; i < b.pts.length - 1; i++) {{
          const v = 0.5 * (arr[i] + arr[i+1]);
          if (v < th) continue;
          ctx.strokeStyle = col(cm, v);
          ctx.beginPath(); ctx.moveTo(b.pts[i][0], b.pts[i][1]); ctx.lineTo(b.pts[i+1][0], b.pts[i+1][1]); ctx.stroke();
        }}
      }}
    }}
  }}
  if (document.getElementById('showNodes').checked) {{
    for (const n of D.nodes) {{
      if (n.type === 'bif_factored_pc' || n.type === 'bif_factored_sib') {{
        ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.0; ctx.strokeRect(n.x - 2, n.y - 2, 4, 4);
      }} else if (n.type === 'bif_reparent_t') {{
        ctx.save(); ctx.translate(n.x, n.y); ctx.rotate(Math.PI/4);
        ctx.strokeStyle = '#a3e635'; ctx.lineWidth = 1.2; ctx.strokeRect(-3, -3, 6, 6);
        ctx.restore();
      }} else if (n.type === 't_graft_node') {{
        ctx.save(); ctx.translate(n.x, n.y); ctx.rotate(Math.PI/4);
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.0; ctx.strokeRect(-2.5, -2.5, 5, 5);
        ctx.restore();
      }} else if (n.type === 'ostium_root') {{
        ctx.beginPath(); ctx.arc(n.x, n.y, 4.5, 0, Math.PI*2); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.beginPath(); ctx.arc(n.x, n.y, 2, 0, Math.PI*2); ctx.fillStyle = '#f43f5e'; ctx.fill();
      }}
    }}
  }}
}}
cv.addEventListener('mousemove', ev => {{
  const rect = cv.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * D.w / rect.width;
  const y = (ev.clientY - rect.top) * D.h / rect.height;
  let best = null, bd2 = 36;
  for (const b of D.surviving) {{
    for (const p of b.pts) {{
      const d2 = (p[0]-x)**2 + (p[1]-y)**2;
      if (d2 < bd2) {{ bd2 = d2; best = b; }}
    }}
  }}
  let h = '';
  if (best) {{
    const r = D.branches[String(best.branch_id)];
    h += `<div class="mono">(${{x.toFixed(0)}},${{y.toFixed(0)}}) | <b>B${{r.branch_id}}</b> (v4=${{r.v4_branch_id}}) 父=B${{r.parent_branch_id}} (v4父=B${{r.v4_parent_branch_id}}) node ${{r.from_node_id}}→${{r.to_node_id}}</div>` +
         `<div><span class="badge b-${{r.artifact_triage}}">${{r.artifact_triage}}</span>${{r.link_status==='UNCERTAIN_LINK'?'<span class="badge b-UNCERTAIN_LINK">UNCERTAIN_LINK</span>':''}}</div>` +
         `<div class="mono">存在=${{r.existence_score.toFixed(4)}} (${{r.existence_status}}) | 连接=${{r.link_score.toFixed(4)}} (${{r.link_status}}) | 中心=${{r.centering_score.toFixed(4)}}</div>` +
         `<div class="mono">来源=${{r.link_source}} | 动作=${{r.reparent_action}} | 长=${{r.length_px}}px r=${{r.mean_radius_px}}</div>` +
         `<div class="mono">备选父=${{r.alt_parent_branch_id>0?'B'+r.alt_parent_branch_id:'无'}} margin=${{(r.alt_margin==null?'N/A':r.alt_margin.toFixed(4))}} 共同帧胜率=${{(r.frame_stability==null?'N/A':r.frame_stability.toFixed(2))}} 标疑=${{r.ambiguity_flag}}</div>` +
         `<div class="mono">伪影分=${{r.artifact_score.toFixed(3)}} | pre静态比=${{r.t_static_ratio}} preBilat=${{r.bilat_a_pre_med}} kfBilat=${{r.bilat_a_kf_med}}(${{(r.bilat_a_kf_pos*100).toFixed(0)}}%) fpv=${{r.f_persist_val}}</div>` +
         `<div class="mono">依据: ${{r.artifact_reasons}}</div>`;
  }} else {{
    let bm = null, md2 = 36;
    for (const m of D.merged) for (const p of m.pts) {{ const d2=(p[0]-x)**2+(p[1]-y)**2; if(d2<md2){{md2=d2;bm=m;}} }}
    let br = null, rd2 = 36;
    for (const r of D.removed) for (const p of r.pts) {{ const d2=(p[0]-x)**2+(p[1]-y)**2; if(d2<rd2){{rd2=d2;br=r;}} }}
    if (br && rd2 <= md2) {{
      h += `<div class="mono">(${{x.toFixed(0)}},${{y.toFixed(0)}}) | <b>已剔除高置信伪影 B${{br.branch_id}} (v4=${{br.v4}})</b> art=${{br.art.toFixed(3)}}</div><div class="mono">依据: ${{br.reasons}}</div>`;
    }} else if (bm) {{
      h += `<div class="mono">(${{x.toFixed(0)}},${{y.toFixed(0)}}) | <b>已归并重复 B${{bm.short_bid}} (v4=${{bm.short_v4}}) → B${{bm.long_bid}}</b></div><div class="mono">含2px=${{bm.contained_frac_2px}} 独有=${{bm.unique_px_gt_2p5}}px valley=${{bm.valley_frac}}</div>`;
    }} else {{
      h += `<div class="mono">(${{x.toFixed(0)}},${{y.toFixed(0)}}) | <b>树外像素 → 所有评分严格 = 0.000</b></div>`;
    }}
  }}
  document.getElementById('info').innerHTML = h;
}});
['layer','lw','cmap','th','showSus','showNodes','showRem','showV4','showCath'].forEach(id => document.getElementById(id).addEventListener('input', draw));
Promise.all([load(D.clahe_b64), load(D.v4_b64)]).then(([cl, v4]) => {{ IM = {{cl, v4}}; draw(); }});
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
