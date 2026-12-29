"""Visualization & interactive HTML5 viewer for V4 (V3 vs Fix-Only vs V4, 11 endpoints, 3 regression ROIs)."""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors, font_manager
from matplotlib.collections import LineCollection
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
    return colors.LinearSegmentedColormap.from_list("prog_v4", base(np.linspace(0.06, 0.97, 256)))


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


def generate_v4_ablation_figure(
    seq_data: Dict[str, object],
    v3_mask: np.ndarray,
    v3_conf: np.ndarray,
    fix_data: Dict[str, object],
    v4_data: Dict[str, object],
    out_path: str,
) -> None:
    configure_cjk_font()
    cm_p = _prog_cmap()
    gray = _norm_disp(seq_data["I_clahe"][52])

    fig = plt.figure(figsize=(16.8, 5.8), dpi=185, facecolor="#0b0f14")
    gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.06, left=0.02, right=0.935, top=0.75, bottom=0.05)

    panels = [
        (
            _overlay_mask(gray, v3_mask, v3_conf, cm_p),
            "V3 基线 (t=52)",
            f"px={int(v3_mask.sum())} | 11个gap端点断离(10–44px)\nT019/T153/T169 均漏检",
        ),
        (
            _overlay_mask(gray, fix_data["tree_1px_mask"], fix_data["display_1px"], cm_p),
            "仅修复导出 (Fix-Only)",
            f"px={fix_data['n_tree_pixels']} | XOR={fix_data['verification']['rerasterize_xor_px']} | CC={fix_data['n_connected_components']}\n11处端点全部恢复至 0.00px",
        ),
        (
            _overlay_mask(gray, v4_data["tree_1px_mask"], v4_data["display_1px"], cm_p),
            "V4 全量 (残差细支+T挂载)",
            f"px={v4_data['n_tree_pixels']} | V={v4_data['verification']['n_nodes_V']}, E={v4_data['verification']['n_edges_E']} | T节点={v4_data['n_t_graft_nodes']}\nXOR={v4_data['verification']['rerasterize_xor_px']} | 最大端点距={v4_data['verification']['max_endpoint_dist_mask']:.1f}px",
        ),
    ]
    for i, (img, title, sub) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=28)
        ax.text(0.5, 1.015, sub, transform=ax.transAxes, ha="center", va="bottom", color="#94a3b8", fontsize=8.3)
        ax.axis("off")

    cax = fig.add_subplot(gs[0, 3])
    sm = cm.ScalarMappable(cmap=cm_p, norm=colors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("中心线综合评分 [0, 1]（树外严格=0）", color="#e2e8f0", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=8.5)
    plt.setp(cb.ax.get_yticklabels(), color="#e2e8f0")
    cb.outline.set_edgecolor("#475569")

    fig.suptitle("冠脉 DSA t=52 同条件对照：V3 vs 仅修复导出 vs V4 (残差细支发现 + T 节点内挂)", color="#ffffff", fontsize=14.2, fontweight="bold", y=0.94)
    fig.savefig(out_path, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_v4_regression_zoom_figure(
    seq_data: Dict[str, object],
    res_field: Dict[str, object],
    v3_mask: np.ndarray,
    fix_mask: np.ndarray,
    v4_data: Dict[str, object],
    graft_res: Dict[str, object],
    refs: Dict[str, List[Tuple[int, int]]],
    out_path: str,
) -> None:
    configure_cjk_font()
    v4_mask = v4_data["tree_1px_mask"]
    v4_new = v4_mask & (~fix_mask)
    fix_restored = fix_mask & (~v3_mask)

    from project_config import require_field
    rois = require_field('views')['v4_views']
    cols = ["t=51 原图", "t=52 原图", "V4 空间残差场 R_thin", "V3 1px 掩码", "Fix-Only 1px 掩码", "V4 1px + T节点 + 候选"]
    fig, axes = plt.subplots(len(rois), len(cols), figsize=(19.2, 10.2), dpi=170, facecolor="#0e1116")
    plt.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.03, hspace=0.14, wspace=0.05)

    t_nodes = [n for n in v4_data["nodes_table"] if n["node_type"] == "t_graft_node"]
    cands_only = [c for c in graft_res["candidates"] if c["status"] == "CANDIDATE_ONLY" and c["valid_pass"]]

    for ri, (rlbl, x0, x1, y0, y1, rspecs) in enumerate(rois):
        for ci, cname in enumerate(cols):
            ax = axes[ri, ci]
            if ci == 0:
                ax.imshow(_norm_disp(seq_data["I_clahe"][51][y0:y1, x0:x1]), cmap="gray")
            elif ci == 1:
                ax.imshow(_norm_disp(seq_data["I_clahe"][52][y0:y1, x0:x1]), cmap="gray")
            elif ci == 2:
                ax.imshow(np.clip(res_field["r_thin_gated"][y0:y1, x0:x1], 0, 1), cmap="magma", vmin=0, vmax=0.85)
            elif ci == 3:
                g = _norm_disp(seq_data["I_clahe"][52][y0:y1, x0:x1])
                rgb = np.stack([g * 0.72] * 3, axis=-1)
                rgb[v3_mask[y0:y1, x0:x1]] = [0.95, 0.85, 0.15]
                ax.imshow(rgb, interpolation="nearest")
            elif ci == 4:
                g = _norm_disp(seq_data["I_clahe"][52][y0:y1, x0:x1])
                rgb = np.stack([g * 0.72] * 3, axis=-1)
                rgb[v3_mask[y0:y1, x0:x1]] = [0.95, 0.85, 0.15]
                rgb[fix_restored[y0:y1, x0:x1]] = [0.22, 0.90, 0.98]
                ax.imshow(rgb, interpolation="nearest")
            else:
                g = _norm_disp(seq_data["I_clahe"][52][y0:y1, x0:x1])
                rgb = np.stack([g * 0.72] * 3, axis=-1)
                rgb[v3_mask[y0:y1, x0:x1]] = [0.95, 0.85, 0.15]
                rgb[fix_restored[y0:y1, x0:x1]] = [0.22, 0.90, 0.98]
                rgb[v4_new[y0:y1, x0:x1]] = [0.18, 0.96, 0.45]
                ax.imshow(rgb, interpolation="nearest")
                # Plot candidate-only dashed
                for c in cands_only:
                    pts = np.asarray(c["pts_int_yx"], dtype=np.int32)
                    in_r = (pts[:, 1] >= x0) & (pts[:, 1] < x1) & (pts[:, 0] >= y0) & (pts[:, 0] < y1)
                    if np.any(in_r):
                        ax.plot(pts[:, 1] - x0, pts[:, 0] - y0, color="#fb7185", ls=":", lw=1.0, alpha=0.8)
                # Plot T-graft nodes
                for tn in t_nodes:
                    tx, ty = int(tn["x"]), int(tn["y"])
                    if x0 <= tx < x1 and y0 <= ty < y1:
                        ax.scatter([tx - x0], [ty - y0], s=44, marker="D", facecolors="none", edgecolors="#ffffff", lw=1.3, zorder=6)

            for rname, rcol in rspecs:
                rp = refs[rname]
                if ci in (2, 3, 4):
                    ax.plot([p[0] - x0 for p in rp], [p[1] - y0 for p in rp], color=rcol, ls="--", lw=0.9, alpha=0.72)

            ax.set_xlim(-0.5, (x1 - x0) - 0.5)
            ax.set_ylim((y1 - y0) - 0.5, -0.5)
            if ri == 0:
                ax.set_title(cname, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
            if ci == 0:
                ax.set_ylabel(rlbl, color="#f8fafc", fontsize=9.8, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("V4 关键 ROI 放大复核（黄=V3已有，青=Fix-Only恢复gap断支，绿=V4新增残差细支，白菱形=T挂载节点）", color="#ffffff", fontsize=13.6, fontweight="bold", y=0.955)
    fig.savefig(out_path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


def _b64_png(arr_u8: np.ndarray, mode: str = "L") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_interactive_viewer_v4(
    t_star: int,
    seq_data: Dict[str, object],
    root_data: Dict[str, object],
    v3_mask: np.ndarray,
    fix_mask: np.ndarray,
    v4_data: Dict[str, object],
    graft_res: Dict[str, object],
    out_path: str,
) -> None:
    h, w = seq_data["I_clahe"][t_star].shape
    clahe_u8 = np.clip(np.round(_norm_disp(seq_data["I_clahe"][t_star], 0.5, 99.5) * 255.0), 0, 255).astype(np.uint8)
    v3_u8 = v3_mask.astype(np.uint8) * 255
    fix_u8 = fix_mask.astype(np.uint8) * 255

    surv_j = [
        {
            "branch_id": int(it["branch_id"]),
            "verdict": it["verdict"],
            "is_res": bool(it.get("is_residual_graft", False)),
            "pts": [[int(p[1]), int(p[0])] for p in it["pts_int_yx"]],
            "existence": [round(float(v), 3) for v in it["existence"]],
            "link": [round(float(v), 3) for v in it["link"]],
            "centering": [round(float(v), 3) for v in it["centering"]],
            "display": [round(float(v), 3) for v in it["display"]],
        }
        for it in v4_data["surviving_polylines"]
    ]
    cands_j = [
        {
            "cand_id": int(c["cand_id"]),
            "status": c["status"],
            "valid": bool(c["valid_pass"]),
            "val_score": float(c["val_score"]),
            "len": float(c["length_px"]),
            "reason": c.get("decision_reason", ""),
            "pts": c["pts_xy_preview"],
        }
        for c in graft_res["candidates"]
    ]
    t_nodes_j = [
        {"id": int(n["node_id"]), "x": int(n["x"]), "y": int(n["y"]), "type": n["node_type"], "tag": n["crossing_layer_tag"]}
        for n in v4_data["nodes_table"]
        if n["node_type"] in ("t_graft_node", "crossing_layer_node", "ostium_root")
    ]
    cath_j = [
        [[int(p[1]), int(p[0])] for p in it["pts_yx"]]
        for it in v4_data["catheter_polylines"]
    ]

    v = v4_data["verification"]
    payload = {
        "w": int(w), "h": int(h), "t_star": int(t_star),
        "root_xy": [int(root_data["root_yx"][1]), int(root_data["root_yx"][0])],
        "v_stats": v,
        "clahe_b64": _b64_png(clahe_u8, "L"),
        "v3_b64": _b64_png(v3_u8, "L"),
        "fix_b64": _b64_png(fix_u8, "L"),
        "surviving": surv_j,
        "cands": cands_j,
        "nodes": t_nodes_j,
        "catheter": cath_j,
        "branches": {str(r["branch_id"]): r for r in v4_data["records"]},
    }
    p_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>冠脉 DSA V4 中心树交互查看器 (t={t_star:02d})</title>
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
  .panel {{ flex: 1; min-width: 280px; max-width: 440px; display: flex; flex-direction: column; gap: 10px; }}
  label {{ font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }}
  select, input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  select {{ background: #0f151d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--text); align-items: center; }}
  .info {{ background: #0f151d; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; line-height: 1.5; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.4px; }}
  .badge {{ padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 600; display: inline-block; }}
  .b-CONFIRMED_VESSEL {{ background: #064e3b; color: #34d399; }}
  .b-UNCERTAIN_OR_LOW_CONTRAST {{ background: #422006; color: #facc15; }}
  .b-WEAK_BRIDGE_STRUCTURAL {{ background: #4c1d95; color: #e9d5ff; }}
  .b-RES {{ background: #0c4a6e; color: #7dd3fc; margin-left: 4px; }}
</style>
</head>
<body>
  <h1>冠脉 DSA V4 中心树交互查看器（固定 t = {t_star:02d}）</h1>
  <div class="sub">V={v['n_nodes_V']} · E={v['n_edges_E']} · CC={v['n_visual_cc_8']} · 无环树={str(v['is_logical_tree'])} · XOR={v['rerasterize_xor_px']} · 最大端点距={v['max_endpoint_dist_mask']}px · 1px像素={v['n_tree_pixels']} · T挂载节点={v4_data['n_t_graft_nodes']} · 树外严格=0.0</div>
  <div class="layout">
    <div class="box">
      <canvas id="cv" width="{w}" height="{h}"></canvas>
      <div id="cbar" class="cbar"></div>
      <div class="clbl"><span>0.00 (树外=0)</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.00</span></div>
    </div>
    <div class="box panel">
      <label>图层 Layer
        <select id="layer">
          <option value="display" selected>综合展示评分 (Display)</option>
          <option value="existence">存在评分 (Existence)</option>
          <option value="link">父子连接评分 (Link)</option>
          <option value="centering">中心定位评分 (Centering)</option>
          <option value="diff_source">来源对比 (主树/残差新增/导管)</option>
        </select>
      </label>
      <label>线宽 Line Width
        <select id="lw">
          <option value="1" selected>1 px (与PNG逐像素对齐)</option>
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
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showT" type="checkbox" checked /> T节点/交叉</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showCand" type="checkbox" checked /> 未挂候选</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showV3" type="checkbox" /> 叠V3掩码</label>
        <label style="flex-direction:row;align-items:center;gap:4px;color:#e5e7eb;"><input id="showCath" type="checkbox" /> 剥离导管</label>
      </div>
      <div class="info" id="info">将鼠标移至中心线或未挂候选查看精确分支ID、父支ID、节点ID、来源、双侧暗脊对比与备选边际。</div>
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
  const lw = parseFloat(document.getElementById('lw').value);
  const cm = document.getElementById('cmap').value;
  const th = parseFloat(document.getElementById('th').value);
  document.getElementById('thV').textContent = th.toFixed(2);
  document.getElementById('cbar').style.background = `linear-gradient(90deg, ${{STOPS[cm].map(p=>`rgb(${{p[1][0]}},${{p[1][1]}},${{p[1][2]}}) ${{Math.round(p[0]*100)}}%`).join(',')}})`;
  ctx.clearRect(0, 0, D.w, D.h);
  ctx.drawImage(IM.cl, 0, 0);
  ctx.fillStyle = 'rgba(0,0,0,0.16)'; ctx.fillRect(0, 0, D.w, D.h);
  if (document.getElementById('showV3').checked) {{ ctx.save(); ctx.globalAlpha = 0.35; ctx.drawImage(IM.v3, 0, 0); ctx.restore(); }}
  if (document.getElementById('showCath').checked) {{
    ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 1.6;
    for (const pts of D.catheter) {{ if (pts.length < 2) continue; ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke(); }}
  }}
  if (document.getElementById('showCand').checked) {{
    ctx.setLineDash([3, 3]); ctx.lineWidth = 1.2;
    for (const c of D.cands) {{
      if (c.status !== 'CANDIDATE_ONLY' || !c.valid) continue;
      ctx.strokeStyle = 'rgba(251,113,133,0.75)';
      ctx.beginPath(); ctx.moveTo(c.pts[0][0], c.pts[0][1]); for (const p of c.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke();
    }}
    ctx.setLineDash([]);
  }}
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.lineWidth = lw;
  if (layer === 'diff_source') {{
    for (const b of D.surviving) {{
      ctx.strokeStyle = b.is_res ? '#22c55e' : '#facc15';
      ctx.beginPath(); ctx.moveTo(b.pts[0][0], b.pts[0][1]); for (const p of b.pts.slice(1)) ctx.lineTo(p[0], p[1]); ctx.stroke();
    }}
  }} else {{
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
  if (document.getElementById('showT').checked) {{
    for (const n of D.nodes) {{
      if (n.type === 't_graft_node') {{
        ctx.save(); ctx.translate(n.x, n.y); ctx.rotate(Math.PI/4);
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.4; ctx.strokeRect(-3, -3, 6, 6);
        ctx.restore();
      }} else if (n.type === 'crossing_layer_node') {{
        ctx.beginPath(); ctx.arc(n.x, n.y, 3.2, 0, Math.PI*2); ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 1.0; ctx.stroke();
      }} else if (n.type === 'ostium_root') {{
        ctx.beginPath(); ctx.arc(n.x, n.y, 5, 0, Math.PI*2); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
        ctx.beginPath(); ctx.arc(n.x, n.y, 2.2, 0, Math.PI*2); ctx.fillStyle = '#f43f5e'; ctx.fill();
      }}
    }}
  }}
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
  let h = '';
  if (best) {{
    const r = D.branches[String(best.branch_id)];
    h += `<div class="mono">(${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | <b>B${{r.branch_id}}</b> (父B${{r.parent_branch_id}}, node ${{r.from_node_id}}→${{r.to_node_id}}) <span class="badge b-${{r.verdict}}">${{r.verdict}}</span>${{r.is_residual_graft?'<span class="badge b-RES">残差T挂载</span>':''}}</div>` +
         `<div class="mono">来源: ${{r.link_source}} | 转角=${{r.turn_deg}}° | 长=${{r.length_px}}px | r=${{r.mean_radius_px}}</div>` +
         `<div class="mono">存在=${{r.existence_score}} (DSA=${{r.existence_score_dsa_only}}) | 连接=${{r.link_score}} | 中心=${{r.centering_score}}</div>` +
         `<div class="mono">双侧暗脊对比: kf=${{r.bilat_a_kf_med}} (${{(r.bilat_a_kf_pos*100).toFixed(0)}}%), mc=${{r.bilat_mc_med}} (${{(r.bilat_mc_pos*100).toFixed(0)}}%)</div>` +
         `<div class="mono">端点: (${{r.from_x}},${{r.from_y}})→(${{r.to_x}},${{r.to_y}}) | 备选margin=${{r.alt_margin}}</div>`;
  }} else {{
    let bc = null, cd2 = 36;
    for (const c of D.cands) {{
      if (c.status !== 'CANDIDATE_ONLY') continue;
      for (const p of c.pts) {{
        const d2 = (p[0]-x)**2 + (p[1]-y)**2;
        if (d2 < cd2) {{ cd2 = d2; bc = c; }}
      }}
    }}
    if (bc) {{
      h += `<div class="mono">(${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | <b>未挂载候选 C${{bc.cand_id}}</b> (长=${{bc.len}}px, valid=${{bc.valid}}, score=${{bc.val_score}})</div>` +
           `<div class="mono">原因: ${{bc.reason}}</div>`;
    }} else {{
      h += `<div class="mono">(${{x.toFixed(0)}}, ${{y.toFixed(0)}}) | <b>树外像素 → 所有评分严格 = 0.000</b></div>`;
    }}
  }}
  document.getElementById('info').innerHTML = h;
}});
['layer','lw','cmap','th','showT','showCand','showV3','showCath'].forEach(id => document.getElementById(id).addEventListener('input', draw));
Promise.all([load(D.clahe_b64), load(D.v3_b64), load(D.fix_b64)]).then(([cl, v3, fx]) => {{ IM = {{cl, v3, fx}}; draw(); }});
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
