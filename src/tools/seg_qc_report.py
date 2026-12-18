"""Pure-CPU deterministic Single-Case Segmentation QC HTML Report generator.

Performs 6-connectivity & 26-connectivity analysis, largest component ratio,
and 6-face volume boundary truncation detection. Renders a self-contained,
print-ready blue-white Chinese HTML report strictly verified by guardrails.py
(non-diagnostic compliance, zero numeric hallucination, zero PII, zero local paths).
"""

from __future__ import annotations

import html
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from src.agent.guardrails import (
    check_non_diagnostic_compliance,
    verify_numeric_consistency,
)
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ErrorCode, ToolResult
from src.tools.mpr_viewer import render_mpr_triptych_base64

_LOCAL_PATH_PATTERNS = [
    r"/home/[A-Za-z0-9._-]+",
    r"/Users/[A-Za-z0-9._-]+",
    r"/tmp/[A-Za-z0-9._-]+",
    r"/var/[A-Za-z0-9._-]+",
    r"[A-Za-z]:\\[A-Za-z0-9._\\-]+",
]

_FORBIDDEN_PII_MARKERS = [
    "PatientName",
    "PatientBirthDate",
    "raw_patient_id",
    "InstitutionName",
]


def _extract_visible_text(html_doc: str) -> str:
    """Extract human-readable text from HTML while removing <style>, <script>, and tags."""
    no_style = re.sub(r"<style[^>]*>.*?</style>", " ", html_doc, flags=re.IGNORECASE | re.DOTALL)
    no_script = re.sub(r"<script[^>]*>.*?</script>", " ", no_style, flags=re.IGNORECASE | re.DOTALL)
    no_tags = re.sub(r"<[^>]+>", " ", no_script)
    unescaped = html.unescape(no_tags)
    return re.sub(r"\s+", " ", unescaped).strip()


def _scan_html_for_leaks(html_doc: str) -> list[str]:
    """Ensure zero local disk paths or raw PII field names appear in HTML source."""
    # Exclude base64 image payloads from path regex matching
    stripped = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", html_doc)
    leaks: list[str] = []
    for pat in _LOCAL_PATH_PATTERNS:
        m = re.search(pat, stripped)
        if m:
            leaks.append(f"local_path:{m.group(0)}")
    for marker in _FORBIDDEN_PII_MARKERS:
        if marker in stripped:
            leaks.append(f"pii_marker:{marker}")
    return leaks


def analyze_mask_segmentation_qc(
    *,
    nifti_path: str | Path,
    mask_path: str | Path,
    pseudo_id: str,
    roi_id: str,
    roi_mask_hash: str = "",
    lobe_label: str = "UNKNOWN",
) -> ToolResult:
    """Compute deterministic 6/26-connectivity, largest component ratio, and 6-face boundary truncation."""
    img = nib.load(str(nifti_path))
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    mask_img = nib.load(str(mask_path))
    mask = np.asarray(mask_img.get_fdata()) > 0

    if mask.shape != vol.shape:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_MASK_IMAGE_GEOMETRY_MISMATCH,
            message=f"掩膜维度 {list(mask.shape)} 与 CT 影像维度 {list(vol.shape)} 不一致，拒绝生成质控报告。",
        )

    n_voxels = int(np.count_nonzero(mask))
    if n_voxels == 0:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_EMPTY_MASK,
            message="掩膜前景体素数为 0，无法生成分割质控报告。",
        )

    nx, ny, nz = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    zooms = img.header.get_zooms()[:3]
    sx, sy, sz = (round(float(zooms[0]), 3), round(float(zooms[1]), 3), round(float(zooms[2]), 3))
    voxel_vol_mm3 = sx * sy * sz
    volume_mm3 = round(n_voxels * voxel_vol_mm3, 2)
    volume_ml = round(volume_mm3 / 1000.0, 3)
    equiv_diam_mm = round((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0), 2)

    coords = np.argwhere(mask)
    x0, y0, z0 = (int(coords[:, 0].min()), int(coords[:, 1].min()), int(coords[:, 2].min()))
    x1, y1, z1 = (int(coords[:, 0].max()), int(coords[:, 1].max()), int(coords[:, 2].max()))
    dx_mm = round((x1 - x0 + 1) * sx, 2)
    dy_mm = round((y1 - y0 + 1) * sy, 2)
    dz_mm = round((z1 - z0 + 1) * sz, 2)
    max_extent_mm = round(max(dx_mm, dy_mm, dz_mm), 2)

    hu_vals = vol[mask]
    mean_hu = round(float(np.mean(hu_vals)), 1)
    median_hu = round(float(np.median(hu_vals)), 1)
    p5_hu = round(float(np.percentile(hu_vals, 5)), 1)
    p95_hu = round(float(np.percentile(hu_vals, 95)), 1)

    # 6-connectivity (face-connected) & 26-connectivity (full 3x3x3)
    struct6 = ndimage.generate_binary_structure(3, 1)
    struct26 = ndimage.generate_binary_structure(3, 3)

    lbl6, cc6_count = ndimage.label(mask, structure=struct6)
    sizes6 = np.bincount(lbl6.ravel())[1:] if cc6_count > 0 else np.array([0])
    cc6_largest = int(sizes6.max()) if len(sizes6) else 0
    cc6_ratio_pct = round(100.0 * cc6_largest / n_voxels, 2)

    lbl26, cc26_count = ndimage.label(mask, structure=struct26)
    sizes26 = np.bincount(lbl26.ravel())[1:] if cc26_count > 0 else np.array([0])
    cc26_largest = int(sizes26.max()) if len(sizes26) else 0
    cc26_ratio_pct = round(100.0 * cc26_largest / n_voxels, 2)

    # 6-face volume boundary truncation detection
    boundary_specs = [
        ("z_min", "下缘 (Z 轴下界)", f"Z = 0", int(np.count_nonzero(mask[:, :, 0]))),
        ("z_max", "上缘 (Z 轴上界)", f"Z = {nz - 1}", int(np.count_nonzero(mask[:, :, nz - 1]))),
        ("y_min", "前缘 (Y 轴前界)", f"Y = 0", int(np.count_nonzero(mask[:, 0, :]))),
        ("y_max", "后缘 (Y 轴后界)", f"Y = {ny - 1}", int(np.count_nonzero(mask[:, ny - 1, :]))),
        ("x_min", "右缘 (X 轴右界)", f"X = 0", int(np.count_nonzero(mask[0, :, :]))),
        ("x_max", "左缘 (X 轴左界)", f"X = {nx - 1}", int(np.count_nonzero(mask[nx - 1, :, :]))),
    ]
    boundary_checks: list[dict[str, Any]] = []
    truncated_faces: list[dict[str, Any]] = []
    for key, label_zh, coord_str, touch_n in boundary_specs:
        is_trunc = touch_n > 0
        item = {
            "face_key": key,
            "face_label": label_zh,
            "boundary_coord": coord_str,
            "touching_voxels": touch_n,
            "is_truncated": is_trunc,
        }
        boundary_checks.append(item)
        if is_trunc:
            truncated_faces.append(item)

    has_truncation = len(truncated_faces) > 0
    has_fragmentation = (int(cc26_count) > 1) or (cc26_ratio_pct < 95.0)
    overall_status = "WARN" if (has_truncation or has_fragmentation) else "PASS"

    alerts: list[str] = []
    for tf in truncated_faces:
        alerts.append(
            f"{tf['face_label']}（{tf['boundary_coord']}）截断 {tf['touching_voxels']} 体素："
            "当前测得体积仅代表扫描覆盖范围内，进入队列体积或形状组学统计前建议复核或剔除。"
        )
    if has_fragmentation:
        alerts.append(
            f"检测到 26 连通分量数为 {int(cc26_count)}（最大连通分量占比 {cc26_ratio_pct:.2f}%）："
            "存在离散碎块或噪点风险，建议在站内阅片台复核并微调掩膜边界。"
        )

    metrics = {
        "pseudo_id": pseudo_id,
        "roi_id": roi_id,
        "roi_mask_hash": roi_mask_hash or "N/A",
        "lobe_label": lobe_label or "UNKNOWN",
        "volume_shape": [nx, ny, nz],
        "max_indices": [nx - 1, ny - 1, nz - 1],
        "spacing_mm": [sx, sy, sz],
        "n_voxels": n_voxels,
        "volume_mm3": volume_mm3,
        "volume_ml": volume_ml,
        "equiv_diameter_mm": equiv_diam_mm,
        "bbox_xyz": [x0, y0, z0, x1, y1, z1],
        "bbox_extent_mm": [dx_mm, dy_mm, dz_mm],
        "max_extent_mm": max_extent_mm,
        "intensity_hu": {
            "mean": mean_hu,
            "median": median_hu,
            "p5": p5_hu,
            "p95": p95_hu,
        },
        "connectivity": {
            "cc6_count": int(cc6_count),
            "cc6_largest_voxels": cc6_largest,
            "cc6_largest_ratio_pct": cc6_ratio_pct,
            "cc26_count": int(cc26_count),
            "cc26_largest_voxels": cc26_largest,
            "cc26_largest_ratio_pct": cc26_ratio_pct,
        },
        "boundary_checks": boundary_checks,
        "has_truncation": has_truncation,
        "truncated_face_count": len(truncated_faces),
        "has_fragmentation": has_fragmentation,
        "overall_status": overall_status,
        "alerts": alerts,
        "constants": [6, 26, 95, 95.0, 5, 1, 0],
    }
    return ToolResult(ok=True, message="单病例分割质控体素指标计算完成。", data=metrics)


def _render_seg_qc_html(metrics: dict[str, Any], triptych: dict[str, dict[str, Any]]) -> str:
    """Render a single-page, self-contained, print-ready blue-white Chinese HTML report."""
    conn = metrics["connectivity"]
    hu = metrics["intensity_hu"]
    shape = metrics["volume_shape"]
    sp = metrics["spacing_mm"]
    bbox = metrics["bbox_xyz"]
    ext = metrics["bbox_extent_mm"]

    status_badge = (
        '<span class="badge badge-warn">需复核（存在截断/碎裂告警）</span>'
        if metrics["overall_status"] == "WARN"
        else '<span class="badge badge-pass">通过（连通与边界完整）</span>'
    )

    if metrics["alerts"]:
        alert_items = "".join(f"<li>{html.escape(a)}</li>" for a in metrics["alerts"])
        alert_html = f"""
        <section class="alert-box alert-warn">
          <div class="alert-title">重点质控告警（定量统计前置提醒）</div>
          <ul>{alert_items}</ul>
        </section>
        """
    else:
        alert_html = """
        <section class="alert-box alert-ok">
          <div class="alert-title">质控状态正常</div>
          <p>该掩膜未触及扫描体积边界，且 26 连通主分量结构完整，可直接进入下游定量特征提取。</p>
        </section>
        """

    boundary_rows = []
    for b in metrics["boundary_checks"]:
        st = (
            f'<span class="tag-warn">截断 ({b["touching_voxels"]} 体素)</span>'
            if b["is_truncated"]
            else '<span class="tag-ok">未截断</span>'
        )
        boundary_rows.append(
            f"<tr><td>{html.escape(b['face_label'])}</td>"
            f"<td><code>{html.escape(b['boundary_coord'])}</code></td>"
            f"<td>{b['touching_voxels']}</td>"
            f"<td>{st}</td></tr>"
        )

    plane_titles = {"axial": "轴位 (Axial)", "coronal": "冠状位 (Coronal)", "sagittal": "矢状位 (Sagittal)"}
    thumb_cards = []
    for pkey in ("axial", "coronal", "sagittal"):
        info = triptych.get(pkey)
        if not info:
            continue
        thumb_cards.append(
            f"""
            <div class="thumb-card">
              <img src="{info['data_uri']}" alt="{plane_titles[pkey]}" />
              <div class="thumb-cap">{plane_titles[pkey]} · 第 {info['slice_index']} / {info['slice_count']} 层</div>
            </div>
            """
        )

    gen_date = datetime.now(timezone.utc).strftime("%Y-%m-%d UTC")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>分割质控报告 - {html.escape(metrics['pseudo_id'])} - {html.escape(metrics['roi_id'])}</title>
<style>
  :root {{
    --navy: #0f3d7a;
    --blue: #1d63b8;
    --ice: #f0f6ff;
    --border: #cbdcf2;
    --text: #1e293b;
    --muted: #64748b;
    --warn-bg: #fff7ed;
    --warn-bd: #ea580c;
    --warn-tx: #9a3412;
    --ok-bg: #f0fdf4;
    --ok-bd: #16a34a;
    --ok-tx: #166534;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 18px;
    font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, -apple-system, sans-serif;
    background: #eef4fb; color: var(--text); font-size: 13px; line-height: 1.5;
  }}
  .page {{
    max-width: 900px; margin: 0 auto; background: #ffffff;
    border: 1px solid var(--border); border-radius: 10px;
    padding: 20px 24px; box-shadow: 0 6px 24px rgba(15, 61, 122, 0.08);
  }}
  .disclaimer {{
    background: #eff6ff; border-left: 4px solid var(--blue);
    color: var(--navy); padding: 8px 12px; border-radius: 4px;
    font-size: 12px; margin-bottom: 14px;
  }}
  header {{
    display: flex; justify-content: space-between; align-items: flex-start;
    border-bottom: 2px solid var(--navy); padding-bottom: 10px; margin-bottom: 14px;
  }}
  h1 {{ margin: 0; font-size: 20px; color: var(--navy); }}
  .submeta {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .badge {{
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    font-weight: 700; font-size: 12px; white-space: nowrap;
  }}
  .badge-pass {{ background: var(--ok-bg); color: var(--ok-tx); border: 1px solid var(--ok-bd); }}
  .badge-warn {{ background: var(--warn-bg); color: var(--warn-tx); border: 1px solid var(--warn-bd); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px;
  }}
  .kpi {{
    background: var(--ice); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
  }}
  .kpi-label {{ font-size: 11px; color: var(--muted); }}
  .kpi-val {{ font-size: 17px; font-weight: 700; color: var(--navy); margin-top: 2px; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .alert-box {{
    border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; page-break-inside: avoid;
  }}
  .alert-warn {{ background: var(--warn-bg); border: 1px solid var(--warn-bd); color: var(--warn-tx); }}
  .alert-ok {{ background: var(--ok-bg); border: 1px solid var(--ok-bd); color: var(--ok-tx); }}
  .alert-title {{ font-weight: 700; margin-bottom: 4px; }}
  .alert-box ul {{ margin: 4px 0 0 18px; padding: 0; }}
  .alert-box p {{ margin: 4px 0 0; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  h2 {{
    font-size: 14px; color: var(--navy); margin: 0 0 8px;
    border-left: 3px solid var(--blue); padding-left: 8px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid var(--border); padding: 6px 8px; text-align: left; }}
  th {{ background: var(--ice); color: var(--navy); font-weight: 600; }}
  .tag-ok {{ color: var(--ok-tx); font-weight: 600; }}
  .tag-warn {{ color: var(--warn-tx); font-weight: 700; }}
  .thumbs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 6px; }}
  .thumb-card {{
    border: 1px solid var(--border); border-radius: 6px; padding: 6px;
    text-align: center; background: #0f172a; page-break-inside: avoid;
  }}
  .thumb-card img {{ max-width: 100%; height: 150px; object-fit: contain; image-rendering: pixelated; }}
  .thumb-cap {{ color: #e2e8f0; font-size: 11px; margin-top: 4px; }}
  footer {{
    margin-top: 14px; padding-top: 8px; border-top: 1px solid var(--border);
    display: flex; justify-content: space-between; color: var(--muted); font-size: 11px;
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .page {{ box-shadow: none; border: none; max-width: 100%; padding: 8px; }}
    * {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
  }}
</style>
</head>
<body>
  <div class="page">
    <div class="disclaimer"><strong>非诊断科研合规声明：</strong>{html.escape(NON_DIAGNOSTIC_DISCLAIMER)}</div>
    <header>
      <div>
        <h1>单病例医学影像分割质控报告</h1>
        <div class="submeta">
          脱敏病例编号：<strong>{html.escape(metrics['pseudo_id'])}</strong> ·
          病灶编号：<strong>{html.escape(metrics['roi_id'])}</strong> ·
          解剖肺叶：{html.escape(metrics['lobe_label'])} ·
          掩膜哈希：<code>{html.escape(str(metrics['roi_mask_hash'])[:16])}</code>
        </div>
      </div>
      <div>{status_badge}</div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">前景体素数</div>
        <div class="kpi-val">{metrics['n_voxels']}</div>
        <div class="kpi-sub">间距 {sp[0]} × {sp[1]} × {sp[2]} mm</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">实测物理体积</div>
        <div class="kpi-val">{metrics['volume_mm3']} mm³</div>
        <div class="kpi-sub">约 {metrics['volume_ml']} mL · 等效径 {metrics['equiv_diameter_mm']} mm</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">26 连通分量 / 主分量占比</div>
        <div class="kpi-val">{conn['cc26_count']} / {conn['cc26_largest_ratio_pct']}%</div>
        <div class="kpi-sub">6 连通分量 {conn['cc6_count']}（占比 {conn['cc6_largest_ratio_pct']}%）</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">掩膜内 CT 强度（HU）</div>
        <div class="kpi-val">{hu['mean']} HU</div>
        <div class="kpi-sub">中位 {hu['median']} · P5 {hu['p5']} · P95 {hu['p95']}</div>
      </div>
    </section>

    {alert_html}

    <section class="two-col">
      <div>
        <h2>连通性检查表（6 连通 / 26 连通）</h2>
        <table>
          <thead>
            <tr><th>连通定义</th><th>分量总数</th><th>最大分量体素</th><th>主分量占比</th></tr>
          </thead>
          <tbody>
            <tr>
              <td>6 连通（面邻接）</td>
              <td>{conn['cc6_count']}</td>
              <td>{conn['cc6_largest_voxels']}</td>
              <td>{conn['cc6_largest_ratio_pct']}%</td>
            </tr>
            <tr>
              <td>26 连通（全邻接）</td>
              <td>{conn['cc26_count']}</td>
              <td>{conn['cc26_largest_voxels']}</td>
              <td>{conn['cc26_largest_ratio_pct']}%</td>
            </tr>
          </tbody>
        </table>
        <h2 style="margin-top:12px">三维包围盒与体积几何</h2>
        <table>
          <tbody>
            <tr><th>扫描体积维度</th><td>{shape[0]} × {shape[1]} × {shape[2]} 体素</td></tr>
            <tr><th>ROI 包围盒坐标</th><td>X [{bbox[0]}..{bbox[3]}], Y [{bbox[1]}..{bbox[4]}], Z [{bbox[2]}..{bbox[5]}]</td></tr>
            <tr><th>三维物理跨度</th><td>{ext[0]} × {ext[1]} × {ext[2]} mm（最大跨度 {metrics['max_extent_mm']} mm）</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <h2>三维边界截断检查表（6 向边界）</h2>
        <table>
          <thead>
            <tr><th>扫描边界</th><th>索引面</th><th>触边体素</th><th>状态</th></tr>
          </thead>
          <tbody>
            {''.join(boundary_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>三视图代表切片（MPR 确定性渲染）</h2>
      <div class="thumbs">
        {''.join(thumb_cards)}
      </div>
    </section>

    <footer>
      <span>ClinResearch Agent 纯 CPU 确定性分割质控模块</span>
      <span>报告日期：{gen_date}</span>
    </footer>
  </div>
</body>
</html>
"""


def generate_seg_qc_html_report(
    *,
    nifti_path: str | Path,
    mask_path: str | Path,
    output_dir: str | Path,
    pseudo_id: str,
    roi_id: str,
    roi_mask_hash: str = "",
    lobe_label: str = "UNKNOWN",
    lung_mask_path: str | Path | None = None,
) -> ToolResult:
    """Run deterministic seg-QC, render print-ready Chinese HTML, and enforce guardrails + zero-leakage gate."""
    analysis = analyze_mask_segmentation_qc(
        nifti_path=nifti_path,
        mask_path=mask_path,
        pseudo_id=pseudo_id,
        roi_id=roi_id,
        roi_mask_hash=roi_mask_hash,
        lobe_label=lobe_label,
    )
    if not analysis.ok:
        return analysis

    metrics = analysis.data
    triptych = render_mpr_triptych_base64(nifti_path, mask_path, lung_mask_path=lung_mask_path)
    html_doc = _render_seg_qc_html(metrics, triptych)

    # Mandatory Guardrails & Zero-Leakage Gate
    visible_text = _extract_visible_text(html_doc)
    # Remove date string and hash prefix from numeric check so calendar/hex digits don't create false positives
    visible_for_num = re.sub(r"\b20\d{2}-\d{2}-\d{2}\s*UTC\b", "", visible_text)
    if roi_mask_hash:
        visible_for_num = visible_for_num.replace(str(roi_mask_hash)[:16], "")
    visible_for_num = visible_for_num.replace(pseudo_id, "").replace(roi_id, "")

    comp_res = check_non_diagnostic_compliance(visible_text)
    facts_for_num = {
        **metrics,
        "triptych_slices": [
            {"idx": v["slice_index"], "cnt": v["slice_count"]} for v in triptych.values()
        ],
    }
    num_res = verify_numeric_consistency(visible_for_num, facts_for_num)
    leaks = _scan_html_for_leaks(html_doc)

    if not comp_res.ok or not num_res.ok or leaks:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_SEG_QC_COMPLIANCE_FAILED,
            message="分割质控 HTML 报告未通过合规/数值一致性/脱敏防泄露门禁，已阻断输出。",
            data={
                "non_diagnostic_ok": comp_res.ok,
                "numeric_consistency_ok": num_res.ok,
                "unmatched_numbers": num_res.data.get("unmatched_numbers", []),
                "leaks": leaks,
            },
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"{pseudo_id}_{roi_id}_分割质控报告.html"
    json_path = out_dir / f"{pseudo_id}_{roi_id}_seg_qc.json"
    html_path.write_text(html_doc, encoding="utf-8")
    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    return ToolResult(
        ok=True,
        message="单病例分割质控 HTML 报告生成完成（已通过非诊断、零数值幻觉与零路径泄露校验）。",
        data={
            **metrics,
            "html_path": str(html_path),
            "json_path": str(json_path),
            "compliance_verified": True,
        },
    )
