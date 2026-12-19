"""Pure-CPU deterministic research group-meeting PPTX exporter (python-pptx).

Builds an editable blue-white academic slide deck containing:
1. Title slide (cohort title + non-diagnostic research badge)
2. Cohort & methodology overview
3. Quantitative statistical highlights table
4. Embedded high-DPI figures (optional, when file paths exist)
5. Single-case seg-QC highlights & mandatory non-diagnostic disclaimer
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from src.agent.guardrails import check_non_diagnostic_compliance
from src.core.contracts import NON_DIAGNOSTIC_DISCLAIMER, ErrorCode, ToolResult

_BLUE_PRIMARY = RGBColor(0x1D, 0x4E, 0xD8)
_SLATE_DARK = RGBColor(0x0F, 0x17, 0x2A)
_SLATE_MUTED = RGBColor(0x47, 0x55, 0x69)
_BG_LIGHT = RGBColor(0xF1, 0xF5, 0xF9)


def _set_slide_title(slide: Any, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.65))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = _BLUE_PRIMARY


def _add_bullets(slide: Any, lines: list[str], *, left: float = 0.7, top: float = 1.25, width: float = 11.9, height: float = 5.2, font_size: int = 16) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"• {line}"
        p.space_after = Pt(10)
        p.font.size = Pt(font_size)
        p.font.color.rgb = _SLATE_DARK


def export_research_ppt(
    *,
    output_path: str | Path,
    title: str = "肺结节影像组学定量科研汇报",
    cohort_summary: dict[str, Any] | None = None,
    stats_result: dict[str, Any] | None = None,
    figure_paths: list[str | Path] | None = None,
    seg_qc_summary: dict[str, Any] | None = None,
) -> ToolResult:
    """Deterministically assemble an editable .pptx slide deck with zero LLM hallucinations."""
    cohort = cohort_summary or {}
    stats = stats_result or {}
    seg_qc = seg_qc_summary or {}
    figs = [Path(p) for p in (figure_paths or []) if Path(p).is_file()]

    # Non-diagnostic compliance check on user-supplied text fields
    joined_text = f"{title} {cohort.get('research_question', '')} {cohort.get('notes', '')}"
    comp = check_non_diagnostic_compliance(joined_text)
    if not comp.ok:
        return ToolResult(
            ok=False,
            error_code=ErrorCode.ERR_NON_DIAGNOSTIC_VIOLATION,
            message="PPT 标题或备注包含非诊断红线词，已阻断导出。",
            data=comp.data,
        )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = _BG_LIGHT

    tbox = s1.shapes.add_textbox(Inches(0.9), Inches(2.1), Inches(11.5), Inches(1.4))
    tf = tbox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = _BLUE_PRIMARY

    sub = s1.shapes.add_textbox(Inches(0.9), Inches(3.65), Inches(11.5), Inches(1.2))
    stf = sub.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sp.text = f"ClinResearch Agent 确定性科研汇报包  |  生成日期：{date_str}\n研究队列：{cohort.get('cohort_id', 'N/A')}  |  纳入样本：{stats.get('n_patients', cohort.get('n_patients', 0))} 例脱敏患者"
    sp.font.size = Pt(18)
    sp.font.color.rgb = _SLATE_MUTED

    disc = s1.shapes.add_textbox(Inches(0.9), Inches(6.5), Inches(11.5), Inches(0.6))
    dtf = disc.text_frame
    dtf.word_wrap = True
    dp = dtf.paragraphs[0]
    dp.text = f"合规声明：{NON_DIAGNOSTIC_DISCLAIMER}"
    dp.font.size = Pt(12)
    dp.font.color.rgb = _SLATE_MUTED

    # Slide 2: Cohort & Methodology Overview
    s2 = prs.slides.add_slide(blank_layout)
    _set_slide_title(s2, "一、研究队列与方法学护栏")
    m_lines = [
        f"队列编号：{cohort.get('cohort_id', 'N/A')}（脱敏匿名化处理，原始 PII 零入上下文）",
        f"纳入患者数：{stats.get('n_patients', cohort.get('n_patients', 0))} 例（分组分布：{stats.get('group_patient_counts', 'N/A')}）",
        f"影像模型版本锁定：{cohort.get('imaging_model_version', 'monai_lung_nodule + pyradiomics_ibsi')}",
        f"多重比较校正：{stats.get('fdr_method', 'Benjamini-Hochberg FDR')}",
        f"防泄露交叉验证策略：{stats.get('cv_strategy', 'GroupKFold-5 (patient_hash)')}",
    ]
    if cohort.get("research_question"):
        m_lines.insert(0, f"研究问题：{cohort['research_question']}")
    _add_bullets(s2, m_lines)

    # Slide 3: Quantitative Statistical Highlights Table
    s3 = prs.slides.add_slide(blank_layout)
    _set_slide_title(s3, "二、确定性统计结果摘要")
    summary_lines = [
        f"检验特征总数：{stats.get('n_features_tested', 0)} 项",
        f"FDR 校正后显著特征数（p_fdr < 0.05）：{stats.get('n_fdr_significant', 0)} 项",
    ]
    if stats.get("patient_cv_auc") is not None:
        summary_lines.append(f"患者级交叉验证 AUC：{float(stats['patient_cv_auc']):.4f}")
    _add_bullets(s3, summary_lines, top=1.15, height=1.5, font_size=16)

    top_tests = list(stats.get("group_tests") or [])[:5]
    if top_tests:
        rows = len(top_tests) + 1
        tbl_shape = s3.shapes.add_table(rows, 4, Inches(0.7), Inches(2.9), Inches(11.9), Inches(0.55 * rows))
        tbl = tbl_shape.table
        headers = ["特征名称", "检验方法", "p_raw", "p_fdr"]
        for c, h in enumerate(headers):
            cell = tbl.cell(0, c)
            cell.text = h
            cell.text_frame.paragraphs[0].font.bold = True
            cell.text_frame.paragraphs[0].font.size = Pt(14)
        for r_idx, row in enumerate(top_tests, start=1):
            tbl.cell(r_idx, 0).text = str(row.get("feature", ""))
            tbl.cell(r_idx, 1).text = str(row.get("test_used", ""))
            tbl.cell(r_idx, 2).text = f"{float(row.get('p_raw', 0.0)):.4f}"
            tbl.cell(r_idx, 3).text = f"{float(row.get('p_fdr', 0.0)):.4f}"
            for c in range(4):
                tbl.cell(r_idx, c).text_frame.paragraphs[0].font.size = Pt(13)

    # Slide 4+: Embedded Figures (up to 2 per slide, max 4 slides)
    if figs:
        for i in range(0, min(len(figs), 8), 2):
            sf = prs.slides.add_slide(blank_layout)
            _set_slide_title(sf, "三、确定性统计与质控图表")
            batch = figs[i : i + 2]
            if len(batch) == 1:
                sf.shapes.add_picture(str(batch[0]), Inches(1.2), Inches(1.2), width=Inches(10.8))
            else:
                sf.shapes.add_picture(str(batch[0]), Inches(0.6), Inches(1.5), width=Inches(5.8))
                sf.shapes.add_picture(str(batch[1]), Inches(6.9), Inches(1.5), width=Inches(5.8))

    # Final Slide: Seg-QC Summary & Disclaimer
    sl = prs.slides.add_slide(blank_layout)
    _set_slide_title(sl, "四、分割质控要点与合规声明")
    qc_lines: list[str] = []
    if seg_qc:
        conn = seg_qc.get("connectivity") or {}
        qc_lines.extend([
            f"代表病例状态：{seg_qc.get('overall_status', 'N/A')}（{seg_qc.get('pseudo_id', '')} / {seg_qc.get('roi_id', '')}）",
            f"6/26 连通分量：cc6={conn.get('cc6_count', 'N/A')}，cc26={conn.get('cc26_count', 'N/A')}（最大占比 {conn.get('cc26_largest_ratio_pct', 'N/A')}%）",
            f"边界截断检测：{'存在截断告警' if seg_qc.get('has_truncation') else '未触及扫描边界'}（截断面数：{seg_qc.get('truncated_face_count', 0)}）",
        ])
    else:
        qc_lines.append("本次汇报未附带单病例分割质控摘要，可在 M4/M6 中一键补齐。")
    qc_lines.append(f"免责声明：{NON_DIAGNOSTIC_DISCLAIMER}")
    qc_lines.append("所有统计数值、AUC、p 值均由确定性引擎直接写入，未经过大模型估算或改写。")
    _add_bullets(sl, qc_lines)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))

    return ToolResult(
        ok=True,
        message="组会汇报 PPTX 导出完成（纯 CPU 确定性拼装，零数值幻觉）。",
        data={
            "pptx_path": str(out),
            "slide_count": len(prs.slides),
            "embedded_figures": min(len(figs), 8),
            "size_bytes": out.stat().st_size,
            "non_diagnostic_verified": True,
        },
    )
