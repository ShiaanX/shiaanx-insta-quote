"""
program_sheet.py
----------------
Final step in the CNC planning pipeline. Produces a printable PDF program sheet.
"""

import json
import sys
import os
import copy
from datetime import datetime
from typing import Dict, List, Optional

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak, HRFlowable, KeepTogether
    )
except ImportError:
    print("ReportLab not found. Program sheet generation skipped.")
    sys.exit(0)


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

C_DARK    = colors.HexColor('#1a1a2e')
C_MID     = colors.HexColor('#16213e')
C_ACCENT  = colors.HexColor('#0f3460')
C_LIGHT   = colors.HexColor('#e8f0fe')
C_WHITE   = colors.white
C_BLACK   = colors.black
C_GRAY    = colors.HexColor('#6c757d')
C_LGRAY   = colors.HexColor('#dee2e6')

def _styles():
    base = getSampleStyleSheet(); s = {}
    s['title'] = ParagraphStyle('title', fontSize=20, fontName='Helvetica-Bold', textColor=C_WHITE, alignment=TA_LEFT, spaceAfter=2)
    s['subtitle'] = ParagraphStyle('subtitle', fontSize=10, fontName='Helvetica', textColor=C_LIGHT, alignment=TA_LEFT, spaceAfter=0)
    s['h1'] = ParagraphStyle('h1', fontSize=13, fontName='Helvetica-Bold', textColor=C_WHITE, alignment=TA_LEFT, spaceBefore=0, spaceAfter=0)
    s['h2'] = ParagraphStyle('h2', fontSize=11, fontName='Helvetica-Bold', textColor=C_DARK, spaceBefore=8, spaceAfter=4)
    s['body'] = ParagraphStyle('body', fontSize=8.5, fontName='Helvetica', textColor=C_BLACK, spaceAfter=2, leading=12)
    s['cell'] = ParagraphStyle('cell', fontSize=7.5, fontName='Helvetica', textColor=C_BLACK, leading=10)
    return s

def _p(text, style):
    text = str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return Paragraph(text, style)

def _header_table(left, right, bg=C_DARK, width=None):
    w = width or (A4[0] - 20*mm)
    t = Table([[left, right]], colWidths=[w * 0.65, w * 0.35])
    t.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,-1), bg), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'), ('LEFTPADDING',(0,0), (-1,-1), 6), ('RIGHTPADDING',(0,0),(-1,-1), 6), ('TOPPADDING', (0,0), (-1,-1), 8), ('BOTTOMPADDING',(0,0),(-1,-1), 8)]))
    return t


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def _build_job_header(data: Dict, part_name: str, programmer: str, revision: str, S) -> list:
    date = datetime.now().strftime('%Y-%m-%d')
    left = [_p(f'CNC PROGRAM SHEET', S['title']), _p(f'Part: {part_name} | Rev: {revision} | Date: {date}', S['subtitle']), _p(f'Programmer: {programmer}', S['subtitle'])]
    right = [_p(f'Material: {data.get("material", "--").upper()}', S['subtitle']), _p(f'Setups: {data.get("setup_count", "--")}', S['subtitle'])]
    w = A4[0] - 20*mm
    return [_header_table(Table([[i] for i in left], colWidths=[w*0.62]), Table([[i] for i in right], colWidths=[w*0.33]), bg=C_DARK, width=w), Spacer(1, 6*mm)]

def _build_setup_page(setup: Dict, data: Dict, S) -> list:
    sid = setup['setup_id']; label = setup['axis_label']
    flow = [_header_table(_p(f'SETUP {sid} -- {label}', S['h1']), _p(f'Clusters: {len(setup["cluster_ids"])}', S['subtitle']), bg=C_ACCENT), Spacer(1, 4*mm)]
    rows = [['No.', 'Operation', 'Tool', 'RPM', 'Feed', 'Time']]
    for i, step in enumerate(setup.get('machining_sequence', []), 1):
        rpm = step.get('rpm', '--')
        vf  = step.get('vf_mmpm', '--')
        time = f"{step.get('estimated_time_s', 0) / 60:.1f}m" if step.get('estimated_time_s') else '--'
        tool = step.get('tool_id', step.get('operations', ['--'])[0])
        
        rows.append([
            str(i), 
            step.get('feature_type', '--'), 
            tool, 
            str(rpm), 
            str(vf), 
            time
        ])
    w = A4[0] - 20*mm
    t = Table(rows, colWidths=[w*0.05, w*0.25, w*0.35, w*0.1, w*0.1, w*0.15])
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),C_ACCENT),('TEXTCOLOR',(0,0),(-1,0),C_WHITE),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('GRID',(0,0),(-1,-1),0.3,C_LGRAY),('ROWBACKGROUNDS',(0,1),(-1,-1),[C_WHITE, C_LIGHT])]))
    flow.append(t); flow.append(Spacer(1, 6*mm))
    return flow


def generate_program_sheet(params_data: Dict, output_path: str, part_name: str = 'Part', programmer: str = 'CNC-AI', revision: str = 'A'):
    S = _styles(); story = []
    story += _build_job_header(params_data, part_name, programmer, revision, S)
    for s in params_data.get('setups', []): story += _build_setup_page(s, params_data, S)
    doc = SimpleDocTemplate(output_path, pagesize=A4, leftMargin=10*mm, rightMargin=10*mm, topMargin=12*mm, bottomMargin=18*mm)
    doc.build(story)
    return output_path


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(1)
    with open(sys.argv[1]) as f: data = json.load(f)
    generate_program_sheet(data, sys.argv[2] if len(sys.argv)>2 else sys.argv[1].replace('.json', '.pdf'))
