# =============================================================================
# GreenEDM — Attendance & Marks Upload Module
# File: pages/upload_marks.py
# Institution: Arts & Science College — Information Technology Department
# Features: PDF upload, marks extraction, prediction, class-wise summary report
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import pdfplumber
import io
import re
import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, PageBreak)
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

st.set_page_config(page_title="GreenEDM — Upload Marks & Attendance",
                   page_icon="📂", layout="wide")

st.markdown("""
<style>
.main-header{background:linear-gradient(135deg,#1D5C3A,#1D9E75);padding:1.5rem;
 border-radius:12px;color:white;text-align:center;margin-bottom:1.5rem}
.sec-hdr{background:#E1F5EE;border-left:4px solid #1D9E75;padding:.5rem 1rem;
 border-radius:0 8px 8px 0;font-weight:bold;color:#085041;margin:1rem 0 .5rem}
.at-risk{background:#FCEBEB;border-left:4px solid #D85A30;padding:.5rem 1rem;
 border-radius:0 8px 8px 0;color:#712B13;margin:.3rem 0}
.pass-row{background:#E1F5EE;color:#085041;padding:.3rem .8rem;border-radius:6px}
.fail-row{background:#FCEBEB;color:#A32D2D;padding:.3rem .8rem;border-radius:6px}
.metric-card{background:#F4FBF7;border:1.5px solid #9FE1CB;border-radius:10px;
 padding:1rem;text-align:center}
.stButton>button{background-color:#1D9E75;color:white;border-radius:8px;
 border:none;padding:.6rem 2rem;font-size:1rem;width:100%}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
<h2>📂 GreenEDM — Attendance & Marks Upload</h2>
<p>Arts & Science College | Information Technology Department | Semester-wise Prediction</p>
</div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# DATABASE
# ═════════════════════════════════════════════════════════════════════════════
def init_db():
    conn = sqlite3.connect("greenedm_students.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS class_predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_number TEXT, name TEXT, class_section TEXT,
        semester TEXT, academic_year TEXT,
        att_sem1 REAL, att_sem2 REAL, avg_attendance REAL,
        it_internal1 REAL, it_internal2 REAL,
        assignment_marks REAL, lab_marks REAL,
        total_marks REAL, gpa_equiv REAL,
        prediction TEXT, confidence REAL,
        greenscore REAL, carbon_gco2 REAL,
        uploaded_at TEXT)""")
    conn.commit(); conn.close()

init_db()

def save_predictions(records):
    conn = sqlite3.connect("greenedm_students.db")
    conn.executemany("""INSERT OR REPLACE INTO class_predictions
        (roll_number,name,class_section,semester,academic_year,
         att_sem1,att_sem2,avg_attendance,
         it_internal1,it_internal2,assignment_marks,lab_marks,
         total_marks,gpa_equiv,prediction,confidence,
         greenscore,carbon_gco2,uploaded_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", records)
    conn.commit(); conn.close()

def get_class_predictions(class_sec=None, semester=None):
    conn = sqlite3.connect("greenedm_students.db")
    q    = "SELECT * FROM class_predictions WHERE 1=1"
    args = []
    if class_sec:
        q += " AND class_section=?"; args.append(class_sec)
    if semester:
        q += " AND semester=?";      args.append(semester)
    q   += " ORDER BY roll_number"
    df   = pd.read_sql_query(q, conn, params=args)
    conn.close(); return df

# ═════════════════════════════════════════════════════════════════════════════
# PDF TEXT EXTRACTOR
# ═════════════════════════════════════════════════════════════════════════════
def extract_from_pdf(pdf_file):
    """
    Extract student data from uploaded PDF.
    Supports two PDF formats:
      Format A: Table-based PDF (pdfplumber extracts table rows)
      Format B: Text-based PDF (regex extraction)
    Returns list of dicts with student records.
    """
    students = []
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                # Try table extraction first
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        if len(table) < 2:
                            continue
                        # Detect header row
                        header = [str(c).strip().lower() if c else "" for c in table[0]]
                        for row in table[1:]:
                            if not row or all(c is None for c in row):
                                continue
                            row = [str(c).strip() if c else "" for c in row]
                            s   = parse_row(row, header)
                            if s:
                                students.append(s)
                else:
                    # Fallback: text extraction
                    text = page.extract_text() or ""
                    students.extend(parse_text_lines(text))
    except Exception as e:
        st.error(f"PDF extraction error: {e}")
    return students


def parse_row(row, header):
    """Map table row to student dict using header names."""
    def get(keys):
        for k in keys:
            for i, h in enumerate(header):
                if k in h and i < len(row):
                    try:
                        return row[i]
                    except:
                        pass
        return ""

    roll = get(["roll","reg","id","no","number"])
    name = get(["name","student"])
    if not roll and not name:
        return None

    def safe_float(v, default=0.0):
        try:
            return float(str(v).replace("%","").strip())
        except:
            return default

    return {
        "roll_number"    : roll.upper().strip(),
        "name"           : name.upper().strip(),
        "att_sem1"       : safe_float(get(["att","sem1","semester 1","attendance 1","jan","s1"])),
        "att_sem2"       : safe_float(get(["att","sem2","semester 2","attendance 2","jul","s2"])),
        "it_internal1"   : safe_float(get(["internal1","ia1","test1","unit1","int1","mark1"])),
        "it_internal2"   : safe_float(get(["internal2","ia2","test2","unit2","int2","mark2"])),
        "assignment_marks": safe_float(get(["assign","asgn","homework"])),
        "lab_marks"      : safe_float(get(["lab","practical","pract"])),
    }


def parse_text_lines(text):
    """Regex-based extraction for text PDFs."""
    students = []
    lines    = text.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Pattern: ROLL  NAME  ATT1  ATT2  INT1  INT2  ASSIGN  LAB
        parts = re.split(r"\s{2,}|\t", line)
        if len(parts) >= 4:
            roll = parts[0].upper()
            if re.match(r"^[0-9]{3}[A-Z]{2}[0-9]{3}$|^[0-9]{6,}$|^[A-Z]{2}[0-9]+$", roll):
                def sf(v):
                    try: return float(re.sub(r"[^0-9.]","",v))
                    except: return 0.0
                students.append({
                    "roll_number"     : roll,
                    "name"            : parts[1].upper() if len(parts)>1 else "UNKNOWN",
                    "att_sem1"        : sf(parts[2]) if len(parts)>2 else 0.0,
                    "att_sem2"        : sf(parts[3]) if len(parts)>3 else 0.0,
                    "it_internal1"    : sf(parts[4]) if len(parts)>4 else 0.0,
                    "it_internal2"    : sf(parts[5]) if len(parts)>5 else 0.0,
                    "assignment_marks": sf(parts[6]) if len(parts)>6 else 0.0,
                    "lab_marks"       : sf(parts[7]) if len(parts)>7 else 0.0,
                })
    return students

# ═════════════════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ═════════════════════════════════════════════════════════════════════════════
def predict_student(s):
    """
    GreenEDM prediction logic for IT Arts & Science students.
    Uses weighted scoring across attendance, marks, assignments, lab.
    """
    att1    = s.get("att_sem1", 0)
    att2    = s.get("att_sem2", 0)
    avg_att = (att1 + att2) / 2 if att2 > 0 else att1

    int1    = s.get("it_internal1", 0)
    int2    = s.get("it_internal2", 0)
    avg_int = (int1 + int2) / 2

    assign  = s.get("assignment_marks", 0)
    lab     = s.get("lab_marks", 0)

    # Normalize all to 0-100
    # Internals assumed out of 50 → ×2; assign out of 25 → ×4; lab out of 25 → ×4
    int_pct    = min(avg_int * 2, 100)   if avg_int <= 50 else min(avg_int, 100)
    assign_pct = min(assign * 4, 100)    if assign  <= 25 else min(assign, 100)
    lab_pct    = min(lab    * 4, 100)    if lab     <= 25 else min(lab,    100)

    # Weighted GPA equivalent
    # Attendance: 30%, Internal: 40%, Assignment: 15%, Lab: 15%
    gpa_equiv = (avg_att * 0.30 + int_pct * 0.40 +
                 assign_pct * 0.15 + lab_pct * 0.15)

    # Attendance rule: below 75% = at risk regardless of marks
    att_ok    = avg_att >= 75.0
    marks_ok  = gpa_equiv >= 50.0

    if att_ok and marks_ok:
        pred = "PASS"
        conf = min(0.55 + gpa_equiv / 200, 0.99)
    elif att_ok and not marks_ok:
        pred = "FAIL"
        conf = min(0.55 + (100 - gpa_equiv) / 200, 0.95)
    elif not att_ok and marks_ok:
        pred = "FAIL"
        conf = 0.78   # detained due to attendance
    else:
        pred = "FAIL"
        conf = 0.95

    # Carbon & GreenScore
    lat    = 2.8
    e_inf  = (15.0 * lat / 1000) / 3600000
    carbon = e_inf * 708 * 1e6
    gs     = round(conf / (1 + 1000 * e_inf), 2)

    return {
        "avg_attendance"  : round(avg_att, 1),
        "total_marks"     : round(gpa_equiv, 1),
        "gpa_equiv"       : round(gpa_equiv, 1),
        "prediction"      : pred,
        "confidence"      : round(conf, 4),
        "greenscore"      : gs,
        "carbon_gco2"     : round(carbon, 8),
        "att_ok"          : att_ok,
    }

# ═════════════════════════════════════════════════════════════════════════════
# CLASS-WISE SUMMARY PDF REPORT
# ═════════════════════════════════════════════════════════════════════════════
def generate_summary_pdf(df, class_sec, semester, academic_year):
    buf    = io.BytesIO()
    doc    = SimpleDocTemplate(buf, pagesize=A4,
             topMargin=1.5*cm, bottomMargin=1.5*cm,
             leftMargin=1.8*cm, rightMargin=1.8*cm)

    PAGE_W = A4[0] - 1.8*cm*2
    GREEN  = colors.HexColor("#1D9E75")
    DARK_G = colors.HexColor("#1D5C3A")
    LT_GRN = colors.HexColor("#E1F5EE")
    STRIPE = colors.HexColor("#F4FBF7")
    GREY   = colors.HexColor("#B4B2A9")
    RED_BG = colors.HexColor("#FCEBEB")
    RED_TC = colors.HexColor("#A32D2D")
    HDR_TC = colors.HexColor("#085041")
    WARN   = colors.HexColor("#FAEEDA")
    WARN_TC= colors.HexColor("#633806")

    TITLE  = ParagraphStyle("T", fontSize=15, fontName="Helvetica-Bold",
                             textColor=DARK_G, alignment=TA_CENTER, spaceAfter=3)
    SUB    = ParagraphStyle("S", fontSize=9,  fontName="Helvetica",
                             textColor=colors.HexColor("#0F6E56"),
                             alignment=TA_CENTER, spaceAfter=3)
    SEC    = ParagraphStyle("SE",fontSize=10, fontName="Helvetica-Bold",
                             textColor=colors.white, backColor=GREEN,
                             borderPad=5, spaceAfter=5, spaceBefore=8)
    ATRIS  = ParagraphStyle("AT",fontSize=10, fontName="Helvetica-Bold",
                             textColor=colors.HexColor("#712B13"),
                             backColor=colors.HexColor("#FCEBEB"),
                             borderPad=5, spaceAfter=5, spaceBefore=8)
    FOOT   = ParagraphStyle("F", fontSize=7.5,fontName="Helvetica",
                             textColor=colors.HexColor("#888780"),
                             alignment=TA_CENTER)
    BODY   = ParagraphStyle("B", fontSize=9,  fontName="Helvetica",
                             textColor=colors.HexColor("#2C2C2A"), leading=13)

    def cp(text, bold=False, color=None, size=9, align=TA_LEFT):
        st = ParagraphStyle("cp", fontSize=size,
            fontName="Helvetica-Bold" if bold else "Helvetica",
            textColor=color or colors.HexColor("#2C2C2A"),
            alignment=align, leading=12, wordWrap="LTR")
        return Paragraph(str(text) if text else "—", st)

    def hp(text, size=9):
        st = ParagraphStyle("hp", fontSize=size, fontName="Helvetica-Bold",
            textColor=HDR_TC, alignment=TA_LEFT, leading=12)
        return Paragraph(text, st)

    def base_style(rows, cw):
        t = Table(rows, colWidths=cw, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0),   LT_GRN),
            ("FONTNAME",      (0,0),(-1,0),   "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1),  8.5),
            ("TEXTCOLOR",     (0,0),(-1,0),   HDR_TC),
            ("TEXTCOLOR",     (0,1),(-1,-1),  colors.HexColor("#2C2C2A")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),  [colors.white, STRIPE]),
            ("GRID",          (0,0),(-1,-1),  0.4, GREY),
            ("LEFTPADDING",   (0,0),(-1,-1),  5),
            ("RIGHTPADDING",  (0,0),(-1,-1),  5),
            ("TOPPADDING",    (0,0),(-1,-1),  4),
            ("BOTTOMPADDING", (0,0),(-1,-1),  4),
            ("VALIGN",        (0,0),(-1,-1),  "MIDDLE"),
        ]))
        return t

    story = []

    # ── Title ───────────────────────────────────────────────────────────────
    story.append(Paragraph("🌱 GreenEDM — Class Performance Summary Report", TITLE))
    story.append(Paragraph(
        "Arts & Science College | Information Technology Department | "
        "GreenEDM v1.0 — IEEE Sustainable AI & ML Models", SUB))
    story.append(Paragraph(
        f"Class: {class_sec}  |  Semester: {semester}  |  "
        f"Academic Year: {academic_year}  |  "
        f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}", SUB))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=GREEN, spaceAfter=10))

    # ── Summary Statistics ──────────────────────────────────────────────────
    total     = len(df)
    passed    = len(df[df["prediction"]=="PASS"])
    failed    = len(df[df["prediction"]=="FAIL"])
    pass_rate = round(passed/total*100, 1) if total>0 else 0
    avg_att   = round(df["avg_attendance"].mean(), 1)
    avg_marks = round(df["gpa_equiv"].mean(), 1)
    avg_gs    = round(df["greenscore"].mean(), 2)
    att_risk  = len(df[df["avg_attendance"] < 75])

    story.append(Paragraph("  Class Summary Statistics", SEC))
    stats_rows = [
        [hp("Metric"), hp("Value"), hp("Metric"), hp("Value")],
        [cp("Total Students"),   cp(str(total),    bold=True),
         cp("Pass Count"),       cp(str(passed),   bold=True, color=HDR_TC)],
        [cp("Fail Count"),       cp(str(failed),   bold=True, color=RED_TC),
         cp("Pass Rate"),        cp(f"{pass_rate}%", bold=True,
                                  color=HDR_TC if pass_rate>=60 else RED_TC)],
        [cp("Avg Attendance"),   cp(f"{avg_att}%",  bold=True,
                                  color=HDR_TC if avg_att>=75 else RED_TC),
         cp("Avg GPA Equiv."),   cp(f"{avg_marks}%", bold=True)],
        [cp("At-Risk (Att<75%)"),cp(str(att_risk),  bold=True, color=RED_TC),
         cp("Avg GreenScore"),   cp(str(avg_gs),    bold=True)],
    ]
    CW4 = [PAGE_W*0.22, PAGE_W*0.28, PAGE_W*0.22, PAGE_W*0.28]
    story.append(base_style(stats_rows, CW4))
    story.append(Spacer(1, 0.4*cm))

    # ── Full Student Results Table ──────────────────────────────────────────
    story.append(Paragraph("  Complete Student Performance Results", SEC))
    CW_MAIN = [PAGE_W*0.12, PAGE_W*0.17, PAGE_W*0.10, PAGE_W*0.10,
               PAGE_W*0.10, PAGE_W*0.10, PAGE_W*0.10, PAGE_W*0.10, PAGE_W*0.11]

    main_rows = [[hp("Roll No"), hp("Name"), hp("Att.%"),
                  hp("Int.1"), hp("Int.2"), hp("Assign"),
                  hp("Lab"), hp("GPA%"), hp("Result")]]

    for _, row in df.iterrows():
        pred_col = HDR_TC if row["prediction"]=="PASS" else RED_TC
        att_col  = HDR_TC if row["avg_attendance"]>=75  else RED_TC
        main_rows.append([
            cp(row["roll_number"]),
            cp(row["name"][:18]),
            cp(f"{row['avg_attendance']}%",   color=att_col),
            cp(f"{row.get('it_internal1',0):.0f}"),
            cp(f"{row.get('it_internal2',0):.0f}"),
            cp(f"{row.get('assignment_marks',0):.0f}"),
            cp(f"{row.get('lab_marks',0):.0f}"),
            cp(f"{row['gpa_equiv']}%"),
            cp(row["prediction"], bold=True, color=pred_col),
        ])

    t_main = Table(main_rows, colWidths=CW_MAIN, repeatRows=1)
    t_main.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0),   LT_GRN),
        ("FONTNAME",      (0,0),(-1,0),   "Helvetica-Bold"),
        ("FONTSIZE",      (0,0),(-1,-1),  8),
        ("TEXTCOLOR",     (0,0),(-1,0),   HDR_TC),
        ("TEXTCOLOR",     (0,1),(-1,-1),  colors.HexColor("#2C2C2A")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),  [colors.white, STRIPE]),
        ("GRID",          (0,0),(-1,-1),  0.4, GREY),
        ("LEFTPADDING",   (0,0),(-1,-1),  4),
        ("RIGHTPADDING",  (0,0),(-1,-1),  4),
        ("TOPPADDING",    (0,0),(-1,-1),  3),
        ("BOTTOMPADDING", (0,0),(-1,-1),  3),
        ("VALIGN",        (0,0),(-1,-1),  "MIDDLE"),
    ]))
    story.append(t_main)
    story.append(Spacer(1, 0.4*cm))

    # ── At-Risk Students ────────────────────────────────────────────────────
    df_risk = df[df["prediction"]=="FAIL"].copy()
    if not df_risk.empty:
        story.append(Paragraph(
            f"  ⚠️ At-Risk Students — {len(df_risk)} Students Require Immediate Intervention",
            ATRIS))
        risk_rows = [[hp("Roll No"), hp("Name"), hp("Avg Att.%"),
                      hp("GPA Equiv.%"), hp("Reason"), hp("GreenScore")]]
        for _, row in df_risk.iterrows():
            att   = row["avg_attendance"]
            marks = row["gpa_equiv"]
            if att < 75 and marks < 50:
                reason = "Low Attendance + Low Marks"
            elif att < 75:
                reason = "Low Attendance (<75%)"
            else:
                reason = "Low Marks (<50%)"
            risk_rows.append([
                cp(row["roll_number"]),
                cp(row["name"][:20]),
                cp(f"{att}%", bold=True, color=RED_TC),
                cp(f"{marks}%", color=RED_TC),
                cp(reason,       color=colors.HexColor("#712B13")),
                cp(str(row["greenscore"])),
            ])
        CW_RISK = [PAGE_W*0.13, PAGE_W*0.20, PAGE_W*0.12,
                   PAGE_W*0.13, PAGE_W*0.30, PAGE_W*0.12]
        t_risk = Table(risk_rows, colWidths=CW_RISK, repeatRows=1)
        t_risk.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0),   colors.HexColor("#FCEBEB")),
            ("FONTNAME",      (0,0),(-1,0),   "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1),  8),
            ("TEXTCOLOR",     (0,0),(-1,0),   RED_TC),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),
             [colors.white, colors.HexColor("#FFF5F5")]),
            ("GRID",          (0,0),(-1,-1),  0.4, GREY),
            ("LEFTPADDING",   (0,0),(-1,-1),  5),
            ("RIGHTPADDING",  (0,0),(-1,-1),  5),
            ("TOPPADDING",    (0,0),(-1,-1),  4),
            ("BOTTOMPADDING", (0,0),(-1,-1),  4),
            ("VALIGN",        (0,0),(-1,-1),  "MIDDLE"),
        ]))
        story.append(t_risk)
        story.append(Spacer(1, 0.3*cm))

        story.append(Paragraph("Recommended Interventions:", ParagraphStyle("ri",
            fontSize=9, fontName="Helvetica-Bold",
            textColor=colors.HexColor("#712B13"), spaceBefore=5, spaceAfter=3)))
        for rec in [
            "• Students with attendance below 75% must attend remedial classes immediately.",
            "• Schedule parent-teacher meetings for all at-risk students within 7 days.",
            "• Assign academic mentors to students with GPA equivalent below 40%.",
            "• Conduct re-tests for students who scored below 20/50 in internals.",
        ]:
            story.append(Paragraph(rec, ParagraphStyle("rec",
                fontSize=8.5, fontName="Helvetica",
                textColor=colors.HexColor("#712B13"), leading=13)))
        story.append(Spacer(1, 0.4*cm))

    # ── Performance Distribution ────────────────────────────────────────────
    story.append(Paragraph("  Attendance Distribution", SEC))
    ranges   = {">=90%":0,"75-89%":0,"60-74%":0,"<60%":0}
    for att in df["avg_attendance"]:
        if att>=90:   ranges[">=90%"]   += 1
        elif att>=75: ranges["75-89%"]  += 1
        elif att>=60: ranges["60-74%"]  += 1
        else:         ranges["<60%"]    += 1

    att_rows = [
        [hp("Range"), hp("Count"), hp("% of Class"), hp("Status")],
        *[[cp(k), cp(str(v)), cp(f"{v/total*100:.1f}%"),
           cp("✅ Safe" if k in [">=90%","75-89%"] else "⚠️ At Risk",
              color=HDR_TC if k in [">=90%","75-89%"] else RED_TC)]
          for k,v in ranges.items()]
    ]
    story.append(base_style(att_rows,
        [PAGE_W*0.20, PAGE_W*0.20, PAGE_W*0.25, PAGE_W*0.35]))
    story.append(Spacer(1, 0.3*cm))

    # ── GreenScore Summary ──────────────────────────────────────────────────
    story.append(Paragraph("  GreenEDM Sustainability Metrics", SEC))
    total_carbon = df["carbon_gco2"].sum() * 50000 * 365 / 1e6
    trees        = total_carbon / 21.7
    gs_data = [
        [hp("Metric"), hp("Value"), hp("Metric"), hp("Value")],
        [cp("Avg GreenScore"),   cp(str(avg_gs)),
         cp("Total Students"),   cp(str(total))],
        [cp("Grid Intensity"),   cp("708 gCO₂eq/kWh (India CEA)"),
         cp("Model Used"),       cp("XGBoost_c (GreenEDM)")],
        [cp("Annual CO₂ Saved"), cp(f"{total_carbon:,.1f} kg CO₂eq"),
         cp("Equiv. Trees"),     cp(f"{trees:.0f} trees/year")],
        [cp("Framework"),        cp("GreenEDM v1.0"),
         cp("Formula"),          cp("GS = F1/(1+λ·E_inf), λ=1000")],
    ]
    story.append(base_style(gs_data, CW4))
    story.append(Spacer(1, 0.4*cm))

    # ── Footer ──────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=1,
                             color=colors.HexColor("#CCCCCC"), spaceAfter=5))
    story.append(Paragraph(
        f"GreenEDM v1.0  |  IEEE Conference: Sustainable AI & ML Models  |  "
        f"Class: {class_sec}  |  Semester: {semester}  |  "
        f"India CEA Grid: 708 gCO₂eq/kWh  |  Generated: "
        f"{datetime.now().strftime('%d %B %Y')}", FOOT))

    doc.build(story)
    buf.seek(0)
    return buf

# ═════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═════════════════════════════════════════════════════════════════════════════

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("### 📂 Upload Settings")
class_sec    = st.sidebar.text_input("Class / Section", "II - IT")
semester     = st.sidebar.selectbox("Semester", ["Semester 1","Semester 2"])
academic_yr  = st.sidebar.text_input("Academic Year", "2025-2026")
st.sidebar.markdown("---")
st.sidebar.markdown("**GreenEDM Framework**")
st.sidebar.markdown("Arts & Science | IT Dept")
st.sidebar.markdown("Semester-wise Prediction")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📥 Upload PDF",
    "✏️ Manual Entry",
    "📊 Class Summary",
    "📄 Download Report"
])

# ═══════════════════════════════════════════════════════
# TAB 1 — UPLOAD PDF
# ═══════════════════════════════════════════════════════
with tab1:
    st.subheader("📥 Upload Attendance & Marks PDF")

    st.info("""
**Supported PDF formats:**
- Table-based PDFs exported from Excel or college ERP systems
- Text-based PDFs with student data in rows

**Required columns in PDF (any order):**
Roll Number | Name | Attendance Sem1 (%) | Attendance Sem2 (%) |
Internal Mark 1 | Internal Mark 2 | Assignment Marks | Lab Marks
    """)

    # Template download
    st.markdown("#### 📋 Download Upload Template")
    template_df = pd.DataFrame({
        "Roll Number"       : ["251IT001","251IT002","251IT003"],
        "Name"              : ["STUDENT A","STUDENT B","STUDENT C"],
        "Attendance Sem1 %" : [88.5, 72.0, 91.0],
        "Attendance Sem2 %" : [85.0, 68.0, 89.5],
        "Internal Mark 1"   : [38, 22, 45],
        "Internal Mark 2"   : [42, 18, 47],
        "Assignment Marks"  : [20, 15, 23],
        "Lab Marks"         : [22, 16, 24],
    })
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        csv_tmpl = template_df.to_csv(index=False).encode()
        st.download_button("📥 Download CSV Template", csv_tmpl,
                           "GreenEDM_Upload_Template.csv", "text/csv",
                           use_container_width=True)
    with col_t2:
        xl_buf = io.BytesIO()
        template_df.to_excel(xl_buf, index=False, sheet_name="Marks & Attendance")
        xl_buf.seek(0)
        st.download_button("📥 Download Excel Template", xl_buf.getvalue(),
                           "GreenEDM_Upload_Template.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📂 Upload Your File")
    uploaded = st.file_uploader(
        "Upload PDF, CSV, or Excel file with student marks & attendance",
        type=["pdf","csv","xlsx","xls"]
    )

    if uploaded:
        students = []
        fname    = uploaded.name.lower()

        with st.spinner("Extracting student data..."):
            if fname.endswith(".pdf"):
                students = extract_from_pdf(uploaded)
            elif fname.endswith(".csv"):
                df_up = pd.read_csv(uploaded)
                df_up.columns = [c.lower().strip() for c in df_up.columns]
                for _, row in df_up.iterrows():
                    def gv(keys, default=0.0):
                        for k in keys:
                            for col in df_up.columns:
                                if k in col:
                                    try: return float(row[col])
                                    except: return default
                        return default
                    roll = str(row.get("roll number", row.get("roll_number",
                               row.get("roll","")))).upper().strip()
                    name = str(row.get("name","UNKNOWN")).upper().strip()
                    if roll:
                        students.append({
                            "roll_number"     : roll,
                            "name"            : name,
                            "att_sem1"        : gv(["sem1","attendance 1","s1","jan"]),
                            "att_sem2"        : gv(["sem2","attendance 2","s2","jul"]),
                            "it_internal1"    : gv(["internal 1","internal1","ia1","mark1","test1"]),
                            "it_internal2"    : gv(["internal 2","internal2","ia2","mark2","test2"]),
                            "assignment_marks": gv(["assign","asgn"]),
                            "lab_marks"       : gv(["lab","practical"]),
                        })
            elif fname.endswith((".xlsx",".xls")):
                df_up = pd.read_excel(uploaded)
                df_up.columns = [c.lower().strip() for c in df_up.columns]
                for _, row in df_up.iterrows():
                    def gv2(keys, default=0.0):
                        for k in keys:
                            for col in df_up.columns:
                                if k in col:
                                    try: return float(row[col])
                                    except: return default
                        return default
                    roll = str(row.get("roll number", row.get("roll_number",
                               row.get("roll","")))).upper().strip()
                    name = str(row.get("name","UNKNOWN")).upper().strip()
                    if roll and roll != "NAN":
                        students.append({
                            "roll_number"     : roll,
                            "name"            : name,
                            "att_sem1"        : gv2(["sem1","attendance 1","s1"]),
                            "att_sem2"        : gv2(["sem2","attendance 2","s2"]),
                            "it_internal1"    : gv2(["internal 1","internal1","ia1","mark1"]),
                            "it_internal2"    : gv2(["internal 2","internal2","ia2","mark2"]),
                            "assignment_marks": gv2(["assign","asgn"]),
                            "lab_marks"       : gv2(["lab","practical"]),
                        })

        if students:
            st.success(f"✅ Extracted **{len(students)}** student records!")

            # Preview extracted data
            df_preview = pd.DataFrame(students)
            st.dataframe(df_preview, use_container_width=True)

            # Run predictions
            if st.button("🔮 Run GreenEDM Predictions for All Students",
                         use_container_width=True):
                records = []
                results = []
                for s in students:
                    r = predict_student(s)
                    s.update(r)
                    results.append(s)
                    records.append((
                        s["roll_number"], s["name"], class_sec,
                        semester, academic_yr,
                        s.get("att_sem1",0), s.get("att_sem2",0),
                        r["avg_attendance"],
                        s.get("it_internal1",0), s.get("it_internal2",0),
                        s.get("assignment_marks",0), s.get("lab_marks",0),
                        r["total_marks"], r["gpa_equiv"],
                        r["prediction"], r["confidence"],
                        r["greenscore"], r["carbon_gco2"],
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    ))

                save_predictions(records)
                df_results = pd.DataFrame(results)
                st.session_state["upload_results"]  = df_results
                st.session_state["upload_class"]    = class_sec
                st.session_state["upload_semester"] = semester
                st.session_state["upload_year"]     = academic_yr

                pass_c = (df_results["prediction"]=="PASS").sum()
                fail_c = (df_results["prediction"]=="FAIL").sum()

                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Total Students", len(df_results))
                c2.metric("✅ Pass",          int(pass_c))
                c3.metric("❌ Fail/At Risk",  int(fail_c))
                c4.metric("Pass Rate",        f"{pass_c/len(df_results)*100:.1f}%")

                st.success("✅ Predictions saved! Go to **📊 Class Summary** tab.")
        else:
            st.warning("""
⚠️ Could not extract student data from this file.

**Please check:**
1. Download the template above
2. Fill your student data in the exact column format
3. Save as CSV or Excel and re-upload
4. If uploading PDF — make sure it has a proper table (not scanned image)
            """)

# ═══════════════════════════════════════════════════════
# TAB 2 — MANUAL ENTRY
# ═══════════════════════════════════════════════════════
with tab2:
    st.subheader("✏️ Manual Student Entry")
    st.markdown("Enter student marks and attendance directly below.")

    with st.form("manual_entry"):
        c1,c2 = st.columns(2)
        with c1:
            m_roll    = st.text_input("Roll Number *", placeholder="251IT001")
            m_name    = st.text_input("Student Name *", placeholder="STUDENT NAME")
            m_att1    = st.number_input("Attendance Sem 1 (%)", 0.0, 100.0, 85.0, 0.5)
            m_att2    = st.number_input("Attendance Sem 2 (%)", 0.0, 100.0, 82.0, 0.5)
        with c2:
            m_int1    = st.number_input("Internal Mark 1 (out of 50)", 0.0, 50.0, 35.0, 0.5)
            m_int2    = st.number_input("Internal Mark 2 (out of 50)", 0.0, 50.0, 38.0, 0.5)
            m_assign  = st.number_input("Assignment Marks (out of 25)", 0.0, 25.0, 20.0, 0.5)
            m_lab     = st.number_input("Lab Marks (out of 25)", 0.0, 25.0, 22.0, 0.5)
        m_sub = st.form_submit_button("➕ Add & Predict", use_container_width=True)

    if m_sub:
        if not m_roll or not m_name:
            st.error("Roll Number and Name are required!")
        else:
            s = {
                "roll_number": m_roll.upper(), "name": m_name.upper(),
                "att_sem1": m_att1, "att_sem2": m_att2,
                "it_internal1": m_int1, "it_internal2": m_int2,
                "assignment_marks": m_assign, "lab_marks": m_lab,
            }
            r = predict_student(s); s.update(r)
            record = (
                s["roll_number"], s["name"], class_sec, semester, academic_yr,
                m_att1, m_att2, r["avg_attendance"],
                m_int1, m_int2, m_assign, m_lab,
                r["total_marks"], r["gpa_equiv"],
                r["prediction"], r["confidence"],
                r["greenscore"], r["carbon_gco2"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
            save_predictions([record])
            badge = "✅ PASS" if r["prediction"]=="PASS" else "❌ FAIL"
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Prediction",    badge)
            col2.metric("Avg Attendance",f"{r['avg_attendance']}%")
            col3.metric("GPA Equiv.",    f"{r['gpa_equiv']}%")
            col4.metric("GreenScore",    r["greenscore"])
            if r["prediction"]=="FAIL":
                st.error("⚠️ At Risk! Intervention recommended.")
            else:
                st.success("✅ Student is on track!")

# ═══════════════════════════════════════════════════════
# TAB 3 — CLASS SUMMARY
# ═══════════════════════════════════════════════════════
with tab3:
    st.subheader("📊 Class-wise Performance Summary")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        f_class = st.text_input("Filter by Class", class_sec)
    with col_f2:
        f_sem   = st.selectbox("Filter by Semester",
                               ["All","Semester 1","Semester 2"])

    df_cls = get_class_predictions(
        f_class if f_class else None,
        f_sem   if f_sem!="All" else None
    )

    if df_cls.empty:
        st.info("No predictions found. Upload data or add students manually first.")
    else:
        total = len(df_cls)
        pass_ = len(df_cls[df_cls["prediction"]=="PASS"])
        fail_ = len(df_cls[df_cls["prediction"]=="FAIL"])
        risk_ = len(df_cls[df_cls["avg_attendance"]<75])

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Total Students",  total)
        c2.metric("✅ Pass",          int(pass_))
        c3.metric("❌ Fail",          int(fail_))
        c4.metric("⚠️ Attendance Risk", int(risk_))
        c5.metric("Pass Rate",        f"{pass_/total*100:.1f}%")

        st.markdown("---")
        st.markdown("#### 📋 Student Results")

        disp_cols = [c for c in ["roll_number","name","avg_attendance",
                     "it_internal1","it_internal2","assignment_marks",
                     "lab_marks","gpa_equiv","prediction","greenscore"]
                     if c in df_cls.columns]

        def color_pred(val):
            if val=="PASS": return "background-color:#E1F5EE;color:#085041;font-weight:bold"
            if val=="FAIL": return "background-color:#FCEBEB;color:#A32D2D;font-weight:bold"
            return ""
        def color_att(val):
            try:
                v = float(val)
                if v < 75: return "color:#A32D2D;font-weight:bold"
            except: pass
            return ""

        styled = df_cls[disp_cols].style\
            .applymap(color_pred, subset=["prediction"])\
            .applymap(color_att,  subset=["avg_attendance"])
        st.dataframe(styled, use_container_width=True, height=350)

        st.markdown("---")
        st.markdown("#### ⚠️ At-Risk Students")
        df_risk = df_cls[df_cls["prediction"]=="FAIL"][
            ["roll_number","name","avg_attendance","gpa_equiv","prediction"]
        ]
        if df_risk.empty:
            st.success("🎉 No at-risk students found!")
        else:
            st.error(f"⚠️ {len(df_risk)} students are at risk!")
            st.dataframe(df_risk, use_container_width=True)

        st.session_state["summary_df"]  = df_cls
        st.session_state["sum_class"]   = f_class
        st.session_state["sum_semester"]= f_sem

# ═══════════════════════════════════════════════════════
# TAB 4 — DOWNLOAD REPORT
# ═══════════════════════════════════════════════════════
with tab4:
    st.subheader("📄 Download Class-wise Summary Report")

    df_dl = st.session_state.get("summary_df",
            get_class_predictions(class_sec, semester))

    if df_dl is None or (hasattr(df_dl,"empty") and df_dl.empty):
        st.info("No data available. Upload marks or add students first.")
    else:
        c1,c2,c3 = st.columns(3)
        c1.metric("Total Students", len(df_dl))
        c2.metric("Pass",  len(df_dl[df_dl["prediction"]=="PASS"]))
        c3.metric("At Risk", len(df_dl[df_dl["prediction"]=="FAIL"]))

        st.markdown("---")
        cl  = st.session_state.get("sum_class",   class_sec)
        sem = st.session_state.get("sum_semester", semester)
        yr  = academic_yr

        col_p, col_e = st.columns(2)
        with col_p:
            if st.button("📄 Generate PDF Summary Report",
                         use_container_width=True):
                with st.spinner("Generating PDF report..."):
                    pdf_buf = generate_summary_pdf(df_dl, cl, sem, yr)
                st.download_button(
                    "📥 Download PDF Report",
                    pdf_buf,
                    f"GreenEDM_Summary_{cl.replace(' ','_')}_{sem.replace(' ','_')}.pdf",
                    "application/pdf",
                    use_container_width=True
                )

        with col_e:
            excel_buf = io.BytesIO()
            disp = [c for c in ["roll_number","name","avg_attendance",
                    "it_internal1","it_internal2","assignment_marks",
                    "lab_marks","gpa_equiv","prediction","greenscore",
                    "carbon_gco2"] if c in df_dl.columns]
            df_dl[disp].to_excel(excel_buf, index=False,
                                 sheet_name="Class Predictions")
            excel_buf.seek(0)
            st.download_button(
                "📥 Download Excel Results",
                excel_buf.getvalue(),
                f"GreenEDM_{cl.replace(' ','_')}_{sem.replace(' ','_')}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
