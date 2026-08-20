# =============================================================================
# GreenEDM — Semester-wise Attendance & Marks Upload
# File: pages/3_📅_Semester_Upload.py
# Institution: Arts & Science College — II Year Information Technology
# Semester: 3 & 4
# Subjects: Tamil, English, .NET Programming, Embedded Systems,
#            .NET Programming Lab, Oracle Lab
# Marks: Internal 75, Lab 60
# Upload: Separate files for Attendance and Marks
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import io
import os
from datetime import datetime
try:
    import pdfplumber
    PDF_PARSE_AVAILABLE = True
except ImportError:
    PDF_PARSE_AVAILABLE = False
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT

st.set_page_config(
    page_title = "GreenEDM — Semester Upload",
    page_icon  = "📅", layout = "wide"
)

st.markdown("""
<style>
.main-hdr{background:linear-gradient(135deg,#1D5C3A,#1D9E75);padding:1.5rem;
 border-radius:12px;color:white;text-align:center;margin-bottom:1.5rem}
.sec-hdr{background:#E1F5EE;border-left:4px solid #1D9E75;padding:.5rem 1rem;
 border-radius:0 8px 8px 0;font-weight:bold;color:#085041;margin:.8rem 0 .4rem}
.warn-hdr{background:#FAEEDA;border-left:4px solid #BA7517;padding:.5rem 1rem;
 border-radius:0 8px 8px 0;font-weight:bold;color:#633806;margin:.8rem 0 .4rem}
.err-hdr{background:#FCEBEB;border-left:4px solid #D85A30;padding:.5rem 1rem;
 border-radius:0 8px 8px 0;font-weight:bold;color:#712B13;margin:.8rem 0 .4rem}
.metric-card{background:#F4FBF7;border:1.5px solid #9FE1CB;
 border-radius:10px;padding:1rem;text-align:center}
.stButton>button{background-color:#1D9E75;color:white;border-radius:8px;
 border:none;padding:.6rem 2rem;font-size:1rem;width:100%}
.stButton>button:hover{background-color:#085041}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-hdr">
<h2>📅 Semester-wise Attendance & Marks Upload</h2>
<p>II Year Information Technology | Semester 3 & 4 | Kongunadu Arts and Science College</p>
</div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTS — II Year IT Subjects & Max Marks
# ═════════════════════════════════════════════════════════════════════════════
THEORY_SUBJECTS = ["Tamil", "English", ".NET Programming", "Embedded Systems"]
LAB_SUBJECTS    = [".NET & Oracle Lab"]
ALL_SUBJECTS    = THEORY_SUBJECTS + LAB_SUBJECTS

# ── THEORY CIA Structure (Total: 25 marks) ───────────────────────────────────
# CIA Exam     : IA1 (/75) + IA2 (/75) → cumulative sum out of 150
#                → converted to 15 marks  (sum/150 × 15)
# Assignment   : /5
# Attendance   : /5  (based on % slab: ≥91→5, ≥81→4, ≥75→3, <75→0)
# Total CIA    : 25 marks per theory subject

MAX_CIA_EACH   = 75    # Each CIA exam max (IA1 & IA2 each out of 75)
MAX_CIA_TOTAL  = 150   # IA1 + IA2 combined max
CIA_TO_MARKS   = 15    # CIA converted to 15 marks
MAX_ASSIGN     = 5     # Assignment / Seminar max
MAX_ATT_MARKS  = 5     # Attendance max marks
THEORY_CIA_MAX = 25    # Total theory CIA marks (15+5+5)

# ── LAB CIA Structure (Total: 40 marks) ──────────────────────────────────────
# CIA Practical Exam : one exam out of 60 → converted to 25 marks (val/60 × 25)
# Observation Note / Record Book : /10
# Attendance         : /5  (same slab as theory)
# Total Lab CIA      : 40 marks

MAX_LAB_PRACTICAL = 60   # Lab CIA practical exam max
LAB_PRAC_TO_MARKS = 25   # Converted to 25 marks
MAX_LAB_RECORD    = 10   # Observation note / record book
LAB_CIA_MAX       = 40   # Total lab CIA marks (25+10+5)

# ── Attendance marks slab (common for both theory and lab) ───────────────────
# ≥ 91%        → 5 marks
# ≥ 81 < 91    → 4 marks
# ≥ 75 < 81    → 3 marks
# < 75         → 0 marks (also detention risk)

def att_to_marks(att_pct):
    if   att_pct >= 91: return 5
    elif att_pct >= 81: return 4
    elif att_pct >= 75: return 3
    else:               return 0

# Pass thresholds
PASS_ATT        = 75    # Min attendance % to avoid detention
PASS_MARK_PCT   = 40    # Min CIA % to pass (40% of CIA total)

# ═════════════════════════════════════════════════════════════════════════════
# DATABASE
# ═════════════════════════════════════════════════════════════════════════════
def init_db():
    conn = sqlite3.connect("greenedm_students.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS semester_marks(
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_number      TEXT,
        name             TEXT,
        class_section    TEXT,
        semester         TEXT,
        academic_year    TEXT,
        -- Attendance
        att_tamil        REAL, att_english      REAL,
        att_dotnet       REAL, att_embedded     REAL,
        att_dotnet_lab   REAL, att_oracle_lab   REAL,
        avg_attendance   REAL,
        -- Theory Internal (out of 75)
        ia1_tamil        REAL, ia2_tamil        REAL,
        ia1_english      REAL, ia2_english      REAL,
        ia1_dotnet       REAL, ia2_dotnet       REAL,
        ia1_embedded     REAL, ia2_embedded     REAL,
        -- Theory Assignment (out of 25)
        assign_tamil     REAL, assign_english   REAL,
        assign_dotnet    REAL, assign_embedded  REAL,
        -- Theory Model Exam (out of 100)
        model_tamil      REAL, model_english    REAL,
        model_dotnet     REAL, model_embedded   REAL,
        -- Lab Internal (out of 100)
        ia1_lab          REAL, ia2_lab          REAL,
        -- Lab Model Exam (out of 100)
        model_lab        REAL,
        -- Computed
        theory_avg       REAL, lab_avg          REAL,
        overall_pct      REAL,
        att_status       TEXT,
        prediction       TEXT, confidence       REAL,
        greenscore       REAL, carbon_gco2      REAL,
        uploaded_at      TEXT)""")
    conn.commit(); conn.close()

init_db()

def save_records(records):
    conn = sqlite3.connect("greenedm_students.db")
    conn.executemany("""INSERT OR REPLACE INTO semester_marks
        (roll_number,name,class_section,semester,academic_year,
         att_tamil,att_english,att_dotnet,att_embedded,
         att_dotnet_lab,att_oracle_lab,avg_attendance,
         ia1_tamil,ia2_tamil,ia1_english,ia2_english,
         ia1_dotnet,ia2_dotnet,ia1_embedded,ia2_embedded,
         assign_tamil,assign_english,assign_dotnet,assign_embedded,
         model_tamil,model_english,model_dotnet,model_embedded,
         ia1_lab,ia2_lab,model_lab,
         theory_avg,lab_avg,overall_pct,att_status,
         prediction,confidence,greenscore,carbon_gco2,uploaded_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
               ?,?,?,?,?,?,?,?,?,?,?)""", records)
    conn.commit(); conn.close()

def get_records(class_sec=None, semester=None):
    conn = sqlite3.connect("greenedm_students.db")
    q    = "SELECT * FROM semester_marks WHERE 1=1"
    args = []
    if class_sec and class_sec.strip():
        q += " AND class_section=?"; args.append(class_sec)
    if semester and semester != "All":
        q += " AND semester=?";      args.append(semester)
    q += " ORDER BY roll_number"
    df  = pd.read_sql_query(q, conn, params=args)
    conn.close(); return df

# ═════════════════════════════════════════════════════════════════════════════
# EXCEL TEMPLATE BUILDERS
# ═════════════════════════════════════════════════════════════════════════════
def build_attendance_template():
    """Generate attendance upload template."""
    cols = ["Roll Number", "Student Name"] + \
           [f"Attendance - {s} (%)" for s in ALL_SUBJECTS]
    sample = [
        ["251IT001","STUDENT A", 88.5, 85.0, 90.0, 82.0, 91.0],
        ["251IT002","STUDENT B", 72.0, 68.0, 75.0, 71.0, 65.0],
        ["251IT003","STUDENT C", 95.0, 92.0, 96.0, 94.0, 98.0],
    ]
    df  = pd.DataFrame(sample, columns=cols)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Attendance")
        ws = writer.sheets["Attendance"]
        # Style header
        from openpyxl.styles import PatternFill, Font, Alignment
        green_fill = PatternFill("solid", fgColor="1D9E75")
        for cell in ws[1]:
            cell.fill      = green_fill
            cell.font      = Font(bold=True, color="FFFFFF", size=10)
            cell.alignment = Alignment(horizontal="center", wrap_text=True)
        # Column widths
        ws.column_dimensions["A"].width = 15
        ws.column_dimensions["B"].width = 25
        for col in ["C","D","E","F","G"]:
            ws.column_dimensions[col].width = 22
        # Note row
        ws.append([])
        ws.append(["NOTE:", "Enter attendance percentage (0-100) for each subject per semester."])
    buf.seek(0)
    return buf

def build_marks_template():
    """Generate marks upload template — all assessments."""
    rows = []
    # ── Header: matches NEW marks structure ──────────────────────────────
    # THEORY: IA1(/75) | IA2(/75) | Assignment(/5)  — 3 cols per subject × 4 = 12
    # LAB   : CIA Practical(/60) | Record Book(/10) — 2 cols × 1 = 2
    # Total header columns: 2 + 12 + 2 = 16
    header = ["Roll Number", "Student Name"]
    for sub in THEORY_SUBJECTS:
        header += [
            f"{sub} - IA1 (/75)",
            f"{sub} - IA2 (/75)",
            f"{sub} - Assignment (/5)",
        ]
    for sub in LAB_SUBJECTS:
        header += [
            f"{sub} - CIA Practical (/60)",
            f"{sub} - Record/Obs. Book (/10)",
        ]

    # NOTE: Attendance marks auto-computed from attendance % slab
    # NOTE: CIA marks converted automatically — no need to enter converted values

    # Sample data — 16 values per row (2 + 4×3 + 2)
    sample_rows = [
        ["251IT001","STUDENT A",
         60,65,4,  58,62,4,  55,60,3,  52,58,4,
         48,9],
        ["251IT002","STUDENT B",
         30,35,2,  28,32,2,  25,30,2,  22,28,2,
         30,6],
        ["251IT003","STUDENT C",
         70,72,5,  68,70,5,  65,68,4,  62,65,5,
         55,10],
    ]

    df  = pd.DataFrame(sample_rows, columns=header)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Internal Marks")
        ws = writer.sheets["Internal Marks"]
        from openpyxl.styles import PatternFill, Font, Alignment
        green_fill  = PatternFill("solid", fgColor="1D9E75")
        theory_fill = PatternFill("solid", fgColor="E6F1FB")
        lab_fill    = PatternFill("solid", fgColor="EEEDFE")
        for i, cell in enumerate(ws[1]):
            cell.fill      = green_fill
            cell.font      = Font(bold=True, color="FFFFFF", size=9)
            cell.alignment = Alignment(horizontal="center",
                                       wrap_text=True, vertical="center")
        ws.row_dimensions[1].height = 40
        ws.column_dimensions["A"].width = 15
        ws.column_dimensions["B"].width = 22
        for i in range(3, len(header)+1):
            col_letter = ws.cell(row=1, column=i).column_letter
            ws.column_dimensions[col_letter].width = 20
        ws.append([])
        ws.append(["THEORY Internal max: 75 | Assignment max: 25 | Model Exam max: 100"])
        ws.append(["LAB Internal max: 60 | Lab Model max: 60"])
    buf.seek(0)
    return buf

# ═════════════════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ═════════════════════════════════════════════════════════════════════════════
def compute_prediction(att_data, marks_data):
    """
    Compute GreenEDM prediction for a student.
    att_data  : dict of subject → attendance %
    marks_data: dict of subject → {ia1, ia2, assign, model, lab_ia1, lab_ia2, lab_model}
    """
    # ── Attendance ────────────────────────────────────────────────────────
    att_vals    = [v for v in att_data.values() if v is not None]
    avg_att     = round(np.mean(att_vals), 1) if att_vals else 0.0
    att_ok      = avg_att >= PASS_ATT

    # Subjects below 75% attendance
    att_risk    = [s for s, v in att_data.items() if v is not None and v < 75]

    # ── Theory Marks → normalize to % ────────────────────────────────────
    theory_pcts = []
    for sub in THEORY_SUBJECTS:
        m = marks_data.get(sub, {})
        ia1    = m.get("ia1",    0) / MAX_CIA_EACH * 100
        ia2    = m.get("ia2",    0) / MAX_CIA_EACH * 100
        assign = m.get("assign", 0) / MAX_ASSIGN * 100
        model  = m.get("model",  0) / 100
        # Weighted: IA avg 40%, Assignment 20%, Model 40%
        sub_pct = ((ia1+ia2)/2)*0.40 + assign*0.20 + model*0.40
        theory_pcts.append(round(sub_pct, 1))
    theory_avg = round(np.mean(theory_pcts), 1) if theory_pcts else 0.0

    # ── Lab Marks → normalize to % ───────────────────────────────────────
    lab_pcts = []
    for sub in LAB_SUBJECTS:
        m = marks_data.get(sub, {})
        ia1   = m.get("ia1",       0) / MAX_LAB_PRACTICAL * 100
        ia2   = m.get("ia2",       0) / MAX_LAB_PRACTICAL * 100
        lmod  = m.get("lab_model", 0) / MAX_LAB_PRACTICAL * 100
        sub_pct = ((ia1+ia2)/2)*0.50 + lmod*0.50
        lab_pcts.append(round(sub_pct, 1))

    lab_avg = round(np.mean(lab_pcts), 1) if lab_pcts else 0.0

    # ── Overall % ─────────────────────────────────────────────────────────
    overall_pct = round(theory_avg * 0.70 + lab_avg * 0.30, 1)

    # ── Prediction ────────────────────────────────────────────────────────
    marks_ok = overall_pct >= PASS_MARK_PCT
    if att_ok and marks_ok:
        pred = "PASS"; conf = min(0.55 + overall_pct/200, 0.99)
    elif not att_ok and marks_ok:
        pred = "FAIL"; conf = 0.82   # detained
    elif att_ok and not marks_ok:
        pred = "FAIL"; conf = min(0.60 + (100-overall_pct)/200, 0.97)
    else:
        pred = "FAIL"; conf = 0.96

    # ── GreenScore ────────────────────────────────────────────────────────
    lat    = 2.8
    e_inf  = (15.0 * lat / 1000) / 3600000
    carbon = e_inf * 708 * 1e6
    gs     = round(conf / (1 + 1000 * e_inf), 2)

    return {
        "avg_attendance" : avg_att,
        "att_risk_subs"  : att_risk,
        "theory_avg"     : theory_avg,
        "lab_avg"        : lab_avg,
        "overall_pct"    : overall_pct,
        "att_status"     : "OK" if att_ok else "LOW",
        "prediction"     : pred,
        "confidence"     : round(conf, 4),
        "greenscore"     : gs,
        "carbon_gco2"    : round(carbon, 8),
    }

# ═════════════════════════════════════════════════════════════════════════════
# PARSE UPLOADED FILES
# ═════════════════════════════════════════════════════════════════════════════
def parse_attendance_file(file):
    """Parse attendance Excel/CSV → dict {roll: {subject: att%}}"""
    fname = file.name.lower()
    df    = pd.read_csv(file) if fname.endswith(".csv") else pd.read_excel(file)
    df.columns = [str(c).strip() for c in df.columns]
    data  = {}
    for _, row in df.iterrows():
        roll = str(row.iloc[0]).strip().upper()
        name = str(row.iloc[1]).strip().upper()
        if not roll or roll in ["NAN","ROLL NUMBER"]:
            continue
        att = {}
        for sub in ALL_SUBJECTS:
            for col in df.columns:
                if sub.lower() in col.lower() and "att" in col.lower():
                    try:    att[sub] = float(row[col])
                    except: att[sub] = 0.0
        data[roll] = {"name": name, "attendance": att}
    return data

def parse_marks_file(file):
    """Parse marks Excel/CSV → dict {roll: {subject: {ia1,ia2,assign,model...}}}"""
    fname = file.name.lower()
    df    = pd.read_csv(file) if fname.endswith(".csv") else pd.read_excel(file)
    df.columns = [str(c).strip() for c in df.columns]
    data  = {}
    for _, row in df.iterrows():
        roll = str(row.iloc[0]).strip().upper()
        name = str(row.iloc[1]).strip().upper()
        if not roll or roll in ["NAN","ROLL NUMBER"]:
            continue
        marks = {}
        # Theory subjects
        for sub in THEORY_SUBJECTS:
            sl  = sub.lower()
            def gv(kw):
                for col in df.columns:
                    if sl in col.lower() and kw in col.lower():
                        try:    return float(row[col])
                        except: return 0.0
                return 0.0
            marks[sub] = {
                "ia1"   : gv("ia1"),
                "ia2"   : gv("ia2"),
                "assign": gv("assign"),
                "model" : gv("model"),
            }
        # Lab subjects (combined)
        for sub in LAB_SUBJECTS:
            sl  = sub.lower().replace(" & "," ").replace("oracle","oracle").replace(".net","net")
            def gvl(kw):
                for col in df.columns:
                    cl = col.lower()
                    if ("lab" in cl or "oracle" in cl or "net" in cl) and kw in cl:
                        try:    return float(row[col])
                        except: return 0.0
                return 0.0
            marks[sub] = {
                "ia1"      : gvl("ia1"),
                "ia2"      : gvl("ia2"),
                "lab_model": gvl("lab model") or gvl("model"),
            }
        data[roll] = {"name": name, "marks": marks}
    return data

def parse_attendance_pdf(file):
    """
    Parse attendance data from a PDF file.
    Supports PDFs exported from Excel/tables where columns are:
      Roll Number | Student Name | Attendance - <Subject> (%) ...
    Falls back to reading raw text lines if no table is found.
    Returns dict: {roll: {"name": name, "attendance": {subject: pct}}}
    """
    if not PDF_PARSE_AVAILABLE:
        return {}

    data   = {}
    header = []

    file_bytes = file.read()
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                if not table:
                    continue
                # First non-empty row is treated as header if header not yet set
                for row in table:
                    if not row:
                        continue
                    cleaned = [str(c).strip() if c else "" for c in row]
                    # Detect header row
                    if not header:
                        low = [c.lower() for c in cleaned]
                        if any("roll" in c or "attendance" in c or "student" in c
                               for c in low):
                            header = cleaned
                        continue
                    if len(cleaned) < 2:
                        continue
                    roll = cleaned[0].strip().upper()
                    name = cleaned[1].strip().upper() if len(cleaned) > 1 else ""
                    if not roll or roll in ["NAN", "ROLL NUMBER", ""]:
                        continue
                    att = {}
                    for i, col_name in enumerate(header[2:], start=2):
                        if i >= len(cleaned):
                            break
                        for sub in ALL_SUBJECTS:
                            if sub.lower() in col_name.lower() and "att" in col_name.lower():
                                try:
                                    val = float(str(cleaned[i]).replace("%", "").strip())
                                    att[sub] = val
                                except (ValueError, TypeError):
                                    att[sub] = 0.0
                    if roll and roll not in ["NAN", "ROLL NUMBER"]:
                        data[roll] = {"name": name, "attendance": att}

        # Fallback: if no tables found, try to parse raw text
        if not data:
            all_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
            lines = [l.strip() for l in all_text.split("\n") if l.strip()]
            header = []
            for line in lines:
                parts = [p.strip() for p in line.split("\t") if p.strip()]
                if len(parts) < 3:
                    # Try splitting by 2+ spaces
                    import re
                    parts = [p.strip() for p in re.split(r"\s{2,}", line) if p.strip()]
                if not parts or len(parts) < 3:
                    continue
                low = [p.lower() for p in parts]
                if not header and any("roll" in p or "attendance" in p for p in low):
                    header = parts
                    continue
                if not header:
                    continue
                roll = parts[0].upper()
                name = parts[1].upper() if len(parts) > 1 else ""
                att  = {}
                for i, col_name in enumerate(header[2:], start=2):
                    if i >= len(parts):
                        break
                    for sub in ALL_SUBJECTS:
                        if sub.lower() in col_name.lower():
                            try:
                                att[sub] = float(parts[i].replace("%", "").strip())
                            except (ValueError, TypeError):
                                att[sub] = 0.0
                if roll and roll not in ["NAN", "ROLL NUMBER", ""]:
                    data[roll] = {"name": name, "attendance": att}

    return data


def generate_class_pdf(df, class_sec, semester, academic_year):
    buf   = io.BytesIO()
    PW    = A4[0] - 3.6*cm
    doc   = SimpleDocTemplate(buf, pagesize=A4,
            topMargin=1.5*cm, bottomMargin=1.5*cm,
            leftMargin=1.8*cm, rightMargin=1.8*cm)

    GREEN  = colors.HexColor("#1D9E75")
    DARK   = colors.HexColor("#1D5C3A")
    LT_GRN = colors.HexColor("#E1F5EE")
    STRIPE = colors.HexColor("#F4FBF7")
    GREY   = colors.HexColor("#B4B2A9")
    RED_TC = colors.HexColor("#A32D2D")
    RED_BG = colors.HexColor("#FCEBEB")
    HDR_TC = colors.HexColor("#085041")
    WARN   = colors.HexColor("#BA7517")

    T  = ParagraphStyle("T", fontSize=14, fontName="Helvetica-Bold",
                         textColor=DARK, alignment=TA_CENTER, spaceAfter=3)
    S  = ParagraphStyle("S", fontSize=8.5, fontName="Helvetica",
                         textColor=colors.HexColor("#0F6E56"),
                         alignment=TA_CENTER, spaceAfter=3)
    SH = ParagraphStyle("SH",fontSize=10, fontName="Helvetica-Bold",
                         textColor=colors.white, backColor=GREEN,
                         borderPad=5, spaceAfter=5, spaceBefore=8)
    AH = ParagraphStyle("AH",fontSize=10, fontName="Helvetica-Bold",
                         textColor=colors.HexColor("#712B13"),
                         backColor=RED_BG,
                         borderPad=5, spaceAfter=5, spaceBefore=8)
    FT = ParagraphStyle("FT",fontSize=7, fontName="Helvetica",
                         textColor=colors.HexColor("#888780"),
                         alignment=TA_CENTER)

    def cp(text, bold=False, color=None, size=8.5, align=TA_LEFT):
        st = ParagraphStyle("cp", fontSize=size,
            fontName="Helvetica-Bold" if bold else "Helvetica",
            textColor=color or colors.HexColor("#2C2C2A"),
            alignment=align, leading=11, wordWrap="LTR")
        return Paragraph(str(text) if text is not None else "—", st)

    def hp(text, size=8.5):
        st = ParagraphStyle("hp", fontSize=size, fontName="Helvetica-Bold",
            textColor=HDR_TC, alignment=TA_CENTER, leading=11)
        return Paragraph(text, st)

    def tbl(rows, cw, hdr_bg=LT_GRN):
        t = Table(rows, colWidths=cw, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0),   hdr_bg),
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
        return t

    story = []

    # Header
    story += [
        Paragraph("🌱 GreenEDM — Class Performance Summary Report", T),
        Paragraph("Kongunadu Arts and Science College | II Year IT | "
                  "GreenEDM v1.0 — IEEE Sustainable AI & ML Models", S),
        Paragraph(f"Class: {class_sec}  |  Semester: {semester}  |  "
                  f"Academic Year: {academic_year}  |  "
                  f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}", S),
        HRFlowable(width="100%", thickness=2, color=GREEN, spaceAfter=10),
    ]

    # Summary stats
    total     = len(df)
    passed    = (df["prediction"]=="PASS").sum()
    failed    = (df["prediction"]=="FAIL").sum()
    att_low   = (df["avg_attendance"]<75).sum()
    avg_att   = round(df["avg_attendance"].mean(),1)
    avg_th    = round(df["theory_avg"].mean(),1)   if "theory_avg"  in df.columns else "—"
    avg_lb    = round(df["lab_avg"].mean(),1)      if "lab_avg"     in df.columns else "—"
    avg_ov    = round(df["overall_pct"].mean(),1)  if "overall_pct" in df.columns else "—"
    pass_rate = round(passed/total*100,1) if total>0 else 0

    CW4 = [PW*0.22, PW*0.28, PW*0.22, PW*0.28]
    story.append(Paragraph("  Class Summary Statistics", SH))
    story.append(tbl([
        [hp("Metric"),hp("Value"),hp("Metric"),hp("Value")],
        [cp("Total Students"), cp(str(total),bold=True),
         cp("Pass Count"),     cp(str(int(passed)),bold=True,color=HDR_TC)],
        [cp("Fail Count"),     cp(str(int(failed)),bold=True,color=RED_TC),
         cp("Pass Rate"),      cp(f"{pass_rate}%",bold=True,
                                  color=HDR_TC if pass_rate>=60 else RED_TC)],
        [cp("Avg Attendance"), cp(f"{avg_att}%",bold=True,
                                  color=HDR_TC if avg_att>=75 else RED_TC),
         cp("Att. Risk (<75%)"),cp(str(int(att_low)),bold=True,color=RED_TC)],
        [cp("Avg Theory %"),   cp(f"{avg_th}%"),
         cp("Avg Lab %"),      cp(f"{avg_lb}%")],
        [cp("Avg Overall %"),  cp(f"{avg_ov}%",bold=True),
         cp("Semester"),       cp(semester)],
    ], CW4))
    story.append(Spacer(1, 0.3*cm))

    # Full results table
    story.append(Paragraph("  Complete Student Performance Results", SH))
    CWM = [PW*0.12,PW*0.18,PW*0.10,PW*0.10,PW*0.10,
           PW*0.10,PW*0.10,PW*0.10,PW*0.10]
    hdr_row = [hp("Roll No"), hp("Name"), hp("Avg Att%"),
               hp("Tamil"), hp("English"), hp(".NET"),
               hp("Emb.Sys"), hp("Lab"), hp("Result")]
    data_rows = [hdr_row]
    for _, r in df.iterrows():
        pred_c = HDR_TC if r["prediction"]=="PASS" else RED_TC
        att_c  = HDR_TC if r["avg_attendance"]>=75  else RED_TC
        def gv(col):
            v = r.get(col, 0)
            return f"{v:.0f}%" if v else "—"
        data_rows.append([
            cp(r["roll_number"]),
            cp(str(r["name"])[:16]),
            cp(f"{r['avg_attendance']}%", color=att_c),
            cp(gv("att_tamil")),
            cp(gv("att_english")),
            cp(gv("att_dotnet")),
            cp(gv("att_embedded")),
            cp(gv("att_dotnet_lab")),
            cp(r["prediction"], bold=True, color=pred_c),
        ])
    t_main = Table(data_rows, colWidths=CWM, repeatRows=1)
    t_main.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0), LT_GRN),
        ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0),(-1,-1),7.5),
        ("TEXTCOLOR",     (0,0),(-1,0), HDR_TC),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,STRIPE]),
        ("GRID",          (0,0),(-1,-1),0.4,GREY),
        ("LEFTPADDING",   (0,0),(-1,-1),3),
        ("RIGHTPADDING",  (0,0),(-1,-1),3),
        ("TOPPADDING",    (0,0),(-1,-1),3),
        ("BOTTOMPADDING", (0,0),(-1,-1),3),
        ("VALIGN",        (0,0),(-1,-1),"MIDDLE"),
    ]))
    story.append(t_main)
    story.append(Spacer(1, 0.3*cm))

    # Marks summary table
    story.append(Paragraph("  Marks Summary (Theory & Lab)", SH))
    CWK = [PW*0.12,PW*0.16,PW*0.12,PW*0.12,PW*0.12,PW*0.12,PW*0.12,PW*0.12]
    mk_hdr = [hp("Roll No"), hp("Name"), hp("Theory Avg%"),
              hp("Lab Avg%"), hp("Overall%"), hp("Model Exam"), hp("GreenScore"), hp("Result")]
    mk_rows = [mk_hdr]
    for _, r in df.iterrows():
        pred_c = HDR_TC if r["prediction"]=="PASS" else RED_TC
        ov     = r.get("overall_pct",0)
        ov_c   = HDR_TC if float(ov)>=50 else RED_TC
        me     = r.get("model_dotnet",r.get("model_tamil",0))
        mk_rows.append([
            cp(r["roll_number"]),
            cp(str(r["name"])[:16]),
            cp(f"{r.get('theory_avg',0):.1f}%"),
            cp(f"{r.get('lab_avg',0):.1f}%"),
            cp(f"{ov:.1f}%", color=ov_c),
            cp(f"{me:.0f}"),
            cp(str(r["greenscore"])),
            cp(r["prediction"], bold=True, color=pred_c),
        ])
    story.append(tbl(mk_rows, CWK))
    story.append(Spacer(1, 0.3*cm))

    # At-risk table
    df_risk = df[df["prediction"]=="FAIL"]
    if not df_risk.empty:
        story.append(Paragraph(
            f"  ⚠️ At-Risk Students — {len(df_risk)} Require Immediate Intervention", AH))
        CWR = [PW*0.13, PW*0.18, PW*0.12, PW*0.12, PW*0.30, PW*0.15]
        risk_hdr = [hp("Roll No"), hp("Name"), hp("Avg Att%"),
                    hp("Overall%"), hp("Reason"), hp("GreenScore")]
        risk_rows = [risk_hdr]
        for _, r in df_risk.iterrows():
            att = r["avg_attendance"]; ov = r.get("overall_pct",0)
            if att<75 and float(ov)<50:
                reason = "Low Attendance + Low Marks"
            elif att<75:
                reason = f"Attendance {att}% < 75% (Detention Risk)"
            else:
                reason = f"Overall {ov:.1f}% < 50% (Fail)"
            risk_rows.append([
                cp(r["roll_number"]),
                cp(str(r["name"])[:18]),
                cp(f"{att}%", bold=True, color=RED_TC),
                cp(f"{ov:.1f}%",  color=RED_TC),
                cp(reason, color=colors.HexColor("#712B13")),
                cp(str(r["greenscore"])),
            ])
        t_risk = Table(risk_rows, colWidths=CWR, repeatRows=1)
        t_risk.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), RED_BG),
            ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1),8),
            ("TEXTCOLOR",     (0,0),(-1,0), RED_TC),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),
             [colors.white, colors.HexColor("#FFF5F5")]),
            ("GRID",          (0,0),(-1,-1),0.4,GREY),
            ("LEFTPADDING",   (0,0),(-1,-1),4),
            ("RIGHTPADDING",  (0,0),(-1,-1),4),
            ("TOPPADDING",    (0,0),(-1,-1),3),
            ("BOTTOMPADDING", (0,0),(-1,-1),3),
            ("VALIGN",        (0,0),(-1,-1),"MIDDLE"),
        ]))
        story.append(t_risk)
        story.append(Spacer(1,0.2*cm))
        for rec in [
            "• Students with attendance < 75% in any subject face detention — immediate action required.",
            "• Schedule parent-teacher meeting for all at-risk students within 7 days.",
            "• Conduct remedial classes for students scoring below 35/75 in internal assessments.",
            "• Assign academic mentors to students with overall percentage below 40%.",
        ]:
            story.append(Paragraph(rec, ParagraphStyle("r",
                fontSize=8, fontName="Helvetica",
                textColor=colors.HexColor("#712B13"), leading=12)))
        story.append(Spacer(1,0.3*cm))

    # Subject-wise attendance distribution
    story.append(Paragraph("  Subject-wise Attendance Distribution", SH))
    att_cols_map = {
        "Tamil":         "att_tamil",
        "English":       "att_english",
        ".NET Prog.":    "att_dotnet",
        "Emb. Systems":  "att_embedded",
        ".NET & Oracle": "att_dotnet_lab",
    }
    CWA = [PW*0.20, PW*0.15, PW*0.15, PW*0.15, PW*0.20, PW*0.15]
    att_hdr = [hp("Subject"), hp("≥90%"), hp("75-89%"),
               hp("60-74%"), hp("<60% (Risk)"), hp("Avg Att%")]
    att_rows = [att_hdr]
    for label, col in att_cols_map.items():
        if col in df.columns:
            vals   = df[col].dropna()
            g90    = (vals>=90).sum()
            g75    = ((vals>=75)&(vals<90)).sum()
            g60    = ((vals>=60)&(vals<75)).sum()
            r60    = (vals<60).sum()
            avg    = round(vals.mean(),1)
            att_rows.append([
                cp(label),
                cp(str(int(g90)), color=HDR_TC),
                cp(str(int(g75)), color=HDR_TC),
                cp(str(int(g60)), color=WARN),
                cp(str(int(r60)), bold=True, color=RED_TC),
                cp(f"{avg}%",     color=HDR_TC if avg>=75 else RED_TC),
            ])
    story.append(tbl(att_rows, CWA))
    story.append(Spacer(1,0.3*cm))

    # GreenScore
    story.append(Paragraph("  GreenEDM Sustainability Metrics", SH))
    avg_gs    = round(df["greenscore"].mean(),2) if "greenscore" in df.columns else "—"
    tot_co2   = df["carbon_gco2"].sum()*50000*365/1e6 if "carbon_gco2" in df.columns else 0
    trees     = tot_co2/21.7
    story.append(tbl([
        [hp("Metric"),hp("Value"),hp("Metric"),hp("Value")],
        [cp("Avg GreenScore"), cp(str(avg_gs)),
         cp("Total Students"), cp(str(total))],
        [cp("Grid Intensity"), cp("708 gCO₂eq/kWh (India CEA)"),
         cp("Model"),          cp("XGBoost_c (GreenEDM)")],
        [cp("Annual CO₂ Saved"),cp(f"{tot_co2:,.1f} kg CO₂eq"),
         cp("Equiv. Trees"),    cp(f"{trees:.0f} trees/year")],
    ], CW4))
    story.append(Spacer(1,0.3*cm))

    # Footer
    story.append(HRFlowable(width="100%",thickness=1,
                 color=colors.HexColor("#CCCCCC"),spaceAfter=5))
    story.append(Paragraph(
        f"GreenEDM v1.0  |  II Year IT  |  {class_sec}  |  {semester}  |  "
        f"Kongunadu Arts & Science College  |  India CEA 708 gCO₂eq/kWh  |  "
        f"{datetime.now().strftime('%d %B %Y')}",FT))

    doc.build(story)
    buf.seek(0)
    return buf

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.markdown("### ⚙️ Settings")
class_sec   = st.sidebar.text_input("Class / Section", "II - IT - A")
semester    = st.sidebar.selectbox("Semester", ["Semester 3","Semester 4"])
acad_year   = st.sidebar.text_input("Academic Year", "2025-2026")
st.sidebar.markdown("---")
st.sidebar.markdown("**Subjects (II Year IT)**")
for s in ALL_SUBJECTS:
    st.sidebar.markdown(f"- {s}")
st.sidebar.markdown("---")
st.sidebar.markdown("**Max Marks**")
st.sidebar.markdown("- Theory IA: 75 each")
st.sidebar.markdown("- Assignment: 25")
st.sidebar.markdown("- Model Exam: 100")
st.sidebar.markdown("- .NET & Oracle Lab IA: 100 each")
st.sidebar.markdown("- Lab Model: 100")

# ═════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ═════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📥 Download Templates",
    "📂 Upload Attendance",
    "📝 Upload Marks",
    "🔮 Run Predictions",
    "📊 Summary & Report",
])

# ── TAB 1: DOWNLOAD TEMPLATES ────────────────────────────────────────────────
with tab1:
    st.subheader("📥 Download Upload Templates")
    st.info("Download these templates, fill in your student data, then upload in Tabs 2 and 3.")

    st.markdown('<div class="sec-hdr">📋 Attendance Template</div>',
                unsafe_allow_html=True)
    st.markdown("""
**Instructions:**
- One row per student
- Enter attendance % (0-100) for each subject separately
- Both Semester 3 and Semester 4 attendance should be filled
    """)
    col1, col2 = st.columns(2)
    with col1:
        att_xl = build_attendance_template()
        st.download_button("📥 Download Attendance Template (.xlsx)",
                           att_xl.getvalue(),
                           "GreenEDM_Attendance_Template_IIyr_IT.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with col2:
        # CSV version
        att_csv_df = pd.DataFrame({
            "Roll Number"                : ["251IT001","251IT002"],
            "Student Name"               : ["STUDENT A","STUDENT B"],
            "Attendance - Tamil (%)"     : [88.5, 72.0],
            "Attendance - English (%)"   : [85.0, 68.0],
            "Attendance - .NET Programming (%)": [90.0,75.0],
            "Attendance - Embedded Systems (%)": [82.0,71.0],
            "Attendance - .NET & Oracle Lab (%)": [91.0,65.0],
        })
        st.download_button("📥 Download Attendance Template (.csv)",
                           att_csv_df.to_csv(index=False).encode(),
                           "GreenEDM_Attendance_Template_IIyr_IT.csv",
                           "text/csv", use_container_width=True)

    st.info("💡 **PDF Upload Tip:** Fill in the Excel template above, then export it as PDF "
            "(Excel: **File → Export → Create PDF/XPS**). Upload the PDF directly in "
            "**Tab 2 → Upload Attendance**. CSV/Excel are also accepted.")

    st.markdown("---")
    st.markdown('<div class="sec-hdr">📋 Internal Marks Template</div>',
                unsafe_allow_html=True)
    st.markdown(f"""
**Instructions:**
- Theory subjects (Tamil, English, .NET Programming, Embedded Systems):
  IA1 & IA2 out of **{MAX_CIA_EACH}** | Assignment out of **{MAX_ASSIGN}** | Model Exam out of **100**
- Lab subject (.NET & Oracle Lab):
  CIA Practical out of **60** (converted to /25) | Record/Obs. Book out of **10** | Attendance auto-computed from slab
- **Note:** Attendance marks are computed automatically from your attendance % upload — no need to enter separately!
    """)
    col3, col4 = st.columns(2)
    with col3:
        marks_xl = build_marks_template()
        st.download_button("📥 Download Marks Template (.xlsx)",
                           marks_xl.getvalue(),
                           "GreenEDM_Marks_Template_IIyr_IT.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with col4:
        st.info("Fill the Excel template and upload in Tab 3 → Upload Marks")

    # Preview template structure
    st.markdown("---")
    st.markdown("#### 👀 Template Structure Preview")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Attendance Template Columns:**")
        att_preview = pd.DataFrame({
            "Column": ["Roll Number","Student Name"] +
                      [f"Attendance - {s} (%)" for s in ALL_SUBJECTS],
            "Format": ["Text","Text"] + ["0-100 (%)"] * len(ALL_SUBJECTS)
        })
        st.dataframe(att_preview, use_container_width=True, hide_index=True)
    with col_r:
        st.markdown("**Marks Template Columns (sample):**")
        marks_preview_data = []
        for sub in THEORY_SUBJECTS:
            marks_preview_data += [
                [f"{sub} - IA1", f"0-{MAX_CIA_EACH}"],
                [f"{sub} - IA2", f"0-{MAX_CIA_EACH}"],
                [f"{sub} - Assignment", f"0-{MAX_ASSIGN}"],
                [f"{sub} - Model Exam", "0-100"],
            ]
        for sub in LAB_SUBJECTS:
            marks_preview_data += [
                [f"{sub} - CIA Practical", f"0-{MAX_LAB_PRACTICAL}"],
            ]
        mp_df = pd.DataFrame(marks_preview_data, columns=["Column","Max Marks"])
        st.dataframe(mp_df, use_container_width=True,
                     hide_index=True, height=300)

# ── TAB 2: UPLOAD ATTENDANCE ──────────────────────────────────────────────────
with tab2:
    st.subheader("📂 Upload Attendance File")
    st.info("Upload the filled attendance template — **PDF, CSV, or Excel** supported.")

    # Show PDF tip
    st.markdown("""
<div style="background:#E8F4FD;border-left:4px solid #1D9E75;padding:.6rem 1rem;
border-radius:0 8px 8px 0;margin-bottom:.8rem;font-size:.9rem;">
📄 <b>PDF Upload supported!</b> Export your attendance sheet as PDF (from Excel: File → Save As → PDF)
and upload directly. The table inside the PDF will be auto-extracted.<br>
Make sure the PDF contains a table with columns: <i>Roll Number | Student Name | Attendance - &lt;Subject&gt; (%)</i>
</div>
""", unsafe_allow_html=True)

    att_file = st.file_uploader(
        "Choose Attendance File (PDF / CSV / Excel)",
        type=["pdf", "csv", "xlsx", "xls"],
        key="att_upload"
    )

    if att_file:
        fname = att_file.name.lower()
        with st.spinner("Reading attendance data..."):
            if fname.endswith(".pdf"):
                if not PDF_PARSE_AVAILABLE:
                    st.error("❌ PDF parsing library (pdfplumber) not installed. "
                             "Run: pip install pdfplumber")
                    att_data = {}
                else:
                    att_data = parse_attendance_pdf(att_file)
                    if not att_data:
                        st.warning("⚠️ Could not extract a table from the PDF. "
                                   "Please ensure the PDF contains a proper attendance "
                                   "table with headers (Roll Number, Student Name, "
                                   "Attendance - Subject %). Try uploading CSV or Excel instead.")
            else:
                att_data = parse_attendance_file(att_file)

        if att_data:
            st.success(f"✅ Loaded attendance for **{len(att_data)}** students "
                       f"from **{att_file.name}**!")
            # Preview
            prev_rows = []
            for roll, d in list(att_data.items())[:10]:
                row = {"Roll": roll, "Name": d["name"]}
                for sub, val in d["attendance"].items():
                    row[sub[:12]] = f"{val:.1f}%"
                prev_rows.append(row)
            st.dataframe(pd.DataFrame(prev_rows),
                         use_container_width=True, hide_index=True)

            st.session_state["att_data"] = att_data
            st.success("✅ Attendance saved to session! Now upload marks in Tab 3.")
        elif att_file:
            st.error("❌ Could not read attendance data. "
                     "Please use the provided template format.")

# ── TAB 3: UPLOAD MARKS ───────────────────────────────────────────────────────
with tab3:
    st.subheader("📝 Upload Internal Marks File")
    st.info("Upload the filled marks template (CSV or Excel).")

    marks_file = st.file_uploader("Choose Marks File",
                                  type=["csv","xlsx","xls"],
                                  key="marks_upload")
    if marks_file:
        with st.spinner("Reading marks data..."):
            marks_data = parse_marks_file(marks_file)

        if marks_data:
            st.success(f"✅ Loaded marks for **{len(marks_data)}** students!")
            # Preview
            prev_rows = []
            for roll, d in list(marks_data.items())[:5]:
                row = {"Roll": roll, "Name": d["name"]}
                for sub, m in d["marks"].items():
                    if "ia1" in m:
                        row[f"{sub[:8]} IA1"] = m.get("ia1",0)
                        row[f"{sub[:8]} IA2"] = m.get("ia2",0)
                prev_rows.append(row)
            st.dataframe(pd.DataFrame(prev_rows),
                         use_container_width=True, hide_index=True)

            st.session_state["marks_data"] = marks_data
            st.success("✅ Marks saved to session! Now run predictions in Tab 4.")
        else:
            st.error("Could not read marks data. Please use the template format.")

# ── TAB 4: RUN PREDICTIONS ────────────────────────────────────────────────────
with tab4:
    st.subheader("🔮 Run GreenEDM Predictions")

    att_d   = st.session_state.get("att_data",   {})
    marks_d = st.session_state.get("marks_data", {})

    ca, cm_ = st.columns(2)
    ca.metric("Students in Attendance file", len(att_d))
    cm_.metric("Students in Marks file",     len(marks_d))

    if not att_d and not marks_d:
        st.warning("⚠️ Please upload both Attendance and Marks files first (Tabs 2 & 3).")
    else:
        # Merge by roll number
        all_rolls = set(att_d.keys()) | set(marks_d.keys())
        st.info(f"Found **{len(all_rolls)}** unique students across both files.")

        if st.button("🔮 Run GreenEDM Predictions for All Students",
                     use_container_width=True):
            records = []; results = []
            for roll in sorted(all_rolls):
                a  = att_d.get(roll, {})
                mk = marks_d.get(roll, {})
                name = a.get("name", mk.get("name", roll))

                att   = a.get("attendance", {})
                marks = mk.get("marks",     {})
                res   = compute_prediction(att, marks)

                results.append({
                    "roll_number" : roll,
                    "name"        : name,
                    **att,
                    **{f"marks_{k}": v for k,v in marks.items()},
                    **res,
                })

                records.append((
                    roll, name, class_sec, semester, acad_year,
                    att.get("Tamil",0),
                    att.get("English",0),
                    att.get(".NET Programming",0),
                    att.get("Embedded Systems",0),
                    att.get(".NET & Oracle Lab",0),
                    att.get(".NET & Oracle Lab",0),
                    res["avg_attendance"],
                    marks.get("Tamil",{}).get("ia1",0),
                    marks.get("Tamil",{}).get("ia2",0),
                    marks.get("English",{}).get("ia1",0),
                    marks.get("English",{}).get("ia2",0),
                    marks.get(".NET Programming",{}).get("ia1",0),
                    marks.get(".NET Programming",{}).get("ia2",0),
                    marks.get("Embedded Systems",{}).get("ia1",0),
                    marks.get("Embedded Systems",{}).get("ia2",0),
                    marks.get("Tamil",{}).get("assign",0),
                    marks.get("English",{}).get("assign",0),
                    marks.get(".NET Programming",{}).get("assign",0),
                    marks.get("Embedded Systems",{}).get("assign",0),
                    marks.get("Tamil",{}).get("model",0),
                    marks.get("English",{}).get("model",0),
                    marks.get(".NET Programming",{}).get("model",0),
                    marks.get("Embedded Systems",{}).get("model",0),
                    marks.get(".NET & Oracle Lab",{}).get("ia1",0),
                    marks.get(".NET & Oracle Lab",{}).get("ia2",0),
                    marks.get(".NET & Oracle Lab",{}).get("lab_model",0),
                    res["theory_avg"], res["lab_avg"],
                    res["overall_pct"], res["att_status"],
                    res["prediction"], res["confidence"],
                    res["greenscore"], res["carbon_gco2"],
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ))

            save_records(records)
            df_res = pd.DataFrame(results)
            st.session_state["pred_results"] = df_res

            pass_c = (df_res["prediction"]=="PASS").sum()
            fail_c = (df_res["prediction"]=="FAIL").sum()
            att_r  = (df_res["avg_attendance"]<75).sum()

            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Total",        len(df_res))
            c2.metric("✅ Pass",       int(pass_c))
            c3.metric("❌ Fail",       int(fail_c))
            c4.metric("⚠️ Att. Risk", int(att_r))
            c5.metric("Pass Rate",    f"{pass_c/len(df_res)*100:.1f}%")

            # Quick results table
            show_cols = ["roll_number","name","avg_attendance",
                         "theory_avg","lab_avg","overall_pct","prediction","greenscore"]
            show_cols = [c for c in show_cols if c in df_res.columns]
            st.dataframe(df_res[show_cols], use_container_width=True, height=300)
            st.success("✅ Predictions saved to database! Go to Tab 5 for full report.")

# ── TAB 5: SUMMARY & REPORT ───────────────────────────────────────────────────
with tab5:
    st.subheader("📊 Class Summary & Download Report")

    df_db = get_records(class_sec, semester)
    df_ss = st.session_state.get("pred_results", None)
    df_show = df_ss if df_ss is not None and len(df_ss)>0 else df_db

    if df_show is None or (hasattr(df_show,"empty") and df_show.empty):
        st.info("No predictions yet. Run predictions in Tab 4 first.")
    else:
        total  = len(df_show)
        pass_c = (df_show["prediction"]=="PASS").sum()
        fail_c = (df_show["prediction"]=="FAIL").sum()
        att_r  = (df_show["avg_attendance"]<75).sum() if "avg_attendance" in df_show.columns else 0

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Students",   total)
        c2.metric("✅ Pass",           int(pass_c))
        c3.metric("❌ Fail / At Risk", int(fail_c))
        c4.metric("Pass Rate",        f"{pass_c/total*100:.1f}%")

        if int(att_r) > 0:
            st.markdown(
                f'<div class="err-hdr">⚠️ {int(att_r)} students have attendance below 75% '
                f'— detention risk!</div>', unsafe_allow_html=True)

        # Color-coded table
        show_cols = [c for c in ["roll_number","name","avg_attendance",
                     "theory_avg","lab_avg","overall_pct",
                     "prediction","greenscore"] if c in df_show.columns]
        def color_pred(v):
            if v=="PASS": return "background-color:#E1F5EE;color:#085041;font-weight:bold"
            if v=="FAIL": return "background-color:#FCEBEB;color:#A32D2D;font-weight:bold"
            return ""
        def color_att(v):
            try:
                if float(v)<75: return "color:#A32D2D;font-weight:bold"
            except: pass
            return ""
        styled = df_show[show_cols].style\
            .applymap(color_pred, subset=["prediction"])\
            .applymap(color_att,  subset=["avg_attendance"] if "avg_attendance" in show_cols else [])
        st.dataframe(styled, use_container_width=True, height=320)

        st.markdown("---")
        col_p, col_e = st.columns(2)

        with col_p:
            if st.button("📄 Generate PDF Class Summary Report",
                         use_container_width=True):
                with st.spinner("Generating PDF..."):
                    pdf_buf = generate_class_pdf(
                        df_show, class_sec, semester, acad_year)
                st.download_button(
                    "📥 Download PDF Report",
                    pdf_buf,
                    f"GreenEDM_Summary_{class_sec.replace(' ','_')}"
                    f"_{semester.replace(' ','_')}.pdf",
                    "application/pdf",
                    use_container_width=True
                )

        with col_e:
            xl_buf = io.BytesIO()
            df_show[show_cols].to_excel(xl_buf, index=False,
                                        sheet_name="Semester Results")
            xl_buf.seek(0)
            st.download_button(
                "📥 Download Excel Results",
                xl_buf.getvalue(),
                f"GreenEDM_{class_sec.replace(' ','_')}"
                f"_{semester.replace(' ','_')}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
