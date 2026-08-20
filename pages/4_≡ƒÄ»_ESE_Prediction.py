# =============================================================================
# GreenEDM — ESE Prediction & Risk Identification System
# File: pages/4_🎯_ESE_Prediction.py
# Purpose: Predict End Semester Exam marks using CIA + Attendance
#          Identify at-risk students and recommend study hours
# College:  Kongunadu Arts & Science College — II Year IT
# ESE Pass: Theory ≥40/75 | Lab ≥40/60
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT

st.set_page_config(
    page_title="GreenEDM — ESE Prediction",
    page_icon="🎯", layout="wide"
)

st.markdown("""
<style>
.main-hdr{background:linear-gradient(135deg,#1D5C3A,#1D9E75);padding:1.5rem;
 border-radius:12px;color:white;text-align:center;margin-bottom:1.5rem}
.high-risk{background:#FCEBEB;border-left:5px solid #D85A30;padding:.8rem 1rem;
 border-radius:0 8px 8px 0;margin:.4rem 0}
.med-risk{background:#FAEEDA;border-left:5px solid #BA7517;padding:.8rem 1rem;
 border-radius:0 8px 8px 0;margin:.4rem 0}
.low-risk{background:#E1F5EE;border-left:5px solid #1D9E75;padding:.8rem 1rem;
 border-radius:0 8px 8px 0;margin:.4rem 0}
.sec-hdr{background:#E1F5EE;border-left:4px solid #1D9E75;padding:.5rem 1rem;
 border-radius:0 8px 8px 0;font-weight:bold;color:#085041;margin:.8rem 0 .4rem}
.metric-card{background:#F4FBF7;border:1.5px solid #9FE1CB;
 border-radius:10px;padding:1rem;text-align:center}
.stButton>button{background-color:#1D9E75;color:white;border-radius:8px;
 border:none;padding:.6rem 2rem;font-size:1rem;width:100%}
.stButton>button:hover{background-color:#085041}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-hdr">
<h2>🎯 ESE Prediction & Risk Identification</h2>
<p>Predicts End Semester Exam marks using CIA + Attendance |
   Identifies at-risk students | Recommends study hours</p>
<p>Theory ESE Pass: ≥40/75 &nbsp;|&nbsp; Lab ESE Pass: ≥40/60</p>
</div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════
THEORY_SUBJECTS  = ["Tamil", "English", ".NET Programming", "Embedded Systems"]
LAB_SUBJECT      = ".NET & Oracle Lab"

# CIA structure
THEORY_CIA_MAX   = 25    # max CIA marks per theory subject
LAB_CIA_MAX      = 40    # max CIA marks for lab

# ESE structure
THEORY_ESE_MAX   = 75    # theory ESE out of 75
LAB_ESE_MAX      = 60    # lab ESE out of 60
THEORY_ESE_PASS  = 40    # pass mark theory ESE
LAB_ESE_PASS     = 40    # pass mark lab ESE

# Total marks (CIA + ESE)
THEORY_TOTAL     = 100   # 25 CIA + 75 ESE
LAB_TOTAL        = 100   # 40 CIA + 60 ESE
OVERALL_PASS_PCT = 50    # overall pass %

# Risk thresholds (based on predicted ESE %)
RISK_HIGH_BELOW  = 45    # predicted ESE% < 45 → HIGH risk
RISK_MED_BELOW   = 60    # predicted ESE% < 60 → MEDIUM risk
                          # predicted ESE% ≥ 60 → LOW risk

# Study hours recommendation basis
BASE_STUDY_HRS   = 2.0   # base hours per subject per day
MAX_STUDY_HRS    = 8.0   # max recommended hours per day

# ═════════════════════════════════════════════════════════════════════════════
# DATABASE
# ═════════════════════════════════════════════════════════════════════════════
def init_db():
    conn = sqlite3.connect("greenedm_students.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS ese_predictions(
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_number     TEXT,
        name            TEXT,
        class_section   TEXT,
        semester        TEXT,
        academic_year   TEXT,
        -- CIA inputs
        cia_tamil       REAL, cia_english     REAL,
        cia_dotnet      REAL, cia_embedded    REAL,
        cia_lab         REAL,
        avg_attendance  REAL,
        -- Predicted ESE marks
        pred_ese_tamil      REAL, pred_ese_english  REAL,
        pred_ese_dotnet     REAL, pred_ese_embedded REAL,
        pred_ese_lab        REAL,
        -- Predicted total (CIA+ESE)
        pred_total_tamil    REAL, pred_total_english  REAL,
        pred_total_dotnet   REAL, pred_total_embedded REAL,
        pred_total_lab      REAL,
        -- Pass/Fail per subject
        pass_tamil      TEXT, pass_english   TEXT,
        pass_dotnet     TEXT, pass_embedded  TEXT,
        pass_lab        TEXT,
        -- Risk
        risk_tamil      TEXT, risk_english   TEXT,
        risk_dotnet     TEXT, risk_embedded  TEXT,
        risk_lab        TEXT,
        overall_risk    TEXT,
        -- Study hours recommended per day
        hrs_tamil       REAL, hrs_english    REAL,
        hrs_dotnet      REAL, hrs_embedded   REAL,
        hrs_lab         REAL,
        -- Overall prediction
        overall_pass    TEXT,
        overall_pct     REAL,
        greenscore      REAL,
        predicted_at    TEXT)""")
    conn.commit(); conn.close()

init_db()

def save_ese(records):
    conn = sqlite3.connect("greenedm_students.db")
    conn.executemany("""INSERT OR REPLACE INTO ese_predictions
        (roll_number,name,class_section,semester,academic_year,
         cia_tamil,cia_english,cia_dotnet,cia_embedded,cia_lab,
         avg_attendance,
         pred_ese_tamil,pred_ese_english,pred_ese_dotnet,
         pred_ese_embedded,pred_ese_lab,
         pred_total_tamil,pred_total_english,pred_total_dotnet,
         pred_total_embedded,pred_total_lab,
         pass_tamil,pass_english,pass_dotnet,pass_embedded,pass_lab,
         risk_tamil,risk_english,risk_dotnet,risk_embedded,risk_lab,
         overall_risk,
         hrs_tamil,hrs_english,hrs_dotnet,hrs_embedded,hrs_lab,
         overall_pass,overall_pct,greenscore,predicted_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
               ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", records)
    conn.commit(); conn.close()

def get_ese(class_sec=None, semester=None):
    conn = sqlite3.connect("greenedm_students.db")
    q    = "SELECT * FROM ese_predictions WHERE 1=1"
    args = []
    if class_sec and class_sec.strip():
        q += " AND class_section=?"; args.append(class_sec)
    if semester and semester != "All":
        q += " AND semester=?";      args.append(semester)
    q += " ORDER BY roll_number"
    df  = pd.read_sql_query(q, conn, params=args)
    conn.close(); return df

# ═════════════════════════════════════════════════════════════════════════════
# ESE PREDICTION ENGINE
# ═════════════════════════════════════════════════════════════════════════════
def predict_ese_marks(cia_pct, att_pct, ese_max, ese_pass):
    """
    Predict ESE marks for a subject using CIA % + Attendance %.

    Model:
      Base prediction  = CIA% × 0.60 + Attendance_factor × 0.40
      Attendance factor: att%/100 normalized contribution
      Predicted ESE    = base × ese_max
      Adjusted for college curve (students tend to score 10-15% lower in ESE)

    Returns:
      predicted_ese    : predicted marks out of ese_max
      ese_pct          : predicted % in ESE
      pass_fail        : PASS / FAIL
      risk_level       : HIGH / MEDIUM / LOW
      marks_needed     : marks still needed to pass (0 if already predicted pass)
      study_hours      : recommended study hours per day
    """
    # Normalize CIA and attendance
    cia_factor  = min(cia_pct / 100, 1.0)
    att_factor  = min(att_pct  / 100, 1.0)

    # Weighted prediction score (0-1)
    raw_score   = (cia_factor * 0.65) + (att_factor * 0.35)

    # Apply college curve adjustment (ESE is harder than CIA)
    # Students typically score 85% of their CIA performance in ESE
    adjusted    = raw_score * 0.85

    # Predicted ESE marks
    pred_marks  = round(adjusted * ese_max, 1)
    pred_marks  = max(0, min(pred_marks, ese_max))
    ese_pct     = round(pred_marks / ese_max * 100, 1)

    # Pass / Fail
    pass_fail   = "PASS" if pred_marks >= ese_pass else "FAIL"

    # Risk level based on predicted ESE %
    if   ese_pct < RISK_HIGH_BELOW: risk = "HIGH"
    elif ese_pct < RISK_MED_BELOW:  risk = "MEDIUM"
    else:                            risk = "LOW"

    # Marks still needed to pass
    marks_gap   = max(0, round(ese_pass - pred_marks, 1))

    # Study hours recommendation
    # HIGH risk → more hours, LOW risk → maintenance hours
    if   risk == "HIGH":   study_hrs = round(min(BASE_STUDY_HRS + marks_gap * 0.15, MAX_STUDY_HRS), 1)
    elif risk == "MEDIUM": study_hrs = round(BASE_STUDY_HRS + marks_gap * 0.08, 1)
    else:                  study_hrs = BASE_STUDY_HRS

    return {
        "predicted_ese"  : pred_marks,
        "ese_pct"        : ese_pct,
        "pass_fail"      : pass_fail,
        "risk"           : risk,
        "marks_gap"      : marks_gap,
        "study_hrs"      : study_hrs,
    }

def predict_student_ese(student):
    """
    Full ESE prediction for one student across all subjects.
    student: dict with cia_tamil, cia_english, cia_dotnet, cia_embedded,
                        cia_lab, avg_attendance
    """
    results = {}
    avg_att = student.get("avg_attendance", 75)

    # Theory subjects
    for sub, cia_key in [
        ("Tamil",            "cia_tamil"),
        ("English",          "cia_english"),
        (".NET Programming", "cia_dotnet"),
        ("Embedded Systems", "cia_embedded"),
    ]:
        cia_val  = student.get(cia_key, 0)
        cia_pct  = round(cia_val / THEORY_CIA_MAX * 100, 1)
        r        = predict_ese_marks(cia_pct, avg_att,
                                     THEORY_ESE_MAX, THEORY_ESE_PASS)
        r["cia_marks"]  = cia_val
        r["cia_pct"]    = cia_pct
        r["total_pred"] = round(cia_val + r["predicted_ese"], 1)
        r["total_max"]  = THEORY_TOTAL
        r["total_pct"]  = round(r["total_pred"] / THEORY_TOTAL * 100, 1)
        results[sub]    = r

    # Lab subject
    cia_lab  = student.get("cia_lab", 0)
    cia_pct  = round(cia_lab / LAB_CIA_MAX * 100, 1)
    r_lab    = predict_ese_marks(cia_pct, avg_att,
                                  LAB_ESE_MAX, LAB_ESE_PASS)
    r_lab["cia_marks"]  = cia_lab
    r_lab["cia_pct"]    = cia_pct
    r_lab["total_pred"] = round(cia_lab + r_lab["predicted_ese"], 1)
    r_lab["total_max"]  = LAB_TOTAL
    r_lab["total_pct"]  = round(r_lab["total_pred"] / LAB_TOTAL * 100, 1)
    results[LAB_SUBJECT] = r_lab

    # Overall
    all_pass    = all(r["pass_fail"]=="PASS" for r in results.values())
    all_totals  = [r["total_pred"] for r in results.values()]
    all_maxes   = [THEORY_TOTAL]*4 + [LAB_TOTAL]
    overall_pct = round(sum(all_totals)/sum(all_maxes)*100, 1)

    risk_levels  = [r["risk"] for r in results.values()]
    if   risk_levels.count("HIGH")   >= 2: overall_risk = "HIGH"
    elif risk_levels.count("HIGH")   >= 1: overall_risk = "MEDIUM"
    elif risk_levels.count("MEDIUM") >= 2: overall_risk = "MEDIUM"
    else:                                   overall_risk = "LOW"

    total_study = round(sum(r["study_hrs"] for r in results.values()), 1)

    # Identify weak subjects
    weak_subs  = [s for s,r in results.items() if r["risk"]=="HIGH"]
    med_subs   = [s for s,r in results.items() if r["risk"]=="MEDIUM"]

    # GreenScore
    conf   = 0.92 if all_pass else 0.85
    e_inf  = (15.0*2.8/1000)/3600000
    gs     = round(conf/(1+1000*e_inf), 2)

    return {
        "subjects"     : results,
        "overall_pass" : "PASS" if all_pass else "FAIL",
        "overall_pct"  : overall_pct,
        "overall_risk" : overall_risk,
        "total_study"  : total_study,
        "weak_subs"    : weak_subs,
        "med_subs"     : med_subs,
        "greenscore"   : gs,
    }

# ═════════════════════════════════════════════════════════════════════════════
# PDF REPORT GENERATOR
# ═════════════════════════════════════════════════════════════════════════════
def generate_ese_pdf(df, class_sec, semester, academic_year):
    buf  = io.BytesIO()
    PW   = A4[0] - 3.6*cm
    doc  = SimpleDocTemplate(buf, pagesize=A4,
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
    AMB_TC = colors.HexColor("#633806")
    AMB_BG = colors.HexColor("#FAEEDA")

    T  = ParagraphStyle("T", fontSize=13, fontName="Helvetica-Bold",
                         textColor=DARK, alignment=TA_CENTER, spaceAfter=3)
    S  = ParagraphStyle("S", fontSize=8.5, fontName="Helvetica",
                         textColor=colors.HexColor("#0F6E56"),
                         alignment=TA_CENTER, spaceAfter=3)
    SH = ParagraphStyle("SH",fontSize=10, fontName="Helvetica-Bold",
                         textColor=colors.white, backColor=GREEN,
                         borderPad=5, spaceAfter=5, spaceBefore=8)
    AH = ParagraphStyle("AH",fontSize=10, fontName="Helvetica-Bold",
                         textColor=RED_TC, backColor=RED_BG,
                         borderPad=5, spaceAfter=5, spaceBefore=8)
    MH = ParagraphStyle("MH",fontSize=10, fontName="Helvetica-Bold",
                         textColor=AMB_TC, backColor=AMB_BG,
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
        return Paragraph(text, ParagraphStyle("hp", fontSize=size,
            fontName="Helvetica-Bold", textColor=HDR_TC,
            alignment=TA_CENTER, leading=11))

    def base_tbl(rows, cw):
        t = Table(rows, colWidths=cw, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0),   LT_GRN),
            ("FONTNAME",      (0,0),(-1,0),   "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1),  8),
            ("TEXTCOLOR",     (0,0),(-1,0),   HDR_TC),
            ("TEXTCOLOR",     (0,1),(-1,-1),  colors.HexColor("#2C2C2A")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),  [colors.white,STRIPE]),
            ("GRID",          (0,0),(-1,-1),  0.4,GREY),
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
        Paragraph("🎯 GreenEDM — ESE Prediction & Risk Report", T),
        Paragraph("Kongunadu Arts & Science College | II Year IT | "
                  "CIA + Attendance Based ESE Prediction", S),
        Paragraph(f"Class: {class_sec}  |  Semester: {semester}  |  "
                  f"Academic Year: {academic_year}  |  "
                  f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}", S),
        Paragraph("Theory ESE Pass: ≥40/75  |  Lab ESE Pass: ≥40/60  |  "
                  "Prediction Model: CIA(65%) + Attendance(35%)", S),
        HRFlowable(width="100%", thickness=2, color=GREEN, spaceAfter=10),
    ]

    # Summary stats
    total     = len(df)
    pred_pass = (df["overall_pass"]=="PASS").sum() if "overall_pass" in df.columns else 0
    pred_fail = total - pred_pass
    high_risk = (df["overall_risk"]=="HIGH").sum()   if "overall_risk" in df.columns else 0
    med_risk  = (df["overall_risk"]=="MEDIUM").sum() if "overall_risk" in df.columns else 0
    low_risk  = (df["overall_risk"]=="LOW").sum()    if "overall_risk" in df.columns else 0

    CW4 = [PW*0.22, PW*0.28, PW*0.22, PW*0.28]
    story.append(Paragraph("  Prediction Summary", SH))
    story.append(base_tbl([
        [hp("Metric"),hp("Value"),hp("Metric"),hp("Value")],
        [cp("Total Students"),   cp(str(total), bold=True),
         cp("Predicted PASS"),   cp(str(int(pred_pass)), bold=True, color=HDR_TC)],
        [cp("Predicted FAIL"),   cp(str(int(pred_fail)), bold=True, color=RED_TC),
         cp("Pass Rate"),        cp(f"{pred_pass/total*100:.1f}%", bold=True,
                                   color=HDR_TC if pred_pass/total>=0.6 else RED_TC)],
        [cp("🔴 HIGH Risk"),     cp(str(int(high_risk)), bold=True, color=RED_TC),
         cp("🟡 MEDIUM Risk"),   cp(str(int(med_risk)),  bold=True, color=AMB_TC)],
        [cp("🟢 LOW Risk"),      cp(str(int(low_risk)),  bold=True, color=HDR_TC),
         cp("Semester"),         cp(semester)],
    ], CW4))
    story.append(Spacer(1, 0.3*cm))

    # Full prediction table
    story.append(Paragraph("  Subject-wise ESE Prediction Results", SH))
    SUBS_SHORT = ["Tamil","English",".NET","Embedded","Lab"]
    CWM = [PW*0.10, PW*0.14] + [PW*0.10]*5 + [PW*0.10, PW*0.10, PW*0.08, PW*0.08]
    hdr = ([hp("Roll"), hp("Name")] +
           [hp(f"{s}\n/ESE") for s in SUBS_SHORT] +
           [hp("Overall%"), hp("Result"), hp("Risk"), hp("Study\nHrs")])
    rows = [hdr]

    for _, r in df.iterrows():
        risk    = r.get("overall_risk","—")
        res     = r.get("overall_pass","—")
        res_col = HDR_TC if res=="PASS" else RED_TC
        rsk_col = RED_TC if risk=="HIGH" else (AMB_TC if risk=="MEDIUM" else HDR_TC)
        rsk_ico = "🔴" if risk=="HIGH" else ("🟡" if risk=="MEDIUM" else "🟢")
        ov_pct  = r.get("overall_pct", 0)

        ese_vals = [
            r.get("pred_ese_tamil",0),
            r.get("pred_ese_english",0),
            r.get("pred_ese_dotnet",0),
            r.get("pred_ese_embedded",0),
            r.get("pred_ese_lab",0),
        ]
        ese_maxes = [75,75,75,75,60]

        def ese_cell(val, mx):
            v   = round(float(val),1)
            pss = THEORY_ESE_PASS if mx==75 else LAB_ESE_PASS
            col = HDR_TC if v>=pss else RED_TC
            return cp(f"{v}/{mx}", color=col)

        total_hrs = sum([
            r.get("hrs_tamil",0), r.get("hrs_english",0),
            r.get("hrs_dotnet",0), r.get("hrs_embedded",0),
            r.get("hrs_lab",0)
        ])

        rows.append([
            cp(r["roll_number"]),
            cp(str(r["name"])[:14]),
            *[ese_cell(v,m) for v,m in zip(ese_vals, ese_maxes)],
            cp(f"{ov_pct:.1f}%",
               color=HDR_TC if float(ov_pct)>=50 else RED_TC),
            cp(res,      bold=True, color=res_col),
            cp(f"{rsk_ico}{risk}", color=rsk_col),
            cp(f"{total_hrs:.0f}h"),
        ])

    t_main = Table(rows, colWidths=CWM, repeatRows=1)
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

    # HIGH RISK students — detailed breakdown
    df_high = df[df["overall_risk"]=="HIGH"] if "overall_risk" in df.columns else pd.DataFrame()
    if not df_high.empty:
        story.append(Paragraph(
            f"  🔴 HIGH RISK Students — {len(df_high)} Students Need Immediate Attention", AH))
        CWH = [PW*0.12,PW*0.16,PW*0.14,PW*0.14,PW*0.22,PW*0.22]
        h_rows = [[hp("Roll"),hp("Name"),hp("CIA Avg%"),
                   hp("Pred.ESE%"),hp("Weak Subjects"),hp("Study Plan")]]
        for _, r in df_high.iterrows():
            cia_avg  = np.mean([r.get("cia_tamil",0)/THEORY_CIA_MAX,
                                r.get("cia_english",0)/THEORY_CIA_MAX,
                                r.get("cia_dotnet",0)/THEORY_CIA_MAX,
                                r.get("cia_embedded",0)/THEORY_CIA_MAX])*100
            ese_vals = [r.get("pred_ese_tamil",0)/75,
                        r.get("pred_ese_english",0)/75,
                        r.get("pred_ese_dotnet",0)/75,
                        r.get("pred_ese_embedded",0)/75,
                        r.get("pred_ese_lab",0)/60]
            ese_avg  = round(np.mean(ese_vals)*100,1)
            sub_names = ["Tamil","English",".NET","Embedded","Lab"]
            ese_pass_vals = [40/75,40/75,40/75,40/75,40/60]
            weak = [s for s,v,p in zip(sub_names,ese_vals,ese_pass_vals) if v<p]
            total_hrs = sum([r.get(f"hrs_{k}",0) for k in
                             ["tamil","english","dotnet","embedded","lab"]])
            h_rows.append([
                cp(r["roll_number"]),
                cp(str(r["name"])[:14]),
                cp(f"{cia_avg:.1f}%", color=RED_TC),
                cp(f"{ese_avg:.1f}%", color=RED_TC),
                cp(", ".join(weak) if weak else "All subjects",
                   color=RED_TC),
                cp(f"{total_hrs:.0f} hrs/day total"),
            ])
        t_h = Table(h_rows, colWidths=CWH, repeatRows=1)
        t_h.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), RED_BG),
            ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1),8),
            ("TEXTCOLOR",     (0,0),(-1,0), RED_TC),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),
             [colors.white,colors.HexColor("#FFF5F5")]),
            ("GRID",          (0,0),(-1,-1),0.4,GREY),
            ("LEFTPADDING",   (0,0),(-1,-1),4),
            ("RIGHTPADDING",  (0,0),(-1,-1),4),
            ("TOPPADDING",    (0,0),(-1,-1),3),
            ("BOTTOMPADDING", (0,0),(-1,-1),3),
            ("VALIGN",        (0,0),(-1,-1),"MIDDLE"),
        ]))
        story.append(t_h)
        story.append(Spacer(1,0.2*cm))
        for rec in [
            "• Schedule immediate one-on-one mentoring sessions for all HIGH RISK students.",
            "• Conduct subject-wise remedial classes focusing on weak areas identified above.",
            "• Share subject-wise study plan with students and parents within 3 days.",
            "• Monitor weekly progress — re-run GreenEDM prediction after each internal test.",
            "• HIGH RISK students must attend all remaining classes without exception.",
        ]:
            story.append(Paragraph(rec, ParagraphStyle("r",
                fontSize=8, fontName="Helvetica",
                textColor=RED_TC, leading=12)))
        story.append(Spacer(1,0.3*cm))

    # MEDIUM RISK
    df_med = df[df["overall_risk"]=="MEDIUM"] if "overall_risk" in df.columns else pd.DataFrame()
    if not df_med.empty:
        story.append(Paragraph(
            f"  🟡 MEDIUM RISK Students — {len(df_med)} Students Need Additional Support", MH))
        CWM2 = [PW*0.13,PW*0.18,PW*0.15,PW*0.15,PW*0.20,PW*0.19]
        m_rows = [[hp("Roll"),hp("Name"),hp("CIA Avg%"),
                   hp("Pred.ESE%"),hp("Subjects to Focus"),hp("Study Plan")]]
        for _, r in df_med.iterrows():
            cia_avg  = np.mean([r.get("cia_tamil",0)/THEORY_CIA_MAX,
                                r.get("cia_english",0)/THEORY_CIA_MAX,
                                r.get("cia_dotnet",0)/THEORY_CIA_MAX,
                                r.get("cia_embedded",0)/THEORY_CIA_MAX])*100
            ese_vals2= [r.get("pred_ese_tamil",0)/75,
                        r.get("pred_ese_english",0)/75,
                        r.get("pred_ese_dotnet",0)/75,
                        r.get("pred_ese_embedded",0)/75,
                        r.get("pred_ese_lab",0)/60]
            ese_avg2 = round(np.mean(ese_vals2)*100,1)
            snames   = ["Tamil","English",".NET","Embedded","Lab"]
            focus    = [s for s,v in zip(snames,ese_vals2) if v<0.60]
            total_hrs2 = sum([r.get(f"hrs_{k}",0) for k in
                              ["tamil","english","dotnet","embedded","lab"]])
            m_rows.append([
                cp(r["roll_number"]),
                cp(str(r["name"])[:16]),
                cp(f"{cia_avg:.1f}%", color=AMB_TC),
                cp(f"{ese_avg2:.1f}%",color=AMB_TC),
                cp(", ".join(focus) if focus else "Focus on all",
                   color=AMB_TC),
                cp(f"{total_hrs2:.0f} hrs/day total"),
            ])
        t_m = Table(m_rows, colWidths=CWM2, repeatRows=1)
        t_m.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), AMB_BG),
            ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1),8),
            ("TEXTCOLOR",     (0,0),(-1,0), AMB_TC),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),
             [colors.white,colors.HexColor("#FFFBF0")]),
            ("GRID",          (0,0),(-1,-1),0.4,GREY),
            ("LEFTPADDING",   (0,0),(-1,-1),4),
            ("RIGHTPADDING",  (0,0),(-1,-1),4),
            ("TOPPADDING",    (0,0),(-1,-1),3),
            ("BOTTOMPADDING", (0,0),(-1,-1),3),
            ("VALIGN",        (0,0),(-1,-1),"MIDDLE"),
        ]))
        story.append(t_m)
        story.append(Spacer(1,0.3*cm))

    # Study plan summary
    story.append(Paragraph("  Recommended Daily Study Hours by Subject", SH))
    CWS = [PW*0.15,PW*0.17,PW*0.12,PW*0.12,PW*0.12,PW*0.12,PW*0.12,PW*0.08]
    s_rows = [[hp("Roll"),hp("Name"),
               hp("Tamil"),hp("English"),hp(".NET"),hp("Embedded"),
               hp("Lab"),hp("Total/day")]]
    for _, r in df.iterrows():
        hrs = [r.get("hrs_tamil",0),r.get("hrs_english",0),
               r.get("hrs_dotnet",0),r.get("hrs_embedded",0),
               r.get("hrs_lab",0)]
        total = sum(hrs)
        risk  = r.get("overall_risk","LOW")
        tc    = RED_TC if risk=="HIGH" else (AMB_TC if risk=="MEDIUM" else HDR_TC)
        s_rows.append([
            cp(r["roll_number"]),
            cp(str(r["name"])[:15]),
            *[cp(f"{h:.1f}h", color=RED_TC if h>4 else (AMB_TC if h>3 else HDR_TC))
              for h in hrs],
            cp(f"{total:.1f}h", bold=True, color=tc),
        ])
    story.append(base_tbl(s_rows, CWS))
    story.append(Spacer(1,0.3*cm))

    # Footer
    story.append(HRFlowable(width="100%",thickness=1,
                 color=colors.HexColor("#CCCCCC"),spaceAfter=5))
    story.append(Paragraph(
        f"GreenEDM v1.0  |  ESE Prediction: CIA(65%)+Attendance(35%)  |  "
        f"Theory ESE Pass ≥40/75  |  Lab ESE Pass ≥40/60  |  "
        f"II Year IT  |  {class_sec}  |  {datetime.now().strftime('%d %B %Y')}",FT))

    doc.build(story)
    buf.seek(0)
    return buf

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.markdown("### ⚙️ Settings")
class_sec  = st.sidebar.text_input("Class / Section", "II - IT - A")
semester   = st.sidebar.selectbox("Semester", ["Semester 3","Semester 4"])
acad_year  = st.sidebar.text_input("Academic Year", "2025-2026")
st.sidebar.markdown("---")
st.sidebar.markdown("**📊 Prediction Model**")
st.sidebar.markdown("CIA marks → 65%")
st.sidebar.markdown("Attendance → 35%")
st.sidebar.markdown("College curve → 0.85×")
st.sidebar.markdown("---")
st.sidebar.markdown("**🎯 ESE Pass Marks**")
st.sidebar.markdown("Theory: ≥ 40 / 75")
st.sidebar.markdown("Lab: ≥ 40 / 60")
st.sidebar.markdown("---")
st.sidebar.markdown("**⚠️ Risk Levels**")
st.sidebar.markdown("🔴 HIGH   : Predicted ESE < 45%")
st.sidebar.markdown("🟡 MEDIUM : Predicted ESE 45–60%")
st.sidebar.markdown("🟢 LOW    : Predicted ESE ≥ 60%")

# ═════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ═════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📥 Enter / Upload CIA Data",
    "🔮 ESE Prediction Results",
    "⚠️ Risk Dashboard",
    "📄 Download Report",
])

# ═══════════════════════════════════════════════════════
# TAB 1 — ENTER CIA DATA
# ═══════════════════════════════════════════════════════
with tab1:
    st.subheader("📥 Enter CIA Marks & Attendance for ESE Prediction")
    st.info("""
**How this works:**
1. Enter each student's CIA total marks and average attendance
2. Click **Predict ESE** — GreenEDM will predict their ESE performance
3. The system uses: CIA marks (65%) + Attendance (35%) to predict ESE marks
4. Students at HIGH/MEDIUM risk are flagged with study recommendations
    """)

    # ── Option A: Upload file ────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">📂 Option A — Upload CIA Summary File</div>',
                unsafe_allow_html=True)

    # Build template
    tmpl_df = pd.DataFrame({
        "Roll Number"           : ["251IT001","251IT002","251IT003"],
        "Student Name"          : ["STUDENT A","STUDENT B","STUDENT C"],
        "Avg Attendance (%)"    : [88.5,72.0,91.0],
        "CIA Tamil (/25)"       : [20,12,23],
        "CIA English (/25)"     : [18,10,22],
        "CIA .NET Programming (/25)" : [19,11,24],
        "CIA Embedded Systems (/25)" : [17,9,21],
        "CIA Lab (/40)"         : [32,18,38],
    })

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        xl_buf = io.BytesIO()
        tmpl_df.to_excel(xl_buf, index=False, sheet_name="CIA Data")
        xl_buf.seek(0)
        st.download_button("📥 Download CIA Upload Template (.xlsx)",
                           xl_buf.getvalue(),
                           "GreenEDM_ESE_CIA_Template.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with col_t2:
        st.download_button("📥 Download CIA Upload Template (.csv)",
                           tmpl_df.to_csv(index=False).encode(),
                           "GreenEDM_ESE_CIA_Template.csv",
                           "text/csv", use_container_width=True)

    uploaded = st.file_uploader("Upload filled CIA template",
                                type=["csv","xlsx","xls"],
                                key="ese_upload")
    if uploaded:
        fname = uploaded.name.lower()
        df_up = pd.read_csv(uploaded) if fname.endswith(".csv") else pd.read_excel(uploaded)
        df_up.columns = [str(c).strip() for c in df_up.columns]
        st.success(f"✅ Loaded {len(df_up)} students")
        st.dataframe(df_up, use_container_width=True)

        if st.button("🔮 Predict ESE for Uploaded Students",
                     use_container_width=True):
            records = []; results = []
            for _, row in df_up.iterrows():
                def gv(keys, default=0.0):
                    for k in keys:
                        for col in df_up.columns:
                            if k.lower() in col.lower():
                                try:    return float(row[col])
                                except: return default
                    return default

                s = {
                    "roll_number"   : str(row.iloc[0]).strip().upper(),
                    "name"          : str(row.iloc[1]).strip().upper(),
                    "avg_attendance": gv(["attendance","att"]),
                    "cia_tamil"     : gv(["tamil"]),
                    "cia_english"   : gv(["english"]),
                    "cia_dotnet"    : gv([".net","dotnet","net prog"]),
                    "cia_embedded"  : gv(["embedded"]),
                    "cia_lab"       : gv(["lab"]),
                }
                res = predict_student_ese(s)
                s.update(res)
                results.append(s)

                subs = res["subjects"]
                records.append((
                    s["roll_number"], s["name"], class_sec,
                    semester, acad_year,
                    s["cia_tamil"], s["cia_english"],
                    s["cia_dotnet"], s["cia_embedded"], s["cia_lab"],
                    s["avg_attendance"],
                    subs["Tamil"]["predicted_ese"],
                    subs["English"]["predicted_ese"],
                    subs[".NET Programming"]["predicted_ese"],
                    subs["Embedded Systems"]["predicted_ese"],
                    subs[LAB_SUBJECT]["predicted_ese"],
                    subs["Tamil"]["total_pred"],
                    subs["English"]["total_pred"],
                    subs[".NET Programming"]["total_pred"],
                    subs["Embedded Systems"]["total_pred"],
                    subs[LAB_SUBJECT]["total_pred"],
                    subs["Tamil"]["pass_fail"],
                    subs["English"]["pass_fail"],
                    subs[".NET Programming"]["pass_fail"],
                    subs["Embedded Systems"]["pass_fail"],
                    subs[LAB_SUBJECT]["pass_fail"],
                    subs["Tamil"]["risk"],
                    subs["English"]["risk"],
                    subs[".NET Programming"]["risk"],
                    subs["Embedded Systems"]["risk"],
                    subs[LAB_SUBJECT]["risk"],
                    res["overall_risk"],
                    subs["Tamil"]["study_hrs"],
                    subs["English"]["study_hrs"],
                    subs[".NET Programming"]["study_hrs"],
                    subs["Embedded Systems"]["study_hrs"],
                    subs[LAB_SUBJECT]["study_hrs"],
                    res["overall_pass"],
                    res["overall_pct"],
                    res["greenscore"],
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ))

            save_ese(records)
            st.session_state["ese_results"] = pd.DataFrame(results)
            st.success(f"✅ ESE predictions complete for {len(results)} students! "
                       "Go to **🔮 ESE Prediction Results** tab.")

    st.markdown("---")
    # ── Option B: Manual single student ──────────────────────────────────
    st.markdown('<div class="sec-hdr">✏️ Option B — Manual Single Student Entry</div>',
                unsafe_allow_html=True)

    with st.form("manual_ese"):
        c1,c2 = st.columns(2)
        with c1:
            m_roll = st.text_input("Roll Number", "251IT001")
            m_name = st.text_input("Student Name", "STUDENT NAME")
            m_att  = st.slider("Average Attendance (%)", 0.0,100.0,85.0,0.5)
        with c2:
            m_tamil    = st.number_input("CIA Tamil (/25)",    0.0,25.0,18.0,0.5)
            m_english  = st.number_input("CIA English (/25)",  0.0,25.0,17.0,0.5)
            m_dotnet   = st.number_input("CIA .NET Prog (/25)",0.0,25.0,20.0,0.5)
            m_embedded = st.number_input("CIA Embedded (/25)", 0.0,25.0,16.0,0.5)
            m_lab      = st.number_input("CIA Lab (/40)",      0.0,40.0,30.0,0.5)
        m_sub = st.form_submit_button("🔮 Predict ESE", use_container_width=True)

    if m_sub:
        s   = {"roll_number": m_roll.upper(), "name": m_name.upper(),
               "avg_attendance": m_att, "cia_tamil": m_tamil,
               "cia_english": m_english, "cia_dotnet": m_dotnet,
               "cia_embedded": m_embedded, "cia_lab": m_lab}
        res = predict_student_ese(s)
        s.update(res)

        # Display subject-wise results
        st.markdown("---")
        st.subheader(f"📊 ESE Prediction — {m_name.upper()} ({m_roll.upper()})")

        risk_col = {"HIGH":"#FCEBEB","MEDIUM":"#FAEEDA","LOW":"#E1F5EE"}
        risk_txt = {"HIGH":"🔴 HIGH RISK","MEDIUM":"🟡 MEDIUM RISK","LOW":"🟢 LOW RISK"}

        # Overall result
        r1,r2,r3,r4,r5 = st.columns(5)
        r1.metric("Overall Result", res["overall_pass"])
        r2.metric("Overall %",      f"{res['overall_pct']}%")
        r3.metric("Risk Level",     res["overall_risk"])
        r4.metric("GreenScore",     res["greenscore"])
        r5.metric("Total Study Hrs",f"{res['total_study']}h/day")

        st.markdown("---")
        st.subheader("📚 Subject-wise ESE Prediction")

        all_subs = THEORY_SUBJECTS + [LAB_SUBJECT]
        cols = st.columns(len(all_subs))
        for col, sub in zip(cols, all_subs):
            sr     = res["subjects"][sub]
            mx     = THEORY_ESE_MAX if sub!=LAB_SUBJECT else LAB_ESE_MAX
            ps     = THEORY_ESE_PASS if sub!=LAB_SUBJECT else LAB_ESE_PASS
            bg     = risk_col[sr["risk"]]
            col.markdown(f"""
<div style="background:{bg};border-radius:10px;padding:.8rem;text-align:center;border:1px solid #CCCCCC">
<b style="font-size:12px">{sub[:15]}</b><br>
<span style="font-size:22px;font-weight:bold">
  {sr['predicted_ese']}/{mx}
</span><br>
<span style="font-size:11px">CIA: {sr['cia_marks']:.0f} | Att→ESE: {sr['ese_pct']}%</span><br>
<span style="font-size:12px;font-weight:bold;
  color:{'#085041' if sr['pass_fail']=='PASS' else '#A32D2D'}">
  {'✅ PASS' if sr['pass_fail']=='PASS' else '❌ FAIL'}
</span><br>
<span style="font-size:11px">{risk_txt[sr['risk']]}</span><br>
<span style="font-size:11px">📖 {sr['study_hrs']}h/day</span>
{'<br><span style="font-size:10px;color:#A32D2D">Need '+str(sr["marks_gap"])+' more marks</span>' if sr['marks_gap']>0 else ''}
</div>""", unsafe_allow_html=True)

        # Weak area identification
        if res["weak_subs"]:
            st.error(f"⚠️ **Weak Areas (HIGH RISK):** {', '.join(res['weak_subs'])}")
        if res["med_subs"]:
            st.warning(f"📌 **Needs Attention (MEDIUM RISK):** {', '.join(res['med_subs'])}")

        # Study plan
        st.markdown("---")
        st.subheader("📅 Recommended Study Plan")
        plan_data = []
        for sub in all_subs:
            sr = res["subjects"][sub]
            plan_data.append({
                "Subject"          : sub,
                "CIA Marks"        : f"{sr['cia_marks']:.0f}",
                "Predicted ESE"    : f"{sr['predicted_ese']:.1f}/"
                                     f"{'75' if sub!=LAB_SUBJECT else '60'}",
                "Pass/Fail"        : sr["pass_fail"],
                "Risk"             : sr["risk"],
                "Marks Gap"        : f"+{sr['marks_gap']} needed" if sr["marks_gap"]>0 else "On track",
                "Study Hrs/Day"    : f"{sr['study_hrs']} hrs",
            })
        st.dataframe(pd.DataFrame(plan_data),
                     use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════
# TAB 2 — PREDICTION RESULTS
# ═══════════════════════════════════════════════════════
with tab2:
    st.subheader("🔮 Class-wise ESE Prediction Results")
    df_ese = st.session_state.get("ese_results", get_ese(class_sec, semester))

    if df_ese is None or (hasattr(df_ese,"empty") and df_ese.empty):
        st.info("No predictions yet. Enter data in Tab 1 first.")
    else:
        total  = len(df_ese)
        pass_c = (df_ese["overall_pass"]=="PASS").sum() if "overall_pass" in df_ese.columns else 0

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Total",        total)
        c2.metric("Pred. PASS",   int(pass_c))
        c3.metric("Pred. FAIL",   int(total-pass_c))
        c4.metric("Pass Rate",    f"{pass_c/total*100:.1f}%")
        c5.metric("HIGH Risk",
                  int((df_ese["overall_risk"]=="HIGH").sum())
                  if "overall_risk" in df_ese.columns else 0)

        st.markdown("---")
        # Show subject-wise predicted ESE
        show_cols = [c for c in [
            "roll_number","name","avg_attendance",
            "pred_ese_tamil","pred_ese_english",
            "pred_ese_dotnet","pred_ese_embedded","pred_ese_lab",
            "overall_pct","overall_pass","overall_risk"
        ] if c in df_ese.columns]

        def color_risk(v):
            if v=="HIGH":   return "background:#FCEBEB;color:#A32D2D;font-weight:bold"
            if v=="MEDIUM": return "background:#FAEEDA;color:#633806;font-weight:bold"
            if v=="LOW":    return "background:#E1F5EE;color:#085041;font-weight:bold"
            return ""
        def color_pass(v):
            if v=="PASS": return "color:#085041;font-weight:bold"
            if v=="FAIL": return "color:#A32D2D;font-weight:bold"
            return ""

        styled = df_ese[show_cols].style\
            .applymap(color_risk, subset=["overall_risk"] if "overall_risk" in show_cols else [])\
            .applymap(color_pass, subset=["overall_pass"] if "overall_pass" in show_cols else [])
        st.dataframe(styled, use_container_width=True, height=380)

# ═══════════════════════════════════════════════════════
# TAB 3 — RISK DASHBOARD
# ═══════════════════════════════════════════════════════
with tab3:
    st.subheader("⚠️ Student Risk Dashboard")
    df_risk_all = st.session_state.get("ese_results", get_ese(class_sec, semester))

    if df_risk_all is None or (hasattr(df_risk_all,"empty") and df_risk_all.empty):
        st.info("No predictions yet. Enter data in Tab 1 first.")
    else:
        # Risk counts
        high_c = int((df_risk_all["overall_risk"]=="HIGH").sum())   if "overall_risk" in df_risk_all.columns else 0
        med_c  = int((df_risk_all["overall_risk"]=="MEDIUM").sum()) if "overall_risk" in df_risk_all.columns else 0
        low_c  = int((df_risk_all["overall_risk"]=="LOW").sum())    if "overall_risk" in df_risk_all.columns else 0

        c1,c2,c3 = st.columns(3)
        c1.markdown(f'<div class="metric-card"><h2 style="color:#A32D2D">🔴 {high_c}</h2>'
                    f'<p>HIGH Risk Students</p></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h2 style="color:#633806">🟡 {med_c}</h2>'
                    f'<p>MEDIUM Risk Students</p></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h2 style="color:#085041">🟢 {low_c}</h2>'
                    f'<p>LOW Risk Students</p></div>', unsafe_allow_html=True)

        st.markdown("---")

        # HIGH RISK
        if high_c > 0:
            st.markdown('<div class="sec-hdr" style="background:#FCEBEB;border-left-color:#D85A30;color:#712B13">'
                        f'🔴 HIGH RISK — {high_c} Students Need Immediate Intervention</div>',
                        unsafe_allow_html=True)
            df_h = df_risk_all[df_risk_all["overall_risk"]=="HIGH"]
            for _, r in df_h.iterrows():
                ese_vals = [r.get("pred_ese_tamil",0), r.get("pred_ese_english",0),
                            r.get("pred_ese_dotnet",0), r.get("pred_ese_embedded",0)]
                ese_max  = [75,75,75,75]
                snames   = ["Tamil","English",".NET Prog","Embedded"]
                weak     = [s for s,v,m in zip(snames,ese_vals,ese_max)
                            if v/m*100 < RISK_HIGH_BELOW]
                hrs_total= sum([r.get(f"hrs_{k}",0) for k in
                                ["tamil","english","dotnet","embedded","lab"]])
                st.markdown(f"""
<div class="high-risk">
<b>🔴 {r['roll_number']} — {r['name']}</b><br>
<span style="font-size:13px">
Predicted ESE: Tamil={r.get('pred_ese_tamil',0):.0f}/75 |
English={r.get('pred_ese_english',0):.0f}/75 |
.NET={r.get('pred_ese_dotnet',0):.0f}/75 |
Embedded={r.get('pred_ese_embedded',0):.0f}/75 |
Lab={r.get('pred_ese_lab',0):.0f}/60<br>
<b>Weak Subjects:</b> {', '.join(weak) if weak else 'All subjects need attention'} &nbsp;|&nbsp;
<b>Attendance:</b> {r.get('avg_attendance',0):.1f}% &nbsp;|&nbsp;
<b>Recommended:</b> {hrs_total:.0f} study hrs/day total
</span>
</div>""", unsafe_allow_html=True)

        # MEDIUM RISK
        if med_c > 0:
            st.markdown('<div class="sec-hdr" style="background:#FAEEDA;border-left-color:#BA7517;color:#633806">'
                        f'🟡 MEDIUM RISK — {med_c} Students Need Additional Support</div>',
                        unsafe_allow_html=True)
            df_m = df_risk_all[df_risk_all["overall_risk"]=="MEDIUM"]
            for _, r in df_m.iterrows():
                ese_vals = [r.get("pred_ese_tamil",0), r.get("pred_ese_english",0),
                            r.get("pred_ese_dotnet",0), r.get("pred_ese_embedded",0)]
                focus    = [s for s,v in zip(["Tamil","English",".NET","Embedded"],ese_vals)
                            if v/75*100 < RISK_MED_BELOW]
                hrs_total= sum([r.get(f"hrs_{k}",0) for k in
                                ["tamil","english","dotnet","embedded","lab"]])
                st.markdown(f"""
<div class="med-risk">
<b>🟡 {r['roll_number']} — {r['name']}</b><br>
<span style="font-size:13px">
Predicted ESE: Tamil={r.get('pred_ese_tamil',0):.0f}/75 |
English={r.get('pred_ese_english',0):.0f}/75 |
.NET={r.get('pred_ese_dotnet',0):.0f}/75 |
Embedded={r.get('pred_ese_embedded',0):.0f}/75 |
Lab={r.get('pred_ese_lab',0):.0f}/60<br>
<b>Focus on:</b> {', '.join(focus) if focus else 'Maintain current performance'} &nbsp;|&nbsp;
<b>Recommended:</b> {hrs_total:.0f} study hrs/day
</span>
</div>""", unsafe_allow_html=True)

        # LOW RISK
        if low_c > 0:
            st.markdown('<div class="sec-hdr">'
                        f'🟢 LOW RISK — {low_c} Students on Track</div>',
                        unsafe_allow_html=True)
            df_l   = df_risk_all[df_risk_all["overall_risk"]=="LOW"]
            low_names = [f"{r['roll_number']} — {r['name']}"
                         for _,r in df_l.iterrows()]
            st.success("✅ " + "  |  ".join(low_names[:10]) +
                       (f"  + {len(low_names)-10} more" if len(low_names)>10 else ""))

# ═══════════════════════════════════════════════════════
# TAB 4 — DOWNLOAD REPORT
# ═══════════════════════════════════════════════════════
with tab4:
    st.subheader("📄 Download ESE Prediction Report")
    df_dl = st.session_state.get("ese_results", get_ese(class_sec, semester))

    if df_dl is None or (hasattr(df_dl,"empty") and df_dl.empty):
        st.info("No predictions yet. Enter data in Tab 1 first.")
    else:
        total  = len(df_dl)
        high_c = int((df_dl["overall_risk"]=="HIGH").sum())  if "overall_risk" in df_dl.columns else 0
        pass_c = int((df_dl["overall_pass"]=="PASS").sum())  if "overall_pass" in df_dl.columns else 0

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total Students",  total)
        c2.metric("Predicted PASS",  pass_c)
        c3.metric("🔴 HIGH Risk",    high_c)
        c4.metric("Pass Rate",       f"{pass_c/total*100:.1f}%")

        st.markdown("---")
        col_p, col_e = st.columns(2)

        with col_p:
            if st.button("📄 Generate PDF ESE Prediction Report",
                         use_container_width=True):
                with st.spinner("Generating report..."):
                    pdf_buf = generate_ese_pdf(df_dl, class_sec, semester, acad_year)
                st.download_button(
                    "📥 Download PDF Report",
                    pdf_buf,
                    f"GreenEDM_ESE_Prediction_{class_sec.replace(' ','_')}"
                    f"_{semester.replace(' ','_')}.pdf",
                    "application/pdf",
                    use_container_width=True
                )
        with col_e:
            show_cols = [c for c in [
                "roll_number","name","avg_attendance",
                "pred_ese_tamil","pred_ese_english","pred_ese_dotnet",
                "pred_ese_embedded","pred_ese_lab","overall_pct",
                "overall_pass","overall_risk",
                "hrs_tamil","hrs_english","hrs_dotnet","hrs_embedded","hrs_lab"
            ] if c in df_dl.columns]
            xl_buf = io.BytesIO()
            df_dl[show_cols].to_excel(xl_buf, index=False,
                                       sheet_name="ESE Predictions")
            xl_buf.seek(0)
            st.download_button(
                "📥 Download Excel Results",
                xl_buf.getvalue(),
                f"GreenEDM_ESE_{class_sec.replace(' ','_')}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
