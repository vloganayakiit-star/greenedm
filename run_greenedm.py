# =============================================================================
# GreenEDM — Master Runner
# File: run_greenedm.py
# Description: Run the complete GreenEDM pipeline in one script.
#              Executes all 5 steps sequentially.
# Usage: python run_greenedm.py
# =============================================================================

import os
import sys
import time

print("""
╔══════════════════════════════════════════════════════════════╗
║         GreenEDM: Complete Implementation Pipeline           ║
║  Energy-Efficient Educational Data Mining for Indian LMS     ║
╚══════════════════════════════════════════════════════════════╝

Steps:
  Step 1 — Data Loading & Preprocessing
  Step 2 — Filter-Based Feature Selection
  Step 3 — Model Training & Compression
  Step 4 — Carbon Tracking & GreenScore
  Step 5 — Results Tables & Charts

Output folder: greenedm_outputs/
""")

# ── PRE-CHECK ──────────────────────────────────────────────────────────────
DATASET_FILE = "student_performance.csv"   # ← UPDATE THIS IF NEEDED

if not os.path.exists(DATASET_FILE):
    print(f"ERROR: Dataset file '{DATASET_FILE}' not found!")
    print("""
How to get the dataset:
  1. Go to: https://www.kaggle.com/datasets/
     Search: 'Indian Student Performance'
  2. Download the CSV file
  3. Rename it to: student_performance.csv
  4. Place it in the SAME folder as this script
  5. Run: python run_greenedm.py
""")
    sys.exit(1)

os.makedirs("greenedm_outputs", exist_ok=True)

# ── RUN ALL STEPS ─────────────────────────────────────────────────────────
steps = [
    ("Step 1 — Preprocessing",       "step1_preprocessing"),
    ("Step 2 — Feature Selection",    "step2_feature_selection"),
    ("Step 3 — Model Compression",    "step3_model_compression"),
    ("Step 4 — Carbon & GreenScore",  "step4_carbon_greenscore"),
    ("Step 5 — Results & Charts",     "step5_results_charts"),
]

total_start = time.time()

for step_name, module_name in steps:
    print(f"\n{'='*64}")
    print(f"  RUNNING: {step_name}")
    print(f"{'='*64}")

    step_start = time.time()
    try:
        import importlib
        mod = importlib.import_module(module_name)
        # Re-run __main__ block by executing the file directly
        exec(open(f"{module_name}.py", encoding='utf-8').read())
        elapsed = time.time() - step_start
        print(f"\n  ✓ {step_name} completed in {elapsed:.1f}s")
    except SystemExit:
        pass
    except Exception as e:
        print(f"\n  ✗ ERROR in {step_name}: {e}")
        print(f"    Run '{module_name}.py' individually to debug.")
        import traceback
        traceback.print_exc()

total_elapsed = time.time() - total_start

print(f"""
╔══════════════════════════════════════════════════════════════╗
║            GreenEDM Pipeline Complete!                       ║
╠══════════════════════════════════════════════════════════════╣
║  Total runtime: {total_elapsed/60:.1f} minutes                              
║                                                              ║
║  Output files in: greenedm_outputs/                         ║
║                                                              ║
║  Tables:                                                     ║
║    table1_performance.csv   (Table I)                        ║
║    table2_energy.csv        (Table II)                       ║
║    table3_greenscore.csv    (Table III)                      ║
║                                                              ║
║  Figures:                                                    ║
║    fig3_accuracy_energy.png (Figure 3)                       ║
║    fig4_greenscore.png      (Figure 4)                       ║
║    fig5_carbon.png          (Figure 5)                       ║
║    fig_feature_ranking.png  (Section 5.1)                    ║
║    fig_feature_importance.png (Section 5.1)                  ║
║                                                              ║
║  Copy these values into your paper Tables I, II, III.       ║
╚══════════════════════════════════════════════════════════════╝
""")
