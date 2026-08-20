# =============================================================================
# GreenEDM — Step 1: Data Loading & Preprocessing
# File: step1_preprocessing.py
# Description: Load Kaggle Indian Student Performance Dataset,
#              preprocess features, encode variables, apply SMOTE balancing.
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# STEP 1A: LOAD DATASET
# =============================================================================
# Place your downloaded Kaggle CSV file in the same folder as this script.
# Common Kaggle Indian Student Performance dataset filenames:
#   - student_performance.csv
#   - indian_student.csv
#   - Student_Performance.csv
# Update the filename below to match your downloaded file.

def load_dataset(filepath="student_performance.csv"):
    """
    Load the Kaggle Indian Student Performance Dataset.
    If the dataset has multiple sheets or sub-files, merge them here.
    """
    print("=" * 60)
    print("STEP 1A: Loading Dataset")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully.")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\nColumn names:\n{list(df.columns)}")
    print(f"\nFirst 3 rows:\n{df.head(3)}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    return df


# =============================================================================
# STEP 1B: FEATURE ENGINEERING — INDIA-SPECIFIC
# =============================================================================
def engineer_features(df):
    """
    Map raw column names to GreenEDM feature names.
    Adjust the column_map below to match YOUR dataset's actual column names.
    This mapping covers the most common Kaggle Indian student datasets.
    """
    print("\n" + "=" * 60)
    print("STEP 1B: Feature Engineering")
    print("=" * 60)

    # ── ADJUST THIS MAPPING TO MATCH YOUR DATASET COLUMNS ──────────────────
    # Left  = GreenEDM feature name
    # Right = your dataset's actual column name
    column_map = {
        # Academic performance
        "G1"                   : "first_term_marks",      # or "G1", "unit_test_1"
        "G2"                   : "second_term_marks",     # or "G2", "unit_test_2"
        "attendance_pct"       : "attendance_percentage", # or "attendance"
        "past_failures"        : "no_of_failures",        # or "failures"
        "study_time"           : "study_hours_per_week",  # or "studytime"
        # Socioeconomic
        "income_bracket"       : "family_income",         # or "income"
        "parent_occupation"    : "father_job",            # or "Fjob"
        "mother_edu"           : "mother_education",      # or "Medu"
        "father_edu"           : "father_education",      # or "Fedu"
        # Context
        "medium_instruction"   : "medium_of_instruction", # or "medium"
        "distance_km"          : "distance_from_school",  # or "traveltime"
        "internet_access"      : "internet",              # or "internet"
        "free_time"            : "free_time_after_school",# or "freetime"
        "health_status"        : "health",                # or "health"
        # Target
        "final_grade"          : "final_marks",           # or "G3", "final_grade"
    }

    # Rename columns that exist in the dataset
    rename_dict = {}
    for new_name, old_name in column_map.items():
        if old_name in df.columns:
            rename_dict[old_name] = new_name
        elif new_name in df.columns:
            pass  # Already named correctly
    df = df.rename(columns=rename_dict)
    print(f"Columns after mapping: {list(df.columns)}")
    return df


# =============================================================================
# STEP 1C: CREATE BINARY TARGET VARIABLE
# =============================================================================
def create_target(df):
    """
    Create binary pass/fail target variable.
    - School level  (Class 10/12): threshold = 40%
    - College level (B.Tech etc.): threshold = 50%
    Adjust threshold based on your dataset's grading scale.
    """
    print("\n" + "=" * 60)
    print("STEP 1C: Creating Binary Target Variable")
    print("=" * 60)

    # Detect grading scale: 0-100 or 0-20
    if "final_grade" in df.columns:
        max_val = df["final_grade"].max()
        threshold = 40 if max_val > 20 else 8   # 40% for 0-100, 8/20 for 0-20
        df["pass_fail"] = (df["final_grade"] >= threshold).astype(int)
        df = df.drop(columns=["final_grade"])
    elif "G3" in df.columns:
        df["pass_fail"] = (df["G3"] >= 10).astype(int)
        df = df.drop(columns=["G3"])
    else:
        # Fallback: use the last numeric column as target
        target_col = df.select_dtypes(include=[np.number]).columns[-1]
        threshold  = df[target_col].quantile(0.40)
        df["pass_fail"] = (df[target_col] >= threshold).astype(int)
        df = df.drop(columns=[target_col])
        print(f"  Auto-detected target column: {target_col}")

    counts = df["pass_fail"].value_counts()
    print(f"  Pass (1): {counts.get(1, 0)} ({counts.get(1,0)/len(df)*100:.1f}%)")
    print(f"  Fail (0): {counts.get(0, 0)} ({counts.get(0,0)/len(df)*100:.1f}%)")
    return df


# =============================================================================
# STEP 1D: HANDLE MISSING VALUES
# =============================================================================
def handle_missing(df):
    print("\n" + "=" * 60)
    print("STEP 1D: Handling Missing Values")
    print("=" * 60)

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == object:
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"  {col}: filled with mode ({df[col].mode()[0]})")
            else:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"  {col}: filled with median ({df[col].median():.2f})")

    print(f"  Missing values remaining: {df.isnull().sum().sum()}")
    return df


# =============================================================================
# STEP 1E: ENCODE CATEGORICAL VARIABLES
# =============================================================================
def encode_features(df):
    print("\n" + "=" * 60)
    print("STEP 1E: Encoding Categorical Variables")
    print("=" * 60)

    # Ordinal columns — encode with integer ranks
    ordinal_cols = {
        "mother_edu"     : {"primary": 0, "secondary": 1, "higher_secondary": 2, "graduate": 3, "postgraduate": 4},
        "father_edu"     : {"primary": 0, "secondary": 1, "higher_secondary": 2, "graduate": 3, "postgraduate": 4},
        "income_bracket" : {"below_10k": 0, "10k_25k": 1, "25k_50k": 2, "50k_1L": 3, "above_1L": 4},
        "health_status"  : {"very_bad": 1, "bad": 2, "average": 3, "good": 4, "very_good": 5},
        "study_time"     : {"<2 hours": 1, "2-5 hours": 2, "5-10 hours": 3, ">10 hours": 4},
    }

    for col, mapping in ordinal_cols.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(df[col].astype(str).str.extract(r'(\d+)')[0].astype(float))
            print(f"  {col}: ordinal encoded")

    # Binary columns — map yes/no → 1/0
    binary_cols = ["internet_access", "paid_classes", "activities",
                   "nursery", "romantic", "school_support", "family_support"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0, "Yes": 1, "No": 0,
                                   "English": 1, "Vernacular": 0}).fillna(df[col])
            print(f"  {col}: binary encoded")

    # Nominal columns — one-hot encode
    nominal_cols = ["parent_occupation", "mother_job", "father_job",
                    "guardian", "school", "address", "family_size",
                    "parent_status", "reason", "medium_instruction"]
    nom_present  = [c for c in nominal_cols if c in df.columns]
    if nom_present:
        df = pd.get_dummies(df, columns=nom_present, drop_first=True)
        print(f"  One-hot encoded: {nom_present}")

    # Any remaining object columns — label encode
    for col in df.select_dtypes(include=["object"]).columns:
        if col != "pass_fail":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            print(f"  {col}: label encoded (fallback)")

    print(f"\n  Final feature count after encoding: {df.shape[1]-1}")
    return df


# =============================================================================
# STEP 1F: NORMALIZE CONTINUOUS FEATURES
# =============================================================================
def normalize_features(df):
    print("\n" + "=" * 60)
    print("STEP 1F: Min-Max Normalization")
    print("=" * 60)

    target = df["pass_fail"].copy()
    features = df.drop(columns=["pass_fail"])

    scaler  = MinMaxScaler()
    X_scaled = scaler.fit_transform(features)
    X_df    = pd.DataFrame(X_scaled, columns=features.columns)
    X_df["pass_fail"] = target.values

    print(f"  All {features.shape[1]} features normalized to [0, 1]")
    return X_df, scaler


# =============================================================================
# STEP 1G: SMOTE BALANCING + TRAIN/TEST SPLIT
# =============================================================================
def split_and_balance(df, test_size=0.2, random_state=42):
    print("\n" + "=" * 60)
    print("STEP 1G: SMOTE Balancing + Train/Test Split")
    print("=" * 60)

    X = df.drop(columns=["pass_fail"]).values
    y = df["pass_fail"].values

    # Train/test split first (SMOTE only on training set)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"  Before SMOTE — Train: {len(y_train)}, Test: {len(y_test)}")
    print(f"  Train class dist: Pass={sum(y_train==1)}, Fail={sum(y_train==0)}")

    # Apply SMOTE to training set only
    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    print(f"  After SMOTE  — Train: {len(y_train_bal)}")
    print(f"  Train class dist: Pass={sum(y_train_bal==1)}, Fail={sum(y_train_bal==0)}")

    return X_train_bal, X_test, y_train_bal, y_test, df.drop(columns=["pass_fail"]).columns.tolist()


# =============================================================================
# MAIN — Run preprocessing pipeline
# =============================================================================
if __name__ == "__main__":
    import os, pickle

    # ── UPDATE THIS PATH TO YOUR DOWNLOADED CSV ──────────────────────────────
    dataset_path = "student_performance.csv"

    if not os.path.exists(dataset_path):
        print(f"\nERROR: Dataset file '{dataset_path}' not found.")
        print("Please:")
        print("  1. Download the dataset from Kaggle")
        print("  2. Place the CSV file in the same folder as this script")
        print("  3. Update dataset_path variable above with the correct filename")
        exit(1)

    df = load_dataset(dataset_path)
    df = engineer_features(df)
    df = create_target(df)
    df = handle_missing(df)
    df = encode_features(df)
    df, scaler = normalize_features(df)
    X_train, X_test, y_train, y_test, feature_names = split_and_balance(df)

    # Save preprocessed data for next steps
    os.makedirs("greenedm_outputs", exist_ok=True)
    np.save("greenedm_outputs/X_train.npy", X_train)
    np.save("greenedm_outputs/X_test.npy",  X_test)
    np.save("greenedm_outputs/y_train.npy", y_train)
    np.save("greenedm_outputs/y_test.npy",  y_test)
    with open("greenedm_outputs/feature_names.pkl", "wb") as f:
        pickle.dump(feature_names, f)
    with open("greenedm_outputs/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("\n" + "=" * 60)
    print("STEP 1 COMPLETE — Preprocessed data saved to greenedm_outputs/")
    print(f"  X_train shape : {X_train.shape}")
    print(f"  X_test  shape : {X_test.shape}")
    print(f"  Features      : {len(feature_names)}")
    print("=" * 60)
    print("Next: Run step2_feature_selection.py")
