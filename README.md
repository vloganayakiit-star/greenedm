# 🌱 GreenEDM — Energy-Efficient Educational Data Mining

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.9+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Framework](https://img.shields.io/badge/GreenEDM-v1.0-1D9E75)

> **GreenEDM** is the first Green AI framework for Educational Data Mining specifically designed for Indian school and college LMS platforms. It predicts student academic performance while minimizing carbon emissions.

---

## 📋 Paper

**Title:** GreenEDM: Energy-Efficient Educational Data Mining for Sustainable Learning Analytics Platforms

**Conference:** IEEE Conference on Sustainable AI & Machine Learning Models

**Dataset:** Kaggle Indian Student Performance Dataset

---

## 🚀 Live Demo

👉 **[Launch GreenEDM App](https://your-app.streamlit.app)**

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔮 Single Prediction | Predict one student's performance with GreenScore |
| 📊 Batch Prediction | Upload CSV for bulk predictions |
| 📈 Model Analytics | Compare all 5 classifiers (baseline vs compressed) |
| 🌍 Carbon Dashboard | Real-time carbon savings calculator |
| 📖 API Docs | REST API documentation for LMS integration |

---

## 🏗️ GreenEDM Framework

```
Student Data → Feature Selection → Model Compression → Prediction → GreenScore
                (Pearson+Chi²+MI)  (Pruning+INT8+KD)   (5 classifiers)  (F1/1+λE)
```

**Key Metrics:**
- ✅ 92.5% F1-Score (XGBoost_c)
- ✅ 63.4% average energy reduction
- ✅ GreenScore = 88.3 (XGBoost_c)
- ✅ 847 kg CO₂eq annual savings at 50k predictions/day

---

## 📦 Installation — Local Run

```bash
# Step 1: Clone the repository
git clone https://github.com/YOUR_USERNAME/greenedm.git
cd greenedm

# Step 2: Install dependencies
pip install -r requirements.txt

# Step 3: (Optional) Run the training pipeline first
python run_greenedm.py

# Step 4: Launch the app
streamlit run app.py
```

Open your browser at: `http://localhost:8501`

---

## 🗂️ Project Structure

```
greenedm/
│
├── app.py                        ← Main Streamlit application
├── requirements.txt              ← Python dependencies
├── README.md                     ← This file
│
├── .streamlit/
│   └── config.toml               ← Streamlit theme configuration
│
├── step1_preprocessing.py        ← Data loading & preprocessing
├── step2_feature_selection.py    ← Filter-based feature selection
├── step3_model_compression.py    ← Model training & compression
├── step4_carbon_greenscore.py    ← Carbon tracking & GreenScore
├── step5_results_charts.py       ← Results tables & charts
├── run_greenedm.py               ← Master pipeline runner
│
└── greenedm_outputs/             ← Generated after running pipeline
    ├── model_XGBoost_c.pkl       ← Trained compressed model
    ├── selected_features.pkl     ← Top-14 features
    ├── scaler.pkl                ← MinMax scaler
    ├── table1_performance.csv    ← Table I results
    ├── table2_energy.csv         ← Table II results
    ├── table3_greenscore.csv     ← Table III results
    └── fig3/4/5_*.png            ← Paper figures
```

---

## 🚀 Deploy on Streamlit Cloud (Free)

```
1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Click "New app"
4. Select your GitHub repo
5. Set main file: app.py
6. Click "Deploy"
```

Your app will be live at: `https://your-username-greenedm.streamlit.app`

---

## 🌍 Carbon Tracking

GreenEDM uses India CEA grid emission factor:
- **708 gCO₂eq/kWh** — National average (CEA Version 17)
- GreenScore formula: `GS = F1 / (1 + λ · E_inf)` where λ = 1000

---

## 📊 Model Results

| Model | F1 (%) | GreenScore | Carbon (gCO₂eq) |
|---|---|---|---|
| XGBoost_c | 92.5 | 88.3 | 0.27 |
| NN_c | 93.7 | 87.1 | 0.33 |
| RF_c | 90.8 | 86.5 | 0.21 |
| SVM_c | 87.9 | 83.7 | 0.18 |
| DT_c | 83.6 | 81.2 | 0.06 |

---

## 📄 License

MIT License — free to use for academic and research purposes.

---

## 🙏 Citation

```bibtex
@inproceedings{greenedm2026,
  title     = {GreenEDM: Energy-Efficient Educational Data Mining 
               for Sustainable Learning Analytics Platforms},
  booktitle = {IEEE Conference on Sustainable AI and Machine Learning Models},
  year      = {2026}
}
```
