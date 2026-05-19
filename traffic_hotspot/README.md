# 🚦 Traffic Accident Severity Prediction
## GTU Mini Project | Data Science | 2025-26

---

## 📁 Project Structure

```
traffic_hotspot/
├── data/
│   └── RTA_Dataset.csv          ← Your dataset goes here
├── src/
│   ├── step1_eda.py             ← Exploratory Data Analysis
│   ├── step2_preprocess.py      ← Data Cleaning & Feature Engineering
│   ├── step3_train.py           ← Model Training & Evaluation
│   └── step4_shap.py            ← SHAP Explainability
├── app/
│   └── dashboard.py             ← Streamlit Web Dashboard
├── outputs/                     ← All charts, models saved here
└── requirements.txt
```

---

## 🚀 Step-by-Step Instructions (Windsurf)

### STEP 0: Setup
```bash
# Open Windsurf terminal and run:
pip install -r requirements.txt
```

### STEP 1: Run EDA
```bash
python src/step1_eda.py
```
**What you get:**
- Prints dataset shape, columns, missing values
- Saves: `outputs/eda_overview.png`
- Saves: `outputs/eda_severity_factors.png`

---

### STEP 2: Preprocess Data
```bash
python src/step2_preprocess.py
```
**What you get:**
- Cleans missing values, encodes categories
- Saves: `outputs/processed_data.csv`
- Saves: `outputs/label_encoders.pkl`

---

### STEP 3: Train Models
```bash
python src/step3_train.py
```
**What you get:**
- Trains 4 models: Logistic Regression, Decision Tree, Random Forest, XGBoost
- Prints accuracy & F1 score for each
- Saves: `outputs/best_model.pkl`
- Saves: `outputs/model_comparison.png`
- Saves: `outputs/confusion_matrix.png`

---

### STEP 4: SHAP Analysis
```bash
python src/step4_shap.py
```
**What you get:**
- SHAP feature importance charts
- Saves: `outputs/shap_bar.png`
- Saves: `outputs/shap_beeswarm.png`

---

### STEP 5: Launch Dashboard
```bash
streamlit run app/dashboard.py
```
**What you get:**
- Opens browser at http://localhost:8501
- 4 pages: Home, Data Analysis, Predict Severity, Model Performance

---

## 🎯 Target Variable
| Label | Meaning | Count |
|-------|---------|-------|
| Slight Injury  | Minor accident | 10,415 |
| Serious Injury | Requires hospitalization | 1,743 |
| Fatal Injury   | Death | 158 |

---

## 📊 Models Used
1. Logistic Regression (Baseline)
2. Decision Tree
3. Random Forest
4. XGBoost ← Usually Best
