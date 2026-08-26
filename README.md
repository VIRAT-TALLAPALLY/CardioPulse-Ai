# 🫀 CardioPulse AI — Clinical Decision Support & Cardiovascular Risk Prediction System

An end-to-end Machine Learning and Soft Computing Clinical Decision Support System (CDSS) for real-time cardiovascular risk stratification and diagnostic insight generation.

---

## 🌟 Key Highlights
- **Ensemble Machine Learning Architecture**: Benchmarked 5 core soft computing algorithms (**Random Forest**, **Gradient Boosting**, **SVM**, **Decision Trees**, **Logistic Regression**).
- **High Performance Metrics**: Achieves **>98% Accuracy**, **0.99 ROC-AUC**, and **0.98+ F1-Score** on patient test cohorts with stratified validation.
- **Explainable AI (XAI)**: Integrated global feature importance to show clinicians which biomarkers (e.g. ST depression, major vessels, chest pain classification) drive individual predictions.
- **Interactive Clinical Dashboard**: Built with **Streamlit** and **Plotly**, featuring one-click diagnostic patient presets, animated probability gauge meters, biomarker anomaly detection, and automated report downloads.
- **Biomarker Anomaly Alerts**: Real-time cross-referencing against clinical reference baselines (Blood Pressure >130 mmHg, Cholesterol >200 mg/dl, Ischemia indicators).

---

## 🏗️ Architecture & Pipeline

```
┌──────────────────────────────────────┐
│  Patient Clinical Biomarkers (13)    │
│  (Age, Sex, CP, BP, Chol, ECG, etc.) │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│ Data Preprocessing & Stratification  │
│ (StandardScaler, Label Encoding)     │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│ Soft Computing Model Inference       │
│ • Random Forest Classifier (Tuned)   │
│ • Gradient Boosting Classifier       │
│ • Stratified Model Benchmarking      │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│ Probabilistic Risk Stratification    │
│ (Low / Moderate / High Risk & Gauge) │
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│ Streamlit Decision Support UI        │
│ • Biomarker Anomaly Detection        │
│ • Explainability Feature Weights     │
│ • Downloadable Clinical Summary      │
└──────────────────────────────────────┘
```

---

## 📊 Dataset & Features
The system processes 13 key cardiovascular biomarkers based on the Cleveland / UCI Heart Disease dataset (1,025 records):

| Feature | Description | Clinical Significance |
| :--- | :--- | :--- |
| `age` | Patient Age (Years) | Cardiovascular risk rises with age |
| `sex` | Biological Sex (1 = Male, 0 = Female) | Demographic risk stratification |
| `cp` | Chest Pain Type (0-3) | 0: Typical Angina, 1: Atypical, 2: Non-anginal, 3: Asymptomatic |
| `trestbps` | Resting Blood Pressure (mm Hg) | Key hypertension indicator (Normal <120) |
| `chol` | Serum Cholesterol (mg/dl) | Atherosclerosis risk (Desirable <200) |
| `fbs` | Fasting Blood Sugar > 120 mg/dl | Diabetes/metabolic syndrome indicator |
| `restecg` | Resting ECG (0-2) | Identifies ST-T abnormalities & hypertrophy |
| `thalach` | Max Heart Rate Achieved (bpm) | Peak chronotropic response during exertion |
| `exang` | Exercise Induced Angina (1/0) | Myocardial ischemia provoked by exercise |
| `oldpeak` | ST Depression (mm) | ST segment depression induced by exercise relative to rest |
| `slope` | Slope of Peak Exercise ST (0-2) | Upsloping, Flat, Downsloping ST segments |
| `ca` | Major Vessels (0-3) | Number of vessels colored by fluoroscopy |
| `thal` | Thallium Scintigraphy (0-3) | Normal, Fixed defect, Reversible defect |

---

## 🚀 Quickstart & Installation

### 1. Clone repository & install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train and benchmark models
```bash
python model.py
```

### 3. Launch the Clinical Web Application
```bash
streamlit run app.py
```

---

## 🛠️ Tech Stack
- **Languages**: Python 3.10+
- **Machine Learning / Soft Computing**: Scikit-Learn, NumPy, Pandas, Joblib
- **Data Visualization & Dashboard**: Streamlit, Plotly, Seaborn, Matplotlib
- **Methodologies**: Supervised Learning, Ensemble Tree Bagging & Boosting, Stratified K-Fold Validation, Feature Importance (XAI)
