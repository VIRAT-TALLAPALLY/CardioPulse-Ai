import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
from model import (
    predict_heart_disease,
    get_model_and_metadata,
    load_dataset,
    FEATURE_NAMES,
    FEATURE_LABELS
)

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="CardioPulse AI | Clinical Decision Support System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Main card container */
    .metric-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.01));
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        padding: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        margin-bottom: 16px;
    }
    
    .badge-critical {
        background: linear-gradient(135deg, #e63946, #d90429);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.5px;
        display: inline-block;
    }
    
    .badge-elevated {
        background: linear-gradient(135deg, #f4a261, #e76f51);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.5px;
        display: inline-block;
    }
    
    .badge-optimal {
        background: linear-gradient(135deg, #2a9d8f, #21867a);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.5px;
        display: inline-block;
    }
    
    .hero-title {
        font-weight: 800;
        background: linear-gradient(90deg, #ff4d6d, #ff758f, #e63946);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        color: #f1faee;
        border-left: 4px solid #e63946;
        padding-left: 10px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(230, 57, 70, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# Load dataset and model metadata safely
try:
    df_raw = load_dataset()
    best_model, scaler, metadata = get_model_and_metadata()
except Exception as e:
    st.error(f"Error loading system assets: {e}")
    st.stop()


# ---------------- SIDEBAR NAVIGATION ----------------
st.sidebar.markdown("""
<div style='text-align: center; padding: 10px 0;'>
    <h2 style='margin:0; font-weight:800; color:#ff4d6d;'>❤️ CardioPulse AI</h2>
    <span style='font-size:12px; opacity:0.8; letter-spacing:1px;'>CLINICAL DECISION SUPPORT</span>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

nav_selection = st.sidebar.radio(
    "Navigation",
    [
        "🩺 Clinical Risk Assessment",
        "📊 Model Analytics & Explainability",
        "📈 Dataset Explorer & Insights",
        "ℹ️ System Architecture & Docs"
    ],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**System Telemetry**
- **Active ML Model:** `{metadata.get('best_model_name', 'Random Forest')}`
- **Training Samples:** `{metadata.get('total_samples', 1025)} records`
- **Model Accuracy:** `{metadata['results'][metadata.get('best_model_name', 'Random Forest')]['accuracy']}%`
- **ROC-AUC Score:** `{metadata['results'][metadata.get('best_model_name', 'Random Forest')]['roc_auc']}`
""")

st.sidebar.info("💡 **Disclaimer:** For clinical research and academic evaluation purposes only.")


# ==============================================================================
# PAGE 1: CLINICAL RISK ASSESSMENT (PREDICTOR)
# ==============================================================================
if nav_selection == "🩺 Clinical Risk Assessment":
    st.markdown("<h1 class='hero-title'>🩺 Cardiovascular Risk Predictor</h1>", unsafe_allow_html=True)
    st.markdown("Enter patient biomarkers below or load diagnostic presets for instant multi-factor risk scoring.")

    # Diagnostic Presets
    st.markdown("<div class='section-header'>⚡ Quick Diagnostic Presets</div>", unsafe_allow_html=True)
    p_col1, p_col2, p_col3 = st.columns(3)
    
    # Preset states
    if "patient_params" not in st.session_state:
        st.session_state.patient_params = {
            "age": 55, "sex": "Male", "cp": "Atypical Angina (1)",
            "trestbps": 130, "chol": 240, "fbs": "No (<= 120 mg/dl)",
            "restecg": "Normal (0)", "thalach": 150, "exang": "No",
            "oldpeak": 1.2, "slope": "Flat (1)", "ca": 1,
            "thal": "Normal (2)"
        }

    if p_col1.button("🟢 Load Low-Risk / Healthy Profile", use_container_width=True):
        st.session_state.patient_params = {
            "age": 38, "sex": "Female", "cp": "Typical Angina (0)",
            "trestbps": 115, "chol": 180, "fbs": "No (<= 120 mg/dl)",
            "restecg": "Normal (0)", "thalach": 175, "exang": "No",
            "oldpeak": 0.0, "slope": "Upsloping (2)", "ca": 0,
            "thal": "Normal (2)"
        }
        st.rerun()

    if p_col2.button("🟡 Load Borderline Risk Profile", use_container_width=True):
        st.session_state.patient_params = {
            "age": 54, "sex": "Male", "cp": "Non-anginal Pain (2)",
            "trestbps": 135, "chol": 235, "fbs": "No (<= 120 mg/dl)",
            "restecg": "ST-T Wave Abnormality (1)", "thalach": 140, "exang": "No",
            "oldpeak": 1.4, "slope": "Flat (1)", "ca": 1,
            "thal": "Normal (2)"
        }
        st.rerun()

    if p_col3.button("🔴 Load High-Risk Critical Profile", use_container_width=True):
        st.session_state.patient_params = {
            "age": 63, "sex": "Male", "cp": "Asymptomatic (3)",
            "trestbps": 160, "chol": 285, "fbs": "Yes (> 120 mg/dl)",
            "restecg": "Left Ventricular Hypertrophy (2)", "thalach": 105, "exang": "Yes",
            "oldpeak": 3.2, "slope": "Downsloping (0)", "ca": 3,
            "thal": "Reversible Defect (3)"
        }
        st.rerun()

    st.markdown("<div class='section-header'>📋 Patient Biomarker Inputs</div>", unsafe_allow_html=True)
    
    curr = st.session_state.patient_params

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("##### 👤 Demographics & Vitals")
        input_age = st.number_input("Age (Years)", min_value=18, max_value=100, value=int(curr["age"]), help="Patient age in years")
        input_sex = st.selectbox("Biological Sex", ["Male", "Female"], index=0 if curr["sex"] == "Male" else 1)
        input_trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=int(curr["trestbps"]), help="Resting BP on admission (normal < 120)")
        input_fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No (<= 120 mg/dl)", "Yes (> 120 mg/dl)"], index=0 if "No" in curr["fbs"] else 1)

    with col_b:
        st.markdown("##### 🫀 Symptoms & Stress Metrics")
        cp_options = ["Typical Angina (0)", "Atypical Angina (1)", "Non-anginal Pain (2)", "Asymptomatic (3)"]
        cp_idx = [i for i, opt in enumerate(cp_options) if opt.startswith(curr["cp"][:3])]
        input_cp = st.selectbox("Chest Pain Classification", cp_options, index=cp_idx[0] if cp_idx else 1, help="Type of chest discomfort experienced")
        
        input_exang = st.selectbox("Exercise-Induced Angina", ["No", "Yes"], index=0 if curr["exang"] == "No" else 1, help="Angina provoked by physical exertion")
        input_thalach = st.number_input("Max Heart Rate Achieved (bpm)", min_value=60, max_value=220, value=int(curr["thalach"]), help="Peak heart rate during stress exercise")
        input_oldpeak = st.number_input("ST Depression (Oldpeak in mm)", min_value=0.0, max_value=7.0, step=0.1, value=float(curr["oldpeak"]), help="ST depression induced by exercise relative to rest")

    with col_c:
        st.markdown("##### 🔬 Advanced Diagnostics")
        input_chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=int(curr["chol"]), help="Serum cholesterol level (desirable < 200)")
        
        restecg_options = ["Normal (0)", "ST-T Wave Abnormality (1)", "Left Ventricular Hypertrophy (2)"]
        restecg_idx = [i for i, opt in enumerate(restecg_options) if opt.startswith(curr["restecg"][:3])]
        input_restecg = st.selectbox("Resting Electrocardiogram (ECG)", restecg_options, index=restecg_idx[0] if restecg_idx else 0)
        
        slope_options = ["Downsloping (0)", "Flat (1)", "Upsloping (2)"]
        slope_idx = [i for i, opt in enumerate(slope_options) if opt.startswith(curr["slope"][:4])]
        input_slope = st.selectbox("Peak Exercise ST Segment Slope", slope_options, index=slope_idx[0] if slope_idx else 1)
        
        input_ca = st.slider("Major Vessels Colored by Fluoroscopy (0-3)", min_value=0, max_value=3, value=int(curr["ca"]), help="Number of major coronary blood vessels visualized")
        
        thal_options = ["Null / Unknown (0)", "Fixed Defect (1)", "Normal (2)", "Reversible Defect (3)"]
        thal_idx = [i for i, opt in enumerate(thal_options) if opt.startswith(curr["thal"][:3])]
        input_thal = st.selectbox("Thallium Stress Scintigraphy", thal_options, index=thal_idx[0] if thal_idx else 2)

    # Convert to numerical array
    sex_num = 1 if input_sex == "Male" else 0
    cp_num = int(input_cp.split("(")[-1].replace(")", ""))
    fbs_num = 1 if "Yes" in input_fbs else 0
    restecg_num = int(input_restecg.split("(")[-1].replace(")", ""))
    exang_num = 1 if input_exang == "Yes" else 0
    slope_num = int(input_slope.split("(")[-1].replace(")", ""))
    ca_num = int(input_ca)
    thal_num = int(input_thal.split("(")[-1].replace(")", ""))

    feature_vector = [
        input_age, sex_num, cp_num, input_trestbps, input_chol, fbs_num,
        restecg_num, input_thalach, exang_num, input_oldpeak, slope_num, ca_num, thal_num
    ]

    st.write("")
    analyze_btn = st.button("🚀 Run Comprehensive Diagnostic Analysis", use_container_width=True, type="primary")

    if analyze_btn:
        with st.spinner("Executing soft computing ensemble inference and biomarker analysis..."):
            time.sleep(0.4)
            result = predict_heart_disease(feature_vector)

        st.markdown("---")
        st.markdown("<div class='section-header'>📊 Diagnostic Evaluation Results</div>", unsafe_allow_html=True)

        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            # Gauge Chart for Risk Probability
            prob = result["probability"]
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': f"<b>Cardiovascular Disease Probability</b><br><span style='font-size:14px; color:gray;'>Model: {result['model_used']}</span>", 'font': {'size': 20}},
                number={'suffix': "%", 'font': {'size': 36, 'color': result['risk_color']}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': result['risk_color'], 'thickness': 0.3},
                    'bgcolor': "rgba(255,255,255,0.05)",
                    'borderwidth': 2,
                    'bordercolor': "rgba(255,255,255,0.2)",
                    'steps': [
                        {'range': [0, 35], 'color': "rgba(42, 157, 143, 0.3)"},
                        {'range': [35, 65], 'color': "rgba(244, 162, 97, 0.3)"},
                        {'range': [65, 100], 'color': "rgba(230, 57, 70, 0.3)"}
                    ],
                    'threshold': {
                        'line': {'color': "#ffffff", 'width': 4},
                        'thickness': 0.75,
                        'value': prob
                    }
                }
            ))
            gauge_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "white"},
                height=320,
                margin=dict(l=20, r=20, t=50, b=20)
            )
            st.plotly_chart(gauge_fig, use_container_width=True)

        with res_col2:
            st.markdown(f"""
            <div class='metric-card' style='border-left: 5px solid {result["risk_color"]};'>
                <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>
                    <h3 style='margin:0; color:{result["risk_color"]};'>{result["risk_level"]}</h3>
                    <span class='badge-{result["badge"].lower()}'>{result["badge"]}</span>
                </div>
                <p style='font-size: 15px; line-height: 1.5; color: #e2e8f0; margin-bottom: 12px;'>
                    {result["recommendation"]}
                </p>
                <div style='font-size: 13px; color: #94a3b8; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 10px;'>
                    Confidence Level: <b>{max(prob, 100-prob):.1f}%</b> | Healthy Probability: <b>{result['healthy_probability']}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if result["alerts"]:
                st.markdown("##### ⚠️ Biomarker Anomaly Alerts")
                for alert in result["alerts"]:
                    st.warning(alert)
            else:
                st.success("✅ All primary biomarkers are within safe clinical thresholds.")

        # Comparative Biomarker Radar / Bar Chart
        st.markdown("##### 🧬 Patient Biomarkers vs Clinical Benchmarks")
        
        # Benchmark comparison
        bio_labels = ["Resting BP", "Cholesterol", "Max Heart Rate", "ST Depression", "Major Vessels"]
        patient_vals = [input_trestbps, input_chol, input_thalach, input_oldpeak * 50, input_ca * 50]
        normal_benchmarks = [120, 200, 160, 0, 0]
        
        comp_df = pd.DataFrame({
            "Biomarker": bio_labels,
            "Patient Value": [input_trestbps, input_chol, input_thalach, input_oldpeak, input_ca],
            "Healthy Guideline": ["< 120 mm Hg", "< 200 mg/dl", "150-180 bpm", "< 1.0 mm", "0 vessels"]
        })
        
        b1, b2 = st.columns([1.5, 1])
        with b1:
            bar_fig = go.Figure(data=[
                go.Bar(name='Patient Value', x=bio_labels, y=patient_vals, marker_color=result["risk_color"]),
                go.Bar(name='Healthy Baseline', x=bio_labels, y=normal_benchmarks, marker_color='rgba(255, 255, 255, 0.3)')
            ])
            bar_fig.update_layout(
                barmode='group',
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "white"},
                height=260,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(bar_fig, use_container_width=True)

        with b2:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            
            # Clinical Summary Report Generator
            report_text = f"""--- CARDIOVASCULAR RISK REPORT ---
Patient Assessment: {result['risk_level']} ({result['probability']}%)
Primary Model: {result['model_used']}
Age: {input_age} | Sex: {input_sex}
Resting BP: {input_trestbps} mm Hg | Cholesterol: {input_chol} mg/dl
Max Heart Rate: {input_thalach} bpm | ST Depression: {input_oldpeak} mm
Vessels Blocked (Fluoroscopy): {input_ca} | Angina: {input_exang}
Clinical Recommendation: {result['recommendation']}
----------------------------------"""
            st.download_button(
                label="📥 Download Clinical Report (.txt)",
                data=report_text,
                file_name=f"cardiopulse_report_{int(time.time())}.txt",
                mime="text/plain",
                use_container_width=True
            )


# ==============================================================================
# PAGE 2: MODEL ANALYTICS & EXPLAINABILITY
# ==============================================================================
elif nav_selection == "📊 Model Analytics & Explainability":
    st.markdown("<h1 class='hero-title'>📊 Model Performance & Benchmarking</h1>", unsafe_allow_html=True)
    st.markdown("Comprehensive evaluation across multiple soft computing architectures and explainable AI metrics.")

    # Metrics Leaderboard
    st.markdown("<div class='section-header'>🏆 Multi-Model Evaluation Leaderboard</div>", unsafe_allow_html=True)
    
    results = metadata["results"]
    leaderboard_data = []
    for model_name, m in results.items():
        leaderboard_data.append({
            "Model Architecture": model_name,
            "Accuracy (%)": m["accuracy"],
            "F1-Score (%)": m["f1_score"],
            "Precision (%)": m["precision"],
            "Recall (%)": m["recall"],
            "ROC-AUC": m["roc_auc"],
            "Status": "⭐ Selected Model" if model_name == metadata["best_model_name"] else "Evaluated"
        })
    
    df_leaderboard = pd.DataFrame(leaderboard_data).sort_values(by="F1-Score (%)", ascending=False)
    st.dataframe(
        df_leaderboard,
        use_container_width=True,
        hide_index=True
    )

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        # Confusion Matrix Heatmap
        st.markdown("##### 🔲 Confusion Matrix (Best Model: " + metadata["best_model_name"] + ")")
        best_cm = results[metadata["best_model_name"]]["confusion_matrix"]
        cm_labels = ["Healthy (0)", "Heart Disease (1)"]
        
        cm_fig = px.imshow(
            best_cm,
            labels=dict(x="Predicted Class", y="Actual Ground Truth", color="Cases"),
            x=cm_labels,
            y=cm_labels,
            text_auto=True,
            color_continuous_scale="Reds"
        )
        cm_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "white"},
            height=340,
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(cm_fig, use_container_width=True)

    with col_m2:
        # ROC Curve Plot
        st.markdown("##### 📈 ROC-AUC Curves Comparison")
        roc_fig = go.Figure()
        
        for model_name, m in results.items():
            roc_fig.add_trace(go.Scatter(
                x=m["fpr"],
                y=m["tpr"],
                mode='lines',
                name=f"{model_name} (AUC={m['roc_auc']:.3f})"
            ))
        
        roc_fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='Random Chance (AUC=0.500)'
        ))
        
        roc_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "white"},
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=340,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(font=dict(size=10))
        )
        st.plotly_chart(roc_fig, use_container_width=True)

    # Feature Importance
    st.markdown("<div class='section-header'>🧠 Global Feature Importance (Explainable AI)</div>", unsafe_allow_html=True)
    st.markdown("Relative weight and influence of clinical biomarkers in the ensemble tree model decision splits.")
    
    fi = metadata.get("feature_importance", {})
    if fi:
        fi_df = pd.DataFrame([
            {"Feature": FEATURE_LABELS.get(k, k), "Code": k, "Importance (%)": v}
            for k, v in fi.items()
        ]).sort_values(by="Importance (%)", ascending=True)

        fi_fig = px.bar(
            fi_df,
            x="Importance (%)",
            y="Feature",
            orientation='h',
            color="Importance (%)",
            color_continuous_scale="Viridis",
            text="Importance (%)"
        )
        fi_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "white"},
            height=450,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        fi_fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        st.plotly_chart(fi_fig, use_container_width=True)


# ==============================================================================
# PAGE 3: DATASET EXPLORER & INSIGHTS
# ==============================================================================
elif nav_selection == "📈 Dataset Explorer & Insights":
    st.markdown("<h1 class='hero-title'>📈 Clinical Dataset Exploration</h1>", unsafe_allow_html=True)
    st.markdown(f"Exploratory data analysis of **{len(df_raw)} patient records** and 14 clinical variables.")

    # High level KPI cards
    k1, k2, k3, k4 = st.columns(4)
    total_pts = len(df_raw)
    disease_cases = int(df_raw["target"].sum())
    healthy_cases = total_pts - disease_cases
    avg_age = round(float(df_raw["age"].mean()), 1)

    k1.metric("Total Patient Records", total_pts)
    k2.metric("Positive Diagnoses", f"{disease_cases} ({disease_cases/total_pts*100:.1f}%)")
    k3.metric("Healthy Controls", f"{healthy_cases} ({healthy_cases/total_pts*100:.1f}%)")
    k4.metric("Mean Patient Age", f"{avg_age} Years")

    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        # Age vs Max Heart Rate Scatter
        fig_scatter = px.scatter(
            df_raw,
            x="age",
            y="thalach",
            color=df_raw["target"].map({1: "Heart Disease", 0: "Healthy"}),
            color_discrete_map={"Heart Disease": "#e63946", "Healthy": "#2a9d8f"},
            title="Max Heart Rate (thalach) vs Age by Disease State",
            labels={"age": "Age (Years)", "thalach": "Max Heart Rate (bpm)", "color": "Diagnosis"}
        )
        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "white"}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
        # Chest Pain Type Distribution
        cp_map = {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-anginal", 3: "Asymptomatic"}
        df_cp = df_raw.copy()
        df_cp["cp_label"] = df_cp["cp"].map(cp_map)
        df_cp["target_label"] = df_cp["target"].map({1: "Heart Disease", 0: "Healthy"})

        fig_cp = px.histogram(
            df_cp,
            x="cp_label",
            color="target_label",
            barmode="group",
            color_discrete_map={"Heart Disease": "#e63946", "Healthy": "#2a9d8f"},
            title="Heart Disease Prevalence across Chest Pain Types",
            labels={"cp_label": "Chest Pain Type", "target_label": "Diagnosis"}
        )
        fig_cp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "white"}
        )
        st.plotly_chart(fig_cp, use_container_width=True)

    # Filterable Data Table
    st.markdown("<div class='section-header'>🔍 Interactive Data View</div>", unsafe_allow_html=True)
    filter_target = st.multiselect("Filter by Diagnosis", ["Heart Disease (1)", "Healthy (0)"], default=["Heart Disease (1)", "Healthy (0)"])
    
    target_values = []
    if "Heart Disease (1)" in filter_target: target_values.append(1)
    if "Healthy (0)" in filter_target: target_values.append(0)
    
    filtered_df = df_raw[df_raw["target"].isin(target_values)]
    st.dataframe(filtered_df.head(100), use_container_width=True)
    
    st.download_button(
        "📥 Download Filtered Data (.csv)",
        filtered_df.to_csv(index=False),
        "heart_disease_subset.csv",
        "text/csv"
    )


# ==============================================================================
# PAGE 4: SYSTEM ARCHITECTURE & DOCUMENTATION
# ==============================================================================
elif nav_selection == "ℹ️ System Architecture & Docs":
    st.markdown("<h1 class='hero-title'>ℹ️ System Architecture & Soft Computing</h1>", unsafe_allow_html=True)

    st.markdown("""
    ### 🧠 Soft Computing Paradigm in Clinical Informatics
    Traditional algorithmic methods require exact mathematical formulation. Medical diagnostics, however, are inherently plagued with **imprecision, biological variance, and high dimensionality**.

    **Soft computing methodologies** (such as Tree Ensembles, Neural Representations, and Fuzzy Rule Approximations) provide robust decision support by tolerance for imprecision and probabilistic inference.

    ---

    ### 🏗️ End-to-End System Pipeline
    """)

    st.markdown("""
    ```text
    [ Clinical Biomarkers / Patient Vitals ]
                   │
                   ▼
    [ Preprocessing & Feature Stratification ]
                   │
                   ▼
    [ Soft Computing Ensemble Classifier ]
      ├── Random Forest Classifier (Tuned Depth & Estimators)
      ├── Gradient Boosting Decision Trees
      └── Logistic Regression / SVM Baseline Benchmarks
                   │
                   ▼
    [ Probabilistic Inference & Calibration ]
                   │
                   ▼
    [ Real-Time Streamlit Decision Support UI + Anomaly Biomarker Alerts ]
    ```
    """)

    st.markdown("""
    ### 📚 Clinical Feature Reference Glossary
    | Feature Symbol | Clinical Definition | Reference Values |
    | :--- | :--- | :--- |
    | `cp` | Chest Pain Type | 0: Typical Angina, 1: Atypical Angina, 2: Non-anginal, 3: Asymptomatic |
    | `trestbps` | Resting Blood Pressure | Ideal < 120 mm Hg (Hypertension > 130 mm Hg) |
    | `chol` | Serum Cholesterol | Desirable < 200 mg/dl (High Risk > 240 mg/dl) |
    | `fbs` | Fasting Blood Sugar | 1 if > 120 mg/dl (Pre-diabetes / Diabetes indicator) |
    | `restecg` | Resting ECG | 0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy |
    | `thalach` | Max Heart Rate Achieved | Expected approx. 220 - Age bpm during peak stress |
    | `exang` | Exercise-Induced Angina | 1 = Yes (provoked by exertion), 0 = No |
    | `oldpeak` | ST Depression | ST depression induced by exercise relative to rest (in mm) |
    | `slope` | Peak Exercise ST Slope | 0: Downsloping, 1: Flat, 2: Upsloping |
    | `ca` | Fluoroscopy Vessels | Number of major vessels (0-3) colored by fluoroscopy |
    | `thal` | Thallium Scintigraphy | 1: Fixed Defect, 2: Normal, 3: Reversible Defect |

    ---
    ### ⚖️ Clinical Disclaimer & Ethics
    This system is built as a **Clinical Decision Support System (CDSS)** designed to augment, not replace, certified medical practitioners. AI recommendations must be cross-verified with standard ECG, cardiac biomarkers (Troponin I/T), and physical consultation.
    """)