import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "heart.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
MODEL_FILE = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_FILE = os.path.join(MODEL_DIR, "scaler.pkl")
METRICS_FILE = os.path.join(MODEL_DIR, "metrics.pkl")

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

FEATURE_LABELS = {
    "age": "Age (Years)",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar (>120 mg/dl)",
    "restecg": "Resting ECG Results",
    "thalach": "Max Heart Rate Achieved (bpm)",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Exercise vs Rest)",
    "slope": "Slope of Peak Exercise ST",
    "ca": "Major Vessels Colored (0-3)",
    "thal": "Thallium Stress Test Result"
}


def load_dataset():
    """Load and return the heart dataset."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def train_and_evaluate_models():
    """Train multiple ML models, compare metrics, and serialize the best model and benchmarks."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_dataset()

    X = df[FEATURE_NAMES]
    y = df["target"]

    # Stratified split to preserve class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models dictionary
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Support Vector Machine": SVC(probability=True, kernel="rbf", random_state=42)
    }

    results = {}
    best_model_name = None
    best_f1 = -1.0

    for name, clf in models.items():
        # Tree models can use raw, linear/svm use scaled
        if name in ["Logistic Regression", "Support Vector Machine"]:
            clf.fit(X_train_scaled, y_train)
            preds = clf.predict(X_test_scaled)
            probs = clf.predict_proba(X_test_scaled)[:, 1]
        else:
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        cm = confusion_matrix(y_test, preds).tolist()
        fpr, tpr, _ = roc_curve(y_test, probs)

        results[name] = {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm,
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist()
        }

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    best_clf = models[best_model_name]

    # Feature importances if available
    feature_importance = {}
    if hasattr(best_clf, "feature_importances_"):
        importances = best_clf.feature_importances_
        feature_importance = {
            feat: round(float(imp) * 100, 2)
            for feat, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: x[1], reverse=True)
        }

    # Save artifacts
    metadata = {
        "best_model_name": best_model_name,
        "results": results,
        "feature_importance": feature_importance,
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "feature_names": FEATURE_NAMES
    }

    joblib.dump(best_clf, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(metadata, METRICS_FILE)

    return best_clf, scaler, metadata


def get_model_and_metadata():
    """Retrieve or automatically train model artifacts."""
    if not (os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE) and os.path.exists(METRICS_FILE)):
        return train_and_evaluate_models()
    try:
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        metadata = joblib.load(METRICS_FILE)
        return model, scaler, metadata
    except Exception:
        return train_and_evaluate_models()


def predict_heart_disease(input_data):
    """
    Takes list or dict of 13 features in order:
    [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
    Returns prediction dictionary with probability, risk level, confidence, and insights.
    """
    model, scaler, metadata = get_model_and_metadata()

    if isinstance(input_data, dict):
        features = [input_data[f] for f in FEATURE_NAMES]
    else:
        features = list(input_data)

    feature_array = np.array(features).reshape(1, -1)

    # If model is Logistic Regression or SVM, scale features
    if metadata.get("best_model_name") in ["Logistic Regression", "Support Vector Machine"]:
        scaled_features = scaler.transform(feature_array)
        pred = model.predict(scaled_features)[0]
        prob = model.predict_proba(scaled_features)[0][1]
    else:
        pred = model.predict(feature_array)[0]
        prob = model.predict_proba(feature_array)[0][1]

    prob_percentage = round(float(prob) * 100, 1)

    # Risk level classification
    if prob_percentage >= 65:
        risk_level = "High Risk"
        risk_color = "#e63946"
        badge = "CRITICAL"
        recommendation = (
            "High probability of cardiovascular disease detected. Immediate consultation with a cardiologist "
            "and comprehensive diagnostic evaluation (Echo, Angiography, Stress testing) is strongly advised."
        )
    elif prob_percentage >= 35:
        risk_level = "Moderate Risk"
        risk_color = "#f4a261"
        badge = "ELEVATED"
        recommendation = (
            "Moderate risk indicators observed. Recommend lifestyle interventions, dietary adjustments, "
            "routine lipid profiling, and follow-up cardiovascular screening within 3 months."
        )
    else:
        risk_level = "Low Risk"
        risk_color = "#2a9d8f"
        badge = "OPTIMAL"
        recommendation = (
            "Cardiovascular risk is within baseline parameters. Maintain regular physical activity, a balanced "
            "heart-healthy diet, and annual preventive health checkups."
        )

    # Extract biomarker alerts
    alerts = []
    # Index 3: trestbps, 4: chol, 7: thalach, 8: exang, 9: oldpeak
    if features[3] > 130:
        alerts.append(f"Elevated resting blood pressure ({features[3]} mmHg, baseline <120 mmHg)")
    if features[4] > 200:
        alerts.append(f"Hypercholesterolemia indicator ({features[4]} mg/dl, baseline <200 mg/dl)")
    if features[7] < 120 and features[0] < 60:
        alerts.append(f"Sub-optimal maximum heart rate ({features[7]} bpm during exertion)")
    if features[8] == 1:
        alerts.append("Presence of exercise-induced angina")
    if features[9] >= 1.5:
        alerts.append(f"Significant ST depression ({features[9]} mm indicating myocardial ischemia)")

    return {
        "prediction": int(pred),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "badge": badge,
        "probability": prob_percentage,
        "healthy_probability": round(100.0 - prob_percentage, 1),
        "recommendation": recommendation,
        "alerts": alerts,
        "model_used": metadata.get("best_model_name", "Random Forest")
    }


def get_accuracy():
    """Returns the top model accuracy for legacy compatibility."""
    _, _, metadata = get_model_and_metadata()
    best_model = metadata.get("best_model_name", "Random Forest")
    return metadata["results"][best_model]["accuracy"] / 100.0


if __name__ == "__main__":
    print("Training and benchmarking models...")
    _, _, meta = train_and_evaluate_models()
    print(f"Top Model: {meta['best_model_name']}")
    for model_name, metrics in meta["results"].items():
        print(f"[{model_name}] Accuracy: {metrics['accuracy']}% | F1: {metrics['f1_score']}% | AUC: {metrics['roc_auc']}")