from pathlib import Path
import joblib
import numpy as np
from django.conf import settings

# Exact feature order from Breast Cancer.ipynb:
# ip = data.drop(['Result'], axis=1)
FEATURE_ORDER = [
    "age",
    "menopause",
    "tumor_size",
    "inv_nodes",
    "node_caps",
    "deg_malig",
    "breast",
    "breast_quad",
    "irradiat",
]

# Exact LabelEncoder mappings (sorted lexicographically as fitted in Breast Cancer.ipynb)
ENCODERS = {
    "age": {
        "20-29": 0,
        "30-39": 1,
        "40-49": 2,
        "50-59": 3,
        "60-69": 4,
        "70-79": 5,
    },
    "menopause": {
        "ge40": 0,
        "lt40": 1,
        "premeno": 2,
    },
    "tumor_size": {
        "0-4": 0,
        "10-14": 1,
        "15-19": 2,
        "20-24": 3,
        "25-29": 4,
        "30-34": 5,
        "35-39": 6,
        "40-44": 7,
        "45-49": 8,
        "5-9": 9,
        "50-54": 10,
    },
    "inv_nodes": {
        "0-2": 0,
        "12-14": 1,
        "15-17": 2,
        "24-26": 3,
        "3-5": 4,
        "6-8": 5,
        "9-11": 6,
    },
    "node_caps": {
        "no": 0,
        "yes": 1,
    },
    "breast": {
        "left": 0,
        "right": 1,
    },
    "breast_quad": {
        "central": 0,
        "left_low": 1,
        "left_up": 2,
        "right_low": 3,
        "right_up": 4,
    },
    "irradiat": {
        "no": 0,
        "yes": 1,
    },
}

# Human-friendly ordered choices for the UI dropdowns
FIELD_CONFIGS = [
    {
        "name": "age",
        "label": "Age Group",
        "help": "Patient age bracket at time of diagnosis.",
        "options": [
            ("20-29", "20–29 years"),
            ("30-39", "30–39 years"),
            ("40-49", "40–49 years"),
            ("50-59", "50–59 years"),
            ("60-69", "60–69 years"),
            ("70-79", "70–79 years"),
        ],
    },
    {
        "name": "menopause",
        "label": "Menopause Status",
        "help": "Menopausal state relative to age 40.",
        "options": [
            ("premeno", "Premenopausal (premeno)"),
            ("ge40", "Postmenopausal >= 40 (ge40)"),
            ("lt40", "Postmenopausal < 40 (lt40)"),
        ],
    },
    {
        "name": "tumor_size",
        "label": "Tumor Size (mm)",
        "help": "Greatest diameter of the excised tumor in millimeters.",
        "options": [
            ("0-4", "0–4 mm"),
            ("5-9", "5–9 mm"),
            ("10-14", "10–14 mm"),
            ("15-19", "15–19 mm"),
            ("20-24", "20–24 mm"),
            ("25-29", "25–29 mm"),
            ("30-34", "30–34 mm"),
            ("35-39", "35–39 mm"),
            ("40-44", "40–44 mm"),
            ("45-49", "45–49 mm"),
            ("50-54", "50–54 mm"),
        ],
    },
    {
        "name": "inv_nodes",
        "label": "Involved Axillary Nodes",
        "help": "Number of axillary lymph nodes with visible breast cancer.",
        "options": [
            ("0-2", "0–2 nodes"),
            ("3-5", "3–5 nodes"),
            ("6-8", "6–8 nodes"),
            ("9-11", "9–11 nodes"),
            ("12-14", "12–14 nodes"),
            ("15-17", "15–17 nodes"),
            ("24-26", "24–26 nodes"),
        ],
    },
    {
        "name": "node_caps",
        "label": "Node Caps Penetration",
        "help": "Whether tumor penetrated the lymph node capsule.",
        "options": [
            ("no", "No"),
            ("yes", "Yes"),
        ],
    },
    {
        "name": "deg_malig",
        "label": "Degree of Malignancy",
        "help": "Histologic grade (1 = mild, 2 = moderate, 3 = severe).",
        "options": [
            ("1", "Grade 1 (Mild)"),
            ("2", "Grade 2 (Moderate)"),
            ("3", "Grade 3 (Severe)"),
        ],
    },
    {
        "name": "breast",
        "label": "Affected Breast",
        "help": "Side on which the primary tumor occurred.",
        "options": [
            ("left", "Left"),
            ("right", "Right"),
        ],
    },
    {
        "name": "breast_quad",
        "label": "Breast Quadrant",
        "help": "Anatomical quadrant using the nipple as reference.",
        "options": [
            ("left_low", "Left Lower (left_low)"),
            ("left_up", "Left Upper (left_up)"),
            ("right_low", "Right Lower (right_low)"),
            ("right_up", "Right Upper (right_up)"),
            ("central", "Central"),
        ],
    },
    {
        "name": "irradiat",
        "label": "Radiation Therapy (Irradiat)",
        "help": "Whether the patient received radiation therapy.",
        "options": [
            ("no", "No"),
            ("yes", "Yes"),
        ],
    },
]

SAMPLE_PROFILES = {
    "low": {
        "age": "40-49",
        "menopause": "premeno",
        "tumor_size": "20-24",
        "inv_nodes": "0-2",
        "node_caps": "no",
        "deg_malig": "2",
        "breast": "right",
        "breast_quad": "right_up",
        "irradiat": "no",
    },
    "high": {
        "age": "50-59",
        "menopause": "ge40",
        "tumor_size": "30-34",
        "inv_nodes": "3-5",
        "node_caps": "yes",
        "deg_malig": "3",
        "breast": "left",
        "breast_quad": "left_low",
        "irradiat": "yes",
    },
}

DATASET_SUMMARY = {
    "source": "UCI Breast Cancer Dataset (breast-cancer.data)",
    "records": 285,
    "features": 9,
    "target_classes": [
        {"code": 0, "raw": "no-recurrence-events", "label": "No Recurrence Events", "count": 200},
        {"code": 1, "raw": "recurrence-events", "label": "Recurrence Events", "count": 85},
    ],
    "imputation": [
        {"column": "node_caps", "missing_count": 8, "fill_value": "no"},
        {"column": "breast_quad", "missing_count": 1, "fill_value": "left_low"},
    ],
}

NOTEBOOK_MODELS = [
    {"name": "Gradient Boosting Regressor (Saved in Notebook)", "type": "Regressor", "metric": "MSE: 0.1977 | R2: 0.1320", "saved": True},
    {"name": "Random Forest Regressor", "type": "Regressor", "metric": "MSE: 0.1995 | R2: 0.1239", "saved": False},
    {"name": "Lasso Regression (alpha=0.01)", "type": "Regressor", "metric": "MSE: 0.1996 | R2: 0.1237", "saved": False},
    {"name": "Logistic Regression", "type": "Classifier", "metric": "Accuracy: 70.18%", "saved": False},
    {"name": "Gaussian Naive Bayes", "type": "Classifier", "metric": "Accuracy: 70.18% | Recall: 0.45", "saved": False},
    {"name": "K-Nearest Neighbors (k=5)", "type": "Classifier", "metric": "Accuracy: 68.42% | Recall: 0.35", "saved": False},
    {"name": "Ridge / Linear Regression", "type": "Regressor", "metric": "MSE: 0.2031 | R2: 0.1084", "saved": False},
    {"name": "Support Vector Regressor (RBF)", "type": "Regressor", "metric": "MSE: 0.2625 | R2: -0.1525", "saved": False},
    {"name": "AdaBoost Regressor", "type": "Regressor", "metric": "MSE: 0.2807 | R2: -0.2324", "saved": False},
    {"name": "Decision Tree Regressor", "type": "Regressor", "metric": "MSE: 0.4474 | R2: -0.9642", "saved": False},
]


def get_model_candidates():
    base = Path(settings.BASE_DIR)
    return [base / "breast_cancer_model.pkl", base / "trained_algo.pkl"]


def _find_dataset_path():
    base = Path(settings.BASE_DIR)
    candidates = [
        base / "breast-cancer.data",
        Path(r"C:\Users\dibya\Downloads\breast+cancer (1)\breast-cancer.data"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _auto_build_model(output_path):
    """Train and save the GradientBoostingRegressor from Breast Cancer.ipynb."""
    data_path = _find_dataset_path()
    if data_path is None:
        return None

    import pandas as pd
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    data = pd.read_csv(data_path)
    data.columns = ["Result", *FEATURE_ORDER]
    data["node_caps"] = data["node_caps"].replace("?", "no")
    data["breast_quad"] = data["breast_quad"].replace("?", "left_low")

    for col in ["Result", "age", "menopause", "tumor_size", "inv_nodes", "node_caps", "breast", "breast_quad", "irradiat"]:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])

    ip = data.drop(["Result"], axis=1)
    op = data["Result"]
    x_train, _, y_train, _ = train_test_split(ip, op, test_size=0.2, random_state=42)

    model = GradientBoostingRegressor(n_estimators=20, learning_rate=0.1, random_state=42)
    model.fit(x_train, y_train)
    joblib.dump(model, output_path)
    return model


def load_breast_cancer_model():
    """Load the saved 9-feature Breast Cancer model from disk.

    If only the old 4-feature Iris pickle is present and the dataset exists,
    automatically builds and saves breast_cancer_model.pkl using the
    Breast Cancer.ipynb pipeline.
    """
    candidates = get_model_candidates()
    found_mismatch = None

    for path in candidates:
        if not path.exists():
            continue
        try:
            loaded = joblib.load(path)
        except Exception as exc:
            found_mismatch = f"Failed to load {path.name}: {exc}"
            continue

        n_features = getattr(loaded, "n_features_in_", None)
        if n_features == len(FEATURE_ORDER):
            return loaded, {
                "ready": True,
                "path": str(path),
                "filename": path.name,
                "model_type": type(loaded).__name__,
                "error": None,
            }
        found_mismatch = (
            f"{path.name} expects {n_features} features ({type(loaded).__name__}), "
            f"but Breast Cancer.ipynb requires {len(FEATURE_ORDER)} features. "
            "Re-run the final cell of Breast Cancer.ipynb in this project folder "
            "or run train_breast_cancer_model.py to export trained_algo.pkl."
        )

    # Auto-train breast_cancer_model.pkl if the notebook's dataset is available
    auto_path = Path(settings.BASE_DIR) / "breast_cancer_model.pkl"
    try:
        built_model = _auto_build_model(auto_path)
        if built_model is not None:
            return built_model, {
                "ready": True,
                "path": str(auto_path),
                "filename": auto_path.name,
                "model_type": type(built_model).__name__,
                "error": None,
            }
    except Exception as exc:
        found_mismatch = f"Auto-training Breast Cancer model failed: {exc}"

    return None, {
        "ready": False,
        "path": None,
        "filename": None,
        "model_type": None,
        "error": found_mismatch
        or "No Breast Cancer model pickle (breast_cancer_model.pkl or trained_algo.pkl) was found.",
    }


def encode_features(data):
    """Validate and encode raw clinical form strings into the 9-element feature list."""
    encoded = []
    cleaned = {}

    for col in FEATURE_ORDER:
        raw_val = data.get(col)
        if raw_val is None or str(raw_val).strip() == "":
            raise ValueError(f"Missing required field: {col}")

        val_str = str(raw_val).strip()
        if col == "deg_malig":
            try:
                deg = int(val_str)
            except ValueError as exc:
                raise ValueError("Degree of malignancy must be 1, 2, or 3.") from exc
            if deg not in (1, 2, 3):
                raise ValueError("Degree of malignancy must be 1, 2, or 3.")
            encoded.append(deg)
            cleaned[col] = deg
        else:
            mapping = ENCODERS[col]
            if val_str not in mapping:
                raise ValueError(f"Invalid value '{val_str}' for {col}.")
            encoded.append(mapping[val_str])
            cleaned[col] = val_str

    return encoded, cleaned


def predict_recurrence(data, model=None):
    """Run Breast Cancer recurrence prediction for the given form dictionary."""
    if model is None:
        model, status = load_breast_cancer_model()
        if not status["ready"]:
            raise RuntimeError(status["error"])

    encoded_vector, cleaned = encode_features(data)
    if hasattr(model, "feature_names_in_"):
        import pandas as pd

        features_2d = pd.DataFrame([encoded_vector], columns=list(model.feature_names_in_))
    else:
        features_2d = np.array([encoded_vector], dtype=float)
    raw_pred = model.predict(features_2d)[0]

    # Support both classifiers (with predict_proba) and GradientBoostingRegressor
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_2d)[0]
        recurrence_score = float(probs[1]) if len(probs) > 1 else float(raw_pred)
        is_recurrence = int(raw_pred) == 1
    else:
        recurrence_score = float(np.clip(float(raw_pred), 0.0, 1.0))
        is_recurrence = recurrence_score >= 0.5

    label = "Recurrence Events" if is_recurrence else "No Recurrence Events"
    return {
        "label": label,
        "raw_class": "recurrence-events" if is_recurrence else "no-recurrence-events",
        "is_recurrence": is_recurrence,
        "risk_score": round(recurrence_score, 4),
        "risk_percent": round(recurrence_score * 100, 1),
        "raw_output": round(float(raw_pred), 4),
        "model_name": type(model).__name__,
        "encoded_vector": encoded_vector,
        "cleaned": cleaned,
    }

