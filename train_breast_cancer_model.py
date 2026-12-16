"""
Train and export the Breast Cancer recurrence model matching Breast Cancer.ipynb.

Usage:
    python train_breast_cancer_model.py
    python train_breast_cancer_model.py --data "C:\\path\\to\\breast-cancer.data" --classifier
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DEFAULT_DATA_PATH = Path(r"C:\Users\dibya\Downloads\breast+cancer (1)\breast-cancer.data")
OUTPUT_PATH = Path(__file__).resolve().parent / "trained_algo.pkl"

COLUMNS = [
    "Result",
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

CATEGORICAL_COLUMNS = [
    "Result",
    "age",
    "menopause",
    "tumor_size",
    "inv_nodes",
    "node_caps",
    "breast",
    "breast_quad",
    "irradiat",
]


def train_and_save(data_path: Path, output_path: Path, use_classifier: bool = False):
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    data = pd.read_csv(data_path)
    data.columns = COLUMNS

    # Impute missing '?' entries as done in Breast Cancer.ipynb
    data["node_caps"] = data["node_caps"].replace("?", "no")
    data["breast_quad"] = data["breast_quad"].replace("?", "left_low")

    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])

    ip = data.drop(["Result"], axis=1)
    op = data["Result"]

    x_train, x_test, y_train, y_test = train_test_split(
        ip, op, test_size=0.2, random_state=42
    )

    if use_classifier:
        model = GradientBoostingClassifier(
            n_estimators=50, learning_rate=0.1, random_state=42
        )
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        print(f"GradientBoostingClassifier Accuracy: {accuracy_score(y_test, preds):.4f}")
    else:
        # Matches cell 68 & 70 of Breast Cancer.ipynb
        model = GradientBoostingRegressor(
            n_estimators=20, learning_rate=0.1, random_state=42
        )
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        print(f"GradientBoostingRegressor MSE: {mean_squared_error(y_test, preds):.4f}")
        print(f"GradientBoostingRegressor R2:  {r2_score(y_test, preds):.4f}")

    joblib.dump(model, output_path)
    print(f"Model saved successfully to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export Breast Cancer model for the Django app."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to breast-cancer.data CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Output pickle path (defaults to trained_algo.pkl).",
    )
    parser.add_argument(
        "--classifier",
        action="store_true",
        help="Use GradientBoostingClassifier instead of GradientBoostingRegressor.",
    )
    args = parser.parse_args()
    train_and_save(args.data, args.output, use_classifier=args.classifier)

