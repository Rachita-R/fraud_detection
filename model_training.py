"""Model training, evaluation, and artifact persistence for fraud detection."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from preprocessing import (
    FEATURE_COLUMNS,
    load_dataset,
    prepare_train_test_data,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
SAMPLES_PATH = MODELS_DIR / "sample_transactions.json"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Isolation Forest": "isolation_forest.joblib",
}


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 200) -> tuple[list[float], list[float]]:
    """Keep ROC curve arrays compact for JSON storage and fast plotting."""
    if len(fpr) <= max_points:
        return [round(float(x), 5) for x in fpr], [round(float(y), 5) for y in tpr]
    indices = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return [round(float(fpr[i]), 5) for i in indices], [round(float(tpr[i]), 5) for i in indices]


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute imbalanced-aware classification metrics and ROC curve points."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fpr_ds, tpr_ds = _downsample_roc(fpr, tpr)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr_ds, "tpr": tpr_ds},
    }


def _extract_sample_transactions(
    X_test_raw,
    y_test: np.ndarray,
    n_each: int = 3,
) -> list[dict[str, Any]]:
    """Extract a few held-out test records for one-click testing in the UI."""
    samples: list[dict[str, Any]] = []
    for label_val, label_name in [(0, "Legitimate"), (1, "Fraudulent")]:
        idxs = np.where(y_test == label_val)[0][:n_each]
        for rank, idx in enumerate(idxs, start=1):
            row = X_test_raw.iloc[int(idx)].to_dict()
            samples.append(
                {
                    "name": f"Test {label_name} #{rank} (Amount ${row['Amount']:.2f})",
                    "actual_class": int(label_val),
                    "features": {col: round(float(row[col]), 4) for col in FEATURE_COLUMNS},
                }
            )
    return samples


def train_and_save_models(
    dataset_choice: str = "auto",
    test_size: float = 0.2,
    random_state: int = 42,
    use_smote: bool = True,
) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and Isolation Forest, evaluate, and persist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, source, dataset_path = load_dataset(dataset_choice=dataset_choice)
    prep = prepare_train_test_data(
        df,
        test_size=test_size,
        random_state=random_state,
        use_smote=use_smote,
    )

    X_train_res = prep["X_train_resampled"]
    y_train_res = prep["y_train_resampled"]
    X_train_scaled = prep["X_train_scaled"]
    y_train = prep["y_train"]
    X_test_scaled = prep["X_test_scaled"]
    y_test = prep["y_test"]

    # 1. Logistic Regression (trained on SMOTE-balanced scaled training data)
    lr_model = LogisticRegression(max_iter=1000, random_state=random_state)
    lr_model.fit(X_train_res, y_train_res)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]

    # 2. Random Forest (trained on SMOTE-balanced scaled training data)
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state,
    )
    rf_model.fit(X_train_res, y_train_res)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_prob = rf_model.predict_proba(X_test_scaled)[:, 1]

    # 3. Isolation Forest (unsupervised anomaly detector fit on original scaled training data)
    contamination = float(np.clip(y_train.mean(), 0.001, 0.2))
    iso_model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        n_jobs=-1,
        random_state=random_state,
    )
    iso_model.fit(X_train_scaled)
    iso_raw_pred = iso_model.predict(X_test_scaled)
    iso_pred = np.where(iso_raw_pred == -1, 1, 0)
    # Negate decision_function so higher score means higher anomaly/fraud risk
    iso_train_scores = -iso_model.decision_function(X_train_scaled)
    iso_test_scores = -iso_model.decision_function(X_test_scaled)

    metrics = {
        "Logistic Regression": {
            "type": "Supervised Classifier (SMOTE)",
            **_evaluate_predictions(y_test, lr_pred, lr_prob),
        },
        "Random Forest": {
            "type": "Supervised Ensemble (SMOTE)",
            **_evaluate_predictions(y_test, rf_pred, rf_prob),
        },
        "Isolation Forest": {
            "type": "Unsupervised Anomaly Detection",
            **_evaluate_predictions(y_test, iso_pred, iso_test_scores),
        },
    }

    supervised_candidates = ["Logistic Regression", "Random Forest"]
    best_model = max(
        supervised_candidates,
        key=lambda name: (metrics[name]["f1_score"], metrics[name]["recall"], metrics[name]["roc_auc"]),
    )

    # Persist trained models
    joblib.dump(lr_model, MODELS_DIR / MODEL_FILES["Logistic Regression"])
    joblib.dump(rf_model, MODELS_DIR / MODEL_FILES["Random Forest"])
    joblib.dump(iso_model, MODELS_DIR / MODEL_FILES["Isolation Forest"])

    # Persist preprocessing artifacts and Isolation Forest score normalization bounds
    preprocessor_bundle = {
        "imputer": prep["imputer"],
        "scaler": prep["scaler"],
        "feature_columns": prep["feature_columns"],
        "scikit_learn_version": sklearn.__version__,
        "iso_score_min": float(np.percentile(iso_train_scores, 1)),
        "iso_score_max": float(np.percentile(iso_train_scores, 99.5)),
    }
    joblib.dump(preprocessor_bundle, PREPROCESSOR_PATH)

    sample_transactions = _extract_sample_transactions(prep["X_test_raw"], y_test)
    SAMPLES_PATH.write_text(json.dumps(sample_transactions, indent=2), encoding="utf-8")

    summary_payload = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_source": source,
        "dataset_path": str(dataset_path),
        "best_model": best_model,
        "quality_report": prep["quality_report"],
        "cleaning_summary": prep["cleaning_summary"],
        "split_summary": prep["split_summary"],
        "metrics": metrics,
    }
    METRICS_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def models_exist() -> bool:
    """Check whether all saved model and metadata artifacts exist."""
    required = [
        METRICS_PATH,
        PREPROCESSOR_PATH,
        *[MODELS_DIR / fname for fname in MODEL_FILES.values()],
    ]
    return all(path.exists() for path in required)


def load_saved_metrics() -> dict[str, Any] | None:
    """Load saved evaluation metrics and training summary if available."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    result = train_and_save_models()
    print(f"Training complete on {result['dataset_source']} dataset ({result['trained_at_utc']})")
    print(f"Best supervised model: {result['best_model']}")
    for model_name, m in result["metrics"].items():
        print(
            f"- {model_name}: Precision={m['precision']:.4f}, "
            f"Recall={m['recall']:.4f}, F1={m['f1_score']:.4f}, "
            f"ROC-AUC={m['roc_auc']:.4f}, Accuracy={m['accuracy']:.4f}"
        )
