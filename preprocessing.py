"""Data loading, synthetic sample generation, cleaning, and leak-free preprocessing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KAGGLE_DATA_PATH = DATA_DIR / "creditcard.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_creditcard.csv"

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time", *PCA_COLUMNS, "Amount"]
TARGET_COLUMN = "Class"


def generate_synthetic_dataset(
    output_path: Path | str = SYNTHETIC_DATA_PATH,
    n_samples: int = 5000,
    fraud_ratio: float = 0.015,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a realistic synthetic credit card dataset for testing the pipeline and UI.

    Matches the Kaggle European Credit Card Fraud Detection schema:
    Time, V1..V28, Amount, Class.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = max(25, int(round(n_samples * fraud_ratio)))
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit_time = np.sort(rng.uniform(0, 172800, size=n_legit))
    legit_v = rng.normal(loc=0.0, scale=1.0, size=(n_legit, 28))
    legit_amount = np.round(np.clip(rng.lognormal(mean=3.2, sigma=1.15, size=n_legit), 0.5, 5000.0), 2)

    # Fraudulent transactions with realistic overlapping PCA component shifts
    fraud_time = rng.uniform(0, 172800, size=n_fraud)
    fraud_v = rng.normal(loc=0.0, scale=1.25, size=(n_fraud, 28))

    # Apply realistic shifts so fraud and legit overlap naturally while preserving clear patterns
    fraud_shifts = {
        0: -1.4,   # V1
        1: 1.2,    # V2
        2: -1.6,   # V3
        3: 1.5,    # V4
        9: -1.9,   # V10
        10: 1.4,   # V11
        11: -2.1,  # V12
        13: -2.4,  # V14
        16: -1.8,  # V17
    }
    # ~80% of fraud cases carry strong signals, ~20% are subtler edge cases
    signal_strength = rng.choice([0.45, 1.0], size=(n_fraud, 1), p=[0.20, 0.80])
    for idx, shift in fraud_shifts.items():
        fraud_v[:, idx] += (shift * signal_strength[:, 0]) + rng.normal(loc=0.0, scale=0.65, size=n_fraud)

    # Mix of small card-testing charges and high-value fraudulent purchases
    small_fraud = rng.uniform(1.0, 25.0, size=n_fraud // 2)
    large_fraud = rng.lognormal(mean=5.1, sigma=0.9, size=n_fraud - n_fraud // 2)
    fraud_amount = np.round(np.clip(np.concatenate([small_fraud, large_fraud]), 1.0, 8000.0), 2)
    rng.shuffle(fraud_amount)

    legit_df = pd.DataFrame(legit_v, columns=PCA_COLUMNS)
    legit_df.insert(0, "Time", np.round(legit_time, 1))
    legit_df["Amount"] = legit_amount
    legit_df[TARGET_COLUMN] = 0

    fraud_df = pd.DataFrame(fraud_v, columns=PCA_COLUMNS)
    fraud_df.insert(0, "Time", np.round(fraud_time, 1))
    fraud_df["Amount"] = fraud_amount
    fraud_df[TARGET_COLUMN] = 1

    combined = pd.concat([legit_df, fraud_df], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    combined = combined[[*FEATURE_COLUMNS, TARGET_COLUMN]]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    return combined


def resolve_dataset_path(dataset_choice: str = "auto") -> tuple[Path, str]:
    """Resolve which dataset file to load ('auto', 'kaggle', or 'synthetic')."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if dataset_choice == "kaggle":
        if not KAGGLE_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Kaggle dataset not found at {KAGGLE_DATA_PATH}. "
                "Download 'creditcard.csv' from Kaggle and place it in the data/ folder."
            )
        return KAGGLE_DATA_PATH, "kaggle"

    if dataset_choice == "synthetic":
        if not SYNTHETIC_DATA_PATH.exists():
            generate_synthetic_dataset(SYNTHETIC_DATA_PATH)
        return SYNTHETIC_DATA_PATH, "synthetic"

    if KAGGLE_DATA_PATH.exists():
        return KAGGLE_DATA_PATH, "kaggle"

    if not SYNTHETIC_DATA_PATH.exists():
        generate_synthetic_dataset(SYNTHETIC_DATA_PATH)
    return SYNTHETIC_DATA_PATH, "synthetic"


def load_dataset(
    path: Path | str | None = None,
    dataset_choice: str = "auto",
) -> tuple[pd.DataFrame, str, Path]:
    """Load and validate a credit card fraud dataset CSV."""
    if path is not None:
        resolved_path = Path(path)
        source = "kaggle" if resolved_path.name == "creditcard.csv" else "custom"
    else:
        resolved_path, source = resolve_dataset_path(dataset_choice)

    if not resolved_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved_path}")

    df = pd.read_csv(resolved_path)
    required_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    return df[[*FEATURE_COLUMNS, TARGET_COLUMN]].copy(), source, resolved_path


def inspect_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect missing values, duplicates, class imbalance, and amount statistics."""
    missing_by_col = df.isna().sum()
    total_missing = int(missing_by_col.sum())
    duplicate_rows = int(df.duplicated().sum())

    valid_target = df[TARGET_COLUMN].dropna()
    total_rows = int(len(df))
    fraud_count = int((valid_target == 1).sum())
    legit_count = int((valid_target == 0).sum())
    fraud_pct = (fraud_count / total_rows * 100.0) if total_rows > 0 else 0.0
    imbalance_ratio = (legit_count / fraud_count) if fraud_count > 0 else float("inf")

    amount = pd.to_numeric(df["Amount"], errors="coerce").dropna()
    amount_stats = {
        "min": float(amount.min()) if len(amount) else 0.0,
        "median": float(amount.median()) if len(amount) else 0.0,
        "mean": float(amount.mean()) if len(amount) else 0.0,
        "std": float(amount.std()) if len(amount) else 0.0,
        "p95": float(amount.quantile(0.95)) if len(amount) else 0.0,
        "max": float(amount.max()) if len(amount) else 0.0,
    }

    return {
        "total_rows": total_rows,
        "total_missing": total_missing,
        "missing_columns": {col: int(cnt) for col, cnt in missing_by_col.items() if cnt > 0},
        "duplicate_rows": duplicate_rows,
        "legit_count": legit_count,
        "fraud_count": fraud_count,
        "fraud_percentage": round(fraud_pct, 4),
        "imbalance_ratio": round(imbalance_ratio, 2) if np.isfinite(imbalance_ratio) else None,
        "amount_stats": amount_stats,
    }


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Coerce numeric types, remove invalid targets, and drop exact duplicate rows."""
    cleaned = df.copy()
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    rows_before = len(cleaned)
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin([0, 1])].copy()
    invalid_target_removed = rows_before - len(cleaned)

    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    return cleaned, {
        "rows_before": int(rows_before),
        "invalid_target_removed": int(invalid_target_removed),
        "duplicates_removed": int(duplicates_removed),
        "rows_after": int(len(cleaned)),
    }


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    use_smote: bool = True,
) -> dict[str, Any]:
    """Split stratified train/test sets, fit imputer & scaler on train only, and apply SMOTE to train only."""
    quality_before = inspect_data_quality(df)
    cleaned_df, cleaning_summary = clean_dataset(df)

    X = cleaned_df[FEATURE_COLUMNS]
    y = cleaned_df[TARGET_COLUMN]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Fit imputer and scaler strictly on training data to prevent data leakage
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train_raw)
    X_test_imputed = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    if use_smote:
        min_class_count = int(y_train.value_counts().min())
        k_neighbors = min(5, max(1, min_class_count - 1))
        smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    else:
        X_train_resampled, y_train_resampled = X_train_scaled, y_train.to_numpy()

    split_summary = {
        "train_samples_before_smote": int(len(y_train)),
        "train_legit_before_smote": int((y_train == 0).sum()),
        "train_fraud_before_smote": int((y_train == 1).sum()),
        "train_samples_after_smote": int(len(y_train_resampled)),
        "train_legit_after_smote": int((y_train_resampled == 0).sum()),
        "train_fraud_after_smote": int((y_train_resampled == 1).sum()),
        "test_samples": int(len(y_test)),
        "test_legit": int((y_test == 0).sum()),
        "test_fraud": int((y_test == 1).sum()),
        "smote_applied": bool(use_smote),
    }

    return {
        "cleaned_df": cleaned_df,
        "quality_report": quality_before,
        "cleaning_summary": cleaning_summary,
        "split_summary": split_summary,
        "feature_columns": FEATURE_COLUMNS,
        "imputer": imputer,
        "scaler": scaler,
        "X_train_scaled": X_train_scaled,
        "X_train_resampled": X_train_resampled,
        "y_train": y_train.to_numpy(),
        "y_train_resampled": np.asarray(y_train_resampled),
        "X_test_scaled": X_test_scaled,
        "X_test_raw": X_test_raw.reset_index(drop=True),
        "y_test": y_test.to_numpy(),
    }


if __name__ == "__main__":
    data_df, src, used_path = load_dataset()
    prep = prepare_train_test_data(data_df)
    print(f"Loaded {src} dataset from {used_path}")
    print("Quality report:", prep["quality_report"])
    print("Cleaning summary:", prep["cleaning_summary"])
    print("Split summary:", prep["split_summary"])
