"""Data validation, leakage-aware patient splitting, and preprocessing."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
from .config import (DATA_PATH, PROCESSED_DIR, FEATURES, NUMERIC_FEATURES,
                     CATEGORICAL_FEATURES, TARGET, GROUP, RANDOM_STATE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See README data setup.")
    frame = pd.read_csv(path, na_values=["?"], low_memory=False)
    required = set(FEATURES + ["readmitted", GROUP])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    # Binary task: <30 days is positive; >30 and NO are negative.
    frame[TARGET] = (frame["readmitted"].astype(str).str.strip() == "<30").astype("int8")
    frame[GROUP] = frame[GROUP].astype("int64")
    frame = frame.loc[frame[GROUP] != 0].copy()
    return frame


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 max_categories=20, sparse_output=False,
                                 dtype=np.float32)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)


def patient_group_split(frame: pd.DataFrame, test_size: float = 0.15,
                        validation_size: float = 0.15, random_state: int = RANDOM_STATE):
    """Split by patient so encounters for one patient cannot cross partitions."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be positive and sum to less than 1")
    first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(first.split(frame, frame[TARGET], groups=frame[GROUP]))
    train_val = frame.iloc[train_val_idx]
    relative_val = validation_size / (1.0 - test_size)
    second = GroupShuffleSplit(n_splits=1, test_size=relative_val,
                               random_state=random_state + 1)
    train_rel, val_rel = next(second.split(train_val, train_val[TARGET], groups=train_val[GROUP]))
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]
    groups = [set(frame.iloc[idx][GROUP]) for idx in (train_idx, val_idx, test_idx)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise RuntimeError("Patient leakage detected across split partitions")
    return frame.iloc[train_idx].copy(), frame.iloc[val_idx].copy(), frame.iloc[test_idx].copy()


def prepare_data(path: Path = DATA_PATH, output_dir: Path = PROCESSED_DIR):
    frame = load_raw(path)
    train, validation, test = patient_group_split(frame)
    preprocessor = make_preprocessor()
    X_train = preprocessor.fit_transform(train[FEATURES]).astype(np.float32)
    X_val = preprocessor.transform(validation[FEATURES]).astype(np.float32)
    X_test = preprocessor.transform(test[FEATURES]).astype(np.float32)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib", compress=3)
    for name, part, features in (("train", train, X_train),
                                 ("validation", validation, X_val),
                                 ("test", test, X_test)):
        np.savez_compressed(output_dir / f"{name}.npz",
                            X=features, y=part[TARGET].to_numpy(dtype=np.int64),
                            patient_id=part[GROUP].to_numpy(dtype=np.int64))
    metadata = {
        "source_file": path.name,
        "source_sha256": sha256_file(path),
        "rows_after_patient_id_filter": int(len(frame)),
        "unique_patients": int(frame[GROUP].nunique()),
        "target_definition": "1 if readmitted == '<30'; otherwise 0 ('>30' or 'NO')",
        "positive_rate": float(frame[TARGET].mean()),
        "feature_columns": FEATURES,
        "transformed_feature_count": int(X_train.shape[1]),
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "split_positive_rates": {"train": float(train[TARGET].mean()),
                                 "validation": float(validation[TARGET].mean()),
                                 "test": float(test[TARGET].mean())},
        "patient_overlap": False,
        "preprocessing_fit_on": "train only",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def load_split(name: str, processed_dir: Path = PROCESSED_DIR):
    if name not in {"train", "validation", "test"}:
        raise ValueError("name must be train, validation, or test")
    with np.load(processed_dir / f"{name}.npz") as data:
        return data["X"], data["y"], data["patient_id"]
