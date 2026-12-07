from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "data/raw/diabetic_data.csv"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", ROOT / "data/processed"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "readmission-risk")

# All selected predictors are available at or by discharge. Identifiers and the
# outcome column are deliberately excluded from model inputs.
NUMERIC_FEATURES = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
CATEGORICAL_FEATURES = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "A1Cresult", "max_glu_serum", "change", "diabetesMed",
    "insulin", "diag_1", "diag_2", "diag_3",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "readmitted_30d"
GROUP = "patient_nbr"
