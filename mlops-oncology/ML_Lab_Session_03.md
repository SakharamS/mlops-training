MLOps - Lab Session – 3 
Audience: Healthcare IT (oncology, radiology, cardiology) — emphasize clinical metrics (sensitivity, specificity, AUC), model governance, reproducibility, and regulatory considerations.
Quick run order (project root)
1.	(venv) PS D:\ml-lab\> .venv\Scripts\activate (Windows) 
2.	(venv) PS D:\ml-lab\>jupyter nootebook
3.	%pip install -r requirements.txt 
4.	%run create_breast_cancer_dataset.py
5.	%run run_pipeline.py
6.	(venv) PS D:\ml-lab\mlops-oncology> mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./artifacts 
7.	→ open http://127.0.0.1:5000
8.	%run /register_pyfunc.py --sklearn_model_path artifacts/<best_model>.pkl --scaler_path artifacts/scaler.pkl --register_name oncology_classifier or run python command.
9.	Serve: mlflow models serve -m "models:/oncology_breast_classifier/Production" -p 5002 --no-conda or uvicorn app.serve:app --reload --port 8000
10.	Test predictions: python predict.py or curl to REST.
Project file tree (use this exact layout)
mlops-oncology/
├── data/
│   └── breast_cancer.csv
├── artifacts/
│   └── (scaler + model pickles + plots)
├── experiments/
│   └── model_configs.json
├── scripts/
│   └── create_breast_cancer_dataset.py
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── data_preprocess.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── utils.py
│   ├── pyfunc_wrapper.py
│   └── register_pyfunc.py
├── app/
│   └── serve.py
├── monitoring/
│   └── drift_check.py
├── run_pipeline.py
├── predict.py
├── requirements.txt
├── Dockerfile
└── mlflow.db
requirements.txt
pandas
numpy
scikit-learn
mlflow
joblib
matplotlib
seaborn
fastapi
uvicorn
requests
xgboost
lightgbm
shap
streamlit
scipy
pillow
scripts/create_breast_cancer_dataset.py
# scripts/create_breast_cancer_dataset.py
import os
import pandas as pd
from sklearn.datasets import load_breast_cancer
import numpy as np

os.makedirs("data", exist_ok=True)

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
# normalize column names (no spaces)
df.columns = [c.replace(" ", "_") for c in df.columns]
df.to_csv("data/breast_cancer.csv", index=False)
print("Saved data/breast_cancer.csv")

# optional drifted file for simulation
df_drift = df.copy()
np.random.seed(42)
df_drift['mean_radius'] = df_drift['mean_radius'] + np.random.normal(0.3, 0.5, size=len(df_drift))
df_drift.to_csv("data/breast_cancer_drift.csv", index=False)
print("Saved data/breast_cancer_drift.csv")

experiments/model_configs.json
{
  "logreg": {"model_type":"logistic_regression","params":{"max_iter":500}},
  "rf": {"model_type":"random_forest","params":{"n_estimators":200,"random_state":42}},
  "xgb": {"model_type":"xgboost","params":{"n_estimators":100,"use_label_encoder":false,"eval_metric":"logloss"}}
}
src/data_ingestion.py
import pandas as pd
import os

class DataIngestion:
    def __init__(self, path="data/breast_cancer.csv"):
        self.path = path

    def load(self):
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        df = pd.read_csv(self.path)
        print(f"[DataIngestion] Loaded {self.path} shape={df.shape}")
        return df
src/data_validation.py
class DataValidation:
    def __init__(self, required_cols=None):
        self.required_cols = required_cols

    def validate(self, df):
        if self.required_cols:
            missing = [c for c in self.required_cols if c not in df.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")
        if df.isnull().sum().sum() > 0:
            print("[Validation] Warning: dataset has missing values")
        print("[Validation] OK")
        return True

src/feature_engineering.py
def add_clinical_features(df):
    # Example: add simple ratios that can be clinically plausible
    df = df.copy()
    if 'mean_perimeter' in df.columns and 'mean_area' in df.columns:
        df['perimeter_area_ratio'] = df['mean_perimeter'] / (df['mean_area'] + 1e-6)
    return df

src/data_preprocess.py
import os
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class DataPreprocess:
    def __init__(self, artifact_dir="artifacts"):
        self.artifact_dir = artifact_dir
        os.makedirs(self.artifact_dir, exist_ok=True)
        self.scaler = StandardScaler()

    def prepare(self, df, target_col="target", test_size=0.2, random_state=42):
        X = df.drop(columns=[target_col])
        y = df[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                            test_size=test_size,
                                                            random_state=random_state,
                                                            stratify=y)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test

    def save_scaler(self, path=None):
        path = path or os.path.join(self.artifact_dir, "scaler.pkl")
        with open(path, "wb") as f:
            pickle.dump(self.scaler, f)
        print(f"[Preprocess] Saved scaler at {path}")
        return path
src/utils.py
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from sklearn.metrics import confusion_matrix, roc_auc_score

def save_confusion_matrix(y_true, y_pred, labels, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path

def compute_auc(y_true, y_scores):
    try:
        return float(roc_auc_score(y_true, y_scores))
    except Exception:
        return None
src/train.py
import os
import json
import pickle
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.utils import save_confusion_matrix, save_json, compute_auc

class TrainModel:
    def __init__(self, config_path="experiments/model_configs.json", artifact_dir="artifacts"):
        self.artifact_dir = artifact_dir
        os.makedirs(self.artifact_dir, exist_ok=True)
        with open(config_path, "r") as f:
            self.configs = json.load(f)
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("oncology_breast_cancer")
        self.client = MlflowClient()

    def _get_model(self, model_type, params):
        if model_type == "logistic_regression":
            return LogisticRegression(**params)
        if model_type == "random_forest":
            return RandomForestClassifier(**params)
        if model_type == "xgboost":
            if XGBClassifier is None:
                raise ImportError("please install xgboost")
            return XGBClassifier(**params)
        raise ValueError("Unknown model")

    def train_and_log(self, X_train, y_train, X_test, y_test, feature_names=None):
        best = {"metric": -1, "run_id": None, "name": None, "model_uri": None}
        for name, cfg in self.configs.items():
            model_type = cfg["model_type"]
            params = cfg.get("params", {})
            with mlflow.start_run(run_name=name) as run:
                model = self._get_model(model_type, params)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                try:
                    probs = model.predict_proba(X_test)[:,1]
                except Exception:
                    probs = None
                acc = accuracy_score(y_test, preds)
                prec = precision_score(y_test, preds)
                rec = recall_score(y_test, preds)
                f1 = f1_score(y_test, preds)
                auc = compute_auc(y_test, probs) if probs is not None else None
                # Log params & metrics
                mlflow.log_param("model_type", model_type)
                mlflow.log_params(params)
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("precision", prec)
                mlflow.log_metric("recall", rec)
                mlflow.log_metric("f1", f1)
                if auc is not None:
                    mlflow.log_metric("auc", auc)
                # Save local model
                local_path = os.path.join(self.artifact_dir, f"{name}.pkl")
                with open(local_path, "wb") as f:
                    pickle.dump(model, f)
                # Log sklearn model to mlflow (with input_example)
                input_example = X_test[:1]
                mlflow.sklearn.log_model(sk_model=model, name=name, input_example=input_example)
                # Confusion matrix
                cm_path = os.path.join(self.artifact_dir, f"{name}_confusion.png")
                save_confusion_matrix(y_test, preds, labels=[0,1], out_path=cm_path)
                mlflow.log_artifact(cm_path)
                run_id = run.info.run_id
                model_uri = f"runs:/{run_id}/{name}"
                metric_for_selection = rec  # prefer recall for oncology (catch disease)
                if metric_for_selection > best["metric"]:
                    best = {"metric": metric_for_selection, "run_id": run_id, "name": name, "model_uri": model_uri, "local_path": local_path}
                print(f"[Train] {name} acc={acc:.3f} recall={rec:.3f} f1={f1:.3f} run_id={run_id}")
        # Register best model
        register_name = "oncology_breast_classifier"
        try:
            self.client.create_registered_model(register_name)
        except Exception:
            pass
        mv = self.client.create_model_version(name=register_name, source=best["model_uri"], run_id=best["run_id"])
        self.client.transition_model_version_stage(name=register_name, version=mv.version, stage="Production", archive_existing_versions=True)
        print(f"[Train] Registered {register_name} v{mv.version} as Production (selected by recall={best['metric']:.3f})")
        return best
src/evaluate.py
import mlflow
from sklearn.metrics import classification_report
from src.utils import save_json

def log_classification_report(y_true, y_pred, out_path="artifacts/classification_report.json"):
    report = classification_report(y_true, y_pred, output_dict=True)
    save_json(report, out_path)
    mlflow.log_artifact(out_path)
    return report
src/pyfunc_wrapper.py
import mlflow.pyfunc
import pandas as pd
import pickle

class SklearnPyfunc(mlflow.pyfunc.PythonModel):
    def __init__(self, model_path, scaler_path, feature_cols):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.feature_cols = feature_cols

    def load_context(self, context):
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(self.scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

    def predict(self, context, model_input):
        X = model_input[self.feature_cols]
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)
        return preds
src/register_pyfunc.py
import os
import shutil
import mlflow
from mlflow.tracking import MlflowClient
from src.pyfunc_wrapper import SklearnPyfunc

def register_pyfunc(sklearn_model_path="artifacts/rf.pkl", scaler_path="artifacts/scaler.pkl", feature_cols=None, register_name="oncology_breast_classifier"):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("pyfunc_wrap")
    feature_cols = feature_cols or ["mean_radius","mean_texture","mean_perimeter","mean_area"]
    pyfunc_folder = "pyfunc_artifact"
    os.makedirs(pyfunc_folder, exist_ok=True)
    shutil.copy2(sklearn_model_path, os.path.join(pyfunc_folder, os.path.basename(sklearn_model_path)))
    shutil.copy2(scaler_path, os.path.join(pyfunc_folder, os.path.basename(scaler_path)))
    pyfunc_model = SklearnPyfunc(model_path=os.path.join(pyfunc_folder, os.path.basename(sklearn_model_path)),
                                scaler_path=os.path.join(pyfunc_folder, os.path.basename(scaler_path)),
                                feature_cols=feature_cols)
    with mlflow.start_run() as run:
        mlflow.pyfunc.log_model(artifact_path="pyfunc_model", python_model=pyfunc_model, artifacts={
            "sklearn_model": os.path.join(pyfunc_folder, os.path.basename(sklearn_model_path)),
            "scaler": os.path.join(pyfunc_folder, os.path.basename(scaler_path))
        })
        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/pyfunc_model"
    client = MlflowClient()
    try:
        client.create_registered_model(register_name)
    except Exception:
        pass
    mv = client.create_model_version(name=register_name, source=model_uri, run_id=run_id)
    client.transition_model_version_stage(name=register_name, version=mv.version, stage="Production", archive_existing_versions=True)
    print(f"Registered pyfunc model {register_name} v{mv.version}")

run_pipeline.py
# run_pipeline_enhanced.py
import os
import json
import pickle
import time
import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_ingestion import DataIngestion
from src.data_validation import DataValidation
from src.feature_engineering import add_clinical_features as add_features
from src.data_preprocess import DataPreprocess
from src.train import TrainModel
from src.utils import save_confusion_matrix, save_json, compute_auc

# Additional imports for explainability & metrics
import shap
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

# call drift module (we provide an improved version)
from monitoring import drift_check

ARTIFACT_DIR = "artifacts"
MLFLOW_URI = "sqlite:///mlflow.db"
REGISTER_NAME = "oncology_breast_classifier"

def compute_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0

def compute_ppv(y_true, y_pred):
    # PPV is same as precision for positive class
    return precision_score(y_true, y_pred)

def compute_npv(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fn) if (tn + fn) > 0 else 0.0

def save_shap_artifacts(model, X_train, feature_names, out_dir=ARTIFACT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    # create a small background sample for explainer
    background = X_train[np.random.choice(X_train.shape[0], min(50, X_train.shape[0]), replace=False)]
    try:
        explainer = shap.Explainer(model, background, feature_names=feature_names)
        shap_values = explainer(X_train[:200])  # sample
    except Exception as e:
        # fallback to KernelExplainer for sklearn models (slower)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_train[:100])
        # shap_values may be list (for multiclass). Wrap for saving plots.
    # Summary plot
    try:
        plt.figure(figsize=(8,6))
        shap.summary_plot(shap_values, features=X_train[:200], feature_names=feature_names, show=False)
        fp = os.path.join(out_dir, "shap_summary.png")
        plt.tight_layout()
        plt.savefig(fp)
        plt.close()
    except Exception as e:
        print("Warning saving shap summary:", e)
        fp = None
    # Beeswarm (if available)
    try:
        plt.figure(figsize=(8,6))
        shap.plots.beeswarm(shap_values, show=False)
        bp = os.path.join(out_dir, "shap_beeswarm.png")
        plt.tight_layout()
        plt.savefig(bp)
        plt.close()
    except Exception:
        bp = None
    # Save a basic HTML explanation (if shap has html support)
    try:
        html_path = os.path.join(out_dir, "shap_summary.html")
        shap_values_html = shap.plots._waterfall.waterfall_legacy(shap_values[0], max_display=15, show=False)  # may be experimental
        # If the above is not available or errors, skip HTML saving
        # (Keeping this tolerant across environments)
    except Exception:
        html_path = None
    return {"shap_summary": fp, "shap_beeswarm": bp, "shap_html": html_path}

def main(data_path="data/breast_cancer.csv"):
    print("=== Enhanced pipeline start ===")
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("oncology_breast_cancer_enhanced")

    # Ingest & validate
    df = DataIngestion(path=data_path).load()
    DataValidation(required_cols=list(df.columns)).validate(df)

    # Features
    df_fe = add_features(df)
    feature_cols = list(df_fe.drop(columns=["target"]).columns)

    # Preprocess
    pre = DataPreprocess(artifact_dir=ARTIFACT_DIR)
    X_train, X_test, y_train, y_test = pre.prepare(df_fe, target_col="target")
    scaler_path = pre.save_scaler()

    # Training (existing module)
    trainer = TrainModel(config_path="experiments/model_configs.json", artifact_dir=ARTIFACT_DIR)
    best = trainer.train_and_log(X_train, y_train, X_test, y_test, feature_names=feature_cols)
    print("Selected best:", best)

    # Load best local model (trainer returns local_path)
    best_local = best.get("local_path")
    if not best_local or not os.path.exists(best_local):
        print("Best local model not found, attempting to fetch from model_uri")
        # try to download via mlflow if model_uri present
        model_uri = best.get("model_uri")
        if model_uri:
            local_dir = os.path.join(ARTIFACT_DIR, "best_model_download")
            os.makedirs(local_dir, exist_ok=True)
            local_path = mlflow.artifacts.download_artifacts(model_uri)
            best_local = local_path
    if not best_local:
        raise RuntimeError("Could not locate best model for explainability")

    with open(best_local, "rb") as f:
        model = pickle.load(f)

    # Attach governance tags for the selected run (so audit shows reason)
    selected_run = best.get("run_id")
    if selected_run:
        client = mlflow.tracking.MlflowClient()
        client.set_tag(selected_run, "risk_category", "oncology_diagnosis")
        client.set_tag(selected_run, "regulation_required", "FDA_SaMD")
        client.set_tag(selected_run, "explainability", "SHAP")
        client.set_tag(selected_run, "data_version", "v1.0")
        client.set_tag(selected_run, "model_owner", "clinical_ai_team")

    # Now evaluate and log additional clinical metrics and artifacts
    preds = model.predict(X_test)
    try:
        probs = model.predict_proba(X_test)[:,1]
    except Exception:
        probs = None

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)         # sensitivity
    f1 = f1_score(y_test, preds)
    auc = compute_auc(y_test, probs) if probs is not None else None
    spec = compute_specificity(y_test, preds)
    ppv = compute_ppv(y_test, preds)
    npv = compute_npv(y_test, preds)

    # Save / log classification report
    from sklearn.metrics import classification_report
    report = classification_report(y_test, preds, output_dict=True)
    report_path = os.path.join(ARTIFACT_DIR, "classification_report.json")
    save_json(report, report_path)

    # Save confusion matrix image
    cm_path = os.path.join(ARTIFACT_DIR, "best_confusion.png")
    save_confusion_matrix(y_test, preds, labels=[0,1], out_path=cm_path)

    # Log metrics & artifacts to MLflow under a short 'postprocessing' run
    with mlflow.start_run(run_name="postprocessing", nested=True) as run:
        mlflow.log_metric("accuracy", float(acc))
        mlflow.log_metric("precision", float(prec))
        mlflow.log_metric("recall_sensitivity", float(rec))
        mlflow.log_metric("specificity", float(spec))
        mlflow.log_metric("ppv", float(ppv))
        mlflow.log_metric("npv", float(npv))
        if auc is not None:
            mlflow.log_metric("auc", float(auc))
        mlflow.log_metric("f1", float(f1))
        mlflow.log_artifact(report_path)
        mlflow.log_artifact(cm_path)

        # Save model size & training duration metadata (if run info available)
        try:
            model_size_mb = os.path.getsize(best_local) / (1024 * 1024)
            mlflow.log_metric("model_size_mb", float(model_size_mb))
        except Exception:
            pass

    # --- Explainability (SHAP) ---
    try:
        shap_out = save_shap_artifacts(model, X_train, feature_cols, out_dir=ARTIFACT_DIR)
        with mlflow.start_run(run_name="explainability", nested=True):
            for k, v in shap_out.items():
                if v and os.path.exists(v):
                    mlflow.log_artifact(v, artifact_path="shap")
    except Exception as e:
        print("SHAP generation failed:", e)

    # --- Drift check (call the monitoring module) ---
    try:
        print("Running drift check...")
        drift_report = drift_check.main(base_path="data/breast_cancer.csv",
                                        cur_path="data/breast_cancer_drift.csv",
                                        out_dir=os.path.join(ARTIFACT_DIR, "drift"))
        # drift_report is a dict with paths & metrics
        with mlflow.start_run(run_name="drift_summary", nested=True):
            for k, v in drift_report.get("metrics", {}).items():
                mlflow.log_metric(k, float(v))
            # log artifacts (plots / json)
            for p in drift_report.get("artifacts", []):
                if os.path.exists(p):
                    mlflow.log_artifact(p, artifact_path="drift")
    except Exception as e:
        print("Warning: drift check failed:", e)

    print("=== Enhanced pipeline done ===")

if __name__ == "__main__":
    main()

app/serve.py (FastAPI)
import mlflow
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import uvicorn

app = FastAPI()
MODEL_URI = "models:/oncology_breast_classifier/Production"
model = mlflow.pyfunc.load_model(MODEL_URI)

class InputItem(BaseModel):
    # list commonly required features (shortened)
    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float

@app.post("/predict")
def predict(item: InputItem):
    df = pd.DataFrame([item.dict()])
    res = model.predict(df)
    return {"prediction": int(res[0])}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

predict.py (quick local test)
import mlflow
import pandas as pd

model = mlflow.pyfunc.load_model("models:/oncology_breast_classifier/Production")
sample = pd.DataFrame([{
    "mean_radius": 14.0, "mean_texture": 20.0, "mean_perimeter": 90.0, "mean_area": 600.0
}])
print("Prediction:", model.predict(sample))

monitoring/drift_check.py
# monitoring/drift_check.py
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

MLFLOW_URI = "sqlite:///mlflow.db"

def psi(expected_array, actual_array, buckets=10):
    """Population Stability Index (PSI) implementation."""
    def _breakpoints(arr, n):
        return np.percentile(arr, np.linspace(0, 100, n+1))
    expected = np.array(expected_array)
    actual = np.array(actual_array)
    # If constant arrays, handle gracefully
    if np.all(expected == expected[0]) or np.all(actual == actual[0]):
        return float("nan")
    breaks = _breakpoints(expected, buckets)
    expected_perc = np.histogram(expected, bins=breaks)[0] / len(expected)
    actual_perc = np.histogram(actual, bins=breaks)[0] / len(actual)
    # avoid zeros by small value
    eps = 1e-6
    expected_perc = np.where(expected_perc == 0, eps, expected_perc)
    actual_perc = np.where(actual_perc == 0, eps, actual_perc)
    psi_vals = (expected_perc - actual_perc) * np.log(expected_perc / actual_perc)
    return float(np.sum(psi_vals))

def compute_ks(col, base_series, cur_series):
    """Two-sample KS test for distributions."""
    try:
        stat, pvalue = stats.ks_2samp(base_series, cur_series)
        return {"ks_stat": float(stat), "ks_pvalue": float(pvalue)}
    except Exception:
        return {"ks_stat": None, "ks_pvalue": None}

def plot_distribution(col, base_series, cur_series, out_path):
    plt.figure(figsize=(6,4))
    plt.hist(base_series, bins=30, alpha=0.6, label="base", density=True)
    plt.hist(cur_series, bins=30, alpha=0.6, label="current", density=True)
    plt.title(f"Distribution comparison: {col}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path

def main(base_path="data/breast_cancer.csv", cur_path="data/breast_cancer_drift.csv", out_dir="artifacts/drift"):
    os.makedirs(out_dir, exist_ok=True)
    base = pd.read_csv(base_path)
    cur = pd.read_csv(cur_path)
    numeric_cols = base.select_dtypes(include=[np.number]).columns.tolist()
    metrics = {}
    artifacts = []
    results = {}
    for col in numeric_cols:
        base_series = base[col].dropna()
        cur_series = cur[col].dropna()
        if len(base_series) < 10 or len(cur_series) < 10:
            continue
        # PSI
        try:
            col_psi = psi(base_series.values, cur_series.values, buckets=10)
        except Exception:
            col_psi = None
        # KS
        ks = compute_ks(col, base_series, cur_series)
        metrics[f"psi_{col}"] = col_psi if col_psi is not None else float("nan")
        metrics[f"ks_{col}_stat"] = ks.get("ks_stat")
        metrics[f"ks_{col}_pvalue"] = ks.get("ks_pvalue")
        results[col] = {"psi": col_psi, "ks_stat": ks.get("ks_stat"), "ks_pvalue": ks.get("ks_pvalue")}
        # plot
        try:
            p = os.path.join(out_dir, f"{col}_dist.png")
            plot_distribution(col, base_series, cur_series, p)
            artifacts.append(p)
        except Exception:
            pass

    # Save a JSON summary
    summary_path = os.path.join(out_dir, "drift_summary.json")
    with open(summary_path, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2)
    artifacts.append(summary_path)

    # Also produce a simple top-drift csv
    top = []
    for c, r in results.items():
        psi_v = r.get("psi")
        ks_v = r.get("ks_stat")
        top.append((c, psi_v if psi_v is not None else 0.0, ks_v if ks_v is not None else 0.0))
    top_sorted = sorted(top, key=lambda x: (abs(x[1]) if x[1] is not None else 0.0), reverse=True)[:10]
    top_df = pd.DataFrame(top_sorted, columns=["column","psi","ks_stat"])
    top_csv = os.path.join(out_dir, "top_drift.csv")
    top_df.to_csv(top_csv, index=False)
    artifacts.append(top_csv)

    return {"metrics": metrics, "artifacts": artifacts}

app/ui_streamlit.py (Streamlit dashboard)
# app/ui_streamlit.py
import os
import json
import streamlit as st
import pandas as pd
from PIL import Image
import requests

st.set_page_config(page_title="Oncology MLOps Dashboard", layout="wide")

ARTIFACT_DIR = "artifacts"
DRIFT_DIR = os.path.join(ARTIFACT_DIR, "drift")

st.title("Oncology MLOps — DevOps-friendly Dashboard")

tabs = st.tabs(["Overview / Metrics", "Explainability (SHAP)", "Drift", "Inference"])

with tabs[0]:
    st.header("Model Metrics (from artifacts / mlflow exported files)")
    # Try to load classification report
    report_path = os.path.join(ARTIFACT_DIR, "classification_report.json")
    if os.path.exists(report_path):
        report = json.load(open(report_path))
        st.subheader("Classification Report (test set)")
        df = pd.DataFrame(report).T
        st.dataframe(df)
    else:
        st.info("classification_report.json not found in artifacts/ — run pipeline first.")

    st.subheader("Confusion matrix")
    cm_path = os.path.join(ARTIFACT_DIR, "best_confusion.png")
    if os.path.exists(cm_path):
        st.image(cm_path, caption="Confusion matrix", use_column_width=True)
    else:
        st.info("Confusion image not found.")

    st.subheader("Quick metrics")
    # Metrics file or mlflow read could be added; for now approximate from class report
    if os.path.exists(report_path):
        precision = report.get("1", {}).get("precision")
        recall = report.get("1", {}).get("recall")
        f1 = report.get("1", {}).get("f1-score")
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision (positive)", f"{precision:.3f}" if precision else "N/A")
        col2.metric("Recall / Sensitivity", f"{recall:.3f}" if recall else "N/A")
        col3.metric("F1 (positive)", f"{f1:.3f}" if f1 else "N/A")
    else:
        st.write("Run pipeline to populate metrics.")

with tabs[1]:
    st.header("Explainability (SHAP)")
    summary = os.path.join(ARTIFACT_DIR, "shap_summary.png")
    beeswarm = os.path.join(ARTIFACT_DIR, "shap_beeswarm.png")
    if os.path.exists(summary):
        st.image(summary, caption="SHAP summary", use_column_width=True)
    else:
        st.info("SHAP summary not found — run pipeline to produce SHAP artifacts.")
    if os.path.exists(beeswarm):
        st.image(beeswarm, caption="SHAP beeswarm", use_column_width=True)

with tabs[2]:
    st.header("Drift")
    drift_json = os.path.join(DRIFT_DIR, "drift_summary.json")
    drift_top = os.path.join(DRIFT_DIR, "top_drift.csv")
    if os.path.exists(drift_json):
        data = json.load(open(drift_json))
        st.subheader("Drift metrics (psi / ks)")
        # Show top numeric columns and their psi/ks
        results = data.get("results", {})
        df = pd.DataFrame([
            {"column": k, "psi": v.get("psi"), "ks_stat": v.get("ks_stat"), "ks_pvalue": v.get("ks_pvalue")}
            for k, v in results.items()
        ])
        st.dataframe(df.sort_values(by="psi", ascending=False).reset_index(drop=True))
    else:
        st.info("No drift summary found. Run monitoring/drift_check.py or run pipeline_enhanced.")

    st.subheader("Plots")
    if os.path.exists(DRIFT_DIR):
        imgs = [p for p in os.listdir(DRIFT_DIR) if p.endswith("_dist.png")]
        for im in imgs:
            st.image(os.path.join(DRIFT_DIR, im), caption=im)

with tabs[3]:
    st.header("Inference / Test predictions")
    st.write("Send a test request to your local model serving endpoint.")
    api_url = st.text_input("Model endpoint (POST)", value="http://127.0.0.1:8000/predict")
    mean_radius = st.number_input("mean_radius", value=14.0, step=0.1)
    mean_texture = st.number_input("mean_texture", value=20.0, step=0.1)
    mean_perimeter = st.number_input("mean_perimeter", value=90.0, step=0.1)
    mean_area = st.number_input("mean_area", value=600.0, step=0.1)
    if st.button("Predict"):
        payload = {
            "mean_radius": float(mean_radius),
            "mean_texture": float(mean_texture),
            "mean_perimeter": float(mean_perimeter),
            "mean_area": float(mean_area)
        }
        try:
            r = requests.post(api_url, json=payload, timeout=10)
            r.raise_for_status()
            st.success(r.json())
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.info("If serving with mlflow serve, ensure route expects the same payload; or use fastapi app.")

st.sidebar.markdown("**Run order:**\n1. python run_pipeline_enhanced.py\n2. mlflow ui (to inspect runs)\n3. python src/register_pyfunc.py ...\n4. serve model\n5. streamlit run app/ui_streamlit.py")
Dockerfile (serve pyfunc via FastAPI)
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
CMD ["uvicorn", "app.serve:app", "--host", "0.0.0.0", "--port", "8000"]

CI (GitHub Actions) — minimal
.github/workflows/mlops_pipeline.yml
name: mlops-ci
on: [push]
jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v4
        with: python-version: "3.10"
      - name: Install deps
        run: pip install -r requirements.txt
      - name: Create data
        run: python scripts/create_breast_cancer_dataset.py
      - name: Run pipeline
        run: python run_pipeline.py

Instructor Theory & Speaking Notes (tailored to oncology)
Learning objectives (speak):
•	Why MLOps is mission-critical in clinical AI (traceability, reproducibility, safety)
•	How experiment tracking + registry enable model governance
•	How clinical metrics differ: prioritize recall/sensitivity to avoid missed cancers
•	How to demonstrate retraining based on drift and evidence updates
Key talking points:
•	Show MLflow UI: experiment, runs, params, metrics (include recall/precision/AUC), artifacts (model, confusion matrix)
•	Emphasize reproducibility: mlflow.db + artifacts + input_example + conda/requirements
•	Governance: promote version to Staging → QA → Production (simulated with MLflow registry)
•	Explain audit trail: run IDs, who ran them (tagging), timestamps, code hashes (you can add git commit tags)
•	Clinical caution: discuss bias, fairness, and PHI handling (stress no PHI in demo, but real projects must anonymize + control access)
•	Evaluation: show why recall prioritized; show confusion matrix and per-class metrics
•	Monitoring: log drift metric; show how drift triggers retraining; propose thresholds for alerts

MLflow checklist for participants (healthcare emphasis)
•	Experiment name: oncology_breast_cancer
•	Runs: open most recent, view params & metrics (accuracy, recall, precision, f1, auc)
•	Artifacts: open model/MLmodel, confusion.png — discuss implications for FN/FPos
•	Compare runs: show how hyperparams change recall/precision tradeoff
•	Model registry: show versions & Production stage (explain governance)
Homework suggestions (healthcare)
1.	Add class weighting or threshold tuning to improve recall; log it.
2.	Implement a pyfunc wrapper that returns predict_proba and risk score.
3.	Add simulated patient covariate shift (e.g., older/younger cohort) and run drift_check to show impact.
4.	Create a short README that documents the model selection decision and clinical implications.
Ethics & Compliance note to say out loud
•	"This demo uses public, de-identified data. Real patient data requires HIPAA/GDPR compliance, governance, role-based access, encryption, and clinical validation. Models affecting care must be audited and monitored continuously."

