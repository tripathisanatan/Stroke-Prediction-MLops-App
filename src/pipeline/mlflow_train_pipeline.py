# src/pipeline/mlflow_train_pipeline.py
import os
import sys
import time
import pickle

# Ensure project root is on the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from src.utils import load_object
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

# ==================== CONFIG ====================
EXPERIMENT_NAME       = os.environ.get("MLFLOW_EXPERIMENT_NAME", "stroke-prediction")
TRACKING_URI          = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
REGISTERED_MODEL_NAME = os.environ.get("MLFLOW_REGISTERED_MODEL", "Stroke-Risk-Model")
AUTO_STAGE            = os.environ.get("MLFLOW_AUTO_STAGE", "Production")  # "", "Staging", "Production"

ARTIFACT_DIR          = "artifacts"
MODEL_PKL             = os.path.join(ARTIFACT_DIR, "model.pkl")
PREPROC_PKL           = os.path.join(ARTIFACT_DIR, "preprocessor.pkl")
COMBINED_PKL          = os.path.join(ARTIFACT_DIR, "combined_model.pkl")

# =================================================

def _size(p):
    try:
        return os.path.getsize(p)
    except:
        return -1

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 STROKE PREDICTION TRAINING (MLflow, combined pipeline)")
    print("=" * 60)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    run_name = time.strftime("train_%Y-%m-%d_%H-%M-%S")

    try:
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id

            # 📥 1. Data Ingestion
            print("\n📥 Step 1: Data Ingestion…")
            t0 = time.time()
            di = DataIngestion()
            train_csv, test_csv = di.initiate_data_ingestion()
            mlflow.log_param("train_data_path", train_csv)
            mlflow.log_param("test_data_path", test_csv)
            mlflow.log_param("train_data_size_bytes", _size(train_csv))
            mlflow.log_param("test_data_size_bytes", _size(test_csv))
            mlflow.log_metric("time_data_ingestion_sec", time.time() - t0)
            print("✅ Data Ingestion done")

            # 🔄 2. Data Transformation
            print("\n🔄 Step 2: Data Transformation…")
            t0 = time.time()
            dt = DataTransformation()
            train_arr, test_arr, _ = dt.initiate_data_transformation(train_csv, test_csv)
            mlflow.log_param("train_arr_shape", str(getattr(train_arr, "shape", None)))
            mlflow.log_param("test_arr_shape", str(getattr(test_arr, "shape", None)))
            mlflow.log_metric("time_data_transformation_sec", time.time() - t0)

            if os.path.exists(PREPROC_PKL):
                mlflow.log_artifact(PREPROC_PKL)

            print("✅ Data Transformation done")

            # 🤖 3. Model Training
            print("\n🤖 Step 3: Model Training…")
            t0 = time.time()
            mt = ModelTrainer()
            roc_auc = mt.initiate_model_trainer(train_arr, test_arr)
            mlflow.log_metric("roc_auc", float(roc_auc))
            mlflow.log_metric("time_model_training_sec", time.time() - t0)

            if os.path.exists(MODEL_PKL):
                mlflow.log_artifact(MODEL_PKL)

            print(f"✅ Model training done (ROC-AUC: {roc_auc:.4f})")

            # 🧩 4. Build Combined Pipeline
            print("\n🧩 Building combined sklearn Pipeline (preprocessor → model)…")
            if not os.path.exists(PREPROC_PKL):
                raise FileNotFoundError(f"Missing {PREPROC_PKL}")
            if not os.path.exists(MODEL_PKL):
                raise FileNotFoundError(f"Missing {MODEL_PKL}")

            preproc = load_object(PREPROC_PKL)
            model = load_object(MODEL_PKL)

            combined = Pipeline(steps=[
                ("preprocessor", preproc),
                ("model", model)
            ])

            os.makedirs(ARTIFACT_DIR, exist_ok=True)
            with open(COMBINED_PKL, "wb") as f:
                pickle.dump(combined, f)

            mlflow.log_artifact(COMBINED_PKL)
            print(f"✅ Combined pipeline saved → {COMBINED_PKL}")

            # 📦 5. Log to MLflow without conda/pyenv (✅ Important)
            print("\n📦 Logging combined pipeline to MLflow (no conda env)…")
            mlflow.sklearn.log_model(
                sk_model=combined,
                artifact_path="model",
                conda_env=None  # ⬅️ disables pyenv/conda creation
            )
            print("✅ Model logged")

            # 🏷️ 6. Register and (optionally) Promote
            print(f"\n🏷️ Registering to Model Registry: {REGISTERED_MODEL_NAME}")
            registered = mlflow.register_model(
                model_uri=f"runs:/{run_id}/model",
                name=REGISTERED_MODEL_NAME
            )
            version = int(registered.version)
            print(f"✅ Registered version: v{version}")

            if AUTO_STAGE:
                print(f"🚀 Promoting v{version} → {AUTO_STAGE}")
                client = MlflowClient(tracking_uri=TRACKING_URI)
                client.transition_model_version_stage(
                    name=REGISTERED_MODEL_NAME,
                    version=version,
                    stage=AUTO_STAGE,
                    archive_existing_versions=True
                )
                print("✅ Promotion complete")

            print("\n🎉 DONE: Combined pipeline logged, registered, and staged")
            print(f"🧪 Run ID: {run_id}")
            print(f"📚 Model: {REGISTERED_MODEL_NAME} v{version}  (stage: {AUTO_STAGE or 'none'})")
            print(f"🔎 MLflow UI: {TRACKING_URI}")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback; traceback.print_exc()
        try:
            mlflow.set_tag("run_status", "FAILED")
        except:
            pass
        sys.exit(1)
