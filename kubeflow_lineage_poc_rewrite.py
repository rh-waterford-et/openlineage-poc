"""
Churn Prediction ML Pipeline — using kubeflow-lineage library.

End-to-end data lineage for ML workflow in Kubeflow:
- OpenLineage events to Marquez
- MLflow for params, metrics, tags (pipeline-run-id, step-name, openlineage-run-id)
- Minimal code via kubeflow-lineage Pipeline and Dataset

Stages: Data Ingestion → Preprocessing → Feature Engineering → Train/Test Split
       → Model Training → Evaluation → Model Registration
"""

import os
import sys

# When run from repo root (data/), ensure the installable package is found
# so "kubeflow_lineage" resolves to kubeflow_lineage/kubeflow_lineage/
_script_dir = os.path.dirname(os.path.abspath(__file__))
_src = os.path.join(_script_dir, "kubeflow_lineage")
if os.path.isdir(_src) and _src not in sys.path:
    sys.path.insert(0, _src)

import requests
import mlflow
from kubeflow_lineage import Pipeline, Dataset

# Configuration (override with env: MARQUEZ_URL, MLFLOW_TRACKING_URI)
# If port 5000 is in use, start MLflow on another port, e.g.:
#   mlflow server --host 0.0.0.0 --port 5003
#   MLFLOW_TRACKING_URI=http://localhost:5003 python3 kubeflow_lineage_poc_rewrite.py
MARQUEZ_URL = os.environ.get("MARQUEZ_URL", "http://localhost:5001")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5004")


def define_datasets():
    """Define all pipeline datasets (inputs/outputs) with optional schemas."""
    return {
        "raw_customers": Dataset(
            "s3://data-lake/raw/customers",
            schema_fields=[
                {"name": "customer_id", "type": "STRING"},
                {"name": "name", "type": "STRING"},
                {"name": "email", "type": "STRING"},
                {"name": "created_at", "type": "TIMESTAMP"},
            ],
        ),
        "raw_transactions": Dataset(
            "s3://data-lake/raw/transactions",
            schema_fields=[
                {"name": "transaction_id", "type": "STRING"},
                {"name": "customer_id", "type": "STRING"},
                {"name": "amount", "type": "DOUBLE"},
                {"name": "timestamp", "type": "TIMESTAMP"},
                {"name": "category", "type": "STRING"},
            ],
        ),
        "cleaned_data": Dataset(
            "s3://data-lake/processed/cleaned_merged_data",
            schema_fields=[
                {"name": "customer_id", "type": "STRING"},
                {"name": "total_transactions", "type": "INTEGER"},
                {"name": "total_amount", "type": "DOUBLE"},
                {"name": "avg_amount", "type": "DOUBLE"},
                {"name": "days_since_signup", "type": "INTEGER"},
            ],
        ),
        "feature_set": Dataset(
            "feast://feature-store/customer_features_v1",
            schema_fields=[
                {"name": "customer_id", "type": "STRING"},
                {"name": "feature_total_spend", "type": "DOUBLE"},
                {"name": "feature_avg_transaction", "type": "DOUBLE"},
                {"name": "feature_transaction_count", "type": "INTEGER"},
                {"name": "feature_days_active", "type": "INTEGER"},
                {"name": "feature_spend_velocity", "type": "DOUBLE"},
            ],
        ),
        "train_set": Dataset(
            "s3://ml-datasets/churn_prediction/train",
            schema_fields=[
                {"name": "features", "type": "ARRAY<DOUBLE>"},
                {"name": "label", "type": "INTEGER"},
            ],
        ),
        "test_set": Dataset(
            "s3://ml-datasets/churn_prediction/test",
            schema_fields=[
                {"name": "features", "type": "ARRAY<DOUBLE>"},
                {"name": "label", "type": "INTEGER"},
            ],
        ),
        "trained_model": Dataset(
            "s3://ml-models/churn_predictor/model.pkl",
            facets={
                "dataSource": {
                    "_producer": "https://github.com/kubeflow/pipelines",
                    "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/DataSourceDatasetFacet.json",
                    "name": "MLflow Model Registry",
                    "uri": "mlflow://models/churn_predictor",
                }
            },
        ),
        "evaluation_metrics": Dataset(
            "s3://ml-metrics/churn_predictor/evaluation_results",
            schema_fields=[
                {"name": "accuracy", "type": "DOUBLE"},
                {"name": "precision", "type": "DOUBLE"},
                {"name": "recall", "type": "DOUBLE"},
                {"name": "f1_score", "type": "DOUBLE"},
                {"name": "auc_roc", "type": "DOUBLE"},
            ],
        ),
        "registered_model": Dataset(
            "mlflow://model-registry/churn_predictor_production",
            facets={
                "version": {
                    "_producer": "https://github.com/kubeflow/pipelines",
                    "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/DatasetVersionDatasetFacet.json",
                    "datasetVersion": "v1.0.0",
                }
            },
        ),
    }


def check_services():
    """Check if Marquez and MLflow are reachable."""
    print("Checking services...")
    marquez_ok = False
    try:
        resp = requests.get(f"{MARQUEZ_URL}/api/v1/namespaces", timeout=5)
        if resp.status_code == 200:
            print(f"  ✓ Marquez ({MARQUEZ_URL}): OK")
            marquez_ok = True
    except Exception:
        print(f"  ✗ Marquez ({MARQUEZ_URL}): NOT RUNNING")
        print("    → Start Marquez: docker-compose up -d marquez")

    mlflow_ok = False
    try:
        # Use MLflow client so the correct API request format is always used
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        client.search_experiments(max_results=1)
        print(f"  ✓ MLflow ({MLFLOW_TRACKING_URI}): OK")
        mlflow_ok = True
    except Exception as e:
        print(f"  ✗ MLflow ({MLFLOW_TRACKING_URI}): NOT REACHABLE — {e}")
        print("    → Start MLflow: mlflow server --host 0.0.0.0 --port 5004")
        print("    → Then run: python3 kubeflow_lineage_poc_rewrite.py")

    return mlflow_ok, marquez_ok


def main():
    print("\n" + "█" * 60)
    print("  END-TO-END DATA LINEAGE (kubeflow-lineage library)")
    print("  Kubeflow + MLflow + OpenLineage + Marquez")
    print("█" * 60 + "\n")

    mlflow_ok, marquez_ok = check_services()

    if not mlflow_ok:
        print("\n⚠️  MLflow is required. Please start it first.")
        return

    if not marquez_ok:
        print("\n⚠️  Marquez is not running. Lineage events will be skipped.")
        print("    The pipeline will still run and log to MLflow.\n")

    datasets = define_datasets()
    pipeline = Pipeline(
        pipeline_name="ml-training-pipeline",
        marquez_url=MARQUEZ_URL,
        mlflow_tracking_uri=MLFLOW_TRACKING_URI,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("kubeflow-churn-prediction")

    with mlflow.start_run(run_name="kubeflow-pipeline-run"):
        pipeline_inputs = [datasets["raw_customers"], datasets["raw_transactions"]]
        pipeline_outputs = [datasets["registered_model"]]

        pipeline.start_pipeline(pipeline_inputs=pipeline_inputs)

        pipeline.run_step(
            step_name="data-ingestion",
            job_name="kubeflow-data-ingestion",
            inputs=[datasets["raw_customers"], datasets["raw_transactions"]],
            outputs=[datasets["cleaned_data"]],
            mlflow_params={
                "source_format": "parquet",
                "deduplication": True,
                "null_handling": "drop",
            },
            mlflow_metrics={
                "rows_ingested": 150000,
                "rows_after_cleaning": 145000,
                "null_ratio": 0.033,
            },
        )

        pipeline.run_step(
            step_name="feature-engineering",
            job_name="kubeflow-feature-engineering",
            inputs=[datasets["cleaned_data"]],
            outputs=[datasets["feature_set"]],
            mlflow_params={
                "feature_count": 5,
                "normalization": "standard",
                "encoding": "label",
            },
            mlflow_metrics={
                "features_generated": 5,
                "feature_importance_max": 0.342,
            },
        )

        pipeline.run_step(
            step_name="train-test-split",
            job_name="kubeflow-data-split",
            inputs=[datasets["feature_set"]],
            outputs=[datasets["train_set"], datasets["test_set"]],
            mlflow_params={
                "test_size": 0.2,
                "random_state": 42,
                "stratify": True,
            },
            mlflow_metrics={
                "train_samples": 116000,
                "test_samples": 29000,
                "class_balance_train": 0.85,
            },
        )

        pipeline.run_step(
            step_name="model-training",
            job_name="kubeflow-model-training",
            inputs=[datasets["train_set"]],
            outputs=[datasets["trained_model"]],
            mlflow_params={
                "model_type": "XGBoost",
                "learning_rate": 0.1,
                "max_depth": 6,
                "n_estimators": 100,
                "early_stopping_rounds": 10,
            },
            mlflow_metrics={
                "training_time_seconds": 45.2,
                "train_accuracy": 0.923,
                "train_loss": 0.187,
            },
            duration=1.0,
        )

        pipeline.run_step(
            step_name="model-evaluation",
            job_name="kubeflow-model-evaluation",
            inputs=[datasets["trained_model"], datasets["test_set"]],
            outputs=[datasets["evaluation_metrics"]],
            mlflow_params={
                "evaluation_dataset": "test_set",
                "threshold": 0.5,
            },
            mlflow_metrics={
                "test_accuracy": 0.891,
                "test_precision": 0.872,
                "test_recall": 0.856,
                "test_f1": 0.864,
                "test_auc_roc": 0.912,
            },
        )

        pipeline.run_step(
            step_name="model-registration",
            job_name="kubeflow-model-registration",
            inputs=[datasets["trained_model"], datasets["evaluation_metrics"]],
            outputs=[datasets["registered_model"]],
            mlflow_params={
                "model_name": "churn_predictor",
                "stage": "Production",
                "version": "1.0.0",
            },
            mlflow_metrics={
                "model_size_mb": 12.4,
                "inference_latency_ms": 2.3,
            },
        )

        pipeline.end_pipeline(
            pipeline_inputs=pipeline_inputs,
            pipeline_outputs=pipeline_outputs,
        )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)

    print(f"\n📊 View Results:")
    print(f"   MLflow UI: {MLFLOW_TRACKING_URI}")
    print(f"   → Experiment: 'kubeflow-churn-prediction'")

    if marquez_ok:
        print(f"\n🔗 View Lineage in Marquez:")
        print(f"   Marquez UI: {MARQUEZ_URL}")
        print(f"   → Namespace: 'kubeflow-ml-pipeline'")
        print(f"   → Pipeline Job: 'ml-training-pipeline'")
        print(f"\n📈 Lineage Graph shows:")
        print(f"   • Data flow: raw data → preprocessing → features → model")
        print(f"   • 6 pipeline steps with parent-child relationships")
        print(f"   • Input/output datasets at each stage")
        print(f"   • Schema information for data quality tracking")

    print(f"\n🔑 Pipeline Run ID: {pipeline.pipeline_run_id}")


if __name__ == "__main__":
    main()
