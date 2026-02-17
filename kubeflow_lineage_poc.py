"""
Proof-of-Concept: End-to-End Data Lineage for ML Workflow in Kubeflow
Using MLflow for experiment tracking and OpenLineage standard for lineage
Visualization via Marquez UI

This simulates a typical Kubeflow pipeline with the following stages:
1. Data Ingestion
2. Data Preprocessing  
3. Feature Engineering
4. Model Training
5. Model Evaluation
6. Model Registration
"""

import requests
import mlflow
import uuid
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

# Configuration
MARQUEZ_URL = "http://localhost:5001"  # Marquez API
MLFLOW_TRACKING_URI = "http://localhost:5000"  # MLflow server

# OpenLineage namespace for Kubeflow
KUBEFLOW_NAMESPACE = "kubeflow-ml-pipeline"
PRODUCER = "https://github.com/kubeflow/pipelines"


class OpenLineageClient:
    """Client for emitting OpenLineage events to Marquez"""
    
    def __init__(self, marquez_url: str):
        self.marquez_url = marquez_url
        self.available = self._check_connection()
    
    def _check_connection(self) -> bool:
        """Check if Marquez is available"""
        try:
            resp = requests.get(f"{self.marquez_url}/api/v1/namespaces", timeout=5)
            return resp.status_code == 200
        except:
            return False
    
    def emit(self, event: dict) -> bool:
        """Send OpenLineage event to Marquez"""
        if not self.available:
            return False
        try:
            resp = requests.post(
                f"{self.marquez_url}/api/v1/lineage",
                json=event,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            if resp.status_code == 201:
                print(f"    ✓ Lineage event sent: {event['eventType']}")
                return True
            else:
                print(f"    ✗ Marquez error: {resp.status_code} - {resp.text}")
                return False
        except Exception as e:
            print(f"    ✗ Failed to emit event: {e}")
            return False


class DatasetBuilder:
    """Builder for OpenLineage dataset definitions"""
    
    @staticmethod
    def create(namespace: str, name: str, schema_fields: Optional[List[Dict]] = None, 
               facets: Optional[Dict] = None) -> Dict:
        """Create a dataset definition with optional schema"""
        dataset = {
            "namespace": namespace,
            "name": name,
            "facets": facets or {}
        }
        
        if schema_fields:
            dataset["facets"]["schema"] = {
                "_producer": PRODUCER,
                "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/SchemaDatasetFacet.json",
                "fields": schema_fields
            }
        
        return dataset


class RunEventBuilder:
    """Builder for OpenLineage run events"""
    
    @staticmethod
    def create(event_type: str, run_id: str, job_name: str, 
               inputs: List[Dict], outputs: List[Dict],
               parent_run_id: Optional[str] = None) -> Dict:
        """Build an OpenLineage RunEvent"""
        event = {
            "eventType": event_type,
            "eventTime": datetime.now(timezone.utc).isoformat(),
            "run": {
                "runId": run_id,
                "facets": {}
            },
            "job": {
                "namespace": KUBEFLOW_NAMESPACE,
                "name": job_name,
                "facets": {
                    "jobType": {
                        "_producer": PRODUCER,
                        "_schemaURL": "https://openlineage.io/spec/facets/2-0-0/JobTypeJobFacet.json",
                        "processingType": "BATCH",
                        "integration": "KUBEFLOW",
                        "jobType": "TASK"
                    }
                }
            },
            "inputs": inputs,
            "outputs": outputs,
            "producer": PRODUCER,
            "schemaURL": "https://openlineage.io/spec/2-0-0/OpenLineage.json#/definitions/RunEvent"
        }
        
        # Add parent run facet for pipeline hierarchy
        if parent_run_id:
            event["run"]["facets"]["parent"] = {
                "_producer": PRODUCER,
                "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/ParentRunFacet.json",
                "run": {"runId": parent_run_id},
                "job": {"namespace": KUBEFLOW_NAMESPACE, "name": "ml-training-pipeline"}
            }
        
        return event


class KubeflowPipelineSimulator:
    """Simulates a Kubeflow ML pipeline with full lineage tracking"""
    
    def __init__(self, ol_client: OpenLineageClient):
        self.ol_client = ol_client
        self.pipeline_run_id = str(uuid.uuid4())
        self.datasets = self._define_datasets()
    
    def _define_datasets(self) -> Dict[str, Dict]:
        """Define all datasets in the pipeline"""
        return {
            # Raw data sources
            "raw_customers": DatasetBuilder.create(
                namespace="s3://data-lake",
                name="raw/customers",
                schema_fields=[
                    {"name": "customer_id", "type": "STRING"},
                    {"name": "name", "type": "STRING"},
                    {"name": "email", "type": "STRING"},
                    {"name": "created_at", "type": "TIMESTAMP"}
                ]
            ),
            "raw_transactions": DatasetBuilder.create(
                namespace="s3://data-lake",
                name="raw/transactions",
                schema_fields=[
                    {"name": "transaction_id", "type": "STRING"},
                    {"name": "customer_id", "type": "STRING"},
                    {"name": "amount", "type": "DOUBLE"},
                    {"name": "timestamp", "type": "TIMESTAMP"},
                    {"name": "category", "type": "STRING"}
                ]
            ),
            # Preprocessed data
            "cleaned_data": DatasetBuilder.create(
                namespace="s3://data-lake",
                name="processed/cleaned_merged_data",
                schema_fields=[
                    {"name": "customer_id", "type": "STRING"},
                    {"name": "total_transactions", "type": "INTEGER"},
                    {"name": "total_amount", "type": "DOUBLE"},
                    {"name": "avg_amount", "type": "DOUBLE"},
                    {"name": "days_since_signup", "type": "INTEGER"}
                ]
            ),
            # Feature store
            "feature_set": DatasetBuilder.create(
                namespace="feast://feature-store",
                name="customer_features_v1",
                schema_fields=[
                    {"name": "customer_id", "type": "STRING"},
                    {"name": "feature_total_spend", "type": "DOUBLE"},
                    {"name": "feature_avg_transaction", "type": "DOUBLE"},
                    {"name": "feature_transaction_count", "type": "INTEGER"},
                    {"name": "feature_days_active", "type": "INTEGER"},
                    {"name": "feature_spend_velocity", "type": "DOUBLE"}
                ]
            ),
            # Training datasets
            "train_set": DatasetBuilder.create(
                namespace="s3://ml-datasets",
                name="churn_prediction/train",
                schema_fields=[
                    {"name": "features", "type": "ARRAY<DOUBLE>"},
                    {"name": "label", "type": "INTEGER"}
                ]
            ),
            "test_set": DatasetBuilder.create(
                namespace="s3://ml-datasets",
                name="churn_prediction/test",
                schema_fields=[
                    {"name": "features", "type": "ARRAY<DOUBLE>"},
                    {"name": "label", "type": "INTEGER"}
                ]
            ),
            # Model artifacts
            "trained_model": DatasetBuilder.create(
                namespace="s3://ml-models",
                name="churn_predictor/model.pkl",
                facets={
                    "dataSource": {
                        "_producer": PRODUCER,
                        "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/DataSourceDatasetFacet.json",
                        "name": "MLflow Model Registry",
                        "uri": "mlflow://models/churn_predictor"
                    }
                }
            ),
            # Evaluation results
            "evaluation_metrics": DatasetBuilder.create(
                namespace="s3://ml-metrics",
                name="churn_predictor/evaluation_results",
                schema_fields=[
                    {"name": "accuracy", "type": "DOUBLE"},
                    {"name": "precision", "type": "DOUBLE"},
                    {"name": "recall", "type": "DOUBLE"},
                    {"name": "f1_score", "type": "DOUBLE"},
                    {"name": "auc_roc", "type": "DOUBLE"}
                ]
            ),
            # Registered model
            "registered_model": DatasetBuilder.create(
                namespace="mlflow://model-registry",
                name="churn_predictor_production",
                facets={
                    "version": {
                        "_producer": PRODUCER,
                        "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/DatasetVersionDatasetFacet.json",
                        "datasetVersion": "v1.0.0"
                    }
                }
            )
        }
    
    def _run_step(self, step_name: str, job_name: str, inputs: List[str], 
                  outputs: List[str], mlflow_params: Dict, mlflow_metrics: Dict,
                  duration: float = 0.5):
        """Execute a pipeline step with lineage tracking"""
        run_id = str(uuid.uuid4())
        
        print(f"\n{'─' * 50}")
        print(f"Step: {step_name}")
        print(f"{'─' * 50}")
        
        # Get dataset definitions
        input_datasets = [self.datasets[name] for name in inputs]
        output_datasets = [self.datasets[name] for name in outputs]
        
        print(f"  Inputs: {', '.join(inputs)}")
        print(f"  Outputs: {', '.join(outputs)}")
        
        # Emit START event
        start_event = RunEventBuilder.create(
            event_type="START",
            run_id=run_id,
            job_name=job_name,
            inputs=input_datasets,
            outputs=[],
            parent_run_id=self.pipeline_run_id
        )
        self.ol_client.emit(start_event)
        
        # MLflow logging
        with mlflow.start_run(run_name=step_name, nested=True):
            mlflow.set_tag("kubeflow.pipeline.run_id", self.pipeline_run_id)
            mlflow.set_tag("kubeflow.step.name", step_name)
            mlflow.set_tag("openlineage.run_id", run_id)
            
            for key, value in mlflow_params.items():
                mlflow.log_param(key, value)
            
            # Simulate processing time
            time.sleep(duration)
            
            for key, value in mlflow_metrics.items():
                mlflow.log_metric(key, value)
            
            print(f"  MLflow: logged {len(mlflow_params)} params, {len(mlflow_metrics)} metrics")
        
        # Emit COMPLETE event
        complete_event = RunEventBuilder.create(
            event_type="COMPLETE",
            run_id=run_id,
            job_name=job_name,
            inputs=input_datasets,
            outputs=output_datasets,
            parent_run_id=self.pipeline_run_id
        )
        self.ol_client.emit(complete_event)
        
        return run_id
    
    def run_pipeline(self):
        """Execute the full ML pipeline"""
        print("\n" + "=" * 60)
        print("KUBEFLOW ML PIPELINE - Churn Prediction Model")
        print("=" * 60)
        print(f"Pipeline Run ID: {self.pipeline_run_id}")
        
        # Emit pipeline START event
        pipeline_start = RunEventBuilder.create(
            event_type="START",
            run_id=self.pipeline_run_id,
            job_name="ml-training-pipeline",
            inputs=[self.datasets["raw_customers"], self.datasets["raw_transactions"]],
            outputs=[]
        )
        self.ol_client.emit(pipeline_start)
        
        # Step 1: Data Ingestion
        self._run_step(
            step_name="data-ingestion",
            job_name="kubeflow-data-ingestion",
            inputs=["raw_customers", "raw_transactions"],
            outputs=["cleaned_data"],
            mlflow_params={
                "source_format": "parquet",
                "deduplication": True,
                "null_handling": "drop"
            },
            mlflow_metrics={
                "rows_ingested": 150000,
                "rows_after_cleaning": 145000,
                "null_ratio": 0.033
            }
        )
        
        # Step 2: Feature Engineering
        self._run_step(
            step_name="feature-engineering",
            job_name="kubeflow-feature-engineering",
            inputs=["cleaned_data"],
            outputs=["feature_set"],
            mlflow_params={
                "feature_count": 5,
                "normalization": "standard",
                "encoding": "label"
            },
            mlflow_metrics={
                "features_generated": 5,
                "feature_importance_max": 0.342
            }
        )
        
        # Step 3: Train/Test Split
        self._run_step(
            step_name="train-test-split",
            job_name="kubeflow-data-split",
            inputs=["feature_set"],
            outputs=["train_set", "test_set"],
            mlflow_params={
                "test_size": 0.2,
                "random_state": 42,
                "stratify": True
            },
            mlflow_metrics={
                "train_samples": 116000,
                "test_samples": 29000,
                "class_balance_train": 0.85
            }
        )
        
        # Step 4: Model Training
        self._run_step(
            step_name="model-training",
            job_name="kubeflow-model-training",
            inputs=["train_set"],
            outputs=["trained_model"],
            mlflow_params={
                "model_type": "XGBoost",
                "learning_rate": 0.1,
                "max_depth": 6,
                "n_estimators": 100,
                "early_stopping_rounds": 10
            },
            mlflow_metrics={
                "training_time_seconds": 45.2,
                "train_accuracy": 0.923,
                "train_loss": 0.187
            },
            duration=1.0
        )
        
        # Step 5: Model Evaluation
        self._run_step(
            step_name="model-evaluation",
            job_name="kubeflow-model-evaluation",
            inputs=["trained_model", "test_set"],
            outputs=["evaluation_metrics"],
            mlflow_params={
                "evaluation_dataset": "test_set",
                "threshold": 0.5
            },
            mlflow_metrics={
                "test_accuracy": 0.891,
                "test_precision": 0.872,
                "test_recall": 0.856,
                "test_f1": 0.864,
                "test_auc_roc": 0.912
            }
        )
        
        # Step 6: Model Registration
        self._run_step(
            step_name="model-registration",
            job_name="kubeflow-model-registration",
            inputs=["trained_model", "evaluation_metrics"],
            outputs=["registered_model"],
            mlflow_params={
                "model_name": "churn_predictor",
                "stage": "Production",
                "version": "1.0.0"
            },
            mlflow_metrics={
                "model_size_mb": 12.4,
                "inference_latency_ms": 2.3
            }
        )
        
        # Emit pipeline COMPLETE event
        pipeline_complete = RunEventBuilder.create(
            event_type="COMPLETE",
            run_id=self.pipeline_run_id,
            job_name="ml-training-pipeline",
            inputs=[self.datasets["raw_customers"], self.datasets["raw_transactions"]],
            outputs=[self.datasets["registered_model"]]
        )
        self.ol_client.emit(pipeline_complete)
        
        return self.pipeline_run_id


def check_services():
    """Check if required services are running"""
    print("Checking services...")
    
    # Check Marquez
    marquez_ok = False
    try:
        resp = requests.get(f"{MARQUEZ_URL}/api/v1/namespaces", timeout=5)
        print(f"  ✓ Marquez ({MARQUEZ_URL}): OK")
        marquez_ok = True
    except:
        print(f"  ✗ Marquez ({MARQUEZ_URL}): NOT RUNNING")
        print("    → Start Marquez: docker-compose up -d marquez")
    
    # Check MLflow
    mlflow_ok = False
    try:
        resp = requests.get(f"{MLFLOW_TRACKING_URI}/api/2.0/mlflow/experiments/list", timeout=5)
        print(f"  ✓ MLflow ({MLFLOW_TRACKING_URI}): OK")
        mlflow_ok = True
    except:
        print(f"  ✗ MLflow ({MLFLOW_TRACKING_URI}): NOT RUNNING")
        print("    → Start MLflow: mlflow server --port 5000")
    
    return mlflow_ok, marquez_ok


def main():
    print("\n" + "█" * 60)
    print("  END-TO-END DATA LINEAGE POC")
    print("  Kubeflow + MLflow + OpenLineage + Marquez")
    print("█" * 60 + "\n")
    
    # Check services
    mlflow_ok, marquez_ok = check_services()
    
    if not mlflow_ok:
        print("\n⚠️  MLflow is required. Please start it first.")
        return
    
    if not marquez_ok:
        print("\n⚠️  Marquez is not running. Lineage events will be skipped.")
        print("    The pipeline will still run and log to MLflow.\n")
    
    # Initialize OpenLineage client
    ol_client = OpenLineageClient(MARQUEZ_URL)
    
    # Set up MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("kubeflow-churn-prediction")
    
    # Run the pipeline
    with mlflow.start_run(run_name="kubeflow-pipeline-run"):
        pipeline = KubeflowPipelineSimulator(ol_client)
        pipeline_run_id = pipeline.run_pipeline()
    
    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    
    print(f"\n📊 View Results:")
    print(f"   MLflow UI: {MLFLOW_TRACKING_URI}")
    print(f"   → Experiment: 'kubeflow-churn-prediction'")
    
    if marquez_ok:
        print(f"\n🔗 View Lineage in Marquez:")
        print(f"   Marquez UI: {MARQUEZ_URL}")
        print(f"   → Namespace: '{KUBEFLOW_NAMESPACE}'")
        print(f"   → Pipeline Job: 'ml-training-pipeline'")
        print(f"\n📈 Lineage Graph shows:")
        print(f"   • Data flow: raw data → preprocessing → features → model")
        print(f"   • 6 pipeline steps with parent-child relationships")
        print(f"   • Input/output datasets at each stage")
        print(f"   • Schema information for data quality tracking")
    
    print(f"\n🔑 Pipeline Run ID: {pipeline_run_id}")


if __name__ == "__main__":
    main()
