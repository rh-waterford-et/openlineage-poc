"""
Quick test: MLflow run emitting OpenLineage event to Marquez
No library needed - just demonstrates the connection works
"""

import requests
import mlflow
from datetime import datetime, timezone

# Configuration
MARQUEZ_URL = "http://localhost:5001"  # Marquez API
MLFLOW_TRACKING_URI = "http://localhost:5000"  # MLflow server

def emit_openlineage_event(event: dict):
    """Send OpenLineage event to Marquez"""
    try:
        resp = requests.post(
            f"{MARQUEZ_URL}/api/v1/lineage",
            json=event,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        print(f"Marquez response: {resp.status_code}")
        if resp.status_code != 201:
            print(f"Error: {resp.text}")
        return resp.status_code == 201
    except requests.exceptions.ConnectionError:
        print(f"Error: Cannot connect to Marquez at {MARQUEZ_URL}")
        return False
    except requests.exceptions.Timeout:
        print(f"Error: Timeout connecting to Marquez")
        return False

def build_run_event(event_type: str, run_id: str, job_name: str, inputs: list, outputs: list) -> dict:
    """Build an OpenLineage RunEvent"""
    return {
        "eventType": event_type,
        "eventTime": datetime.now(timezone.utc).isoformat(),
        "run": {
            "runId": run_id
        },
        "job": {
            "namespace": "mlflow-test",
            "name": job_name
        },
        "inputs": inputs,
        "outputs": outputs,
        "producer": "https://github.com/test/openlineage-mlflow-poc",
        "schemaURL": "https://openlineage.io/spec/2-0-0/OpenLineage.json#/definitions/RunEvent"
    }

def check_services():
    """Check if required services are running"""
    print("Checking services...")
    marquez_available = False
    
    # Check Marquez (optional)
    try:
        resp = requests.get(f"{MARQUEZ_URL}/api/v1/namespaces", timeout=5)
        print(f"  Marquez ({MARQUEZ_URL}): OK (status {resp.status_code})")
        marquez_available = True
    except requests.exceptions.ConnectionError:
        print(f"  Marquez ({MARQUEZ_URL}): NOT RUNNING (OpenLineage events will be skipped)")
    except Exception as e:
        print(f"  Marquez ({MARQUEZ_URL}): Error - {e}")
    
    # Check MLflow (required)
    if MLFLOW_TRACKING_URI.startswith("sqlite"):
        print(f"  MLflow ({MLFLOW_TRACKING_URI}): Using local SQLite database")
    else:
        try:
            resp = requests.get(f"{MLFLOW_TRACKING_URI}/api/2.0/mlflow/experiments/list", timeout=5)
            print(f"  MLflow ({MLFLOW_TRACKING_URI}): OK (status {resp.status_code})")
        except requests.exceptions.ConnectionError:
            print(f"  MLflow ({MLFLOW_TRACKING_URI}): NOT RUNNING")
            print("    → Start MLflow first: mlflow server --port 5000")
            return False, False
        except Exception as e:
            print(f"  MLflow ({MLFLOW_TRACKING_URI}): Error - {e}")
            return False, False
    
    return True, marquez_available

def main():
    print("=" * 60)
    print("Testing MLflow → Marquez OpenLineage Integration")
    print("=" * 60)
    print()
    
    # Check services first
    mlflow_ok, marquez_ok = check_services()
    if not mlflow_ok:
        print("\n⚠️  MLflow is not running. Please start it first.")
        return
    
    print()
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("openlineage-test")
    
    # Define input/output datasets for lineage
    input_dataset = {
        "namespace": "test-namespace",
        "name": "input_training_data",
        "facets": {
            "schema": {
                "_producer": "https://github.com/test/openlineage-mlflow-poc",
                "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/SchemaDatasetFacet.json",
                "fields": [
                    {"name": "feature1", "type": "DOUBLE"},
                    {"name": "feature2", "type": "DOUBLE"},
                    {"name": "label", "type": "INTEGER"}
                ]
            }
        }
    }
    
    output_dataset = {
        "namespace": "test-namespace",
        "name": "trained_model_v1",
        "facets": {}
    }
    
    # Start MLflow run
    with mlflow.start_run(run_name="test-lineage-run") as run:
        run_id = run.info.run_id
        job_name = f"mlflow-experiment-{run.info.experiment_id}"
        
        print(f"\n1. Started MLflow run: {run_id}")
        print(f"   Job name: {job_name}")
        
        # Emit START event to Marquez (if available)
        if marquez_ok:
            print("\n2. Emitting START event to Marquez...")
            start_event = build_run_event(
                event_type="START",
                run_id=run_id,
                job_name=job_name,
                inputs=[input_dataset],
                outputs=[]
            )
            emit_openlineage_event(start_event)
        else:
            print("\n2. Skipping Marquez START event (Marquez not running)")
        
        # Do some MLflow logging (simulating training)
        print("\n3. Logging to MLflow...")
        mlflow.log_param("learning_rate", 0.01)
        mlflow.log_param("epochs", 100)
        mlflow.log_metric("accuracy", 0.95)
        mlflow.log_metric("loss", 0.05)
        
        # Emit COMPLETE event to Marquez (if available)
        if marquez_ok:
            print("\n4. Emitting COMPLETE event to Marquez...")
            complete_event = build_run_event(
                event_type="COMPLETE",
                run_id=run_id,
                job_name=job_name,
                inputs=[input_dataset],
                outputs=[output_dataset]
            )
            emit_openlineage_event(complete_event)
        else:
            print("\n4. Skipping Marquez COMPLETE event (Marquez not running)")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE!")
    print("=" * 60)
    print(f"\nCheck results:")
    print(f"  - MLflow UI: {MLFLOW_TRACKING_URI}")
    if marquez_ok:
        print(f"  - Marquez UI: {MARQUEZ_URL}")
        print(f"\nIn Marquez, look for:")
        print(f"  - Namespace: 'mlflow-test'")
        print(f"  - Job: '{job_name}'")
        print(f"  - Input dataset: 'test-namespace/input_training_data'")
        print(f"  - Output dataset: 'test-namespace/trained_model_v1'")

if __name__ == "__main__":
    main()