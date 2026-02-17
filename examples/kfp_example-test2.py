#!/usr/bin/env python3
"""
KFP Pipeline with Automatic OpenLineage Integration

This example demonstrates ZERO-CODE OpenLineage integration with Kubeflow Pipelines.
The user writes NORMAL KFP pipeline code - no OpenLineage imports needed!

How it works:
    1. Initialize the OpenLineage adapter for KFP with openlineage_oai.init()
    2. Write normal KFP pipeline code
    3. OpenLineage events are emitted automatically by our adapter

Configuration:
    # Required environment variables
    export OPENLINEAGE_URL="http://marquez:5000"
    export OPENLINEAGE_NAMESPACE="kfp-demo"
    
    # Optional KFP-specific settings
    export OPENLINEAGE_KFP_TRACK_COMPLETION="true"
    export OPENLINEAGE_KFP_POLL_INTERVAL="10"
    export OPENLINEAGE_KFP_POLL_TIMEOUT="3600"

    # Then just run your pipeline!
    python examples/kfp_pipeline.py

Prerequisites:
    pip install "openlineage-oai[kfp]" kfp pandas scikit-learn
"""

import os
import time
import tempfile
from pathlib import Path

import kfp
from kfp import dsl
from kfp import compiler
from kfp.client import Client

# =============================================================================
# Initialize OpenLineage for KFP - THIS IS THE ONLY LINE YOU NEED TO ADD!
# =============================================================================
import openlineage_oai
openlineage_oai.init(
    url=os.getenv("OPENLINEAGE_URL", "http://marquez-lineage.apps.rosa.catoconn-ray-et.bo0z.p3.openshiftapps.com"),
    tools=["kfp"],
    namespace=os.getenv("OPENLINEAGE_NAMESPACE", "plugin-test-5")
)

# =============================================================================
# KFP Pipeline Components - Standard KFP Code
# =============================================================================

@dsl.component(
    base_image="python:3.9",
    packages_to_install=["pandas", "scikit-learn"]
)
def load_and_split_data(
    test_size: float,
    random_state: int
) -> dict:
    """Load Iris dataset and split into train/test."""
    import pandas as pd
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    
    # Load data
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    
    X = df.drop("target", axis=1)
    y = df["target"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Save data to files for artifact tracking
    X_train.to_csv("/tmp/X_train.csv", index=False)
    X_test.to_csv("/tmp/X_test.csv", index=False)
    y_train.to_csv("/tmp/y_train.csv", index=False)
    y_test.to_csv("/tmp/y_test.csv", index=False)
    
    return {
        "X_train_path": "/tmp/X_train.csv",
        "X_test_path": "/tmp/X_test.csv",
        "y_train_path": "/tmp/y_train.csv",
        "y_test_path": "/tmp/y_test.csv",
        "train_size": len(X_train),
        "test_size": len(X_test),
        "feature_names": iris.feature_names
    }


@dsl.component(
    base_image="python:3.9",
    packages_to_install=["pandas", "scikit-learn", "joblib"]
)
def train_model(
    X_train_path: str,
    y_train_path: str,
    n_estimators: int,
    max_depth: int,
    model_path: str = "/tmp/model.joblib"
) -> dict:
    """Train a RandomForest classifier."""
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    import joblib
    
    # Load data
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).values.ravel()
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Save model
    joblib.dump(model, model_path)
    
    return {
        "model_path": model_path,
        "n_estimators": n_estimators,
        "max_depth": max_depth
    }


@dsl.component(
    base_image="python:3.9",
    packages_to_install=["pandas", "scikit-learn", "joblib"]
)
def evaluate_model(
    model_path: str,
    X_test_path: str,
    y_test_path: str,
    metrics_path: str = "/tmp/metrics.json"
) -> dict:
    """Evaluate the trained model."""
    import json
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score
    import joblib
    
    # Load data and model
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()
    model = joblib.load(model_path)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    
    # Save metrics
    metrics = {
        "accuracy": accuracy,
        "f1_score": f1,
        "test_samples": len(X_test)
    }
    
    with open(metrics_path, "w") as f:
        json.dump(metrics, f)
    
    return {
        "metrics_path": metrics_path,
        "accuracy": accuracy,
        "f1_score": f1
    }


# =============================================================================
# Pipeline Definition - Standard KFP DSL
# =============================================================================

@dsl.pipeline(
    name="iris-classification-pipeline",
    description="Iris classification pipeline with automatic OpenLineage tracking"
)
def iris_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    max_depth: int = 5
):
    """Iris classification pipeline."""
    
    # Load and split data
    data_task = load_and_split_data(
        test_size=test_size,
        random_state=random_state
    )
    
    # Train model
    train_task = train_model(
        X_train_path=data_task.outputs["X_train_path"],
        y_train_path=data_task.outputs["y_train_path"],
        n_estimators=n_estimators,
        max_depth=max_depth
    )
    
    # Evaluate model
    evaluate_task = evaluate_model(
        model_path=train_task.outputs["model_path"],
        X_test_path=data_task.outputs["X_test_path"],
        y_test_path=data_task.outputs["y_test_path"]
    )


# =============================================================================
# Main execution
# =============================================================================

def main():
    print("=" * 60)
    print("KFP Iris Classification with Automatic OpenLineage")
    print("=" * 60)
    
    # Configuration (in a pod, set KUBEFLOW_SERVER to the KFP API URL)
    kfp_host = os.getenv("KUBEFLOW_SERVER", os.getenv("KFP_HOST", "http://localhost:8080"))
    marquez_url = os.getenv("OPENLINEAGE_URL", "http://marquez:5000")
    namespace = os.getenv("OPENLINEAGE_NAMESPACE", "kfp-demo")
    
    print(f"\nKFP Host: {kfp_host}")
    print(f"Marquez URL: {marquez_url}")
    print(f"Namespace: {namespace}")
    print(f"OpenLineage Adapter: ENABLED for KFP")
    print()
    
    # Create KFP client
    client = kfp.Client(host=kfp_host)
    
    # Compile pipeline to a temporary file (optional, for demonstration)
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        pipeline_file = f.name
    
    print("Compiling pipeline...")
    compiler.Compiler().compile(
        pipeline_func=iris_pipeline,
        package_path=pipeline_file
    )
    print(f"  Pipeline compiled to: {pipeline_file}")
    
    # Submit pipeline run
    print("\nSubmitting pipeline run...")
    run = client.create_run_from_pipeline_func(
        iris_pipeline,
        arguments={
            "test_size": 0.2,
            "random_state": 42,
            "n_estimators": 100,
            "max_depth": 5
        },
        run_name=f"iris-run-{int(time.time())}",
        experiment_name="iris-classification"
    )
    
    run_id = run.run_id
    print(f"\n✓ Pipeline run submitted successfully!")
    print(f"  Run ID: {run_id}")
    
    # Get run details
    run_detail = client.get_run(run_id)
    experiment_id = run_detail.run.experiment_id
    
    # Display links
    print("\n" + "=" * 60)
    print("Lineage Information")
    print("=" * 60)
    
    print("\n🔗 KFP Run:")
    print(f"   {kfp_host}/#/runs/details/{run_id}")
    
    print(f"\n🔗 Marquez Lineage (namespace: {namespace}):")
    print(f"   Job: kfp/{experiment_id}/iris-classification-pipeline")
    print(f"   Run: {run_id}")
    
    web_url = marquez_url.replace("marquez-lineage", "marquez-web-lineage") 
    if "marquez" in web_url:
        web_url = web_url.replace("marquez", "marquez-web")
    print(f"   View: {web_url}/lineage/{namespace}")
    
    # Optional: Wait for completion and show final status
    print("\n" + "=" * 60)
    print("Tracking Run Completion (events will be emitted automatically)")
    print("=" * 60)
    
    try:
        # Wait for run to complete (with timeout)
        wait_timeout = int(os.getenv("KFP_WAIT_TIMEOUT", "300"))
        start_time = time.time()
        
        while time.time() - start_time < wait_timeout:
            run_detail = client.get_run(run_id)
            state = run_detail.state.lower()
            
            if state in ["succeeded", "failed", "error", "skipped"]:
                print(f"\n✓ Pipeline {state.upper()}!")
                if state == "succeeded":
                    print("  All OpenLineage events have been emitted to Marquez")
                else:
                    error = getattr(run_detail, "error", "Unknown error")
                    print(f"  Error: {error}")
                break
            
            print(f"  Status: {state}... ({(time.time() - start_time):.0f}s elapsed)")
            time.sleep(10)
        else:
            print(f"\n⏱️  Timeout after {wait_timeout} seconds")
            print("  Background tracking will continue in daemon thread")
            print("  Check Marquez UI for lineage information")
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted - background tracking continues")
        print("  The daemon thread will still emit events when run completes")
    
    # Clean up temporary file
    try:
        Path(pipeline_file).unlink()
    except OSError:
        pass
    
    print("\n" + "=" * 60)
    print("Done! Check Marquez UI for complete lineage graph")
    print("=" * 60)


if __name__ == "__main__":
    main()