"""
Example: Kubeflow Pipelines v2 with automatic OpenLineage lineage.

Same pattern as iris_training.py: configuration via environment variables,
with defaults for the lineage project on cluster (mlflow-server-lineage,
kubeflow-server-lineage, and Marquez in the same OpenShift project).

Prerequisites:
  pip install "openlineage-oai[kfp]"
  Deploy Kubeflow Pipelines API (kubeflow-server-lineage) in the same project
  as mlflow-server-lineage and Marquez.

Usage:
  export KF_PIPELINES_ENDPOINT="http://kubeflow-server-lineage.<apps-domain>"
  export OPENLINEAGE_URL="http://marquez-lineage.<apps-domain>"
  export OPENLINEAGE_NAMESPACE="plugin-test-5"
  python examples/kfp_pipeline_example.py

No OpenLineage code in the pipeline itself; lineage is emitted automatically
when you use kfp.Client().create_run_from_pipeline_func(...).
"""

import os

from kfp import dsl
from kfp import client as kfp_client

# =============================================================================
# Configuration via environment variables (same style as iris_training.py)
# =============================================================================
# Kubeflow Pipelines API — deploy kubeflow-server-lineage in the same project
# as mlflow-server-lineage and marquez-lineage on cluster.
# In a pod, set KUBEFLOW_SERVER or KF_PIPELINES_ENDPOINT to the API URL.

KF_PIPELINES_ENDPOINT = os.getenv(
    "KUBEFLOW_SERVER",
    os.getenv(
        "KF_PIPELINES_ENDPOINT",
        "http://kubeflow-server-lineage.apps.rosa.catoconn-ray-et.bo0z.p3.openshiftapps.com",
    ),
)

# OpenLineage (Marquez) — same backend and namespace as iris_training.py
os.environ.setdefault(
    "OPENLINEAGE_URL",
    "http://marquez-lineage.apps.rosa.catoconn-ray-et.bo0z.p3.openshiftapps.com",
)
os.environ.setdefault("OPENLINEAGE_NAMESPACE", "plugin-test-5")


@dsl.component
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@dsl.component
def multiply(x: float, factor: float) -> float:
    """Multiply x by factor."""
    return x * factor


@dsl.pipeline(name="openlineage-example-pipeline")
def example_pipeline(
    first: float = 1.0,
    second: float = 2.0,
    factor: float = 3.0,
) -> float:
    """
    Simple pipeline: (first + second) * factor.
    """
    sum_task = add(a=first, b=second)
    product_task = multiply(x=sum_task.output, factor=factor)
    return product_task.output


def main() -> None:
    # Init OpenLineage so KFP client emits lineage to the same Marquez as iris_training
    import openlineage_oai
    openlineage_oai.init(tools=["kfp"])

    print("=" * 60)
    print("Kubeflow Pipelines — OpenLineage example")
    print("=" * 60)
    print(f"\nKFP endpoint: {KF_PIPELINES_ENDPOINT}")
    print(f"Marquez (lineage): {os.environ['OPENLINEAGE_URL']}")
    print(f"Namespace: {os.environ['OPENLINEAGE_NAMESPACE']}\n")

    kfp_client_instance = kfp_client.Client(host=KF_PIPELINES_ENDPOINT)
    result = kfp_client_instance.create_run_from_pipeline_func(
        example_pipeline,
        arguments={"first": 10.0, "second": 20.0, "factor": 2.0},
        run_name="openlineage-example-run",
    )
    print(f"Run created: {result.run_id}")
    # Pipeline START already emitted. COMPLETE/FAIL and task events
    # will be emitted when the run finishes (background tracker).

    marquez_url = os.environ["OPENLINEAGE_URL"]
    namespace = os.environ["OPENLINEAGE_NAMESPACE"]
    web_url = marquez_url.replace("marquez-lineage", "marquez-web-lineage")
    print(f"\n🔗 Marquez Lineage (namespace: {namespace}):")
    print(f"   View: {web_url}/lineage/{namespace}")


if __name__ == "__main__":
    main()
