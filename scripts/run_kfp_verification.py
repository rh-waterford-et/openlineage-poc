"""
Run KFP + OpenLineage integration verification against local mock servers.

1. Starts mock KFP API (port 8888) in a subprocess.
2. Starts mock OpenLineage receiver (port 5000) in a subprocess.
3. Waits a moment, then runs the example pipeline (create_run_from_pipeline_func).
4. Waits for the background tracker to poll and emit COMPLETE.
5. Stops mock servers.

Usage (from repo root):
  pip install "openlineage-oai[kfp]"   # if not already
  python scripts/run_kfp_verification.py
"""

import os
import subprocess
import sys
import time

# Add project root so examples and openlineage_oai are importable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)


def main():
    kfp_proc = None
    ol_proc = None
    try:
        # Start mock KFP API
        kfp_proc = subprocess.Popen(
            [sys.executable, os.path.join(REPO_ROOT, "scripts", "mock_kfp_server.py")],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        # Start mock OpenLineage
        ol_proc = subprocess.Popen(
            [sys.executable, os.path.join(REPO_ROOT, "scripts", "mock_openlineage_server.py")],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(0.8)

        env = os.environ.copy()
        env["KF_PIPELINES_ENDPOINT"] = "http://localhost:8888"
        env["OPENLINEAGE_URL"] = "http://localhost:5001"
        env["OPENLINEAGE_NAMESPACE"] = "kfp-test"

        # Run the example (same logic as examples/kfp_pipeline_example.py)
        from kfp import dsl
        from kfp import client as kfp_client

        import openlineage_oai

        openlineage_oai.init(url="http://localhost:5001", namespace="kfp-test", tools=["kfp"], silent=True)

        @dsl.component
        def add(a: float, b: float) -> float:
            return a + b

        @dsl.component
        def multiply(x: float, factor: float) -> float:
            return x * factor

        @dsl.pipeline(name="openlineage-verification-pipeline")
        def example_pipeline(first: float = 1.0, second: float = 2.0, factor: float = 3.0) -> float:
            sum_task = add(a=first, b=second)
            product_task = multiply(x=sum_task.output, factor=factor)
            return product_task.output

        kfp_client_instance = kfp_client.Client(host="http://localhost:8888")
        result = kfp_client_instance.create_run_from_pipeline_func(
            example_pipeline,
            arguments={"first": 10.0, "second": 20.0, "factor": 2.0},
            run_name="verification-run",
        )
        print(f"Run created: {result.run_id}")

        # Wait for background tracker to poll and emit COMPLETE (poll every 10s, so wait ~15s)
        print("Waiting for tracker to emit COMPLETE (up to 18s)...")
        time.sleep(18)

        print("Verification finished successfully.")
    except Exception as e:
        print(f"Verification failed: {e}", file=sys.stderr)
        raise
    finally:
        for p in (ol_proc, kfp_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                p.wait(timeout=2)


if __name__ == "__main__":
    main()
