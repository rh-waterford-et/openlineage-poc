# Kubeflow Pipelines (KFP) Integration — Description from the KFP Side

This document describes how the OpenLineage OAI program works **from the Kubeflow Pipelines (KFP) perspective**: what the user does with KFP, what the program intercepts, and how lineage is produced without changing pipeline code or depending on ML Metadata (MLMD).

---

## 1. User view: unchanged KFP usage

From the KFP user’s point of view, nothing changes:

1. **Install** the package with KFP support: `pip install openlineage-oai[kfp]`.
2. **Initialize** OpenLineage once (e.g. in a notebook or runner):
   ```python
   import openlineage_oai
   openlineage_oai.init(url="http://marquez:5000", tools=["kfp"])
   ```
3. **Use the KFP client as usual** — no OpenLineage calls in pipeline code:
   ```python
   from kfp import client as kfp_client
   kfp_client_instance = kfp_client.Client(host=os.environ.get("KF_PIPELINES_ENDPOINT", "http://localhost:8080"))
   result = kfp_client_instance.create_run_from_pipeline_func(
       example_pipeline,
       arguments={"first": 10.0, "second": 20.0, "factor": 2.0},
       run_name="openlineage-example-run",
   )
   # result.run_id is returned as normal
   ```

Pipeline definitions stay plain KFP: `@dsl.component`, `@dsl.pipeline`, and `create_run_from_pipeline_func` or `create_run_from_pipeline_package`. No lineage API is called by the user.

---

## 2. What the program does on the KFP side

Once `openlineage_oai.init(..., tools=["kfp"])` is called, the **KFP adapter** is loaded and it **patches** `kfp.client.Client`. From then on, any use of the KFP Client goes through this integration.

### 2.1 Entry points: patched Client methods

Only two methods are wrapped:

- **`create_run_from_pipeline_func(pipeline_func, ...)`**  
  Used when submitting a run from a Python pipeline function.
- **`create_run_from_pipeline_package(pipeline_file, ...)`**  
  Used when submitting a run from a pipeline package (e.g. compiled YAML).

Behavior for both:

1. Call the **original** KFP Client method so the run is created on the real KFP API and the usual return value (e.g. with `run_id`) is unchanged.
2. **Emit OpenLineage pipeline START** for that run (see below).
3. Optionally **start a background run tracker** that polls the KFP run until it reaches a terminal state, then emits pipeline COMPLETE/FAIL and task-level events.

So from the KFP side, the program only “listens” to run creation and run status; it does not change how runs are created or how the pipeline executes.

### 2.2 Pipeline spec parsing (no MLMD)

To emit **task-level lineage** (which task consumed which outputs, etc.), the program needs the pipeline structure. It gets that from the **pipeline spec** only:

- **`create_run_from_pipeline_func`**: the pipeline function is **compiled** in-process with the KFP compiler to a temporary YAML; that YAML is parsed.
- **`create_run_from_pipeline_package`**: the given **pipeline package file** (YAML or archive containing pipeline YAML) is parsed.

So the integration uses only:

- KFP **Run API** (create run, get run status via `get_run`).
- The **pipeline spec** (YAML / compiled pipeline structure).

It does **not** use MLMD or any other KFP-internal metadata service. That keeps the design compatible with environments where MLMD is not used (e.g. future KFP Model Registry migration).

Parsing produces a **PipelineDAG**: pipeline name, root inputs/outputs, and a list of **TaskInfo** (task name, component name, inputs, outputs). Inputs/outputs can be literals or references to other tasks’ outputs (e.g. `task_a.output_name`), so the DAG and data flow between tasks are known.

### 2.3 Events emitted

- **Pipeline run**
  - **START**: emitted as soon as the patched `create_run_*` returns successfully (run_id is known).
  - **COMPLETE** or **FAIL**: emitted by the **background tracker** when the run reaches a terminal state (succeeded / failed / skipped / error), as reported by `get_run`.

- **Task runs**
  - **START**: emitted in a best-effort way when the tracker starts (no per-task start time from the KFP Run API).
  - **COMPLETE** or **FAIL**: emitted when the pipeline run reaches a terminal state, for each task in the parsed DAG, with input/output datasets derived from the pipeline spec so that **DAG lineage** (task A output → task B input) is visible in OpenLineage.

All events use a consistent **job naming** scheme (e.g. `kfp/<run_id>/<pipeline_name>` for the pipeline job and `.../<task_name>` for tasks) and optional **KFP-specific facets** (pipeline name, run id, experiment id, task/component names, etc.) so that in the lineage backend (e.g. Marquez) the run is clearly tied to KFP.

### 2.4 Background run tracker

The tracker runs in a **daemon thread** so it does not block the process that submitted the run. It:

1. Calls the KFP Client’s **`get_run(run_id)`** at a configurable interval.
2. Waits until the run state is one of: succeeded, failed, skipped, error.
3. Then:
   - Emits pipeline **COMPLETE** or **FAIL** with root-level inputs/outputs if available from the DAG.
   - For each task in the parsed DAG, emits task **COMPLETE** or **FAIL** with inputs/outputs so that artifact flow between tasks is represented.

Optional env vars:

- `OPENLINEAGE_KFP_TRACK_COMPLETION` — set to `false` to only emit pipeline START (no polling).
- `OPENLINEAGE_KFP_POLL_INTERVAL` — seconds between polls.
- `OPENLINEAGE_KFP_POLL_TIMEOUT` — maximum time to poll (optional).

---

## 3. Components (from the KFP side)

| Component | Role from KFP perspective |
|-----------|---------------------------|
| **KFPAdapter** | Registers the “kfp” tool with OpenLineage OAI; on `install_hooks()`, applies the Client patch; on `uninstall_hooks()`, restores the original Client. |
| **client_wrapper** | Patches `kfp.client.Client.create_run_from_pipeline_func` and `create_run_from_pipeline_package`; compiles/parses pipeline to get a DAG; emits pipeline START; starts the run tracker. |
| **pipeline_parser** | Reads KFP v2 pipeline spec (from dict or from file: .yaml, .zip, .tar.gz) and builds **PipelineDAG** (name, root I/O, tasks with inputs/outputs and references). No MLMD. |
| **run_tracker** | Daemon thread that polls `get_run(run_id)` until a terminal state, then emits pipeline COMPLETE/FAIL and task COMPLETE/FAIL with DAG-derived inputs/outputs. |
| **facets** | Builds KFP-specific OpenLineage facets (pipeline run, task, artifact context) for jobs/datasets. |

---

## 4. KFP APIs and surfaces used

- **Client**
  - **Used**: `create_run_from_pipeline_func`, `create_run_from_pipeline_package`, `get_run`.
  - **Not used**: MLMD, pipeline execution internals, or other KFP backend APIs.
- **Compiler**
  - **Used**: In the “from pipeline function” path, `Compiler().compile(pipeline_func, package_path=...)` to produce the spec that is then parsed.
- **Pipeline spec**
  - **Used**: Structure under `pipelineInfo`, `root` (including `dag.tasks`, input/output definitions), and `components` to build the DAG and task I/O.

So from the KFP side, the program is a **thin layer** around run creation and run status, plus **offline** parsing of the pipeline spec to derive lineage. No change to how pipelines are authored or executed; only observation and emission of OpenLineage events.

---

## 5. Local testing without a real KFP cluster

The repo includes a **mock KFP API server** (`scripts/mock_kfp_server.py`) that implements a minimal v2-style API:

- `POST /apis/v2beta1/experiments` → create experiment
- `GET /apis/v2beta1/experiments` → list (e.g. empty)
- `POST /apis/v2beta1/runs` → create run (returns run_id)
- `GET /apis/v2beta1/runs/{run_id}` → get run (e.g. state SUCCEEDED so the tracker completes)

By pointing `KF_PIPELINES_ENDPOINT` at this mock (e.g. `http://localhost:8888`) and running the example (`examples/kfp_pipeline_example.py`), you can verify the **entire flow from the KFP side**: create run → pipeline START → poll run → COMPLETE + task events, without Kubernetes or a real KFP deployment.

---

## 6. Summary

From the **KFP side**, the program:

- Leaves **pipeline and client usage unchanged**; no OpenLineage code in user pipelines.
- **Patches** only `Client.create_run_from_pipeline_func` and `create_run_from_pipeline_package`.
- Uses only the **KFP Run API** (create run, get run) and the **pipeline spec** (compiled or from package); **no MLMD**.
- **Emits** OpenLineage pipeline START on run creation, then COMPLETE/FAIL and task-level events via a **background tracker** that polls run status and derives DAG lineage from the spec.

So from KFP’s perspective, this is a non-invasive observer that turns “run created” and “run finished” (and the pipeline structure) into OpenLineage lineage.
