"""
Background tracker for KFP runs: polls run status and emits OpenLineage COMPLETE/FAIL
and task-level events.

Runs in a daemon thread so it does not block the main process.
Does not depend on MLMD; uses only KFP Run API (get_run).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Optional

from openlineage_oai.adapters.kfp.pipeline_parser import PipelineDAG, parse_pipeline_from_file
from openlineage_oai.utils.naming import build_job_name, sanitize_name

logger = logging.getLogger(__name__)

# Terminal states in KFP v2 (from wait_for_run_completion)
FINISH_STATES = {"succeeded", "failed", "skipped", "error"}


def _run_tracker_loop(
    run_id: str,
    pipeline_run_id: str,
    pipeline_job_name: str,
    pipeline_job_namespace: str,
    pipeline_name: str,
    dag: Optional[PipelineDAG],
    get_run_fn: Callable[[str], Any],
    emit_complete_fn: Callable[..., bool],
    emit_fail_fn: Callable[..., bool],
    emit_task_fn: Optional[Callable[..., bool]],
    poll_interval_seconds: int,
    max_poll_time_seconds: Optional[int],
) -> None:
    """
    Poll get_run until terminal state; then emit pipeline COMPLETE/FAIL and task events.

    emit_task_fn(job_name, job_namespace, run_id, inputs, outputs, run_facets, event_type)
    """
    start = time.monotonic()
    while True:
        try:
            run_response = get_run_fn(run_id)
        except Exception as e:
            logger.warning("KFP OpenLineage tracker: get_run failed: %s", e)
            time.sleep(poll_interval_seconds)
            if max_poll_time_seconds and (time.monotonic() - start) > max_poll_time_seconds:
                return
            continue

        state = getattr(run_response, "state", None) or getattr(
            run_response, "status", None
        )
        if state is None:
            state_str = "unknown"
        else:
            state_str = str(state).lower()

        if max_poll_time_seconds and (time.monotonic() - start) > max_poll_time_seconds:
            logger.debug("KFP OpenLineage tracker: timeout waiting for run %s", run_id)
            return

        if state_str not in FINISH_STATES:
            time.sleep(poll_interval_seconds)
            continue

        # Terminal state: emit pipeline-level event
        if state_str == "succeeded":
            inputs = []
            outputs = []
            if dag:
                for inp in dag.root_inputs:
                    inputs.append(
                        {
                            "namespace": pipeline_job_namespace,
                            "name": f"pipeline-input/{dag.pipeline_name}/{inp}",
                            "facets": {},
                        }
                    )
                for out in dag.root_outputs:
                    outputs.append(
                        {
                            "namespace": pipeline_job_namespace,
                            "name": f"pipeline-output/{dag.pipeline_name}/{out}",
                            "facets": {},
                        }
                    )
            emit_complete_fn(
                run_id=pipeline_run_id,
                job_name=pipeline_job_name,
                job_namespace=pipeline_job_namespace,
                inputs=inputs,
                outputs=outputs,
            )
        else:
            error_message = getattr(run_response, "error", None) or str(state)
            emit_fail_fn(
                run_id=pipeline_run_id,
                job_name=pipeline_job_name,
                error_message=error_message,
                job_namespace=pipeline_job_namespace,
            )

        # Emit task-level COMPLETE/FAIL so DAG lineage is visible
        if dag and emit_task_fn:
            for task in dag.tasks:
                task_run_id = f"{pipeline_run_id}-{task.task_name}"
                task_job_name = f"{pipeline_job_name}/{task.task_name}"
                task_inputs = []
                for a in task.inputs:
                    if a.task_name:
                        task_inputs.append(
                            {
                                "namespace": pipeline_job_namespace,
                                "name": f"artifact/{dag.pipeline_name}/{a.name}",
                                "facets": {},
                            }
                        )
                    else:
                        task_inputs.append(
                            {
                                "namespace": pipeline_job_namespace,
                                "name": f"pipeline-input/{dag.pipeline_name}/{a.name}",
                                "facets": {},
                            }
                        )
                task_outputs = [
                    {
                        "namespace": pipeline_job_namespace,
                        "name": f"artifact/{dag.pipeline_name}/{a.name}",
                        "facets": {},
                    }
                    for a in task.outputs
                ]
                if state_str == "succeeded":
                    emit_task_fn(
                        run_id=task_run_id,
                        job_name=task_job_name,
                        job_namespace=pipeline_job_namespace,
                        inputs=task_inputs,
                        outputs=task_outputs,
                        event_type="COMPLETE",
                    )
                else:
                    emit_task_fn(
                        run_id=task_run_id,
                        job_name=task_job_name,
                        job_namespace=pipeline_job_namespace,
                        inputs=task_inputs,
                        outputs=task_outputs,
                        event_type="FAIL",
                        error_message=error_message,
                    )
        return


def start_run_tracker(
    run_id: str,
    pipeline_file: Optional[str],
    pipeline_name: str,
    experiment_id: Optional[str],
    get_run_fn: Callable[[str], Any],
    emit_start_fn: Callable[..., bool],
    emit_complete_fn: Callable[..., bool],
    emit_fail_fn: Callable[..., bool],
    emit_run_event_fn: Callable[..., bool],
    job_namespace: str,
    poll_interval_seconds: int = 10,
    max_poll_time_seconds: Optional[int] = None,
    dag: Optional[PipelineDAG] = None,
) -> None:
    """
    Start a daemon thread that tracks the KFP run and emits OpenLineage events on completion.

    Pipeline START is assumed already emitted by the caller.
    If dag is not provided and pipeline_file is set, DAG is parsed from the file.
    """
    pipeline_run_id = run_id
    pipeline_job_name = build_job_name(
        tool="kfp",
        name=run_id,
        context=sanitize_name(pipeline_name) or "pipeline",
    )

    if dag is None and pipeline_file:
        try:
            dag = parse_pipeline_from_file(pipeline_file)
        except Exception as e:
            logger.debug("Could not parse pipeline for lineage: %s", e)

    def emit_task_event(
        run_id: str,
        job_name: str,
        job_namespace: str,
        inputs: list,
        outputs: list,
        event_type: str,
        error_message: Optional[str] = None,
    ) -> bool:
        if event_type == "FAIL" and error_message:
            return emit_fail_fn(
                run_id=run_id,
                job_name=job_name,
                job_namespace=job_namespace,
                error_message=error_message,
                inputs=inputs,
                outputs=outputs,
            )
        return emit_run_event_fn(
            event_type=event_type,
            run_id=run_id,
            job_name=job_name,
            job_namespace=job_namespace,
            inputs=inputs,
            outputs=outputs,
        )

    def run():
        # Emit START for each task (best-effort: we don't have per-task start time from API)
        if dag and emit_run_event_fn:
            for task in dag.tasks:
                task_run_id = f"{pipeline_run_id}-{task.task_name}"
                task_job_name = f"{pipeline_job_name}/{task.task_name}"
                emit_run_event_fn(
                    event_type="START",
                    run_id=task_run_id,
                    job_name=task_job_name,
                    job_namespace=job_namespace,
                )

        _run_tracker_loop(
            run_id=run_id,
            pipeline_run_id=pipeline_run_id,
            pipeline_job_name=pipeline_job_name,
            pipeline_job_namespace=job_namespace,
            pipeline_name=pipeline_name,
            dag=dag,
            get_run_fn=get_run_fn,
            emit_complete_fn=emit_complete_fn,
            emit_fail_fn=emit_fail_fn,
            emit_task_fn=emit_task_event,
            poll_interval_seconds=poll_interval_seconds,
            max_poll_time_seconds=max_poll_time_seconds,
        )

    t = threading.Thread(target=run, daemon=True)
    t.start()
