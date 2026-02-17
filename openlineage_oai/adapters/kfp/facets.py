"""
KFP-specific OpenLineage facets.

Provides facets for pipeline runs, task runs, and artifact references
without depending on MLMD.
"""

from typing import Any, Optional

DEFAULT_PRODUCER = "https://github.com/openlineage-oai"
SCHEMA_BASE = "https://openlineage.io/spec/facets/1-0-0"


def create_kfp_pipeline_facet(
    pipeline_name: str,
    run_id: str,
    experiment_id: Optional[str] = None,
    display_name: Optional[str] = None,
    producer: str = DEFAULT_PRODUCER,
) -> dict[str, Any]:
    """
    Create a custom facet for KFP pipeline run context.

    Used as job facet on the pipeline-level OpenLineage job.
    """
    facet = {
        "_producer": producer,
        "_schemaURL": f"{SCHEMA_BASE}/DocumentationJobFacet.json",
        "pipeline_name": pipeline_name,
        "kfp_run_id": run_id,
    }
    if experiment_id:
        facet["experiment_id"] = experiment_id
    if display_name:
        facet["display_name"] = display_name
    return {"kfp_pipeline": facet}


def create_kfp_task_facet(
    task_name: str,
    component_name: str,
    pipeline_name: str,
    pipeline_run_id: str,
    producer: str = DEFAULT_PRODUCER,
) -> dict[str, Any]:
    """
    Create a custom facet for KFP task (component execution) context.

    Used as job facet on task-level OpenLineage jobs; links task to pipeline.
    """
    return {
        "kfp_task": {
            "_producer": producer,
            "_schemaURL": f"{SCHEMA_BASE}/DocumentationJobFacet.json",
            "task_name": task_name,
            "component_name": component_name,
            "pipeline_name": pipeline_name,
            "pipeline_run_id": pipeline_run_id,
        }
    }


def create_kfp_artifact_facet(
    artifact_name: str,
    task_name: Optional[str] = None,
    parameter_name: Optional[str] = None,
    producer: str = DEFAULT_PRODUCER,
) -> dict[str, Any]:
    """
    Create a dataset facet for KFP artifact (input/output) reference.

    Used to tag input/output datasets with KFP context.
    """
    facet = {
        "_producer": producer,
        "_schemaURL": f"{SCHEMA_BASE}/DocumentationDatasetFacet.json",
        "artifact_name": artifact_name,
    }
    if task_name:
        facet["task_name"] = task_name
    if parameter_name:
        facet["parameter_name"] = parameter_name
    return {"kfp_artifact": facet}
