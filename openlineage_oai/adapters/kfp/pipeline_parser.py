"""
Parse KFP v2 pipeline spec to extract DAG, tasks, and artifacts.

Works with pipeline YAML (compiled PipelineSpec) to build:
- Pipeline name and root inputs/outputs
- Task list with component refs and input/output artifact names
- DAG lineage (which task outputs feed which task inputs)

No dependency on MLMD; uses only the pipeline spec structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from openlineage_oai.utils.naming import sanitize_name


@dataclass
class TaskArtifact:
    """Reference to an artifact (input or output) in the pipeline."""

    name: str
    task_name: Optional[str] = None  # If from upstream task
    parameter_name: Optional[str] = None


@dataclass
class TaskInfo:
    """Parsed task (component execution) info."""

    task_name: str
    component_name: str
    inputs: list[TaskArtifact] = field(default_factory=list)
    outputs: list[TaskArtifact] = field(default_factory=list)


@dataclass
class PipelineDAG:
    """Parsed pipeline DAG: name, root I/O, and tasks with lineage."""

    pipeline_name: str
    root_inputs: list[str] = field(default_factory=list)
    root_outputs: list[str] = field(default_factory=list)
    tasks: list[TaskInfo] = field(default_factory=list)
    task_by_name: dict[str, TaskInfo] = field(default_factory=dict)


def _normalize_pipeline_name(raw: str) -> str:
    """Sanitize pipeline name for use in job names."""
    return sanitize_name(raw) or "pipeline"


def _parse_task_inputs(inputs_section: dict[str, Any], task_name: str) -> list[TaskArtifact]:
    """Extract input artifact/parameter references from a task's inputs."""
    artifacts: list[TaskArtifact] = []
    if not inputs_section:
        return artifacts

    # parameterValues: scalar or reference to another task output
    param_vals = inputs_section.get("parameterValues") or inputs_section.get("parameters") or {}
    for param_name, val in param_vals.items():
        if isinstance(val, dict):
            # Component output reference: { componentInputParameter: "task_name.output_name" }
            ref = val.get("componentInputParameter") or val.get("runtimeValue")
            if isinstance(ref, str) and "." in ref:
                parts = ref.split(".", 1)
                artifacts.append(
                    TaskArtifact(
                        name=ref,
                        task_name=parts[0].strip(),
                        parameter_name=parts[1].strip() if len(parts) > 1 else None,
                    )
                )
            else:
                artifacts.append(TaskArtifact(name=param_name, parameter_name=param_name))
        else:
            # Literal (pipeline input or constant) - still track as input
            artifacts.append(TaskArtifact(name=param_name, parameter_name=param_name))

    # artifactValues: artifact references
    art_vals = inputs_section.get("artifactValues") or inputs_section.get("artifacts") or {}
    for art_name, art_ref in art_vals.items():
        if isinstance(art_ref, dict):
            ref = art_ref.get("componentInputArtifact") or art_ref.get("runtimeArtifact")
            if isinstance(ref, str):
                if "." in ref:
                    parts = ref.split(".", 1)
                    artifacts.append(
                        TaskArtifact(
                            name=ref,
                            task_name=parts[0].strip(),
                            parameter_name=parts[1].strip() if len(parts) > 1 else None,
                        )
                    )
                else:
                    artifacts.append(TaskArtifact(name=ref, parameter_name=art_name))
        else:
            artifacts.append(TaskArtifact(name=art_name, parameter_name=art_name))

    return artifacts


def _get_component_output_names(components: dict[str, Any], component_name: str) -> list[str]:
    """Get output parameter/artifact names for a component from the spec."""
    comp = components.get(component_name) or {}
    out_defs = comp.get("outputDefinitions") or comp.get("output_definitions") or {}
    params = out_defs.get("parameters") or {}
    artifacts = out_defs.get("artifacts") or {}
    names = list(params.keys()) + list(artifacts.keys())
    return names if names else ["output"]


def parse_pipeline_spec_from_dict(spec_dict: dict[str, Any]) -> PipelineDAG:
    """
    Parse a pipeline spec dictionary (e.g. from YAML) into PipelineDAG.

    Args:
        spec_dict: Root-level pipeline spec (pipelineInfo, root, components).

    Returns:
        PipelineDAG with pipeline name, root I/O, and task list.
    """
    pipeline_info = spec_dict.get("pipelineInfo") or spec_dict.get("pipeline_info") or {}
    pipeline_name = pipeline_info.get("name") or pipeline_info.get("title") or "unnamed"
    pipeline_name = _normalize_pipeline_name(pipeline_name)

    root = spec_dict.get("root") or {}
    input_defs = root.get("inputDefinitions") or root.get("input_definitions") or {}
    output_defs = root.get("outputDefinitions") or root.get("output_definitions") or {}

    root_inputs = list((input_defs.get("parameters") or {}).keys()) + list(
        (input_defs.get("artifacts") or {}).keys()
    )
    root_outputs = list((output_defs.get("parameters") or {}).keys()) + list(
        (output_defs.get("artifacts") or {}).keys()
    )

    dag = root.get("dag") or root.get("DAG") or {}
    tasks_spec = dag.get("tasks") or dag.get("Tasks") or {}
    components = spec_dict.get("components") or {}

    tasks: list[TaskInfo] = []
    task_by_name: dict[str, TaskInfo] = {}

    for task_name, task_spec in tasks_spec.items():
        comp_ref = task_spec.get("componentRef") or task_spec.get("component_ref") or {}
        comp_name = comp_ref.get("name") or comp_ref.get("reference") or "unknown"
        if isinstance(comp_name, dict):
            comp_name = comp_name.get("name") or "unknown"

        inputs_section = task_spec.get("inputs") or task_spec.get("Inputs") or {}
        input_list = _parse_task_inputs(inputs_section, task_name)

        output_names = _get_component_output_names(components, comp_name)
        output_list = [
            TaskArtifact(name=f"{task_name}.{out}", parameter_name=out) for out in output_names
        ]

        info = TaskInfo(
            task_name=task_name,
            component_name=comp_name,
            inputs=input_list,
            outputs=output_list,
        )
        tasks.append(info)
        task_by_name[task_name] = info

    return PipelineDAG(
        pipeline_name=pipeline_name,
        root_inputs=root_inputs,
        root_outputs=root_outputs,
        tasks=tasks,
        task_by_name=task_by_name,
    )


def load_pipeline_spec_from_file(package_path: str) -> dict[str, Any]:
    """
    Load pipeline spec dict from a KFP package file (.yaml, .yml, .zip, .tar.gz).

    Args:
        package_path: Path to pipeline package.

    Returns:
        First document from the pipeline YAML as a dict.
    """
    path = Path(package_path)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline package not found: {package_path}")

    if path.suffix in (".yaml", ".yml"):
        import yaml

        with open(path) as f:
            docs = list(yaml.safe_load_all(f))
        return docs[0] if docs else {}

    if path.suffix == ".gz" or path.name.endswith(".tar.gz") or path.name.endswith(".tgz"):
        import tarfile

        import yaml

        with tarfile.open(path, "r:gz") as tar:
            yaml_files = [m.name for m in tar.getmembers() if m.isfile() and m.name.endswith(".yaml")]
            chosen = "pipeline.yaml" if "pipeline.yaml" in yaml_files else (yaml_files[0] if yaml_files else None)
            if not chosen:
                raise ValueError("No pipeline YAML found in archive")
            with tar.extractfile(tar.getmember(chosen)) as f:
                docs = list(yaml.safe_load_all(f))
        return docs[0] if docs else {}

    if path.suffix == ".zip":
        import zipfile

        import yaml

        with zipfile.ZipFile(path, "r") as zf:
            yaml_files = [n for n in zf.namelist() if n.endswith(".yaml")]
            chosen = "pipeline.yaml" if "pipeline.yaml" in yaml_files else (yaml_files[0] if yaml_files else None)
            if not chosen:
                raise ValueError("No pipeline YAML found in zip")
            with zf.open(chosen) as f:
                docs = list(yaml.safe_load_all(f))
        return docs[0] if docs else {}

    raise ValueError(
        f"Unsupported pipeline package format: {path.suffix}. Use .yaml, .yml, .zip, or .tar.gz"
    )


def parse_pipeline_from_file(package_path: str) -> PipelineDAG:
    """
    Load and parse a pipeline package file into PipelineDAG.

    Args:
        package_path: Path to pipeline package (.yaml, .zip, .tar.gz).

    Returns:
        Parsed PipelineDAG.
    """
    spec_dict = load_pipeline_spec_from_file(package_path)
    return parse_pipeline_spec_from_dict(spec_dict)
