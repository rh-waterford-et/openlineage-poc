"""Unit tests for KFP pipeline spec parser."""

import pytest

from openlineage_oai.adapters.kfp.pipeline_parser import (
    PipelineDAG,
    parse_pipeline_spec_from_dict,
    load_pipeline_spec_from_file,
    parse_pipeline_from_file,
)


def test_parse_minimal_spec() -> None:
    spec = {
        "pipelineInfo": {"name": "my-pipeline"},
        "root": {
            "inputDefinitions": {"parameters": {"x": {}}},
            "outputDefinitions": {"parameters": {"out": {}}},
            "dag": {"tasks": {}},
        },
        "components": {},
    }
    dag = parse_pipeline_spec_from_dict(spec)
    assert dag.pipeline_name == "my-pipeline"
    assert dag.root_inputs == ["x"]
    assert dag.root_outputs == ["out"]
    assert dag.tasks == []


def test_parse_spec_with_tasks() -> None:
    spec = {
        "pipelineInfo": {"name": "add-multiply"},
        "root": {
            "inputDefinitions": {"parameters": {"a": {}, "b": {}}},
            "outputDefinitions": {"parameters": {"result": {}}},
            "dag": {
                "tasks": {
                    "add-task": {
                        "componentRef": {"name": "add-comp"},
                        "inputs": {"parameterValues": {"x": 1, "y": {"componentInputParameter": "other.output"}}},
                    },
                    "mult-task": {
                        "componentRef": {"name": "mult-comp"},
                        "inputs": {"parameterValues": {"v": {"componentInputParameter": "add-task.sum"}}},
                    },
                }
            },
        },
        "components": {
            "add-comp": {"outputDefinitions": {"parameters": {"sum": {}}}},
            "mult-comp": {"outputDefinitions": {"parameters": {"result": {}}}},
        },
    }
    dag = parse_pipeline_spec_from_dict(spec)
    assert dag.pipeline_name == "add-multiply"
    assert dag.root_inputs == ["a", "b"]
    assert dag.root_outputs == ["result"]
    assert len(dag.tasks) == 2
    names = {t.task_name: t.component_name for t in dag.tasks}
    assert names["add-task"] == "add-comp"
    assert names["mult-task"] == "mult-comp"
    add_task = dag.task_by_name["add-task"]
    assert len(add_task.inputs) >= 1
    assert len(add_task.outputs) >= 1
