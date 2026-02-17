"""Unit tests for KFP adapter."""

import pytest

from openlineage_oai.adapters.kfp import KFPAdapter
from openlineage_oai.core.emitter import OpenLineageEmitter
from openlineage_oai.core.config import OpenLineageConfig


@pytest.fixture
def emitter() -> OpenLineageEmitter:
    config = OpenLineageConfig(url="http://test:5000", namespace="test-ns")
    return OpenLineageEmitter(config)


@pytest.fixture
def adapter(emitter: OpenLineageEmitter) -> KFPAdapter:
    return KFPAdapter(emitter=emitter, namespace="test-ns")


def test_adapter_tool_name(adapter: KFPAdapter) -> None:
    assert adapter.get_tool_name() == "kfp"


def test_adapter_install_uninstall(adapter: KFPAdapter) -> None:
    assert not adapter.is_installed
    adapter.install_hooks()
    assert adapter.is_installed
    adapter.uninstall_hooks()
    assert not adapter.is_installed


def test_adapter_build_job_name(adapter: KFPAdapter) -> None:
    name = adapter.build_job_name("my-run", context="my-pipeline")
    assert "kfp" in name
    assert "my-pipeline" in name or "mypipeline" in name
    assert "my-run" in name or "myrun" in name
