"""
KFP v2 adapter for OpenLineage.

Extends Kubeflow Pipelines (KFP v2) SDK so that pipeline and task runs
automatically emit OpenLineage events. No user API changes; no OpenLineage
code in user pipelines; no MLMD dependency. Compatible with future KFP
Model Registry.

Usage:
    import openlineage_oai
    openlineage_oai.init(url="http://marquez:5000", tools=["kfp"])

    from kfp import client
    client = kfp.Client(host="...")
    result = client.create_run_from_pipeline_func(my_pipeline, arguments={...})
    # Pipeline START emitted; COMPLETE/FAIL and task events emitted when run finishes.
"""

from openlineage_oai.adapters.base import ToolAdapter
from openlineage_oai.adapters.kfp.client_wrapper import (
    install_kfp_client_patch,
    uninstall_kfp_client_patch,
)


class KFPAdapter(ToolAdapter):
    """
    KFP v2 adapter: patches kfp.client.Client to emit OpenLineage on run create/completion.

    - Pipeline run: START when create_run_* returns; COMPLETE/FAIL when run reaches terminal state.
    - Task runs: START (best-effort) and COMPLETE/FAIL with inputs/outputs for DAG lineage.
    - No MLMD; uses only KFP Run API (get_run). Compatible with Model Registry migration.
    """

    def get_tool_name(self) -> str:
        return "kfp"

    def install_hooks(self) -> None:
        """Patch KFP Client so create_run_from_pipeline_* emit OpenLineage."""
        try:
            import kfp.client  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "KFP is not installed. Install it with: pip install kfp"
            ) from e
        install_kfp_client_patch(
            emitter=self.emitter,
            namespace=self.namespace,
        )
        self._installed = True

    def uninstall_hooks(self) -> None:
        """Restore original KFP Client methods."""
        uninstall_kfp_client_patch()
        self._installed = False


__all__ = [
    "KFPAdapter",
    "install_kfp_client_patch",
    "uninstall_kfp_client_patch",
]
