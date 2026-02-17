"""
Wrap KFP Client to emit OpenLineage events on pipeline/task runs.

Patches kfp.client.Client so that:
- create_run_from_pipeline_func / create_run_from_pipeline_package emit pipeline START
  and schedule background completion tracking (COMPLETE/FAIL + task events).
User API is unchanged: same methods, same return types.
"""

from __future__ import annotations

import functools
import logging
import os
import tempfile
from typing import Any, Callable, Optional

from openlineage_oai.adapters.kfp.facets import create_kfp_pipeline_facet
from openlineage_oai.adapters.kfp.pipeline_parser import (
    PipelineDAG,
    parse_pipeline_from_file,
)
from openlineage_oai.adapters.kfp.run_tracker import start_run_tracker
from openlineage_oai.utils.naming import build_job_name, sanitize_name

logger = logging.getLogger(__name__)

# Env: disable background tracking (only emit START)
ENV_KFP_TRACK_COMPLETION = "OPENLINEAGE_KFP_TRACK_COMPLETION"
ENV_KFP_POLL_INTERVAL = "OPENLINEAGE_KFP_POLL_INTERVAL"
ENV_KFP_POLL_TIMEOUT = "OPENLINEAGE_KFP_POLL_TIMEOUT"


def _get_pipeline_name_from_func(pipeline_func: Any) -> str:
    """Get pipeline name from a @dsl.pipeline function."""
    return getattr(pipeline_func, "name", None) or getattr(
        pipeline_func, "pipeline_name", None
    ) or (pipeline_func.__name__ if hasattr(pipeline_func, "__name__") else "pipeline")


def _compile_and_parse_dag(pipeline_func: Any) -> tuple[Optional[PipelineDAG], Optional[str], str]:
    """
    Compile pipeline function to temp YAML and parse DAG.

    Returns:
        (dag, temp_file_path, pipeline_name). temp_file_path is None if compile failed.
    """
    try:
        from kfp import compiler
        from kfp.dsl import base_component

        if not isinstance(pipeline_func, base_component.BaseComponent):
            return None, None, _get_pipeline_name_from_func(pipeline_func)

        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            path = f.name
        try:
            compiler.Compiler().compile(pipeline_func=pipeline_func, package_path=path)
            dag = parse_pipeline_from_file(path)
            return dag, path, dag.pipeline_name
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
    except Exception as e:
        logger.debug("Could not compile pipeline for lineage: %s", e)
        return None, None, _get_pipeline_name_from_func(pipeline_func)


# Module-level state set by KFPAdapter.install_hooks(); used by patched Client methods.
_kfp_emitter: Optional[Any] = None
_kfp_namespace: str = "default"
_kfp_track_completion: bool = True
_kfp_poll_interval: int = 10
_kfp_poll_timeout: Optional[int] = None


def _patch_client_class(
    ClientClass: type,
    emitter: Any,
    namespace: str,
    track_completion: bool,
    poll_interval_seconds: int,
    max_poll_time_seconds: Optional[int],
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """
    Patch KFP Client class so that all instances emit OpenLineage events.

    Returns the original methods so uninstall can restore them.
    """
    global _kfp_emitter, _kfp_namespace, _kfp_track_completion, _kfp_poll_interval, _kfp_poll_timeout
    global _original_create_from_func, _original_create_from_package
    _kfp_emitter = emitter
    _kfp_namespace = namespace
    _kfp_track_completion = track_completion
    _kfp_poll_interval = poll_interval_seconds
    _kfp_poll_timeout = max_poll_time_seconds

    original_create_from_func = ClientClass.create_run_from_pipeline_func
    original_create_from_package = ClientClass.create_run_from_pipeline_package

    def _emit_pipeline_start(
        run_id: str,
        pipeline_name: str,
        experiment_id: Optional[str],
        display_name: Optional[str],
    ) -> None:
        if not _kfp_emitter or not _kfp_emitter.is_enabled:
            return
        job_name = build_job_name(
            tool="kfp",
            name=run_id,
            context=sanitize_name(pipeline_name) or "pipeline",
        )
        job_facets = create_kfp_pipeline_facet(
            pipeline_name=pipeline_name,
            run_id=run_id,
            experiment_id=experiment_id,
            display_name=display_name,
        )
        _kfp_emitter.emit_start(
            run_id=run_id,
            job_name=job_name,
            job_namespace=_kfp_namespace,
            job_facets=job_facets,
        )

    @functools.wraps(original_create_from_func)
    def create_run_from_pipeline_func_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        pipeline_func = args[0] if args else kwargs.get("pipeline_func")
        experiment_id = kwargs.get("experiment_id")
        run_name = kwargs.get("run_name")

        result = original_create_from_func(self, *args, **kwargs)
        run_id = getattr(result, "run_id", None)
        if not run_id or not _kfp_emitter:
            return result

        dag, temp_path, pipeline_name = _compile_and_parse_dag(pipeline_func)
        _emit_pipeline_start(
            run_id=run_id,
            pipeline_name=pipeline_name,
            experiment_id=experiment_id,
            display_name=run_name,
        )

        if _kfp_track_completion:
            start_run_tracker(
                run_id=run_id,
                pipeline_file=None,
                pipeline_name=pipeline_name,
                experiment_id=experiment_id,
                get_run_fn=lambda rid: self.get_run(rid),
                emit_start_fn=_kfp_emitter.emit_start,
                emit_complete_fn=_kfp_emitter.emit_complete,
                emit_fail_fn=_kfp_emitter.emit_fail,
                emit_run_event_fn=_kfp_emitter.emit_run_event,
                job_namespace=_kfp_namespace,
                poll_interval_seconds=_kfp_poll_interval,
                max_poll_time_seconds=_kfp_poll_timeout,
                dag=dag,
            )
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        return result

    @functools.wraps(original_create_from_package)
    def create_run_from_pipeline_package_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        pipeline_file = args[0] if args else kwargs.get("pipeline_file")
        experiment_id = kwargs.get("experiment_id")
        run_name = kwargs.get("run_name")

        result = original_create_from_package(self, *args, **kwargs)
        run_id = getattr(result, "run_id", None)
        if not run_id or not _kfp_emitter:
            return result

        pipeline_name = "pipeline"
        if pipeline_file:
            try:
                dag = parse_pipeline_from_file(pipeline_file)
                pipeline_name = dag.pipeline_name
            except Exception as e:
                logger.debug("Could not parse pipeline file for lineage: %s", e)

        _emit_pipeline_start(
            run_id=run_id,
            pipeline_name=pipeline_name,
            experiment_id=experiment_id,
            display_name=run_name,
        )

        if _kfp_track_completion:
            dag_from_file = None
            if pipeline_file:
                try:
                    dag_from_file = parse_pipeline_from_file(pipeline_file)
                except Exception:
                    pass
            start_run_tracker(
                run_id=run_id,
                pipeline_file=pipeline_file,
                pipeline_name=pipeline_name,
                experiment_id=experiment_id,
                get_run_fn=lambda rid: self.get_run(rid),
                emit_start_fn=_kfp_emitter.emit_start,
                emit_complete_fn=_kfp_emitter.emit_complete,
                emit_fail_fn=_kfp_emitter.emit_fail,
                emit_run_event_fn=_kfp_emitter.emit_run_event,
                job_namespace=_kfp_namespace,
                poll_interval_seconds=_kfp_poll_interval,
                max_poll_time_seconds=_kfp_poll_timeout,
                dag=dag_from_file,
            )
        return result

    global _original_create_from_func, _original_create_from_package
    _original_create_from_func = original_create_from_func
    _original_create_from_package = original_create_from_package
    ClientClass.create_run_from_pipeline_func = create_run_from_pipeline_func_wrapper
    ClientClass.create_run_from_pipeline_package = create_run_from_pipeline_package_wrapper
    return original_create_from_func, original_create_from_package


_original_create_from_func: Optional[Callable[..., Any]] = None
_original_create_from_package: Optional[Callable[..., Any]] = None


def _unpatch_client_class(ClientClass: type) -> None:
    """Restore original Client methods. Call with kfp.client.Client."""
    global _original_create_from_func, _original_create_from_package
    if _original_create_from_func is not None:
        ClientClass.create_run_from_pipeline_func = _original_create_from_func
        _original_create_from_func = None
    if _original_create_from_package is not None:
        ClientClass.create_run_from_pipeline_package = _original_create_from_package
        _original_create_from_package = None
    global _kfp_emitter
    _kfp_emitter = None


def _parse_bool_env(name: str, default: bool) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def _parse_int_env(name: str, default: Optional[int]) -> Optional[int]:
    val = os.environ.get(name, "").strip()
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def uninstall_kfp_client_patch() -> None:
    """Restore original KFP Client methods. Called by KFPAdapter.uninstall_hooks()."""
    try:
        import kfp.client
        _unpatch_client_class(kfp.client.Client)
    except ImportError:
        pass


def install_kfp_client_patch(
    emitter: Any,
    namespace: str,
    track_completion: Optional[bool] = None,
    poll_interval_seconds: Optional[int] = None,
    max_poll_time_seconds: Optional[int] = None,
) -> None:
    """
    Patch KFP Client class. Called by KFPAdapter.install_hooks().
    """
    import kfp.client  # noqa: F401

    ClientClass = kfp.client.Client
    track = track_completion if track_completion is not None else _parse_bool_env(ENV_KFP_TRACK_COMPLETION, True)
    interval = poll_interval_seconds if poll_interval_seconds is not None else _parse_int_env(ENV_KFP_POLL_INTERVAL, 10) or 10
    timeout = max_poll_time_seconds if max_poll_time_seconds is not None else _parse_int_env(ENV_KFP_POLL_TIMEOUT, None)
    _patch_client_class(
        ClientClass,
        emitter=emitter,
        namespace=namespace,
        track_completion=track,
        poll_interval_seconds=interval,
        max_poll_time_seconds=timeout,
    )