"""
Generic URI-based DatasetSource for MLflow.

Why this exists
---------------
MLflow's ``from_pandas(source=...)`` accepts either a string or a
``DatasetSource`` object.  When it receives a **string**, it passes it
through a built-in resolver registry that recognises a handful of URI
schemes: S3, HTTP(S), HDFS, Delta, Spark, HuggingFace, and UC Volume.

Database connection URIs (``postgresql://``, ``mysql://``, ``jdbc:...``)
are **not** in that list.  Passing one as a plain string raises::

    MlflowException: Could not find a source information resolver
    for the specified dataset source: postgresql://...

This is a gap in MLflow -- PostgreSQL and other RDBMS URIs are common
data sources in ML pipelines, yet MLflow has no built-in resolver for
them.  Note that MLflow never actually *reads* from the source URI; the
resolver's job is just to wrap the string into a ``DatasetSource``
object so it can be serialised and stored.

When ``from_pandas`` receives a **DatasetSource object** instead of a
string, it skips resolution entirely and uses the object as-is.
``URIDatasetSource`` is a thin wrapper that does exactly this: it holds
an arbitrary URI, serialises it as ``{"uri": "..."}`` in the MLflow
tracking store, and satisfies all the ``DatasetSource`` abstract
methods.  No MLflow features are broken -- the only resolver method
that would use the URI is ``load()``, which in practice is never called
for datasets that are already in memory (the DataFrame was passed
directly to ``from_pandas``).

Usage
-----
::

    from openlineage_oai.adapters.mlflow.dataset_source import URIDatasetSource

    source = URIDatasetSource("postgresql://host:5432/warehouse.public.customer_features")
    dataset = mlflow.data.from_pandas(df, source=source, name="customer_features_view")
    mlflow.log_input(dataset, context="training")

The OpenLineage adapter then reads the serialised ``{"uri": "..."}``
from the MLflow entity, extracts the URI, and derives the correct
OpenLineage ``(namespace, name)`` via ``parse_ol_identity()``.
"""

from typing import Any

from mlflow.data.dataset_source import DatasetSource


class URIDatasetSource(DatasetSource):
    """A ``DatasetSource`` that wraps an arbitrary URI string.

    This allows any URI scheme (postgresql, mysql, jdbc, etc.) to be
    recorded as a dataset source in MLflow without requiring a built-in
    resolver.  The URI is stored as-is and can be retrieved later for
    lineage purposes.
    """

    def __init__(self, uri: str):
        self._uri = uri

    @staticmethod
    def _get_source_type() -> str:
        return "uri"

    def load(self) -> str:
        return self._uri

    @staticmethod
    def _can_resolve(raw_source: Any) -> bool:
        return False

    @classmethod
    def _resolve(cls, raw_source: Any) -> "URIDatasetSource":
        return cls(str(raw_source))

    def to_dict(self) -> dict[str, Any]:
        return {"uri": self._uri}

    @classmethod
    def from_dict(cls, source_dict: dict[Any, Any]) -> "URIDatasetSource":
        return cls(source_dict["uri"])
