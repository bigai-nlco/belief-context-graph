"""Monotonic prefix graph construction."""

from bcg import _package_version as _bcg_version

__version__ = _bcg_version()

from .graph import BeliefGraph
from .pipeline import (
    BeliefGraphOptions,
    BeliefGraphPipeline,
    BeliefGraphRunPaths,
    BeliefGraphRunResult,
)
from .graph_builder import BeliefGraphBuilder
from .options import GraphBuildSettings

__all__ = [
    "BeliefGraph",
    "BeliefGraphOptions",
    "BeliefGraphPipeline",
    "BeliefGraphRunPaths",
    "BeliefGraphRunResult",
    "BeliefGraphBuilder",
    "GraphBuildSettings",
    "__version__",
]
