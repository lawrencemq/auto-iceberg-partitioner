"""Workload-driven partitioning and clustering recommendations for Apache Iceberg tables.

Implements the select -> verify -> commit approach of AutoLiquid (Nakandala et al.,
PVLDB 19(12), 2026) for Iceberg partition specs and write orderings.
"""

from .advisor import Advisor, CandidateReport, Recommendation
from .config import AdvisorConfig
from .joins import Dimension
from .metadata import TableProfile
from .model import Layout, PartitionFieldSpec, Predicate, Scan, SortSpec
from .state import FeedbackStore
from .workload import Workload

__all__ = [
    "Advisor",
    "AdvisorConfig",
    "CandidateReport",
    "Dimension",
    "FeedbackStore",
    "Layout",
    "PartitionFieldSpec",
    "Predicate",
    "Recommendation",
    "Scan",
    "SortSpec",
    "TableProfile",
    "Workload",
]

__version__ = "0.1.0"
