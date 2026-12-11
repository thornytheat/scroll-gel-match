"""Five-mode parity verification, ranking residual reconciliation, and O(N) performance benchmarking."""

from .contracts import (
    FiveModeParityReport,
    ModeParityEntry,
    RankingDriftReport,
    ThroughputBenchReport,
)
from .service import HumidityEvalService, generate_synthetic_vitrines

__all__ = [
    "FiveModeParityReport",
    "HumidityEvalService",
    "ModeParityEntry",
    "RankingDriftReport",
    "ThroughputBenchReport",
    "generate_synthetic_vitrines",
]
