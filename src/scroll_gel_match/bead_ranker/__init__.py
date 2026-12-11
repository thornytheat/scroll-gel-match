"""Rule-epoch-locked silica-gel grade ranking model with deterministic micro-batch gradient accumulation."""

from .contracts import (
    GradientShardAccumulator,
    RankedSilicaCandidate,
    RankerConfig,
    RankerEpochMismatchError,
    RankerWeights,
    VitrineRankingResult,
)
from .service import BeadRankerService, default_ranker_weights

__all__ = [
    "BeadRankerService",
    "GradientShardAccumulator",
    "RankedSilicaCandidate",
    "RankerConfig",
    "RankerEpochMismatchError",
    "RankerWeights",
    "VitrineRankingResult",
    "default_ranker_weights",
]
