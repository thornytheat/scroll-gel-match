"""Public contracts for rule-epoch-locked silica-gel ranking weights and gradient accumulators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class RankerEpochMismatchError(ValueError):
    """Raised when vectors or accumulators belong to a different curation rule_epoch."""


@dataclass(frozen=True)
class RankerConfig:
    """Hyperparameters for regularized ranking step and gradient norm clipping."""

    learning_rate: float = 0.08
    l2_reg: float = 0.015
    max_grad_norm: float = 2.0
    score_rounding_digits: int = 12


@dataclass(frozen=True)
class RankerWeights:
    """Versioned linear ranking model parameters locked to a rule_epoch."""

    rule_epoch: str
    weights: tuple[float, ...]
    bias: float
    step_count: int = 0
    weights_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class GradientShardAccumulator:
    """Associative high-precision gradient sum for one or more micro-batches."""

    rule_epoch: str
    active_count: int
    total_weight_str: str
    grad_weights_str: tuple[str, ...]
    grad_bias_str: str
    loss_sum_str: str

    @property
    def mean_loss(self) -> float:
        w = float(self.total_weight_str)
        return 0.0 if w <= 0.0 else float(self.loss_sum_str) / w

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["grad_weights_str"] = list(self.grad_weights_str)
        return data


@dataclass(frozen=True)
class RankedSilicaCandidate:
    """One ranked silica-gel grade candidate for a vitrine."""

    vitrine_id: str
    hall_id: str
    grade_code: str
    rank_position: int
    score: float
    safety_margin_rank: int
    reliability_weight: float
    protected_rare: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VitrineRankingResult:
    """Deterministic ranked silica-gel recommendations for one vitrine."""

    vitrine_id: str
    hall_id: str
    rule_epoch: str
    top_grade_code: str
    candidates: tuple[RankedSilicaCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "vitrine_id": self.vitrine_id, "hall_id": self.hall_id,
            "rule_epoch": self.rule_epoch, "top_grade_code": self.top_grade_code,
            "candidates": [c.to_dict() for c in self.candidates],
        }
