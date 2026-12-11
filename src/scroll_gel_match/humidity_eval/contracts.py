"""Public contracts for ranking reconciliation, five-mode parity, and throughput benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RankingDriftReport:
    """Reconciliation result comparing two ranking runs over the same vitrines."""

    baseline_label: str
    candidate_label: str
    vitrine_count: int
    exact_order_matches: int
    top1_agreement_ratio: float
    max_score_residual: float
    mean_score_residual: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModeParityEntry:
    """Parity outcome of one execution mode against the merged full-batch baseline."""

    mode_name: str
    shard_count: int
    digest_matches: bool
    max_weight_residual: float
    max_score_residual: float
    exact_ranking_match: bool
    weights_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FiveModeParityReport:
    """Aggregated equivalence audit across single, micro-batch, merged, shuffled, and hall shards."""

    rule_epoch: str
    tolerance: float
    active_pair_count: int
    baseline_digest_sha256: str
    baseline_weights_sha256: str
    modes: tuple[ModeParityEntry, ...]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch, "tolerance": self.tolerance,
            "active_pair_count": self.active_pair_count,
            "baseline_digest_sha256": self.baseline_digest_sha256,
            "baseline_weights_sha256": self.baseline_weights_sha256,
            "all_passed": self.all_passed, "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class ThroughputBenchReport:
    """O(N) latency, throughput, and peak tracemalloc memory metrics."""

    num_cases: int
    batch_size: int
    total_pairs: int
    elapsed_ms: float
    throughput_cases_per_sec: float
    throughput_pairs_per_sec: float
    p95_ms: float
    peak_kb: float
    parity_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cases": self.num_cases, "batch_size": self.batch_size, "total_pairs": self.total_pairs,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_cases_per_sec": round(self.throughput_cases_per_sec, 2),
            "throughput_pairs_per_sec": round(self.throughput_pairs_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4), "peak_kb": round(self.peak_kb, 2),
            "parity_verified": self.parity_verified,
        }
