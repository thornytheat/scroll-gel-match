"""Deterministic silica-gel ranking service with epoch isolation and clipped gradient steps."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from scroll_gel_match.mold_guard.contracts import GuardAuditReport
from scroll_gel_match.rh_scaler.contracts import FEATURE_NAMES, ScaledCandidateVector

from .contracts import (
    GradientShardAccumulator,
    RankedSilicaCandidate,
    RankerConfig,
    RankerEpochMismatchError,
    RankerWeights,
    VitrineRankingResult,
)

DECIMAL_PREC = 50
ZERO, ONE = Decimal(0), Decimal(1)
DEFAULT_BASE_WEIGHTS: tuple[float, ...] = (-0.35, -0.55, -0.22, -0.18, 0.65)
DEFAULT_BASE_BIAS = 0.15


def _fmt(val: Decimal) -> str:
    norm = val.normalize()
    return "0" if norm == ZERO else format(norm, "f")


def _compute_weights_sha256(rule_epoch: str, weights: Sequence[float], bias: float, step: int) -> str:
    payload = {"rule_epoch": rule_epoch, "weights": [f"{w:.15e}" for w in weights], "bias": f"{bias:.15e}", "step": step}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def default_ranker_weights(
    rule_epoch: str,
    weights: Sequence[float] | None = None,
    bias: float = DEFAULT_BASE_BIAS,
    step_count: int = 0,
) -> RankerWeights:
    """Create initial RankerWeights locked to a curation rule epoch."""
    vec = tuple(float(w) for w in (weights if weights is not None else DEFAULT_BASE_WEIGHTS))
    if len(vec) != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} weights, got {len(vec)}")
    return RankerWeights(rule_epoch, vec, float(bias), int(step_count), _compute_weights_sha256(rule_epoch, vec, float(bias), int(step_count)))


def _sigmoid_decimal(logit: Decimal) -> Decimal:
    clamped = max(Decimal("-30"), min(Decimal("30"), logit))
    return (ONE / (ONE + (-clamped).exp())) if clamped >= ZERO else (clamped.exp() / (ONE + clamped.exp()))


def _bce_decimal(logit: Decimal, target: Decimal) -> Decimal:
    clamped = max(Decimal("-30"), min(Decimal("30"), logit))
    softplus = (clamped + (ONE + (-clamped).exp()).ln()) if clamped >= ZERO else (ONE + clamped.exp()).ln()
    return softplus - target * clamped


class BeadRankerService:
    """Stateful epoch-locked ranker supporting invariant micro-batch accumulation and rollover."""

    def __init__(self, rule_epoch: str, initial_weights: RankerWeights | None = None, config: RankerConfig | None = None) -> None:
        self._config = config if config is not None else RankerConfig()
        if initial_weights is not None and initial_weights.rule_epoch != rule_epoch:
            raise RankerEpochMismatchError(f"Weights epoch '{initial_weights.rule_epoch}' != '{rule_epoch}'")
        self._weights = initial_weights if initial_weights is not None else default_ranker_weights(rule_epoch)
        self._pending = self._empty_accumulator(rule_epoch)

    @property
    def rule_epoch(self) -> str:
        return self._weights.rule_epoch

    @property
    def weights(self) -> RankerWeights:
        return self._weights

    @property
    def pending_accumulator(self) -> GradientShardAccumulator:
        return self._pending

    def _empty_accumulator(self, rule_epoch: str) -> GradientShardAccumulator:
        return GradientShardAccumulator(rule_epoch, 0, "0", tuple("0" for _ in FEATURE_NAMES), "0", "0")

    def switch_rule_epoch(self, new_rule_epoch: str, new_weights: RankerWeights | None = None) -> RankerWeights:
        """Roll over to a new curation rule epoch and forcibly zero pending gradient buffers."""
        if new_weights is not None and new_weights.rule_epoch != new_rule_epoch:
            raise RankerEpochMismatchError(f"Weights epoch '{new_weights.rule_epoch}' != '{new_rule_epoch}'")
        self._weights = new_weights if new_weights is not None else default_ranker_weights(new_rule_epoch)
        self._pending = self._empty_accumulator(new_rule_epoch)
        return self._weights

    def compute_shard_gradient(
        self,
        vectors: Iterable[ScaledCandidateVector],
        sample_weights: Mapping[tuple[str, str, int], float] | None = None,
        weights_override: RankerWeights | None = None,
    ) -> GradientShardAccumulator:
        """Compute exact order-invariant gradient sum for a micro-batch or hall shard."""
        active_w = weights_override if weights_override is not None else self._weights
        ordered, dim = sorted(vectors, key=lambda v: v.canonical_key), len(FEATURE_NAMES)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            w_dec, b_dec = [Decimal(str(x)) for x in active_w.weights], Decimal(str(active_w.bias))
            grad_w, grad_b, total_w, loss_sum, active_cnt = [ZERO] * dim, ZERO, ZERO, ZERO, 0
            for vec in ordered:
                if vec.rule_epoch != active_w.rule_epoch:
                    raise RankerEpochMismatchError(f"Vector epoch '{vec.rule_epoch}' != '{active_w.rule_epoch}'")
                rel_w = 1.0 if sample_weights is None else float(sample_weights.get(vec.canonical_key, 1.0))
                if not vec.active_mask or rel_w <= 0.0:
                    continue
                sw, x_dec = Decimal(str(rel_w)), [Decimal(str(val)) for val in vec.features]
                logit = b_dec + sum((w_dec[i] * x_dec[i] for i in range(dim)), ZERO)
                target = Decimal(str(vec.relevance_label))
                err = (_sigmoid_decimal(logit) - target) * sw
                for i in range(dim):
                    grad_w[i] += err * x_dec[i]
                grad_b, loss_sum, total_w, active_cnt = grad_b + err, loss_sum + sw * _bce_decimal(logit, target), total_w + sw, active_cnt + 1
            return GradientShardAccumulator(active_w.rule_epoch, active_cnt, _fmt(total_w), tuple(_fmt(g) for g in grad_w), _fmt(grad_b), _fmt(loss_sum))

    def merge_accumulators(self, accumulators: Sequence[GradientShardAccumulator]) -> GradientShardAccumulator:
        """Associatively sum gradient shard accumulators from the same rule_epoch."""
        if not accumulators:
            return self._empty_accumulator(self._weights.rule_epoch)
        epoch, dim = accumulators[0].rule_epoch, len(FEATURE_NAMES)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            active_cnt, total_w, grad_b, loss_sum, grad_w = 0, ZERO, ZERO, ZERO, [ZERO] * dim
            for acc in accumulators:
                if acc.rule_epoch != epoch:
                    raise RankerEpochMismatchError(f"Gradient epoch '{acc.rule_epoch}' != '{epoch}'")
                active_cnt += acc.active_count
                total_w, grad_b, loss_sum = total_w + Decimal(acc.total_weight_str), grad_b + Decimal(acc.grad_bias_str), loss_sum + Decimal(acc.loss_sum_str)
                for i in range(dim):
                    grad_w[i] += Decimal(acc.grad_weights_str[i])
            return GradientShardAccumulator(epoch, active_cnt, _fmt(total_w), tuple(_fmt(g) for g in grad_w), _fmt(grad_b), _fmt(loss_sum))

    def accumulate_micro_batch(
        self, vectors: Iterable[ScaledCandidateVector], sample_weights: Mapping[tuple[str, str, int], float] | None = None
    ) -> GradientShardAccumulator:
        """Accumulate a micro-batch into the pending buffer without mutating weights yet."""
        self._pending = self.merge_accumulators((self._pending, self.compute_shard_gradient(vectors, sample_weights=sample_weights)))
        return self._pending

    def apply_accumulated_step(self, accumulator: GradientShardAccumulator | None = None) -> RankerWeights:
        """Apply one regularized, L2-norm-clipped gradient step and clear pending buffer."""
        acc = accumulator if accumulator is not None else self._pending
        if acc.rule_epoch != self._weights.rule_epoch:
            raise RankerEpochMismatchError(f"Accumulator epoch '{acc.rule_epoch}' != '{self._weights.rule_epoch}'")
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            total_w = Decimal(acc.total_weight_str)
            if acc.active_count == 0 or total_w <= ZERO:
                if accumulator is None:
                    self._pending = self._empty_accumulator(self._weights.rule_epoch)
                return self._weights
            lr, l2, max_norm = Decimal(str(self._config.learning_rate)), Decimal(str(self._config.l2_reg)), Decimal(str(self._config.max_grad_norm))
            w_cur, b_cur = [Decimal(str(x)) for x in self._weights.weights], Decimal(str(self._weights.bias))
            avg_gw = [(Decimal(acc.grad_weights_str[i]) / total_w) + l2 * w_cur[i] for i in range(len(w_cur))]
            avg_gb = Decimal(acc.grad_bias_str) / total_w
            grad_norm = (avg_gb * avg_gb + sum((g * g for g in avg_gw), ZERO)).sqrt()
            clip_scale = ONE if grad_norm <= max_norm or grad_norm == ZERO else (max_norm / grad_norm)
            next_w = [float(w_cur[i] - lr * avg_gw[i] * clip_scale) for i in range(len(w_cur))]
            next_b = float(b_cur - lr * avg_gb * clip_scale)
            if not all(math.isfinite(val) for val in next_w + [next_b]):
                raise ArithmeticError("Non-finite ranker weight encountered after update")
        next_step = self._weights.step_count + 1
        self._weights = RankerWeights(self._weights.rule_epoch, tuple(next_w), next_b, next_step, _compute_weights_sha256(self._weights.rule_epoch, next_w, next_b, next_step))
        if accumulator is None:
            self._pending = self._empty_accumulator(self._weights.rule_epoch)
        return self._weights

    def score_and_rank(
        self,
        vectors: Iterable[ScaledCandidateVector],
        guard_report: GuardAuditReport | None = None,
        weights_override: RankerWeights | None = None,
    ) -> tuple[VitrineRankingResult, ...]:
        """Deterministically score and rank candidate silica grades per vitrine."""
        active_w = weights_override if weights_override is not None else self._weights
        decision_map = {d.canonical_key: d for d in guard_report.decisions} if guard_report is not None else {}
        grouped: dict[str, list[ScaledCandidateVector]] = {}
        for vec in vectors:
            if vec.rule_epoch != active_w.rule_epoch:
                raise RankerEpochMismatchError(f"Vector epoch '{vec.rule_epoch}' != '{active_w.rule_epoch}'")
            if vec.active_mask:
                grouped.setdefault(vec.vitrine_id, []).append(vec)
        results: list[VitrineRankingResult] = []
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            w_dec, b_dec = [Decimal(str(x)) for x in active_w.weights], Decimal(str(active_w.bias))
            for vid in sorted(grouped):
                scored: list[tuple[tuple[float, int, str], RankedSilicaCandidate]] = []
                for vec in sorted(grouped[vid], key=lambda v: v.canonical_key):
                    logit = b_dec + sum((w_dec[i] * Decimal(str(f)) for i, f in enumerate(vec.features)), ZERO)
                    score_val = round(float(_sigmoid_decimal(logit)), self._config.score_rounding_digits)
                    dec = decision_map.get(vec.canonical_key)
                    cand = RankedSilicaCandidate(vec.vitrine_id, vec.hall_id, vec.grade_code, 0, score_val, vec.safety_margin_rank, dec.reliability_weight if dec else 1.0, dec.protected_rare if dec else False)
                    scored.append(((-score_val, vec.safety_margin_rank, vec.grade_code), cand))
                scored.sort(key=lambda pair: pair[0])
                ranked = tuple(RankedSilicaCandidate(c.vitrine_id, c.hall_id, c.grade_code, pos, c.score, c.safety_margin_rank, c.reliability_weight, c.protected_rare) for pos, (_, c) in enumerate(scored, start=1))
                results.append(VitrineRankingResult(vid, grouped[vid][0].hall_id, active_w.rule_epoch, ranked[0].grade_code if ranked else "", ranked))
        return tuple(results)
