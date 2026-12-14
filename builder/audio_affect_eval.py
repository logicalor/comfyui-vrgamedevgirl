"""Pure evaluation harness for the optional Audio Affect Map.

This module contains metrics only. It never imports a model, reads audio, downloads anything or touches
the network. It is used by the Slice 0/4 benchmark to answer the go/no-go questions in the concrete
specification:

* scene-level Spearman rho for modeled valence and arousal against human labels;
* native-scale mean absolute error as a secondary diagnostic;
* trend macro-F1 over rising/falling/stable/mixed, excluding ``insufficient_context`` from scoring but
  reporting its rate;
* track-cluster bootstrap confidence intervals so many scenes from one song do not inflate significance;
* Krippendorff's alpha for inter-reviewer agreement;
* normalized entropy of accepted mood strings per act;
* adjudicated affect-attributable contradiction rate.

Every metric returns a status. Missing or too-small inputs return ``insufficient_data`` (or
``not_evaluated``) and never a fabricated pass. :func:`evaluate_go_no_go` evaluates the versioned gates
and reports exactly which thresholds passed, failed, or could not be evaluated.
"""

from __future__ import annotations

import datetime as _datetime
import hashlib
import json
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EVAL_SCHEMA_VERSION = 1
EVAL_VERSION = "audio-affect-eval-1"
TREND_LABELS = ("rising", "falling", "stable", "mixed")
INSUFFICIENT_CONTEXT = "insufficient_context"

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient_data"
STATUS_NOT_EVALUATED = "not_evaluated"

#: Versioned product targets from the concrete specification. These are not measured findings.
GATE_THRESHOLDS = {
    "arousal_spearman_relative_improvement": 0.10,
    "trend_macro_f1_relative_improvement": 0.10,
    "valence_spearman": 0.35,
    "mood_entropy_relative_reduction_max": 0.05,
    "usable_suggestion_rate": 0.70,
    "contradiction_rate_max": 0.10,
}


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------

def _result(value: Optional[float] = None, *, n: int = 0, status: str = STATUS_OK, reason: str = "",
            **details: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {"status": status, "value": value, "n": int(n), "reason": reason}
    result.update(details)
    return result


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 6)


def _utc_now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("No values to take a percentile of.")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (max(0.0, min(100.0, percentile)) / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = math.fsum(xs) / len(xs)
    mean_y = math.fsum(ys) / len(ys)
    cov = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = math.fsum((x - mean_x) ** 2 for x in xs)
    var_y = math.fsum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    return cov / math.sqrt(var_x * var_y)


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Average (fractional) ranks, so tied values do not bias Spearman's rho."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + end + 1) / 2.0
        for index in order[position:end]:
            ranks[index] = average
        position = end
    return ranks


# ----------------------------------------------------------------------------------------------------------------------
# Scene-level metrics
# ----------------------------------------------------------------------------------------------------------------------

def spearman_rho(predicted: Sequence[Any], truth: Sequence[Any]) -> Dict[str, Any]:
    """Spearman's rho on paired finite values. Requires at least three pairs and nonzero variance."""
    if len(predicted) != len(truth):
        return _result(status=STATUS_INSUFFICIENT, reason="Predicted and truth sequences differ in length.")
    pairs = [(_finite(p), _finite(t)) for p, t in zip(predicted, truth)]
    clean = [(p, t) for p, t in pairs if p is not None and t is not None]
    if len(clean) < 3:
        return _result(status=STATUS_INSUFFICIENT, n=len(clean),
                       reason="Spearman's rho needs at least three complete pairs.")
    xs = [p for p, _ in clean]
    ys = [t for _, t in clean]
    rho = _pearson(_average_ranks(xs), _average_ranks(ys))
    if rho is None:
        return _result(status=STATUS_INSUFFICIENT, n=len(clean),
                       reason="Spearman's rho is undefined when either series has zero variance.")
    return _result(_round(rho), n=len(clean))


def native_mae(predicted: Sequence[Any], truth: Sequence[Any], *, scale_min: float = 1.0,
               scale_max: float = 9.0) -> Dict[str, Any]:
    """Mean absolute error on the provider-native scale. Requires at least one complete pair."""
    if len(predicted) != len(truth):
        return _result(status=STATUS_INSUFFICIENT, reason="Predicted and truth sequences differ in length.")
    errors: List[float] = []
    for p, t in zip(predicted, truth):
        value = _finite(p)
        target = _finite(t)
        if value is None or target is None:
            continue
        if value < scale_min or value > scale_max or target < scale_min or target > scale_max:
            return _result(status=STATUS_INSUFFICIENT,
                           reason=f"Values outside the native {scale_min:g}-{scale_max:g} scale.")
        errors.append(abs(value - target))
    if not errors:
        return _result(status=STATUS_INSUFFICIENT, reason="No complete native-scale pairs.")
    return _result(_round(math.fsum(errors) / len(errors)), n=len(errors))


def macro_f1(truth: Sequence[Any], predicted: Sequence[Any]) -> Dict[str, Any]:
    """Macro-F1 over the four trend classes, excluding ``insufficient_context`` from scoring.

    ``insufficient_context`` items are reported as a rate and are never scored as a wrong prediction.
    Labels present in truth or prediction are macro-averaged; each class must be one of the four trend
    labels or the item is rejected.
    """
    if len(truth) != len(predicted):
        return _result(status=STATUS_INSUFFICIENT, reason="Truth and predicted sequences differ in length.")
    scored: List[Tuple[str, str]] = []
    insufficient = 0
    for target, guess in zip(truth, predicted):
        label = str(target or "")
        if label == INSUFFICIENT_CONTEXT:
            insufficient += 1
            continue
        if label not in TREND_LABELS:
            return _result(status=STATUS_INSUFFICIENT, reason=f"Unknown trend truth label {label!r}.")
        prediction = str(guess or "")
        if prediction not in TREND_LABELS:
            # An abstaining or malformed prediction is a miss for the class, not a fifth class.
            prediction = ""
        scored.append((label, prediction))
    total = insufficient + len(scored)
    rate = round(insufficient / total, 6) if total else 0.0
    if not scored:
        return _result(status=STATUS_INSUFFICIENT, n=0, insufficient_rate=rate,
                       reason="Every item was insufficient_context; trend macro-F1 is not scored.")
    present = sorted({label for label, _ in scored} | {guess for _, guess in scored if guess})
    per_label: Dict[str, Dict[str, Any]] = {}
    f1_values: List[float] = []
    for label in present:
        true_positive = sum(1 for target, guess in scored if target == label and guess == label)
        false_positive = sum(1 for target, guess in scored if target != label and guess == label)
        false_negative = sum(1 for target, guess in scored if target == label and guess != label)
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_label[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": sum(1 for target, _ in scored if target == label),
        }
        f1_values.append(f1)
    return _result(
        _round(math.fsum(f1_values) / len(f1_values)),
        n=len(scored),
        insufficient_rate=rate,
        insufficient_count=insufficient,
        per_label=per_label,
    )


def track_cluster_bootstrap(
    clusters: Dict[str, Sequence[Any]],
    statistic: Callable[[List[Any]], Optional[float]],
    *,
    n_boot: int = 2000,
    seed: int = 20261210,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Percentile bootstrap that resamples whole tracks, not individual scenes.

    ``clusters`` maps a track identifier to its rows; ``statistic`` receives a flattened row list and
    returns a float (or ``None`` for an undefined metric). At least two tracks are required, otherwise
    the interval cannot represent between-track variance and returns ``insufficient_data``.
    """
    track_ids = [track for track, rows in clusters.items() if rows]
    point_rows = [row for track in track_ids for row in clusters[track]]
    if len(track_ids) < 2:
        return _result(status=STATUS_INSUFFICIENT, n=len(point_rows), n_tracks=len(track_ids),
                       reason="Track-cluster bootstrap needs at least two tracks.")
    point = statistic(point_rows)
    if point is None or not math.isfinite(float(point)):
        return _result(status=STATUS_INSUFFICIENT, n=len(point_rows), n_tracks=len(track_ids),
                       reason="The point estimate is undefined for the supplied rows.")
    if n_boot < 100:
        return _result(status=STATUS_INSUFFICIENT, n=len(point_rows), n_tracks=len(track_ids),
                       reason="At least 100 bootstrap resamples are required.")
    rng = random.Random(int(seed))
    estimates: List[float] = []
    for _ in range(int(n_boot)):
        sample: List[Any] = []
        for _ in range(len(track_ids)):
            track = track_ids[rng.randrange(len(track_ids))]
            sample.extend(clusters[track])
        value = statistic(sample)
        if value is not None and math.isfinite(float(value)):
            estimates.append(float(value))
    if len(estimates) < max(20, int(n_boot * 0.5)):
        return _result(status=STATUS_INSUFFICIENT, n=len(point_rows), n_tracks=len(track_ids),
                       reason="Too few bootstrap resamples produced a defined estimate.")
    alpha = max(0.0, min(1.0, 1.0 - float(confidence)))
    return _result(
        _round(point),
        n=len(point_rows),
        n_tracks=len(track_ids),
        n_resamples=len(estimates),
        confidence=float(confidence),
        ci_low=_round(_percentile(estimates, 100.0 * (alpha / 2.0))),
        ci_high=_round(_percentile(estimates, 100.0 * (1.0 - alpha / 2.0))),
    )


def krippendorff_alpha(units: Sequence[Sequence[Any]], *, level: str = "interval") -> Dict[str, Any]:
    """Krippendorff's alpha with an interval or nominal difference function.

    ``units`` is one sequence of reviewer ratings per item; missing ratings are ``None``. At least two
    items with at least two ratings are required. Alpha is undefined when every rating is identical
    (expected disagreement is zero) and is reported as ``insufficient_data`` rather than a perfect score.
    """
    if level not in ("interval", "nominal"):
        return _result(status=STATUS_INSUFFICIENT, reason=f"Unsupported alpha level {level!r}.")
    cleaned: List[List[Any]] = []
    for unit in units:
        ratings = [value for value in unit if value is not None]
        if len(ratings) < 2:
            continue
        cleaned.append(ratings)
    if len(cleaned) < 2:
        return _result(status=STATUS_INSUFFICIENT, n=len(cleaned),
                       reason="Krippendorff's alpha needs at least two items with two or more ratings.")

    if level == "interval":
        values: List[float] = []
        for ratings in cleaned:
            for value in ratings:
                number = _finite(value)
                if number is None:
                    return _result(status=STATUS_INSUFFICIENT, reason="Interval alpha requires finite numeric ratings.")
                values.append(number)
        unique = sorted(set(values))
        delta = lambda a, b: (float(a) - float(b)) ** 2  # noqa: E731
    else:
        values = [str(value) for ratings in cleaned for value in ratings]
        unique = sorted(set(values))
        delta = lambda a, b: 0.0 if str(a) == str(b) else 1.0  # noqa: E731

    index = {value: position for position, value in enumerate(unique)}
    size = len(unique)
    coincidence = [[0.0] * size for _ in range(size)]
    for ratings in cleaned:
        count = len(ratings)
        normalized = [index[float(value)] if level == "interval" else index[str(value)] for value in ratings]
        for left in range(count):
            for right in range(count):
                if left == right:
                    continue
                coincidence[normalized[left]][normalized[right]] += 1.0 / (count - 1)
    marginals = [math.fsum(row) for row in coincidence]
    total = math.fsum(marginals)
    if total <= 0.0:
        return _result(status=STATUS_INSUFFICIENT, reason="No usable coincidences.")
    observed = 0.0
    expected = 0.0
    for left in range(size):
        for right in range(size):
            weight = delta(unique[left], unique[right])
            observed += coincidence[left][right] * weight
            expected += marginals[left] * marginals[right] * weight
    observed /= total
    expected /= total * (total - 1.0) if total > 1.0 else 1.0
    if expected <= 0.0:
        return _result(status=STATUS_INSUFFICIENT, n=len(cleaned),
                       reason="Expected disagreement is zero; alpha is undefined, not 1.0.")
    alpha = 1.0 - observed / expected
    return _result(_round(alpha), n=len(cleaned), level=level, unique_values=size)


# ----------------------------------------------------------------------------------------------------------------------
# Blind story-review metrics
# ----------------------------------------------------------------------------------------------------------------------

def normalized_entropy(values: Sequence[Any], *, categories: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Shannon entropy of mood strings normalized by log(category count).

    Use the same ``categories`` pool for the baseline and affect-assisted arms when comparing them, so a
    reduction reflects less variety rather than a different label space. A single observed category is a
    valid zero-diversity result (normalized 0.0), not an error.
    """
    cleaned = [str(value).strip() for value in values if str(value).strip()]
    if not cleaned:
        return _result(status=STATUS_INSUFFICIENT, reason="No non-empty mood strings were supplied.")
    counts: Dict[str, int] = {}
    for value in cleaned:
        counts[value] = counts.get(value, 0) + 1
    total = len(cleaned)
    entropy = -math.fsum((count / total) * math.log(count / total) for count in counts.values())
    pool = {str(value).strip() for value in (categories or []) if str(value).strip()} | set(counts)
    category_count = len(pool)
    normalized = 0.0 if category_count <= 1 or entropy <= 0.0 else entropy / math.log(category_count)
    return _result(
        _round(normalized),
        n=total,
        entropy=_round(entropy),
        normalized_entropy=_round(normalized),
        categories=category_count,
        distinct=len(counts),
        frequencies={label: count for label, count in sorted(counts.items())},
    )


def mood_entropy_reduction(
    baseline_values: Sequence[Any],
    assisted_values: Sequence[Any],
    *,
    categories: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Relative entropy reduction from the no-affect baseline to the affect-assisted arm.

    A positive value means reduced diversity. A >5% reduction fails the go/no-go mood gate. If both arms
    are zero-entropy the reduction is 0.0; if the baseline is zero but the assisted arm is not, the
    reduction is negative (increased diversity).
    """
    pool = None
    if categories is None:
        pool = sorted({str(value).strip() for value in (*baseline_values, *assisted_values) if str(value).strip()})
    baseline = normalized_entropy(baseline_values, categories=categories or pool)
    assisted = normalized_entropy(assisted_values, categories=categories or pool)
    if baseline["status"] != STATUS_OK or assisted["status"] != STATUS_OK:
        return _result(status=STATUS_INSUFFICIENT, baseline=baseline, assisted=assisted,
                       reason="Both arms need at least one non-empty mood string.")
    base_value = float(baseline["value"] or 0.0)
    assisted_value = float(assisted["value"] or 0.0)
    if base_value <= 0.0:
        reduction = 0.0 if assisted_value <= 0.0 else -1.0
    else:
        reduction = (base_value - assisted_value) / base_value
    return _result(
        _round(reduction),
        baseline=baseline,
        assisted=assisted,
        baseline_entropy=baseline["value"],
        assisted_entropy=assisted["value"],
    )


def contradiction_rate(adjudications: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Affect-attributable contradiction rate over adjudicated plans.

    Each adjudication must say whether it was adjudicated and whether the mood contradicts explicit
    story/lyric/cast/location context in a way attributable to affect evidence. A ``True`` contradiction
    without a quoted reason is rejected as insufficient rather than counted.
    """
    adjudicated: List[Dict[str, Any]] = []
    missing_reasons: List[str] = []
    for item in adjudications:
        if not isinstance(item, dict):
            return _result(status=STATUS_INSUFFICIENT, reason="Every adjudication must be an object.")
        if item.get("adjudicated") is False:
            continue
        unit_id = str(item.get("unit_id") or item.get("scene_id") or "")
        contradiction = item.get("contradiction")
        if not isinstance(contradiction, bool):
            return _result(status=STATUS_INSUFFICIENT, reason=f"Adjudication {unit_id!r} has no boolean contradiction.")
        attributed = item.get("attributed_to_affect", True)
        if not isinstance(attributed, bool):
            return _result(status=STATUS_INSUFFICIENT, reason=f"Adjudication {unit_id!r} has no boolean attribution.")
        if contradiction and attributed and not str(item.get("reason") or "").strip():
            missing_reasons.append(unit_id)
            continue
        adjudicated.append({"unit_id": unit_id, "contradiction": bool(contradiction and attributed)})
    if missing_reasons:
        return _result(status=STATUS_INSUFFICIENT, adjudicated=len(adjudicated), missing_reasons=missing_reasons,
                       reason="Every affect-attributable contradiction needs a quoted reason.")
    if not adjudicated:
        return _result(status=STATUS_INSUFFICIENT, adjudicated=0,
                       reason="No adjudicated plans; the contradiction rate is not evaluated.")
    contradictions = sum(1 for item in adjudicated if item["contradiction"])
    return _result(_round(contradictions / len(adjudicated)), adjudicated=len(adjudicated),
                   contradictions=contradictions)


def usable_suggestion_rate(ratings: Sequence[Any]) -> Dict[str, Any]:
    """Rate of affect-assisted suggestions rated usable without a major edit.

    Ratings may be booleans or objects with ``usable_without_major_edit``. Unrated entries are rejected
    instead of being counted as failures or successes.
    """
    usable = 0
    rated = 0
    for item in ratings:
        if isinstance(item, dict):
            value = item.get("usable_without_major_edit")
        else:
            value = item
        if not isinstance(value, bool):
            return _result(status=STATUS_INSUFFICIENT, reason="Every suggestion rating must be boolean.")
        rated += 1
        usable += 1 if value else 0
    if rated == 0:
        return _result(status=STATUS_INSUFFICIENT, reason="No suggestion ratings; usability is not evaluated.")
    return _result(_round(usable / rated), rated=rated, usable=usable)


# ----------------------------------------------------------------------------------------------------------------------
# Scene-level convenience evaluation
# ----------------------------------------------------------------------------------------------------------------------

def _spearman_statistic(items: Sequence[Any]) -> Optional[float]:
    result = spearman_rho([item[0] for item in items], [item[1] for item in items])
    return None if result["status"] != STATUS_OK else float(result["value"])


def _mae_statistic(items: Sequence[Any]) -> Optional[float]:
    result = native_mae([item[0] for item in items], [item[1] for item in items])
    return None if result["status"] != STATUS_OK else float(result["value"])


def evaluate_scene_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Evaluate scene-level valence/arousal/trend rows with track-cluster bootstrap intervals.

    Each row needs ``track_id`` and may contain ``valence`` and ``arousal`` objects with ``model`` /
    ``truth`` (and optionally ``rms_baseline``), plus ``trend`` with ``model`` / ``truth`` /
    ``rms_baseline``. Missing fields are omitted from that metric and reported as insufficient data,
    never as a pass.
    """
    clusters: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        track = str(row.get("track_id") or "").strip()
        if not track:
            return {
                "status": STATUS_INSUFFICIENT,
                "reason": "Every scene row needs a non-empty track_id for track-cluster bootstrap.",
                "n": len(rows),
            }
        clusters.setdefault(track, []).append(row)
    if not clusters:
        return {"status": STATUS_INSUFFICIENT, "reason": "No scene rows were supplied.", "n": 0}

    def _pairs(field: str, metric: str) -> Dict[str, List[Tuple[Any, Any]]]:
        result: Dict[str, List[Tuple[Any, Any]]] = {}
        for track, track_rows in clusters.items():
            pairs: List[Tuple[Any, Any]] = []
            for row in track_rows:
                block = row.get(field)
                if not isinstance(block, dict):
                    continue
                target = block.get("truth")
                guess = block.get(metric)
                if target is None or guess is None:
                    continue
                pairs.append((guess, target))
            if pairs:
                result[track] = pairs
        return result

    valence_pairs = _pairs("valence", "model")
    arousal_pairs = _pairs("arousal", "model")
    arousal_baseline_pairs = _pairs("arousal", "rms_baseline")

    def _flat(pairs: Dict[str, List[Tuple[Any, Any]]]) -> Tuple[List[Any], List[Any]]:
        predicted = [item[0] for track in pairs for item in pairs[track]]
        truth = [item[1] for track in pairs for item in pairs[track]]
        return predicted, truth

    valence_model, valence_truth = _flat(valence_pairs)
    arousal_model, arousal_truth = _flat(arousal_pairs)
    arousal_base, _ = _flat(arousal_baseline_pairs)
    trend_model = [row.get("trend", {}).get("model") if isinstance(row.get("trend"), dict) else None for row in rows]
    trend_truth = [row.get("trend", {}).get("truth") if isinstance(row.get("trend"), dict) else None for row in rows]
    trend_baseline = [row.get("trend", {}).get("rms_baseline") if isinstance(row.get("trend"), dict) else None
                      for row in rows]

    return {
        "status": STATUS_OK,
        "n_rows": len(rows),
        "n_tracks": len([track for track, track_rows in clusters.items() if track_rows]),
        "valence": {
            "spearman": spearman_rho(valence_model, valence_truth),
            "mae_native": native_mae(valence_model, valence_truth),
            "bootstrap": track_cluster_bootstrap(valence_pairs, _spearman_statistic, n_boot=n_boot, seed=seed),
        },
        "arousal": {
            "spearman": spearman_rho(arousal_model, arousal_truth),
            "rms_baseline_spearman": spearman_rho(arousal_base, arousal_truth),
            "mae_native": native_mae(arousal_model, arousal_truth),
            "bootstrap": track_cluster_bootstrap(arousal_pairs, _spearman_statistic, n_boot=n_boot, seed=seed),
            "mae_bootstrap": track_cluster_bootstrap(arousal_pairs, _mae_statistic, n_boot=n_boot, seed=seed),
        },
        "trend": {
            "macro_f1": (macro_f1(trend_truth, trend_model) if any(value is not None for value in trend_model)
                         else _result(status=STATUS_INSUFFICIENT, reason="No modeled trend predictions.")),
            "rms_baseline_macro_f1": (macro_f1(trend_truth, trend_baseline)
                                       if any(value is not None for value in trend_baseline)
                                       else _result(status=STATUS_INSUFFICIENT,
                                                    reason="No RMS-only trend baseline was supplied.")),
        },
    }


# ----------------------------------------------------------------------------------------------------------------------
# Versioned record assembly and go/no-go
# ----------------------------------------------------------------------------------------------------------------------

def assemble_evaluation_record(
    *,
    dataset: Dict[str, Any],
    providers: Sequence[Dict[str, Any]],
    metrics: Dict[str, Any],
    gates: Optional[Dict[str, Any]] = None,
    notes: Optional[Sequence[str]] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble an immutable, versioned evaluation record.

    The dataset is hashed canonically so two runs over the same labelled set are comparable and a changed
    label set is visible. Gates are computed from the supplied metrics when not provided; they are never
    assumed to pass.
    """
    if not isinstance(dataset, dict) or not dataset:
        raise ValueError("An evaluation record needs a non-empty dataset description.")
    provider_list = [dict(provider) for provider in providers]
    if not provider_list:
        raise ValueError("An evaluation record needs at least one provider.")
    dataset_hash = hashlib.sha256(_canonical_json(dataset).encode("utf-8")).hexdigest()
    gate_results = gates if isinstance(gates, dict) and gates else evaluate_go_no_go(metrics)
    return {
        "schema_version": EVAL_SCHEMA_VERSION,
        "evaluation_version": EVAL_VERSION,
        "created_at": created_at or _utc_now(),
        "dataset": dict(dataset),
        "dataset_sha256": dataset_hash,
        "providers": provider_list,
        "metrics": dict(metrics),
        "gates": gate_results,
        "notes": [str(note) for note in (notes or [])],
    }


def _metric_value(metrics: Dict[str, Any], key: str) -> Tuple[Optional[float], str]:
    """Return ``(value, status)`` from a metric scalar, result object or missing key."""
    if key not in metrics:
        return None, STATUS_NOT_EVALUATED
    raw = metrics.get(key)
    if isinstance(raw, dict):
        status = str(raw.get("status") or STATUS_OK)
        value = _finite(raw.get("value"))
        if status != STATUS_OK:
            return None, status
        return (value, STATUS_OK) if value is not None else (None, STATUS_INSUFFICIENT)
    value = _finite(raw)
    if value is None:
        return None, STATUS_NOT_EVALUATED
    return value, STATUS_OK


def _gate(name: str, status: str, *, value: Optional[float] = None, threshold: Any = None,
          reason: str = "", **details: Any) -> Dict[str, Any]:
    gate = {"name": name, "status": status, "value": _round(value), "threshold": threshold, "reason": reason}
    gate.update(details)
    return gate


def _relative_gate(name: str, model: Optional[float], baseline: Optional[float], threshold: float,
                   *, model_status: str, baseline_status: str) -> Dict[str, Any]:
    if model_status != STATUS_OK or baseline_status != STATUS_OK or model is None or baseline is None:
        return _gate(name, STATUS_INSUFFICIENT, value=None, threshold=threshold,
                     reason="Both the modeled metric and the RMS-only baseline must be evaluated.")
    if baseline <= 0.0:
        return _gate(name, STATUS_INSUFFICIENT, value=None, threshold=threshold,
                     reason="The baseline is not positive, so a relative improvement is undefined.",
                     model=model, baseline=baseline)
    improvement = (model - baseline) / baseline
    status = "pass" if improvement >= threshold else "fail"
    return _gate(name, status, value=improvement, threshold=threshold, model=model, baseline=baseline,
                 reason=f"relative improvement {improvement:.4f} vs threshold {threshold:.2f}")


def evaluate_go_no_go(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate the versioned go/no-go gates from the concrete specification.

    Every gate is ``pass``, ``fail``, ``insufficient_data`` or ``not_evaluated``. The overall verdict is
    ``go`` only when every gate passes; any failure is ``no_go``; otherwise ``not_evaluated``. The
    ``suppressed_outputs`` list says which modeled evidence must not ship, so a partial pass never
    silently enables an unvalidated output.
    """
    metrics = dict(metrics or {})
    gate_list: List[Dict[str, Any]] = []

    arousal_model, arousal_model_status = _metric_value(metrics, "arousal_spearman")
    arousal_baseline, arousal_baseline_status = _metric_value(metrics, "arousal_rms_baseline_spearman")
    gate_list.append(_relative_gate(
        "arousal_spearman_improvement", arousal_model, arousal_baseline,
        GATE_THRESHOLDS["arousal_spearman_relative_improvement"],
        model_status=arousal_model_status, baseline_status=arousal_baseline_status,
    ))

    trend_model, trend_model_status = _metric_value(metrics, "trend_macro_f1")
    trend_baseline, trend_baseline_status = _metric_value(metrics, "trend_rms_baseline_macro_f1")
    gate_list.append(_relative_gate(
        "trend_macro_f1_improvement", trend_model, trend_baseline,
        GATE_THRESHOLDS["trend_macro_f1_relative_improvement"],
        model_status=trend_model_status, baseline_status=trend_baseline_status,
    ))

    valence, valence_status = _metric_value(metrics, "valence_spearman")
    if valence_status != STATUS_OK or valence is None:
        gate_list.append(_gate("valence_spearman", STATUS_INSUFFICIENT,
                               threshold=GATE_THRESHOLDS["valence_spearman"],
                               reason="Valence rho was not evaluated."))
    else:
        gate_list.append(_gate("valence_spearman", "pass" if valence >= GATE_THRESHOLDS["valence_spearman"] else "fail",
                               value=valence, threshold=GATE_THRESHOLDS["valence_spearman"]))

    reduction, reduction_status = _metric_value(metrics, "mood_entropy_reduction")
    if reduction_status != STATUS_OK or reduction is None:
        gate_list.append(_gate("mood_entropy_reduction", STATUS_INSUFFICIENT,
                               threshold=GATE_THRESHOLDS["mood_entropy_relative_reduction_max"],
                               reason="Mood entropy was not compared across both arms."))
    else:
        gate_list.append(_gate(
            "mood_entropy_reduction",
            "pass" if reduction <= GATE_THRESHOLDS["mood_entropy_relative_reduction_max"] else "fail",
            value=reduction, threshold=GATE_THRESHOLDS["mood_entropy_relative_reduction_max"],
        ))

    usable, usable_status = _metric_value(metrics, "usable_suggestion_rate")
    if usable_status != STATUS_OK or usable is None:
        gate_list.append(_gate("usable_suggestion_rate", STATUS_INSUFFICIENT,
                               threshold=GATE_THRESHOLDS["usable_suggestion_rate"],
                               reason="Suggestion usability was not rated."))
    else:
        gate_list.append(_gate("usable_suggestion_rate", "pass" if usable >= GATE_THRESHOLDS["usable_suggestion_rate"] else "fail",
                               value=usable, threshold=GATE_THRESHOLDS["usable_suggestion_rate"]))

    contradiction, contradiction_status = _metric_value(metrics, "contradiction_rate")
    if contradiction_status != STATUS_OK or contradiction is None:
        gate_list.append(_gate("contradiction_rate", STATUS_INSUFFICIENT,
                               threshold=GATE_THRESHOLDS["contradiction_rate_max"],
                               reason="No adjudicated contradiction rate was supplied."))
    else:
        gate_list.append(_gate("contradiction_rate", "pass" if contradiction < GATE_THRESHOLDS["contradiction_rate_max"] else "fail",
                               value=contradiction, threshold=GATE_THRESHOLDS["contradiction_rate_max"]))

    for name, label in (("manual_overrides_pass", "manual overrides"), ("functional_acceptance_pass", "functional acceptance")):
        value = metrics.get(name)
        if isinstance(value, bool):
            gate_list.append(_gate(name, "pass" if value else "fail", value=None, threshold=True))
        else:
            gate_list.append(_gate(name, STATUS_NOT_EVALUATED, value=None, threshold=True,
                                   reason=f"{label} was not assessed."))

    by_name = {gate["name"]: gate for gate in gate_list}
    statuses = [gate["status"] for gate in gate_list]
    if "fail" in statuses:
        verdict = "no_go"
    elif all(status == "pass" for status in statuses):
        verdict = "go"
    else:
        verdict = "not_evaluated"

    suppressed: List[str] = []
    if by_name["valence_spearman"]["status"] != "pass":
        suppressed.extend(["valence", "categorical_mood"])
    if by_name["arousal_spearman_improvement"]["status"] != "pass":
        suppressed.append("modeled_arousal")
    if by_name["trend_macro_f1_improvement"]["status"] != "pass":
        suppressed.append("context_trend")
    model_gate_names = (
        "valence_spearman",
        "arousal_spearman_improvement",
        "trend_macro_f1_improvement",
    )
    review_or_manual_gate_failed = any(
        gate["name"] not in model_gate_names and gate["status"] == "fail" for gate in gate_list
    )
    if verdict == "not_evaluated":
        recommended_scope = "undetermined"
    elif review_or_manual_gate_failed:
        # Manual/functional/product-review gates are mandatory; do not enable affect evidence.
        recommended_scope = "none"
    elif by_name["valence_spearman"]["status"] != "pass":
        # Spec 14.4: if valence fails, ship intensity-only evidence.
        recommended_scope = "intensity_only"
    elif (by_name["arousal_spearman_improvement"]["status"] != "pass"
          and by_name["trend_macro_f1_improvement"]["status"] != "pass"):
        recommended_scope = "intensity_only"
    elif suppressed:
        recommended_scope = "partial"
    else:
        recommended_scope = "full"
    return {
        "verdict": verdict,
        "gates": gate_list,
        "thresholds": dict(GATE_THRESHOLDS),
        "suppressed_outputs": sorted(set(suppressed)),
        "recommended_scope": recommended_scope,
        "policy": "Ship only evidence types that pass; otherwise intensity-only or no affect input.",
    }
