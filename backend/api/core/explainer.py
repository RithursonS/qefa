"""
ExplainabilityEngine — rule-based natural language explanations for QEFA aggregation decisions.

For each QEFA run, explains:
  - Per-round: which clients were upweighted/downweighted and why
  - Per-client: quality component breakdown (stability, convergence, reliability, performance)
  - Overall: aggregation summary and counterfactual vs FedAvg
"""

from typing import Dict, List, Optional, Any


# ── Thresholds ─────────────────────────────────────────────────────────────────
_HIGH  = 0.70
_LOW   = 0.35
_DELTA_FRAC = 0.10   # weight must differ from size baseline by >10% to be called "up/down"


def _quality_label(score: float) -> str:
    if score >= _HIGH:
        return "high"
    if score >= _LOW:
        return "moderate"
    return "low"


def _component_label(name: str, value: float) -> str:
    """Return a short phrase explaining what a component score means."""
    phrases = {
        "stability": {
            "high":     "stable loss trajectory",
            "moderate": "somewhat variable loss",
            "low":      "erratic loss — possible label noise",
        },
        "convergence": {
            "high":     "strong loss reduction",
            "moderate": "modest improvement",
            "low":      "minimal convergence progress",
        },
        "reliability": {
            "high":     "smooth gradients",
            "moderate": "moderate gradient variance",
            "low":      "large gradient spikes",
        },
        "performance": {
            "high":     "high training accuracy",
            "moderate": "acceptable training accuracy",
            "low":      "low training accuracy",
        },
    }
    level = _quality_label(value)
    return phrases.get(name, {}).get(level, f"{name}={value:.2f}")


def _dominant_component(components: Dict[str, float]) -> tuple:
    """Return (name, value) of the component with the highest score."""
    return max(components.items(), key=lambda x: x[1])


def _weakest_component(components: Dict[str, float]) -> tuple:
    """Return (name, value) of the component with the lowest score."""
    return min(components.items(), key=lambda x: x[1])


def _explain_client_round(
    client_id: int,
    quality_score: float,
    components: Dict[str, float],
    final_weight: float,
    size_weight: float,
) -> Dict[str, Any]:
    """Generate explanation for one client in one round."""
    delta = final_weight - size_weight
    rel_delta = delta / max(size_weight, 1e-6)

    if rel_delta > _DELTA_FRAC:
        direction = "upweighted"
        dominant_name, dominant_val = _dominant_component(components)
        reason = (
            f"upweighted by {abs(delta)*100:.1f}pp above proportional share "
            f"(+{rel_delta*100:.0f}%) due to {_component_label(dominant_name, dominant_val)}"
        )
    elif rel_delta < -_DELTA_FRAC:
        direction = "downweighted"
        weak_name, weak_val = _weakest_component(components)
        reason = (
            f"downweighted by {abs(delta)*100:.1f}pp below proportional share "
            f"({rel_delta*100:.0f}%) due to {_component_label(weak_name, weak_val)}"
        )
    else:
        direction = "unchanged"
        reason = "weight close to proportional share — quality aligns with dataset size"

    return {
        "client_id":     client_id,
        "direction":     direction,
        "quality_score": round(quality_score, 4),
        "quality_label": _quality_label(quality_score),
        "final_weight":  round(final_weight, 4),
        "size_weight":   round(size_weight, 4),
        "weight_delta":  round(delta, 4),
        "components":    {k: round(v, 4) for k, v in components.items()},
        "reason":        reason,
    }


def explain_run(run: Dict) -> Optional[Dict]:
    """
    Produce a full explainability report for one QEFA run.

    Args:
        run: Run dict from TelemetryCache (must have strategy == "qefa")

    Returns:
        Dict with per_round explanations and overall summary, or None if not QEFA.
    """
    if run.get("strategy") not in ("qefa", "fedprox_qefa"):
        return None

    rounds = run.get("rounds", [])
    if not rounds:
        return None

    per_round = []
    client_weight_history: Dict[int, List[float]] = {}   # client_id → [weight per round]
    client_quality_history: Dict[int, List[float]] = {}  # client_id → [score per round]

    for r in rounds:
        quality_scores  = r.get("quality_scores") or {}
        final_weights   = r.get("final_weights")  or r.get("client_weights") or []
        size_weights    = r.get("size_weights")    or []

        # Fallback: derive size_weights from alpha formula if not stored
        quality_weights = r.get("quality_weights") or []
        alpha = r.get("alpha_blend", 0.5)
        if not size_weights and quality_weights and final_weights:
            if alpha < 1.0:
                size_weights = [
                    (fw - alpha * qw) / (1.0 - alpha)
                    for fw, qw in zip(final_weights, quality_weights)
                ]

        client_explanations = []
        for i, (fw, sw) in enumerate(zip(final_weights, size_weights)):
            key = f"client_{i}"
            qs_data = quality_scores.get(key, {})
            total = qs_data.get("total", 0.5)
            components = {
                k: v for k, v in qs_data.items() if k != "total"
            }
            if not components:
                components = {"stability": 0.5, "convergence": 0.5,
                              "reliability": 0.5, "performance": 0.5}

            exp = _explain_client_round(i, total, components, fw, sw)
            client_explanations.append(exp)

            client_weight_history.setdefault(i, []).append(fw)
            client_quality_history.setdefault(i, []).append(total)

        per_round.append({
            "round":   r["round"],
            "clients": client_explanations,
        })

    # ── Overall summary ───────────────────────────────────────────────────────
    client_summaries = []
    for cid in sorted(client_weight_history.keys()):
        weights  = client_weight_history[cid]
        qualities = client_quality_history[cid]
        avg_weight  = sum(weights) / len(weights)
        avg_quality = sum(qualities) / len(qualities)

        # Derive average size weight from first round (stable across rounds)
        first_round_exp = per_round[0]["clients"][cid] if per_round else {}
        avg_size_weight = first_round_exp.get("size_weight", 1.0 / max(len(client_weight_history), 1))

        rel = (avg_weight - avg_size_weight) / max(avg_size_weight, 1e-6)
        if rel > _DELTA_FRAC:
            trend = "consistently upweighted"
            trend_reason = (
                f"received {rel*100:.0f}% more than its proportional share on average"
            )
        elif rel < -_DELTA_FRAC:
            trend = "consistently downweighted"
            trend_reason = (
                f"received {abs(rel)*100:.0f}% less than its proportional share on average"
            )
        else:
            trend = "neutral"
            trend_reason = "weight stayed close to proportional share throughout training"

        client_summaries.append({
            "client_id":       cid,
            "avg_weight":      round(avg_weight, 4),
            "avg_size_weight": round(avg_size_weight, 4),
            "avg_quality":     round(avg_quality, 4),
            "quality_label":   _quality_label(avg_quality),
            "trend":           trend,
            "trend_reason":    trend_reason,
        })

    # ── Narrative ─────────────────────────────────────────────────────────────
    num_rounds = len(per_round)
    strategy_label = "FedProx+QEFA" if run.get("strategy") == "fedprox_qefa" else "FedAvg+QEFA"
    narrative_parts = [
        f"Over {num_rounds} rounds, {strategy_label} applied quality-aware weighting (α=0.5)."
    ]
    for cs in client_summaries:
        multiplier = cs["avg_weight"] / max(cs["avg_size_weight"], 1e-6)
        narrative_parts.append(
            f"Client {cs['client_id']} was {cs['trend']} "
            f"(avg weight {cs['avg_weight']*100:.1f}% vs size baseline {cs['avg_size_weight']*100:.1f}%, "
            f"×{multiplier:.2f}x) — {cs['quality_label']} quality (avg score {cs['avg_quality']:.2f})."
        )

    return {
        "run_id":          run["run_id"],
        "strategy":        "qefa",
        "seed":            run.get("seed"),
        "num_rounds":      num_rounds,
        "per_round":       per_round,
        "client_summaries": client_summaries,
        "narrative":       " ".join(narrative_parts),
    }
