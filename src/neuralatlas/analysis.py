"""Small summaries for activation, feature, and routing observations."""

import numpy as np

from .stats import describe


def top_coordinates(values, limit=12):
    order = np.argsort(-np.abs(values), kind="stable")[:limit]
    return [
        {"coordinate": int(index), "value": float(values[index])}
        for index in order
        if np.isfinite(values[index])
    ]


def summarize_routing(logits, experts_per_token):
    if not np.isfinite(logits).all():
        raise ValueError("Router returned nonfinite logits")
    selected = np.argsort(-logits, axis=-1, kind="stable")[:, :experts_per_token]
    return summarize_dispatch(selected, logits.shape[-1], "top_k_reconstructed_from_router_logits")


def summarize_dispatch(selected, experts, source):
    if selected.ndim != 2 or not np.issubdtype(selected.dtype, np.integer):
        raise ValueError("Unexpected router assignment layout")
    if selected.size == 0 or selected.min() < 0 or selected.max() >= experts:
        raise ValueError("Router returned invalid expert IDs")
    counts = np.bincount(selected.reshape(-1), minlength=experts)
    order = np.argsort(-counts, kind="stable")[:32]
    return {
        "tokens": len(selected),
        "experts": experts,
        "top_k": selected.shape[-1],
        "interpretation": source,
        "counts": [{"expert": int(x), "count": int(counts[x])} for x in order if counts[x]],
        "other_assignments": int(selected.size - counts[order].sum()),
    }


def discover(activations, coordinates):
    rms = np.sqrt(np.mean(np.concatenate(activations).astype(np.float64) ** 2, axis=0))
    ranked = top_coordinates(rms)
    if coordinates:
        for entry in ranked:
            entry["coordinate"] = coordinates[entry["coordinate"]]
    return {
        "prompts": len(activations),
        "ranking": ranked,
        "interpretation": "candidate_coordinates_ranked_by_rms",
    }


def project(values, probe):
    projected = values.astype(np.float64) @ probe.weights + probe.bias
    return {"probe": probe.name, "statistics": describe(projected)}
