"""Bounded descriptive summaries and prespecified paired inference."""

import numpy as np


def describe(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)].astype(np.float64, copy=False)
    return {
        "elements": int(values.size),
        "nonfinite": int(values.size - finite.size),
        "mean": float(finite.mean()) if finite.size else None,
        "std": float(finite.std()) if finite.size else None,
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
    }


def interval(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(4096, len(values)))].mean(axis=1)
    return np.quantile(means, [0.0125, 0.9875]).tolist()


def paired(baseline, treated, control, design) -> dict:
    baseline, treated, control = (
        np.asarray(x, dtype=np.float64) for x in (baseline, treated, control)
    )
    sign = 1 if design.direction == "decreases" else -1
    effect = sign * (baseline - treated)
    negative = sign * (baseline - control)
    if not np.isfinite(np.stack([baseline, effect, negative])).all():
        raise ValueError("Experiment produced nonfinite scores")
    effect_ci = interval(effect, design.seed)
    control_ci = interval(negative, design.seed)
    control_ok = max(map(abs, control_ci)) <= design.control_tolerance
    verdict = "inconclusive"
    if control_ok and effect_ci[0] >= design.min_effect:
        verdict = "supports"
    elif control_ok and effect_ci[1] <= -design.min_effect:
        verdict = "contradicts"
    return {
        "verdict": verdict,
        "samples": len(effect),
        "effect_mean": float(effect.mean()),
        "effect_ci": effect_ci,
        "control_mean": float(negative.mean()),
        "control_ci": control_ci,
        "interval_level": 0.975,
        "bootstrap_resamples": 4096,
        "baseline": baseline.tolist(),
        "treated": treated.tolist(),
        "control": control.tolist(),
    }


def linear_cka(left: np.ndarray, right: np.ndarray) -> float | None:
    x = left.astype(np.float64) - left.mean(axis=0, dtype=np.float64)
    y = right.astype(np.float64) - right.mean(axis=0, dtype=np.float64)
    xx, yy = x @ x.T, y @ y.T
    scale = np.linalg.norm(xx) * np.linalg.norm(yy)
    return float(np.clip(np.sum(xx * yy) / scale, 0, 1)) if scale else None
