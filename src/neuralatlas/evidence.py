"""Stable experiment grouping and bounded proof search results."""

from .schema import EvaluationOverlap, EvidenceSummary, Experiment, ScopeEvidence, VerdictCounts
from .worker import digest

SCOPE_FIELDS = (
    "layer",
    "site",
    "coordinate",
    "control_coordinate",
    "target_token",
    "reference_token",
    "direction",
    "min_effect",
    "control_tolerance",
)


def scope_id(fingerprint, design):
    return digest(
        {
            "version": 1,
            "method": "paired_last_token_zero_ablation",
            "fingerprint": fingerprint,
            **{name: getattr(design, name) for name in SCOPE_FIELDS},
        }
    )


def index_proof(tx, key, proof):
    design = Experiment.model_validate(proof["design"])
    fp = proof["fingerprint"]
    tx.put(
        "proof",
        key,
        proof,
        fp=fp,
        kind=proof["verdict"],
        source=proof["component"],
        target=scope_id(fp, design),
        search=f"{proof['statement']}\n{design.dataset}\n{design.hypothesis}",
    )


def summarize_proof(key, proof):
    design = Experiment.model_validate(proof["design"])
    return EvidenceSummary(
        id=key,
        fingerprint=proof["fingerprint"],
        component=proof["component"],
        scope_id=scope_id(proof["fingerprint"], design),
        evaluation_id=digest({"version": 1, "held_out_tokens": sorted(design.held_out)}),
        dataset=design.dataset,
        statement=proof["statement"],
        verdict=proof["verdict"],
        trusted=proof["trusted"],
        samples=len(design.held_out),
        effect_mean=proof["effect_mean"],
        effect_ci=proof["effect_ci"],
        control_ci=proof["control_ci"],
        interval_level=proof["interval_level"],
    )


def summarize_scope(key, rows):
    local = VerdictCounts(**{verdict: count for verdict, trusted, count in rows if trusted})
    imported = VerdictCounts(**{verdict: count for verdict, trusted, count in rows if not trusted})
    return ScopeEvidence(
        scope_id=key,
        local=local,
        imported=imported,
        mixed_local_verdicts=bool(local.supports and local.contradicts),
    )


def compare_evaluations(left_key, left, right_key, right):
    fingerprint = left["fingerprint"]
    if fingerprint != right["fingerprint"]:
        raise ValueError("Evaluation overlap requires evidence from the same model fingerprint")
    left_design = Experiment.model_validate(left["design"])
    right_design = Experiment.model_validate(right["design"])
    left_held = set(map(tuple, left_design.held_out))
    right_held = set(map(tuple, right_design.held_out))
    left_discovery = set(map(tuple, left_design.discovery))
    right_discovery = set(map(tuple, right_design.discovery))
    shared = len(left_held & right_held)
    return EvaluationOverlap(
        fingerprint=fingerprint,
        left=left_key,
        right=right_key,
        same_scope=scope_id(fingerprint, left_design) == scope_id(fingerprint, right_design),
        left_held_out=len(left_held),
        right_held_out=len(right_held),
        shared_held_out=shared,
        held_out_jaccard=shared / len(left_held | right_held),
        left_discovery_in_right_held_out=len(left_discovery & right_held),
        right_discovery_in_left_held_out=len(right_discovery & left_held),
    )
