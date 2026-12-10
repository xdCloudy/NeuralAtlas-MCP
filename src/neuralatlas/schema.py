"""Validated wire and persistence models."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,95}$")]
Fingerprint = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Short = Annotated[str, Field(min_length=1, max_length=160)]
Description = Annotated[str, Field(min_length=1, max_length=2000)]
Number = Annotated[float, Field(allow_inf_nan=False)]
Token = Annotated[int, Field(ge=0, le=2**31 - 1, strict=True)]
Tokens = Annotated[list[Token], Field(min_length=1, max_length=512)]
Site = Literal["block", "attention", "mlp", "ple"]
Kind = Literal[
    "model",
    "model_version",
    "layer",
    "attention_head",
    "expert",
    "neuron",
    "tensor",
    "feature",
    "circuit",
    "behaviour",
    "hypothesis",
    "experiment",
    "evidence",
    "interpretation",
]
Relation = Literal[
    "activates",
    "correlates_with",
    "contributes_to",
    "suppresses",
    "depends_on",
    "contradicts",
    "belongs_to",
    "routes_through",
    "experimentally_supports",
]
Device = Literal["cpu", "cuda", "auto"]
Backend = Literal["fixture", "safetensors", "gguf", "transformers"]
Verdict = Literal["supports", "contradicts", "inconclusive"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModelSpec(Record):
    backend: Backend
    path: Annotated[str, Field(max_length=1024)] | None = None
    device: Device = "cpu"

    @model_validator(mode="after")
    def check_path(self):
        if (self.path is None) != (self.backend == "fixture"):
            raise ValueError("A local path is required for checkpoint backends only")
        if self.backend != "transformers" and self.device != "cpu":
            raise ValueError("Only Transformers supports accelerator selection")
        return self


class Limits(Record):
    timeout_seconds: int = Field(default=90, ge=1, le=3600)
    memory_mib: int = Field(default=4096, ge=128, le=262144)
    cuda_mib: int = Field(default=4096, ge=128, le=262144)
    tokens: int = Field(default=128, ge=2, le=512)
    capture_elements: int = Field(default=262144, ge=64, le=4194304)
    storage_mib: int = Field(default=128, ge=1, le=4096)
    max_pending: int = Field(default=4, ge=1, le=32)


class Trace(Record):
    tokens: Tokens
    layer: int = Field(ge=0, le=4095)
    site: Site = "block"
    coordinates: Annotated[list[int], Field(max_length=32)] = Field(default_factory=list)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def check_coordinates(self):
        if len(set(self.coordinates)) != len(self.coordinates) or any(
            x < 0 or x > 1048575 for x in self.coordinates
        ):
            raise ValueError("Coordinates must be distinct, nonnegative widths below 1048576")
        return self


class Probe(Record):
    name: Key
    coordinates: Annotated[list[int], Field(min_length=1, max_length=32)]
    weights: Annotated[list[Number], Field(min_length=1, max_length=32)]
    bias: Number = 0

    @model_validator(mode="after")
    def check_basis(self):
        if (
            len(self.coordinates) != len(self.weights)
            or len(set(self.coordinates)) != len(self.coordinates)
            or any(x < 0 for x in self.coordinates)
        ):
            raise ValueError("Supply one weight per distinct nonnegative coordinate")
        return self


class Experiment(Record):
    hypothesis: Description
    dataset: Short
    discovery: Annotated[list[Tokens], Field(min_length=1, max_length=16)]
    held_out: Annotated[list[Tokens], Field(min_length=4, max_length=32)]
    layer: int = Field(ge=0, le=4095)
    site: Site = "block"
    coordinate: int = Field(ge=0, le=1048575)
    control_coordinate: int = Field(ge=0, le=1048575)
    target_token: Token
    reference_token: Token
    min_effect: Number = Field(default=0.1, gt=0, le=1000)
    control_tolerance: Number = Field(default=0.05, ge=0, le=1000)
    direction: Literal["decreases", "increases"] = "decreases"
    seed: int = Field(default=0, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def check_controls(self):
        discovery = set(map(tuple, self.discovery))
        held_out = set(map(tuple, self.held_out))
        if discovery & held_out or len(held_out) != len(self.held_out):
            raise ValueError("Held-out prompts must be unique and disjoint from discovery")
        if self.coordinate == self.control_coordinate or self.target_token == self.reference_token:
            raise ValueError("Control coordinate and reference token must differ from targets")
        return self


class NodeInput(Record):
    id: Key
    kind: Kind
    fingerprint: Fingerprint
    label: Short
    description: Description


class Node(NodeInput):
    created_at: datetime


class Edge(Record):
    source: Key
    target: Key
    relation: Relation
    evidence: Key | None = None


class InterpretationInput(Record):
    id: Key
    fingerprint: Fingerprint
    components: Annotated[list[Key], Field(min_length=1, max_length=32)]
    description: Description
    evidence: Annotated[list[Key], Field(max_length=32)] = Field(default_factory=list)
    methodology: Description
    confidence: Number = Field(ge=0, le=1)
    status: Literal["speculative", "correlational", "supported", "contradicted"]
    limitations: Description
    reproducibility: Description


class Interpretation(InterpretationInput):
    created_at: datetime
    modified_at: datetime


class PortableEvidence(Record):
    id: Key
    fingerprint: Fingerprint
    experiment: Key
    hypothesis: Key
    component: Key
    statement: Description
    design: Experiment
    verdict: Verdict
    scores: dict[
        Literal["baseline", "treated", "control"],
        Annotated[list[Number], Field(min_length=4, max_length=32)],
    ]
    effect_mean: Number
    effect_ci: tuple[Number, Number]
    control_mean: Number
    control_ci: tuple[Number, Number]
    interval_level: Number
    bootstrap_resamples: int
    provenance: dict[str, JsonValue] = Field(default_factory=dict, max_length=32)

    @model_validator(mode="after")
    def check_scores(self):
        if set(self.scores) != {"baseline", "treated", "control"} or any(
            len(series) != len(self.design.held_out) for series in self.scores.values()
        ):
            raise ValueError("Evidence scores must align with the design")
        return self


class Snapshot(Record):
    schema_version: Literal[1] = 1
    nodes: Annotated[list[NodeInput], Field(max_length=256)]
    edges: Annotated[list[Edge], Field(max_length=512)]
    interpretations: Annotated[list[InterpretationInput], Field(max_length=128)]
    evidence: Annotated[list[PortableEvidence], Field(max_length=64)] = Field(default_factory=list)


class ArtifactRef(Record):
    id: Fingerprint
    kind: Key
    size_bytes: int


class Result(Record):
    fingerprint: Fingerprint
    summary: dict[str, JsonValue]
    artifact: ArtifactRef | None = None


class Plan(Record):
    id: Fingerprint
    model: Key
    fingerprint: Fingerprint
    experiment: Experiment
    backend: Backend = "fixture"
    device: Device = "cpu"


class ExperimentResult(Result):
    evidence_id: Key
    experiment_id: Key
    verdict: Verdict


class EvidenceSummary(Record):
    id: Key
    fingerprint: Fingerprint
    component: Key
    scope_id: Fingerprint
    evaluation_id: Fingerprint
    dataset: Short
    statement: Description
    verdict: Verdict
    trusted: bool
    samples: int
    effect_mean: Number
    effect_ci: tuple[Number, Number]
    control_ci: tuple[Number, Number]
    interval_level: Number


class VerdictCounts(Record):
    supports: int = 0
    contradicts: int = 0
    inconclusive: int = 0


class ScopeEvidence(Record):
    scope_id: Fingerprint
    local: VerdictCounts
    imported: VerdictCounts
    mixed_local_verdicts: bool


class EvidencePage(Record):
    entries: list[EvidenceSummary]
    next_cursor: Key | None
    scope: ScopeEvidence | None = None


class EvaluationOverlap(Record):
    fingerprint: Fingerprint
    left: Key
    right: Key
    same_scope: bool
    left_held_out: int
    right_held_out: int
    shared_held_out: int
    held_out_jaccard: Number
    left_discovery_in_right_held_out: int
    right_discovery_in_left_held_out: int


class RecordPayload(Record):
    result: dict[str, JsonValue]


class ArtifactChunk(Record):
    encoding: Literal["base64"] = "base64"
    chunk: str
    next_offset: int | None
    size_bytes: int


class AtlasPage(Record):
    entries: list[dict[str, JsonValue]]
    next_cursor: Key | None


class AtlasComparison(Record):
    left: AtlasPage
    right: AtlasPage


class CircuitView(Record):
    nodes: list[Node]
    edges: list[Edge]
    mermaid: str
    truncated: bool


class HardwareStatus(Record):
    hardware: dict[str, JsonValue]
    budgets: Limits
    pending_jobs: int


class RuntimePreflight(Record):
    backend: Backend
    requested_device: Device
    runtime_model_type: str | None
    status: Literal[
        "candidate",
        "static_only",
        "unsupported",
        "runtime_unavailable",
        "cuda_unavailable",
        "over_budget",
    ]
    reason: str
    weight_file_bytes: int
    cpu_budget_bytes: int
    cuda_budget_bytes: int
    cuda_total_bytes: int
    weight_ceiling_bytes: int
    elapsed_ms: float = 0
    worker_sampled_peak_rss_mib: float = 0
