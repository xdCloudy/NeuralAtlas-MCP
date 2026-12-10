# Changelog

## Unreleased

- Added bounded evidence search with exact experiment scopes, held-out set identifiers, and separate local and imported verdict counts.
- Added exact held-out overlap and discovery-to-held-out reuse checks between stored experiments.
- Added streaming, checksummed atlas bundles for operator migrations across SQLite and Neo4j, with transactional import and source timestamps.
- Fixed hierarchy validation for parent nodes with many children by traversing only outgoing parent links.
- Serialized workers across MCP sessions sharing a local state directory. Experiment approval is consumed when the worker is ready to accept the operation.
- Made workers exit when the supervisor's request pipe closes, including during an active operation, and bounded the response read in the supervisor.
- Accounted for visible Linux cgroup v2 limits and current usage in model preflight and worker admission.
- Added CPU text tracing for standalone and sharded multimodal-format Qwen4 MoE checkpoints, verified on tiny synthetic models with indexed attention, gated residual streams and per-layer embeddings.
- Added selected-layer router assignment observation for Qwen4, including a count of assignments outside the displayed expert rows.
- Added per-layer embedding activation capture, attribution and approval-gated ablation on supported Qwen4 layers.
- Reduced Transformers runtime memory by skipping vocabulary projection for observation-only calls and projecting only the final position when measuring a logit margin.
- Added metadata-only model preflight for rejecting unsupported or oversized runtime requests before hashing checkpoint weights.
- Added explicit CUDA placement for Qwen4 MoE text. A sharded fixture passed CPU/GPU logit and per-layer embedding attribution parity on the RTX 3060.

## 0.1.0 — 2026-12-09

- Added local stdio MCP tools for static inspection, activation analysis, controlled experiments, and atlas research.
- Added CPU runtime adapters for five Transformers model families and an analytic, testable causal transformer fixture.
- Added worker deadlines, cancellation, bounded capture, audit events, local approvals, and content-addressed artifact reads.
- Added SQLite storage, optional Neo4j graph records and relations, and bounded portable evidence exchange.
- Added Apache 2.0 packaging, locked dependencies, Docker configuration and Windows/Linux CI.
- Documented runtime coverage, upstream research, hardware budgets, examples and verification. Full Qwen4 and Strata activation access remain outside release scope.
