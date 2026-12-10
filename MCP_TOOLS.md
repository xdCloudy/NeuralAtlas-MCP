# MCP tools

The server speaks MCP stdio. Clients can discover JSON input and output schemas with `tools/list`. Analysis responses contain a checkpoint fingerprint, a bounded summary, and an artifact reference when a sample is persisted. MCP errors describe invalid inputs, unavailable capabilities, or budget failures.

## Model inspection

| Tool | Purpose |
| --- | --- |
| `list_models()` | Registered aliases and backend types |
| `hardware_status()` | CPU count, system RAM, visible cgroup v2 memory headroom, PyTorch build, CUDA devices, configured budgets, and this server's pending jobs |
| `model_metadata(model)` | Architecture and quantization declarations, static/runtime capability, content fingerprint |
| `model_preflight(model)` | Runtime eligibility, shard file sizes, and available placement budget without streaming weights or computing a content fingerprint |
| `list_tensors(model, prefix, offset, limit)` | Tensor name, logical shape, storage dtype or quantization, byte size |
| `inspect_layer(model, layer, offset, limit)` | Tensor page for a layer inferred from tensor names |
| `weight_statistics(model, tensor, sample)` | Deterministic bounded sample summary and logical element count |

## Runtime analysis

A `trace` includes `tokens`, zero-based `layer`, `site` (`block`, `attention`, `mlp`, or `ple`), optional ordered `coordinates`, and a seed. The `ple` site requires a supported Qwen4 MoE text layer with a per-layer embedding module. Use indices meaningful to the model's vocabulary and architecture. The limit for explicit coordinates is 32. Default operating limits appear in `hardware_status`.

| Tool | Purpose |
| --- | --- |
| `capture_activations(model, trace)` | Summary and stored prefix of a token-by-width activation |
| `compare_activations(model, left, right)` | Linear CKA and descriptive statistics on aligned token positions of equal-length sequences |
| `discover_features(model, trace, prompts)` | Coordinate candidates ranked by RMS on 2–16 token sequences |
| `evaluate_feature(model, trace, probe)` | Summary of a supplied sparse linear projection with named coordinates, coefficients and bias |
| `inspect_attention(model, trace, head)` | Per-head attention summary and stored prefix, when exposed by the architecture |
| `inspect_routing(model, trace)` | Bounded expert counts with observation method and number of assignments outside the displayed rows |
| `attribute_margin(model, trace, target_token, reference_token)` | Last-token gradient times activation rank for the specified logit contrast |

## Controlled experiment

1. Call `plan_experiment(model, experiment)` with a hypothesis, dataset name, discovery and held-out examples, layer and site, target and negative-control coordinates, target and reference tokens, effect direction, thresholds, and seed.
2. Review the exact returned ID from an operator shell with `neuralatlas show-plan ID`. Approve it using `neuralatlas approve ID --yes`. The client has no approval tool.
3. Call `run_experiment(plan_id)`. The worker verifies checkpoint identity and runs paired baselines, ablations, and negative controls. The reply returns an evidence ID and score artifact. Retry or replication requires staging and approving a fresh plan.

The approval is valid for one admitted run within 15 minutes. Waiting for shared worker admission leaves the grant unused. A consumed approval stays consumed after a failure or cancellation. The inference worker never commits a checkpoint. The result verdict is `supports`, `contradicts`, or `inconclusive` within the prespecified scope.

## Neural atlas

| Tool | Purpose |
| --- | --- |
| `atlas_add_node(node)` | Register a typed node scoped to a model fingerprint |
| `atlas_add_edge(edge)` | Add a relationship with optional evidence. User-supplied causal relationships are claims |
| `atlas_interpret(interpretation)` | Insert or revise a functional interpretation. Supported and contradicted statuses require matching local evidence |
| `atlas_search(query, fingerprint, kind, namespace, status, cursor, limit)` | Case-insensitive substring search with model, type, or interpretation status filters |
| `atlas_get(id, namespace)` | Retrieve a node, interpretation, or proof. The `proof` namespace returns evidence details by evidence ID |
| `atlas_find_evidence(query, fingerprint, component, scope_id, verdict, cursor, limit)` | Search bounded proof summaries. A scope filter adds verdict counts for the full scope and flags mixed results from local experiments |
| `atlas_compare_evaluations(left, right)` | Compare held-out overlap and cross-study discovery reuse for two evidence IDs on the same checkpoint |
| `atlas_relationships(node, relation, cursor, limit)` | Incident relationships, including those marked `contradicts` |
| `atlas_compare(left, right, query, limit)` | Search recorded interpretations for two fingerprints side by side |
| `circuit_visualization(node)` | One-hop nodes and edges with a bounded Mermaid graph |
| `atlas_export()` | Portable snapshot in a content-addressed JSON object |
| `atlas_import(snapshot)` | Atomic import of bounded portable records and untrusted evidence |
| `read_artifact(id, offset, length)` | Base64 byte range with continuation offset and total size |

Atlas pages allow up to 50 entries. Tensor pages use integer offsets. Atlas pages return opaque ID cursors for continuation. Artifact chunks are at most 12 KiB, and capture artifacts contain up to a 32×32 prefix. Portable snapshots contain at most 256 nodes, 512 edges, 128 interpretations, 64 proofs, and 1 MiB per artifact. For portable CLI exchange use `neuralatlas export FILE` and `neuralatlas import FILE`.

For atlases beyond those snapshot limits, the operator CLI provides streaming `export-bundle` and transactional `import-bundle`. See [installation and migration](INSTALLATION.md#move-an-atlas-between-installations).

Evidence pages contain up to 20 summaries with IDs for fetching full proofs. The first evidence search backfills metadata for existing stores inside one transaction. With a `scope_id` filter, counts cover that scope regardless of page, text, or verdict filters. Imported and local counts are separate.

Read-only annotations describe the user-facing research operation. Compute calls update local operational audit records. Capture and attention calls explicitly write sample artifacts.
