# NeuralAtlas MCP

NeuralAtlas is a local Model Context Protocol server for inspecting language model checkpoints, running controlled mechanistic experiments, and carrying findings across research sessions. It stores a graph of model versions, components, hypotheses, experiments, evidence, and interpretations. Each experimental finding is scoped to the checkpoint, intervention, metric, and prompts that produced it.

**Release 0.1.0** implements a CPU-first research workflow on Windows and Linux. It includes a transformer fixture with a known attention mechanism, local Transformers adapters, static GGUF and safetensors inspection, SQLite persistence, and an optional Neo4j atlas.

## Quick start

```sh
uv sync --locked --extra runtime
uv run --no-sync neuralatlas hardware
uv run --no-sync python examples/recover_mechanism.py --approve-fixture
```

The example launches a real MCP client and a fresh server in temporary state. It shows the approval flow for a built-in synthetic checkpoint and checks that ablating the known attention coordinate changes the held-out logit margin while the negative control stays at zero.

Run `uv run --no-sync neuralatlas serve` to start the stdio server from an MCP client. The server comes with the `fixture` alias. Register your own local checkpoints with an operator-owned JSON registry. Trace requests use explicit token IDs.

## What you can do

- Inspect architecture declarations, tensor shapes and storage types, sampled weights, and content fingerprints.
- Summarize selected activations, inspect attention probabilities and reconstructed MoE routing, compare representations, and rank candidate feature coordinates.
- Test a prespecified last-token zero ablation against an unchanged baseline and a separate control coordinate. A local operator approves each plan.
- Search component descriptions and interpretations, retrieve supporting or contradictory evidence, compare records by fingerprint, and export a portable snapshot.

Qwen4-35B-A3B remains unvalidated at full scale. The development branch adds CPU text tracing on small Qwen4 MoE fixtures in standalone and sharded multimodal checkpoint formats. Strata can serve the research agent independently, and NeuralAtlas can inspect registered GGUF artifacts at the file level. See the backend matrix for exact scope.

| Guide | Contents |
| --- | --- |
| [Installation](INSTALLATION.md) | Locked install, wheel, Docker, registry, and client configuration |
| [MCP tools](MCP_TOOLS.md) | Tool inputs, bounds, and experiment workflow |
| [Architecture](ARCHITECTURE.md) | Worker isolation, storage, and persistence semantics |
| [Backends](BACKENDS.md) | Tested families, capabilities, and runtime limits |
| [Research methodology](RESEARCH_METHODOLOGY.md) | Evidence rules, controls, and reproducibility |
| [Hardware requirements](HARDWARE_REQUIREMENTS.md) | Consumer hardware and measured results |
| [Production-readiness audit](PRODUCTION_READINESS.md) | Validation performed and remaining gaps |
| [Technology research](TECHNOLOGY_RESEARCH.md) | Upstream project, licensing, and compatibility review |
| [Security](SECURITY.md) | Trust boundaries, configuration, and reporting |
| [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) | Project development |

Licensed under [Apache 2.0](LICENSE).
