# Roadmap

The first release focuses on traceable local research, synthetic mechanism recovery, bounded Transformers adapters, checkpoint inspection, and durable experimental evidence.

| Area | Work to validate next |
| --- | --- |
| Qwen4 | Extend the MoE text adapter beyond generated standalone and sharded fixtures. Validate multimodal inputs, mixed-device placement, and quantized runtime paths independently. Establish memory and parity baselines before loading the full 35B checkpoint |
| Interpretability | Add architecture-specific head and expert interventions, matched activation patching, and SAE/CLT loading with model, hook, and revision compatibility checks |
| Evidence | Add revision history, study-level provenance, prespecified multi-hypothesis correction, reproducibility manifests, and overlap checks for partially reused held-out sets |
| Large checkpoints | Benchmark sharded hashes, selective capture, offload and scratch costs. Explore immutable manifest caching and stable runtime interfaces |
| Storage | Benchmark larger SQLite and Neo4j migrations under concurrent inspection. Evaluate Parquet for homogeneous experimental data |
| Operations | Extend constrained accelerator tests, scoped principals, and harder native sandbox limits |

Strata activation integration and quantized runtime interventions require a documented observation API and reproducible validation. They are outside the current support matrix.
