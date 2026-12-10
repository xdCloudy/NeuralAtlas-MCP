# Production-readiness audit

Scope audited for 0.1.0 on 9 December 2026. The release scope is a local single-operator research service with bounded operations. Qwen4-scale interpretability, remote multi-user hosting, and hard native OS sandboxing are outside this scope.

| Requirement | Evidence |
| --- | --- |
| Known mechanism recovery | Synthetic causal transformer recovered exactly the expected held-out mean of 7.0 logit units, bootstrap interval [4.5, 9.5], and negative-control effect of zero |
| Reproducibility | Repeated synthetic runs returned the same effects and interval. Tests check opposite direction, failed control, disjoint held-out prompts, and intervention cleanup |
| Model compatibility | Tiny local GPT-2, Llama, Qwen2, Qwen2 MoE, and Qwen3-Next checkpoints checked for CPU forward parity and hook output shape. Qwen router counts and hybrid full/linear activation paths were exercised |
| GPU and offload | Opt-in Windows RTX 3060 test passed CUDA attribution and forced CPU/GPU split placement against CPU baselines for a generated GPT-2 checkpoint |
| Local operating systems | Native Windows and Ubuntu 24.04 under WSL2 passed the CPU suite. The GitHub Actions matrix covers Python 3.11–3.13 on Windows and Ubuntu |
| Package installation | Source and wheel built using uv. The wheel was installed in a fresh Windows CPython 3.11 environment and its command ran. The locked runtime was also installed in a fresh Linux environment |
| Protocol | Official MCP SDK negotiated stdio, validated schemas, enforced the approval gate, and retrieved persisted results across server processes. Hermes Agent v0.23.6 connected with a temporary configuration and discovered all 26 tools |
| Storage and trust | SQLite tests cover status transitions, transactional import, pagination, hierarchy cycles, atomic approval consumption, and storage saturation. A separate local Neo4j 2026.10.2 integration test verified graph-edge materialization and retrieval |
| Resource control | Tests cover admission timeout, terminating a worker on sampled RSS overflow, cancellation, capture rejection, and worker recovery. Benchmarks include sampled RSS |
| Static analysis | Ruff lint/format and Bandit passed. Bandit B615 is suppressed at the single fingerprinted local-only Transformers load site |
| Advisory check | pip-audit checked locked production pins. The audit normalizes the CPU Torch wheel version to the corresponding PyPI upstream release. No known advisories were reported |
| Docker | Built the locked CPU image under Docker Linux with an unprivileged user. The deployment profile uses a read-only filesystem, a dedicated writable state volume and optional read-only checkpoint mounts |

## Remaining limits

- No verified Qwen4 runtime adapter or Strata activation integration. GGUF support is static. Quantized Transformers runtime, custom architectures and multimodal inputs are outside the runtime matrix.
- Evidence recovery is validated against an analytical mechanism and small generated checkpoints. Performance and interpretability on a large pretrained network are unvalidated.
- The worker process model offers bounded lifecycle isolation. Native workers retain the account's OS rights. Use the documented container profile when OS-enforced isolation is required.
- The SQLite storage budget applies to its main database. Neo4j capacity is managed separately. Portable imports preserve score data and provenance, and recreate timestamps and untrusted status. Full operational recovery uses database backups.
- Circuit diagrams visualize the recorded graph. Dense activation spectra, learned SAE/CLT dictionaries, full causal circuit search, automatic expert specialization claims, and multi-GPU inference require further validation.

See [hardware measurements](HARDWARE_REQUIREMENTS.md), [supported backends](BACKENDS.md), and the [research methodology](RESEARCH_METHODOLOGY.md).

## Unreleased maintenance checks

| Area | Verified evidence |
| --- | --- |
| Worker lifecycle | Windows and Linux regression tests cover cross-process admission, timeout without approval consumption, supervisor disconnect, and oversized protocol responses. The isolated Docker test verifies visible cgroup v2 memory headroom |
| Qwen4 MoE text | Tiny standalone and sharded multimodal-format fixtures passed reference parity on CPU. The sharded fixture passed explicit RTX 3060 CUDA logit and per-layer embedding attribution parity |
| Atlas migration | The CLI round-tripped 551 nodes and 550 hierarchy edges through a bundle larger than 1 MiB. Neo4j-to-SQLite and SQLite-to-Neo4j transfers passed. Tests checked source timestamps, untrusted imported proof, checksum rejection, and transactional rollback on record conflicts |
| Evidence discovery | SQLite and Neo4j tests cover backfilling existing proofs, exact-scope verdict counts, pagination, and case-insensitive search. MCP tests recover summaries from a persisted approved experiment. SQLite tests verify that imported opposing results do not set the local mixed-verdict flag |
| Evaluation reuse | Tests detect partial held-out overlap and discovery-to-held-out reuse in both directions. The MCP comparison also verifies exact held-out overlap from a persisted run |

These checks use synthetic and small test data. Full-size Qwen4-35B runtime, Qwen4 mixed CPU/GPU placement, and large production atlas benchmarks remain open.
