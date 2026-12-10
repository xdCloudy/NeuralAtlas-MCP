# Hardware requirements and validation

The tested release targets x86-64 Windows and Linux. It can inspect registered weight files without placing them on a GPU. Runtime capacity depends on model size, activations, attention implementation, sequence length, dtype, device placement, and concurrent applications.

| Reference environment | Verification |
| --- | --- |
| Windows 11 Pro, Intel Core i5-14600K, 64 GB DDR5 | Locked CPython 3.12 and PyTorch CPU runtime. Clean CPython 3.11 wheel smoke test |
| Ubuntu 24.04 under WSL2 | Locked CPython 3.13 CPU suite, Docker and optional Neo4j integration |
| NVIDIA GeForce RTX 3060, 12,288 MiB, driver 610.88 | Native Windows GPU verified with PyTorch 2.15.0+cu132. Tiny GPT-2 CPU/CUDA logit parity and forced split CPU/GPU activation parity passed |
| Qwen4 MoE text on the reference RTX 3060, unreleased | Tiny sharded fixture passed CPU/CUDA logit and per-layer embedding attribution parity with a 4,096 MiB worker RSS budget and a 768 MiB PyTorch CUDA allocator budget |
| Local Strata and Qwen4-35B-A3B | No live activation interface or validated runtime adapter |

For the synthetic example, start with at least 1 GiB available to the process and approximately 1 GiB storage for a locked runtime and dependencies. Disk usage is larger for CUDA. For other models, start by measuring peak system memory and checkpoint bytes with short sequences.

35 billion 16-bit weights alone require about 70 GB before activations, embeddings that may be counted separately, loaders, or runtime allocations. A 12 GB card and 64 GB system RAM leave limited room for a model of that scale. Use static inspection for large checkpoints and benchmark tested smaller architectures before increasing budgets.

## Default budgets

| Resource | Default |
| --- | --- |
| Workers | One executing worker per state directory, up to four pending or running jobs per server |
| Deadline | 90 seconds including queue time |
| Memory | 4,096 MiB sampled worker RSS and up to 4,096 MiB PyTorch CUDA allocator budget |
| Input | Up to 128 tokens per forward |
| Capture | Up to 262,144 elements per operation, with an artifact prefix of at most 32×32 |
| Local atlas | 128 MiB SQLite main database and 1 MiB per artifact |

Preflight checks compare checkpoint file size with available placement capacity. RSS is sampled every 50 ms and can miss transient peaks. Reported GPU memory comes from the driver. Memory allocated outside the PyTorch CUDA allocator and transient SQLite rollback files can exceed their corresponding reported budgets. Docker supplies an independent memory limit. Use the same state directory on a local filesystem for server sessions that share an admission budget. Separate state directories can execute concurrently.

On Linux with a visible cgroup v2 memory controller, admission and model preflight use the smaller of host headroom and the tightest visible cgroup limit minus current usage. The reported cgroup headroom includes charged page cache, so it can be conservative. [Linux cgroup v2 memory controller](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory)

## Fixture benchmark

Three cold subprocess runs per operation on native Windows with CPython 3.12 and PyTorch 2.15.0+cpu. The worker time includes startup and queue time. The experiment row includes 12 forwards on four held-out sequences. Rounded results are specific to this machine and do not estimate throughput on the 35B model.

| Operation | Median elapsed | Max sampled worker RSS |
| --- | ---: | ---: |
| Model metadata | 396 ms | 41 MiB |
| Activation capture | 4,028 ms | 283 MiB |
| Attention inspection | 3,972 ms | 283 MiB |
| Gradient × activation | 4,005 ms | 283 MiB |
| Approved controlled experiment | 4,017 ms | 284 MiB |

Reproduce with `uv run --no-sync python examples/recover_mechanism.py --approve-fixture --repeat 3`. Use `neuralatlas hardware` for current free RAM and CUDA headroom. The unreleased version exposes `model_preflight` to check an individual checkpoint from its metadata and file sizes. A candidate result is an initial estimate. Admitted jobs still verify content identity and validate the loader.
