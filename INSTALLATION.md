# Installation

NeuralAtlas supports x86-64 Windows and Linux with CPython 3.11–3.13. The checked-in lock uses PyTorch CPU wheels. No checkpoint download is required for the fixture.

## Locked checkout

```sh
git clone https://github.com/xdCloudy/NeuralAtlas-MCP.git
cd NeuralAtlas-MCP
uv sync --locked --extra runtime
uv run --no-sync neuralatlas hardware
```

Omit `--extra runtime` for static inspection and atlas-only use. Add `--extra graph` when using Neo4j. You can install the wheel from the [GitHub release](https://github.com/xdCloudy/NeuralAtlas-MCP/releases) into a Python environment using `python -m pip install <wheel-file>`. Use the source checkout and lock for exact dependency versions.

## Registry and state

Start the server and operator CLI with the same environment. Use absolute directory settings for MCP clients. Only the registry contains local relative paths. Model aliases and paths are configured outside of the client-controlled tool parameters.

When upgrading a shared state directory, restart the MCP sessions that use it so they all participate in the same worker admission protocol.

| Environment variable | Purpose |
| --- | --- |
| `NEURALATLAS_MODELS` | Read-only checkpoint root. Defaults to `models` in the current directory |
| `NEURALATLAS_STATE` | Private writable state. Defaults to `state` |
| `NEURALATLAS_REGISTRY` | Optional path to operator-owned JSON. The fixture is always available unless its alias is explicitly replaced |
| `NEURALATLAS_LIMITS` | JSON overrides for `timeout_seconds`, `memory_mib`, `cuda_mib`, `tokens`, `capture_elements`, `storage_mib`, and `max_pending` |

See [registry.example.json](examples/registry.example.json). A Transformers directory must use the conventional `model.safetensors` name or a valid `model.safetensors.index.json`. Runtime tools take model token IDs. Tokenize with the matching trusted tokenizer separately, and record its revision and any applied prompt formatting in experiment notes.

## CUDA overlay

Use a separate environment for GPU experiments. Install the locked runtime first, then replace the CPU PyTorch wheel using the matching official CUDA wheel. These commands illustrate CUDA 13.2 for a compatible NVIDIA driver.

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"
uv sync --locked --extra runtime --no-dev
uv pip install --python .venv-cuda/Scripts/python.exe --index https://download.pytorch.org/whl/cu132 "torch==2.15.0+cu132"
.venv-cuda/Scripts/neuralatlas.exe hardware
```

On Linux use `.venv-cuda/bin/python` and `.venv-cuda/bin/neuralatlas` with `UV_PROJECT_ENVIRONMENT=.venv-cuda`. Run the resulting environment directly. A locked sync will restore the CPU build. Record the CUDA wheel and driver with experimental results. [PyTorch installation selector](https://docs.pytorch.org/get-started/)

## MCP clients

Use [hermes.example.yaml](examples/hermes.example.yaml) for Hermes Agent, or [mcp-client.example.json](examples/mcp-client.example.json) for a client with an `mcpServers` stanza. Replace illustrative paths with the actual executable and state paths. On Windows the executable is typically `.venv\Scripts\neuralatlas.exe`. Run `hermes mcp test neuralatlas` to enumerate tools. Hermes can use Strata for generation while starting NeuralAtlas as a separate stdio process. [Hermes MCP guide](https://hermesagent.com/docs/guides/use-mcp-with-hermes)

## Docker

Build the CPU image with `docker build -t neuralatlas-mcp:0.1.0 .`. The process runs as UID 10001. A fresh named volume inherits the state directory's ownership on first use.

```sh
docker volume create neuralatlas-state
docker run --rm -i --read-only --network none --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 96 --memory 5g --cpus 2 \
  --mount source=neuralatlas-state,target=/var/lib/neuralatlas \
  neuralatlas-mcp:0.1.0 serve
```

For checkpoint use, bind-mount a model directory at `/models` and a registry at `/registry.json` with `readonly`. Pass `-e NEURALATLAS_REGISTRY=/registry.json`. Use the same state volume and mounts for `show-plan` and `approve`. Keep stdio interactive with `-i` and omit TTY allocation. Container CPU and memory settings depend on the host.

## Neo4j

Install the `graph` extra and provision a dedicated local Neo4j database. Set `NEURALATLAS_NEO4J_URI=bolt://127.0.0.1:7687`, `NEURALATLAS_NEO4J_USER`, `NEURALATLAS_NEO4J_PASSWORD`, and optionally `NEURALATLAS_NEO4J_DATABASE` (default `neo4j`). Provision the account to create the initial constraints and to read/write the atlas graph. Keep credentials outside configs committed to Git. The local SQLite state remains required for approvals, audit, and artifact bytes. The network-disabled Docker example uses SQLite.

For a local-only Neo4j deployment, disable upstream usage reporting and Fleet Manager in the Neo4j server configuration. [Neo4j configuration](https://neo4j.com/docs/operations-manual/current/configuration/configuration-settings/#config_dbms.usage_report.enabled)

## Move an atlas between installations

Use the source installation's state and backend settings to export, then switch to the destination settings before importing.

```sh
neuralatlas export-bundle atlas.jsonl
neuralatlas import-bundle atlas.jsonl
```

Both commands print record counts, the bundle size, and a SHA-256 checksum over the header and records. Export requires a new file. The storage budget limits the whole file, and each record has a one MiB line limit. Import checks the bundle and applies it in one atlas transaction. A checksum mismatch, incompatible reference, or conflicting record aborts the import. The legacy `export` and `import` commands still accept bounded JSON snapshots.

Bundles preserve recorded research and timestamps for new records. Imported proof data carries untrusted status, and supported or contradicted interpretations become speculative until verified locally. Approvals, audit history, and local artifact bytes stay in their original installation. Use database backups for a full operational restore.
