# Contributing

Open an issue for a proposed backend, storage schema change, or research method. Include the model architecture, kind of evidence, and a way to verify the result on a public or synthetic checkpoint.

```sh
uv sync --locked --extra runtime --extra graph
uv run --no-sync ruff check
uv run --no-sync ruff format --check
uv run --no-sync pytest -q
uv run --no-sync bandit -q -r src
uv run --no-sync python examples/audit_dependencies.py
```

Prefer small deterministic fixtures, bounded outputs, and typed public schemas. For new runtime families, verify selected hook paths, output shapes, token alignment, interventions and baseline equivalence. For schema changes, preserve existing data or supply a versioned migration and rollback guidance. Do not commit credentials, private paths, operator settings, checkpoint files, prompt datasets, or state.

Use Semantic Versioning. Release candidates should pass the CI matrix, include verification evidence, update the changelog and support matrix, and attach checked wheel and source packages to the versioned GitHub release. See [SECURITY.md](SECURITY.md) for private vulnerability reporting.
