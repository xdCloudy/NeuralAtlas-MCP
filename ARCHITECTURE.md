# Architecture

```mermaid
flowchart LR
    Client["Research agent"] -->|MCP over stdio| Server["Typed MCP tools"]
    Operator["Operator CLI"] -->|One-use approval| SQLite["Local SQLite"]
    Server --> Service["Research service"]
    Service --> Scheduler["Bounded worker scheduler"]
    Scheduler --> Worker["Disposable Python worker"]
    Worker -->|Read only| Files["Registered checkpoint files"]
    Service -->|Plans, audits, artifacts| SQLite
    Service --> Atlas["Atlas transactions"]
    Atlas --> SQLite
    Atlas --> Graph["Optional local Neo4j"]
```

`mcp_server.py` owns the public contracts. `service.py` audits execution, stages approvals, and commits results. `backends.py` handles manifest identity and static tensor access. `runtime.py` translates the declared layer and site to a validated PyTorch hook. `analysis.py` and `stats.py` implement summaries and experimental analysis. `atlas.py` checks graph and evidence invariants before storage.

The SDK starts a local stdio server. Read and write tools share the local client's authority. Compute jobs enter a bounded queue and run in a fresh child process with a restricted environment and private scratch directory. The server can terminate the child after timeout or cancellation. PyTorch forward hooks detach when a call ends. The model checkpoint is opened for reading.

Servers sharing a state directory share an admission lease on its local filesystem. The child holds a separate execution lease and reports readiness before the server consumes an experiment approval or sends the operation. The child watches the request pipe for supervisor exit, and its execution lease prevents overlap during cleanup. Jobs waiting for either lease use the original deadline.

## Identity and data flow

For local checkpoints, a manifest hash covers the relative names and complete contents of the discovered weight files, relevant JSON metadata, and the shard index. The digest changes when file bytes or manifest file names change. It is not a guarantee of weight equivalence across conversions. The fixture identity is derived from its versioned analytic model specification.

Model data goes through static or runtime adapters. Summary replies are bounded by schemas and worker output size. Capture and attention replies store a prefix artifact. Experiments persist the approved design, per-prompt scores, and worker provenance. Artifact IDs address the canonical JSON envelope by SHA-256. Artifact reads use byte-range chunks.

## Atlas graph

The atlas supports model, model version, layer, attention head, expert, neuron, tensor, feature, circuit, behaviour, hypothesis, experiment, evidence, and interpretation. Component and experiment entities are graph nodes. Interpretation records carry a status, bounded component and evidence references, written methodology, confidence, reproducibility information, limitations, and timestamps. A model version may belong to a model record. Layers and components can be linked with cycle-checked parent relationships.

SQLite uses parameterized SQL with explicit transactions and a schema version. Neo4j materializes atlas relations as graph edges and also maintains a record index for the same query interface. Use one graph database per deployment. SQLite retains the authoritative local approvals, artifact objects, and audit history in either mode. A cross-store interruption can leave an unreferenced artifact. Evidence records are inserted only after the referenced artifact commits.

Portable snapshots preserve research records and score evidence. Imports can carry experimental evidence as untrusted observations. Local attestations are established through local execution. The portable format is bounded and intentionally separate from full database backups. For recovery, stop writes and back up the complete SQLite state directory and, if enabled, the corresponding Neo4j database.

Operator bundles page records from one consistent transaction and store a versioned JSON Lines header, ordered records, and a trailer with per-kind counts and a SHA-256 checksum. SQLite uses its read snapshot. Neo4j takes the same application mutex used by atlas writes for the duration of a consistent export. The mutex coordinates NeuralAtlas writers. [Neo4j isolation and locks](https://neo4j.com/docs/operations-manual/current/database-internals/concurrent-data-access/)

Bundle import validates file framing, limits, and checksums before recording the attempt. It streams the file again inside one write transaction and checks its checksum before commit. Portable snapshots and bundles share the same graph reference and trust validation.
