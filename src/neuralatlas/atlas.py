"""Hierarchical atlas with explicit trust semantics for interpretations."""

import re

from .schema import Edge, Interpretation, Node, NodeInput, PortableEvidence, Snapshot
from .storage import now
from .worker import canonical, digest

RESERVED = {"experiment", "evidence"}
CAUSAL = {"activates", "contributes_to", "suppresses", "depends_on", "routes_through"}


class Atlas:
    def __init__(self, store, graph=None):
        self.store = store
        self.graph = graph or store

    @staticmethod
    def _node(tx, item, *, generated=False):
        prior = tx.get("node", item.id)
        if prior:
            value = Node.model_validate(prior)
            identity = ("kind", "fingerprint", "label", "description")
            if all(getattr(value, key) == getattr(item, key) for key in identity):
                return value
            raise ValueError("Atlas nodes are immutable; use a new identifier")
        if item.kind in RESERVED and not generated:
            raise ValueError("Evidence and experiment nodes are created by completed experiments")
        node = Node(**item.model_dump(), created_at=now())
        tx.put(
            "node",
            item.id,
            node.model_dump(mode="json"),
            fp=item.fingerprint,
            kind=item.kind,
            search=f"{item.label} {item.description}",
        )
        return node

    def add_node(self, item):
        self.store.audit("atlas_node", item.id)
        with self.graph.records(write=True) as tx:
            return self._node(tx, item)

    @staticmethod
    def _edge(tx, edge, *, generated=False):
        source, target = (tx.get("node", key) for key in (edge.source, edge.target))
        if source is None or target is None or edge.source == edge.target:
            raise ValueError("Edges require two distinct existing nodes")
        if source["fingerprint"] != target["fingerprint"] and edge.relation not in {
            "belongs_to",
            "contradicts",
            "correlates_with",
        }:
            raise ValueError("This relationship requires matching model fingerprints")
        if edge.relation == "experimentally_supports" and not generated:
            raise ValueError("Only completed experiments create experimentally supporting edges")
        if edge.evidence is not None:
            evidence = tx.get("node", edge.evidence)
            if (
                evidence is None
                or evidence["kind"] != "evidence"
                or evidence["fingerprint"] != source["fingerprint"]
            ):
                raise ValueError("References must point to evidence on the source model version")
        if edge.relation == "belongs_to":
            # Walk upward from the prospective parent and refuse hierarchy cycles.
            frontier, seen = [edge.target], set()
            while frontier:
                ident = frontier.pop()
                if ident == edge.source:
                    raise ValueError("Hierarchy contains a cycle")
                if ident in seen:
                    continue
                seen.add(ident)
                if len(seen) > 1024:
                    raise ValueError("Hierarchy traversal budget exceeded")
                parents = tx.scan("edge", anchor=ident, kind="belongs_to", limit=257)
                if len(parents) > 256:
                    raise ValueError("Hierarchy fanout exceeds the traversal budget")
                frontier.extend(row["target"] for _, row in parents if row["source"] == ident)
        key = digest(edge.model_dump())
        tx.put(
            "edge",
            key,
            edge.model_dump(),
            fp=source["fingerprint"],
            kind=edge.relation,
            source=edge.source,
            target=edge.target,
        )
        return key

    def add_edge(self, edge):
        self.store.audit("atlas_edge", digest(edge.model_dump()))
        with self.graph.records(write=True) as tx:
            return self._edge(tx, edge)

    @staticmethod
    def _interpretation(tx, item):
        for key in item.components:
            component = tx.get("node", key)
            if component is None or component["fingerprint"] != item.fingerprint:
                raise ValueError("Components must exist on the interpretation's model version")
        matching = False
        for key in item.evidence:
            evidence = tx.get("node", key)
            if (
                evidence is None
                or evidence["kind"] != "evidence"
                or (evidence["fingerprint"] != item.fingerprint)
            ):
                raise ValueError("Evidence must exist on the interpretation's model version")
            proof = tx.get("proof", key)
            if (
                proof
                and proof.get("trusted") is True
                and (
                    proof["statement"] == item.description
                    and proof["verdict"]
                    == {"supported": "supports", "contradicted": "contradicts"}.get(item.status)
                    and set(item.components) == {proof["component"]}
                )
            ):
                matching = True
        if item.status in {"supported", "contradicted"} and not matching:
            raise ValueError("This status requires matching local experimental evidence and scope")
        prior = tx.get("interpretation", item.id)
        if prior and prior["fingerprint"] != item.fingerprint:
            raise ValueError("An interpretation's model fingerprint cannot change")
        stamp = now()
        record = Interpretation(
            **item.model_dump(),
            created_at=prior["created_at"] if prior else stamp,
            modified_at=stamp,
        )
        tx.put(
            "interpretation",
            item.id,
            record.model_dump(mode="json"),
            fp=item.fingerprint,
            kind=item.status,
            search=item.description,
        )
        return record

    def interpret(self, item):
        self.store.audit("atlas_interpretation", item.id)
        with self.graph.records(write=True) as tx:
            return self._interpretation(tx, item)

    def commit_experiment(self, plan, result, artifact, scores):
        fp, design = plan.fingerprint, plan.experiment
        version = f"version:{fp}"
        layer = f"layer:{fp}:{design.layer}"
        site = f"coord:{fp}:{design.layer}:{design.site}:{design.coordinate}"
        experiment_id = f"experiment:{plan.id}"
        evidence_id = f"evidence:{plan.id}"
        hypothesis_id = f"hypothesis:{plan.id}"
        statement = (
            f"On {design.dataset}, zeroing last-token {design.site} coordinate "
            f"{design.coordinate} at layer {design.layer} {design.direction} the token "
            f"{design.target_token} vs {design.reference_token} logit margin by at least "
            f"{design.min_effect:g}, with the control coordinate {design.control_coordinate} "
            f"within {design.control_tolerance:g}."
        )
        nodes = [
            (version, "model_version", "Checkpoint version", "Content-derived checkpoint identity"),
            (layer, "layer", f"Layer {design.layer}", "Runtime block index"),
            (
                site,
                "neuron",
                f"{design.site} coordinate {design.coordinate}",
                "Last-token output coordinate at the intervention site",
            ),
            (
                hypothesis_id,
                "hypothesis",
                "Prespecified intervention hypothesis",
                statement,
            ),
            (experiment_id, "experiment", "Paired zero-ablation experiment", design.dataset),
            (
                evidence_id,
                "evidence",
                f"Experiment {result['verdict']}",
                "Held-out logit margin with baseline and negative control",
            ),
        ]
        proof = {
            "trusted": True,
            "statement": statement,
            "component": site,
            "experiment": experiment_id,
            "hypothesis": hypothesis_id,
            "fingerprint": fp,
            "design": design.model_dump(mode="json"),
            "artifact": artifact.model_dump(),
            "scores": scores,
            "provenance": {},
            **result,
        }
        with self.graph.records(write=True) as tx:
            for ident, kind, label, description in nodes:
                self._node(
                    tx,
                    NodeInput(
                        id=ident, kind=kind, fingerprint=fp, label=label, description=description
                    ),
                    generated=True,
                )
            for source, target in (
                (layer, version),
                (site, layer),
                (experiment_id, site),
                (evidence_id, experiment_id),
            ):
                self._edge(
                    tx, Edge(source=source, target=target, relation="belongs_to"), generated=True
                )
            verdict = result["verdict"]
            if verdict != "inconclusive":
                relation = "experimentally_supports" if verdict == "supports" else "contradicts"
                self._edge(
                    tx,
                    Edge(
                        source=evidence_id,
                        target=hypothesis_id,
                        relation=relation,
                        evidence=evidence_id,
                    ),
                    generated=True,
                )
            tx.put("proof", evidence_id, proof, fp=fp, kind=verdict)
        return evidence_id, experiment_id

    def query(self, namespace, *, limit=20, **filters):
        with self.graph.records() as tx:
            rows = tx.scan(namespace, limit=limit + 1, **filters)
        return {
            "entries": [row for _, row in rows[:limit]],
            "next_cursor": rows[limit - 1][0] if len(rows) > limit else None,
        }

    def get(self, namespace, key):
        with self.graph.records() as tx:
            result = tx.get(namespace, key)
        if result is None:
            raise ValueError("Atlas record was not found")
        return result

    def circuit(self, ident):
        with self.graph.records() as tx:
            root = tx.get("node", ident)
            if root is None:
                raise ValueError("Circuit or component was not found")
            rows = tx.scan("edge", anchor=ident, limit=33)
            edges = [edge for _, edge in rows[:32]]
            ids = sorted(
                {ident, *(edge["source"] for edge in edges), *(edge["target"] for edge in edges)}
            )
            nodes = [tx.get("node", key) for key in ids]
        indexes = {key: i for i, key in enumerate(ids)}
        lines = ["graph LR"]
        for node in nodes:
            label = re.sub(r"[^a-zA-Z0-9 _.-]", " ", node["label"])[:80]
            lines.append(f'  n{indexes[node["id"]]}["{label.strip() or node["kind"]}"]')
        for edge in edges:
            label = edge["relation"]
            if label in CAUSAL:
                label = f"hypothesized {label}"
            lines.append(f"  n{indexes[edge['source']]} -->|{label}| n{indexes[edge['target']]}")
        return {
            "nodes": nodes,
            "edges": edges,
            "mermaid": "\n".join(lines),
            "truncated": len(rows) > 32,
        }

    def snapshot(self):
        with self.graph.records() as tx:
            parts = {
                namespace: [
                    {"id": key, **row} if namespace == "proof" else row
                    for key, row in tx.scan(namespace, limit=limit + 1)
                ]
                for namespace, limit in (
                    ("node", 256),
                    ("edge", 512),
                    ("interpretation", 128),
                    ("proof", 64),
                )
            }
        # Validation fails explicitly if the portable snapshot budgets would truncate records.
        nodes = [NodeInput(**{k: row[k] for k in NodeInput.model_fields}) for row in parts["node"]]
        from .schema import InterpretationInput

        interpretations = [
            InterpretationInput(**{key: row[key] for key in InterpretationInput.model_fields})
            for row in parts["interpretation"]
        ]
        proofs = [
            PortableEvidence(**{key: row[key] for key in PortableEvidence.model_fields})
            for row in parts["proof"]
        ]
        return Snapshot(
            nodes=nodes, edges=parts["edge"], interpretations=interpretations, evidence=proofs
        )

    def import_snapshot(self, snapshot):
        payload = snapshot.model_dump(mode="json")
        if len(canonical(payload)) > 1024 * 1024:
            raise ValueError("Snapshot exceeds the one MiB portable limit")
        self.store.audit("atlas_import", digest(payload))
        with self.graph.records(write=True) as tx:
            for node in snapshot.nodes:
                self._node(tx, node, generated=True)
            for evidence in snapshot.evidence:
                for key, kind in (
                    (evidence.id, "evidence"),
                    (evidence.experiment, "experiment"),
                    (evidence.hypothesis, "hypothesis"),
                    (evidence.component, "neuron"),
                ):
                    node = tx.get("node", key)
                    if (
                        not node
                        or node["fingerprint"] != evidence.fingerprint
                        or node["kind"] != kind
                    ):
                        raise ValueError("Portable evidence has missing or incompatible references")
                if tx.get("proof", evidence.id) is None:
                    tx.put(
                        "proof",
                        evidence.id,
                        {**evidence.model_dump(mode="json"), "trusted": False},
                        fp=evidence.fingerprint,
                        kind=evidence.verdict,
                    )
            for row in snapshot.edges:
                if row.relation != "experimentally_supports":
                    self._edge(tx, row)
            for item in snapshot.interpretations:
                prior = tx.get("interpretation", item.id)
                if prior:
                    raise ValueError("Imported interpretation already exists")
                if item.status in {"supported", "contradicted"}:
                    item = item.model_copy(update={"status": "speculative"})
                self._interpretation(tx, item)
