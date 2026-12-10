import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from neuralatlas.atlas import Atlas
from neuralatlas.bundle import export_bundle, import_bundle
from neuralatlas.config import Settings
from neuralatlas.schema import Edge, InterpretationInput, Limits, NodeInput, Plan
from neuralatlas.storage import LocalStore
from neuralatlas.worker import digest

FP = "a" * 64


def node(id, kind="layer", fingerprint=FP):
    return NodeInput(
        id=id, kind=kind, fingerprint=fingerprint, label=id, description="Functional test record"
    )


def test_storage_hierarchy_pagination_and_atomic_import(settings, service):
    a = service.atlas
    for name in ("layerA", "layerB", "layerC"):
        a.add_node(node(name))
    a.add_edge(Edge(source="layerA", target="layerB", relation="belongs_to"))
    a.add_edge(Edge(source="layerB", target="layerC", relation="belongs_to"))
    with pytest.raises(ValueError, match="cycle"):
        a.add_edge(Edge(source="layerC", target="layerA", relation="belongs_to"))
    first = a.query("node", query="FUNCTIONAL", limit=2)
    assert first["next_cursor"] == "layerB"
    assert [n["id"] for n in a.query("node", after="layerB")["entries"]] == ["layerC"]
    snapshot = a.snapshot()
    restored = Atlas(LocalStore(replace(settings, state=settings.state.parent / "restored")))
    broken = snapshot.model_copy(
        update={"edges": [Edge(source="layerA", target="missing", relation="belongs_to")]}
    )
    with pytest.raises(ValueError, match="existing nodes"):
        restored.import_snapshot(broken)
    assert restored.query("node")["entries"] == []
    restored.import_snapshot(snapshot)
    assert restored.circuit("layerB")["mermaid"].count("-->") == 2


@pytest.mark.parametrize("transport", ["snapshot", "bundle"])
def test_local_evidence_and_untrusted_import(service, settings, design, tmp_path, transport):
    a = service.atlas
    result = {
        "verdict": "supports",
        "effect_mean": 7,
        "effect_ci": [4, 10],
        "control_mean": 0,
        "control_ci": [0, 0],
        "interval_level": 0.975,
        "bootstrap_resamples": 4096,
    }
    scores = {"baseline": [4, 6, 8, 10], "treated": [0] * 4, "control": [4, 6, 8, 10]}
    ref = service.store.put_artifact("experiment", scores)
    plan = Plan(id="b" * 64, fingerprint=FP, model="fixture", experiment=design)
    evidence_id, _ = a.commit_experiment(plan, result, ref, scores)
    proof = a.get("proof", evidence_id)
    item = InterpretationInput(
        id="claim",
        fingerprint=FP,
        components=[proof["component"]],
        evidence=[evidence_id],
        description=proof["statement"],
        methodology="Prespecified last-token zero ablation",
        confidence=0.75,
        status="supported",
        limitations="Synthetic localised effect",
        reproducibility="Test fixture and declared token pairs",
    )
    good = a.interpret(item)
    modified = a.interpret(item.model_copy(update={"confidence": 0.8}))
    assert modified.created_at == good.created_at
    assert modified.modified_at >= good.modified_at
    with pytest.raises(ValueError, match="matching local"):
        a.interpret(item.model_copy(update={"description": "Unrelated claim"}))
    assert a.query("edge", anchor=proof["hypothesis"], kind="experimentally_supports")["entries"]
    restored = Atlas(LocalStore(replace(settings, state=settings.state.parent / "restored")))
    snapshot = a.snapshot()
    if transport == "snapshot":
        restored.import_snapshot(snapshot)
    else:
        path = tmp_path / "atlas.jsonl"
        assert export_bundle(a, path) == import_bundle(restored, path)
        transferred = restored.get("interpretation", "claim")
        original = a.get("interpretation", "claim")
        assert transferred["created_at"] == original["created_at"]
        assert transferred["modified_at"] == original["modified_at"]
    assert restored.get("interpretation", "claim")["status"] == "speculative"
    assert restored.get("proof", evidence_id)["trusted"] is False
    assert restored.get("proof", evidence_id)["scores"] == scores
    assert restored.query("edge", kind="experimentally_supports")["entries"] == []
    with pytest.raises(ValueError, match="matching local"):
        restored.interpret(item)
    assert restored.snapshot().evidence == snapshot.evidence


def test_single_use_approval_and_budget(settings, design):
    store = LocalStore(replace(settings, limits=Limits(storage_mib=1)))
    data = {"model": "fixture", "fingerprint": FP, "experiment": design.model_dump()}
    plan = Plan(id=digest(data), **data)
    store.save_plan(plan)
    with pytest.raises(ValueError, match="approval"):
        store.consume(plan.id)
    store.approve(plan.id)

    def consume():
        try:
            store.consume(plan.id)
        except ValueError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(lambda _: consume(), range(4))) == 1
    store.put_artifact("test", "x" * 600_000)
    with pytest.raises(ValueError, match="storage budget"):
        store.put_artifact("test", "y" * 600_000)


@pytest.mark.skipif(not os.environ.get("NEURALATLAS_NEO4J_URI"), reason="requires local Neo4j")
def test_neo4j_graph_roundtrip(tmp_path):
    import uuid

    from neuralatlas.neo4j_store import Neo4jStore

    graph = Neo4jStore()
    a = Atlas(LocalStore(Settings(tmp_path / "weights", tmp_path / "state", {}, Limits())), graph)
    prefix = uuid.uuid4().hex
    try:
        key, other = f"{prefix}-layer", f"{prefix}-model"
        a.add_node(node(key))
        a.add_node(node(other, "model_version"))
        a.add_edge(Edge(source=key, target=other, relation="belongs_to"))
        assert a.get("node", key)["id"] == key
        assert a.query("edge", anchor=key)["entries"][0]["target"] == other
        with graph.driver.session(database=graph.database) as session:
            assert (
                session.run(
                    "MATCH (:AtlasRecord {id:$id})-[:ATLAS_RELATION]->() RETURN count(*) AS n",
                    id=key,
                ).single()["n"]
                == 1
            )
        sqlite = Atlas(
            LocalStore(Settings(tmp_path / "weights", tmp_path / "sqlite", {}, Limits()))
        )
        first = tmp_path / "from-neo.jsonl"
        assert export_bundle(a, first) == import_bundle(sqlite, first)
        assert sqlite.get("node", key)["id"] == key
        extra = f"{prefix}-child"
        sqlite.add_node(node(extra))
        sqlite.add_edge(Edge(source=extra, target=key, relation="belongs_to"))
        second = tmp_path / "from-sqlite.jsonl"
        assert export_bundle(sqlite, second) == import_bundle(a, second)
        assert a.query("edge", anchor=extra)["entries"][0]["target"] == key
    finally:
        graph.close()
