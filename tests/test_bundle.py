import json
import sys
from dataclasses import replace

import pytest

from neuralatlas.atlas import Atlas
from neuralatlas.bundle import export_bundle, import_bundle
from neuralatlas.cli import main
from neuralatlas.schema import Edge, NodeInput
from neuralatlas.storage import LocalStore

FP = "b" * 64


def node(key, description="Fixture graph record"):
    return NodeInput(id=key, kind="layer", fingerprint=FP, label=key, description=description)


def test_cli_bundle_roundtrip_beyond_snapshot_and_hierarchy_limits(
    settings,
    service,
    tmp_path,
    monkeypatch,
    capsys,
):
    a = service.atlas
    with a.graph.records(write=True) as tx:
        a.import_record(tx, "node", node("parent"))
        for index in range(550):
            ident = f"node-{index:04d}"
            a.import_record(tx, "node", node(ident, "x" * 1970))
            a.import_record(tx, "edge", Edge(source=ident, target="parent", relation="belongs_to"))
    with pytest.raises(ValueError):
        a.snapshot()
    path = tmp_path / "atlas.jsonl"
    monkeypatch.setenv("NEURALATLAS_MODELS", str(settings.root))
    monkeypatch.setenv("NEURALATLAS_STATE", str(settings.state))
    monkeypatch.setattr(sys, "argv", ["neuralatlas", "export-bundle", str(path)])
    assert main() == 0
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["counts"] == {"node": 551, "edge": 550, "interpretation": 0, "proof": 0}
    assert emitted["size_bytes"] == path.stat().st_size > 1024 * 1024
    state = tmp_path / "restored"
    monkeypatch.setenv("NEURALATLAS_STATE", str(state))
    monkeypatch.setattr(sys, "argv", ["neuralatlas", "import-bundle", str(path)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out) == emitted
    restored = Atlas(LocalStore(replace(settings, state=state)))
    assert restored.get("node", "node-0549")["description"] == "x" * 1970
    assert restored.get("node", "parent") == a.get("node", "parent")
    assert restored.query("edge", anchor="node-0549")["entries"][0]["target"] == "parent"


def test_bundle_corruption_and_import_conflicts_leave_existing_atlas_intact(
    settings,
    service,
    tmp_path,
):
    a = service.atlas
    a.add_node(node("a-first"))
    a.add_node(node("b-conflict"))
    path = tmp_path / "main.jsonl"
    export_bundle(a, path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        export_bundle(a, path)
    assert path.read_bytes() == original
    target = Atlas(LocalStore(replace(settings, state=tmp_path / "target")))
    target.add_node(node("b-conflict", "Existing record on the target"))
    path.write_bytes(original.replace(b"Fixture graph record", b"Altered graph record", 1))
    with pytest.raises(ValueError, match="checksum"):
        import_bundle(target, path)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="immutable"):
        import_bundle(target, path)
    assert [row["id"] for row in target.query("node")["entries"]] == ["b-conflict"]
    assert target.get("node", "b-conflict")["description"] == "Existing record on the target"
