"""Check runtime admission before the worker reads any checkpoint weights."""

import json
from types import SimpleNamespace

import pytest

from neuralatlas import preflight, resources
from neuralatlas.backends import Checkpoint
from neuralatlas.schema import Limits
from neuralatlas.worker import execute


@pytest.fixture
def request_data(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "gpt2"}), encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"synthetic file size fixture" * 100)
    return {
        "spec": {"backend": "transformers", "path": "model"},
        "limits": Limits().model_dump(),
        "args": {},
        "root": str(tmp_path),
    }


def test_over_budget_preflight_and_runtime_never_hash(request_data, monkeypatch, design):
    def prohibit_hash(_checkpoint):
        raise AssertionError("Preflight should not hash the checkpoint")

    monkeypatch.setattr(Checkpoint, "fingerprint", prohibit_hash)
    monkeypatch.setattr(preflight.psutil, "virtual_memory", lambda: SimpleNamespace(available=1024))
    report = execute({**request_data, "operation": "preflight"})
    assert report["status"] == "over_budget"
    assert report["weight_file_bytes"] > 768
    assert report["weight_ceiling_bytes"] == 768
    assert "fingerprint" not in report
    with pytest.raises(ValueError, match="memory preflight budget"):
        execute({**request_data, "operation": "capture"})
    with pytest.raises(ValueError, match="memory preflight budget"):
        execute({**request_data, "operation": "plan", "args": {"experiment": design.model_dump()}})


def test_admitted_plan_still_commits_content_fingerprint(request_data, design):
    first = execute(
        {
            **request_data,
            "operation": "plan",
            "args": {"experiment": design.model_dump()},
        }
    )
    static = execute({**request_data, "operation": "inspect"})
    assert first["fingerprint"] == static["fingerprint"]
    assert static["checkpoint_bytes"] > 0


def test_cgroup_headroom_accounts_for_ancestors_and_unlimited_groups(tmp_path):
    child = tmp_path / "service" / "worker"
    child.mkdir(parents=True)
    for path, maximum, usage in (
        (tmp_path, "max", 9000),
        (child.parent, "8000", 7200),
        (child, "4096", 300),
    ):
        (path / "memory.max").write_text(maximum, encoding="ascii")
        (path / "memory.current").write_text(str(usage), encoding="ascii")
    assert resources.cgroup_v2_headroom(tmp_path, "0::/service/worker\n") == 800
    (child.parent / "memory.current").write_text("8010", encoding="ascii")
    assert resources.cgroup_v2_headroom(tmp_path, "0::/service/worker\n") == 0
    assert resources.cgroup_v2_headroom(tmp_path, "5:memory:/service\n") is None


def test_cgroup_headroom_can_reject_checkpoint_even_if_host_has_room(request_data, monkeypatch):
    monkeypatch.setattr(preflight.psutil, "virtual_memory", lambda: SimpleNamespace(available=9000))
    monkeypatch.setattr(resources, "cgroup_memory_headroom", lambda: 1024)
    result = execute({**request_data, "operation": "preflight"})
    assert result["status"] == "over_budget" and result["cpu_budget_bytes"] == 1024
