import json
import os
import sys

import pytest
from mcp import Client, StdioServerParameters


async def test_real_stdio_client_and_persistent_approval(tmp_path, design):
    state = tmp_path / "state"
    env = {"NEURALATLAS_STATE": str(state), "NEURALATLAS_MODELS": str(tmp_path / "models")}
    command = StdioServerParameters(
        command=sys.executable, args=["-m", "neuralatlas", "serve"], env=env, cwd=tmp_path
    )
    async with Client(command, read_timeout_seconds=120) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert {"model_metadata", "atlas_get", "plan_experiment", "run_experiment"} <= tools.keys()
        assert "approve" not in tools
        preflight = await client.call_tool("model_preflight", {"model": "fixture"})
        assert not preflight.is_error
        assert preflight.structured_content["status"] == "candidate"
        assert preflight.structured_content["runtime_model_type"] == "fixture"
        assert tools["plan_experiment"].input_schema["$defs"]["Experiment"]["properties"][
            "held_out"
        ]
        response = await client.call_tool(
            "plan_experiment",
            {
                "model": "fixture",
                "experiment": design.model_dump(),
            },
        )
        assert not response.is_error, response.content
        plan = response.structured_content
        invalid = await client.call_tool("run_experiment", {"plan_id": plan["id"]})
        assert invalid.is_error
        blocked = await client.call_tool("model_metadata", {"model": "../models"})
        assert blocked.is_error
    from neuralatlas.config import Settings
    from neuralatlas.schema import Limits
    from neuralatlas.storage import LocalStore

    LocalStore(Settings(tmp_path / "models", state, {}, Limits())).approve(plan["id"])
    async with Client(command, read_timeout_seconds=120) as client:
        result = await client.call_tool("run_experiment", {"plan_id": plan["id"]})
        assert not result.is_error, result.content
        found = result.structured_content
        assert found["verdict"] == "supports" and found["summary"]["effect_mean"] == 7
        proof = await client.call_tool(
            "atlas_get", {"id": found["evidence_id"], "namespace": "proof"}
        )
        assert proof.structured_content["result"]["trusted"]
        search = await client.call_tool("atlas_find_evidence", {"fingerprint": plan["fingerprint"]})
        assert not search.is_error, search.content
        summary = search.structured_content["entries"][0]
        assert summary["id"] == found["evidence_id"] and summary["effect_mean"] == 7
        assert "scores" not in summary
        group = await client.call_tool("atlas_find_evidence", {"scope_id": summary["scope_id"]})
        assert not group.is_error, group.content
        assert group.structured_content["scope"]["local"]["supports"] == 1
        comparison = await client.call_tool(
            "atlas_compare_evaluations",
            {"left": found["evidence_id"], "right": found["evidence_id"]},
        )
        assert not comparison.is_error, comparison.content
        assert comparison.structured_content["shared_held_out"] == 4
        assert comparison.structured_content["held_out_jaccard"] == 1.0
        retrieved = await client.call_tool("read_artifact", {"id": found["artifact"]["id"]})
        import base64

        contents = json.loads(base64.b64decode(retrieved.structured_content["chunk"]))
        assert contents["payload"]["scores"]["control"] == [4, 6, 8, 10]
        assert (await client.call_tool("run_experiment", {"plan_id": plan["id"]})).is_error


@pytest.mark.skipif(not os.environ.get("NEURALATLAS_DOCKER_IMAGE"), reason="requires built image")
async def test_container_stdio():
    server = StdioServerParameters(
        command="docker",
        args=[
            "run",
            "--rm",
            "-i",
            "--read-only",
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "96",
            "--memory",
            "5g",
            "--tmpfs",
            "/var/lib/neuralatlas:uid=10001,gid=10001,mode=0700",
            os.environ["NEURALATLAS_DOCKER_IMAGE"],
            "serve",
        ],
    )
    async with Client(server, read_timeout_seconds=120) as client:
        listing = await client.list_tools()
        assert "capture_activations" in {tool.name for tool in listing.tools}
        hardware = await client.call_tool("hardware_status")
        assert not hardware.is_error, hardware.content
        headroom = hardware.structured_content["hardware"]["cgroup_memory_headroom_mib"]
        assert 0 < headroom <= 5 * 1024
        result = await client.call_tool(
            "capture_activations",
            {
                "model": "fixture",
                "trace": {"tokens": [4, 0], "layer": 0, "site": "attention", "coordinates": [0]},
            },
        )
        assert not result.is_error, result.content
        assert result.structured_content["summary"]["statistics"]["mean"] == 3
        assert result.structured_content["artifact"]["kind"] == "capture"
