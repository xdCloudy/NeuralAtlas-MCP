"""Run the known circuit on a fresh isolated fixture over MCP stdio."""

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp import Client, StdioServerParameters

DESIGN = {
    "hypothesis": "Causal averaging carries the source token to the readout",
    "dataset": "analytic-transformer-heldout-v1",
    "discovery": [[2, 0]],
    "held_out": [[4, 0], [6, 0], [8, 0], [10, 0]],
    "layer": 0,
    "site": "attention",
    "coordinate": 0,
    "control_coordinate": 1,
    "target_token": 1,
    "reference_token": 0,
    "min_effect": 2,
    "seed": 7,
}


async def demo(work, repeat):
    root = Path(work)
    env = {"NEURALATLAS_STATE": str(root / "state"), "NEURALATLAS_MODELS": str(root / "models")}
    executable = [sys.executable, "-m", "neuralatlas"]
    server = StdioServerParameters(
        command=executable[0], args=[*executable[1:], "serve"], env=env, cwd=root
    )
    latencies = {}
    memory_peaks = {}

    async with Client(server, read_timeout_seconds=120) as client:

        async def call(name, arguments):
            reply = await client.call_tool(name, arguments)
            if reply.is_error or reply.structured_content is None:
                raise RuntimeError(f"{name} failed: {reply.content}")
            result = reply.structured_content
            timing = result.get("summary", {})
            if "elapsed_ms" in timing:
                latencies.setdefault(name, []).append(timing["elapsed_ms"])
                memory_peaks.setdefault(name, []).append(timing["worker_sampled_peak_rss_mib"])
            return result

        for _ in range(repeat):
            metadata = await call("model_metadata", {"model": "fixture"})
            trace = {"tokens": DESIGN["discovery"][0], "layer": 0, "site": "attention"}
            arguments = {"model": "fixture", "trace": trace}
            await call("capture_activations", arguments)
            attention = await call("inspect_attention", arguments)
            assert attention["summary"]["shape"] == [2, 2]
            attribution = await call(
                "attribute_margin",
                {
                    **arguments,
                    "target_token": 1,
                    "reference_token": 0,
                },
            )
            assert attribution["summary"]["ranking"][0] == {"coordinate": 0, "value": 2.0}
            plan = await call("plan_experiment", {"model": "fixture", "experiment": DESIGN})
            if (
                plan["fingerprint"] != metadata["fingerprint"]
                or plan["experiment"]
                != {
                    **DESIGN,
                    "direction": "decreases",
                    "control_tolerance": 0.05,
                }
                or plan["model"] != "fixture"
                or plan["backend"] != "fixture"
            ):
                raise RuntimeError("The returned plan differs from the built-in fixture procedure")
            subprocess.run(
                [*executable, "approve", plan["id"], "--yes"],
                cwd=root,
                env={**env, **local_environment()},
                check=True,
                stdout=subprocess.DEVNULL,
            )
            experiment = await call("run_experiment", {"plan_id": plan["id"]})
            proof = (
                await call(
                    "atlas_get",
                    {
                        "id": experiment["evidence_id"],
                        "namespace": "proof",
                    },
                )
            )["result"]
            assert proof["verdict"] == "supports"
            assert proof["effect_mean"] == 7.0 and proof["control_mean"] == 0.0
            assert proof["scores"]["baseline"] == [4.0, 6.0, 8.0, 10.0]
            assert proof["scores"]["treated"] == [0.0] * 4
        print(
            json.dumps(
                {
                    "checkpoint": metadata["fingerprint"],
                    "evidence_id": experiment["evidence_id"],
                    "effect_mean": proof["effect_mean"],
                    "effect_ci": proof["effect_ci"],
                    "control_mean": proof["control_mean"],
                    "samples_per_operation": repeat,
                    "median_elapsed_ms": {
                        name: round(statistics.median(values), 2)
                        for name, values in latencies.items()
                    },
                    "max_sampled_peak_rss_mib": {
                        name: max(values) for name, values in memory_peaks.items()
                    },
                },
                indent=2,
            )
        )


def local_environment():
    import os

    safe_names = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "PATHEXT", "LANG", "LC_ALL"}
    return {key: value for key, value in os.environ.items() if key.upper() in safe_names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--approve-fixture",
        action="store_true",
        required=True,
        help="Approve the fixed synthetic ablation in temporary demo state",
    )
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="neuralatlas-demo-") as work:
        asyncio.run(demo(work, args.repeat))


if __name__ == "__main__":
    main()
