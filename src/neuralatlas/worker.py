"""Fixed-operation child process. Stdout carries one JSON response."""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from queue import SimpleQueue
from threading import Thread

import psutil

from .backends import QWEN4_TEXT, Checkpoint, text_config
from .lease import RETRY_SECONDS, WORKER_READY, Lease
from .preflight import assess_runtime, require_runtime
from .resources import cgroup_memory_headroom
from .schema import Experiment, Limits, ModelSpec, Probe, Trace
from .stats import describe

MAX_RESPONSE = 384 * 1024
MAX_REQUEST = 512 * 1024
STATIC_OPERATIONS = {"inspect", "tensors", "layer", "weights"}
RUNTIME_OPERATIONS = {
    "plan",
    "experiment",
    "capture",
    "similarity",
    "discover",
    "probe",
    "attention",
    "routing",
    "attribution",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def hardware():
    import importlib.util
    import platform

    ram = psutil.virtual_memory()
    data = {
        "system": platform.system(),
        "cpu_count": psutil.cpu_count(),
        "ram_total_mib": ram.total // 2**20,
        "ram_available_mib": ram.available // 2**20,
        "torch_available": importlib.util.find_spec("torch") is not None,
        "cuda": [],
    }
    if data["torch_available"]:
        import torch

        data["torch_version"] = str(torch.__version__)
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            data["cuda"].append(
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "free_mib": free // 2**20,
                    "total_mib": total // 2**20,
                }
            )
    cgroup = cgroup_memory_headroom()
    if cgroup is not None:
        data["cgroup_memory_headroom_mib"] = cgroup // 2**20
    return data


def execute(request):
    operation = request["operation"]
    if operation == "hardware":
        return hardware()
    limits = Limits.model_validate(request["limits"])
    spec = ModelSpec.model_validate(request["spec"])
    checkpoint = Checkpoint(spec, Path(request["root"]))
    args = request["args"]
    if operation == "preflight":
        result = assess_runtime(checkpoint, limits).model_dump()
        checkpoint.unchanged()
        return result
    if operation in RUNTIME_OPERATIONS:
        placement = require_runtime(checkpoint, limits)
        if operation == "plan":
            design = Experiment.model_validate(args["experiment"])
            if design.site == "ple":
                layers = text_config(checkpoint.config).get("ple_layer_ids")
                if (
                    placement.runtime_model_type != QWEN4_TEXT
                    or not isinstance(layers, list)
                    or design.layer + 1 not in layers
                ):
                    raise ValueError("The chosen layer has no per-layer embedding hook")
    elif operation not in STATIC_OPERATIONS:
        raise ValueError("Unknown worker operation")
    fingerprint = checkpoint.fingerprint()
    expected = request.get("fingerprint")
    if expected is not None and expected != fingerprint:
        raise ValueError("Approved fingerprint differs from the current checkpoint")
    if operation == "plan":
        result = {}
    elif operation == "inspect":
        result = checkpoint.static().architecture()
    elif operation in {"tensors", "layer"}:
        entries = checkpoint.static().tensors()
        if operation == "layer":
            layer = args["layer"]
            pattern = re.compile(r"(?:^|\.)(?:blocks|block|layers|blk|h)\." + str(layer) + r"\.")
            entries = [entry for entry in entries if pattern.search(entry["name"])]
        else:
            entries = [entry for entry in entries if entry["name"].startswith(args["prefix"])]
        page = sorted(entries, key=lambda x: x["name"])
        offset, limit = args["offset"], args["limit"]
        result = {
            "total": len(page),
            "entries": page[offset : offset + limit],
            "next_offset": offset + limit if offset + limit < len(page) else None,
        }
        if operation == "layer":
            result["resolution"] = "tensor_name_convention"
    elif operation == "weights":
        result = checkpoint.static().statistics(args["tensor"], args["sample"])
    else:
        result = dynamic(operation, checkpoint, limits, args)
    checkpoint.unchanged()
    return {"fingerprint": fingerprint, **result}


def dynamic(operation, checkpoint, limits, args):
    from .analysis import discover, project, top_coordinates
    from .runtime import Runtime

    if operation == "experiment":
        design = Experiment.model_validate(args["experiment"])
        if any(len(x) > limits.tokens for x in design.held_out + design.discovery):
            raise ValueError("Experiment exceeds token limits")
        runtime = Runtime(checkpoint, limits, design.seed)
        result = runtime.experiment(design)
        scores = {key: result.pop(key) for key in ("baseline", "treated", "control")}
        return {**result, "provenance": runtime.provenance(), "artifact_payload": scores}
    trace = Trace.model_validate(args["trace"])
    runtime = Runtime(checkpoint, limits, trace.seed)
    provenance = runtime.provenance()
    if operation == "similarity":
        right = Trace.model_validate(args["other"])
        if right.seed != trace.seed:
            raise ValueError("Similarity requires a shared seed")
        return {**runtime.compare(trace, right), "provenance": provenance}
    if operation == "discover":
        traces = [trace.model_copy(update={"tokens": tokens}) for tokens in args["prompts"]]
        batch = []
        elements = 0
        for item in traces:
            activation = runtime.trace(item)["activation"]
            elements += activation.size
            if elements > limits.capture_elements:
                raise ValueError("Combined feature capture exceeds the element budget")
            batch.append(activation)
        return {**discover(batch, trace.coordinates), "provenance": provenance}
    if operation == "probe":
        probe = Probe.model_validate(args["probe"])
        values = runtime.trace(trace, coordinates=probe.coordinates)["activation"]
        return {**project(values, probe), "provenance": provenance}
    if operation == "attention":
        values = runtime.trace(trace, attention=True, capture=False)["attention"]
        if args["head"] >= len(values):
            raise ValueError("Head index outside the attention map")
        selected = values[args["head"]]
        return {
            "head": args["head"],
            "shape": list(selected.shape),
            "statistics": describe(selected),
            "provenance": provenance,
            "artifact_payload": {"prefix": selected[:32, :32].tolist()},
        }
    if operation == "routing":
        return {
            **runtime.trace(trace, routing=True, capture=False)["routing"],
            "provenance": provenance,
        }
    if operation == "attribution":
        target = (args["target_token"], args["reference_token"])
        result = runtime.trace(trace, target=target, attribution=True, capture=False)
        return {
            "score": result["score"],
            "method": "last_token_gradient_times_activation",
            "ranking": top_coordinates(result["attribution"]),
            "provenance": provenance,
        }
    if operation == "capture":
        result = runtime.trace(trace)["activation"]
        return {
            "shape": list(result.shape),
            "statistics": describe(result),
            "coordinates": trace.coordinates,
            "provenance": provenance,
            "artifact_payload": {"prefix": result[:32, :32].tolist()},
        }
    raise ValueError("Unknown worker operation")


def respond(payload):
    try:
        response = {"result": execute(json.loads(payload))}
        encoded = canonical(response)
        if len(encoded) > MAX_RESPONSE:
            raise ValueError("Worker response exceeds output budget")
    except Exception as exc:
        # Keep errors from native loaders from echoing local paths or checkpoint strings.
        message = "Worker rejected the input or encountered a backend error"
        declared = type(exc) is ValueError and exc.__traceback__ is not None
        if declared:
            origin = exc.__traceback__
            while origin.tb_next is not None:
                origin = origin.tb_next
            if origin.tb_frame.f_globals.get("__name__", "").startswith(
                ("neuralatlas", "__main__")
            ):
                message = str(exc)[:240]
        if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
            message = "Worker exhausted memory; reduce checkpoint or capture size"
        if isinstance(exc, ModuleNotFoundError) and exc.name in {"torch", "transformers"}:
            message = "Install the NeuralAtlas runtime extra for this operation"
        if type(exc) is KeyError:
            message = "Requested key or tensor was not found"
        encoded = canonical({"error": message})
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def read_request(queue):
    """Keep reading the supervisor pipe so owner exit cancels an orphaned worker."""
    fd = sys.stdin.fileno()
    if sys.platform == "win32":
        import msvcrt

        msvcrt.setmode(fd, os.O_BINARY)

    def read_exact(size):
        data = bytearray()
        while len(data) < size:
            chunk = os.read(fd, size - len(data))
            if not chunk:
                os._exit(1)
            data.extend(chunk)
        return data

    try:
        size = int.from_bytes(read_exact(4), "big")
        if not 0 < size <= MAX_REQUEST:
            os._exit(1)
        queue.put(read_exact(size))
        # A second frame is invalid. The normal end of this pipe means the supervisor exited.
        os.read(fd, 1)
    finally:
        os._exit(1)


def main():
    pending = SimpleQueue()
    # Raw descriptor reads avoid leaving Python's buffered stdin locked at interpreter shutdown.
    Thread(target=read_request, args=(pending,), daemon=True).start()
    with Lease(Path(sys.argv[1])) as lease:
        while not lease.acquire():
            time.sleep(RETRY_SECONDS)
        sys.stdout.buffer.write(WORKER_READY)
        sys.stdout.buffer.flush()
        respond(pending.get())


if __name__ == "__main__":
    main()
