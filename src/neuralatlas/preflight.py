"""Rejection checks that need file sizes but read no weight bytes."""

import importlib.util

import psutil

from .backends import QWEN4_TEXT, is_quantized, runtime_model_type
from .resources import effective_memory_headroom
from .schema import RuntimePreflight


def assess_runtime(checkpoint, limits) -> RuntimePreflight:
    spec = checkpoint.spec
    available = effective_memory_headroom(psutil.virtual_memory().available)
    cpu = min(available, limits.memory_mib * 2**20)
    weights = checkpoint.weight_file_bytes
    model_type = runtime_model_type(checkpoint.config)
    if spec.backend == "fixture":
        model_type = "fixture"
    status = "candidate"
    reason = "File sizes and configured placement pass the initial check"
    cuda = total = 0
    capacity = cpu

    if spec.backend in {"gguf", "safetensors"}:
        status, reason = "static_only", "This checkpoint backend supports static inspection only"
    elif model_type is None:
        status, reason = "unsupported", "Architecture has no NeuralAtlas runtime adapter"
    elif is_quantized(checkpoint.config):
        status, reason = "unsupported", "Quantized Transformers runtime has no validated adapter"
    elif checkpoint.path is not None and (checkpoint.base / "adapter_config.json").exists():
        status, reason = "unsupported", "PEFT adapter checkpoints are unsupported"
    elif model_type == QWEN4_TEXT and spec.device == "auto":
        status, reason = (
            "unsupported",
            "The Qwen4 MoE text adapter requires explicit CPU or CUDA placement",
        )
    elif importlib.util.find_spec("torch") is None or (
        spec.backend == "transformers" and importlib.util.find_spec("transformers") is None
    ):
        status, reason = (
            "runtime_unavailable",
            "Install the NeuralAtlas runtime extra for this operation",
        )
    elif spec.device in {"auto", "cuda"}:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            cuda = min(free, limits.cuda_mib * 2**20)
            capacity = cuda if spec.device == "cuda" else cuda + cpu
            if cuda == 0:
                status, reason = (
                    "over_budget",
                    "No CUDA memory is available for the requested placement",
                )
        elif spec.device == "cuda":
            capacity = 0
            status, reason = "cuda_unavailable", "CUDA is unavailable in this PyTorch installation"

    ceiling = capacity * 3 // 4
    if status == "candidate" and weights > ceiling:
        status, reason = "over_budget", "Checkpoint exceeds the memory preflight budget"
    return RuntimePreflight(
        backend=spec.backend,
        requested_device=spec.device,
        runtime_model_type=model_type,
        status=status,
        reason=reason,
        weight_file_bytes=weights,
        cpu_budget_bytes=cpu,
        cuda_budget_bytes=cuda,
        cuda_total_bytes=total,
        weight_ceiling_bytes=ceiling,
    )


def require_runtime(checkpoint, limits) -> RuntimePreflight:
    assessment = assess_runtime(checkpoint, limits)
    if assessment.status != "candidate":
        raise ValueError(assessment.reason)
    return assessment
