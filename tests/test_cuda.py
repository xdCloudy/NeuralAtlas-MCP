"""Opt-in checks for a CUDA-enabled PyTorch environment."""

import os
from dataclasses import replace

import pytest

from neuralatlas.schema import Limits, ModelSpec
from neuralatlas.service import Service

pytestmark = pytest.mark.skipif(
    os.environ.get("NEURALATLAS_TEST_CUDA") != "1", reason="requires opt-in GPU verification"
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    assert torch.cuda.is_available()
    root = tmp_path_factory.mktemp("cuda-model")
    torch.manual_seed(7)
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=4,
            n_head=12,
            n_embd=768,
            n_positions=32,
            vocab_size=128,
        )
    ).eval()
    model.save_pretrained(root / "tiny-gpt2")
    return root


async def test_cuda_hook_and_cpu_gpu_offload(settings, checkpoint):
    models = {
        device: ModelSpec(backend="transformers", path="tiny-gpt2", device=device)
        for device in ("cpu", "cuda", "auto")
    }
    app = Service(
        replace(
            settings,
            root=checkpoint,
            models=models,
            limits=Limits(memory_mib=1536, cuda_mib=1024, timeout_seconds=180),
        )
    )
    args = {
        "trace": {"tokens": [2, 4, 8], "layer": 2, "site": "block", "coordinates": [0]},
        "target_token": 1,
        "reference_token": 0,
    }
    baseline = await app.inspect("attribution", "cpu", **args)
    cuda = await app.inspect("attribution", "cuda", **args)
    assert cuda.summary["provenance"]["device"] == "cuda:0"
    assert cuda.summary["score"] == pytest.approx(baseline.summary["score"], abs=1e-4)
    offload = Service(
        replace(
            app.settings,
            limits=Limits(
                memory_mib=1536,
                cuda_mib=128,
                timeout_seconds=180,
            ),
        )
    )
    result = await offload.inspect("capture", "auto", trace=args["trace"])
    values = result.summary["provenance"]["device_map"].values()
    assert "cpu" in values and "0" in values
    reference = await app.inspect("capture", "cpu", trace=args["trace"])
    assert result.summary["statistics"]["mean"] == pytest.approx(
        reference.summary["statistics"]["mean"], abs=1e-4
    )
