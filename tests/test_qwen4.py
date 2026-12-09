"""Check Qwen4 MoE text hooks against the upstream eager model."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from safetensors.numpy import save_file

from neuralatlas.backends import QWEN4_TEXT, Checkpoint
from neuralatlas.runtime import Runtime
from neuralatlas.schema import Limits, ModelSpec, Trace
from neuralatlas.service import Service


@pytest.fixture
def qwen4_model(tmp_path):
    import torch
    from transformers import AutoModelForCausalLM, Qwen4MoeTextConfig

    torch.manual_seed(19)
    torch.set_num_threads(1)
    cfg = Qwen4MoeTextConfig(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "indexed_attention"],
        max_position_embeddings=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        eos_token_id=1,
    )
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    with torch.no_grad():
        # A tie exposes accidental reconstruction of the actual dispatch with NumPy's sort.
        model.model.layers[1].mlp.gate.weight.zero_()
    model.save_pretrained(tmp_path / "tiny-qwen4")
    return model, Checkpoint(ModelSpec(backend="transformers", path="tiny-qwen4"), tmp_path)


def test_qwen4_coordinates_attention_and_routing(qwen4_model):
    import torch

    model, checkpoint = qwen4_model
    before = checkpoint.fingerprint()
    runtime = Runtime(checkpoint, Limits(), 30)
    assert checkpoint.static().architecture()["activation_candidate"]
    assert runtime.provenance()["runtime_model_type"] == QWEN4_TEXT
    assert runtime.provenance()["coordinate_layout"] == {
        "flattened_residual_stream_sites": ["block", "ple"],
        "hidden_size": 32,
        "residual_streams": 2,
        "ple_layers_zero_based": [0],
    }
    trace = Trace(tokens=[2, 3, 4, 5, 6, 7, 8, 9, 10], layer=1, site="attention")
    original_assignments = []

    def observe_gate(_module, _args, output):
        original_assignments.extend(output[2].flatten().tolist())

    with model.model.layers[1].mlp.gate.register_forward_hook(observe_gate), torch.no_grad():
        reference = model(torch.tensor([trace.tokens]), use_cache=False, output_attentions=True)

    result = runtime.trace(trace, attention=True, routing=True, target=(2, 1))
    assert result["activation"].shape == (9, 32)
    assert result["attention"].shape == (4, 9, 9)
    np.testing.assert_allclose(result["attention"], reference.attentions[0][0], atol=1e-6)
    expected_counts = dict(Counter(original_assignments))
    assert result["routing"]["interpretation"] == "observed_router_top_k_assignments"
    assert {row["expert"]: row["count"] for row in result["routing"]["counts"]} == expected_counts
    assert result["routing"]["other_assignments"] == 0
    expected_score = reference.logits[0, -1, 2] - reference.logits[0, -1, 1]
    assert result["score"] == pytest.approx(expected_score.item(), abs=1e-6)
    for site, width in (("block", 64), ("mlp", 32), ("attention", 32), ("ple", 64)):
        selected = trace.model_copy(update={"layer": 0, "site": site})
        output = runtime.trace(selected, target=(2, 1), attribution=True)
        assert output["activation"].shape == (9, width)
        assert output["attribution"].shape == (width,)
        assert np.isfinite(output["attribution"]).all()
    with pytest.raises(ValueError, match="does not expose attention"):
        runtime.trace(trace.model_copy(update={"layer": 0}), attention=True)
    with pytest.raises(ValueError, match="no per-layer embedding"):
        runtime.trace(trace.model_copy(update={"site": "ple"}))

    def ablate_ple(_module, _args, output):
        revised = output.clone()
        revised[:, -1, 32] = 0
        return revised

    with model.model.layers[0].ple.register_forward_hook(ablate_ple), torch.no_grad():
        intervened = model(torch.tensor([trace.tokens]), use_cache=False).logits[0, -1]
    selected = trace.model_copy(update={"site": "ple", "layer": 0})
    edited = runtime.trace(selected, target=(2, 1), intervention=32, capture=False)
    assert edited["score"] == pytest.approx(float(intervened[2] - intervened[1]), abs=1e-6)
    assert runtime.trace(selected, target=(2, 1), capture=False)["score"] == pytest.approx(
        expected_score.item(), abs=1e-6
    )
    assert checkpoint.fingerprint() == before


def test_qwen4_selective_observation_budget(qwen4_model):
    _, checkpoint = qwen4_model
    runtime = Runtime(checkpoint, Limits(capture_elements=64), 30)
    trace = Trace(tokens=[2, 3, 4, 5], layer=1, site="attention")
    # Exactly one four-head 4x4 map fits. Collecting every block's map would not.
    assert runtime.trace(trace, attention=True, capture=False)["attention"].size == 64
    with pytest.raises(
        ValueError,
        match="Attention capture exceeds",
    ):
        runtime.trace(
            trace.model_copy(update={"tokens": [2, 3, 4, 5, 6]}), attention=True, capture=False
        )


async def test_qwen4_worker_exposes_ple_provenance(qwen4_model, settings):
    _, checkpoint = qwen4_model
    app = Service(replace(settings, root=checkpoint.base.parent, models={"qwen4": checkpoint.spec}))
    result = await app.inspect(
        "capture",
        "qwen4",
        trace={"tokens": [3, 4, 5], "site": "ple", "layer": 0, "coordinates": [0, 32]},
    )
    assert result.summary["shape"] == [3, 2]
    assert result.summary["provenance"]["coordinate_layout"]["residual_streams"] == 2
    assert result.artifact.kind == "capture"


def test_multimodal_and_quantized_qwen4_stay_static(tmp_path):
    import json

    directory = tmp_path / "static-only"
    directory.mkdir()
    save_file({"layer.weight": np.ones(2)}, directory / "model.safetensors")
    config_path = directory / "config.json"
    spec = ModelSpec(backend="transformers", path=directory.name)
    config_path.write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {"model_type": QWEN4_TEXT, "hc_count": 4},
            }
        ),
        encoding="utf-8",
    )
    checkpoint = Checkpoint(spec, tmp_path)
    architecture = checkpoint.static().architecture()
    assert not architecture["activation_candidate"]
    assert architecture["text_config"]["hc_count"] == 4
    with pytest.raises(ValueError, match="no NeuralAtlas runtime adapter"):
        Runtime(checkpoint, Limits(), 0)
    config_path.write_text(
        json.dumps(
            {
                "model_type": QWEN4_TEXT,
                "text_config": {"quantization_config": {"quant_method": "fp8"}},
            }
        ),
        encoding="utf-8",
    )
    checkpoint = Checkpoint(spec, tmp_path)
    assert not checkpoint.static().architecture()["activation_candidate"]
    with pytest.raises(ValueError, match="Quantized Transformers runtime"):
        Runtime(checkpoint, Limits(), 0)
