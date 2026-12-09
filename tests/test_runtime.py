import numpy as np
import pytest
from pydantic import ValidationError

from neuralatlas.backends import Checkpoint
from neuralatlas.runtime import Runtime
from neuralatlas.schema import Limits, ModelSpec, Trace
from neuralatlas.stats import linear_cka, paired


def test_ground_truth_and_intervention_cleanup(settings, design):
    runtime = Runtime(Checkpoint(settings.models["fixture"], settings.root), Limits(), design.seed)
    trace = Trace(tokens=[4, 0], layer=0, site="attention")
    original = runtime.trace(trace, target=(1, 0), attention=True)
    np.testing.assert_allclose(original["attention"][0], [[1, 0], [0.5, 0.5]])
    assert original["score"] == 4
    assert runtime.trace(trace, target=(1, 0), intervention=0)["score"] == 0
    assert runtime.trace(trace, target=(1, 0), intervention=1)["score"] == 4
    gradient = runtime.trace(trace, target=(1, 0), attribution=True)["attribution"]
    np.testing.assert_allclose(gradient, [4, 0, 0, 0])
    assert runtime.trace(trace, target=(1, 0))["score"] == 4
    assert runtime.experiment(design) == runtime.experiment(design)
    assert runtime.experiment(design)["verdict"] == "supports"
    assert (
        runtime.experiment(design.model_copy(update={"direction": "increases"}))["verdict"]
        == "contradicts"
    )


def test_research_controls_and_similarity(design):
    with pytest.raises(ValidationError, match="disjoint"):
        type(design).model_validate({**design.model_dump(), "discovery": [design.held_out[0]]})
    assert paired([3] * 4, [0] * 4, [0] * 4, design)["verdict"] == "inconclusive"
    a = np.arange(24, dtype=np.float32).reshape(8, 3)
    assert linear_cka(a, -2 * a + 1) == pytest.approx(1.0)
    assert linear_cka(a, a * 0) is None


@pytest.mark.parametrize("architecture", ["gpt2", "llama", "qwen2", "qwen2_moe", "qwen3_next"])
def test_tiny_local_transformers(tmp_path, architecture):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(19)
    config = AutoConfig.for_model(
        architecture,
        vocab_size=32,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    if architecture == "gpt2":
        config.n_positions = 32
    if architecture in {"qwen2_moe", "qwen3_next"}:
        config.num_experts = 4
        config.num_experts_per_tok = 2
        config.moe_intermediate_size = 16
        config.shared_expert_intermediate_size = 16
    if architecture == "qwen3_next":
        config.layer_types = ["linear_attention", "full_attention"]
        config.head_dim = 8
        config.linear_key_head_dim = 8
        config.linear_value_head_dim = 8
        config.linear_num_key_heads = 2
        config.linear_num_value_heads = 4
    folder = tmp_path / "tiny"
    original = AutoModelForCausalLM.from_config(config).eval()
    original.save_pretrained(folder)
    checkpoint = Checkpoint(ModelSpec(backend="transformers", path="tiny"), tmp_path)
    runtime = Runtime(checkpoint, Limits(), 30)
    assert checkpoint.static().architecture()["activation_candidate"]
    assert runtime.provenance()["runtime_model_type"] == architecture
    request = Trace(tokens=[3, 5, 7], layer=1, site="attention", coordinates=[0, 1])
    projected_positions = []

    def observe_readout(_module, _args, logits):
        projected_positions.append(logits.shape[1])

    with runtime.model.get_output_embeddings().register_forward_hook(observe_readout):
        output = runtime.trace(request, target=(2, 1), attention=True)
        unscored = runtime.trace(request, attention=True)
    assert projected_positions == [1]
    np.testing.assert_allclose(unscored["activation"], output["activation"])
    assert output["activation"].shape == (3, 2)
    assert output["attention"].shape == (4, 3, 3)
    expected = original(input_ids=torch.tensor([[3, 5, 7]])).logits[0, -1]
    assert output["score"] == pytest.approx(float((expected[2] - expected[1]).detach()), abs=1e-5)
    outcome = runtime.trace(request, target=(2, 1), attribution=True, capture=False)
    assert outcome["attribution"].shape == (32,)
    if architecture in {"qwen2_moe", "qwen3_next"}:
        counts = runtime.trace(request, routing=True, capture=False)["routing"]
        assert sum(entry["count"] for entry in counts["counts"]) == 6
    if architecture == "qwen3_next":
        assert runtime.trace(request.model_copy(update={"layer": 0}))["activation"].shape == (3, 2)
    checkpoint.unchanged()
