"""An analytic causal transformer with one known attention-mediated mechanism."""

from types import SimpleNamespace

import numpy as np

from .stats import describe


class Fixture:
    def __init__(self):
        self.weights = {
            "embedding.weight": np.column_stack((np.arange(16), np.zeros((16, 3)))).astype("f4"),
            "blocks.0.attention.value.weight": np.diag([1, 0, 0, 0]).astype("f4"),
            "readout.weight": np.zeros((16, 4), dtype="f4"),
        }
        self.weights["readout.weight"][1, 0] = 2

    def architecture(self):
        return {
            "format": "analytic_fixture",
            "activation_candidate": True,
            "weight_inspection": True,
            "declared": {
                "model_type": "analytic-causal-transformer",
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "hidden_size": 4,
                "vocab_size": 16,
            },
        }

    def tensors(self):
        return [
            {"name": name, "shape": list(w.shape), "dtype": "F32", "bytes": w.nbytes}
            for name, w in self.weights.items()
        ]

    def statistics(self, name, cap):
        weight = self.weights[name].reshape(-1)
        samples = weight[np.arange(min(cap, len(weight))) * len(weight) // min(cap, len(weight))]
        return {
            "tensor": next(t for t in self.tensors() if t["name"] == name),
            "total_elements": weight.size,
            "sampling": "evenly_spaced",
            **describe(samples),
        }

    def model(self):
        import torch
        from torch import nn

        weights = self.weights

        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "value", torch.from_numpy(weights["blocks.0.attention.value.weight"])
                )

            def forward(self, x, probabilities):
                return probabilities @ (x @ self.value.T)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = Attention()
                self.mlp = nn.Identity()

            def forward(self, x, probabilities):
                residual = x + self.attention(x, probabilities)
                return residual + self.mlp(torch.zeros_like(residual))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([Block()])
                self.register_buffer("embedding", torch.from_numpy(weights["embedding.weight"]))
                self.register_buffer("readout", torch.from_numpy(weights["readout.weight"]))

            def forward(self, input_ids, output_attentions=False, **kwargs):
                length = input_ids.shape[1]
                lower = torch.ones(length, length, device=input_ids.device).tril()
                probabilities = lower / lower.sum(dim=-1, keepdim=True)
                output = self.blocks[0](self.embedding[input_ids], probabilities)
                return SimpleNamespace(
                    logits=output @ self.readout.T,
                    attentions=(probabilities[None, None],) if output_attentions else None,
                    router_logits=None,
                )

        return Model()
