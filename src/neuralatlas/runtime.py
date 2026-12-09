"""Architecture-specific hook discovery and worker-local runtime operations."""

import importlib.metadata
import random
from contextlib import ExitStack

import numpy as np
import psutil

from .analysis import summarize_dispatch, summarize_routing
from .backends import QWEN4_TEXT, is_quantized, runtime_model_type
from .stats import describe, linear_cka, paired


class Runtime:
    def __init__(self, checkpoint, limits, seed):
        import torch

        self.torch = torch
        self.limits = limits
        self.seed = seed
        self.backend = checkpoint.spec.backend
        self.quantization = "none"
        self.model_type = "fixture"
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

        if self.backend == "fixture":
            self.model = checkpoint.static().model()
            self.blocks = self.model.blocks
            self.vocab = 16
            self.context = limits.tokens
            self.device = torch.device("cpu")
        elif self.backend == "transformers":
            self._load_hf(checkpoint)
        else:
            raise ValueError("This checkpoint backend supports static inspection only")
        self.model.eval().requires_grad_(False)

    def _load_hf(self, checkpoint):
        from transformers import AutoModelForCausalLM

        torch = self.torch
        config = checkpoint.config
        self.checkpoint_model_type = config.get("model_type")
        self.model_type = runtime_model_type(config)
        if self.model_type is None:
            raise ValueError("Architecture has no NeuralAtlas runtime adapter")
        if is_quantized(config):
            raise ValueError("Quantized Transformers runtime has no validated adapter")
        if (checkpoint.base / "adapter_config.json").exists():
            raise ValueError("PEFT adapter checkpoints are unsupported")
        spec = checkpoint.spec
        if self.model_type == QWEN4_TEXT and spec.device != "cpu":
            raise ValueError("The Qwen4 MoE text adapter currently requires CPU placement")
        ram = min(psutil.virtual_memory().available, self.limits.memory_mib * 2**20)
        options = {}
        capacity = ram
        if spec.device in {"auto", "cuda"} and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            cuda = min(free, self.limits.cuda_mib * 2**20)
            torch.cuda.set_per_process_memory_fraction(cuda / total, 0)
            options["device_map"] = {"": 0}
            capacity = cuda
            if spec.device == "auto":
                options.update(
                    device_map="auto", max_memory={0: cuda * 3 // 4, "cpu": ram * 3 // 4}
                )
                capacity += ram
        elif spec.device == "cuda":
            raise ValueError("CUDA is unavailable in this PyTorch installation")

        checkpoint_bytes = sum(path.stat().st_size for path in checkpoint.shards)
        if checkpoint_bytes * 4 > capacity * 3:
            raise ValueError("Checkpoint exceeds the memory preflight budget")
        # Validate shard names and mappings before handing the directory to Transformers.
        checkpoint.static().tensors()
        # The path is validated, local, and content fingerprinted before loading.
        self.model, loading = AutoModelForCausalLM.from_pretrained(  # nosec B615
            checkpoint.base,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            use_kernels=False,
            output_loading_info=True,
            dtype="auto",
            attn_implementation="eager",
            **options,
        )
        if any(
            loading.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
                "conversion_errors",
            )
        ):
            raise ValueError("Checkpoint tensors do not match the selected runtime architecture")
        device_map = getattr(self.model, "hf_device_map", {})
        if any(value == "disk" for value in device_map.values()):
            raise ValueError("Disk weight placement is unsupported")
        self.blocks = (
            self.model.transformer.h if self.model_type == "gpt2" else self.model.model.layers
        )
        self.vocab = self.model.config.vocab_size
        self.context = getattr(self.model.config, "max_position_embeddings", self.limits.tokens)
        self.device = self.model.get_input_embeddings().weight.device
        if self.device.type == "meta":
            self.device = torch.device("cuda:0" if spec.device == "auto" else "cpu")

    def provenance(self):
        result = {
            "backend": self.backend,
            "runtime_model_type": self.model_type,
            "seed": self.seed,
            "device": str(self.device),
            "deterministic_algorithms": True,
            "pytorch": str(self.torch.__version__),
            "quantization": self.quantization,
            "device_map": {
                key: str(value) for key, value in getattr(self.model, "hf_device_map", {}).items()
            },
        }
        if self.backend == "transformers":
            result["transformers"] = importlib.metadata.version("transformers")
            result["dtype"] = str(self.model.dtype)
            result["checkpoint_model_type"] = self.checkpoint_model_type
        if self.model_type == QWEN4_TEXT:
            config = self.model.config
            result["coordinate_layout"] = {
                "flattened_residual_stream_sites": ["block", "ple"],
                "hidden_size": config.hidden_size,
                "residual_streams": config.hc_count,
                "ple_layers_zero_based": [i - 1 for i in config.ple_layer_ids],
            }
        return result

    def _tokens(self, tokens):
        if len(tokens) > min(self.context, self.limits.tokens) or max(tokens) >= self.vocab:
            raise ValueError("Input token length or vocabulary range exceeds runtime limits")
        return self.torch.tensor([tokens], dtype=self.torch.long, device=self.device)

    def _module(self, layer, site):
        if layer >= len(self.blocks):
            raise ValueError("Layer index outside the runtime model")
        block = self.blocks[layer]
        if site == "block":
            return block
        if site == "mlp":
            return block.mlp
        if site == "ple":
            module = getattr(block, "ple", None) if self.model_type == QWEN4_TEXT else None
            if module is None:
                raise ValueError("The chosen layer has no per-layer embedding hook")
            return module
        if self.model_type == "fixture":
            return block.attention
        if self.model_type == "gpt2":
            return block.attn
        attention = getattr(block, "self_attn", None)
        return attention if attention is not None else block.linear_attn

    def trace(
        self,
        request,
        *,
        target=None,
        intervention=None,
        attribution=False,
        attention=False,
        routing=False,
        capture=True,
        coordinates=None,
    ):
        torch = self.torch
        tokens = self._tokens(request.tokens)
        if target is not None and max(target) >= self.vocab:
            raise ValueError("Target or reference token exceeds vocabulary")
        saved = {}
        module = self._module(request.layer, request.site)
        coordinates = request.coordinates if coordinates is None else coordinates

        def hook(_module, _args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
                raise ValueError("Hook has no batch-token-width representation")
            if coordinates and max(coordinates) >= tensor.shape[-1]:
                raise ValueError("Capture coordinate exceeds activation width")
            if capture:
                count = tensor.shape[0] * tensor.shape[1] * (len(coordinates) or tensor.shape[-1])
                if count > self.limits.capture_elements:
                    raise ValueError("Activation capture exceeds the element budget")
                view = tensor[..., coordinates] if coordinates else tensor
                saved["activation"] = self.array(view[0])
            transformed = tensor
            if intervention is not None:
                if intervention >= tensor.shape[-1]:
                    raise ValueError("Intervention coordinate exceeds activation width")
                transformed = tensor.clone()
                transformed[:, -1, intervention] = 0
            if attribution:
                if tensor.numel() > self.limits.capture_elements:
                    raise ValueError("Attribution exceeds the element budget")
                transformed = tensor.detach().requires_grad_(True)
                saved["attribution_source"] = transformed
            if transformed is not tensor:
                return (transformed, *output[1:]) if isinstance(output, tuple) else transformed
            return None

        qwen4 = self.model_type == QWEN4_TEXT
        if attention:
            heads = 1 if self.backend == "fixture" else self.model.config.num_attention_heads
            layers = 1 if qwen4 else len(self.blocks)
            if layers * heads * len(request.tokens) ** 2 > self.limits.capture_elements:
                raise ValueError("Attention capture exceeds the element budget")
        if routing and self.model_type not in {"qwen2_moe", "qwen3_next", QWEN4_TEXT}:
            raise ValueError("No router-logit adapter is registered for this architecture")
        if routing:
            width = (
                self.model.config.num_experts_per_tok if qwen4 else self.model.config.num_experts
            )
            layers = 1 if qwen4 else len(self.blocks)
            if layers * width * len(request.tokens) > self.limits.capture_elements:
                raise ValueError("Router-logit capture exceeds the element budget")
        flags = (
            {"output_router_logits": routing and not qwen4}
            if self.model_type in {"qwen2_moe", "qwen3_next", QWEN4_TEXT}
            else {}
        )
        forward = self.model
        if self.backend == "transformers":
            if target is None:
                forward = self.model.base_model
            else:
                flags["logits_to_keep"] = 1
        with ExitStack() as hooks:
            if capture or attribution or intervention is not None:
                hooks.enter_context(module.register_forward_hook(hook))
            if qwen4:
                self._observe_qwen4(hooks, request.layer, attention, routing, saved)
            with torch.set_grad_enabled(attribution):
                out = forward(
                    input_ids=tokens,
                    use_cache=False,
                    output_attentions=attention and not qwen4,
                    output_hidden_states=False,
                    **flags,
                )
                if target is not None:
                    positive, negative = target
                    score = (
                        out.logits[0, -1, positive].float() - out.logits[0, -1, negative].float()
                    )
                    saved["score"] = float(score.detach().item())
                    if attribution:
                        source = saved.pop("attribution_source")
                        (gradient,) = torch.autograd.grad(score, source)
                        saved["attribution"] = self.array((gradient * source)[0, -1])
                if attention and not qwen4:
                    weights = getattr(out, "attentions", None)
                    mapped = list(range(len(self.blocks)))
                    if self.model_type == "qwen3_next":
                        full = [
                            i
                            for i, kind in enumerate(self.model.config.layer_types)
                            if kind == "full_attention"
                        ]
                        if request.layer not in full:
                            raise ValueError(
                                "The chosen layer does not expose attention probabilities"
                            )
                        if weights is not None and len(weights) == len(full):
                            mapped = full
                    if weights is None or len(weights) != len(mapped):
                        raise ValueError("This model did not expose a layer-aligned attention map")
                    selected = weights[mapped.index(request.layer)]
                    if selected is None:
                        raise ValueError("The chosen layer does not expose attention probabilities")
                    saved["attention"] = self.array(selected[0])
                if routing and not qwen4:
                    saved["routing"] = self._routing(out, request.layer)
        if (attention and "attention" not in saved) or (routing and "routing" not in saved):
            raise ValueError("The selected module did not emit an observation")
        return saved

    def _observe_qwen4(self, hooks, layer, attention, routing, saved):
        """Observe only the selected indexed-attention or routing module."""
        block = self.blocks[layer]
        if attention:
            indexed_attention = getattr(block, "self_attn", None)
            if indexed_attention is None:
                raise ValueError("The chosen layer does not expose attention probabilities")

            def observe_attention(_module, _args, output):
                _, weights = output
                if (
                    weights is None
                    or weights.ndim != 4
                    or weights.numel() > self.limits.capture_elements
                ):
                    raise ValueError("Unexpected Qwen4 attention probability layout or size")
                saved["attention"] = self.array(weights[0])

            hooks.enter_context(indexed_attention.register_forward_hook(observe_attention))
        if routing:
            config = self.model.config

            def observe_routing(_module, _args, output):
                _, _, ids = output
                if ids.ndim != 2 or ids.shape[-1] != config.num_experts_per_tok:
                    raise ValueError("Unexpected Qwen4 router assignment shape")
                if ids.numel() > self.limits.capture_elements:
                    raise ValueError("Router assignment capture exceeds the element budget")
                saved["routing"] = summarize_dispatch(
                    ids.detach().cpu().numpy(),
                    config.num_experts,
                    "observed_router_top_k_assignments",
                )

            hooks.enter_context(block.mlp.gate.register_forward_hook(observe_routing))

    def _routing(self, out, layer):
        routed_layers = []
        for index, block in enumerate(self.blocks):
            if getattr(block.mlp, "gate", None) is not None and hasattr(block.mlp, "experts"):
                routed_layers.append(index)
        raw = getattr(out, "router_logits", None)
        if raw is None or len(raw) != len(routed_layers) or layer not in routed_layers:
            raise ValueError("This layer did not expose aligned router logits")
        logits = raw[routed_layers.index(layer)]
        if logits.ndim not in {2, 3} or logits.shape[-1] != self.model.config.num_experts:
            raise ValueError("Unexpected router logit layout")
        return summarize_routing(
            self.array(logits.reshape(-1, logits.shape[-1])),
            self.model.config.num_experts_per_tok,
        )

    @staticmethod
    def array(tensor):
        return tensor.detach().float().cpu().numpy().copy()

    def compare(self, left, right):
        xs = self.trace(left)["activation"]
        ys = self.trace(right)["activation"]
        if xs.size + ys.size > self.limits.capture_elements:
            raise ValueError("Combined comparison capture exceeds the element budget")
        if len(xs) != len(ys):
            raise ValueError("Similarity requires equal sequence lengths and an aligned design")
        return {
            "left": describe(xs),
            "right": describe(ys),
            "matched_positions": len(xs),
            "linear_cka": linear_cka(xs, ys),
        }

    def experiment(self, design):
        from .schema import Trace

        baseline, treated, control = [], [], []
        for tokens in design.held_out:
            request = Trace(tokens=tokens, layer=design.layer, site=design.site)
            target = (design.target_token, design.reference_token)
            baseline.append(self.trace(request, target=target, capture=False)["score"])
            treated.append(
                self.trace(request, target=target, intervention=design.coordinate, capture=False)[
                    "score"
                ]
            )
            control.append(
                self.trace(
                    request, target=target, intervention=design.control_coordinate, capture=False
                )["score"]
            )
        return paired(baseline, treated, control, design)
