"""Architecture-specific hook discovery and worker-local runtime operations."""

import importlib.metadata
import random

import numpy as np
import psutil

from .backends import RUNTIME_TYPES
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
        self.model_type = config.get("model_type")
        if self.model_type not in RUNTIME_TYPES:
            raise ValueError("Architecture has no NeuralAtlas runtime adapter")
        if config.get("quantization_config") or config.get("compression_config"):
            raise ValueError("Quantized Transformers runtime has no validated adapter")
        if (checkpoint.base / "adapter_config.json").exists():
            raise ValueError("PEFT adapter checkpoints are unsupported")
        spec = checkpoint.spec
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

        if attention:
            heads = 1 if self.backend == "fixture" else self.model.config.num_attention_heads
            if len(self.blocks) * heads * len(request.tokens) ** 2 > self.limits.capture_elements:
                raise ValueError("Attention capture exceeds the element budget")
        if routing and self.model_type not in {"qwen2_moe", "qwen3_next"}:
            raise ValueError("No router-logit adapter is registered for this architecture")
        if routing:
            experts = self.model.config.num_experts
            if len(self.blocks) * experts * len(request.tokens) > self.limits.capture_elements:
                raise ValueError("Router-logit capture exceeds the element budget")
        flags = {"output_router_logits": True} if routing else {}
        handle = (
            module.register_forward_hook(hook)
            if capture or attribution or (intervention is not None)
            else None
        )
        try:
            with torch.set_grad_enabled(attribution):
                out = self.model(
                    input_ids=tokens, use_cache=False, output_attentions=attention, **flags
                )
                if target is not None:
                    positive, negative = target
                    if max(target) >= self.vocab:
                        raise ValueError("Target or reference token exceeds vocabulary")
                    score = (
                        out.logits[0, -1, positive].float() - out.logits[0, -1, negative].float()
                    )
                    saved["score"] = float(score.detach().item())
                    if attribution:
                        source = saved.pop("attribution_source")
                        (gradient,) = torch.autograd.grad(score, source)
                        saved["attribution"] = self.array((gradient * source)[0, -1])
                if attention:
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
                if routing:
                    saved["routing"] = self._routing(out, request.layer)
        finally:
            if handle is not None:
                handle.remove()
        return saved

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
        from .analysis import summarize_routing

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
