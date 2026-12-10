# Backends

An operator registers relative paths under a model root. Each alias selects a backend. All inference is local and uses explicit model token IDs.

| Backend and format | Static inspection | Runtime validation | Notes |
| --- | --- | --- | --- |
| fixture | Analytic weights and architecture | Windows and Linux CPU | Known one-head causal averaging mechanism |
| safetensors | Single files and Transformers-style sharded directories | Static only | Supported real integer, float, boolean, and BF16 decoding |
| gguf | Single files and conventionally named split sets | Static only | Memory-mapped metadata and deterministic sampling of supported numeric blocks |
| transformers / GPT-2, Llama, Qwen2 | Safetensors metadata, tensors, and sampled weights | Tiny generated configurations on CPU | Block, attention-output, MLP-output hooks and full attention probabilities |
| transformers / Qwen2 MoE | Same | Tiny generated configuration on CPU | Observed router logits, reconstructed top-k expert counts, no expert-specific intervention |
| transformers / Qwen3-Next | Same | Tiny generated hybrid configuration on CPU | Linear-attention output hook; full-attention layers expose attention probabilities. Router logits map to routed layers |
| transformers / Qwen4 MoE text, unreleased | Includes declared residual stream, per-layer embedding, and sparse-attention settings | Tiny standalone and sharded fixtures on CPU; sharded fixture attribution on Windows CUDA | Indexed attention, linear attention output, router assignments, and per-layer embedding output |
| Qwen4-35B-A3B | File-format inspection via safetensors or GGUF | Full checkpoint unvalidated | Text view of the checkpoint format is exercised on tiny fixtures. Image, video, and MTP inputs are outside the adapter |
| Strata | Inspect a registered underlying GGUF file | Unsupported | Inference endpoints are independent of NeuralAtlas |
| Other architectures, quantized Transformers runtime, custom remote code, pickle weights | Static format inspection where the parser supports the file | Unsupported | No runtime hook coverage |

`activation_candidate` means the operator selected the Transformers backend and the declared architecture is allowlisted. It gives no guarantee that a specific checkpoint fits the budgets, loads cleanly, or exposes a requested hook. Static architecture tables reproduce selected declarations from the checkpoint and are not a functional reconstruction.

Transformers `device: "cpu"` is the locked default. `"cuda"` targets GPU 0 in a CUDA-capable PyTorch environment. `"auto"` can ask Accelerate for CPU/GPU placement under configured limits and falls back to CPU when no CUDA device is available. The Qwen4 adapter accepts explicit CPU or CUDA placement. Its mixed-device path and disk placement remain unsupported. A tiny GPT-2 checkpoint passed native Windows CUDA and mixed CPU/GPU placement tests on an RTX 3060. A tiny Qwen4 checkpoint passed the CUDA attribution parity test on that card. Device and dtype choices can change model outputs and need recording when comparing experiments.

GGUF reports logical tensor shape, storage quantization and sampled dequantized values. Values can differ from the original full-precision checkpoint. Qwen2 MoE and Qwen3-Next counts reconstruct top-k from router logits. Ties and backend-specific dispatch can differ from those counts. The Qwen4 MoE text adapter observes the selected router's returned top-k expert IDs directly. The summary identifies its observation method and reports assignments omitted from the top 32 displayed experts.

The Qwen4 MoE text adapter uses the built-in Transformers `Qwen4MoeForCausalLM` with local safetensors and eager attention. The `ple` site is available only on layers with a per-layer embedding module. `block` and `ple` coordinates flatten the residual streams, so coordinate `i` maps to stream `i // hidden_size` and offset `i % hidden_size`. The `attention` and `mlp` sites expose single hidden-width outputs before reinjection. Runtime provenance records the width, number of streams and zero-based PLE layer indices. Attention maps come from the requested indexed-attention layer. Linear-attention layers expose output activations and decline probability-map requests. [Transformers Qwen4 MoE release notes](https://github.com/huggingface/transformers/releases/tag/v5.26.0)

A `qwen4_moe` checkpoint with a `qwen4_moe_text` configuration uses the text decoder through Transformers' local causal-LM loader. The fingerprint covers the full registered checkpoint. Use `model_preflight` to check the conservative file-size budget before hashing. The official 35B checkpoint index declares 113.6 GB of tensors across 33 shards, beyond the initial reference machine's memory budget. [Official safetensors index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json)

Layer inspection uses static tensor naming conventions. Runtime hook sites name block, attention, and MLP module outputs. A coordinate at one of these sites does not identify a head, expert, or individual MLP neuron without further architecture-specific analysis.

In the unreleased version, Transformers observation-only calls run the decoder without projecting vocabulary logits. Attribution and controlled experiment forwards project only the final position, which is the sole position used by their logit-margin objective.
