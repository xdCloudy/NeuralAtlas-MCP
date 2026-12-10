"""Checkpoint discovery and read-only static inspection."""

import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol

import numpy as np
from safetensors import safe_open

from .config import read_json, under
from .stats import describe

ARCH_KEYS = (
    "model_type",
    "architectures",
    "hidden_size",
    "n_embd",
    "num_hidden_layers",
    "n_layer",
    "num_attention_heads",
    "n_head",
    "num_key_value_heads",
    "head_dim",
    "layer_types",
    "sliding_window",
    "num_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "num_shared_experts",
    "shared_expert_intermediate_size",
    "hc_count",
    "hc_lowrank",
    "ple_layer_ids",
    "ple_embed_dim",
    "indexer_budget",
    "indexer_compress_ratio",
    "vocab_size",
    "max_position_embeddings",
    "quantization_config",
    "compression_config",
)
SAFE_DTYPES = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "BF16": "<u2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U64": "<u8",
    "U32": "<u4",
    "U16": "<u2",
    "U8": "u1",
    "BOOL": "?",
}
FIXTURE_VERSION = b"causal-average-transformer-v1"
QWEN4_TEXT = "qwen4_moe_text"
RUNTIME_TYPES = {"gpt2", "llama", "qwen2", "qwen2_moe", "qwen3_next", QWEN4_TEXT}


def text_config(metadata: dict) -> dict:
    nested = metadata.get("text_config")
    return nested if isinstance(nested, dict) else metadata


def runtime_model_type(metadata: dict) -> str | None:
    model_type = metadata.get("model_type")
    if model_type == "qwen4_moe" and text_config(metadata).get("model_type") == QWEN4_TEXT:
        return QWEN4_TEXT
    return model_type if isinstance(model_type, str) and model_type in RUNTIME_TYPES else None


def is_quantized(metadata: dict) -> bool:
    return any(
        config.get(key) is not None
        for config in (metadata, text_config(metadata))
        for key in ("quantization_config", "compression_config")
    )


class StaticBackend(Protocol):
    def architecture(self) -> dict: ...
    def tensors(self) -> list[dict]: ...
    def statistics(self, name: str, cap: int) -> dict: ...


def hash_files(files: list[Path], base: Path) -> str:
    digest = hashlib.sha256(b"neuralatlas-manifest-v1\0")
    for path in sorted(files):
        name = path.relative_to(base).as_posix().encode()
        digest.update(len(name).to_bytes(4, "big") + name)
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


class Checkpoint:
    def __init__(self, spec, root: Path):
        self.spec = spec
        self.path = None
        self.shards: list[Path] = []
        self.files: list[Path] = []
        self.weight_map: dict[str, str] | None = None
        self.config: dict = {}
        if spec.backend == "fixture":
            return
        candidate = Path(spec.path)
        if candidate.anchor or ".." in candidate.parts:
            raise ValueError("Registry paths must be relative to the model root")
        self.path = under(root, root / candidate)
        self.base = self.path if self.path.is_dir() else self.path.parent
        if spec.backend == "gguf":
            self.shards = self._gguf_shards(self.path)
        elif self.path.is_file():
            if spec.backend == "transformers" or self.path.suffix != ".safetensors":
                raise ValueError("Expected a Transformers directory or a .safetensors file")
            self.shards = [self.path]
        else:
            self._discover_safetensors()
        self.files.extend(self.shards)
        self.files = sorted(set(self.files))
        self.state = self._file_state()

    def _local(self, name: str) -> Path:
        if not name or Path(name).name != name or ":" in name or name in {".", ".."}:
            raise ValueError("Checkpoint references must be plain file names")
        path = self.base / name
        resolved = under(self.base, path)
        if resolved != path or not path.is_file():
            raise ValueError("Checkpoint references must be regular files without symlinks")
        return path

    def _gguf_shards(self, path: Path) -> list[Path]:
        if not path.is_file() or path.suffix != ".gguf":
            raise ValueError("Expected a .gguf file")
        split = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", path.name)
        if split is None:
            return [path]
        prefix, index, total = split.groups()
        if int(index) != 1 or not 1 <= int(total) <= 128:
            raise ValueError("Register the first file of a GGUF split with at most 128 shards")
        return [self._local(f"{prefix}-{i:05d}-of-{total}.gguf") for i in range(1, int(total) + 1)]

    def _discover_safetensors(self):
        for name in ("config.json", "tokenizer.json", "generation_config.json"):
            if (self.base / name).exists():
                path = self._local(name)
                self.files.append(path)
                if name == "config.json":
                    self.config = read_json(path)
                    if not isinstance(self.config, dict):
                        raise ValueError("Checkpoint config must be a JSON object")
        index = self.base / "model.safetensors.index.json"
        if index.exists() and (self.base / "model.safetensors").exists():
            raise ValueError("Ambiguous checkpoint contains both index and single weight file")
        if index.exists():
            index = self._local(index.name)
            self.files.append(index)
            mapping = read_json(index)["weight_map"]
            if not isinstance(mapping, dict) or not mapping or len(mapping) > 100000:
                raise ValueError("Invalid safetensors index")
            if any(
                not isinstance(name, str) or not name.endswith(".safetensors")
                for name in mapping.values()
            ):
                raise ValueError("Index must reference .safetensors files")
            self.weight_map = mapping
            self.shards = [self._local(name) for name in sorted(set(mapping.values()))]
        else:
            self.shards = [self._local("model.safetensors")]

    def _file_state(self):
        result = []
        for path in self.files:
            stat = path.stat()
            result.append((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
        return result

    def unchanged(self):
        if self.files and self._file_state() != self.state:
            raise ValueError("Checkpoint changed during the operation")

    def fingerprint(self):
        if self.path is None:
            return hashlib.sha256(FIXTURE_VERSION).hexdigest()
        result = hash_files(self.files, self.base)
        self.unchanged()
        return result

    @property
    def weight_file_bytes(self) -> int:
        return sum(path.stat().st_size for path in self.shards)

    def static(self) -> StaticBackend:
        if self.spec.backend == "gguf":
            return GGUF(self)
        if self.spec.backend == "fixture":
            from .fixture import Fixture

            return Fixture()
        return Safetensors(self)


def tensor_entry(name, shape, dtype, nbytes):
    return {"name": name, "shape": list(map(int, shape)), "dtype": dtype, "bytes": int(nbytes)}


class Safetensors:
    def __init__(self, checkpoint: Checkpoint):
        self.checkpoint = checkpoint

    def architecture(self):
        config = self.checkpoint.config
        text = text_config(config)
        candidate = runtime_model_type(config)
        return {
            "format": "safetensors",
            "checkpoint_bytes": self.checkpoint.weight_file_bytes,
            "declared": {key: config[key] for key in ARCH_KEYS if key in config},
            "text_config": {key: text[key] for key in ARCH_KEYS if key in text},
            "weight_inspection": True,
            "runtime_model_type": candidate,
            "activation_candidate": (
                self.checkpoint.spec.backend == "transformers"
                and candidate is not None
                and not is_quantized(config)
                and (candidate != QWEN4_TEXT or self.checkpoint.spec.device != "auto")
            ),
        }

    def _entries(self, stack: ExitStack):
        seen = {}
        for path in self.checkpoint.shards:
            with path.open("rb") as stream:
                size = int.from_bytes(stream.read(8), "little")
                if not 2 <= size <= 32 * 1024 * 1024:
                    raise ValueError("Safetensors header exceeds parser limits")
                header = json.loads(stream.read(size))
            parsed = stack.enter_context(safe_open(str(path), framework="np"))
            for name in parsed.keys():
                if name in seen:
                    raise ValueError("Duplicate tensor across shards")
                entry = header[name]
                start, stop = entry["data_offsets"]
                seen[name] = (
                    tensor_entry(name, entry["shape"], entry["dtype"], stop - start),
                    path,
                    8 + size + start,
                )
        mapping = self.checkpoint.weight_map
        if mapping is not None and mapping != {name: row[1].name for name, row in seen.items()}:
            raise ValueError("Safetensors index does not match the shard contents")
        return seen

    def tensors(self):
        with ExitStack() as stack:
            return [entry for entry, _, _ in self._entries(stack).values()]

    def statistics(self, name, cap):
        with ExitStack() as stack:
            entry, path, start = self._entries(stack)[name]
        dtype = SAFE_DTYPES.get(entry["dtype"])
        if dtype is None:
            raise ValueError("This safetensors dtype has no numeric decoder")
        dtype = np.dtype(dtype)
        total = entry["bytes"] // dtype.itemsize
        samples = []
        count = min(total, cap)
        windows = min(count, 64)
        with path.open("rb") as stream:
            for window in range(windows):
                first = window * total // windows
                length = (window + 1) * count // windows - window * count // windows
                stream.seek(start + first * dtype.itemsize)
                values = np.frombuffer(stream.read(length * dtype.itemsize), dtype=dtype)
                if entry["dtype"] == "BF16":
                    values = (values.astype("<u4") << 16).view("<f4")
                samples.append(values)
        return {
            "tensor": entry,
            "total_elements": total,
            "sampling": "stratified_prefix_windows",
            **describe(np.concatenate(samples) if samples else np.array([])),
        }


class GGUF:
    def __init__(self, checkpoint: Checkpoint):
        from gguf import GGUFReader

        self.readers = [GGUFReader(path, mode="r") for path in checkpoint.shards]
        self.entries = {}
        for reader in self.readers:
            for tensor in reader.tensors:
                if tensor.name in self.entries:
                    raise ValueError("Duplicate GGUF tensor across shards")
                self.entries[tensor.name] = tensor

    def architecture(self):
        fields = {}
        allowed = re.compile(
            r"^(general\.(architecture|file_type|quantization_version)|split\.(count|no)"
            r"|[a-z0-9_]+\.(block_count|embedding_length|context_length|expert_count|"
            r"expert_used_count|expert_shared_count|attention\.(head_count|head_count_kv|"
            r"sliding_window)|ssm\.(state_size|conv_kernel)))$"
        )
        for name, field in self.readers[0].fields.items():
            if allowed.fullmatch(name) and len(field.data) <= 128:
                fields[name] = field.contents()
        return {
            "format": "gguf",
            "declared": fields,
            "shards": len(self.readers),
            "weight_inspection": True,
            "activation_candidate": False,
        }

    @staticmethod
    def _entry(tensor):
        return tensor_entry(
            tensor.name, tensor.shape[::-1], tensor.tensor_type.name, tensor.n_bytes
        )

    def tensors(self):
        return [self._entry(tensor) for tensor in self.entries.values()]

    def statistics(self, name, cap):
        from gguf import GGML_QUANT_SIZES, dequantize

        tensor = self.entries[name]
        block, size = GGML_QUANT_SIZES[tensor.tensor_type]
        if cap < block:
            raise ValueError(f"Sampling budget must fit one quantization block ({block})")
        total_blocks = tensor.n_elements // block
        count = min(total_blocks, cap // block)
        idx = np.arange(count, dtype=np.int64) * total_blocks // max(1, count)
        view = tensor.data.reshape(-1)
        if tensor.data.dtype == np.uint8 and size != 1:
            view = view.reshape(-1, size)
        try:
            values = dequantize(view[idx], tensor.tensor_type)
        except NotImplementedError as exc:
            raise ValueError("This GGUF type is indexed but its decoder is unavailable") from exc
        return {
            "tensor": self._entry(tensor),
            "total_elements": int(tensor.n_elements),
            "sampling": "evenly_spaced_quantization_blocks",
            **describe(values),
        }
