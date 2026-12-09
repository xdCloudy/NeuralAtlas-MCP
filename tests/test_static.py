from dataclasses import replace

import numpy as np
import pytest
from gguf import GGMLQuantizationType, GGUFWriter, quantize
from safetensors.numpy import save_file

from neuralatlas.backends import Checkpoint
from neuralatlas.schema import ModelSpec


def test_selective_safetensors_fingerprint_and_limits(tmp_path):
    data = np.arange(48, dtype=np.float32).reshape(6, 8)
    path = tmp_path / "model.safetensors"
    save_file({"model.layers.0.some": data}, path)
    spec = ModelSpec(backend="safetensors", path=path.name)
    first = Checkpoint(spec, tmp_path)
    assert first.static().tensors()[0]["shape"] == [6, 8]
    stats = first.static().statistics("model.layers.0.some", 4)
    assert stats["elements"] == 4 and stats["mean"] == 18 and stats["total_elements"] == 48
    original = first.fingerprint()
    save_file({"model.layers.0.some": data + 1}, path)
    with pytest.raises(ValueError, match="changed"):
        first.unchanged()
    assert original != Checkpoint(spec, tmp_path).fingerprint()


def test_shards_and_path_escape(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    folder = root / "tiny"
    folder.mkdir()
    save_file({"a": np.ones(2)}, folder / "part.safetensors")
    index = folder / "model.safetensors.index.json"
    index.write_text('{"weight_map":{"a":"part.safetensors"}}')
    spec = ModelSpec(backend="safetensors", path="tiny")
    assert Checkpoint(spec, root).static().tensors()[0]["name"] == "a"
    index.write_text('{"weight_map":{"a":"../part.safetensors"}}')
    with pytest.raises(ValueError, match="plain file"):
        Checkpoint(spec, root)
    with pytest.raises(ValueError, match="relative"):
        Checkpoint(spec.model_copy(update={"path": "../tiny"}), root)


def test_gguf_quantized_sample(tmp_path):
    path = tmp_path / "tiny.gguf"
    floats = np.linspace(-1, 1, 64, dtype=np.float32).reshape(2, 32)
    qtype = GGMLQuantizationType.Q4_0
    writer = GGUFWriter(path, "llama")
    writer.add_block_count(1)
    writer.add_tensor("blk.0.test", quantize(floats, qtype), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    model = Checkpoint(ModelSpec(backend="gguf", path=path.name), tmp_path).static()
    assert model.architecture()["declared"]["llama.block_count"] == 1
    assert model.tensors()[0]["shape"] == [2, 32]
    assert model.tensors()[0]["dtype"] == "Q4_0"
    stats = model.statistics("blk.0.test", 32)
    assert stats["elements"] == 32 and stats["total_elements"] == 64
    assert stats["mean"] == pytest.approx(floats[0].mean(), abs=0.1)
    with pytest.raises(ValueError, match="block"):
        model.statistics("blk.0.test", 31)


async def test_worker_layer_and_static_boundary(settings):
    from neuralatlas.service import Service

    settings.root.mkdir()
    save_file({"model.layers.1.w": np.ones(2)}, settings.root / "model.safetensors")
    app = Service(
        replace(
            settings,
            models={
                "tiny": ModelSpec(backend="safetensors", path="model.safetensors"),
            },
        )
    )
    result = await app.inspect("layer", "tiny", layer=1, offset=0, limit=10)
    assert result.summary["total"] == 1
    with pytest.raises(ValueError, match="static inspection"):
        await app.inspect("capture", "tiny", trace={"tokens": [1], "layer": 0})
