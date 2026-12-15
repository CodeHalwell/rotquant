"""Build a derived llama.cpp body cache for a sealed split RotQuant Qwen4 model.

Only the metadata and tokenizer are read from the pinned Unsloth UD-IQ1_S
first shard. The weights all come from the RotQuant model. The matching custom
runtime must supply routed projections, route correction and n-gram lookup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

from rotquant.checkpoint import _sha256
from scripts import qwen4_small_body as body
from scripts.optimise_qwen4_small import _check_model
from scripts.qwen4_small_compare import SOURCE

LLAMA = Path(__file__).resolve().parents[1] / "third_party/llama.cpp"
# GGUF v3 prefix through the padded tensor directory. No Unsloth tensor is used.
HEADER_SIZE = 11_006_560
HEADER_SHA = "51bc67a2e297ec894b5d26ebacdf1fde3a1ead666b13efc034bd6395a810a28e"
ARCH = "qwen4exp"
LAYERS = 40
PLE = {
    "layer_multipliers": "layer_multipliers",
    "ngram_heads_offsets": "head_offsets",
    "ngram_heads_vocab_sizes": "head_vocab_sizes",
}


def _modules():
    """Use Qwen4ExpTextModel and its matching gguf-py from the local llama.cpp pin."""
    for folder in (LLAMA, LLAMA / "gguf-py"):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import gguf
    from conversion import qwen4exp

    if not all(Path(m.__file__).resolve().is_relative_to(LLAMA) for m in (gguf, qwen4exp)):
        raise ValueError("Expected the pinned local llama.cpp converter")
    return gguf, qwen4exp.Qwen4ExpTextModel


def _converter(gguf, text, config):
    # Use only the converter's mapping and tensor transforms. Its normal
    # constructor discovers an HF model directory and opens source weights.
    obj = text.__new__(text)
    obj.hparams = config
    obj.block_count = LAYERS
    obj.tensor_map = gguf.get_tensor_name_map(obj.model_arch, LAYERS)
    obj.fuse_gate_up_exps = False
    return obj


def _protected(model, layers):
    """Hash raw BF16 router, shared pairs in layer order, before any reshaping."""
    digest = hashlib.sha256()
    tensors = {}
    for i, item in enumerate(layers):
        path = model / item["name"]
        if path.stat().st_size != item["bytes"] or _sha256(path) != item["sha256"]:
            raise ValueError(f"Layer checksum mismatch at {i}")
        with safe_open(path, framework="pt", device="cpu") as f:
            router, shared = (f.get_tensor(key) for key in ("router", "shared"))
            for t in (router, shared):
                if t.dtype != torch.bfloat16:
                    raise ValueError("Expected original BF16 router and shared branch")
                digest.update(t.view(torch.uint8).numpy())
            tensors.update(_split(i, router, shared))
    return digest.hexdigest(), tensors


def _split(i, router, shared):
    size = 512 * 2048
    if router.shape != (256, 2048) or shared.shape != (3 * size + 2048,):
        raise ValueError("Invalid protected tensor shapes")
    down, gate, up, bias = shared.split((size, size, size, 2048))
    prefix = f"blk.{i}.ffn_"
    return {
        prefix + "gate_inp.weight": router,
        prefix + "down_shexp.weight": down.view(2048, 512),
        prefix + "gate_shexp.weight": gate.view(512, 2048),
        prefix + "up_shexp.weight": up.view(512, 2048),
        prefix + "gate_inp_shexp.weight": bias,
    }


def _geometry(state, metadata):
    digest = hashlib.sha256()
    for name, suffix in PLE.items():
        tensor = state[f"layers.1.ple.ple_embedding.{name}"]
        if tensor.dtype != torch.long or tensor.tolist() != metadata[f"{ARCH}.ple.{suffix}"]:
            raise ValueError(f"Wrong PLE geometry for {name}")
        digest.update(tensor.numpy())
    return digest.hexdigest()


def _metadata(gguf, writer, template):
    with template.open("rb") as stream:
        if hashlib.sha256(stream.read(HEADER_SIZE)).hexdigest() != HEADER_SHA:
            raise ValueError("Expected the pinned UD-IQ1_S shard 1 GGUF header")
    reader = gguf.GGUFReader(template)
    if reader.data_offset != HEADER_SIZE:
        raise ValueError("Invalid GGUF template data offset")
    geometry = {}
    for key, field in reader.fields.items():
        if not key.startswith((ARCH + ".", "tokenizer.")) or key == ARCH + ".nextn_predict_layers":
            continue
        value = field.contents()
        if key == ARCH + ".block_count":
            value = LAYERS
        elif key in (ARCH + ".attention.compress_ratios", ARCH + ".attention.recurrent_layers"):
            value = value[:LAYERS]
        if key.startswith(ARCH + ".ple."):
            geometry[key] = value
        # Preserve subtypes, in particular the 45-bit PLE multipliers.
        writer.add_key_value(key, value, *field.types)
    writer.add_string("general.name", "Qwen4-35B-A3B RotQuant text")
    writer.add_string("general.type", "model")
    writer.add_string("general.license", "apache-2.0")
    return geometry


def _mapped(converter, state):
    for name, tensor in state.items():
        if ".ple.ple_embedding." in name:
            continue
        src = name if name == "lm_head.weight" else "model." + name
        layer = int(name.split(".")[1]) if name.startswith("layers.") else None
        # Exact BF16 values need no conversion for permutations. Perform the
        # zero-centred gamma and negative-exponential transforms in FP32.
        if tensor.ndim == 1:
            tensor = tensor.float()
        yield from converter.modify_tensors(tensor, src, layer)


def _store(gguf, writer, name, value):
    if value.ndim == 1 or name.endswith(("conv1d.weight", "ffn_gate_inp.weight")):
        writer.add_tensor(name, value.float().contiguous().numpy())
    else:
        raw = value.bfloat16().contiguous().view(torch.int16).numpy()
        writer.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)


def _write(gguf, writer, tensors, protected):
    for name, value in tensors:
        _store(gguf, writer, name, value)
    for name, value in protected.items():
        _store(gguf, writer, name, value)
    # 694 body entries minus three PLE constants plus ten indexer splits,
    # and five protected tensors per layer.
    if len(writer.tensors[0]) != body.COUNT - len(PLE) + 10 + 5 * LAYERS:
        raise ValueError("Incomplete Qwen4 dense body")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()


@torch.inference_mode()
def export(model: Path, template: Path, output: Path, digest: str):
    """Verify a model manifest and export one new GGUF. Never replace a cache."""
    model, template, output = map(Path, (model, template, output))
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(model.resolve()):
        raise FileExistsError(f"Expected a fresh output outside the model: {output}")
    meta = _check_model(model, digest)
    if meta["source_sha256"] != SOURCE or meta["config"]["num_hidden_layers"] != LAYERS:
        raise ValueError("Unexpected Qwen4 source or layer count")
    gguf, text = _modules()
    converter = _converter(gguf, text, meta["config"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        temp = Path(stage) / "body.gguf"
        writer = gguf.GGUFWriter(temp, ARCH)
        geometry = _metadata(gguf, writer, template)
        print("Template verified. Decoding body and checking 40 layers.", flush=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_protected, model, meta["layers"])
            state = body.load_body(model / "body", meta["body"]["manifest_sha256"], device="cpu")
            protected_hash, protected = future.result()
        info = {
            "format": "split-v1",
            "body": json.loads((model / "body/manifest.json").read_bytes())["payload_sha256"],
            "protected": protected_hash,
            "ple": _geometry(state, geometry),
        }
        print("Verified inputs", info, flush=True)
        for key, value in info.items():
            writer.add_string("rotquant.qwen4." + key, value)
        try:
            _write(gguf, writer, _mapped(converter, state), protected)
        finally:
            writer.close()
        report = {**info, "bytes": temp.stat().st_size, "sha256": _sha256(temp)}
        os.link(temp, output)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "template", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--digest", required=True, help="SHA-256 of model/manifest.json")
    print(json.dumps(export(**vars(cli.parse_args()))))
