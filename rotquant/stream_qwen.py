"""Block-streamed fitting and replay for local dense Qwen3.5-family text decoders.

Only a single decoder block needs to be resident. The output is independently
readable, including when the source was a conditional-generation checkpoint.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import math
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from .auto import CompressionConfig, _device, _write
from .auto_bank import Variant, VariantBank, _config
from .auto_calibration import _seed
from .auto_plan import _variant_bytes
from .auto_search import below_limit, fingerprint
from .checkpoint import _sha256, save_packed_checkpoint
from .rotate import RandomizedHadamard
from .trit_vocab import TritEmbedding, TritHead
from .trits import TritLinear, unpack_trits

_FORMAT = "rotquant-qwen-text-stream-v1"
_TILE_ROWS = 1024


@dataclass(frozen=True)
class StreamConfig:
    target_device: str = "auto"
    dtype: str = "float16"
    bits: tuple[str | int, ...] = ("ternary", 2, 3, 4)
    ternary_blocks: tuple[int, ...] = (1024, 128)
    seed: int = 0
    max_tensor_bytes: int | None = None
    trials: int = 8
    calibration_tokens: int = 128
    max_ppl_increase: float = 0.02

    def __post_init__(self):
        CompressionConfig(
            target_device=self.target_device,
            dtype=self.dtype,
            bits=self.bits,
            ternary_blocks=self.ternary_blocks,
            seed=self.seed,
            max_bytes=self.max_tensor_bytes,
            max_trials=self.trials,
            calibration_tokens=self.calibration_tokens,
            max_ppl_increase=self.max_ppl_increase,
        )
        alternatives = len(self.bits)
        if "ternary" in self.bits:
            alternatives += len(self.ternary_blocks) - 1
        if alternatives > 6:
            raise ValueError("use at most six alternatives per projection")
        if self.calibration_tokens < 2:
            raise ValueError("need at least two calibration tokens")


def _config_text(root):
    cfg = transformers.AutoConfig.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    text = getattr(cfg, "text_config", cfg)
    if (
        not isinstance(text, qwen.Qwen3_5TextConfig)
        or getattr(cfg, "quantization_config", None)
        or getattr(text, "quantization_config", None)
        or not set(text.layer_types) <= {"linear_attention", "full_attention"}
    ):
        raise ValueError("expected a dense Qwen3_5 text or conditional-generation model")
    text._attn_implementation = "sdpa"
    text.architectures = ["Qwen3_5ForCausalLM"]
    return text


def _empty_layer(config, index):
    with torch.device("meta"):
        return qwen.Qwen3_5DecoderLayer(config, index).eval()


def _sites(layer):
    return {
        name: m
        for name, m in layer.named_modules()
        if type(m) is nn.Linear and name.split(".")[-1] not in {"in_proj_a", "in_proj_b"}
    }


class DenseSource:
    """Read HF safetensors one block at a time. Never instantiate a dense model."""

    def __init__(self, source):
        self.root = Path(source)
        self.config = _config_text(self.root)
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            self.index = json.loads(index.read_bytes())["weight_map"]
        else:
            with safe_open(self.root / "model.safetensors", framework="pt", device="cpu") as f:
                self.index = dict.fromkeys(f.keys(), "model.safetensors")
        if any(Path(p).name != p or not p.endswith(".safetensors") for p in self.index.values()):
            raise ValueError("invalid local safetensors shard name")
        self.prefix = (
            "model.language_model."
            if "model.language_model.embed_tokens.weight" in self.index
            else "model."
        )
        self.embed_key = self.prefix + "embed_tokens.weight"
        self.head_key = self.embed_key if self.config.tie_word_embeddings else "lm_head.weight"
        required = {self.embed_key, self.head_key, self.prefix + "norm.weight"}
        for i in range(self.config.num_hidden_layers):
            prefix = f"{self.prefix}layers.{i}."
            expected = {prefix + k for k in _empty_layer(self.config, i).state_dict()}
            actual = {k for k in self.index if k.startswith(prefix)}
            if actual != expected:
                raise ValueError(f"source layer {i} differs from config: {actual ^ expected}")
            required.update(expected)
        if not required <= self.index.keys():
            raise ValueError(f"missing source weights: {required - self.index.keys()}")
        self.shards = sorted({self.index[k] for k in required})

    def snapshot(self):
        paths = [self.root / k for k in ["config.json", *self.shards]]
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            paths.append(index)
        return [(s.st_ino, s.st_size, s.st_mtime_ns) for s in (p.stat() for p in paths)]

    def digest(self):
        # Bind resume to content, not a mutable directory name.
        hashes = {k: _sha256(self.root / k) for k in self.shards}
        return fingerprint([_sha256(self.root / "config.json"), self.index, hashes])

    def tensor(self, key):
        with safe_open(self.root / self.index[key], framework="pt", device="cpu") as f:
            value = f.get_tensor(key)
        if not value.is_floating_point():
            raise ValueError(f"expected dense floating point weights for {key}")
        return value

    def vocabulary(self, head=False):
        value = self.tensor(self.head_key if head else self.embed_key)
        if value.shape != (self.config.vocab_size, self.config.hidden_size):
            raise ValueError("source vocabulary shape mismatch")
        return value

    def norm(self, dtype):
        value = self.tensor(self.prefix + "norm.weight").to(dtype)
        if value.shape != (self.config.hidden_size,):
            raise ValueError("source norm shape mismatch")
        return value

    def layer(self, index, device, dtype):
        layer = _empty_layer(self.config, index)
        prefix = f"{self.prefix}layers.{index}."
        by_file = defaultdict(list)
        for name in layer.state_dict():
            by_file[self.index[prefix + name]].append(name)
        state = {}
        for filename, names in by_file.items():
            with safe_open(self.root / filename, framework="pt", device="cpu") as f:
                for name in names:
                    tensor = f.get_tensor(prefix + name)
                    if not tensor.is_floating_point():
                        raise ValueError(f"expected floating point tensor {prefix + name}")
                    state[name] = tensor.to(device=device, dtype=dtype)
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.requires_grad_(False).eval()


def _layout(config, opts):
    width = config.hidden_size
    groups = (width + 127) // 128
    vocab_bytes = (1 if config.tie_word_embeddings else 2) * (
        width + config.vocab_size * groups * 28
    )
    fixed = vocab_bytes + width * getattr(torch, opts.dtype).itemsize
    ranges = []
    largest_block = largest_bank = 0
    for i in range(config.num_hidden_layers):
        layer = _empty_layer(config, i).to(dtype=getattr(torch, opts.dtype))
        sites = _sites(layer)
        if not 1 <= len(sites) <= 7:
            raise ValueError("unexpected decoder projection count")
        total = sum(x.nbytes for x in layer.state_dict().values())
        largest_block = max(largest_block, total)
        bank = 0
        remaining = total - sum(p.nbytes for m in sites.values() for p in m.parameters())
        low = high = remaining
        for m in sites.values():
            costs = []
            for bits in opts.bits:
                quant = (
                    None
                    if bits == "ternary"
                    else _config(
                        {"bits": bits, "group_size": 128, "seed": opts.seed, "gptq": False}
                    )
                )
                cost = sum(_variant_bytes(m, quant).values())
                costs.append(cost)
                bank += cost * (
                    len({math.gcd(m.in_features, b) for b in opts.ternary_blocks})
                    if bits == "ternary"
                    else 1
                )
            low += min(costs)
            high += max(costs)
        ranges.append((low, high))
        largest_bank = max(largest_bank, bank)
    minimum = fixed + sum(lo for lo, _ in ranges)
    maximum = fixed + sum(hi for _, hi in ranges)
    if opts.max_tensor_bytes is not None and opts.max_tensor_bytes < minimum:
        raise ValueError(f"tensor budget below the {minimum}-byte text minimum")
    return (
        fixed,
        ranges,
        {
            "mode": "metadata_only",
            "format": _FORMAT,
            "scope": "text only",
            "blocks": len(ranges),
            "minimum_tensor_bytes": minimum,
            "maximum_tensor_bytes": maximum,
            "budget": min(maximum, opts.max_tensor_bytes or maximum),
            "largest_dense_block_bytes": largest_block,
            "largest_block_candidate_bytes": largest_bank,
            "vocabulary_bytes": vocab_bytes,
            "notes": "Tensor sizes exclude workspace, file headers, tokenizer, vision and MTP. No peak VRAM or quality measurement.",
        },
    )


def plan_stream(source, settings=None):
    """Use only local config.json. Does not open shards or require a GPU."""
    return _layout(_config_text(Path(source)), settings or StreamConfig())[2]


def _next_cap(ranges, remaining):
    # Spread spare bytes proportional to each layer's headroom. Roll unused
    # bytes forward, reserving enough for the cheapest recipe in every layer.
    minimum = sum(lo for lo, _ in ranges)
    space = sum(hi - lo for lo, hi in ranges)
    lo, hi = ranges[0]
    return lo + min(hi - lo, (remaining - minimum) * (hi - lo) // max(space, 1))


def _forward(layer, rotary, x):
    # One unpadded document per call. SDPA's is_causal path applies the
    # triangular mask. Gated DeltaNet sees no padding or carried state.
    positions = torch.arange(x.shape[1], device=x.device).view(1, -1)
    return layer(
        x,
        position_embeddings=rotary(x, positions[None].expand(3, -1, -1)),
        position_ids=positions,
        attention_mask=None,
        use_cache=False,
    )


def _sample(rows, limit):
    pieces = []
    for x in rows:
        if limit < 2:
            break
        pieces.append(x[:, :limit])
        limit -= pieces[-1].numel()
    return pieces


def _check_rows(rows, cfg):
    result = []
    for row in rows:
        if row.ndim == 1:
            row = row.unsqueeze(0)
        if (
            row.ndim != 2
            or row.shape[0] != 1
            or row.dtype not in (torch.int32, torch.int64)
            or not 2 <= row.numel() <= cfg.max_position_embeddings
            or row.min() < 0
            or row.max() >= cfg.vocab_size
        ):
            raise ValueError("expected one unpadded document of valid token IDs per row")
        result.append(row.cpu().long())
    if not result:
        raise ValueError("empty sample")
    return result


def _save_entry(path, spec):
    _write(path / "entry.json", {**spec, "checksum": fingerprint(spec)})


def _read_entry(path, identity):
    entry = json.loads((path / "entry.json").read_bytes())
    checksum = entry.pop("checksum")
    if entry["identity"] != identity or checksum != fingerprint(entry):
        raise ValueError(f"stage identity or checksum mismatch at {path.name}")
    if _sha256(path / "state.safetensors") != entry["state_hash"]:
        raise ValueError(f"state checksum mismatch at {path.name}")
    return entry


def _vocab_owner(weight, device, dtype, block, seed):
    rows, width = weight.shape
    packed = torch.empty(rows, (width + 127) // 128, 28, dtype=torch.uint8)
    for start in range(0, rows, _TILE_ROWS):
        tile = weight[start : start + _TILE_ROWS].to(device=device, dtype=dtype)
        linear = nn.Linear(width, len(tile), bias=False, device="meta")
        linear.weight = nn.Parameter(tile, requires_grad=False)
        owner = TritLinear.from_linear(linear, block=block, seed=seed)
        packed[start : start + len(tile)].copy_(owner.blocks)
    return packed, owner.act_rotation.signs.cpu()


def _fit_vocab(source, path, key, device, dtype, opts):
    # The source is memory mapped. Only the current row tile visits the GPU.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "vocab"
        stage.mkdir()
        tensors = {"norm": source.norm(dtype)}
        for name, seed in [("embedding", opts.seed), ("head", opts.seed + 1)]:
            if name == "head" and source.config.tie_word_embeddings:
                continue
            blocks, signs = _vocab_owner(
                source.vocabulary(head=name == "head"), device, dtype, opts.ternary_blocks[0], seed
            )
            tensors[name + ".blocks"] = blocks
            tensors[name + ".signs"] = signs
        target = stage / "state.safetensors"
        save_file(tensors, target)
        _save_entry(
            stage,
            {
                "identity": key,
                "state_hash": _sha256(target),
                "tensor_bytes": sum(t.nbytes for t in tensors.values()),
            },
        )
        stage.rename(path)


def _owner(tensors, name, cfg, opts):
    if name == "head" and cfg.tie_word_embeddings:
        name = "embedding"
    width = cfg.hidden_size
    rot = RandomizedHadamard(width, block=math.gcd(width, opts.ternary_blocks[0]))
    rot.signs = tensors[name + ".signs"]
    owner = TritLinear(tensors[name + ".blocks"], rot, dtype=getattr(torch, opts.dtype))
    if owner.out_features != cfg.vocab_size:
        raise ValueError("packed vocabulary size mismatch")
    return owner


def _teacher_step(layer, rotary, states, capture):
    gathered = defaultdict(list)
    hooks = []
    if capture:
        for name, module in _sites(layer).items():

            def save(_, inputs, name=name):
                gathered[name].append(inputs[0].reshape(-1, inputs[0].shape[-1]))

            hooks.append(module.register_forward_pre_hook(save))
    try:
        outputs = [_forward(layer, rotary, x) for x in states]
    finally:
        for hook in hooks:
            hook.remove()
    return outputs, {k: torch.cat(v) for k, v in gathered.items()}


def _fit_layer(layer, rotary, activations, inputs, targets, path, identity, index, cap, opts):
    """Rank substitutions by block damage on the actual compressed prefix."""
    sites = _sites(layer)
    device = inputs[0].device
    fixed = {
        k: t.cpu().contiguous()
        for k, t in layer.state_dict().items()
        if k.rsplit(".", 1)[0] not in sites
    }
    overhead = sum(t.nbytes for t in fixed.values())
    scalar = tuple(b for b in opts.bits if b != "ternary")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        work = Path(tmp)
        bank = VariantBank(work / "candidates", identity)
        table = {}
        for name, module in sites.items():
            seed = _seed(f"model.language_model.layers.{index}.{name}", opts.seed, 0)
            common = {"seed": seed, "activations": activations[name]}
            choices = bank.fit(name, module, scalar, group_size=128, **common) if scalar else []
            if "ternary" in opts.bits:
                for block in dict.fromkeys(
                    math.gcd(module.in_features, b) for b in opts.ternary_blocks
                ):
                    choices.append(bank.fit_ternary(name, module, block=block, **common))
            table[name] = choices
        # The teacher activations are already captured. Replace the same
        # block's projections in place, release dense matrices as we go.
        del module, sites
        energy = sum(x.float().square().sum() for x in targets).clamp_min(1e-30)
        cache = {}
        measured = {}

        def measure(plan):
            key = tuple(v.key for v in plan)
            if key not in measured:
                for v in plan:
                    if v.key not in cache:
                        cache[v.key] = bank.load(v, device=device)
                    layer.set_submodule(v.name, cache[v.key])
                error = sum(
                    (_forward(layer, rotary, x).float() - y.float()).square().sum()
                    for x, y in zip(inputs, targets)
                )
                loss = (error / energy).item()
                if not math.isfinite(loss):
                    raise ValueError(f"non-finite reconstruction loss at layer {index}")
                measured[key] = loss
            return measured[key]

        # Score one substitution at a time. Marginal damage need not be
        # positive because the input already contains upstream quantisation.
        options = list(table.values())
        high = tuple(min(row, key=lambda v: v.score) for row in options)
        base = measure(high)
        damage = {
            v.key: measure((*high[:i], v, *high[i + 1 :])) - base
            for i, row in enumerate(options)
            for v in row
        }

        def feasible():
            for plan in itertools.product(*options):
                size = overhead + sum(v.nbytes for v in plan)
                if size <= cap:
                    yield sum(damage[v.key] for v in plan), size, plan

        candidates = heapq.nsmallest(opts.trials, feasible(), key=lambda row: row[:2])
        if not candidates:
            raise ValueError(f"no feasible candidate at layer {index}")
        loss, size, selected = min(
            ((measure(plan), n, plan) for _, n, plan in candidates), key=lambda x: x[:2]
        )
        # Publish exactly the selected entries with the block. A killed
        # process can leave temporary files, never a partial published layer.
        stage = work / "winner"
        stage.mkdir()
        for v in selected:
            (bank.root / v.key).rename(stage / v.key)
        target = stage / "state.safetensors"
        save_file(fixed, target)
        _save_entry(
            stage,
            {
                "identity": identity,
                "state_hash": _sha256(target),
                "index": index,
                "tensor_bytes": size,
                "cap": cap,
                "relative_mse": loss,
                "probes": len(measured),
                "selected": [asdict(v) for v in selected],
                "metadata_hashes": {
                    v.key: _sha256(stage / v.key / "variant.json") for v in selected
                },
            },
        )
        stage.rename(path)


def _packed_layer(config, index, path, identity, device):
    entry = _read_entry(path, identity)
    layer = _empty_layer(config, index)
    sites = _sites(layer)
    expected = {k for k in layer.state_dict() if k.rsplit(".", 1)[0] not in sites}
    if entry["index"] != index or [v["name"] for v in entry["selected"]] != list(sites):
        raise ValueError("unexpected projections in streamed block")
    tensors = load_file(path / "state.safetensors")
    if set(tensors) != expected:
        raise ValueError("dense block remainder mismatch")
    layer.load_state_dict(tensors, strict=False, assign=True)
    bank = VariantBank(path, identity)
    for spec in entry["selected"]:
        v = Variant(**spec)
        module = bank.load(v)
        if _sha256(path / v.key / "variant.json") != entry["metadata_hashes"][v.key]:
            raise ValueError("variant metadata changed after selection")
        original = sites[v.name]
        if (module.in_features, module.out_features) != (
            original.in_features,
            original.out_features,
        ):
            raise ValueError("packed layer dimensions changed")
        layer.set_submodule(v.name, module)
    return layer.to(device).eval(), entry


def _stage_key(identity, index):
    return fingerprint([identity, index])


def _vocab(model_dir, identity):
    path = model_dir / "vocab"
    entry = _read_entry(path, _stage_key(identity, "vocab"))
    return load_file(path / "state.safetensors"), entry


def _manifest(model_dir):
    manifest = json.loads((model_dir / "stream.json").read_bytes())
    checksum = manifest.pop("checksum")
    if manifest["format"] != _FORMAT or checksum != fingerprint(manifest):
        raise ValueError("invalid streamed model manifest")
    if manifest["files"] != _sidecars(model_dir):
        raise ValueError("stream config or tokenizer checksum mismatch")
    cfg = _config_text(model_dir)
    if set(manifest["entries"]) != {
        "vocab",
        *(_stage_name(i) for i in range(cfg.num_hidden_layers)),
    }:
        raise ValueError("missing or unexpected stage in manifest")
    for name, digest in manifest["entries"].items():
        if digest != _sha256(model_dir / name / "entry.json"):
            raise ValueError("streamed stage differs from locked export")
    return manifest, cfg, StreamConfig(**manifest["options"])


def _stage_name(index):
    return f"layer-{index:04d}"


def _embeddings(rows, device, dtype, dense=None, owner=None):
    if dense is not None:
        # Gather on CPU from mmap before moving only selected rows.
        return [F.embedding(row, dense).to(device=device, dtype=dtype) for row in rows]
    emb = TritEmbedding(owner.to(device))
    return [emb(row.to(device)) for row in rows]


def _scores(groups, hidden, norm_weight, cfg, device, *, dense=None, owner=None):
    """Exact token-weighted cross entropy over the entire vocabulary.

    Keep one row tile of the LM head and one tile of logits live. Splitting
    tensors before concatenation avoids predicting across document boundaries.
    """
    norm = qwen.Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight = nn.Parameter(norm_weight.to(device), requires_grad=False)
    x = torch.cat([norm(row[:, :-1].to(device))[0] for row in hidden])
    if owner is not None:
        x = owner.act_rotation.to(device).rotate_activation(x)
    lengths = {name: sum(r.numel() - 1 for r in rows) for name, rows in groups.items()}
    targets = torch.cat([r[0, 1:] for rows in groups.values() for r in rows]).to(device)
    total = torch.full((len(x),), -math.inf, device=device)
    wanted = torch.zeros_like(total)
    for start in range(0, cfg.vocab_size, _TILE_ROWS):
        if dense is not None:
            weight = dense[start : start + _TILE_ROWS].to(x)
        else:
            blocks = owner.blocks[start : start + _TILE_ROWS].to(device)
            symbols, scales = unpack_trits(blocks, cfg.hidden_size)
            weight = (
                symbols.float() * scales.float().repeat_interleave(128, 1)[:, : cfg.hidden_size]
            ).to(x.dtype)
        offsets = targets - start
        for j in range(0, len(x), 512):
            sl = slice(j, j + 512)
            logits = F.linear(x[sl], weight).float()
            total[sl] = torch.logaddexp(total[sl], torch.logsumexp(logits, -1))
            ids = offsets[sl]
            values = logits.gather(1, ids.clamp(0, len(weight) - 1)[:, None]).flatten()
            wanted[sl] = torch.where((ids >= 0) & (ids < len(weight)), values, wanted[sl])
    losses = (total - wanted).cpu().double()
    if not torch.isfinite(losses).all():
        raise ValueError("non-finite streaming token losses")
    return {
        name: {"tokens": len(row), "ppl": math.exp(row.mean().item()), "nll": row.sum().item()}
        for name, row in zip(lengths, losses.split(list(lengths.values())))
    }


@torch.no_grad()
def evaluate_stream(model_dir, groups, *, target_device="auto", dense_dtype=None):
    """Score a local dense source or a completed stream export with no dense model load."""
    path = Path(model_dir)
    device = _device(target_device)
    source = DenseSource(path) if dense_dtype is not None else None
    if source is None:
        manifest, cfg, opts = _manifest(path)
        identity = manifest["identity"]
        tensors, _ = _vocab(path, identity)
        dtype = getattr(torch, opts.dtype)
    else:
        if dense_dtype not in ("float16", "float32", "bfloat16"):
            raise ValueError("invalid reference dtype")
        cfg, dtype = source.config, getattr(torch, dense_dtype)
    groups = {k: _check_rows(v, cfg) for k, v in groups.items()}
    rows = [r for batch in groups.values() for r in batch]
    if not rows:
        raise ValueError("empty evaluation groups")
    if source is not None:
        hidden = _embeddings(rows, "cpu", dtype, dense=source.vocabulary())
    else:
        hidden = _embeddings(rows, "cpu", dtype, owner=_owner(tensors, "embedding", cfg, opts))
    rotary = qwen.Qwen3_5TextRotaryEmbedding(cfg).to(device)
    for i in range(cfg.num_hidden_layers):
        if source is not None:
            layer = source.layer(i, device, dtype)
        else:
            layer, _ = _packed_layer(cfg, i, path / _stage_name(i), _stage_key(identity, i), device)
        hidden = [_forward(layer, rotary, x.to(device)).cpu() for x in hidden]
        del layer
    if source is not None:
        return _scores(
            groups, hidden, source.norm(dtype), cfg, device, dense=source.vocabulary(head=True)
        )
    return _scores(
        groups, hidden, tensors["norm"], cfg, device, owner=_owner(tensors, "head", cfg, opts)
    )


@torch.no_grad()
def export_checkpoint(model_dir, output, *, tokenizer=None):
    """Optional standard RotQuant checkpoint using CPU-mapped packed weights only."""
    src = Path(model_dir)
    manifest, cfg, opts = _manifest(src)
    identity = manifest["identity"]
    with torch.device("meta"):
        model = qwen.Qwen3_5ForCausalLM(cfg).eval()
    tensors, _ = _vocab(src, identity)
    emb = _owner(tensors, "embedding", cfg, opts)
    head = emb if cfg.tie_word_embeddings else _owner(tensors, "head", cfg, opts)
    model.model.embed_tokens = TritEmbedding(emb)
    model.lm_head = TritHead(head)
    model.model.norm.weight = nn.Parameter(tensors["norm"], requires_grad=False)
    model.model.rotary_emb = qwen.Qwen3_5TextRotaryEmbedding(cfg)
    for i in range(cfg.num_hidden_layers):
        layer, _ = _packed_layer(cfg, i, src / _stage_name(i), _stage_key(identity, i), "cpu")
        model.model.layers[i] = layer
    return save_packed_checkpoint(
        model.eval(),
        output,
        tokenizer=tokenizer,
        model_loader="causal_lm",
        deployment_metadata={"stream_identity": identity, "text_only": True},
    )


def _sidecars(model_dir):
    return {
        p.name: _sha256(p) for p in model_dir.iterdir() if p.is_file() and p.name != "stream.json"
    }


def _initialise(source, out, groups, opts, device, resume, tokenizer, smoke):
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError("use a fresh output directory or --resume with the same inputs")
    env = {
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": str(device),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        env.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
    split_ids = {name: fingerprint([x.tolist() for x in rows]) for name, rows in groups.items()}
    binding = {
        "format": _FORMAT,
        "options": asdict(opts),
        "source": source.digest(),
        "splits": split_ids,
        "environment": env,
        "smoke": smoke,
    }
    identity = fingerprint(binding)
    model_dir = out / "model"
    if out.exists() and any(out.iterdir()):
        record = json.loads((out / "run.json").read_bytes())
        if record["files"] != _sidecars(model_dir):
            raise ValueError("stream config or tokenizer changed during resume")
        if fingerprint(record["binding"]) != identity:
            raise ValueError("cannot resume with a different source, sample, setup or runtime")
        if (model_dir / "stream.json").exists():
            prior, _, _ = _manifest(model_dir)
            if prior["identity"] != identity:
                raise ValueError("mismatched finished output")
    else:
        model_dir.mkdir(parents=True, exist_ok=True)
        source.config.save_pretrained(model_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(model_dir)
        _write(out / "run.json", {"binding": binding, "files": _sidecars(model_dir)})
    return identity


@torch.no_grad()
def stream_compress(
    source,
    output,
    groups,
    *,
    settings=None,
    resume=False,
    tokenizer=None,
    progress=lambda message: None,
    smoke=False,
):
    """Fit a local Qwen decoder and measure unpadded, held-out text after export.

    groups maps calibration, test and long_test to lists of integer tensors.
    Repeating with resume=True replays completed blocks without refitting them.
    """
    start = time.monotonic()
    opts = settings or StreamConfig()
    device = _device(opts.target_device)
    dtype = getattr(torch, opts.dtype)
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("selected CUDA device does not support BF16, use float16")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    source = DenseSource(source)
    cfg = source.config
    fixed, ranges, plan = _layout(cfg, opts)
    budget = plan["budget"]
    groups = {name: _check_rows(groups[name], cfg) for name in ("calibration", "test", "long_test")}
    digests = [
        hashlib.sha256(x.contiguous().numpy().tobytes()).digest()
        for batch in groups.values()
        for x in batch
    ]
    if len(digests) != len(set(digests)):
        raise ValueError("duplicate calibration or held-out token window")
    out = Path(output)
    model_dir = out / "model"
    progress("Binding source and evaluation windows")
    snapshot = source.snapshot()
    identity = _initialise(source, out, groups, opts, device, resume, tokenizer, smoke)
    path = model_dir / "vocab"
    if not path.exists():
        progress("Packing vocabulary in row tiles")
        _fit_vocab(source, path, _stage_key(identity, "vocab"), device, dtype, opts)
    tensors, entry = _vocab(model_dir, identity)
    if entry["tensor_bytes"] != fixed:
        raise ValueError("vocabulary planner mismatch")
    rows = _sample(groups["calibration"], opts.calibration_tokens)
    teacher = _embeddings(rows, device, dtype, dense=source.vocabulary())
    student = [
        x.to(device)
        for x in _embeddings(rows, "cpu", dtype, owner=_owner(tensors, "embedding", cfg, opts))
    ]
    del tensors
    rotary = qwen.Qwen3_5TextRotaryEmbedding(cfg).to(device)
    spent = fixed
    stats = []
    entries = {"vocab": _sha256(path / "entry.json")}
    for i in range(cfg.num_hidden_layers):
        cap = _next_cap(ranges[i:], budget - spent)
        stage = model_dir / _stage_name(i)
        reused = stage.exists()
        progress(f"{'Replaying' if reused else 'Fitting'} block {i + 1}/{cfg.num_hidden_layers}")
        stage_id = _stage_key(identity, i)
        layer = source.layer(i, device, dtype)
        teacher, activations = _teacher_step(layer, rotary, teacher, capture=not reused)
        if not reused:
            _fit_layer(layer, rotary, activations, student, teacher, stage, stage_id, i, cap, opts)
        del layer, activations
        packed, entry = _packed_layer(cfg, i, stage, stage_id, device)
        if entry["cap"] != cap or not ranges[i][0] <= entry["tensor_bytes"] <= cap:
            raise ValueError("layer spending differs from the locked budget")
        student = [_forward(packed, rotary, x) for x in student]
        del packed
        entries[stage.name] = _sha256(stage / "entry.json")
        spent += entry["tensor_bytes"]
        stats.append(
            {
                "index": i,
                "reused": reused,
                "tensor_bytes": entry["tensor_bytes"],
                "calibration_relative_mse": entry["relative_mse"],
                "probes": entry["probes"],
                "choices": {
                    v["name"]: ("ternary" if v["format"] == "ptq1_0" else v["bits"])
                    for v in entry["selected"]
                },
            }
        )
    del teacher, student
    if snapshot != source.snapshot():
        raise ValueError("source changed while fitting")
    manifest = {
        "format": _FORMAT,
        "identity": identity,
        "entries": entries,
        "options": asdict(opts),
        "tensor_bytes": spent,
        "files": _sidecars(model_dir),
    }
    lock = model_dir / "stream.json"
    complete = {**manifest, "checksum": fingerprint(manifest)}
    if not lock.exists():
        _write(lock, complete)
    elif fingerprint(json.loads(lock.read_bytes())) != fingerprint(complete):
        raise ValueError("model differs from prior export")
    held = {k: groups[k] for k in ("test", "long_test")}
    progress("Evaluating dense held-out text")
    baseline = evaluate_stream(source.root, held, target_device=str(device), dense_dtype=opts.dtype)
    if snapshot != source.snapshot():
        raise ValueError("source changed during reference evaluation")
    progress("Evaluating reloaded packed model")
    actual = evaluate_stream(model_dir, held, target_device=str(device))
    deltas = {k: actual[k]["ppl"] / baseline[k]["ppl"] - 1 for k in held}
    passes = all(
        below_limit(actual[k]["ppl"], baseline[k]["ppl"], opts.max_ppl_increase) for k in held
    )
    report = {
        "format": _FORMAT,
        "scope": "Text-only decoder. No vision or MTP.",
        "identity": identity,
        "smoke": smoke,
        "tensor_bytes": spent,
        "tensor_budget": opts.max_tensor_bytes,
        "artifact_bytes": sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()),
        "calibration_tokens": sum(x.numel() for x in rows),
        "blocks": stats,
        "baseline": baseline,
        "packed": actual,
        "ppl_increase": deltas,
        "passed_text_limit": passes and not smoke,
        "peak_cuda_allocated": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "seconds": time.monotonic() - start,
    }
    # Preserve the initial report on resume, including prior timings.
    receipt = out / "report.json"
    if receipt.exists():
        index = 1
        while (out / f"replay-{index}.json").exists():
            index += 1
        receipt = out / f"replay-{index}.json"
    _write(receipt, report)
    return report
