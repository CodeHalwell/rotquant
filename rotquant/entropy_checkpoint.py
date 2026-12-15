"""Version 5 stores addressable entropy streams once in the ordinary model state."""

from collections import defaultdict

from torch import nn

from ._internal import get_parent


def describe_entropy(model):
    from .entropy_linear import EntropyLinear, dump_entropy

    paths = defaultdict(list)
    for path, layer in model.named_modules(remove_duplicate=False):
        if isinstance(layer, EntropyLinear):
            paths[layer].append(path)
    if not paths:
        return []
    records = []
    # save_model removes aliases by storage. Reject shared buffers across
    # distinct owners before writing a generation the loader cannot recover.
    storage = {}
    for path, t in model.state_dict().items():
        if t.numel():
            storage.setdefault((t.device, t.untyped_storage().data_ptr()), []).append(path)
    for layer, names in paths.items():
        spec, tensors = dump_entropy(layer)
        for key, t in tensors.items():
            if t.numel():
                owners = storage[t.device, t.untyped_storage().data_ptr()]
                if set(owners) != {f"{n}.{key}" for n in names}:
                    raise ValueError(f"shared entropy tensor across projections: {owners}")
        records.append(
            {
                "name": names[0],
                "aliases": names[1:],
                "in_features": layer.in_features,
                "out_features": layer.out_features,
                "has_bias": layer.bias is not None,
                "layout": spec,
                "tensors": sorted(tensors),
            }
        )
    return records


def restore_entropy(model, records, state):
    from .entropy_linear import load_entropy

    keys = set(state.keys())
    for record in records:
        names = [record["name"], *record["aliases"]]
        tensors = {}
        for key in record["tensors"]:
            matches = [f"{n}.{key}" for n in names if f"{n}.{key}" in keys]
            if not matches:
                raise ValueError(f"missing or duplicate entropy tensor {names[0]}.{key}")
            tensors[key] = state.get_tensor(matches[0])
            if len(matches) > 1:
                # safetensors keeps every alias of a zero-element tensor, e.g.
                # a width-one butterfly has no angles and no storage to deduplicate.
                first = tensors[key]
                if (
                    first.numel()
                    or len(matches) != len(names)
                    or any(
                        t.shape != first.shape or t.dtype != first.dtype
                        for t in (state.get_tensor(path) for path in matches[1:])
                    )
                ):
                    raise ValueError(f"duplicate entropy tensor {names[0]}.{key}")
        layer = load_entropy(record["layout"], tensors)
        shape = (record["in_features"], record["out_features"], record["has_bias"])
        if (layer.in_features, layer.out_features, layer.bias is not None) != shape:
            raise ValueError("entropy layout disagrees with manifest")
        for name in names:
            parent, attr = get_parent(model, name)
            old = getattr(parent, attr)
            if old is layer:
                continue
            if (
                type(old) is not nn.Linear
                or (old.in_features, old.out_features, old.bias is not None) != shape
            ):
                raise ValueError(f"entropy projection mismatch for {name}")
            setattr(parent, attr, layer)
