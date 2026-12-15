"""Runtime dispatch, prompt-only expert selection and joint recurrent parity."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch

from scripts import qwen4_speed_decode as decode


def test_kernel_gate_requires_all_captures_and_no_misses():
    d = {"graphs": {"linear": 30}, "conv": None, "delta": None}
    assert decode._dispatch_ok(d)
    for name in ("conv", "delta"):
        d[name] = {"fused": 60, "fallback": 0, "inplace": 60}
        assert decode._dispatch_ok(d)
        d[name]["fallback"] = 1
        assert not decode._dispatch_ok(d)
        d[name].update(fused=59, fallback=0)
        assert not decode._dispatch_ok(d)
        d[name]["fused"] = 60
    d["delta"]["inplace"] -= 1
    assert not decode._dispatch_ok(d)


def test_timing_does_not_mix_embedding_placements():
    decode._validate_modes(["baseline", "conv", "both", "hot_full", "hot"])
    with pytest.raises(ValueError, match="before host"):
        decode._validate_modes(["baseline", "hot", "both"])


def test_alternate_speed_checkpoint_requires_actual_size_and_correction(tmp_path, monkeypatch):
    args = NS(manifest_sha256="e" * 64, artifact_bytes=None, model=tmp_path)
    with pytest.raises(ValueError, match="15 GB"):
        decode._load(args)
    args.artifact_bytes = 123
    with pytest.raises(ValueError, match="sealed"):
        decode._load(args)
    (tmp_path / "part").write_bytes(bytes(123))
    placement = {"route_residual": False}
    monkeypatch.setattr(decode.holdout, "_custom_load", lambda a, pin: (a.model, pin, placement))
    with pytest.raises(ValueError, match="correction"):
        decode._load(args)
    placement["route_residual"] = True
    assert decode._load(args) == (tmp_path, "e" * 64, placement)


def test_hit_report_checks_actual_slot_count():
    stage = NS(traffic=lambda: [12, 20, 256, 512])
    mlp = NS(branch=NS(experts=NS(target=NS(stage=stage))))
    model = NS(text=NS(layers=[None, NS(mlp=mlp), NS(mlp=mlp)]))
    report = decode._traffic(model, 1, 4)
    assert report["hit_fraction"] == 0.625 and report["host_bytes_avoided"] == 1024
    with pytest.raises(RuntimeError, match="traffic"):
        decode._traffic(model, 1, 5)


def test_combined_scope_tears_down_graphs_before_unpinning(monkeypatch):
    calls = []

    def factory(name):
        @contextmanager
        def scope(*a, **kw):
            calls.append((name, kw))
            try:
                yield {}
            finally:
                calls.append((name, None))

        return scope

    monkeypatch.setattr(decode.conv, "accelerated", factory("conv"))
    monkeypatch.setattr(decode.delta, "accelerated", factory("delta"))
    monkeypatch.setattr(decode.embedding, "hosted", factory("host"))
    monkeypatch.setattr(decode.sweep, "accelerated", factory("graph"))
    with pytest.raises(RuntimeError), decode.accelerated(None, 27, "hot_tile4", cache_mib=60):
        raise RuntimeError
    assert [v for v, _ in calls] == [
        "host",
        "conv",
        "delta",
        "graph",
        "graph",
        "delta",
        "conv",
        "host",
    ]
    assert calls[2][1] == {"inplace": True, "tile": 4}
    assert calls[3][1]["cache_bytes"] == 60 * 2**20


def test_all_resident_expert_banks_skip_staging(monkeypatch):
    @contextmanager
    def graph(model, resident, mode, *, cache_bytes, recent):
        assert (resident, mode, cache_bytes, recent) == (40, "combined", 0, 0)
        yield {"staging": None}

    monkeypatch.setattr(decode.sweep, "accelerated", graph)
    with decode.accelerated(None, 40, "baseline") as stats:
        assert stats["staging"] is None
    with pytest.raises(ValueError, match="offloaded"), decode._kernels(None, 40, "hot", 72):
        pass


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or decode.conv.triton is None
    or not decode.delta._nvcc(),
    reason="NVIDIA CUDA, nvcc and Triton required",
)
@torch.inference_mode()
@pytest.mark.parametrize("joint_width", [None, 8, 16])
def test_real_gated_delta_layer_after_multitoken_prefill(joint_width):
    import copy
    from contextlib import ExitStack

    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

    cfg = qwen.Qwen4MoeTextConfig(
        hidden_size=2048,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        linear_key_head_dim=128,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        output_gate_type="sigmoid",
        ple_layer_ids=[],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        layer = qwen.Qwen4MoeTextGatedDeltaNet(cfg, 0).eval().to(device="cuda", dtype=torch.float16)
        rows = torch.randn(1, 21, 2048).half().cuda()
    original = DynamicCache(config=cfg)
    layer(rows[:, :17], cache=original)
    modified = copy.deepcopy(original)
    for x in rows[:, 17:].split(1, dim=1):
        expected = layer(x, cache=original)
        with ExitStack() as stack:
            if joint_width is None:
                c = stack.enter_context(decode.conv.accelerated())
                d = stack.enter_context(decode.delta.accelerated("full", inplace=True))
            else:
                c = d = stack.enter_context(decode.joint.accelerated(joint_width))
            actual = layer(x, cache=modified)
        assert c["fused"] == d["fused"] == 1 and c["fallback"] == d["fallback"] == 0
        assert d["inplace"] == 1
        assert torch.equal(
            original.layers[0].cumulative_length_linear, modified.layers[0].cumulative_length_linear
        )
        for key in ("conv_states", "recurrent_states"):
            a = getattr(original.layers[0], key)[0]
            b = getattr(modified.layers[0], key)[0]
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), key
        assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda or not decode.delta._nvcc(),
    reason="NVIDIA CUDA and nvcc required",
)
@torch.inference_mode()
def test_direct_state_graph_switches_requests_without_stale_storage():
    from scripts import qwen4_speed_blocks as blocks

    def sample(*shape):
        return torch.randn(*shape, device="cuda")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), decode.joint.accelerated(direct=True):
        x = sample(1, 8192, 1).half()
        w = sample(8192, 4).half()
        g = -sample(1, 1, 32).abs()
        beta = sample(1, 1, 32).sigmoid().half()

        def buffers():
            return (
                sample(1, 8192, 4).half(),
                sample(1, 32, 128, 128),
                torch.zeros((), device="cuda"),
            )

        def step(buf):
            h, state, n = buf
            n.add_(1)
            return decode.joint._launch(x, w, h, g, beta, state, 16)

        scratch = buffers()
        step(scratch)
        graph = torch.cuda.CUDAGraph()
        with decode.joint.bind(scratch) as live, torch.cuda.graph(graph, stream=stream):
            out = step(scratch)
        captured = blocks._Captured(graph, stream, (), (out,), scratch, live)
        requests = [buffers(), buffers()]
        refs = [tuple(t.clone() for t in req) for req in requests]
        for i in (0, 0, 1, 0, 1, 1):
            x.normal_()
            expected = step(refs[i])
            (actual,) = captured.run((), requests[i])
            assert torch.equal(expected, actual)
            for j in (0, 1):
                for a, b in zip(refs[j], requests[j], strict=True):
                    assert torch.equal(a, b)
        with pytest.raises(ValueError, match="Invalid request"):
            live.select(scratch[1].transpose(-1, -2))
