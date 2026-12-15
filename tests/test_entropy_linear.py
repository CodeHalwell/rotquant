"""Lossless entropy projection format, host decoder conformance and GPU replay."""

import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rotquant import entropy_cuda, entropy_pages
from rotquant.codebooks import ScalarCodebook
from rotquant.entropy_linear import EntropyLinear, dump_entropy, entropy_replay, load_entropy
from rotquant.linear import QuantLinear
from rotquant.pack import pack_indices
from rotquant.quantize import QuantizedWeight
from rotquant.rotate import ButterflyRotation, RandomizedHadamard
from rotquant.trits import TritLinear, pack_trits


def _case(kind, width=1152, rows=19, *, bias=True, bits=5, butterfly=False):
    rng = torch.Generator().manual_seed(123)
    groups = (width + 127) // 128
    rotation = (ButterflyRotation if butterfly else RandomizedHadamard)(width, 128, seed=107)
    offset = torch.randn(rows, generator=rng) * 0.01 if bias else None
    shape = (rows, groups)
    values = torch.randn((rows, width), generator=rng)
    scales = ((torch.rand(shape, generator=rng) + 0.1) / width**0.5).half()
    if kind == "ptq1_0":
        codes = values.round().clamp(-1, 1)
        return TritLinear(pack_trits(codes, scales), rotation, offset, dtype=torch.float32).eval()
    levels = 1 << bits
    indices = (values * (levels / 8) + levels / 2).floor().clamp(0, levels - 1).long()
    book = ScalarCodebook(torch.linspace(-3, 3, levels))
    params = {}
    if kind == "affine":
        count = (rows * groups + 6) // 7
        scales = torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)
        params = {
            "scale_quant_group_size": 7,
            "scale_bits_main": 8,
            "scale_offsets": torch.full((count,), 0.001, dtype=torch.float16),
            "scale_steps": torch.full((count,), 0.00003, dtype=torch.float16),
        }
    q = QuantizedWeight(pack_indices(indices, bits), scales, book, 128, rows, width, **params)
    return QuantLinear(q, rotation, offset, fallback_dtype=torch.float32).eval()


def _compact_case(bits):
    # Prefix lengths match the three observed Gaussian W4/W5 projections.
    # W6 extends the same pattern to eight bits, exercising the fallback.
    width, rows = 1024, 64
    layer = _case("affine", width, rows, bias=False, bits=bits)
    lengths = torch.tensor([bits - 1] * 3 + [bits] * 8 + [bits + 1] * 3 + [bits + 2] * 2)
    lengths = lengths.repeat_interleave(1 << (bits - 4))
    codes = torch.arange(1 << bits).repeat_interleave(1 << (8 - lengths))
    assert len(codes) == 256
    codes = codes.repeat(rows * width // 256)
    codes = codes[torch.randperm(codes.numel(), generator=torch.Generator().manual_seed(19))]
    layer.qweight.packed = pack_indices(codes.reshape(rows, width), bits)
    encoded = EntropyLinear.from_linear(layer)
    assert encoded.table.numel() == 256
    return encoded


@pytest.mark.parametrize("kind", ["ptq1_0", "fp16", "affine"])
@pytest.mark.parametrize("width", [131, 1152])
def test_serialised_layer_roundtrip_and_screening_cache(kind, width):
    ref = _case(kind, width)
    layer = EntropyLinear.from_linear(ref)
    spec, state = dump_entropy(layer)
    assert set(state) == set(layer.state_dict())
    assert layer.nbytes == sum(t.nbytes for t in state.values())
    loaded = load_entropy(json.loads(json.dumps(spec)), state)
    x = torch.randn(2, 3, width)
    assert torch.equal(loaded(x), ref(x))
    assert loaded.last_backend == "portable"
    restored = loaded.restore()
    assert torch.equal(restored(x), ref(x))
    if kind == "ptq1_0":
        assert torch.equal(ref.blocks, restored.blocks)
    else:
        assert torch.equal(ref.qweight.packed.data, restored.qweight.packed.data)
        assert torch.equal(ref.qweight.main_scales(), restored.qweight.main_scales())
    assert torch.equal(loaded.enable_fallback()(x), ref(x))
    assert loaded.last_backend == "screening" and loaded._fp_cache is not None
    loaded.to(dtype=torch.bfloat16)
    assert loaded._fp_cache is None
    assert set(state) == set(loaded.state_dict())
    for k, t in loaded.state_dict().items():
        assert t.dtype == state[k].dtype and torch.equal(t, state[k])
    assert loaded(x.bfloat16()).dtype == torch.bfloat16


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
def test_variable_width_crossing_word_boundaries(bits):
    ref = _case("affine", width=255, rows=13, bits=bits, bias=False)
    saved = EntropyLinear.from_linear(ref)
    assert torch.equal(saved.restore().qweight.packed.data, ref.qweight.packed.data)
    assert torch.equal(saved.dequantize(), ref.qweight.dequantize())


def test_learned_rotation_survives_entropy_storage():
    ref = _case("affine", width=256, rows=11, butterfly=True)
    ref.act_rotation.theta.data[0, 0, 1] += 0.05
    layer = load_entropy(*dump_entropy(EntropyLinear.from_linear(ref)))
    x = torch.ones(1, 256)
    assert torch.equal(layer(x), ref(x))


def test_zero_projection_one_symbol_tree_and_real_savings():
    ref = TritLinear.from_linear(nn.Linear(512, 128, bias=False).requires_grad_(False))
    ref.blocks.copy_(pack_trits(torch.zeros(128, 512), torch.zeros(128, 4, dtype=torch.float16)))
    layer = EntropyLinear.from_linear(ref)
    assert layer.nbytes < ref.blocks.nbytes
    assert torch.equal(layer.restore().blocks, ref.blocks)
    assert not torch.count_nonzero(layer(torch.randn(1, 512)))


@pytest.mark.parametrize(
    "broken", ["offset", "table", "padding", "bias", "truncated", "extra", "rotation"]
)
def test_loader_rejects_noncanonical_storage(broken):
    ref = _case("ptq1_0", width=128, rows=3)
    ref.blocks.copy_(pack_trits(torch.zeros(3, 128), torch.zeros(3, 1, dtype=torch.float16)))
    layer = EntropyLinear.from_linear(ref)
    spec, state = dump_entropy(layer)
    if broken == "offset":
        state["offsets"][3] = 0
    elif broken == "table":
        state["table"][0] = -1
    elif broken == "padding":
        state["payload"][-1] |= 1
    elif broken == "bias":
        state["bias"] = state["bias"][:-1]
    elif broken == "truncated":
        state["payload"] = state["payload"][:-1]
        state["offsets"][-1] -= 1
    elif broken == "extra":
        state["injected"] = torch.tensor(42)
    else:
        state["act_rotation.signs"][0] = 0
    with pytest.raises(ValueError):
        load_entropy(spec, state)


@pytest.mark.parametrize("mode", [0, 1, 3, 4])
def test_hierarchical_tree_and_page_boundaries(tmp_path, mode):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("host reader conformance needs a POSIX compiler")
    # Build the exact CUDA prefix lookup and PTQ1_0 lane map as host functions.
    host = tmp_path / "host.cpp"
    host.write_text(r"""
#include "entropy_cuda.cu"
template<unsigned W> int test_pairs(const uint16_t *table, int size) {
    for (unsigned x=0; x<4096;) {
        unsigned a=rq_entropy::main_leaf(table,size,x), n=a>>8;
        for (unsigned y=0; y<4096;) {
            unsigned b=rq_entropy::main_leaf(table,size,y), m=b>>8;
            unsigned stream=(x<<12)|(y<<(12-n));
            unsigned item=rq_entropy::pair_entry<W>(table,size,stream>>(24-W));
            if ((item&63)!=(a&255)) return 0;
            if (n+m<=W) {
                if ((item>>12)!=n+m || ((item>>6)&63)!=(b&255)) return 0;
            } else if ((item>>6)!=n) return 0;
            y+=1u<<(12-m);
        }
        x+=1u<<(12-n);
    }
    return 1;
}
extern "C" int check_pairs(const uint16_t *table, int size) {
    return test_pairs<12>(table,size) && test_pairs<13>(table,size);
}
extern "C" int check_trit_order() {
    unsigned lanes[26]={};
    for (int lane=0; lane<26; ++lane) {
        for (unsigned v=0; v<256; ++v) {
            lanes[lane]=v;
            unsigned tmp=v;
            for (int d=0; d<(lane < 24 ? 5 : 4); ++d) {
                tmp=(tmp & 255u)*3u;
                int c=rq_entropy::column(lane,d);
                if (rq_entropy::trit_at(lanes,c)!=(tmp>>8)) return 0;
            }
        }
    }
    return 1;
}
extern "C" void decode(const uint8_t *payload, const uint16_t *table, const uint16_t *offsets,
    int bytes, int entries, int page, int count, uint8_t *out) {
    unsigned start=rq_entropy::page_start(offsets,page);
#if MODE >= 3
    uint16_t local[6912+4096];
    for(int i=0;i<entries;i++) local[i]=table[i];
    for(int i=0;i<4096;i++) local[entries+i]=rq_entropy::pair_entry(table, entries, i);
    rq_entropy::PageReader<MODE> r{payload,local,bytes,entries,int64_t(start)*8};
    r.prime();
    for(int i=0;i<count;i+=2) {
        unsigned pair=r.pair();
        out[i]=pair&63;
        out[i+1]=(pair>>6)&63;
    }
#else
    rq_entropy::PageReader<MODE> r{payload,table,bytes,entries,int64_t(start)*8};
    r.prime();
    for (int i=0;i<count;i++) {
        int col=i%27;
        out[i]=r.symbol(col<24 ? 0 : (col<26 ? 1 : 2));
    }
#endif
}
""")
    lib = tmp_path / "host.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-DMODE={mode}",
            "-O2",
            "-fPIC",
            "-shared",
            "-I",
            str(Path(entropy_cuda.__file__).parent),
            str(host),
            "-o",
            str(lib),
        ],
        check=True,
    )
    runtime = ctypes.CDLL(str(lib))
    assert runtime.check_trit_order() == 1
    if mode == 0:
        runtime.check_pairs.argtypes = [ctypes.c_void_p, ctypes.c_int]
        for bits in (4, 5, 6):
            compact = _compact_case(bits)
            assert entropy_cuda._compact_eligible(compact)
            assert runtime.check_pairs(compact.table.data_ptr(), compact.table.numel()) == 1
            long = EntropyLinear.from_linear(_case("affine", 1024, 128, bits=bits))
            assert not entropy_cuda._compact_eligible(long)
            assert runtime.check_pairs(long.table.data_ptr(), long.table.numel()) == 1
    fn = runtime.decode
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = None
    rng = np.random.default_rng(0)
    trits = mode < 3
    src = rng.integers(0, 256 if trits else 64, (31, 19, 27 if trits else 128), dtype=np.uint8)
    src[:25] = 0
    if not trits:
        # Force short pairs and codes too long for a single pair lookup.
        src[25:30] %= 5
        src[-1, 0] = np.arange(128) % 64
    enc = entropy_pages.encode(src, trits)
    assert (enc["table"] < 0).any()  # exercises secondary lookups
    out = np.empty_like(src)
    stripe, pages, total = entropy_pages.geometry(31, 19, trits)
    for i in range(total):
        start = (i % pages) * stripe
        words = out[i // pages, start : start + stripe]
        fn(
            enc["payload"].data_ptr(),
            enc["table"].data_ptr(),
            enc["offsets"].data_ptr(),
            enc["payload"].numel(),
            enc["table"].numel(),
            i,
            words.size,
            words.ctypes.data,
        )
    assert np.array_equal(out, src)


def test_decoder_override_is_scoped():
    original = entropy_cuda._VARIANT.get()
    with entropy_cuda.variant("words_col"):
        with (
            pytest.raises(ValueError, match="unknown entropy kernel"),
            entropy_cuda.variant("not_a_decoder"),
        ):
            pytest.fail("accepted invalid decoder")
        assert entropy_cuda._VARIANT.get() == entropy_cuda.VARIANTS["words_col"]
        with entropy_cuda.variant("baseline"):
            assert entropy_cuda._VARIANT.get() == 0
        assert entropy_cuda._VARIANT.get() == entropy_cuda.VARIANTS["words_col"]
    assert entropy_cuda._VARIANT.get() == original


def test_graph_precomputed_pairs_are_optional_and_scoped():
    layer = _compact_case(4)
    decoder = entropy_cuda.COMPACT["pair64x2"]
    with entropy_cuda.graph_capture() as disabled:
        assert entropy_cuda._prepared_pairs(layer, decoder, None, True) is None
        assert entropy_cuda.pair_table_bytes(disabled) == 0
        with entropy_cuda.graph_capture(precompute_pairs=True) as tables:
            with pytest.raises(RuntimeError, match="eager warm-up"):
                entropy_cuda._prepared_pairs(layer, decoder, None, True)
            assert entropy_cuda._GRAPH_PAIRS.get() is tables
            tables["test"] = torch.empty(4096, dtype=torch.int16)
        assert entropy_cuda._GRAPH_PAIRS.get() is None
        assert entropy_cuda.pair_table_bytes(tables) == 8192


def test_graph_capture_requires_matching_warmup(monkeypatch):
    from contextlib import nullcontext

    layer = _compact_case(5)
    token = torch.ones(1, layer.in_features, dtype=torch.float16)
    monkeypatch.setattr(torch.cuda, "device", lambda value: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(entropy_cuda, "_compile", lambda *_: pytest.fail("compiled during capture"))
    with pytest.raises(RuntimeError, match="eager execution"):
        entropy_cuda.project(layer, token, True)
    with entropy_cuda.graph_capture():
        with pytest.raises(RuntimeError, match="eager execution"):
            entropy_cuda.project(layer, token, False)
        with pytest.raises(RuntimeError, match="warm-up"):
            entropy_cuda.project(layer, token, True)
        key = entropy_cuda._graph_key(layer, token, 3)
        assert key != entropy_cuda._graph_key(layer, token.float(), 3)
        assert key != entropy_cuda._graph_key(layer, token, 4)
        layer.payload = layer.payload.clone()
        assert key != entropy_cuda._graph_key(layer, token, 3)
    assert entropy_cuda._GRAPH_WARMUPS.get() is None


@pytest.mark.parametrize(
    "rows,width,bits,expected",
    [(9216, 2560, 4, "ahead64"), (2560, 4096, 5, "packed256"), (2560, 9216, 5, "ahead64")],
)
def test_t4_dispatch_keeps_fallbacks_and_exact_replay(rows, width, bits, expected):
    from types import SimpleNamespace

    layer = SimpleNamespace(
        kind="scalar",
        out_features=rows,
        in_features=width,
        bits=bits,
        payload=torch.zeros(4, dtype=torch.uint8),
        table=torch.empty(256, dtype=torch.int16),
    )
    select = entropy_cuda._tuned_variant
    assert entropy_cuda._previous_variant(layer, torch.float16, (7, 5), True) == expected
    fast = "mask256x2" if width == 4096 else "pair64x2"
    assert select(layer, torch.float16, (7, 5), True) == fast
    layer.table = torch.empty(288, dtype=torch.int16)
    fast = "long13_256x2" if width == 4096 else "long13_128x2"
    assert select(layer, torch.float16, (7, 5), True) == fast
    assert select(layer, torch.float16, (7, 5), False) == "warp64"
    assert select(layer, torch.float16, (8, 0), True) == "baseline"
    assert select(layer, torch.float32, (7, 5), False) == "baseline"
    layer.kind, layer.bits = "ptq1_0", 2
    assert select(layer, torch.float16, (7, 5), False) == "warp64"
    trit = "baseline" if width == 4096 else "words_col"
    assert select(layer, torch.float16, (7, 5), True) == trit
    layer.kind, layer.bits = "scalar", 7
    assert select(layer, torch.float16, (7, 5), True) == "baseline"
    layer.bits, layer.out_features = bits, rows - 1
    assert select(layer, torch.float16, (7, 5), False) == "baseline"


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or not sys.platform.startswith("linux")
    or torch.cuda.get_device_capability() < (7, 5)
    or entropy_cuda._nvcc() is None,
    reason="requires Linux CUDA SM75 and nvcc",
)


@requires_cuda
@pytest.mark.parametrize("wide", [False, True])
@torch.inference_mode()
def test_cuda_prepared_pairs_graph_replays_changed_input(wide):
    if wide:
        layer = EntropyLinear.from_linear(_case("affine", 1024, 128, bias=False))
        assert layer.table.numel() > 256
    else:
        layer = _compact_case(4)
    layer.cuda()
    x = torch.randn(1, layer.in_features, device="cuda", dtype=torch.float16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    mode = "long13_128x2" if wide else "pair64x2"
    with torch.cuda.stream(stream), entropy_cuda.variant(mode):
        baseline = layer(x)
        with entropy_cuda.graph_capture(precompute_pairs=True) as tables:
            for _ in range(2):
                assert torch.equal(layer(x).view(torch.uint8), baseline.view(torch.uint8))
            assert len(tables) == 1
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = layer(x)
        assert entropy_cuda.pair_table_bytes(tables) == (16384 if wide else 8192)
        x.normal_()
        graph.replay()
        assert torch.equal(out.view(torch.uint8), layer(x).view(torch.uint8))
    stream.synchronize()


@requires_cuda
@pytest.mark.parametrize("bits", [4, 5, 6])
@torch.inference_mode()
def test_cuda_compact_graph_replays_changed_input(bits):
    layer = _compact_case(bits).cuda()
    x = torch.randn(1, layer.in_features, device="cuda", dtype=torch.float16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with entropy_cuda.variant("previous"):
            ref = layer(x)
        for name in entropy_cuda.COMPACT:
            with entropy_cuda.variant(name):
                assert torch.equal(layer(x).view(torch.uint8), ref.view(torch.uint8)), name
        with entropy_cuda.graph_capture():
            layer(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = layer(x)
            for _ in range(2):
                x.normal_()
                graph.replay()
                with entropy_cuda.variant("previous"):
                    assert torch.equal(out.view(torch.uint8), layer(x).view(torch.uint8))
    stream.synchronize()


@requires_cuda
@pytest.mark.parametrize("kind", ["ptq1_0", "fp16", "affine"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("width", [1024, 1155])
@torch.inference_mode()
def test_cuda_replay_and_fused_decode(kind, dtype, width):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        rows = 128 if width % 128 == 0 else 129
        ref = _case(kind, width, rows).to(device="cuda", dtype=dtype)
        layer = EntropyLinear.from_linear(ref)
        x = torch.randn(2, 3, width * 2, device="cuda", dtype=dtype)[..., ::2]
        expected = ref(x)
        assert torch.equal(layer(x), expected)
        assert layer.last_backend == "cuda_replay"
        token = x[:1, :1, :]
        oracle = ref(token)
        with entropy_replay():
            assert torch.equal(layer(token), oracle)
            assert layer.last_backend == "cuda_replay"
        with entropy_cuda.variant("baseline"):
            actual = layer(token)
        assert layer.last_backend == "cuda_fused" and layer._fp_cache is None
        atol = 0.002 if dtype == torch.float16 else 1e-5
        torch.testing.assert_close(actual, oracle, atol=atol, rtol=0.001)
        for name in entropy_cuda.VARIANTS:
            with entropy_cuda.variant(name):
                assert torch.equal(layer(x), expected), name
                assert layer.last_backend == "cuda_replay"
                assert torch.equal(layer(token), actual), name
                assert layer.last_backend == "cuda_fused"
    stream.synchronize()


def test_short_final_stream_reports_truncation_not_out_of_range():
    # 128 symbols of equal frequency -> exactly 128 7-bit codes. Removing
    # seven bytes ends at an exact symbol boundary before the final code.
    src = np.arange(128, dtype=np.uint8).reshape(1, 1, 128)
    encoded = entropy_pages.encode(src, False)
    data = encoded["payload"][:-7].numpy()
    with pytest.raises(ValueError, match="truncated"):
        entropy_pages.decode(
            data,
            entropy_pages._pack_offsets(np.array([0, len(data)])),
            encoded["table"].numpy(),
            1,
            1,
            False,
        )


@pytest.mark.parametrize("pages", [1, 63, 64, 65, 128, 129, 769])
def test_compact_offset_endpoints(pages):
    # The worst possible scalar page is 512 twelve-bit codes.
    offsets = np.arange(pages + 1, dtype=np.int64) * 768
    stored = entropy_pages._pack_offsets(offsets)
    assert stored.nbytes == 2 * (pages + 1) + 4 * (pages // 64 + 1)
    assert np.array_equal(entropy_pages._unpack_offsets(stored, pages), offsets)
    stored[2] = 1
    with pytest.raises(ValueError, match="superblock"):
        entropy_pages._unpack_offsets(stored, pages)


def test_reject_overflow_and_malformed_base():
    with pytest.raises(ValueError, match="overflow"):
        entropy_pages._pack_offsets(np.array([0, 65536], dtype=np.int64))
    fixed = _case("affine", width=1024, rows=128)
    coded = EntropyLinear.from_linear(fixed)
    spec, state = dump_entropy(coded)
    assert coded.page_count == 256 and spec["version"] == 2
    assert state["offsets"].nbytes < 4 * (coded.page_count + 1)
    state["offsets"][67] = -1
    with pytest.raises(ValueError, match="superblock"):
        load_entropy(spec, state)


def test_entropy_benchmark_source_and_storage_controls(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    from scripts.benchmark_entropy import _check_exact, _projection

    path = tmp_path / "source.safetensors"
    gate = "model.language_model.layers.0.mlp.gate_proj.weight"
    tensor = torch.randn(64, 128, dtype=torch.bfloat16)
    safetensors.save_file(
        {
            gate: tensor,
            "model.visual.layers.0.mlp.gate_proj.weight": tensor.clone(),
            "mtp.layers.0.mlp.gate_proj.weight": tensor.clone(),
        },
        path,
    )
    layer, identity = _projection(path, None)
    assert identity["tensor"] == gate
    assert layer.weight.dtype == tensor.dtype and torch.equal(layer.weight, tensor)
    fixed = _case("affine")
    coded = EntropyLinear.from_linear(fixed)
    assert _check_exact(fixed, coded) > 0
    coded.centroids[0] -= 1
    with pytest.raises(RuntimeError, match="lossless"):
        _check_exact(fixed, coded)
    fixed = _case("fp16")
    fixed.qweight.scales[0, 0] = 0.0
    coded = EntropyLinear.from_linear(fixed)
    assert _check_exact(fixed, coded) > 0
    coded.scales[0, 0] = -0.0
    with pytest.raises(RuntimeError, match="lossless"):
        _check_exact(fixed, coded)


def test_sweep_keeps_failed_parity_and_interleaved_rounds(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from scripts import bench_entropy_sweep as sweep

    class Decoder:
        kind, last_backend, in_features, out_features = "scalar", "cuda_fused", 4, 4

        def __call__(self, x):
            return -x if entropy_cuda._VARIANT.get() == entropy_cuda.VARIANTS["words_col"] else x

    def measure(fn, warmup, repeats):
        fn()
        return {"median_ms": 2.0}

    monkeypatch.setattr(sweep, "_native_context", lambda fixed: nullcontext())
    monkeypatch.setattr(sweep, "_measure", measure)
    monkeypatch.setattr(sweep, "_clock_mhz", lambda x: 1500)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    args = SimpleNamespace(
        seed=0, variants=["words_col"], warmup=1, repeats=1, prime_ms=0, rounds=3
    )
    data = sweep._timings(nn.Identity(), Decoder(), torch.zeros(1, 1, 4), args)["backends"]
    assert data["baseline"]["passed"] and data["fixed_native"]["passed"]
    assert data["words_col"]["parity"]["passed"]
    assert not data["words_col"]["passed"]  # +0 and -0 are numerically equal but differ in bits.
    for i in range(args.rounds):
        assert sorted(d["rounds"][i]["order"] for d in data.values()) == [0, 1, 2]


def test_sweep_reads_pinned_scalar_prior_and_shared_signs(tmp_path):
    tf = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from rotquant.auto_bank import VariantBank
    from rotquant.checkpoint import save_packed_checkpoint
    from rotquant.vocabulary import VocabularyConfig, install_packed_vocabulary, quantize_vocabulary
    from scripts.bench_entropy_sweep import _prior_layers

    cfg = tf.LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = tf.AutoModelForCausalLM.from_config(cfg, dtype=torch.float16).eval()
    bank = VariantBank(tmp_path / "bank", "sweep-prior")
    names = ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"]
    for bits, name in enumerate(names, start=4):
        layer = model.get_submodule(name)
        (record,) = bank.fit(
            name, layer, (bits,), seed=42, group_size=128, activations=torch.randn(8, 128)
        )
        model.set_submodule(name, bank.load(record))
    model.get_submodule(names[1]).act_rotation = model.get_submodule(names[0]).act_rotation
    owner = quantize_vocabulary(model.get_input_embeddings().weight, VocabularyConfig(bits=6))
    install_packed_vocabulary(model, owner)
    path = tmp_path / "prior"
    digest = save_packed_checkpoint(model, path, model_loader="causal_lm")["manifest_sha256"]
    results = list(_prior_layers(path, digest, [names[0] + ".weight", names[1]]))
    assert results[0][1]["rotation_key"] == results[1][1]["rotation_key"]
    for bits, (loaded, info) in enumerate(results, start=4):
        expected = model.get_submodule(info["tensor"])
        assert info["bits"] == bits
        assert torch.equal(loaded.qweight.packed.data, expected.qweight.packed.data)
        assert torch.equal(loaded.act_rotation.signs, expected.act_rotation.signs)
    with pytest.raises(ValueError, match="manifest"):
        list(_prior_layers(path, "0" * 64, names))


@pytest.mark.parametrize("width", [131, 128])
def test_entropy_checkpoint_aliases_including_empty_butterfly(tmp_path, width):
    st = pytest.importorskip("safetensors.torch")
    from rotquant.entropy_checkpoint import describe_entropy, restore_entropy

    layer = EntropyLinear.from_linear(_case("affine", width, rows=11, butterfly=True))
    src = nn.Sequential(layer, layer)
    dest = nn.Sequential(nn.Linear(width, 11), nn.Linear(width, 11))
    records = describe_entropy(src)
    path = tmp_path / "aliased.safetensors"
    st.save_model(src, str(path))
    with st.safe_open(str(path), framework="pt") as state:
        restore_entropy(dest, records, state)
    assert dest[0] is dest[1]
    assert torch.equal(dest[0].act_rotation.theta, layer.act_rotation.theta)
    assert torch.equal(dest[0].restore().qweight.packed.data, layer.restore().qweight.packed.data)
