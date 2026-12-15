"""Optional SM75+ packed scalar projection, called after scalar_cuda's eligibility checks."""

from importlib.util import find_spec

import torch


def is_available(device) -> bool:
    """Do not import the optional compiler on CPU or on pre-Turing devices."""
    device = torch.device(device)
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) >= (7, 5)
        and find_spec("triton") is not None
    )


def project(x, qweight, rotation, bias, *, dense_equivalent=False):
    """Run a GEMV per decode token or tile FP16 prefills over tokens and outputs."""
    from ._triton_kernels import scalar_kernel

    width, rows = qweight.in_features, qweight.out_features
    tokens = x.numel() // width
    result = x.new_empty((*x.shape[:-1], rows))
    if result.numel() == 0:
        return result
    # The decode variant reduces along 128 columns. Larger batches use
    # Tensor Cores with FP32 accumulation and two-dimensional masking.
    tile_m = 16 if tokens >= 16 and x.dtype == torch.float16 else 1
    tile_n = 16 if tile_m > 1 else 8
    programs = (tokens + tile_m - 1) // tile_m
    grid = ((rows + tile_n - 1) // tile_n, min(programs, 65535), (programs + 65534) // 65535)
    with torch.cuda.device_of(x):
        if x.is_cuda:
            stream = torch.cuda.current_stream(x.device)
            for t in (
                x,
                qweight.packed.data,
                qweight.codebook.centroids,
                qweight.scales,
                qweight.scale_offsets,
                qweight.scale_steps,
                rotation.signs,
                bias,
            ):
                if t is not None:
                    t.record_stream(stream)
        scalar_kernel[grid](
            x,
            qweight.packed.data,
            qweight.codebook.centroids,
            qweight.scales,
            qweight.scale_offsets,
            qweight.scale_steps,
            rotation.signs,
            bias,
            result,
            tokens,
            rows,
            width,
            qweight.packed.bits,
            qweight.scale_quant_group_size,
            qweight.scale_bits_main == 8,
            dense_equivalent,
            x.dtype == torch.float16,
            tile_m,
            tile_n,
            num_warps=4,
        )
    return result
