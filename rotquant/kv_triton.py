"""Optional SM75+ paged packed attention. The CUDA dispatcher owns the page table."""

import torch

from .scalar_triton import is_available

__all__ = ["attend", "is_available"]


def attend(q, table, scale, group_size, page_size, mask):
    """Attend in the rotated basis using parallel per-page softmax summaries."""
    from ._triton_kernels import kv_combine_kernel, kv_page_kernel

    batch, heads, groups, dim = q.shape
    rows = batch * heads * groups
    pages = table.shape[0]
    if pages == 0:
        return torch.zeros_like(q)
    # FP32 numerators plus two scalar softmax statistics per page and query.
    work = q.new_empty((rows, pages, dim))
    stats = q.new_empty((2, rows, pages))
    out = torch.empty_like(q)
    with torch.cuda.device_of(q):
        kv_page_kernel[(pages, rows)](
            q,
            table,
            mask,
            work,
            stats,
            scale,
            mask.shape[-1] if mask is not None else 0,
            pages,
            rows,
            batch * heads,
            groups,
            dim,
            group_size,
            16,
            num_warps=4,
        )
        kv_combine_kernel[(rows, dim // 32)](
            work,
            stats,
            out,
            pages,
            rows,
            dim,
            64,
            num_warps=2,
        )
    return out
