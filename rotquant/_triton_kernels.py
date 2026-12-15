"""Triton kernels for scalar projection and rotated KV. Imported only for Triton dispatch."""

import triton
import triton.language as tl


@triton.jit
def _fwht128(x, ROWS: tl.constexpr):
    # Each stage puts sums in the first half and differences in the second.
    # Seven adjacent-pair stages restore natural column order.
    for _ in tl.static_range(7):
        a, b = tl.split(tl.reshape(x, (ROWS, 64, 2)))
        mixed = tl.permute(tl.join(a + b, a - b), (0, 2, 1))
        x = tl.reshape(mixed, (ROWS, 128))
    return x * 0.08838834764831845


@triton.jit
def _decode(words, bit, bits, live):
    # The second read is masked on non-crossing codes, including the last
    # code of a row. Never shift by 32, even on a masked lane.
    index = bit // 32
    shift = bit % 32
    lo = tl.load(words + index, live, other=0).to(tl.uint32)
    hi = tl.load(words + index + 1, live & (shift + bits > 32), other=0).to(tl.uint32)
    code = (lo >> shift.to(tl.uint32)) | (hi << ((32 - shift) % 32).to(tl.uint32))
    return code.to(tl.int32) & ((1 << bits) - 1)


@triton.jit
def scalar_kernel(
    X,
    Words,
    Book,
    Scales,
    Offsets,
    Steps,
    Signs,
    Bias,
    Y,
    tokens,
    rows,
    WIDTH: tl.constexpr,
    BITS: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    AFFINE: tl.constexpr,
    DENSE_EQ: tl.constexpr,
    HALF: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    token_tile = tl.program_id(1) + tl.program_id(2) * 65535
    if token_tile * M >= tokens:
        return
    m = token_tile * M + tl.arange(0, M)
    n = tl.program_id(0) * N + tl.arange(0, N)
    cols = tl.arange(0, 128)
    if M == 1:
        partial = tl.full((N, 128), 0.0, tl.float32)
    else:
        accum = tl.full((M, N), 0.0, tl.float32)
    for g in range(WIDTH // 128):
        x = tl.load(
            X + m[:, None].to(tl.int64) * WIDTH + g * 128 + cols[None, :],
            m[:, None] < tokens,
            other=0,
        ).to(tl.float32)
        signs = tl.load(Signs + g * 128 + cols).to(tl.float32)
        ids = n.to(tl.int64) * (WIDTH // 128) + g
        scale = tl.load(Scales + ids, n < rows, other=0).to(tl.float32)
        if AFFINE:
            offset = tl.load(Offsets + ids // SCALE_BLOCK, n < rows, other=0).to(tl.float32)
            step = tl.load(Steps + ids // SCALE_BLOCK, n < rows, other=0).to(tl.float32)
            scale = offset + scale * step
        # Compute word addresses first. A vocabulary's total bit count can
        # exceed INT_MAX even when every word offset fits in 32 bits.
        words = Words + ids[:, None] * (4 * BITS)
        code = _decode(words, cols[None, :] * BITS, BITS, n[:, None] < rows)
        w = tl.load(Book + code).to(tl.float32) * scale[:, None]
        if DENSE_EQ:
            w = _fwht128(w, N) * signs[None, :]
        else:
            x = _fwht128(x * signs[None, :], M)
        if HALF:
            x = x.to(tl.float16)
            w = w.to(tl.float16)
        if M == 1:
            partial += x.to(tl.float32) * w.to(tl.float32)
        else:
            accum = tl.dot(x, tl.trans(w), accum)
    if M == 1:
        accum = tl.sum(partial, axis=1)[None, :]
    if Bias is not None:
        accum += tl.load(Bias + n, n < rows, other=0)[None, :].to(tl.float32)
    tl.store(
        Y + m[:, None].to(tl.int64) * rows + n[None, :],
        accum,
        (m[:, None] < tokens) & (n[None, :] < rows),
    )


@triton.jit
def _kv_load(data, scales, book, bits, row, cols, live, DIM: tl.constexpr, GROUP: tl.constexpr):
    if bits == 0:
        exact = data.to(tl.pointer_type(tl.float32))
        value = tl.load(exact + row[:, None] * DIM + cols[None, :], live[:, None], other=0.0)
    else:
        words = data.to(tl.pointer_type(tl.int32))
        offsets = row[:, None] * DIM + cols[None, :]
        code = _decode(words, offsets * bits, bits, live[:, None])
        scale = tl.load(
            scales.to(tl.pointer_type(tl.float16)) + offsets // GROUP, live[:, None], other=0.0
        )
        value = tl.load(book.to(tl.pointer_type(tl.float32)) + code) * scale.to(tl.float32)
    return value


@triton.jit
def kv_page_kernel(
    Q,
    Table,
    Mask,
    Work,
    Stats,
    scaling,
    seq,
    pages,
    rows,
    KV_HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    DIM: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program reduces a page for one query head, regardless of its K/V
    # precision. Exact sinks and recent rows also have entries in the table.
    h = tl.program_id(1)
    page = tl.program_id(0)
    row_table = Table + page * 10
    kb = tl.load(row_table).to(tl.int32)
    vb = tl.load(row_table + 1).to(tl.int32)
    kdata = tl.load(row_table + 2)
    vdata = tl.load(row_table + 3)
    kscale = tl.load(row_table + 4)
    vscale = tl.load(row_table + 5)
    kbook = tl.load(row_table + 6)
    vbook = tl.load(row_table + 7)
    length = tl.load(row_table + 8).to(tl.int32)
    start = tl.load(row_table + 9).to(tl.int32)
    cols = tl.arange(0, DIM)
    query = tl.load(Q + h * DIM + cols)
    maximum = -float("inf")
    total = 0.0
    values = tl.full((DIM,), 0.0, tl.float32)
    for pos in range(0, length, BLOCK):
        tokens = pos + tl.arange(0, BLOCK)
        live = tokens < length
        row = tokens.to(tl.int64) * KV_HEADS + h // GROUPS
        key = _kv_load(kdata, kscale, kbook, kb, row, cols, live, DIM, GROUP)
        logits = tl.sum(key * query[None, :], axis=1) * scaling
        if Mask is not None:
            logits += tl.load(Mask + h.to(tl.int64) * seq + start + tokens, live, other=0.0)
        logits = tl.where(live, logits, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(logits, 0))
        base = tl.where(new_max == -float("inf"), 0.0, new_max)
        correction = tl.exp(maximum - base)
        weights = tl.exp(logits - base)
        value = _kv_load(vdata, vscale, vbook, vb, row, cols, live, DIM, GROUP)
        values = values * correction + tl.sum(weights[:, None] * value, axis=0)
        total = total * correction + tl.sum(weights, 0)
        maximum = new_max
    index = h.to(tl.int64) * pages + page
    tl.store(Work + index * DIM + cols, values)
    tl.store(Stats + index, maximum)
    tl.store(Stats + rows * pages + index, total)


@triton.jit
def kv_combine_kernel(Work, Stats, Out, pages, rows, DIM: tl.constexpr, BLOCK: tl.constexpr):
    # Reweight page summaries to their common maximum. Masked pages have
    # total zero and maximum -inf. A fully masked row returns exactly zero.
    h = tl.program_id(0)
    cols = tl.program_id(1) * 32 + tl.arange(0, 32)
    maximum = -float("inf")
    total = 0.0
    values = tl.full((32,), 0.0, tl.float32)
    for start in range(0, pages, BLOCK):
        page = start + tl.arange(0, BLOCK)
        index = h.to(tl.int64) * pages + page
        m = tl.load(Stats + index, page < pages, other=-float("inf"))
        z = tl.load(Stats + rows * pages + index, page < pages, other=0.0)
        num = tl.load(Work + index[:, None] * DIM + cols[None, :], page[:, None] < pages, other=0.0)
        new_max = tl.maximum(maximum, tl.max(m, 0))
        base = tl.where(new_max == -float("inf"), 0.0, new_max)
        correction = tl.exp(maximum - base)
        weights = tl.exp(m - base)
        values = values * correction + tl.sum(weights[:, None] * num, axis=0)
        total = total * correction + tl.sum(weights * z, 0)
        maximum = new_max
    tl.store(Out + h * DIM + cols, values / tl.maximum(total, 1.0))
