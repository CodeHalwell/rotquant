"""Shared, deterministic development probes and exact cycle detection."""

CODING_PROMPTS = {
    "gateway": (
        "How can I serve a local language model with an OpenAI-compatible API, rate limiting "
        "and logging? Show vLLM and a small FastAPI gateway in Python. "
        "Include the imports and a runnable example. Keep it concise."
    ),
    "imports": (
        "Write a minimal gateway.py for an asynchronous FastAPI proxy to a local vLLM endpoint. "
        "Use HTTPX, Pydantic, logging and environment variables. "
        "Include all imports exactly once. Return just the code, under 30 lines."
    ),
    "csv": (
        "Write a short Python function using the standard library that totals a CSV of orders "
        "by month. The columns are date and amount. Include two small tests. Return only Python."
    ),
    "retry": (
        "Implement an async Python retry helper for an HTTPX request with capped exponential "
        "backoff. Include imports, a small example and a timeout. Stay under 25 lines."
    ),
}


def repeated_span(tokens, *, minimum_span=64, maximum_period=128):
    for period in range(1, min(maximum_period, len(tokens) // 3) + 1):
        run = 0
        for position in range(period, len(tokens)):
            run = run + 1 if tokens[position] == tokens[position - period] else 0
            span = run + period
            if run >= 2 * period and span >= minimum_span:
                return {"start": position + 1 - span, "period": period, "length": span}
    return None


def repeated_block(tokens, *, minimum_span=64):
    """Locate an exact non-overlapping copy, including restarts with changed endings.

    Unlike a cycle, a duplicated block may be intentional. Report it separately.
    """
    if minimum_span < 1:
        raise ValueError("The minimum duplicated span must be positive.")
    if len(tokens) < 2 * minimum_span:
        return None
    first = {}
    for pos in range(len(tokens) - minimum_span + 1):
        key = tuple(tokens[pos : pos + minimum_span])
        start = first.setdefault(key, pos)
        period = pos - start
        if period < minimum_span:
            continue
        length = minimum_span
        while length < period and pos + length < len(tokens):
            if tokens[start + length] != tokens[pos + length]:
                break
            length += 1
        return {"start": start, "period": period, "length": length}
    return None
