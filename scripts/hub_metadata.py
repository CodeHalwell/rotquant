"""Public, credential-free Hub discovery. Only model info and pinned raw config.json."""

from __future__ import annotations

import json
import re
from http.client import HTTPException, HTTPSConnection
from time import monotonic
from urllib.parse import quote, unquote, urlencode, urlsplit

_HUB = "huggingface.co"
_FIELDS = (
    "sha",
    "private",
    "gated",
    "siblings",
    "library_name",
    "pipeline_tag",
    "safetensors",
    "config",
    "gguf",
)
_QUERY = "?" + urlencode({"expand": _FIELDS}, doseq=True)
_NON_MODELS = {
    "api",
    "collections",
    "datasets",
    "docs",
    "login",
    "models",
    "organizations",
    "orgs",
    "papers",
    "posts",
    "settings",
    "spaces",
    "tasks",
    "users",
}
_INVALID = "Invalid Hugging Face model. Paste a model URL or an owner/model ID."
_BAD_DATA = "Unexpected Hugging Face model metadata."
_BAD_REDIRECT = "Unexpected Hugging Face redirect. Use the model's canonical URL."
_NETWORK = "Unable to connect to Hugging Face. Check your connection and try again."
_SHA = re.compile("[0-9a-f]{40}")


def _valid_id(name):
    return (
        isinstance(name, str)
        and re.fullmatch(r"(?:\b[\w.-]{1,96}\b/)?\b[\w.-]{1,96}\b", name, re.ASCII)
        and ".." not in name
        and "--" not in name
        and not name.endswith(".git")
        and name.split("/", 1)[0].lower() not in _NON_MODELS
    )


def parse_source(source: str) -> tuple[str, str | None]:
    """Extract an ID and optional ref, discarding any filename, query and fragment."""
    if not isinstance(source, str) or len(source) > 4096:
        raise ValueError(_INVALID)
    source = source.strip()
    if _valid_id(source):
        return source, None
    if "\\" in source or not source.isprintable():
        raise ValueError(_INVALID)
    try:
        url = urlsplit(source)
    except ValueError:
        raise ValueError(_INVALID) from None
    if url.scheme != "https" or url.netloc.lower() not in {_HUB, "hf.co"}:
        raise ValueError(_INVALID)
    parts = url.path.removeprefix("/").removesuffix("/").split("/")
    if any(not p or unquote(p) in {".", ".."} for p in parts):
        raise ValueError(_INVALID)
    # Root-level aliases such as /gpt2/tree/main have no namespace.
    routes = {"tree", "blob", "raw", "resolve", "commit"}
    end = 1 if len(parts) >= 3 and parts[1] in routes else 2
    repo = "/".join(parts[:end])
    if not _valid_id(repo):
        raise ValueError(_INVALID)
    suffix = parts[end:]
    if not suffix:
        return repo, None
    if len(suffix) < 2 or suffix[0] not in routes:
        raise ValueError(_INVALID)
    if suffix[0] in {"blob", "raw", "resolve"} and len(suffix) < 3:
        raise ValueError(_INVALID)
    ref = unquote(suffix[1])
    if (
        not re.fullmatch(r"[\w./+-]{1,256}", ref, re.ASCII)
        or ".." in ref
        or any(not segment or segment.startswith(".") for segment in ref.split("/"))
        or (suffix[0] == "commit" and not re.fullmatch("[0-9a-fA-F]{7,40}", ref))
    ):
        raise ValueError("Invalid Hugging Face revision. Use a branch, tag or commit.")
    return repo, ref


def _alias(location, suffix):
    """Accept only a model-info rename, retaining the original requested ref."""
    try:
        url = urlsplit(location)
    except ValueError:
        raise ValueError(_BAD_REDIRECT) from None
    if (url.scheme, url.netloc) not in {("", ""), ("https", _HUB)}:
        raise ValueError(_BAD_REDIRECT)
    prefix = "/api/models/"
    repo = url.path.removeprefix(prefix).removesuffix(suffix)
    if url.path != prefix + repo + suffix or not _valid_id(repo):
        raise ValueError(_BAD_REDIRECT)
    return repo


def _get(path, deadline, *, config=False):
    # HTTPSConnection neither follows redirects nor consults saved Hub tokens,
    # proxy credentials, netrc, cookies or environment-supplied Hub endpoints.
    left = deadline - monotonic()
    if left <= 0:
        raise ValueError(_NETWORK)
    conn = HTTPSConnection(_HUB, timeout=min(10, left))
    try:
        conn.request("GET", path, headers={"Accept-Encoding": "identity"})
        with conn.getresponse() as response:
            status = response.status
            if not config and status in {301, 302, 307, 308}:
                return response.getheader("Location", "")
            if config and status in {401, 403, 404}:
                return None
            if status in {401, 403}:
                raise ValueError("Hugging Face model is private or unavailable to public access.")
            if status == 404:
                raise ValueError("Hugging Face model or revision not found.")
            if status == 429:
                raise ValueError("Hugging Face rate limit reached. Try again later.")
            if 300 <= status < 400:
                raise ValueError(_BAD_REDIRECT)
            if status != 200:
                raise ValueError(f"Hugging Face refused the metadata request (HTTP {status}).")
            if response.getheader("Content-Encoding", "identity") != "identity":
                raise ValueError(_BAD_DATA)
            limit = 1 << 20 if config else 4 << 20
            body = bytearray()
            while len(body) <= limit:
                if monotonic() > deadline:
                    raise ValueError(_NETWORK)
                chunk = response.read1(min(65536, limit + 1 - len(body)))
                if not chunk:
                    return bytes(body)
                body.extend(chunk)
            raise ValueError("Hugging Face metadata exceeds the inspection limit.")
    except (OSError, HTTPException):
        raise ValueError(_NETWORK) from None
    finally:
        conn.close()


def _label(value):
    if isinstance(value, str) and re.fullmatch(r"[\w.+-]{1,128}", value, re.ASCII):
        return value
    return None


def _files(info):
    files = []
    entries = info.get("siblings")
    if not isinstance(entries, list) or len(entries) > 100_000:
        raise ValueError(_BAD_DATA)
    for entry in entries:
        name = entry.get("rfilename") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or len(name) > 4096
            or not name.isprintable()
            or "\\" in name
            or any(segment in {"", ".", ".."} for segment in name.split("/"))
        ):
            raise ValueError(_BAD_DATA)
        files.append(name)
    return files


def fetch_metadata(source: str) -> dict:
    """Resolve the commit on the Hub, then read at most one pinned raw config."""
    repo, ref = parse_source(source)
    suffix = "/revision/" + quote(ref, safe="") if ref else ""
    deadline = monotonic() + 24
    for _ in range(3):
        body = _get(f"/api/models/{repo}{suffix}{_QUERY}", deadline)
        if isinstance(body, bytes):
            break
        repo = _alias(body, suffix)
    else:
        raise ValueError(_BAD_REDIRECT)
    try:
        info = json.loads(body)
    except (ValueError, RecursionError):
        raise ValueError(_BAD_DATA) from None
    if not isinstance(info, dict) or not info:
        raise ValueError(_BAD_DATA)
    model, sha = info.get("id"), info.get("sha")
    if (
        not _valid_id(model)
        or model.lower() != repo.lower()
        or not isinstance(sha, str)
        or not _SHA.fullmatch(sha)
        or (ref and _SHA.fullmatch(ref.lower()) and ref.lower() != sha)
    ):
        raise ValueError(_BAD_DATA)
    if info.get("private"):
        raise ValueError("Hugging Face model is private. Use a public model URL.")
    files = _files(info)
    gated = bool(info.get("gated"))
    config = None
    # A gated model can expose its configuration publicly. A denial ends
    # inspection at the fields already returned by the model-info endpoint.
    if "config.json" in files:
        config = _get(f"/{model}/raw/{sha}/config.json", deadline, config=True)
    tensors, hints, gguf = (info.get(key) for key in ("safetensors", "config", "gguf"))
    total = tensors.get("total") if isinstance(tensors, dict) else None
    hints = hints if isinstance(hints, dict) else {}
    classes = hints.get("architectures")
    return {
        "model": model,
        "revision": sha,
        "config": config,
        "files": files,
        "gated": gated,
        "pipeline_tag": _label(info.get("pipeline_tag")),
        "parameters": total if type(total) is int and total > 0 else None,
        "library": _label(info.get("library_name")),
        "model_type": _label(hints.get("model_type")),
        "architectures": [c for c in classes[:16] if _label(c)]
        if isinstance(classes, list)
        else [],
        "gguf_architecture": _label(gguf.get("architecture")) if isinstance(gguf, dict) else None,
    }
