"""Serve the trained 11 GB Glimmer text model on local Metal with rotated KV8."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers.decoders import ByteLevel

from scripts import glimmer_chat as chat
from scripts import glimmer_sustained as bench

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "research/results/glimmer_hidden_2026_12_20"
MODEL_ID = "rotquant-glimmer-11gb"
MAX_BODY = 256 * 1024


class InvalidRequest(ValueError):
    pass


def locate(folder, target, root=ROOT):
    """An explicit path takes precedence. Discover only the benchmarked checkpoint."""
    if folder is None:
        conventional = root / "models/glimmer-11gb"
        if conventional.exists():
            folder = conventional
        else:
            for receipt in sorted((root / "runs").glob("glimmer-*/model/model.json")):
                try:
                    if (
                        receipt.stat().st_size <= 65536
                        and (receipt.parent / "model.rqmx").is_file()
                        and json.loads(receipt.read_bytes()).get("sha256") == target
                    ):
                        folder = receipt.parent
                        break
                except (OSError, ValueError, AttributeError):
                    continue
    if folder is None:
        raise ValueError(
            "Glimmer was not found. Choose the folder containing model.json and model.rqmx in System."
        )
    folder = Path(folder).expanduser().resolve()
    manifest = folder / "model.json"
    weights = folder / "model.rqmx"
    if not manifest.is_file() or manifest.stat().st_size > 65536 or not weights.is_file():
        raise ValueError("Choose a Glimmer folder containing model.json and model.rqmx.")
    info = json.loads(manifest.read_bytes())
    if not isinstance(info, dict) or (
        info.get("format"),
        info.get("sha256"),
        info.get("bytes"),
    ) != (
        "RQGLM3D",
        target,
        weights.stat().st_size,
    ):
        raise ValueError("Glimmer model does not match the trained 11 GB draft.")
    return folder


def validate(body):
    if not isinstance(body, dict) or body.get("model", MODEL_ID) != MODEL_ID:
        raise InvalidRequest(f"Use model {MODEL_ID}.")
    if type(body.get("stream", False)) is not bool:
        raise InvalidRequest("stream must be a boolean.")
    if body.get("temperature", 0) != 0 or body.get("n", 1) != 1:
        raise InvalidRequest("Glimmer supports one greedy reply at temperature 0.")
    allowed = {
        "model",
        "messages",
        "stream",
        "stream_options",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "seed",
    }
    if body.keys() - allowed:
        raise InvalidRequest(
            "Unsupported generation option. Glimmer supports greedy text messages only."
        )
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise InvalidRequest("Specify only one output limit.")
    limit = body.get("max_tokens", body.get("max_completion_tokens", 2048))
    if type(limit) is not int or limit <= 0:
        raise InvalidRequest("The output limit must be a positive integer.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 256:
        raise InvalidRequest("Provide a nonempty list of text messages.")
    clean = []
    expected = "user"
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise InvalidRequest("Invalid chat message.")
        role, text = message.get("role"), message.get("content")
        if (
            not isinstance(text, str)
            or not text.strip()
            or any(0xD800 <= ord(c) <= 0xDFFF for c in text)
        ):
            raise InvalidRequest("Expected nonempty UTF-8 text.")
        if i == 0 and role == "system":
            pass
        elif role == expected:
            expected = "assistant" if role == "user" else "user"
        else:
            raise InvalidRequest(
                "Use an optional system message, then alternating user and assistant turns."
            )
        clean.append({"role": role, "content": text})
    if clean[-1]["role"] != "user":
        raise InvalidRequest("The last message must be from the user.")
    return clean, limit


class Channels:
    """Parse Glimmer recipient headers before releasing verified text to the client."""

    def __init__(self, vocab, send):
        self.vocab = vocab
        self.send = send
        self.decoder = ByteLevel()
        self.header = ["assistant"]
        self.field = None
        self.pending = []
        self.parts = {}

    def flush(self, force=False):
        if not self.pending:
            return
        text = self.decoder.decode(self.pending)
        # Byte-level pieces can end in the middle of a Unicode code point.
        if not force and text.endswith("\ufffd"):
            return
        self.pending.clear()
        if text:
            self.parts.setdefault(self.field, []).append(text)
            self.send({self.field: text})

    def feed(self, ids):
        for token in ids:
            piece = self.vocab[token]
            if piece.startswith("<|") and piece.endswith("|>"):
                self.flush(True)
                self.field = None
                if piece == "<|start|>":
                    self.header = []
                elif piece == "<|message|>" and self.header is not None:
                    name = self.decoder.decode(self.header)
                    self.header = None
                    if name == "assistant to=user":
                        self.field = "content"
                    elif name in ("assistant to=self", "assistant to=commentary"):
                        self.field = "reasoning_content"
                else:
                    self.header = None
            elif self.header is not None:
                if len(self.header) < 16:
                    self.header.append(piece)
                else:
                    self.header = None
            elif self.field:
                self.pending.append(piece)
        self.flush()

    def finish(self):
        self.flush(True)
        return {
            "role": "assistant",
            "content": "",
            **{k: "".join(v) for k, v in self.parts.items()},
        }


class Runtime:
    @torch.inference_mode()
    def __init__(self, folder, context, draft_dir=DRAFT):
        self.context = context
        manifest = draft_dir / "final.json"
        target = json.loads(manifest.read_bytes())["sha256"]
        self.folder = locate(folder, target)
        bench.memory_ok(self.folder)
        if not torch.backends.mps.is_available():
            raise RuntimeError("Glimmer requires Apple Metal and PyTorch MPS.")
        if not os.access(chat.gl.fetch.TOK, os.X_OK):
            raise RuntimeError(f"Missing llama-tokenize at {chat.gl.fetch.TOK}.")
        if not (chat.gl.hub.GGUF_PACKAGE / "gguf/__init__.py").is_file():
            raise RuntimeError(
                "Missing pinned gguf-py. Follow the setup in docs/glimmer_serving.md."
            )
        self.reader = chat.mix.Reader(self.folder)
        self.vocab, self.template = chat.vocabulary(self.reader.header)
        # A tokenizer can be executable yet reject this GGUF vocabulary.
        # Exercise the real chat path before allocating Metal buffers or reporting ready.
        try:
            chat.prompt(self.reader, "Hello", self.vocab, self.template)
        except (subprocess.CalledProcessError, ValueError) as exc:
            raise RuntimeError(
                "Glimmer tokenizer check failed. Use the Studio launcher with inkling2 support."
            ) from exc
        self.draft = chat.hidden.Hidden.load(manifest, self.reader.receipt["sha256"], self.vocab)
        self.profile = json.loads((draft_dir / "final.profile.json").read_bytes())
        chat.glimmer_draft.profile_for(self.profile, self.draft, chat.command.VARIANTS)
        self.bridge = chat.command.commands()
        self.session, stats = bench.race.load(
            self.reader, chat.compact.UniformFour, monitor=lambda: bench.memory_ok(self.folder)
        )
        print(f"Metal model buffer size = {stats['cache_bytes'] / 2**20:.2f} MiB", flush=True)
        print(f"Glimmer ready · n_ctx = {context} · rotated KV8 · final-layer draft", flush=True)

    @torch.inference_mode()
    def complete(self, messages, limit, send):
        bench.memory_ok(self.folder)
        ids = chat.prompt(
            self.reader, messages[-1]["content"], self.vocab, self.template, history=messages[:-1]
        )
        if len(ids) >= self.context:
            raise InvalidRequest(
                f"Prompt has {len(ids)} tokens. Start a shorter chat to fit {self.context} tokens."
            )
        # A fresh, bounded KV cache and draft history per request. Only projections stay warm.
        limit = min(limit, self.context - len(ids))
        self.session.lookup.hot.clear()
        channels = Channels(self.vocab, send)
        result = chat.generate(
            self.session,
            ids,
            limit,
            self.vocab,
            batch=True,
            bridge=self.bridge,
            kv_bits=8,
            speculate=4,
            draft=self.draft,
            profile=self.profile,
            on_tokens=channels.feed,
        )
        message = channels.finish()
        if message["content"].strip() != result["answer"]:
            raise RuntimeError("Glimmer channel decode mismatch")
        return message, result


def metrics(result):
    n, count = result["prompt_tokens"], result["generated_tokens"]
    return {
        "usage": {"prompt_tokens": n, "completion_tokens": count, "total_tokens": n + count},
        "timings": {
            "prompt_n": n,
            "cache_n": 0,
            "predicted_n": count,
            "predicted_ms": sum(r["seconds"] for r in result["rounds"][1:]) * 1000,
            "predicted_per_second": result["tokens_per_second"],
        },
        "rotquant": {
            "kv_bits": result["kv_bits"],
            "kv_bytes": result["kv_bytes"],
            "hidden_layers": result["hidden_layers"],
            "draft_sha256": result["draft_sha256"],
            "output_sha256": result["output_sha256"],
        },
    }


class Server(ThreadingHTTPServer):
    def __init__(self, port, runtime):
        self.runtime = runtime
        self.busy = threading.Lock()
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        # Keep prompts, URL parameters and generated text out of Studio logs.
        pass

    def respond(self, code, data):
        raw = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def fail(self, code, text):
        self.respond(code, {"error": {"message": text}})

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self.respond(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_ID,
                            "object": "model",
                            "owned_by": "rotquant",
                            "context_length": self.server.runtime.context,
                        }
                    ],
                },
            )
        else:
            self.fail(404, "Unknown route.")

    def event(self, data):
        raw = "[DONE]" if data is None else json.dumps(data, allow_nan=False)
        self.wfile.write(f"data: {raw}\n\n".encode())

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.fail(404, "Unknown route.")
        if self.headers.get_content_type() != "application/json" or self.headers.get("Origin"):
            return self.fail(403, "Use a local JSON API client.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY or self.headers.get("Transfer-Encoding"):
                return self.fail(413, "Invalid request size.")
            body = json.loads(self.rfile.read(size))
            messages, limit = validate(body)
        except InvalidRequest as exc:
            return self.fail(400, str(exc))
        except (ValueError, RecursionError):
            return self.fail(400, "Invalid request JSON.")
        if not self.server.busy.acquire(blocking=False):
            return self.fail(429, "Glimmer is busy. Wait for the current reply or stop it.")
        try:
            self.generate(messages, limit, body.get("stream", False))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            # Studio stopped curl. Unwind the decode callback and release the generation slot.
            pass
        finally:
            self.server.busy.release()

    def generate(self, messages, limit, stream):
        meta = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "model": MODEL_ID,
            "created": int(time.time()),
            "object": "chat.completion.chunk" if stream else "chat.completion",
        }
        started = False

        def send(delta):
            nonlocal started
            if not stream:
                return
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                started = True
                send({"role": "assistant"})
            self.event({**meta, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

        try:
            message, result = self.server.runtime.complete(messages, limit, send)
            reason = "stop" if result["stop"] == "eos" else "length"
            stats = metrics(result)
            if stream:
                if not started:
                    send({})
                self.event(
                    {
                        **meta,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                        **stats,
                    }
                )
                self.event(None)
            else:
                self.respond(
                    200,
                    {
                        **meta,
                        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                        **stats,
                    },
                )
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            raise
        except Exception as exc:
            if isinstance(exc, InvalidRequest):
                text = str(exc)
            else:
                text = "Glimmer generation failed. Check free memory, disk space and the local tokenizer."
                print(
                    f"Glimmer generation failed ({type(exc).__name__})", file=sys.stderr, flush=True
                )
            if started:
                self.event({"error": {"message": text}})
            else:
                self.fail(400 if isinstance(exc, InvalidRequest) else 500, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=os.environ.get("ROTQUANT_GLIMMER_MODEL") or None
    )
    parser.add_argument("--port", type=int, default=8125)
    parser.add_argument("--runtime", type=Path, help="Studio tokenizer and gguf-py directory")
    parser.add_argument("--context", type=int, default=2048)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.context <= 2048:
        parser.error("Choose a valid port and a context of at most 2048.")
    if shutil.disk_usage(ROOT).free < 6 << 30:
        parser.error("Glimmer needs 6 GiB of free disk space before loading.")
    if args.runtime:
        chat.gl.fetch.TOK = args.runtime / "llama-tokenize"
        chat.gl.hub.GGUF_PACKAGE = args.runtime / "gguf-py"
    try:
        runtime = Runtime(args.model, args.context)
        server = Server(args.port, runtime)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    with server:
        print(f"Serving {MODEL_ID} at http://127.0.0.1:{args.port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
