"""Archive and restore native-v3 RotQuant GGUF files bit for bit."""

import argparse
import json
from pathlib import Path

from rotquant.entropy import pack_gguf, unpack_gguf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("source", type=Path)
    pack.add_argument("archive", type=Path)
    pack.add_argument("--llama-cpp", type=Path, default=Path("third_party/llama.cpp"))
    unpack = commands.add_parser("unpack")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("output", type=Path)
    unpack.add_argument("--max-bytes", type=int, default=64 << 30)
    unpack.add_argument("--expected-sha256")
    args = parser.parse_args(argv)
    if args.action == "pack":
        report = pack_gguf(args.source, args.archive, llama_cpp=args.llama_cpp)
    else:
        report = unpack_gguf(
            args.archive,
            args.output,
            max_bytes=args.max_bytes,
            expected_sha256=args.expected_sha256,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
