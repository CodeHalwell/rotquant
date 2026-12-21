"""Fetch only the pinned Studio Glimmer text checkpoint inside the shared setup lock."""

import shutil
import signal
import sys
from pathlib import Path

from scripts.native_hashing import digest

REPO = "HallD/Muse-Glimmer-1.5-30B-RotQuant-11GB"
REVISION = "c1b28555175f9bc5b3d0e1f3fb1d9573cd10880b"
FILES = {
    "model.json": (5507, "ef8df77a4caf441090a5e2af07e5413d75c6d01073b8a1b3c3424bbd52891dc5"),
    "model.rqmx": (
        10_999_463_664,
        "e0326435f1c90763ef631a7399e8423c12179c9bf1b9a5614d0c9c14ef17db71",
    ),
}
RESERVE = 6 << 30


def status(stage):
    print(f"Glimmer setup: {stage}", flush=True)


def fetch(folder, name, *, repair):
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    class Progress(tqdm):
        reported = -1

        def update(self, n=1):
            # Both HTTP and Xet can report progress in a non-interactive app.
            self.n += n
            percent = min(99, int(100 * self.n / FILES[name][0]))
            if name == "model.rqmx" and percent > self.reported:
                self.reported = percent
                status(f"download {percent}")

        def display(self, *args, **kwargs):
            pass

        # Xet reports wire bytes separately. Only count reconstructed file bytes.
        def update_transfer(self, n):
            pass

        def set_transfer_postfix_str(self, *args, **kwargs):
            pass

    hf_hub_download(
        REPO,
        name,
        revision=REVISION,
        local_dir=folder,
        token=False,
        force_download=repair,
        tqdm_class=Progress,
    )


def location(home):
    return home / "models" / "glimmer-11gb" / REVISION


def checkpoint(home):
    folder = location(home)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, sha) in FILES.items():
        path = folder / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular file at {path}.")
        if path.is_file() and path.stat().st_size == size:
            status("verify")
            if digest(path) == sha:
                continue
        # Only replace corrupt files in this revision's managed cache.
        status("download")
        if shutil.disk_usage(folder).free < size + RESERVE:
            raise RuntimeError(
                f"Free at least {(size + RESERVE) / 2**30:.1f} GiB on the Glimmer cache volume."
            )
        print(f"Downloading {REPO}/{name} at {REVISION}", flush=True)
        fetch(folder, name, repair=path.exists())
        status("verify")
        if path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"Glimmer {name} failed verification. Retry Load model to repair it.")
    return folder


if __name__ == "__main__":
    # Let the Hub client clean its temporary file on a Studio cancellation.
    from scripts.qwen4_chat import stop

    signal.signal(signal.SIGTERM, stop)
    checkpoint(Path(sys.argv[1]))
