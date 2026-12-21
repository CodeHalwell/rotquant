"""Read-only Colab storage and GPU probe, also run from source in a remote kernel."""

from .colab_storage import volume_path


def inspect_storage(volume=None, mount_drive=False):
    """Inspect a target without mounting anything. The controller handles Drive consent.

    The controller injects volume_path when sending this function to a bare kernel.
    mount_drive only selects the default target for a Drive preflight.
    """
    import shutil
    import stat
    import subprocess
    from pathlib import Path

    def drive_busy():
        # Colab's mount helper can terminate DriveFS even at a *different* mount.
        # Fail closed if the kernel cannot establish that the target is unused.
        target = Path("/content/drive")
        try:
            lines = Path("/proc/self/mountinfo").read_text().splitlines()
            if not lines:
                return True
            for line in lines:
                before, after = line.split(" - ", 1)
                point = Path(before.split()[4])
                fs, source, *_ = after.split()
                if point.is_relative_to(target) or {fs.lower(), source.lower()} & {
                    "fuse.drive",
                    "fuse.drivefs",
                    "drive",
                    "drivefs",
                }:
                    return True
            if not stat.S_ISDIR(target.parent.lstat().st_mode):
                return True
            try:
                mode = target.lstat().st_mode
            except FileNotFoundError:
                return False
            return not stat.S_ISDIR(mode) or next(target.iterdir(), None) is not None
        except (OSError, IndexError, ValueError):
            return True

    if volume is None and mount_drive:
        volume = "/content/drive/MyDrive/rotquant"
    result = {
        "volume": str(volume) if volume is not None else None,
        "mounted": False,
        "drive_mount_busy": drive_busy(),
        "free_bytes": None,
        "total_bytes": None,
        "local_free_bytes": None,
        "local_total_bytes": None,
        "device": None,
        "gpu_free_bytes": None,
        "gpu_total_bytes": None,
        "message": "Using temporary runtime storage.",
    }
    try:
        local = shutil.disk_usage("/content")
        result.update(local_free_bytes=local.free, local_total_bytes=local.total)
    except OSError:
        result["message"] = "Runtime storage capacity is unavailable."

    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=4,
        )
        name, free, total = gpu.stdout.splitlines()[0].rsplit(",", 2)
        result["device"] = name.strip() or None
        free_mib, total_mib = int(free), int(total)
        if 0 <= free_mib <= total_mib and total_mib > 0:
            result.update(gpu_free_bytes=free_mib << 20, gpu_total_bytes=total_mib << 20)
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        pass

    if volume is None:
        return result

    try:
        # The chosen folder may not exist yet. Only inspect an existing ancestor
        # on the verified mount, never fall back to the runtime's local disk.
        job = "rq-0000000000000000"
        folder = volume_path(volume, job, create=False).parent
        while len(folder.parts) >= 3:
            try:
                disk = shutil.disk_usage(folder)
                break
            except FileNotFoundError:
                folder = folder.parent
        else:
            raise FileNotFoundError
        volume_path(volume, job, create=False)
    except (ValueError, OSError, RuntimeError, IndexError) as error:
        if mount_drive and result["drive_mount_busy"]:
            result["message"] = "Drive or its mount point is in use. Check the existing mount."
        elif mount_drive:
            result["message"] = "Drive is unavailable. Complete Drive consent in the Colab CLI."
        elif isinstance(error, PermissionError):
            result["message"] = "Check access to the selected volume in Colab."
        elif isinstance(error, ValueError):
            result["message"] = "Select a subfolder on a real mount without symlinks."
        else:
            result["message"] = "Check the volume is connected and accessible in Colab."
        return result

    result.update(
        mounted=True, free_bytes=disk.free, total_bytes=disk.total, message="Volume ready."
    )
    return result
