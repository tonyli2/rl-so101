"""Warm native dataset videos in Linux's reclaimable file cache.

Use before training on a hard drive, or alongside an already-running loader.
This does not pin memory, decode frames, change videos, or modify training.
"""

import argparse
import json
import time
from pathlib import Path


def preload(root, *, headroom_gib=2.0):
    root = root.expanduser().resolve()
    if not (root / "meta/info.json").is_file():
        raise ValueError(f"Not a native LeRobot dataset: {root}")
    files, seen = [], set()
    for path in sorted((root / "videos").rglob("*.mp4")):
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity not in seen:
            files.append((path, stat.st_size))
            seen.add(identity)
    if not files:
        raise ValueError("Dataset contains no MP4 videos")
    total = sum(size for _, size in files)
    memory = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    available = int(memory["MemAvailable"].split()[0]) * 1024
    if available < total + headroom_gib * 1024**3:
        raise MemoryError(
            f"Videos need {total / 1024**3:.2f} GiB; available memory is "
            f"{available / 1024**3:.2f} GiB. Leave {headroom_gib:.1f} GiB headroom. "
            "Close other applications or use faster storage instead."
        )
    print(
        json.dumps(
            {
                "event": "start",
                "files": len(files),
                "bytes": total,
                "available_memory_bytes": available,
            }
        ),
        flush=True,
    )
    started = time.monotonic()
    buffer = bytearray(8 * 1024 * 1024)
    completed = 0
    for index, (path, size) in enumerate(files):
        with path.open("rb", buffering=0) as stream:
            count = 0
            while amount := stream.readinto(buffer):
                count += amount
        if count != size:
            raise ValueError(f"Video changed during preload: {path}")
        completed += count
        if (index + 1) % 25 == 0 or index + 1 == len(files):
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "files": index + 1,
                        "bytes": completed,
                        "fraction": completed / total,
                        "elapsed_s": round(time.monotonic() - started, 2),
                    }
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "event": "complete",
                "bytes": completed,
                "elapsed_s": round(time.monotonic() - started, 2),
                "note": "Cache is reclaimable; residency is not guaranteed.",
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    preload(args.dataset)


if __name__ == "__main__":
    main()
