"""Package a completed visual dataset, excluding export intermediates."""

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
import time
from pathlib import Path, PurePosixPath


def verify_archive(path):
    """Read the complete gzip/tar stream and check its portable dataset layout."""
    counts = {"all": 200, "splits/train": 180, "splits/eval": 20}
    names = set()
    links = []
    path = Path(path)
    digest = hashlib.sha256()
    total = path.stat().st_size
    started = time.monotonic()

    class DigestReader:
        def __init__(self, stream):
            self.stream = stream
            self.bytes_read = 0
            self.next_report = 1024**3

        def read(self, size=-1):
            payload = self.stream.read(size)
            digest.update(payload)
            self.bytes_read += len(payload)
            if self.bytes_read >= self.next_report:
                elapsed = time.monotonic() - started
                print(
                    f"VERIFY {self.bytes_read / total:.0%} elapsed {elapsed:.0f}s",
                    flush=True,
                )
                self.next_report += 1024**3
            return payload

    with (
        path.open("rb") as raw,
        gzip.GzipFile(fileobj=DigestReader(raw), mode="rb") as decoded,
        tarfile.open(fileobj=decoded, mode="r|") as archive,
    ):
        for member in archive:
            names.add(member.name)
            if member.islnk():
                links.append(member.linkname)
            relative = member.name.split("/", 1)[-1]
            if "/randomized/" in member.name:
                raise ValueError("Export intermediate found in archive")
            for root, count in counts.items():
                if relative == f"{root}/meta/info.json":
                    info = json.load(archive.extractfile(member))
                    if info["total_episodes"] != count:
                        raise ValueError(f"Incorrect episode count in {relative}")
            if relative == "export.json":
                report = json.load(archive.extractfile(member))
                if not report.get("handoff_check", {}).get(
                    "native_act_grouped_split_verified"
                ):
                    raise ValueError("Archive lacks successful handoff checks")
        while decoded.read(1024 * 1024):
            pass  # Consume the gzip footer to verify its CRC.
    if not set(links).issubset(names):
        raise ValueError("Archive has a hard link to a missing member")
    prefix = next(iter(names)).split("/", 1)[0]
    for relative in [
        "README.md",
        "export.json",
        "all/meta/info.json",
        "splits/train/meta/info.json",
        "splits/eval/meta/info.json",
        "evaluation/validation/manifest.json",
        "evaluation/final-test/manifest.json",
    ]:
        if f"{prefix}/{relative}" not in names:
            raise ValueError(f"Missing archive member {relative}")
    return {
        "status": "PASS",
        "members": len(names),
        "episodes": counts,
        "sha256": digest.hexdigest(),
        "gzip_crc_verified": True,
    }


def package(source, destination, readme=None, *, include_suite_previews=True):
    source, destination = source.resolve(), destination.resolve()
    report = json.loads((source / "export.json").read_text())
    if report.get("status") != "complete":
        raise ValueError("Dataset assembly must complete before packaging")
    if not report.get("handoff_check", {}).get("native_act_grouped_split_verified"):
        raise ValueError("Run learning.check_visual_dataset before packaging")
    if destination.exists():
        raise FileExistsError(destination)
    repository = Path(__file__).parents[2]
    shutil.copy2(
        readme or repository / "docs/visual-dataset-handoff.md", source / "README.md"
    )
    notices = source / "asset-notices"
    notices.mkdir(exist_ok=True)
    tabletop = Path(__file__).parents[1]
    shutil.copy2(tabletop / "robotstudio_so101/LICENSE", notices / "SO101-LICENSE")
    shutil.copy2(tabletop / "mounts/assets/LICENSE", notices / "mounts-LICENSE")
    shutil.copy2(
        tabletop / "mounts/assets/OVERHEAD_SOURCES.json",
        notices / "mounts-sources.json",
    )
    for name, suite in (
        ("validation", "sim-varying-1-visual-validation-v1"),
        ("final-test", "sim-varying-1-final-visual-test-v1"),
    ):
        target = source / "evaluation" / name
        if not target.exists():
            shutil.copytree(repository / "outputs/eval" / suite, target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    members = [
        "README.md",
        "export.json",
        "all_episode_stats_reference.json",
        "all",
        "splits",
        "evaluation",
        "asset-notices",
    ]

    def filter_previews(member):
        path = PurePosixPath(member.name)
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            return None
        return member

    with tarfile.open(temporary, "w:gz", compresslevel=1) as archive:
        for name in members:
            path = source / name
            if not path.exists():
                raise FileNotFoundError(path)
            archive.add(
                path,
                arcname=f"{source.name}/{name}",
                filter=filter_previews
                if name == "evaluation" and not include_suite_previews
                else None,
            )
    temporary.rename(destination)
    write_verification(destination)


def write_verification(destination):
    verification = verify_archive(destination)
    checksum = destination.with_name(destination.name + ".sha256")
    checksum.write_text(f"{verification['sha256']}  {destination.name}\n")
    destination.with_name(destination.name + ".verification.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )
    print("ARCHIVE VERIFIED", json.dumps(verification), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--readme", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        write_verification(args.output)
        return
    if args.source is None:
        parser.error("--source is required for packaging")
    package(args.source, args.output, args.readme)


if __name__ == "__main__":
    main()
