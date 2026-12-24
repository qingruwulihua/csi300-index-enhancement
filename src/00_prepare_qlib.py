from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import tempfile
from datetime import date
from pathlib import Path

from common import DEFAULT_CONFIG, QLIB, RAW, default_dates, load_config

REPO = "chenditc/investment_data"
ARCHIVE = "qlib_bin.tar.gz"
MANIFEST = "qlib_bin.manifest.json"


def download(tag: str, asset: str, destination: Path, max_seconds: int, expected_size: int | None = None) -> None:
    tmp = destination.with_suffix(destination.suffix + ".part")
    options = ["curl", "-4", "--fail", "--silent", "--show-error", "--location",
               "--retry", "1", "--connect-timeout", "12", "--max-time", str(max_seconds)]
    if expected_size is not None:
        options += ["--continue-at", "-", "--max-filesize", str(expected_size)]
    else:
        options += ["--max-filesize", "100000"]
    direct = f"https://github.com/{REPO}/releases/download/{tag}/{asset}?download=1"
    if not tmp.exists() or expected_size is None or tmp.stat().st_size != expected_size:
        try:
            subprocess.run([*options, "--output", str(tmp), direct], check=True)
        except subprocess.CalledProcessError:
            index = subprocess.check_output([
                "curl", "-4", "-fsSL", "--max-time", "20",
                f"https://api.github.com/repos/{REPO}/releases/tags/{tag}",
            ])
            item = next(item for item in json.loads(index)["assets"] if item["name"] == asset)
            subprocess.run([
                *options, "-H", "Accept: application/octet-stream",
                "--output", str(tmp), item["url"] + "?download=1",
            ], check=True)
    if expected_size is not None and tmp.stat().st_size != expected_size:
        raise ValueError(f"{tmp} differs from the published archive size")
    tmp.replace(destination)


def verify_archive(path: Path, manifest: dict) -> None:
    if path.stat().st_size != manifest["archive_size_bytes"]:
        raise ValueError(f"incorrect archive size: {path}")
    with path.open("rb") as stream:
        received = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    if received != manifest["archive_sha256"]:
        raise ValueError(f"archive checksum mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, verify and install a pinned community Qlib release.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    args = parser.parse_args()
    config = load_config(args.config)
    tag = str(date.fromisoformat(config["qlib_release"]))
    cache = RAW / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    manifest_file = cache / f"qlib_bin_{tag}.manifest.json"
    archive = cache / f"qlib_bin_{tag}.tar.gz"
    provenance = args.qlib_dir / ".release_manifest.json"
    if provenance.exists():
        old = json.loads(provenance.read_text())
        if old["release_tag"] == tag:
            print(f"Already installed: {args.qlib_dir.resolve()} ({tag})")
            return
    if args.qlib_dir.exists():
        raise FileExistsError(f"select an empty destination for Qlib: {args.qlib_dir}")
    if not manifest_file.exists():
        download(tag, MANIFEST, manifest_file, 45)
    manifest = json.loads(manifest_file.read_text())
    if manifest["release_tag"] != tag or manifest["target_trade_date"] < default_dates(config)[1]:
        raise ValueError("release manifest does not match the requested tag or study dates")
    if not archive.exists():
        size = int(manifest["archive_size_bytes"])
        print(f"Downloading {tag}, {size / (1024 * 1024):.1f} MiB", flush=True)
        download(tag, ARCHIVE, archive, 360, size)
    verify_archive(archive, manifest)
    print("Archive SHA-256 verified. Extracting.", flush=True)
    args.qlib_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.qlib_dir.parent, prefix=".qlib_stage_") as work:
        with tarfile.open(archive, mode="r:gz") as source:
            source.extractall(work, filter="data")
        installed = Path(work) / "qlib_bin"
        calendar = (installed / "calendars" / "day.txt").read_text().split()
        if not calendar or calendar[-1] != manifest["target_trade_date"]:
            raise ValueError("archive calendar does not match the verified manifest")
        for member in ("instruments/csi300.txt", "features/sh000300/close.day.bin"):
            if not (installed / member).is_file():
                raise FileNotFoundError(f"missing required archive member: {member}")
        (installed / ".release_manifest.json").write_bytes(manifest_file.read_bytes())
        installed.rename(args.qlib_dir)
    print(f"{args.qlib_dir.resolve()}: sessions {calendar[0]}–{calendar[-1]}, release {tag}")


if __name__ == "__main__":
    main()
