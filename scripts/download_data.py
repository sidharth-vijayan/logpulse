"""Download LogHub's HDFS_v1 and BGL datasets, verify them, and carve small test samples.

    python -I scripts/download_data.py                  # download, verify, extract, sample
    python -I scripts/download_data.py --skip-samples   # data only

Source: LogHub (https://github.com/logpai/loghub), full datasets on Zenodo record 8196385.
Archives land in data/raw/ and each dataset is extracted into its own folder under data/
(all gitignored). Re-running reuses verified archives and finished extractions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import re
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

log = logging.getLogger("download_data")

ROOT = Path(__file__).resolve().parent.parent
ZENODO_URL = "https://zenodo.org/api/records/8196385/files/{name}/content"
# archive -> (MD5 published by Zenodo, folder under data/)
ARCHIVES = {
    "HDFS_v1.zip": ("76a24b4d9a6164d543fb275f89773260", "HDFS_v1"),
    "BGL.zip": ("4452953c470f2d95fcb32d5f6e733f7a", "BGL"),
}
CHUNK = 1 << 20
BLOCK_ID = re.compile(rb"blk_-?\d+")


def md5sum(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, md5: str, raw_dir: Path) -> Path:
    """Fetch ``name`` into ``raw_dir`` unless a verified copy is already there."""
    dest = raw_dir / name
    if dest.exists() and md5sum(dest) == md5:
        log.info("%s: already downloaded, checksum OK", name)
        return dest
    raw_dir.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(name + ".part")
    digest = hashlib.md5(usedforsecurity=False)
    columns = (
        TextColumn("{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
    )
    with (
        urllib.request.urlopen(ZENODO_URL.format(name=name), timeout=60) as response,
        part.open("wb") as out,
        Progress(*columns) as progress,
    ):
        task = progress.add_task(
            name, total=int(response.headers.get("Content-Length") or 0) or None
        )
        while chunk := response.read(CHUNK):
            out.write(chunk)
            digest.update(chunk)
            progress.advance(task, len(chunk))
    if digest.hexdigest() != md5:
        part.unlink()
        raise SystemExit(f"{name}: checksum mismatch (expected {md5}, got {digest.hexdigest()})")
    part.replace(dest)
    log.info("%s: downloaded, checksum OK", name)
    return dest


def extract(archive: Path, target: Path) -> None:
    """Unzip into ``target`` (zipfile drops absolute paths and '..' parts of member names)."""
    done = target / ".extracted"
    if done.exists():
        log.info("%s: already extracted to %s", archive.name, target)
        return
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    done.touch()  # written last, so an interrupted extraction is redone next time
    log.info("%s: extracted to %s", archive.name, target)


def hdfs_sample(
    log_file: Path, labels_file: Path, out_dir: Path, normal: int, anomalous: int
) -> None:
    """Every line of the first ``normal`` + ``anomalous`` blocks (by first appearance), with labels.

    Whole sessions, not a prefix of the file: a block's lines are spread over hours.
    """
    with labels_file.open(newline="", encoding="utf-8") as f:
        labels = {row["BlockId"]: row["Label"] for row in csv.DictReader(f)}
    quota = {"Normal": normal, "Anomaly": anomalous}
    chosen: set[str] = set()
    kept: list[bytes] = []
    with log_file.open("rb") as f:
        for line in f:
            blocks = {b.decode() for b in BLOCK_ID.findall(line)}
            for block in blocks - chosen:
                label = labels.get(block, "")
                if quota.get(label, 0) > 0:
                    quota[label] -= 1
                    chosen.add(block)
            if blocks & chosen:
                kept.append(line)
    sample_blocks = sorted({b.decode() for line in kept for b in BLOCK_ID.findall(line)})
    (out_dir / "hdfs_sample.log").write_bytes(b"".join(kept))
    with (out_dir / "hdfs_sample_labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["BlockId", "Label"])
        writer.writerows([b, labels[b]] for b in sample_blocks if b in labels)
    log.info("HDFS sample: %d lines, %d labelled blocks", len(kept), len(sample_blocks))


def bgl_sample(log_file: Path, out_dir: Path, lines: int) -> None:
    """A contiguous slice of ``lines`` lines centred on the first anomalous line (label != '-')."""
    before: deque[bytes] = deque(maxlen=lines // 2)
    kept: list[bytes] = []
    with log_file.open("rb") as f:
        for line in f:
            if kept:
                kept.append(line)
                if len(kept) >= lines:
                    break
            elif line.startswith(b"- "):
                before.append(line)
            else:
                kept = [*before, line]
    (out_dir / "bgl_sample.log").write_bytes(b"".join(kept))
    anomalous = sum(not line.startswith(b"- ") for line in kept)
    log.info("BGL sample: %d lines, %d anomalous", len(kept), anomalous)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify LogHub HDFS_v1 and BGL.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "tests" / "data")
    parser.add_argument("--skip-samples", action="store_true", help="only download and extract")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(message)s", handlers=[RichHandler(show_path=False)]
    )

    for name, (md5, folder) in ARCHIVES.items():
        extract(download(name, md5, args.data_dir / "raw"), args.data_dir / folder)

    if not args.skip_samples:
        args.samples_dir.mkdir(parents=True, exist_ok=True)
        hdfs_dir = args.data_dir / "HDFS_v1"
        hdfs_sample(
            hdfs_dir / "HDFS.log",
            hdfs_dir / "preprocessed" / "anomaly_label.csv",
            args.samples_dir,
            normal=80,
            anomalous=20,
        )
        bgl_sample(args.data_dir / "BGL" / "BGL.log", args.samples_dir, lines=2000)


if __name__ == "__main__":
    main()
