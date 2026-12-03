#!/usr/bin/env python3
"""Download the processed Parquet shards from Cloud Storage for model training.

Copies gs://setu-dhi-03-dublinbikes-raw/processed/ to datasets/processed/ with the
same split=/year_month= layout, checks each file's MD5 against Cloud Storage, and
writes datasets/processed.manifest.json (one entry per file: name, size, MD5,
generation). The data version used by training is the first 12 characters of the
SHA256 of that manifest, so any change to any shard gives a new version.

Files that already exist with the right MD5 are not downloaded again.

    ./src/09-a-fetch.py
"""

import base64
import hashlib
import json
import sys
from pathlib import Path

from google.cloud import storage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import logs

NAME = "09-a-fetch"
PROJECT = "setu-dhi-03"
BUCKET = "setu-dhi-03-dublinbikes-raw"
PREFIX = "processed/"
ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "datasets" / "processed"
MANIFEST = ROOT / "datasets" / "processed.manifest.json"


def md5_b64(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def data_version(manifest_text):
    return hashlib.sha256(manifest_text.encode()).hexdigest()[:12]


def main():
    log = logs.setup(NAME)
    client = storage.Client(project=PROJECT)
    blobs = sorted((b for b in client.list_blobs(BUCKET, prefix=PREFIX) if b.name.endswith(".parquet")),
                   key=lambda b: b.name)
    log.info("%s Parquet files in gs://%s/%s", len(blobs), BUCKET, PREFIX)

    entries, failed = [], 0
    for n, blob in enumerate(blobs, 1):
        dest = LOCAL / blob.name[len(PREFIX):]
        dest.parent.mkdir(parents=True, exist_ok=True)
        action = "kept"
        if not dest.exists() or md5_b64(dest) != blob.md5_hash:
            blob.download_to_filename(dest)
            action = "downloaded"
        if md5_b64(dest) != blob.md5_hash:
            failed += 1
            logs.log_failure(NAME, check="md5", object=blob.name, expected=blob.md5_hash, got=md5_b64(dest))
            log.error("%s: MD5 mismatch after download", blob.name)
            continue
        entries.append({"name": blob.name, "bytes": blob.size, "md5": blob.md5_hash, "generation": blob.generation})
        log.info("%s/%s %s %s (%.1f MB)", n, len(blobs), action, blob.name, blob.size / 1e6)

    if failed:
        log.error("%s of %s files failed the MD5 check", failed, len(blobs))
        sys.exit(1)

    text = json.dumps(entries, indent=1) + "\n"
    MANIFEST.write_text(text)
    log.info("wrote %s; data version %s", MANIFEST.relative_to(ROOT), data_version(text))


if __name__ == "__main__":
    main()
