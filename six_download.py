"""Reconstruct only the reviewed ranges. Unrequested ZIP entries are absent."""

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BLOCK = 8_000_000


def digest(file, start, end):
    h = hashlib.sha256()
    with file.open("rb") as src:
        src.seek(start)
        while start < end:
            buf = src.read(min(BLOCK, end - start))
            if not buf:
                return None
            h.update(buf)
            start += len(buf)
    return h.hexdigest()


def request(url, start, end):
    for i in range(8):
        p = subprocess.run(
            [
                "curl",
                "-q",
                "--proto",
                "=https",
                "-fsL",
                "--connect-timeout",
                "20",
                "--max-time",
                "120",
                "--max-filesize",
                str(end - start),
                "-r",
                f"{start}-{end - 1}",
                url,
            ],
            stdout=subprocess.PIPE,
            check=False,
        )
        if not p.returncode and len(p.stdout) == end - start:
            return p.stdout
        if i < 7:
            time.sleep(min(2**i, 60))
    raise RuntimeError(
        f"Failed to fetch {url} bytes {start}-{end - 1}. Check curl, network and dataset access, then retry."
    )


def download(cache, workers):
    spec = json.loads(
        Path(__file__).with_name("six_sources.json").read_text(encoding="utf-8")
    )
    cache.mkdir(parents=True, exist_ok=True)
    files = {}
    for tag, config in spec.items():
        dest = cache / (tag + ".partial")
        files[tag] = dest
        if not dest.exists():
            dest.touch()
        print(f"Checking {tag}", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for start, end, sha in config["segments"]:
                if dest.stat().st_size >= end and digest(dest, start, end) == sha:
                    continue
                state = cache / f"{tag}-{sha}.resume"
                saved = set(state.read_text().splitlines()) if state.exists() else set()

                def get(
                    pos, end=end, saved=saved, dest=dest, url=config["url"], state=state
                ):
                    stop = min(pos + BLOCK, end)
                    if str(pos) in saved and dest.stat().st_size >= stop:
                        return
                    data = request(url, pos, stop)
                    with dest.open("r+b") as stream:
                        stream.seek(pos)
                        stream.write(data)
                    with state.open("a") as log:
                        print(pos, file=log)

                parts = range(start, end, BLOCK)
                for n, _ in enumerate(pool.map(get, parts), 1):
                    if n % 20 == 0:
                        print(tag, n, "/", len(parts), flush=True)
                state.unlink(missing_ok=True)
                if digest(dest, start, end) != sha:
                    raise ValueError(
                        f"Checksum mismatch for {tag} at {start}. Retry or check source version."
                    )
    return files
