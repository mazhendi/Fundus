"""Fetch only the pinned upstream MiT implementation for local use."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

REV = "01cc3ba33b18364f129025b567de01e77ddcd909"
URL = f"https://raw.githubusercontent.com/labiip/CDFE-Net/{REV}/networks/segbone.py"
DIGEST = "d85932bea844586f583e194f6f1e1235f06722d6fa5a1fc425361081dc4446f2"

if __name__ == "__main__":
    with urlopen(URL, timeout=45) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected CDFE-Net source hash")
    # Both unused imports transitively require modules missing upstream.
    source = raw.decode().replace("from networks.encoder import build_cls", "")
    source = source.replace("from networks.supermasks import SuperMask", "")
    Path(__file__).with_name("segbone.py").write_text(source, encoding="utf-8")
