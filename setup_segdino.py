"""Install pinned SegDINO and DINOv3 sources locally, without downloading weights."""

import hashlib
import io
import tempfile
import urllib.request
import zipfile
from pathlib import Path

SEG_REV = "0965c799757924f25d5f870c177b5cb655258552"
DINO_REV = "6876159a11b4df116f30f667f8c9888617df0751"
VENDOR = Path(__file__).resolve().parent / "_segdino_vendor"
WEIGHTS = "weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
SOURCE_HASH = "77fe152be661f721153fa1c5601e5149cf5573408cfb5968bfbebbe5a9e379ac"


def digest(root):
    # Hash unpacked sources so GitHub can recompress its archives.
    h = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_file() and "__pycache__" not in path.parts:
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def unpack(root, archive, prefix, names):
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            name = member.removeprefix(prefix + "/")
            if name not in names and not (
                prefix.startswith("dinov3-")
                and name.startswith("dinov3/")
                and name.endswith(".py")
            ):
                continue
            if ".." in name or "\\" in name or ":" in name:
                raise ValueError("Unsafe archive entry")
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(member))


def check_sources(root=VENDOR):
    if digest(root) != SOURCE_HASH:
        raise RuntimeError(
            f"Missing or modified SegDINO sources in {root}. "
            "Move any stale directory aside and run python setup_segdino.py."
        )


def main():
    if not VENDOR.exists():
        with tempfile.TemporaryDirectory(dir=VENDOR.parent) as tmp:
            root = Path(tmp) / "sources"
            for repo, rev, names in [
                ("script-Yang/segdino_v2", SEG_REV, {"dpt.py", "LICENSE"}),
                ("facebookresearch/dinov3", DINO_REV, {"LICENSE.md"}),
            ]:
                url = f"https://codeload.github.com/{repo}/zip/{rev}"
                print("Downloading", url, flush=True)
                with urllib.request.urlopen(url, timeout=120) as response:
                    archive = io.BytesIO(response.read())
                unpack(root, archive, repo.split("/")[1] + "-" + rev, names)
            check_sources(root)
            root.rename(VENDOR)
    check_sources()
    print(f"Verified SegDINO {SEG_REV} and DINOv3 {DINO_REV}")
    print(f"Provide Meta's official ViT-S/16 LVD-1689M checkpoint at {WEIGHTS}")


if __name__ == "__main__":
    main()
