"""Extract verified DoFE ROIs from the author's archive. Keep all data local."""

import argparse
import hashlib
import re
import tempfile
import zipfile
from pathlib import Path

FILE_ID = "1p33nsWQaiZMAgsruDoJLyatoq5XAH-TH"
SHA256 = "569509a1fe091864b081292446bd5309c7a7594b3013edbb225899abdae408e1"
PATTERN = re.compile(
    r"Fundus/Domain[1-4]/(?:train|test)/ROIs/(?:image|mask)/[^/\\:]+\.png"
)


def prepare(dest, archive):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "Fundus").exists():
        raise FileExistsError(
            "Fundus already exists. Run check_data.py or choose another --dest."
        )
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        if archive is None:
            import gdown

            archive = stage / "Fundus-doFE.zip"
            gdown.download(id=FILE_ID, output=str(archive), quiet=False)
        digest = hashlib.sha256()
        with zipfile.ZipFile(archive) as z:
            names = sorted(n for n in z.namelist() if PATTERN.fullmatch(n))
            if len(names) != 2120 or len(set(names)) != 2120:
                raise ValueError("Unexpected archive layout")
            for name in names:
                if z.getinfo(name).file_size > 8 * 1024**2:
                    raise ValueError("Oversized ROI file")
                data = z.read(name)
                digest.update(name.encode())
                digest.update(hashlib.sha256(data).digest())
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
        if digest.hexdigest() != SHA256:
            raise ValueError("DoFE data fingerprint mismatch. Check dataset version.")
        (stage / "Fundus").rename(dest / "Fundus")
    print("1060 pairs verified:", dest / "Fundus")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, help="Use a local Fundus-doFE.zip")
    p.add_argument("--dest", type=Path, default=Path("datasets"))
    a = p.parse_args()
    prepare(a.dest, a.zip)
