import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

import six_download
from plan_b import arguments
from plan_data import DATASETS, build_plan
from prepare_six import convert


def png(im):
    buffer = io.BytesIO()
    im.save(buffer, format="PNG")
    return buffer.getvalue()


class SixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in DATASETS:
            for kind in ["image", "mask"]:
                (self.root / name / "ROIs" / kind).mkdir(parents=True)

    def test_labels_and_missing_cup(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            image = Image.new("RGB", (128, 128), "red")
            lab = Image.new("L", image.size, 0)
            lab.paste(1, (0, 0, 64, 64))
            lab.paste(2, (8, 8, 40, 40))
            archive.writestr("x", png(image))
            archive.writestr("y", png(lab))
            for k, tags in enumerate([["disc"], ["disc", "cup"]]):
                archive.writestr(
                    str(k), json.dumps({"shapes": [{"label": t} for t in tags]})
                )
                info = convert(
                    ("g1020", "id", "all", archive, "x", "y", str(k)), self.root
                )
                self.assertEqual(info["status"], ["json_disc", "ok"][k])
        with Image.open(self.root / "g1020/ROIs/mask/id.png") as mask:
            self.assertEqual(mask.getpixel((0, 0)), 255)
            self.assertEqual(mask.getpixel((200, 200)), 0)
            self.assertEqual(mask.getpixel((400, 400)), 128)

    def test_six_sources(self):
        (self.root / "six.json").write_text(
            json.dumps({"usable": dict.fromkeys(DATASETS, 10), "crop": "test"})
        )
        for base in self.root.glob("*/ROIs/*"):
            for j in range(10):
                (base / f"{j}.png").touch()
        a = arguments([str(self.root), "--mode", "zero"])
        plan = build_plan(a)
        self.assertEqual(len(plan.settings["sources"]), 5)
        self.assertEqual(len(plan.train) + len(plan.validation), 50)
        self.assertEqual({p.parents[2].name for p, _ in plan.test}, {"drishti"})
        self.assertIn("six", plan.directory.parts)
        (self.root / "g1020/ROIs/image/2.png").unlink()
        with self.assertRaises(ValueError):
            build_plan(a)

    def test_cache(self):
        content = b"abcdef"
        sha = hashlib.sha256(content).hexdigest()
        spec = {"demo": {"url": "https://example.org", "segments": [[3, 9, sha]]}}
        with (
            patch.object(Path, "read_text", return_value=json.dumps(spec)),
            patch.object(six_download, "request", return_value=content) as get,
        ):
            path = six_download.download(self.root, 1)["demo"]
            six_download.download(self.root, 1)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(path.read_bytes()[3:], content)
            path.write_bytes(b"!" * 9)
            get.return_value = b"broken"
            with self.assertRaises(ValueError):
                six_download.download(self.root, 1)
