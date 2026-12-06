import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from recicla.dataset import load_dataset
from recicla.site import CLASS_IDS


class DatasetMetadataTests(unittest.TestCase):
    def test_trashnet_ignores_macos_metadata(self):
        photo = BytesIO()
        Image.new("RGB", (96, 96), "brown").save(photo, format="JPEG")
        image_path = "dataset-resized/cardboard/cardboard9.jpg"
        entries = {
            image_path: photo.getvalue(),
            "__MACOSX/dataset-resized/cardboard/._cardboard9.jpg": b"metadata",
            "__MACOSX/dataset-resized/cardboard/metadata.jpg": b"metadata",
            "dataset-resized/cardboard/._cardboard9.jpg": b"metadata",
        }

        with TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "dataset-resized.zip"
            folder = Path(temporary) / "dataset"
            with ZipFile(archive_path, "w") as archive:
                for name, payload in entries.items():
                    archive.writestr(name, payload)
                    path = folder / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)

            for source in (archive_path, folder):
                with self.subTest(source=source.name):
                    images, targets, records = load_dataset(source)
                    self.assertEqual(len(images), 1)
                    self.assertEqual(targets.tolist(), [CLASS_IDS.index("papel_carton")])
                    self.assertEqual([record["path"] for record in records], [image_path])

            (folder / "dataset-resized/cardboard/corrupt.jpg").write_bytes(b"broken image")
            with self.assertRaisesRegex(ValueError, "corrupt.jpg"):
                load_dataset(folder)
