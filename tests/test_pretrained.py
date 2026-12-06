import hashlib
import os
import sys
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from PIL import Image

from recicla import model_assets, pretrained


class ModelAssetsTests(unittest.TestCase):
    def test_download_verifies_only_pinned_root_files_and_reuses_them(self):
        filenames = ("config.json", "preprocessor_config.json", "model.safetensors")
        self.assertEqual(set(model_assets.MODEL_FILES), set(filenames))
        payloads = {name: name.encode("ascii") for name in filenames}
        files = {
            name: (len(payload), hashlib.sha256(payload).hexdigest())
            for name, payload in payloads.items()
        }
        with TemporaryDirectory() as temporary, patch.object(
            model_assets, "MODEL_FILES", files,
        ), patch.object(
            model_assets, "urlopen", side_effect=[BytesIO(data) for data in payloads.values()],
        ) as download, patch("builtins.print"):
            directory = Path(temporary)
            model_assets.fetch_model_files(directory)
            model_assets.fetch_model_files(directory)
            prefix = (
                f"https://huggingface.co/{model_assets.MODEL_REPO}/resolve/{model_assets.MODEL_REVISION}"
            )
            self.assertEqual(download.call_args_list, [call(f"{prefix}/{name}", timeout=60) for name in files])
            self.assertEqual({file.name: file.read_bytes() for file in directory.iterdir()}, payloads)

    def test_reuses_local_weights_and_downloads_only_configuration(self):
        payloads = {
            "config.json": b"model config",
            "preprocessor_config.json": b"processor config",
            "model.safetensors": b"browser download",
        }
        files = {
            name: (len(payload), hashlib.sha256(payload).hexdigest())
            for name, payload in payloads.items()
        }
        with TemporaryDirectory() as temporary, patch.object(
            model_assets, "MODEL_FILES", files,
        ), patch.object(
            model_assets, "urlopen",
            side_effect=[BytesIO(payloads[name]) for name in ("config.json", "preprocessor_config.json")],
        ) as download, patch("builtins.print"):
            directory = Path(temporary)
            (directory / "model.safetensors").write_bytes(payloads["model.safetensors"])
            model_assets.fetch_model_files(directory, require_local_weights=True)
            self.assertEqual({file.name: file.read_bytes() for file in directory.iterdir()}, payloads)
            urls = [request.args[0] for request in download.call_args_list]
            self.assertEqual([url.rsplit("/", 1)[-1] for url in urls], ["config.json", "preprocessor_config.json"])

    def test_rejects_corrupt_local_weights_before_requesting_files(self):
        expected = b"browser download"
        files = {"model.safetensors": (len(expected), hashlib.sha256(expected).hexdigest())}
        with TemporaryDirectory() as temporary, patch.object(
            model_assets, "MODEL_FILES", files,
        ), patch.object(model_assets, "urlopen") as download:
            directory = Path(temporary)
            weights = directory / "model.safetensors"
            weights.write_bytes(b"X" + expected[1:])
            with self.assertRaisesRegex(ValueError, "SHA-256 inesperado"):
                model_assets.fetch_model_files(directory, require_local_weights=True)
            download.assert_not_called()

    def test_discards_truncated_or_modified_downloads(self):
        name = "model.safetensors"
        payload = b"model fixture"
        files = {name: (len(payload), hashlib.sha256(payload).hexdigest())}
        for data in (payload[:-1], b"X" + payload[1:]):
            with self.subTest(data=data), TemporaryDirectory() as temporary, patch.object(
                model_assets, "MODEL_FILES", files,
            ), patch.object(model_assets, "urlopen", return_value=BytesIO(data)), patch("builtins.print"):
                directory = Path(temporary)
                with self.assertRaisesRegex(ValueError, "no coincide"):
                    model_assets.fetch_model_files(directory)
                self.assertEqual(list(directory.iterdir()), [])

    def test_timeout_reports_partial_download(self):
        response = BytesIO()
        response.read1 = Mock(side_effect=[b"x" * 300_000, TimeoutError("timed out")])
        files = {"model.safetensors": (1_000_000, "unused")}
        with TemporaryDirectory() as temporary, patch.object(
            model_assets, "MODEL_FILES", files,
        ), patch.object(
            model_assets, "urlopen", return_value=response,
        ), patch.object(model_assets, "monotonic", side_effect=[0, 6]), patch("builtins.print") as log:
            directory = Path(temporary)
            with self.assertRaisesRegex(OSError, "incompleta tras 0.3 MB"):
                model_assets.fetch_model_files(directory)
            log.assert_any_call("model.safetensors: 0.3 de 1.0 MB", flush=True)
            self.assertEqual(list(directory.iterdir()), [])


class PretrainedModelTests(unittest.TestCase):
    def test_offline_cpu_inference_maps_all_output_classes(self):
        labels = (
            "Battery", "Biological", "Cardboard", "Clothes", "Glass", "Metal",
            "Paper", "Plastic", "Shoes", "Trash",
        )
        expected = (
            "no_aceptado", "no_aceptado", "papel_carton", "no_aceptado", "vidrio", "metal",
            "papel_carton", "plastico", "no_aceptado", "no_aceptado",
        )
        config = SimpleNamespace(num_labels=len(labels), id2label=dict(enumerate(labels)))
        output = SimpleNamespace(logits=None)

        def prepare(images, return_tensors):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(images.mode, "RGB")
            self.assertEqual(return_tensors, "pt")
            return {"pixel_values": torch.zeros((1, 3, 224, 224))}

        def infer(pixel_values):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(pixel_values.device.type, "cpu")
            return output

        model = Mock(config=config, side_effect=infer)
        model.to.return_value = model
        model.eval.return_value = model
        processor_factory = Mock(from_pretrained=Mock(return_value=prepare))
        model_factory = Mock(from_pretrained=Mock(return_value=model))
        transformers = SimpleNamespace(
            SiglipForImageClassification=model_factory, SiglipImageProcessor=processor_factory,
        )
        directory = Path("fixture/siglip2")
        with patch.dict(
            os.environ, {"RECICLA_REJECT_THRESHOLD": "0.60"},
        ), patch.dict(sys.modules, {"transformers": transformers}), patch.object(
            pretrained, "model_directory", return_value=directory,
        ), patch.object(pretrained, "verify_model_files") as verify:
            classifier = pretrained.load_pretrained_classifier()

        verify.assert_called_once_with(directory)
        processor_factory.from_pretrained.assert_called_once_with(directory, local_files_only=True)
        model_factory.from_pretrained.assert_called_once_with(
            directory, local_files_only=True, use_safetensors=True,
        )
        model.to.assert_called_once_with("cpu")
        model.eval.assert_called_once_with()

        photo = Image.new("L", (180, 140), 90)
        for index, category in enumerate(expected):
            with self.subTest(label=labels[index]):
                output.logits = torch.eye(len(labels))[[index]].log()
                self.assertEqual(classifier.predict(photo).category, category)

        output.logits = torch.tensor([[0, 0, .31, 0, .01, .34, .31, .03, 0, 0]]).log()
        prediction = classifier.predict(photo)
        self.assertEqual(prediction.category, "papel_carton")
        self.assertAlmostEqual(prediction.confidence, .62)
        self.assertFalse(prediction.needs_another_photo)
        self.assertEqual(prediction.model_version, model_assets.MODEL_VERSION)

        output.logits = torch.zeros((1, len(labels)))
        self.assertTrue(classifier.predict(photo).needs_another_photo)
