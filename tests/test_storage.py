"""Regression tests for checkpoint source and deserialization constraints."""

import unittest
import tempfile
from types import ModuleType
from pathlib import Path
from unittest.mock import Mock, patch

from utils import storage


class HuggingFaceUriTests(unittest.TestCase):
    REVISION = "0123456789abcdef0123456789abcdef01234567"

    def test_parses_pinned_uri(self):
        repo_id, filename, revision = storage._parse_hf_uri(
            f"hf://example-org/example-model@{self.REVISION}/weights/model.pth"
        )

        self.assertEqual(repo_id, "example-org/example-model")
        self.assertEqual(filename, "weights/model.pth")
        self.assertEqual(revision, self.REVISION)

    def test_rejects_mutable_revision(self):
        with self.assertRaisesRegex(ValueError, "immutable"):
            storage._parse_hf_uri(
                "hf://example-org/example-model@main/weights/model.pth"
            )

    def test_rejects_path_traversal(self):
        with self.assertRaisesRegex(ValueError, "filename"):
            storage._parse_hf_uri(
                f"hf://example-org/example-model@{self.REVISION}/../model.pth"
            )

    def test_remote_download_does_not_use_credentials(self):
        download = Mock(return_value="/tmp/model.pth")
        fake_huggingface_hub = ModuleType("huggingface_hub")
        fake_huggingface_hub.hf_hub_download = download

        with patch.dict(
            "sys.modules", {"huggingface_hub": fake_huggingface_hub}
        ):
            resolved = storage.resolve_path(
                f"hf://example-org/example-model@{self.REVISION}/weights/model.pth"
            )

        self.assertEqual(resolved, "/tmp/model.pth")
        self.assertEqual(
            download.call_args.kwargs,
            {
                "repo_id": "example-org/example-model",
                "filename": "weights/model.pth",
                "revision": self.REVISION,
                "local_dir": None,
                "token": False,
            },
        )

    def test_checkpoint_load_uses_tensor_only_deserialization(self):
        load = Mock(return_value={"weight": "tensor"})
        fake_torch = ModuleType("torch")
        fake_torch.load = load

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "model.pth"
            checkpoint_path.write_bytes(b"placeholder")

            with patch.dict("sys.modules", {"torch": fake_torch}):
                checkpoint = storage.load_checkpoint(str(checkpoint_path))

        self.assertEqual(checkpoint, {"weight": "tensor"})
        self.assertEqual(
            load.call_args.kwargs,
            {"map_location": "cpu", "weights_only": True},
        )

    def test_checkpoint_load_rejects_non_dictionary_payloads(self):
        fake_torch = ModuleType("torch")
        fake_torch.load = Mock(return_value=["not", "a", "state", "dict"])

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "model.pth"
            checkpoint_path.write_bytes(b"placeholder")

            with patch.dict("sys.modules", {"torch": fake_torch}):
                with self.assertRaisesRegex(ValueError, "state dictionary"):
                    storage.load_checkpoint(str(checkpoint_path))


if __name__ == "__main__":
    unittest.main()
