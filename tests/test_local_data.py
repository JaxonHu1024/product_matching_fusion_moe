"""Regression tests for local dataset manifest and image-path constraints."""

import tempfile
import unittest
from pathlib import Path

from utils.local_data import (
    LocalDataError,
    read_local_manifest,
    resolve_image_path,
    row_error,
)


class LocalDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.query_image = self.images / "nested" / "query.jpg"
        self.query_image.parent.mkdir()
        self.query_image.write_bytes(b"not-an-image")
        self.recall_image = self.images / "recall.jpg"
        self.recall_image.write_bytes(b"not-an-image")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_reads_local_csv_manifest(self):
        manifest = self.root / "pairs.csv"
        manifest.write_text(
            "label,query_image,recall_image\n"
            "1,nested/query.jpg,recall.jpg\n",
            encoding="utf-8",
        )

        manifest_path, header, rows = read_local_manifest(
            manifest,
            minimum_columns=3,
        )

        self.assertEqual(manifest_path, manifest.resolve())
        self.assertEqual(header, ["label", "query_image", "recall_image"])
        self.assertEqual(rows, [["1", "nested/query.jpg", "recall.jpg"]])

    def test_reads_local_tsv_manifest(self):
        manifest = self.root / "pairs.tsv"
        manifest.write_text(
            "label\tquery_image\trecall_image\n"
            "1\tnested/query.jpg\trecall.jpg\n",
            encoding="utf-8",
        )

        _, _, rows = read_local_manifest(manifest, minimum_columns=3)

        self.assertEqual(rows, [["1", "nested/query.jpg", "recall.jpg"]])

    def test_resolves_relative_image_inside_image_root(self):
        manifest = self.root / "pairs.csv"
        manifest.write_text("label\n1\n", encoding="utf-8")

        resolved = resolve_image_path(
            "nested/query.jpg",
            manifest_path=manifest,
            image_root=self.images,
        )

        self.assertEqual(resolved, self.query_image.resolve())

    def test_resolves_absolute_image_path(self):
        manifest = self.root / "pairs.csv"
        manifest.write_text("label\n1\n", encoding="utf-8")

        resolved = resolve_image_path(
            self.recall_image,
            manifest_path=manifest,
            image_root=self.images,
        )

        self.assertEqual(resolved, self.recall_image.resolve())

    def test_rejects_uri_image_reference(self):
        manifest = self.root / "pairs.csv"
        manifest.write_text("label\n1\n", encoding="utf-8")

        with self.assertRaisesRegex(LocalDataError, "local filesystem path"):
            resolve_image_path(
                "https://example.com/image.jpg",
                manifest_path=manifest,
                image_root=self.images,
            )

    def test_rejects_relative_path_escape(self):
        manifest = self.root / "pairs.csv"
        manifest.write_text("label\n1\n", encoding="utf-8")

        with self.assertRaisesRegex(LocalDataError, "stay inside"):
            resolve_image_path(
                "../outside.jpg",
                manifest_path=manifest,
                image_root=self.images,
            )

    def test_rejects_symbolic_link_that_escapes_image_root(self):
        manifest = self.root / "pairs.csv"
        manifest.write_text("label\n1\n", encoding="utf-8")
        outside_image = self.root / "outside.jpg"
        outside_image.write_bytes(b"not-an-image")
        link_path = self.images / "escape.jpg"

        try:
            link_path.symlink_to(outside_image)
        except (NotImplementedError, OSError):
            self.skipTest("symbolic links are not available in this environment")

        with self.assertRaisesRegex(LocalDataError, "stay inside"):
            resolve_image_path(
                "escape.jpg",
                manifest_path=manifest,
                image_root=self.images,
            )

    def test_rejects_manifest_without_supported_extension(self):
        manifest = self.root / "pairs.txt"
        manifest.write_text("label\n1\n", encoding="utf-8")

        with self.assertRaisesRegex(LocalDataError, "csv or .tsv"):
            read_local_manifest(manifest)

    def test_row_error_does_not_include_underlying_path(self):
        error = row_error(
            7,
            "query_image",
            LocalDataError("/private/input/image.jpg"),
        )

        self.assertEqual(
            str(error),
            "invalid dataset manifest row 7, field query_image",
        )
        self.assertNotIn("/private/input", str(error))


if __name__ == "__main__":
    unittest.main()
