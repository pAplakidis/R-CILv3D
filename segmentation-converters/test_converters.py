"""Temporary-fixture tests for standalone segmentation converters."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from converter_common import (  # noqa: E402
    A2D2_MAPPING,
    ConverterError,
    discover_pairs,
    load_a2d2_mapping,
    run_kitti360,
    run_comma,
    validate_label,
)


class ConverterTests(unittest.TestCase):
    def make_comma_root(self, directory: Path, size: tuple[int, int] = (8, 1)) -> Path:
        root = directory / "source"
        (root / "imgs").mkdir(parents=True)
        (root / "masks").mkdir()
        Image.new("RGB", size, (1, 2, 3)).save(root / "imgs" / "frame.png")
        pixels = np.array([
            [0x40, 0x20, 0x20, 255], [0xFF, 0x00, 0x00, 255],
            [0x80, 0x80, 0x60, 255], [0x00, 0xFF, 0x66, 255],
            [0xCC, 0x00, 0xFF, 255], [0x00, 0xCC, 0xFF, 255],
            [0x01, 0x02, 0x03, 255], [0xFF, 0x00, 0x00, 10],
        ], dtype=np.uint8).reshape(1, 8, 4)
        Image.fromarray(pixels, "RGBA").save(root / "masks" / "frame.png")
        return root

    def test_comma_exact_colors_unknown_and_transparent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_comma_root(base)
            output = base / "output"
            self.assertEqual(0, run_comma(["--source-root", str(root), "--output-root", str(output)]))
            values = validate_label(output / "masks" / "frame.png")
            np.testing.assert_array_equal(values, np.array([[7, 34, 0, 26, 1, 0, 255, 255]], dtype=np.uint8))
            manifest = (output / "manifest.jsonl").read_text(encoding="utf-8")
            self.assertIn('"unknown_color_pixels": 1', manifest)
            self.assertIn('"transparent_pixels": 1', manifest)

    def test_pair_discovery_reports_both_missing_directions(self) -> None:
        pairs, skipped = discover_pairs(
            [("set/a", Path("rgb-a.png")), ("set/b", Path("rgb-b.png"))],
            [("set/b", Path("mask-b.png")), ("set/c", Path("mask-c.png"))],
        )
        self.assertEqual(["set/b"], [pair.key for pair in pairs])
        self.assertEqual({"missing-mask", "missing-rgb"}, {record["reason"] for record in skipped})

    def test_skip_unpaired_records_missing_counterpart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_comma_root(base)
            Image.new("RGB", (8, 1)).save(root / "imgs" / "rgb-only.png")
            output = base / "output"
            args = ["--source-root", str(root), "--output-root", str(output)]
            self.assertEqual(2, run_comma(args))
            self.assertEqual(0, run_comma([*args, "--skip-unpaired"]))
            manifest = (output / "manifest.jsonl").read_text(encoding="utf-8")
            self.assertIn('"reason": "missing-mask"', manifest)

    def test_dimension_mismatch_fails_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_comma_root(base, (7, 1))
            output = base / "output"
            self.assertEqual(2, run_comma(["--source-root", str(root), "--output-root", str(output)]))
            self.assertFalse(output.exists())

    def test_missing_selected_directory_and_manifest_collision_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            missing_root = base / "missing"
            missing_root.mkdir()
            self.assertEqual(2, run_comma([
                "--source-root", str(missing_root), "--output-root", str(base / "out"),
            ]))

            root = self.make_comma_root(base)
            output = base / "output"
            self.assertEqual(2, run_comma([
                "--source-root", str(root), "--output-root", str(output),
                "--manifest", str(output / "masks" / "frame.png"),
            ]))
            self.assertFalse(output.exists())

    def test_label_validator_accepts_ignore_and_rejects_rgb_or_bad_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            valid = directory / "valid.png"
            Image.fromarray(np.array([[0, 34, 255]], dtype=np.uint8), "L").save(valid)
            np.testing.assert_array_equal(validate_label(valid), [[0, 34, 255]])
            palette = directory / "palette.png"
            palette_image = Image.fromarray(np.array([[0, 34, 255]], dtype=np.uint8), "P")
            palette_image.putpalette([component for value in range(256) for component in (value, value, value)])
            palette_image.save(palette)
            np.testing.assert_array_equal(validate_label(palette), [[0, 34, 255]])
            rgb = directory / "rgb.png"
            Image.new("RGB", (1, 1)).save(rgb)
            with self.assertRaises(ConverterError):
                validate_label(rgb)
            invalid = directory / "invalid.png"
            Image.fromarray(np.array([[35]], dtype=np.uint8), "L").save(invalid)
            with self.assertRaises(ConverterError):
                validate_label(invalid)

    def test_existing_output_is_reused_and_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_comma_root(base)
            output = base / "output"
            args = ["--source-root", str(root), "--output-root", str(output)]
            self.assertEqual(0, run_comma(args))
            self.assertEqual(0, run_comma(args))
            Image.fromarray(np.zeros((1, 8), dtype=np.uint8), "L").save(output / "masks" / "frame.png")
            self.assertEqual(2, run_comma(args))

    def test_a2d2_class_list_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            class_list = Path(temporary) / "class_list.json"
            class_list.write_text('{"Car 1": "#ff0000"}', encoding="utf-8")
            with self.assertRaisesRegex(ConverterError, "mapping mismatch"):
                load_a2d2_mapping(class_list)

    def test_a2d2_class_list_uses_color_to_name_format(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            class_list = Path(temporary) / "class_list.json"
            payload = {
                f"#{index:06x}": name
                for index, name in enumerate(A2D2_MAPPING, start=1)
            }
            class_list.write_text(__import__("json").dumps(payload), encoding="utf-8")
            mapping = load_a2d2_mapping(class_list)
            self.assertEqual(
                {color: A2D2_MAPPING[name] for color, name in payload.items()},
                mapping,
            )

    def make_kitti360_root(self, base: Path, missing_rgb: bool = False) -> Path:
        root = base / "kitti360"
        drive, frame = "2013_05_28_drive_0000_sync", "0000000000"
        lists = root / "data_2d_semantics" / "train"
        rgb = root / "data_2d_raw" / drive / "image_00" / "data_rect"
        semantic = lists / drive / "image_00" / "semantic"
        lists.mkdir(parents=True); rgb.mkdir(parents=True); semantic.mkdir(parents=True)
        (lists / "2013_05_28_drive_train_frames.txt").write_text(
            f"data_2d_raw/{drive}/image_00/data_rect/{frame}.png data_2d_semantics/train/{drive}/image_00/semantic/{frame}.png\n",
            encoding="utf-8",
        )
        (lists / "2013_05_28_drive_val_frames.txt").write_text("", encoding="utf-8")
        if not missing_rgb:
            Image.new("RGB", (14, 1)).save(rgb / f"{frame}.png")
        Image.fromarray(np.array([[0, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 255]], dtype=np.uint8), "L").save(
            semantic / f"{frame}.png"
        )
        return root

    def test_kitti360_converts_official_list_entries_and_ignored_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_kitti360_root(base)
            output = base / "output"
            self.assertEqual(0, run_kitti360(["--source-root", str(root), "--output-root", str(output), "--partitions", "train"]))
            values = validate_label(output / "data_2d_semantics" / "train" / "2013_05_28_drive_0000_sync" / "image_00" / "semantic" / "0000000000.png")
            np.testing.assert_array_equal(values, [[0, 33, 11, 13, 16, 17, 255, 255, 255, 255, 255, 255, 255, 255]])
            manifest = (output / "manifest.jsonl").read_text(encoding="utf-8")
            self.assertIn('"mapping_version": "kitti360-labelids-policy-v1"', manifest)
            self.assertIn('"source_ignored_pixels": 8', manifest)

    def test_kitti360_missing_rgb_is_strict_or_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_kitti360_root(base, missing_rgb=True)
            output = base / "output"
            args = ["--source-root", str(root), "--output-root", str(output), "--partitions", "train"]
            self.assertEqual(2, run_kitti360(args))
            self.assertEqual(0, run_kitti360([*args, "--skip-unpaired"]))
            self.assertIn('"reason": "missing-rgb"', (output / "manifest.jsonl").read_text(encoding="utf-8"))

    def test_kitti360_unknown_source_id_fails_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_kitti360_root(base)
            mask = root / "data_2d_semantics" / "train" / "2013_05_28_drive_0000_sync" / "image_00" / "semantic" / "0000000000.png"
            Image.fromarray(np.full((1, 14), 45, dtype=np.uint8), "L").save(mask)
            output = base / "output"
            self.assertEqual(2, run_kitti360(["--source-root", str(root), "--output-root", str(output), "--partitions", "train"]))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
