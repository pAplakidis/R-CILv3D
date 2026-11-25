from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from sim_to_real import IntegratedSegmentationDataset, SegmentationSource
from sim_to_real import config
from sim_to_real.integrated_segmentation_dataset import DatasetError
from sim_to_real.segmentation_viewer import RAW_ID_COLORS, colorize_raw_ids
from sim_to_real.util.segmentation.discovery import default_sources
from sim_to_real.util.segmentation.labels import A2D2_NAMES, LabelError, convert_kitti360_mask, labels_to_one_hot


class IntegratedSegmentationDatasetTests(unittest.TestCase):
    def test_default_sources_use_configured_roots_and_kitti_cameras(self) -> None:
        sources = {source.source_name: source for source in default_sources()}
        self.assertEqual(sources["comma10k"].root, config.COMMA10K_PATH)
        self.assertEqual(sources["a2d2"].root, config.AUDI_A2D2_PATH)
        self.assertEqual(sources["cityscapes"].root, config.CITYSCAPES_PATH)
        self.assertEqual(sources["waymo"].root, config.WAYMO_PATH)
        self.assertEqual(sources["kitti360"].root, config.KITTI360_PATH)
        self.assertEqual(sources["kitti360"].cameras, config.KITTI360_CAMERAS)

    def test_viewer_palette_colorizes_raw_ids_and_ignore(self) -> None:
        labels = np.array([[7, 34, 255]], dtype=np.uint8)
        rendered = colorize_raw_ids(labels)
        self.assertEqual(rendered.dtype, np.uint8)
        self.assertEqual(rendered.tolist(), [[list(RAW_ID_COLORS[7]), list(RAW_ID_COLORS[34]), list(RAW_ID_COLORS[255])]])

    def make_comma(self, base: Path, extra_rgb: bool = False) -> Path:
        root = base / "comma"
        (root / "imgs").mkdir(parents=True)
        (root / "masks").mkdir()
        Image.new("RGB", (8, 1), (4, 5, 6)).save(root / "imgs" / "frame.png")
        rgba = np.array([[
            [0x40, 0x20, 0x20, 255], [0xFF, 0x00, 0x00, 255], [0x80, 0x80, 0x60, 255],
            [0x00, 0xFF, 0x66, 255], [0xCC, 0x00, 0xFF, 255], [0x00, 0xCC, 0xFF, 255],
            [1, 2, 3, 255], [0xFF, 0, 0, 10],
        ]], dtype=np.uint8)
        Image.fromarray(rgba, "RGBA").save(root / "masks" / "frame.png")
        if extra_rgb:
            Image.new("RGB", (8, 1)).save(root / "imgs" / "rgb-only.png")
        return root

    def comma_source(self, root: Path) -> SegmentationSource:
        return SegmentationSource("comma", root, name="comma")

    def test_init_and_cache_load_never_open_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_comma(Path(temporary))
            cache = Path(temporary) / "cache"
            original_open = Image.open
            calls = 0

            def counted(*args, **kwargs):
                nonlocal calls
                calls += 1
                return original_open(*args, **kwargs)

            with patch("PIL.Image.open", side_effect=counted):
                first = IntegratedSegmentationDataset([self.comma_source(root)], cache_dir=cache)
                self.assertEqual(len(first), 1)
                warm = IntegratedSegmentationDataset([self.comma_source(root)], cache_dir=cache)
                self.assertEqual(len(warm), 1)
            self.assertEqual(calls, 0)

    def test_strict_pairing_and_skip_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_comma(Path(temporary), extra_rgb=True)
            with self.assertRaisesRegex(DatasetError, "missing-mask"):
                IntegratedSegmentationDataset([self.comma_source(root)], cache_dir=Path(temporary) / "cache")
            dataset = IntegratedSegmentationDataset([self.comma_source(root)], skip_unpaired=True,
                                                    cache_dir=Path(temporary) / "cache")
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.skipped[0]["reason"], "missing-mask")

    def test_equal_counts_with_different_keys_raise(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_comma(Path(temporary))
            (root / "masks" / "frame.png").unlink()
            Image.fromarray(np.zeros((1, 8), dtype=np.uint8), "L").save(root / "masks" / "other.png")
            with self.assertRaisesRegex(DatasetError, "missing-mask=1, missing-rgb=1"):
                IntegratedSegmentationDataset([self.comma_source(root)])

    def test_lazy_comma_conversion_identity_and_loader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_comma(Path(temporary))
            dataset = IntegratedSegmentationDataset([self.comma_source(root)], image_size=(2, 8), horizontal_flip=True)
            sample = dataset[0]
            self.assertEqual(sample["image"].shape, (3, 2, 8))
            self.assertEqual(sample["image"].dtype, torch.float32)
            self.assertGreaterEqual(float(sample["image"].min()), -1.0)
            self.assertLessEqual(float(sample["image"].max()), 1.0)
            self.assertEqual(sample["label"].shape, (1, 2, 8))
            self.assertEqual(sample["label"].dtype, torch.int64)
            self.assertEqual(set(sample["label"].unique().tolist()), {0, 1, 7, 26, 34, 255})
            self.assertFalse(bool(sample["valid_mask"][sample["label"] == 255].any()))
            batch = next(iter(DataLoader(dataset, batch_size=1)))
            self.assertEqual(batch["image"].shape, (1, 3, 2, 8))

    def test_identity_mask_preserves_ignore_255(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "city"
            image_dir = root / "leftImg8bit_trainvaltest" / "leftImg8bit" / "train" / "city"
            mask_dir = root / "gtFine_trainvaltest" / "gtFine" / "train" / "city"
            image_dir.mkdir(parents=True); mask_dir.mkdir(parents=True)
            Image.new("RGB", (2, 1)).save(image_dir / "city_000_leftImg8bit.png")
            Image.fromarray(np.array([[7, 255]], dtype=np.uint8), "L").save(mask_dir / "city_000_gtFine_labelIds.png")
            source = SegmentationSource("cityscapes", root, name="city", splits=("train",))
            sample = IntegratedSegmentationDataset([source], image_size=(1, 2))[0]
            self.assertEqual(sample["label"].tolist(), [[[7, 255]]])
            self.assertEqual(sample["valid_mask"].tolist(), [[[True, False]]])

    def test_one_hot_preserves_batch_channel_order_and_ignore(self) -> None:
        labels = torch.tensor([[[[7, 255]]]], dtype=torch.int64)
        one_hot = labels_to_one_hot(labels)
        self.assertEqual(one_hot.shape, (1, 35, 1, 2))
        self.assertEqual(float(one_hot[0, 7, 0, 0]), 1.0)
        self.assertEqual(float(one_hot[..., 1].sum()), 0.0)

    def make_a2d2(self, base: Path, frames: tuple[int, ...] = (0, 1, 2), timestamps: tuple[int, ...] = (1, 2, 3)) -> Path:
        root = base / "a2d2"
        camera = root / "scene" / "camera" / "cam_front"
        labels = root / "scene" / "label" / "cam_front"
        camera.mkdir(parents=True); labels.mkdir(parents=True)
        colors = {f"#{index:06x}": name for index, name in enumerate(A2D2_NAMES, 1)}
        (root / "class_list.json").write_text(json.dumps(colors), encoding="utf-8")
        car_color = next(color for color, name in colors.items() if name == "Car 1")
        rgb = tuple(int(car_color[index:index + 2], 16) for index in (1, 3, 5))
        for frame, timestamp in zip(frames, timestamps):
            stem = f"100_camera_cam_{frame:06d}"
            Image.new("RGB", (3, 2), (10, 20, 30)).save(camera / f"{stem}.png")
            (camera / f"{stem}.json").write_text(json.dumps({"cam_tstamp": timestamp}), encoding="utf-8")
            Image.new("RGB", (3, 2), rgb).save(labels / f"100_label_cam_{frame:06d}.png")
        return root

    def test_a2d2_temporal_clip_and_nonconsecutive_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_a2d2(Path(temporary))
            source = SegmentationSource("a2d2", root, name="a2d2", scenes=("scene",), cameras=("cam_front",))
            dataset = IntegratedSegmentationDataset([source], mode="temporal", image_size=(4, 5), cache_dir=Path(temporary) / "cache")
            self.assertEqual(len(dataset), 1)
            sample = dataset[0]
            self.assertEqual(sample["image"].shape, (3, 3, 4, 5))
            self.assertEqual(sample["label"].shape, (3, 1, 4, 5))
            self.assertEqual(set(sample["label"].unique().tolist()), {26})
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_a2d2(Path(temporary), frames=(0, 2, 4))
            with self.assertRaisesRegex(DatasetError, "no valid clips"):
                IntegratedSegmentationDataset([SegmentationSource("a2d2", root, name="a2d2")], mode="temporal")

    def test_temporal_rejects_unsupported_and_auto_cache_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_comma(base)
            with self.assertRaisesRegex(DatasetError, "no valid clips"):
                IntegratedSegmentationDataset([self.comma_source(root)], mode="temporal")
            cache = base / "cache"
            first = IntegratedSegmentationDataset([self.comma_source(root)], cache_dir=cache)
            Image.new("RGB", (8, 1)).save(root / "imgs" / "next.png")
            Image.fromarray(np.zeros((1, 8), dtype=np.uint8), "L").save(root / "masks" / "next.png")
            refreshed = IntegratedSegmentationDataset([self.comma_source(root)], cache_dir=cache)
            self.assertEqual(len(first), 1)
            self.assertEqual(len(refreshed), 2)

    def make_kitti360(self, base: Path, missing_rgb: bool = False) -> Path:
        root = base / "kitti360"
        drive, frame = "2013_05_28_drive_0000_sync", "0000000000"
        lists = root / "data_2d_semantics" / "train"
        rgb = root / "data_2d_raw" / drive / "image_00" / "data_rect"
        semantic = lists / drive / "image_00" / "semantic"
        lists.mkdir(parents=True); rgb.mkdir(parents=True); semantic.mkdir(parents=True)
        (lists / "2013_05_28_drive_train_frames.txt").write_text(
            f"{drive}/image_00/semantic/{frame}.png\n", encoding="utf-8"
        )
        (lists / "2013_05_28_drive_val_frames.txt").write_text("", encoding="utf-8")
        if not missing_rgb:
            Image.new("RGB", (14, 1), (10, 20, 30)).save(rgb / f"{frame}.png")
        Image.fromarray(np.array([[0, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 255]], dtype=np.uint8), "L").save(
            semantic / f"{frame}.png"
        )
        return root

    def test_kitti360_is_lazy_and_maps_native_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_kitti360(Path(temporary))
            source = SegmentationSource("kitti360", root, name="kitti", splits=("train",), cameras=("00",))
            with patch("PIL.Image.open", side_effect=AssertionError("discovery decoded image")):
                dataset = IntegratedSegmentationDataset([source], image_size=(1, 14), cache_dir=Path(temporary) / "cache")
            sample = dataset[0]
            self.assertEqual(sample["label"].tolist(), [[[0, 33, 11, 13, 16, 17, 255, 255, 255, 255, 255, 255, 255, 255]]])

    def test_kitti360_label_root_uses_converted_identity_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = self.make_kitti360(base)
            converted = base / "converted"
            destination = converted / "data_2d_semantics" / "train" / "2013_05_28_drive_0000_sync" / "image_00" / "semantic"
            destination.mkdir(parents=True)
            Image.fromarray(np.array([[0, 33, 11, 13, 16, 17, 255, 255, 255, 255, 255, 255, 255, 255]], dtype=np.uint8), "L").save(
                destination / "0000000000.png"
            )
            source = SegmentationSource("kitti360", root, name="kitti", splits=("train",), label_root=converted)
            sample = IntegratedSegmentationDataset([source], image_size=(1, 14))[0]
            self.assertEqual(sample["label"].tolist(), [[[0, 33, 11, 13, 16, 17, 255, 255, 255, 255, 255, 255, 255, 255]]])

    def test_kitti360_missing_rgb_is_strict_or_skipped_and_unknown_ids_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_kitti360(Path(temporary), missing_rgb=True)
            source = SegmentationSource("kitti360", root, name="kitti", splits=("train",))
            with self.assertRaisesRegex(DatasetError, "missing-rgb"):
                IntegratedSegmentationDataset([source])
            dataset = IntegratedSegmentationDataset([source], skip_unpaired=True)
            self.assertEqual(len(dataset), 0)
            with self.assertRaisesRegex(LabelError, "unknown KITTI-360 source IDs"):
                convert_kitti360_mask(Image.fromarray(np.array([[45]], dtype=np.uint8), "L"))


if __name__ == "__main__":
    unittest.main()
