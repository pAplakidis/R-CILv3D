"""CPU-only integration tests. Run after applying dataset patch in R-CILv3D.

python -m unittest sim_to_real.tests.test_scp_diff_integration -v
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from sim_to_real import IntegratedSegmentationDataset, SegmentationSource
from sim_to_real.scp_diff_data import (
    as_scp_diff_sample, indexed_splits, official_or_hash_split, CONTROL_LUT,
)
from sim_to_real.scp_diff_metrics import labels_to_train_ids
from sim_to_real.scp_diff_model import build_joint_mean_std


class SCPDiffIntegrationTests(unittest.TestCase):
    def test_native_viewer_and_scp_training_modes_preserve_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / 'leftImg8bit/train/demo'
            labels = root / 'gtFine/train/demo'
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            frame = 'demo_000000_000000'
            Image.new('RGB', (32, 16), (90, 130, 170)).save(images / f'{frame}_leftImg8bit.png')
            mask = np.full((16, 32), 7, dtype=np.uint8)
            mask[0, 0] = 255
            Image.fromarray(mask).save(labels / f'{frame}_gtFine_labelIds.png')
            source = SegmentationSource('cityscapes', root, name='small', splits=('train',))
            kwargs = {'image_size': (16, 32), 'cache_dir': root / 'cache'}
            native = IntegratedSegmentationDataset([source], **kwargs)[0]
            self.assertEqual(set(native), {'image', 'label', 'valid_mask', 'name', 'metadata'})
            self.assertEqual(native['label'].shape, (1, 16, 32))
            scp_dataset = IntegratedSegmentationDataset([source], output_format='scp_diff', **kwargs)
            scp = scp_dataset[0]
            self.assertEqual(scp['jpg'].shape, (16, 32, 3))
            self.assertEqual(scp['hint'].shape, (16, 32, 3))
            self.assertEqual(scp['label'].shape, (1, 16, 32))
            self.assertEqual(scp['txt'], '')
            self.assertTrue(torch.allclose(native['image'], scp['image']))
            self.assertEqual(scp['hint'][0, 0].tolist(), [0., 0., 0.])
            self.assertTrue(torch.allclose(scp['hint'][1, 1], torch.tensor(CONTROL_LUT[7].copy()).float()/255))
            self.assertEqual(indexed_splits(scp_dataset), {'train': [0], 'val': []})

    def test_undocumented_train_folder_is_not_an_official_waymo_val_split(self):
        raw = {'dataset': 'waymo', 'kind': 'waymo', 'key': 'waymo/train/city/img01'}
        sp, provenance = official_or_hash_split(raw)
        self.assertIn(sp, ('train', 'val'))
        self.assertEqual(provenance, 'hash')
        city = {'dataset': 'cityscapes', 'kind': 'cityscapes', 'key': 'cityscapes/val/demo/frame'}
        self.assertEqual(official_or_hash_split(city), ('val', 'official'))
        self.assertEqual(official_or_hash_split(raw), (sp, provenance))

    def test_raw_label_ids_are_not_train_ids(self):
        raw = np.array([[7, 8, 26, 34, 255]], dtype=np.uint8)
        self.assertEqual(labels_to_train_ids(raw).tolist(), [[0, 1, 13, 255, 255]])

    def test_joint_prior_and_zero_count_spatial_fallback(self):
        spatial = {'mean': np.full((4, 2, 2), 3., dtype=np.float32),
                   'std': np.full((4, 2, 2), 2., dtype=np.float32)}
        joint = {'mean': np.zeros((256, 4, 2, 2), dtype=np.float32),
                 'std': np.zeros((256, 4, 2, 2), dtype=np.float32),
                 'count': np.zeros((256, 1, 2, 2), dtype=np.float32)}
        joint['mean'][7, :, 0, 0] = 9.
        joint['std'][7, :, 0, 0] = 5.
        joint['count'][7, :, 0, 0] = 1.
        ids = torch.tensor([[7, 7, 34, 34], [7, 7, 34, 34],
                            [34, 34, 34, 34], [34, 34, 34, 34]], dtype=torch.long)
        mean, std = build_joint_mean_std(ids, {'spatial': spatial, 'joint': joint},
                                         (2, 2), torch.device('cpu'))
        self.assertEqual(mean.shape, (1, 4, 2, 2))
        self.assertEqual(mean[0, 0, 0, 0].item(), 9.)
        self.assertEqual(std[0, 0, 0, 0].item(), 5.)
        self.assertEqual(mean[0, 0, 0, 1].item(), 3.)
        self.assertEqual(std[0, 0, 0, 1].item(), 2.)


if __name__ == '__main__':
    unittest.main()
