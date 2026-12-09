#!/usr/bin/env python3
"""Compute SCP-Diff prior maps on integrated TRAIN images only (no leakage).

Unlike upstream noise_prior.py this uses the integrated dataset and does not
fork/spawn GPU-using processes.  A VAE encodes the RGB frames; raw label IDs
are downsized with nearest-neighbor and used for joint prior statistics.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_to_real.train_scp_diff import load_config, build_datasets, repo_path, set_seeds
from sim_to_real.scp_diff_model import load_model


def moments(sum_: np.ndarray, squared: np.ndarray, count: np.ndarray | float):
    n = np.maximum(count, 1)
    mean = sum_ / n
    variance = np.maximum(squared / n - mean ** 2, 0.)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


@torch.inference_mode()
def compute(cfg, model, dataset, indices: list[int], max_images: int):
    device = next(model.first_stage_model.parameters()).device
    h, w = int(cfg['data']['height']) // 8, int(cfg['data']['width']) // 8
    spatial_sum = np.zeros((4, h, w), dtype=np.float64)
    spatial_sq = np.zeros_like(spatial_sum)
    joint_sum = np.zeros((256, 4, h, w), dtype=np.float64)
    joint_sq = np.zeros_like(joint_sum)
    joint_count = np.zeros((256, 1, h, w), dtype=np.float64)
    class_sum = np.zeros((256, 4), dtype=np.float64)
    class_sq = np.zeros((256, 4), dtype=np.float64)
    class_count = np.zeros((256, 1), dtype=np.float64)
    used = 0
    for idx in tqdm(indices[:max_images] if max_images > 0 else indices,
                    desc='Encoding real training images'):
        sample = dataset[idx]
        # `jpg` is [-1,1] HWC. The VAE's stochastic posterior matches the
        # upstream `get_input` latent statistics procedure.
        rgb = sample['jpg'].permute(2, 0, 1).unsqueeze(0).to(device)
        z = model.get_first_stage_encoding(model.encode_first_stage(rgb))[0]
        z_np = z.float().detach().cpu().numpy().astype(np.float64)
        mask = sample['label'][0].float().unsqueeze(0).unsqueeze(0)
        mask = F.interpolate(mask, size=(h, w), mode='nearest')[0, 0]
        mask_np = mask.numpy().astype(np.uint8)
        spatial_sum += z_np
        spatial_sq += z_np ** 2
        for c in np.unique(mask_np):
            c = int(c)
            if not (0 <= c < 256):
                raise ValueError(f'Raw label ID out of 0..255: {c}')
            select = (mask_np == c).astype(np.float64)[None]
            joint_sum[c] += z_np * select
            joint_sq[c] += z_np ** 2 * select
            joint_count[c] += select
            class_sum[c] += (z_np * select).sum((1, 2))
            class_sq[c] += (z_np ** 2 * select).sum((1, 2))
            class_count[c] += select.sum()
        used += 1
    if used < 2:
        raise ValueError('Need at least two training images for stable statistics')
    sm, ss = moments(spatial_sum, spatial_sq, used)
    jm, js = moments(joint_sum, joint_sq, joint_count)
    cm, cs = moments(class_sum, class_sq, class_count)
    spatial = {'mean': sm, 'std': ss}
    joint = {'mean': jm, 'std': js, 'count': joint_count.astype(np.float32)}
    categorical = {c: {'mean': cm[c], 'std': cs[c]}
                   for c in range(256) if class_count[c, 0] > 0}
    return spatial, categorical, joint, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=repo_path('sim_to_real/scp_diff_config.yaml'))
    parser.add_argument('--checkpoint', type=Path, default=None,
                        help='Optional fine-tuned model .pt; otherwise model.pretrained')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--prefix', type=str, default='integrated_train')
    parser.add_argument('--max-images', type=int, default=0, help='0=all train images')
    args = parser.parse_args()
    if args.max_images < 0: parser.error('--max-images must be >=0')
    if not torch.cuda.is_available(): parser.error('CUDA is required for VAE encoding')
    cfg = load_config(args.config)
    set_seeds(int(cfg['seed']))
    dataset, splits = build_datasets(cfg)
    # Keep ControlNet/CLIP/U-Net on CPU. Only the VAE is needed on GPU.
    weights = args.checkpoint or repo_path(cfg['model']['pretrained'])
    model = load_model(weights, repo_path(cfg['model']['config']), device='cpu').eval()
    model.first_stage_model.to('cuda')
    spatial, categorical, joint, count = compute(
        cfg, model, dataset, splits['train'], args.max_images)
    output = args.output_dir or repo_path('sim_to_real/checkpoints/SCP-Diff/integrated')
    output.mkdir(parents=True, exist_ok=True)
    for suffix, obj in (('_spatial_mean_std.npy', spatial),
                        ('_categorical_mean_std.npy', categorical),
                        ('_spatial_class_mean_std.npy', joint)):
        path = output / f'{args.prefix}{suffix}'
        np.save(path, obj)
        print('Saved', path)
    print(f'Statistics from {count} TRAIN images at {cfg["data"]["height"]}x{cfg["data"]["width"]}. '
          f'Use stats_dir={output}, stats_prefix={args.prefix} in viewer/trainer.')


if __name__ == '__main__':
    main()
