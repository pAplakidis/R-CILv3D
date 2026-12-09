"""SCP-Diff model loading and single-image, prompt-free joint-prior DDIM inference.

Uses the official ControlLDM, DDIMSampler and published prior file schema.
No reliance on the broken/experimental test_scp_diff.py entrypoint.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .scp_diff_openclip4_compat import patch_openclip_text_encoder

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLKIT_ROOT = REPO_ROOT / 'sim_to_real' / 'models' / 'SCP-Diff-Toolkit'
DEFAULT_WEIGHTS_DIR = REPO_ROOT / 'sim_to_real' / 'checkpoints' / 'SCP-Diff' / 'cityscapes'
DEFAULT_WEIGHTS = DEFAULT_WEIGHTS_DIR / 'cityscapes.ckpt'
DEFAULT_MODEL_CONFIG = TOOLKIT_ROOT / 'models' / 'cldm_v21.yaml'
STAT_SUFFIXES = {
    'spatial': '_spatial_mean_std.npy',
    'categorical': '_categorical_mean_std.npy',
    'joint': '_spatial_class_mean_std.npy',
}


def vendor_imports() -> tuple[Any, Any]:
    if not TOOLKIT_ROOT.joinpath('cldm', 'model.py').is_file():
        raise FileNotFoundError(
            f'Missing SCP-Diff submodule at {TOOLKIT_ROOT}. '
            'Run: git submodule update --init --recursive')
    if str(TOOLKIT_ROOT) not in sys.path:
        sys.path.insert(0, str(TOOLKIT_ROOT))
    from cldm.model import create_model
    from cldm.ddim_hacked import DDIMSampler
    return create_model, DDIMSampler


@contextmanager
def disable_openclip_downloads():
    """The official checkpoint contains text encoder weights; avoid HF fetch."""
    import open_clip
    original = open_clip.create_model_and_transforms

    def no_download(*args: Any, **kwargs: Any):
        kwargs['pretrained'] = None
        return original(*args, **kwargs)

    open_clip.create_model_and_transforms = no_download
    try:
        yield
    finally:
        open_clip.create_model_and_transforms = original


def load_model(weights_path: str | Path = DEFAULT_WEIGHTS,
               config_path: str | Path = DEFAULT_MODEL_CONFIG,
               device: str | torch.device = 'cuda',
               *, sd_locked: bool = True, learning_rate: float = 1e-5):
    """Load official .ckpt or this project's full .pt training checkpoint."""
    weights_path, config_path = Path(weights_path), Path(config_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f'Model weights not found: {weights_path}')
    if not config_path.is_file():
        raise FileNotFoundError(f'SCP-Diff config not found: {config_path}')
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for practical SCP-Diff inference')
    create_model, _ = vendor_imports()
    with disable_openclip_downloads():
        model = create_model(str(config_path))
    # Only open checkpoint files from a trusted source (torch.load uses pickle).
    data = torch.load(weights_path, map_location='cpu', weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f'Unsupported SCP-Diff checkpoint payload: {type(data)}')
    state_dict = data.get('model_state', data.get('state_dict', data))
    model.load_state_dict(state_dict, strict=True)
    del data, state_dict
    model.learning_rate = learning_rate
    model.sd_locked = sd_locked
    model.only_mid_control = False

    model = model.to(device)
    if hasattr(model.cond_stage_model, "device"):
        model.cond_stage_model.device = str(device)
    patch_openclip_text_encoder(model)
    return model

def load_priors(
    stats_dir: str | Path = DEFAULT_WEIGHTS_DIR,
    prefix: str = "cityscapes_hr",
) -> dict[str, dict]:
    """Load official SCP-Diff prior statistics."""
    result = {}

    for key, suffix in STAT_SUFFIXES.items():
        file = Path(stats_dir) / f"{prefix}{suffix}"

        if not file.is_file():
            raise FileNotFoundError(
                f"Missing SCP-Diff statistics: {file}"
            )

        # Only load trusted .npy files (NumPy pickle format).
        stats = np.load(file, allow_pickle=True).item()

        if not isinstance(stats, dict):
            raise ValueError(f"Invalid {key} prior data: {file}")

        if key == "categorical":
            valid = all(
                isinstance(class_stats, dict)
                and {"mean", "std"} <= class_stats.keys()
                for class_stats in stats.values()
            ) and bool(stats)
        else:
            required = (
                {"mean", "std", "count"}
                if key == "joint"
                else {"mean", "std"}
            )
            valid = required <= stats.keys()

        if not valid:
            raise ValueError(f"Invalid {key} prior data: {file}")

        result[key] = stats

    return result


def _resize_map(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def build_joint_mean_std(ids: torch.Tensor, priors: dict[str, Any],
                         latent_shape: tuple[int, int],
                         device: torch.device,
                         *, allow_resize: bool = False,
                         kind: str = 'joint') -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble a per-class spatial Gaussian with zero-count fallback.

    `ids` is raw Cityscapes ID [H,W]; output is [1,4,h,w].
    Resizing learned statistics deviates from the paper; opt in explicitly.
    """
    if kind not in {'joint', 'spatial', 'normal'}:
        raise ValueError('prior kind must be joint, spatial or normal')
    if kind == 'normal':
        return torch.zeros((1, 4, *latent_shape), device=device), torch.ones((1, 4, *latent_shape), device=device)
    spatial = priors['spatial']
    base_mean = torch.as_tensor(spatial['mean'], device=device, dtype=torch.float32)
    base_std = torch.as_tensor(spatial['std'], device=device, dtype=torch.float32)
    if base_mean.ndim == 3: base_mean = base_mean.unsqueeze(0)
    if base_std.ndim == 3: base_std = base_std.unsqueeze(0)
    if base_mean.shape[-2:] != latent_shape and not allow_resize:
        raise ValueError(
            f'Published prior is {tuple(base_mean.shape[-2:])} latent pixels, '
            f'but input requires {latent_shape}; use 512x1024 or enable '
            'experimental prior resizing (not paper-equivalent).')
    base_mean = _resize_map(base_mean, latent_shape)
    base_std = _resize_map(base_std, latent_shape).clamp_min(0)
    if kind == 'spatial':
        return base_mean, base_std

    joint = priors['joint']
    label_small = F.interpolate(ids[None, None].float().to(device),
                                size=latent_shape, mode='nearest')[0, 0].long()
    mean, std = base_mean.clone(), base_std.clone()
    for class_id in torch.unique(label_small).tolist():
        class_id = int(class_id)
        # Data is indexed by raw 0..255 ID (255 ignore), not train IDs.
        try:
            count_src = torch.as_tensor(joint['count'][class_id], device=device, dtype=torch.float32)
            mean_src = torch.as_tensor(joint['mean'][class_id], device=device, dtype=torch.float32)
            std_src = torch.as_tensor(joint['std'][class_id], device=device, dtype=torch.float32)
        except (IndexError, KeyError):
            continue
        if count_src.ndim == 3: count_src = count_src.unsqueeze(0)
        if mean_src.ndim == 3: mean_src = mean_src.unsqueeze(0)
        if std_src.ndim == 3: std_src = std_src.unsqueeze(0)
        if count_src.shape[-2:] != latent_shape and not allow_resize:
            raise ValueError('Joint prior resolution mismatch; use the pretrained resolution')
        # Nearest preserves count=0 regions that must fall back to spatial.
        count_src = F.interpolate(count_src, size=latent_shape, mode='nearest') if count_src.shape[-2:] != latent_shape else count_src
        mean_src = _resize_map(mean_src, latent_shape)
        std_src = _resize_map(std_src, latent_shape)
        select = (label_small == class_id)[None, None] & (count_src > 0)
        mean = torch.where(select, mean_src, mean)
        std = torch.where(select, std_src, std)
    return mean, std.clamp_min(0)


@dataclass(frozen=True)
class SamplingOptions:
    seed: int = 4
    ddim_steps: int = 20
    diffusion_t: int = 799
    prior_kind: str = 'joint'
    control_strength: float = 1.0
    prior_mean_strength: float = 1.0
    prior_std_scale: float = 1.0
    noise_scale: float = 1.0
    latent_shift: tuple[float, float, float, float] = (0., 0., 0., 0.)
    allow_prior_resize: bool = False


def generate_one(model: Any, sample: dict[str, Any], priors: dict[str, Any],
                 options: SamplingOptions) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate uint8 RGB from a single semantic mask; never use reference RGB.

    A fixed seed controls both sampled Gaussian prior and q_sample noise.
    For exact DDIM trajectory alignment, q-sample at the nearest available
    DDIM timestep (may differ slightly from requested diffusion_t).
    """
    if not (1 <= options.ddim_steps <= 1000):
        raise ValueError('ddim_steps must be 1..1000')
    if not (0 <= options.diffusion_t <= 999):
        raise ValueError('diffusion_t must be 0..999')
    if options.prior_kind == 'normal' and options.diffusion_t != 999:
        raise ValueError('For normal prior set diffusion_t=999')
    image, labels = sample['image'], sample['label']
    if labels.ndim != 3 or labels.shape[0] != 1:
        raise ValueError('Expected native single-frame labels 1HW')
    H, W = labels.shape[-2:]
    if H % 8 or W % 8:
        raise ValueError('SCP-Diff height and width must be multiples of 8')
    _, DDIMSampler = vendor_imports()
    device = next(model.parameters()).device
    # Keep local generator for prior noise; DDIM is deterministic when eta=0.
    generator = torch.Generator(device=device)
    generator.manual_seed(options.seed)
    sampler = DDIMSampler(model)
    sampler.make_schedule(ddim_num_steps=options.ddim_steps, ddim_eta=0.0, verbose=False)
    steps = np.asarray(sampler.ddim_timesteps)
    if options.diffusion_t == 999:
        start_index = len(steps) - 1
    else:
        start_index = int(np.argmin(np.abs(steps.astype(np.int64) - options.diffusion_t)))
    actual_t = int(steps[start_index])
    with torch.inference_mode():
        ids = labels[0]
        mean, std = build_joint_mean_std(ids, priors, (H // 8, W // 8), device,
                                         allow_resize=options.allow_prior_resize,
                                         kind=options.prior_kind)
        rand = torch.randn(mean.shape, generator=generator, device=device)
        shifts = torch.tensor(options.latent_shift, device=device, dtype=mean.dtype)[None, :, None, None]
        x0 = mean * options.prior_mean_strength + rand * std * options.prior_std_scale + shifts
        noise = torch.randn(x0.shape, generator=generator, device=device, dtype=x0.dtype)
        # The spatial prior is q-sampled before denoising; the normal baseline is pure Gaussian.
        if options.prior_kind == 'normal':
            x_t = noise * options.noise_scale
        else:
            t = torch.full((1,), actual_t, device=device, dtype=torch.long)
            x_t = model.q_sample(x_start=x0, t=t, noise=noise * options.noise_scale)
        if 'hint' in sample:
            hint = sample['hint'].to(device).float().permute(2, 0, 1).unsqueeze(0)
        else:
            from .scp_diff_data import control_from_sample
            hint = torch.from_numpy(control_from_sample(sample).copy()).to(device).float().permute(2, 0, 1)[None] / 255
        # No user text prompt. CLIP receives the EMPTY caption expected by the
        # pretrained Stable Diffusion backbone; classifier-free guidance is omitted.
        empty = model.get_learned_conditioning([''])
        condition = {'c_concat': [hint], 'c_crossattn': [empty]}
        model.control_scales = [options.control_strength] * 13
        samples, _ = sampler.ddim_sampling(
            condition, (1, 4, H // 8, W // 8), x_T=x_t,
            timesteps=start_index + 2, unconditional_guidance_scale=1.0,
            unconditional_conditioning=None,
        )
        out = model.decode_first_stage(samples)[0].float().permute(1, 2, 0)
        rgb = (out.clamp(-1, 1).add(1).mul(127.5).round().byte().cpu().numpy())
    metadata = {'seed': options.seed, 'requested_t': options.diffusion_t,
                'effective_t': actual_t, 'ddim_steps': options.ddim_steps,
                'ddim_steps_used': start_index + 1, 'prior': options.prior_kind,
                'prompt': '', 'latent_shift': list(options.latent_shift),
                'control_strength': options.control_strength,
                'prior_mean_strength': options.prior_mean_strength,
                'prior_std_scale': options.prior_std_scale, 'noise_scale': options.noise_scale,
                'prior_resized': options.allow_prior_resize}
    return rgb, metadata
