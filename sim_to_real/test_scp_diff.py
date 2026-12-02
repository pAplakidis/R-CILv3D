#!/usr/bin/env python3
"""GPU smoke test for SCP-Diff Cityscapes synthesis from integrated labels."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOOLKIT_ROOT = REPOSITORY_ROOT / "sim_to_real" / "models" / "SCP-Diff-Toolkit"
DEFAULT_CHECKPOINT_DIR = REPOSITORY_ROOT / "sim_to_real" / "checkpoints" / "SCP-Diff" / "cityscapes"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "sim_to_real" / "outputs" / "scp_diff"
MODEL_CONFIG = TOOLKIT_ROOT / "models" / "cldm_v21.yaml"
POSITIVE_PROMPT = "Realistic city road scenes, best quality, extremely detailed"
NEGATIVE_PROMPT = (
    "longbody, lowres, bad anatomy, bad hands, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality"
)

# Allow direct execution from any current working directory without changing packages.
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sim_to_real import IntegratedSegmentationDataset, SegmentationSource, default_sources
from sim_to_real.segmentation_viewer import RAW_ID_COLORS


CITYSCAPES_CONTROL_COLORS = {**RAW_ID_COLORS, 255: (0, 0, 0)}


def build_parser() -> argparse.ArgumentParser:
    """Build command-line interface for one configured segmentation sample."""
    default_names = tuple(source.source_name for source in default_sources())
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_argument_group("segmentation source")
    source_group.add_argument(
        "--default-source",
        choices=default_names,
        help="Use configured mounted source by name; omit --source-root only with this option.",
    )
    source_group.add_argument(
        "--source-kind",
        choices=(
            "comma",
            "a2d2",
            "bdd100k",
            "cityscapes",
            "waymo",
            "kitti360",
        ),
        help="Custom IntegratedSegmentationDataset source kind; requires --source-root.",
    )
    source_group.add_argument(
        "--source-root",
        type=Path,
        help="Custom source root. Required unless --default-source selects configured source.",
    )
    source_group.add_argument(
        "--source-name",
        help="Optional source name stored in dataset metadata (defaults to source kind/name).",
    )
    source_group.add_argument(
        "--source-split",
        dest="source_splits",
        metavar="SPLIT",
        nargs="+",
        help="Optional selected split(s), for example: --source-split train val.",
    )
    source_group.add_argument(
        "--source-label-root",
        type=Path,
        help="Converted label directory for custom sources.",
    )
    source_group.add_argument(
        "--source-manifest",
        type=Path,
        help="Optional converter JSONL manifest.",
    )
    parser.add_argument("--source-index", type=int, default=0, help="Integrated dataset sample index.")
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=(512, 1024),
        help="Output and dataset resolution H W (default: 512 1024).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory containing cityscapes.ckpt and three cityscapes_hr statistics files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated.png, reference.png, semantic_control.png, raw_label.png, metadata.json.",
    )
    parser.add_argument("--ddim-steps", type=int, default=20, help="DDIM schedule steps (default: 20).")
    parser.add_argument("--diffusion-step", type=int, default=799, help="DDPM q_sample step 0..999 (default: 799).")
    parser.add_argument("--seed", type=int, default=4, help="Random seed (default: 4).")
    parser.add_parser.add_argument(
        "--skip-unpaired",
        action="store_true",
        help="Skip incomplete RGB/converted-mask pairs.",
    )argument("--guidance-scale", type=float, default=4.0, help="Classifier-free guidance scale (default: 4.0).")

    return parser


def select_source(args: argparse.Namespace, parser: argparse.ArgumentParser) -> SegmentationSource:
    """Create source configuration from explicit CLI values or project defaults."""
    if args.default_source is not None:
        if (
            args.source_kind is not None
            or args.source_root is not None
            or args.source_label_root is not None
            or args.source_manifest is not None
        ):
            parser.error("--default-source cannot be combined with custom source paths or manifests")
        source = next(source for source in default_sources() if source.source_name == args.default_source)
        return replace(
            source,
            name=args.source_name if args.source_name is not None else source.name,
            splits=tuple(args.source_splits) if args.source_splits is not None else source.splits,
        )
    if args.source_kind is None or args.source_root is None:
        parser.error("--source-kind and --source-root are required unless --default-source is selected")
    return SegmentationSource(
        kind=args.source_kind,
        root=args.source_root,
        name=args.source_name,
        label_root=args.source_label_root,
        manifest=args.source_manifest,
        splits=tuple(args.source_splits) if args.source_splits is not None else None,
    )


def validate_arguments(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Reject invalid dimensions, timestep settings, and missing SCP-Diff files."""
    height, width = args.resolution
    if height <= 0 or width <= 0 or height % 8 or width % 8:
        parser.error("--resolution H W must be positive multiples of 8")
    if args.source_index < 0:
        parser.error("--source-index must be non-negative")
    if args.ddim_steps <= 0 or args.ddim_steps > 1000:
        parser.error("--ddim-steps must be in 1..1000")
    if not 0 <= args.diffusion_step <= 999:
        parser.error("--diffusion-step must be in 0..999")
    if args.guidance_scale < 0:
        parser.error("--guidance-scale must be non-negative")
    required = (
        MODEL_CONFIG,
        args.checkpoint_dir / "cityscapes.ckpt",
        args.checkpoint_dir / "cityscapes_hr_spatial_mean_std.npy",
        args.checkpoint_dir / "cityscapes_hr_categorical_mean_std.npy",
        args.checkpoint_dir / "cityscapes_hr_spatial_class_mean_std.npy",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("missing SCP-Diff model/statistics file(s): " + ", ".join(missing))


def load_vendor_symbols(toolkit_root: Path) -> tuple[Any, Any, Any, Callable[..., torch.Tensor]]:
    """Expose SCP-Diff model, sampler, and joint-prior function without package edits."""
    if str(toolkit_root) not in sys.path:
        sys.path.insert(0, str(toolkit_root))
    from cldm.ddim_hacked import DDIMSampler
    from cldm.model import create_model, load_state_dict
    from noise_prior_inference import sample_spatial_class_prior

    return create_model, load_state_dict, DDIMSampler, sample_spatial_class_prior


def load_priors(checkpoint_dir: Path) -> dict[str, np.ndarray]:
    """Load only shipped reduced Cityscapes prior statistics, never upstream raw files."""
    return {
        "spatial": np.load(checkpoint_dir / "cityscapes_hr_spatial_mean_std.npy", allow_pickle=True),
        "class": np.load(checkpoint_dir / "cityscapes_hr_categorical_mean_std.npy", allow_pickle=True),
        "spatial_class_joint": np.load(
            checkpoint_dir / "cityscapes_hr_spatial_class_mean_std.npy", allow_pickle=True
        ),
    }


def create_model_from_checkpoint(create_model: Callable[[str], Any]) -> Any:
    """Create SCP-Diff architecture without downloading OpenCLIP pretrained weights.

    ``cityscapes.ckpt`` includes ``cond_stage_model`` weights. The vendored
    config otherwise asks OpenCLIP to fetch identical base weights before the
    local checkpoint replaces them.
    """
    import open_clip

    original_factory = open_clip.create_model_and_transforms

    def local_factory(*factory_args: Any, **factory_kwargs: Any) -> tuple[Any, Any, Any]:
        factory_kwargs["pretrained"] = None
        return original_factory(*factory_args, **factory_kwargs)

    open_clip.create_model_and_transforms = local_factory
    try:
        return create_model(str(MODEL_CONFIG)).cpu()
    finally:
        open_clip.create_model_and_transforms = original_factory


def select_sample(
    source: SegmentationSource,
    index: int,
    resolution: tuple[int, int],
    skip_unpaired: bool = False,
) -> dict[str, Any]:
    """Load one sample through IntegratedSegmentationDataset."""

    dataset = IntegratedSegmentationDataset(
        [source],
        image_size=resolution,
        skip_unpaired=skip_unpaired,
    )

    if index >= len(dataset):
        raise IndexError(
            f"--source-index {index} is outside "
            f"selected dataset length {len(dataset)}"
        )

    return dataset[index]


def prepare_control(sample: dict[str, Any], resolution: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert numeric raw Cityscapes IDs into RGB control while retaining raw label map."""
    labels = sample["label"].squeeze(0).detach().cpu().numpy().astype(np.int64, copy=False)
    if labels.shape != resolution:
        raise ValueError(f"dataset label resolution {labels.shape} does not match requested {resolution}")
    semantic_rgb = np.empty((*labels.shape, 3), dtype=np.uint8)
    for label_id, color in CITYSCAPES_CONTROL_COLORS.items():
        semantic_rgb[labels == label_id] = color
    control_rgb = semantic_rgb.astype(np.float32) / 255.0
    image = sample["image"].detach().cpu().permute(1, 2, 0).numpy()
    reference_rgb = np.rint(np.clip((image + 1.0) * 127.5, 0, 255)).astype(np.uint8)
    return labels, control_rgb, reference_rgb


def seed_everything(seed: int) -> None:
    """Seed CPU and CUDA generators used by joint-prior and DDIM sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate(
    args: argparse.Namespace,
    control_rgb: np.ndarray,
    labels: np.ndarray,
    priors: dict[str, np.ndarray],
    model: Any,
    sampler: Any,
    sample_spatial_class_prior: Callable[..., torch.Tensor],
) -> np.ndarray:
    """Generate one RGB image from semantic control and q-sampled joint latent prior."""
    height, width = args.resolution
    control = torch.from_numpy(control_rgb).permute(2, 0, 1).unsqueeze(0).cuda()
    condition = {
        "c_concat": [control],
        "c_crossattn": [model.get_learned_conditioning([POSITIVE_PROMPT])],
    }
    unconditional_condition = {
        "c_concat": [control],
        "c_crossattn": [model.get_learned_conditioning([NEGATIVE_PROMPT])],
    }
    prior_args = SimpleNamespace(
        batch_size=1,
        resolution=(height, width),
        diffusion_steps=args.diffusion_step,
        prior_type="spatial-class-joint",
    )
    sampler.make_schedule(ddim_num_steps=args.ddim_steps, ddim_eta=0.0, verbose=False)
    with torch.inference_mode():
        # Joint statistics index raw Cityscapes IDs, including the 255 ignore channel.
        joint_prior = sample_spatial_class_prior(
            prior_args, model, None, {"label": labels}, priors, fallback="spatial"
        )
        timestep = torch.full((1,), args.diffusion_step, dtype=torch.long, device=model.device)
        x_start = model.q_sample(x_start=joint_prior, t=timestep, noise=torch.randn_like(joint_prior))
        if args.diffusion_step == 999:
            sample_index = len(sampler.ddim_timesteps)
        else:
            matching_steps = torch.where(torch.as_tensor(sampler.ddim_timesteps) >= args.diffusion_step)[0]
            if not len(matching_steps):
                raise ValueError("--diffusion-step is outside the selected DDIM schedule")
            sample_index = int(matching_steps[0]) + 2
        model.control_scales = [1.0] * 13
        samples, _ = sampler.ddim_sampling(
            condition,
            (1, 4, height // 8, width // 8),
            unconditional_guidance_scale=args.guidance_scale,
            unconditional_conditioning=unconditional_condition,
            x_T=x_start,
            timesteps=sample_index,
        )
        generated = model.decode_first_stage(samples)
    image = (generated[0].permute(1, 2, 0) * 127.5 + 127.5).cpu().numpy()
    return np.rint(np.clip(image, 0, 255)).astype(np.uint8)


def save_outputs(
    output_dir: Path,
    generated: np.ndarray,
    reference_rgb: np.ndarray,
    control_rgb: np.ndarray,
    labels: np.ndarray,
    source: SegmentationSource,
    sample: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Write generated image plus immutable source, control, label, and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(generated).save(output_dir / "generated.png")
    Image.fromarray(reference_rgb).save(output_dir / "reference.png")
    Image.fromarray(np.rint(control_rgb * 255.0).astype(np.uint8)).save(output_dir / "semantic_control.png")
    Image.fromarray(labels.astype(np.uint8), mode="L").save(output_dir / "raw_label.png")
    metadata = {
        "source": source.config(),
        "sample": {"name": sample["name"], "metadata": sample["metadata"]},
        "resolution": list(args.resolution),
        "checkpoint_dir": str(args.checkpoint_dir),
        "ddim_steps": args.ddim_steps,
        "diffusion_step": args.diffusion_step,
        "seed": args.seed,
        "guidance_scale": args.guidance_scale,
        "positive_prompt": POSITIVE_PROMPT,
        "negative_prompt": NEGATIVE_PROMPT,
        "prior_type": "spatial-class-joint",
        "raw_label_ids": [int(value) for value in np.unique(labels)],
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> int:
    """Run one CUDA-only SCP-Diff semantic-control smoke test."""
    parser = build_parser()
    args = parser.parse_args()
    # Must happen before create_model/load_state_dict can allocate or load checkpoint tensors.
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this SCP-Diff smoke test; no CUDA device is available")
    source = select_source(args, parser)
    validate_arguments(args, parser)
    sample = select_sample(
        source,
        args.source_index,
        tuple(args.resolution),
        args.skip_unpaired,
    )
    labels, control_rgb, reference_rgb = prepare_control(sample, tuple(args.resolution))
    seed_everything(args.seed)
    create_model, load_state_dict, sampler_class, sample_spatial_class_prior = load_vendor_symbols(TOOLKIT_ROOT)
    model = create_model_from_checkpoint(create_model)
    model.load_state_dict(load_state_dict(str(args.checkpoint_dir / "cityscapes.ckpt"), location="cpu"))
    model = model.cuda().eval()
    priors = load_priors(args.checkpoint_dir)
    generated = generate(args, control_rgb, labels, priors, model, sampler_class(model), sample_spatial_class_prior)
    save_outputs(args.output_dir, generated, reference_rgb, control_rgb, labels, source, sample, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
