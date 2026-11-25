#!/usr/bin/env python3
"""Export a trained RCILv3D PyTorch checkpoint to canonical ONNX controls.

Example:
  python export_onnx.py --checkpoint checkpoints/rcilv3d_best.pt --output models/rcilv3d.onnx
"""

import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from config import FUTURE_CONTROL_TIMESTEPS, IMAGE_SIZE, SEQUENCE_SIZE
from rcilv3d import RCILv3D


STATE_SIZE = 7
COMMAND_SIZE = 6


class ControlsOnly(nn.Module):
    """Discard visualization feature maps; CARLA runtime consumes controls only."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, left_img, front_img, right_img, states, commands):
        controls, _ = self.model(left_img, front_img, right_img, states, commands)
        return controls


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Raw state_dict or Trainer checkpoint (.pt)")
    parser.add_argument("--output", required=True, help="Destination ONNX path")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-verify", action="store_true", help="Skip ONNX checker and PyTorch/ORT parity test")
    return parser.parse_args()


def load_state_dict(checkpoint_path):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must deserialize to a state dictionary, got {type(checkpoint).__name__}")
    state_dict = checkpoint.get("model", checkpoint)
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError("Checkpoint has no non-empty model state dictionary")
    return state_dict


def sample_inputs():
    generator = torch.Generator().manual_seed(0)
    video_shape = (1, 3, SEQUENCE_SIZE, IMAGE_SIZE[0], IMAGE_SIZE[1])
    return (
        torch.randn(video_shape, generator=generator, dtype=torch.float32),
        torch.randn(video_shape, generator=generator, dtype=torch.float32),
        torch.randn(video_shape, generator=generator, dtype=torch.float32),
        torch.randn((1, SEQUENCE_SIZE, STATE_SIZE), generator=generator, dtype=torch.float32),
        torch.randn((1, SEQUENCE_SIZE, COMMAND_SIZE), generator=generator, dtype=torch.float32),
    )


def export_model(model, inputs, output_path, opset):
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    torch.onnx.export(
        model,
        inputs,
        output_path,
        input_names=("left_img", "front_img", "right_img", "states", "commands"),
        output_names=("controls",),
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )


def verify_model(model, inputs, output_path):
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    with torch.inference_mode():
        pytorch_controls = model(*inputs).cpu().numpy()
    if pytorch_controls.shape != (1, FUTURE_CONTROL_TIMESTEPS, 2):
        raise RuntimeError(f"PyTorch controls have unexpected shape {pytorch_controls.shape}")

    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "left_img": inputs[0].numpy(),
        "front_img": inputs[1].numpy(),
        "right_img": inputs[2].numpy(),
        "states": inputs[3].numpy(),
        "commands": inputs[4].numpy(),
    }
    ort_controls = session.run(["controls"], ort_inputs)[0]
    if ort_controls.shape != pytorch_controls.shape:
        raise RuntimeError(f"ONNX controls shape {ort_controls.shape} does not match PyTorch {pytorch_controls.shape}")
    try:
        np.testing.assert_allclose(ort_controls, pytorch_controls, rtol=1e-3, atol=1e-4)
    except AssertionError as error:
        max_error = float(np.max(np.abs(ort_controls - pytorch_controls)))
        raise RuntimeError(f"PyTorch and ONNX control outputs differ; max absolute error {max_error:.6g}") from error
    max_error = float(np.max(np.abs(ort_controls - pytorch_controls)))
    print(f"[+] ONNX verification passed; max absolute error: {max_error:.6g}")


def main():
    args = parse_args()
    if args.opset < 17:
        raise ValueError("--opset must be at least 17 for this RCILv3D export")

    model = RCILv3D(device=torch.device("cpu"))
    model.load_state_dict(load_state_dict(args.checkpoint), strict=True)
    model.eval()
    exporter = ControlsOnly(model).eval()
    inputs = sample_inputs()
    export_model(exporter, inputs, args.output, args.opset)

    print(f"[+] Exported ONNX model: {args.output}")
    print(
        "[+] Contract: left_img/front_img/right_img=(1,3,8,224,224), "
        "states=(1,8,7), commands=(1,8,6), controls=(1,5,2)"
    )
    if not args.skip_verify:
        verify_model(exporter, inputs, args.output)


if __name__ == "__main__":
    main()
