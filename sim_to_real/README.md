# Sim-to-Real Models

## SCP-Diff Smoke Test

`test_scp_diff.py` synthesizes one Cityscapes-style image from one sample in
`IntegratedSegmentationDataset`. It uses semantic labels as SCP-Diff control;
source RGB is saved only as a reference image.

Run commands from repository root with the project virtual environment. CUDA is
required; SCP-Diff's vendored sampler does not support CPU inference.

Install SCP-Diff runtime dependencies into the existing root virtual environment:

```bash
venv/bin/python -m pip install \
  einops \
  omegaconf \
  open-clip-torch \
  pytorch-lightning \
  transformers
```

Verify CUDA is visible to this environment:

```bash
venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Checkpoint assets must exist at:

```text
sim_to_real/checkpoints/SCP-Diff/cityscapes/
  cityscapes.ckpt
  cityscapes_hr_spatial_mean_std.npy
  cityscapes_hr_categorical_mean_std.npy
  cityscapes_hr_spatial_class_mean_std.npy
```

Use configured Cityscapes mount from `sim_to_real/config.py`:

```bash
venv/bin/python sim_to_real/test_scp_diff.py \
  --default-source cityscapes \
  --source-split val
```

Use another Cityscapes-compatible source root:

```bash
venv/bin/python sim_to_real/test_scp_diff.py \
  --source-kind cityscapes \
  --source-root /path/to/cityscapes \
  --source-split val \
  --source-index 0
```

Common options:

```bash
--source-index 5
--resolution 512 1024
--ddim-steps 20
--diffusion-step 799
--guidance-scale 4.0
--output-dir sim_to_real/outputs/scp_diff
```

Each run writes `generated.png`, `reference.png`, `semantic_control.png`,
`raw_label.png`, and `metadata.json` to output directory. `--help` lists all
source-selection options.
