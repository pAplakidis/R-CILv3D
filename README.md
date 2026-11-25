# RCILv3D

The official implementation of the RCILv3D model (Sim-to-Real Autonomous Driving with Noise-Regularized Learning). To run the code, it is recommended to install `python 3.11` or `python 3.12`.

## Setup

```bash
pip3 install -r requirements.txt
```

## Train

```bash
MODEL_PATH=<path_to_save_model> ./train.py
```

Resume from checkpoint:

```bash
MODEL_PATH=<model_save_path> CHECKPOINT=<chekpoint_path> ./train.py
```

NOTE: change config.py and rcilv3d.py/CILv3DConfig accordingly

## Offline Inference

```bash
MODEL_PATH=<model_load_path> TOWN=<town_idx> EPISODE=<episode_idx> ./inference.py
```

![RCILv3D inference in CARLA](inference-carla-dpgan.png)

## CARLA ONNX Inference

Run from `RCILv3D/` with CARLA running on port `2000`:

```bash
python carla_inference.py \
  --model checkpoints/RCILv3D/RCILv3D_lookahead_5.onnx \
  --town Town10HD
```

The script runs synchronized CARLA inference with three RGB cameras, GNSS, IMU, eight-frame history, and live OpenCV dashboard. Ego vehicle uses Traffic Manager for the first eight frames, then model controls it.

Useful options:

```bash
--provider cpu                 # use CPU ONNX Runtime instead of CUDA
--town Town01                 # select CARLA town
--warmup-frames 20            # Traffic Manager warm-up duration
--vehicles 0                  # disable NPC vehicles
--max-frames 500              # stop after 500 frames
--dump-inputs runs/input.npz  # save exact model inputs and outputs
```

Exit dashboard with `q` or `Esc`.

## Export PT To ONNX

Convert a Trainer checkpoint or raw PyTorch state dictionary:

```bash
python export_onnx.py \
  --checkpoint checkpoints/RCILv3D/RCILv3D_lookahead_5.pt \
  --output checkpoints/RCILv3D/RCILv3D_lookahead_5.onnx
```

The exporter validates the ONNX graph and compares ONNX Runtime output against PyTorch output. Skip validation only when necessary:

```bash
python export_onnx.py \
  --checkpoint <checkpoint.pt> \
  --output <model.onnx> \
  --skip-verify
```

Canonical model interface:

```text
left_img/front_img/right_img: (1, 3, 8, 224, 224)
states:                         (1, 8, 7)
commands:                       (1, 8, 6)
controls:                       (1, 5, 2)
```

## CARLA Leaderboard Inference

Requires configured Leaderboard 2.1 and Scenario Runner installations. The project launcher defaults to:

```text
LEADERBOARD_ROOT=/home/pavlos/Dev/leaderboard
SCENARIO_RUNNER_ROOT=/home/pavlos/Dev/scenario_runner
CARLA_ROOT=/home/pavlos/CARLA_0.9.16
```

Start CARLA, then run one route using the Leaderboard virtual environment:

```bash
cd RCILv3D
TEAM_CONFIG=/home/pavlos/Dev/CILv3D/RCILv3D/checkpoints/RCILv3D/RCILv3D_lookahead_5.onnx \
./run_rcilv3d_leaderboard.sh
```

The agent uses neutral control for the first eight frames, then runs ONNX control using the Leaderboard route plan. Enable the live CV2 dashboard with:

```bash
RCILV3D_DISPLAY=1 \
TEAM_CONFIG=/path/to/model.onnx \
./run_rcilv3d_leaderboard.sh
```

Useful environment variables:

```bash
ONNX_PROVIDER=cpu                         # CPU fallback
ROUTES=/path/to/routes_validation.xml     # route XML
ROUTES_SUBSET=0                           # route index/subset
REPETITIONS=1
CHECKPOINT_ENDPOINT=/path/to/results.json
DEBUG_CHALLENGE=1
```

Press `q` or `Esc` to close the optional dashboard. Without `RCILV3D_DISPLAY=1`, Leaderboard inference runs headless.
