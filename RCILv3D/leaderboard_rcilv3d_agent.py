#!/usr/bin/env python3
"""CARLA Leaderboard 2.1 agent for the canonical RCILv3D ONNX policy."""

import math
import os
import time
from collections import deque

import carla
import numpy as np
import onnxruntime as ort
from agents.navigation.local_planner import RoadOption
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider


IMAGE_SIZE = 224
SEQUENCE_SIZE = 8
STATE_SIZE = 7
COMMAND_SIZE = 6
CONTROL_HORIZON = 5
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
COMMANDS = (
    "LaneFollow",
    "Left",
    "Straight",
    "Right",
    "ChangeLaneLeft",
    "ChangeLaneRight",
)


def get_entry_point():
    return "RCILv3DOnnxAgent"


class RCILv3DOnnxAgent(AutonomousAgent):
    """Leaderboard-owned sensor/control adapter for RCILv3D."""

    def setup(self, path_to_conf_file):
        self.track = Track.SENSORS
        self._model_path = path_to_conf_file or os.getenv("RCILV3D_MODEL_PATH")
        if not self._model_path:
            raise RuntimeError("TEAM_CONFIG/--agent-config must contain RCILv3D ONNX model path")
        if not os.path.isfile(self._model_path):
            raise FileNotFoundError(f"RCILv3D ONNX model does not exist: {self._model_path}")

        self._provider_name = os.getenv("ONNX_PROVIDER", "cuda").lower()
        self._display_enabled = os.getenv("RCILV3D_DISPLAY", "0") == "1"
        self._cv2 = None
        if self._display_enabled:
            import cv2

            self._cv2 = cv2
        if self._provider_name not in ("cuda", "cpu"):
            raise RuntimeError("ONNX_PROVIDER must be 'cuda' or 'cpu'")
        self._session = self._create_session()
        self._validate_model_contract()
        print(f"[RCILv3D] ONNX model: {self._model_path}")
        print(f"[RCILv3D] providers: {self._session.get_providers()}")

        self._image_history = {
            "rgb_left": deque(maxlen=SEQUENCE_SIZE),
            "rgb_front": deque(maxlen=SEQUENCE_SIZE),
            "rgb_right": deque(maxlen=SEQUENCE_SIZE),
        }
        self._state_history = deque(maxlen=SEQUENCE_SIZE)
        self._command_history = deque(maxlen=SEQUENCE_SIZE)
        self._previous_control = carla.VehicleControl()
        self._route_index = 0
        self._step_count = 0
        self._engaged = False
        self._last_prediction = np.zeros((CONTROL_HORIZON, 2), dtype=np.float32)
        self._last_command = "LaneFollow"
        self._last_latency_ms = 0.0
        self._last_step_time = None
        self._display_fps = 0.0

    def _create_session(self):
        if self._provider_name == "cpu":
            return ort.InferenceSession(self._model_path, providers=["CPUExecutionProvider"])

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider unavailable; set ONNX_PROVIDER=cpu or install CUDA ONNX Runtime")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        session = ort.InferenceSession(self._model_path, providers=["CUDAExecutionProvider"])
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(f"CUDA provider failed to initialize: {session.get_providers()}")
        return session

    def _validate_model_contract(self):
        expected = {
            "left_img": (1, 3, SEQUENCE_SIZE, IMAGE_SIZE, IMAGE_SIZE),
            "front_img": (1, 3, SEQUENCE_SIZE, IMAGE_SIZE, IMAGE_SIZE),
            "right_img": (1, 3, SEQUENCE_SIZE, IMAGE_SIZE, IMAGE_SIZE),
            "states": (1, SEQUENCE_SIZE, STATE_SIZE),
            "commands": (1, SEQUENCE_SIZE, COMMAND_SIZE),
        }
        inputs = {value.name: value for value in self._session.get_inputs()}
        if set(inputs) != set(expected):
            raise RuntimeError(f"Expected inputs {sorted(expected)}, got {sorted(inputs)}")
        for name, shape in expected.items():
            actual = inputs[name].shape
            if len(actual) != len(shape) or any(isinstance(a, int) and a != e for a, e in zip(actual, shape)):
                raise RuntimeError(f"Input {name} has shape {actual}; expected {shape}")

        outputs = {value.name: value for value in self._session.get_outputs()}
        if "controls" not in outputs:
            raise RuntimeError(f"Expected output controls, got {sorted(outputs)}")
        shape = outputs["controls"].shape
        expected_shape = (1, CONTROL_HORIZON, 2)
        if len(shape) != len(expected_shape) or any(
            isinstance(a, int) and a != e for a, e in zip(shape, expected_shape)
        ):
            raise RuntimeError(f"Output controls has shape {shape}; expected {expected_shape}")

    def sensors(self):
        # All placements stay inside Leaderboard's 3m sensor-radius limit.
        return [
            {
                "type": "sensor.camera.rgb",
                "id": "rgb_left",
                "x": 2.2,
                "y": 1.2,
                "z": 0.7,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": -45.0,
                "width": 800,
                "height": 600,
                "fov": 60,
            },
            {
                "type": "sensor.camera.rgb",
                "id": "rgb_front",
                "x": 2.5,
                "y": 0.0,
                "z": 0.7,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "width": 800,
                "height": 600,
                "fov": 60,
            },
            {
                "type": "sensor.camera.rgb",
                "id": "rgb_right",
                "x": 2.2,
                "y": -1.2,
                "z": 0.7,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 45.0,
                "width": 800,
                "height": 600,
                "fov": 60,
            },
            {"type": "sensor.other.gnss", "id": "gnss", "x": 0.8, "y": 0.0, "z": 1.13},
            {
                "type": "sensor.other.imu",
                "id": "imu",
                "x": 0.8,
                "y": 0.0,
                "z": 1.13,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
            {"type": "sensor.speedometer", "id": "speedometer"},
        ]

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # Keep dense route points. The base class downsamples to 200m, which is
        # too coarse for the per-frame command and bearing state inputs.
        self._global_plan = list(global_plan_gps)
        self._global_plan_world_coord = list(global_plan_world_coord)

    @staticmethod
    def _preprocess_image(image_bgra):
        image_bgr = np.asarray(image_bgra, dtype=np.uint8)[:, :, :3]
        image_rgb = image_bgr[:, :, ::-1]
        image_rgb = cv2_resize(image_rgb, IMAGE_SIZE, IMAGE_SIZE)
        image = image_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
        return (image - IMAGENET_MEAN) / IMAGENET_STD

    def _route_point(self):
        if not self._global_plan_world_coord:
            return None, RoadOption.LANEFOLLOW
        hero = CarlaDataProvider.get_hero_actor()
        if hero is None:
            return None, RoadOption.LANEFOLLOW

        location = hero.get_location()
        start = max(0, min(self._route_index, len(self._global_plan_world_coord) - 1))
        end = min(len(self._global_plan_world_coord), start + 100)
        distances = [
            (location.distance(transform.location), index)
            for index, (transform, _) in enumerate(self._global_plan_world_coord[start:end], start)
        ]
        _, self._route_index = min(distances)
        transform, option = self._global_plan_world_coord[self._route_index]
        return self._global_plan[self._route_index][0], option

    @staticmethod
    def _command_for_option(option):
        if option == RoadOption.LEFT:
            return "Left"
        if option == RoadOption.RIGHT:
            return "Right"
        if option == RoadOption.STRAIGHT:
            return "Straight"
        if option == RoadOption.CHANGELANELEFT:
            return "ChangeLaneLeft"
        if option == RoadOption.CHANGELANERIGHT:
            return "ChangeLaneRight"
        return "LaneFollow"

    @staticmethod
    def _bearing(latitude, longitude, target):
        if target is None:
            return 0.0
        latitude, longitude, target_latitude, target_longitude = map(
            math.radians, (latitude, longitude, target["lat"], target["lon"])
        )
        delta_longitude = target_longitude - longitude
        x = math.sin(delta_longitude) * math.cos(target_latitude)
        y = math.cos(latitude) * math.sin(target_latitude) - math.sin(latitude) * math.cos(target_latitude) * math.cos(delta_longitude)
        return math.atan2(x, y)

    def _state_and_command(self, input_data):
        gnss = input_data["gnss"][1]
        imu = input_data["imu"][1]
        speed_data = input_data["speedometer"][1]
        speed = float(speed_data["speed"] if isinstance(speed_data, dict) else speed_data)
        acceleration = math.sqrt(float(np.dot(imu[:3], imu[:3])))
        target, option = self._route_point()
        command = self._command_for_option(option)
        state = np.asarray(
            (
                speed / 30.0,
                acceleration / 10.0,
                float(imu[5]) / 2.0,
                float(imu[6]) / 6.283,
                self._bearing(float(gnss[0]), float(gnss[1]), target) / math.pi,
                self._previous_control.throttle - self._previous_control.brake,
                (self._previous_control.steer + 1.0) / 2.0,
            ),
            dtype=np.float32,
        )
        command_one_hot = np.zeros(COMMAND_SIZE, dtype=np.float32)
        command_one_hot[COMMANDS.index(command)] = 1.0
        return state, command_one_hot, command

    def _show_dashboard(self, images, control):
        if not self._display_enabled:
            return

        now = time.perf_counter()
        if self._last_step_time is not None and now > self._last_step_time:
            self._display_fps = 1.0 / (now - self._last_step_time)
        self._last_step_time = now

        panes = []
        for name in ("rgb_left", "rgb_front", "rgb_right"):
            pane = self._cv2.resize(images[name], (384, 288), interpolation=self._cv2.INTER_AREA)
            self._cv2.putText(
                pane,
                name.replace("rgb_", "").upper(),
                (12, 28),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                self._cv2.LINE_AA,
            )
            panes.append(pane)

        views = self._cv2.hconcat(panes)
        info = np.zeros((300, views.shape[1], 3), dtype=np.uint8)
        pedal = control.throttle - control.brake
        raw = self._last_prediction[0]
        lines = (
            f"model engaged: {'YES' if self._engaged else 'NO'} | frame: {self._step_count} | command: {self._last_command}",
            f"display FPS: {self._display_fps:5.1f} | inference: {self._last_latency_ms:5.1f} ms | provider: {self._provider_name}",
            f"applied steer: {control.steer:+.3f} | throttle: {control.throttle:.3f} | brake: {control.brake:.3f} | pedal: {pedal:+.3f}",
            f"model output[0] steer: {raw[0]:+.3f} | pedal: {raw[1]:+.3f}",
            "horizons: " + " | ".join(f"{index}: s={row[0]:+.2f}, p={row[1]:+.2f}" for index, row in enumerate(self._last_prediction)),
            f"history: {len(self._state_history)}/{SEQUENCE_SIZE} | q/Esc: close dashboard",
        )
        for index, line in enumerate(lines):
            self._cv2.putText(
                info,
                line,
                (16, 36 + index * 42),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (230, 230, 230),
                1,
                self._cv2.LINE_AA,
            )

        self._cv2.imshow("RCILv3D Leaderboard", self._cv2.vconcat((views, info)))
        key = self._cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            self._display_enabled = False
            self._cv2.destroyWindow("RCILv3D Leaderboard")

    def run_step(self, input_data, timestamp):
        del timestamp
        images = {
            name: np.asarray(input_data[name][1], dtype=np.uint8)[:, :, :3].copy()
            for name in self._image_history
        }
        for name in self._image_history:
            self._image_history[name].append(self._preprocess_image(input_data[name][1]))
        state, command, command_name = self._state_and_command(input_data)
        self._last_command = command_name
        self._state_history.append(state)
        self._command_history.append(command)
        self._step_count += 1

        control = carla.VehicleControl()
        if len(self._state_history) < SEQUENCE_SIZE:
            self._show_dashboard(images, control)
            return control

        inputs = {
            "left_img": np.stack(self._image_history["rgb_left"], axis=1)[None],
            "front_img": np.stack(self._image_history["rgb_front"], axis=1)[None],
            "right_img": np.stack(self._image_history["rgb_right"], axis=1)[None],
            "states": np.stack(self._state_history)[None],
            "commands": np.stack(self._command_history)[None],
        }
        inference_start = time.perf_counter()
        prediction = self._session.run(["controls"], inputs)[0][0].astype(np.float32, copy=False)
        self._last_latency_ms = (time.perf_counter() - inference_start) * 1000.0
        self._last_prediction = prediction.copy()
        steer = float(np.clip(prediction[0, 0] * 2.0 - 1.0, -1.0, 1.0))
        pedal = float(np.clip(prediction[0, 1], -1.0, 1.0))
        control = carla.VehicleControl(
            steer=steer,
            throttle=max(pedal, 0.0),
            brake=max(-pedal, 0.0),
        )
        self._previous_control = control
        if not self._engaged:
            print("[RCILv3D] model control engaged")
        self._engaged = True
        self._show_dashboard(images, control)
        return control

    def destroy(self):
        self._session = None
        self._image_history.clear()
        self._state_history.clear()
        self._command_history.clear()
        if self._cv2 is not None:
            self._cv2.destroyAllWindows()


def cv2_resize(image, width, height):
    """Import OpenCV lazily so agent setup errors identify missing dependency."""
    import cv2

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
