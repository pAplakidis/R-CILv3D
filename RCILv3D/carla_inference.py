#!/usr/bin/env python3
"""Run a canonical RCILv3D ONNX policy against a synchronous CARLA world.

Example:
  MODEL_PATH=models/rcilv3d.onnx python carla_inference.py --town Town10HD
"""

import argparse
import math
import os
import time
from collections import deque
from queue import Empty, Queue

import carla
import cv2
import numpy as np
import onnxruntime as ort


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
CAMERA_SPECS = {
    "left": carla.Transform(carla.Location(x=4.5, y=2.0, z=0.7), carla.Rotation(yaw=-45.0)),
    "front": carla.Transform(carla.Location(x=2.5, z=0.7)),
    "right": carla.Transform(carla.Location(x=4.5, y=-2.0, z=0.7), carla.Rotation(yaw=45.0)),
}
SENSOR_TRANSFORM = carla.Transform(carla.Location(x=0.8, z=1.13))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("MODEL_PATH"), help="Path to canonical RCILv3D ONNX model")
    parser.add_argument(
        "--provider",
        choices=("cuda", "cpu"),
        default=os.getenv("ONNX_PROVIDER", "cuda").lower(),
        help="ONNX Runtime execution provider (default: cuda)",
    )
    parser.add_argument("--host", default=os.getenv("CARLA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CARLA_PORT", "2000")))
    parser.add_argument("--tm-port", type=int, default=int(os.getenv("CARLA_TM_PORT", "8000")))
    parser.add_argument("--town", default=os.getenv("TOWN", "Town10HD"))
    parser.add_argument("--weather", default=os.getenv("WEATHER", "ClearNoon"))
    parser.add_argument("--fixed-delta", type=float, default=float(os.getenv("FIXED_DELTA", "0.05")))
    parser.add_argument("--vehicles", type=int, default=int(os.getenv("NPC_VEHICLES", "30")))
    parser.add_argument("--max-frames", type=int, default=int(os.getenv("MAX_FRAMES", "0")), help="0 runs until q/Esc")
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=int(os.getenv("WARMUP_FRAMES", str(SEQUENCE_SIZE))),
        help="Frames driven by Traffic Manager before model control (default: 8)",
    )
    parser.add_argument("--timeout", type=float, default=float(os.getenv("SENSOR_TIMEOUT", "5.0")))
    parser.add_argument(
        "--dump-inputs",
        default=os.getenv("DUMP_INPUTS"),
        help="Optional .npz path for exact model inputs and outputs used during inference",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or MODEL_PATH is required")
    if args.fixed_delta <= 0:
        parser.error("--fixed-delta must be positive")
    if args.vehicles < 0 or args.max_frames < 0 or args.warmup_frames < 0:
        parser.error("--vehicles, --max-frames, and --warmup-frames cannot be negative")
    return args


def require_canonical_model(model_path, provider):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"ONNX model does not exist: {model_path}")

    if provider == "cpu":
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    else:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("onnxruntime CUDAExecutionProvider is unavailable; use --provider cpu or install CUDA dependencies")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        session = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider"])
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(
                f"ONNX model did not initialize on CUDA: {session.get_providers()}. "
                "Use --provider cpu or fix CUDA/cuDNN libraries."
            )

    expected_inputs = {
        "left_img": (1, 3, SEQUENCE_SIZE, IMAGE_SIZE, IMAGE_SIZE),
        "front_img": (1, 3, SEQUENCE_SIZE, IMAGE_SIZE, IMAGE_SIZE),
        "right_img": (1, 3, SEQUENCE_SIZE, IMAGE_SIZE, IMAGE_SIZE),
        "states": (1, SEQUENCE_SIZE, STATE_SIZE),
        "commands": (1, SEQUENCE_SIZE, COMMAND_SIZE),
    }
    actual_inputs = {item.name: item for item in session.get_inputs()}
    if set(actual_inputs) != set(expected_inputs):
        raise RuntimeError(f"Expected ONNX inputs {sorted(expected_inputs)}, got {sorted(actual_inputs)}")
    for name, expected_shape in expected_inputs.items():
        actual_shape = actual_inputs[name].shape
        if len(actual_shape) != len(expected_shape):
            raise RuntimeError(f"Input {name} must have rank {len(expected_shape)}, got shape {actual_shape}")
        for actual, expected in zip(actual_shape, expected_shape):
            if isinstance(actual, int) and actual != expected:
                raise RuntimeError(f"Input {name} must have shape {expected_shape}, got {actual_shape}")

    outputs = {item.name: item for item in session.get_outputs()}
    if "controls" not in outputs:
        raise RuntimeError(f"Expected ONNX output 'controls', got {sorted(outputs)}")
    output_shape = outputs["controls"].shape
    expected_output = (1, CONTROL_HORIZON, 2)
    if len(output_shape) != len(expected_output):
        raise RuntimeError(f"Output controls must have rank 3, got {output_shape}")
    for actual, expected in zip(output_shape, expected_output):
        if isinstance(actual, int) and actual != expected:
            raise RuntimeError(f"Output controls must have shape {expected_output}, got {output_shape}")
    return session


def get_sensor_for_frame(sensor_queue, target_frame, timeout):
    while True:
        try:
            data = sensor_queue.get(timeout=timeout)
        except Empty as error:
            raise RuntimeError(f"Timed out waiting for CARLA sensor frame {target_frame}") from error
        if data.frame == target_frame:
            return data
        if data.frame > target_frame:
            raise RuntimeError(f"Sensor jumped from stale data to frame {data.frame}; expected {target_frame}")


def carla_image_to_bgr(image):
    pixels = np.frombuffer(image.raw_data, dtype=np.uint8)
    return pixels.reshape((image.height, image.width, 4))[:, :, :3].copy()


def preprocess_image(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    image = image_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def fallback_route_waypoint(world_map, vehicle):
    """Return nearest forward driving waypoint when TM has no route target."""
    waypoint = world_map.get_waypoint(
        vehicle.get_location(),
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if waypoint is None:
        return None
    next_waypoints = waypoint.next(5.0)
    return next_waypoints[0] if next_waypoints else waypoint


def command_from_traffic_manager(traffic_manager, vehicle, world_map):
    try:
        action, waypoint = traffic_manager.get_next_action(vehicle)
    except RuntimeError:
        action, waypoint = "LaneFollow", None

    action_name = str(action).replace(" ", "").lower()
    if "change" in action_name and "left" in action_name:
        command = "ChangeLaneLeft"
    elif "change" in action_name and "right" in action_name:
        command = "ChangeLaneRight"
    elif "left" in action_name:
        command = "Left"
    elif "right" in action_name:
        command = "Right"
    elif "straight" in action_name:
        command = "Straight"
    else:
        command = "LaneFollow"
    if waypoint is None:
        waypoint = fallback_route_waypoint(world_map, vehicle)
    if waypoint is None:
        raise RuntimeError("Could not find a driving-lane waypoint for ego vehicle")
    return command, waypoint


def gps_bearing(latitude, longitude, target_latitude, target_longitude):
    latitude, longitude, target_latitude, target_longitude = map(
        math.radians, (latitude, longitude, target_latitude, target_longitude)
    )
    delta_longitude = target_longitude - longitude
    x = math.sin(delta_longitude) * math.cos(target_latitude)
    y = math.cos(latitude) * math.sin(target_latitude) - math.sin(latitude) * math.cos(target_latitude) * math.cos(delta_longitude)
    return math.atan2(x, y)


def vehicle_speed(vehicle):
    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)


def normalized_state(vehicle, imu, gnss, world_map, traffic_manager):
    command, waypoint = command_from_traffic_manager(traffic_manager, vehicle, world_map)
    target_geolocation = world_map.transform_to_geolocation(waypoint.transform.location)
    acceleration = imu.accelerometer
    acceleration_magnitude = math.sqrt(acceleration.x ** 2 + acceleration.y ** 2 + acceleration.z ** 2)
    applied_control = vehicle.get_control()
    bearing = gps_bearing(gnss.latitude, gnss.longitude, target_geolocation.latitude, target_geolocation.longitude)

    # Values and scaling exactly match utils.normalize_states().
    state = np.asarray(
        (
            vehicle_speed(vehicle) / 30.0,
            acceleration_magnitude / 10.0,
            imu.gyroscope.z / 2.0,
            imu.compass / 6.283,
            bearing / math.pi,
            applied_control.throttle - applied_control.brake,
            (applied_control.steer + 1.0) / 2.0,
        ),
        dtype=np.float32,
    )
    command_one_hot = np.zeros(COMMAND_SIZE, dtype=np.float32)
    command_one_hot[COMMANDS.index(command)] = 1.0
    return state, command_one_hot, command


def spawn_ego(world, actors):
    blueprints = world.get_blueprint_library()
    try:
        blueprint = blueprints.find("vehicle.tesla.model3")
    except RuntimeError:
        teslas = blueprints.filter("vehicle.tesla.*")
        if not teslas:
            raise RuntimeError("CARLA installation has no Tesla vehicle blueprint")
        blueprint = teslas[0]

    for transform in world.get_map().get_spawn_points():
        vehicle = world.try_spawn_actor(blueprint, transform)
        if vehicle is not None:
            actors.append(vehicle)
            return vehicle
    raise RuntimeError("Could not spawn ego vehicle")


def spawn_npc_vehicles(world, traffic_manager, count, actors):
    if count == 0:
        return
    blueprints = world.get_blueprint_library().filter("vehicle.*")
    spawn_points = list(world.get_map().get_spawn_points())
    np.random.default_rng().shuffle(spawn_points)
    for transform in spawn_points[:count]:
        blueprint = blueprints[np.random.randint(len(blueprints))]
        vehicle = world.try_spawn_actor(blueprint, transform)
        if vehicle is None:
            continue
        vehicle.set_autopilot(True, traffic_manager.get_port())
        actors.append(vehicle)


def spawn_sensors(world, vehicle, actors):
    blueprints = world.get_blueprint_library()
    queues = {name: Queue() for name in (*CAMERA_SPECS, "imu", "gnss")}
    for name, transform in CAMERA_SPECS.items():
        blueprint = blueprints.find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", "800")
        blueprint.set_attribute("image_size_y", "600")
        blueprint.set_attribute("fov", "60")
        blueprint.set_attribute("sensor_tick", "0.0")
        camera = world.spawn_actor(blueprint, transform, attach_to=vehicle)
        camera.listen(queues[name].put)
        actors.append(camera)

    imu_blueprint = blueprints.find("sensor.other.imu")
    imu_blueprint.set_attribute("sensor_tick", "0.0")
    imu = world.spawn_actor(imu_blueprint, SENSOR_TRANSFORM, attach_to=vehicle)
    imu.listen(queues["imu"].put)
    actors.append(imu)

    gnss_blueprint = blueprints.find("sensor.other.gnss")
    gnss_blueprint.set_attribute("sensor_tick", "0.0")
    gnss = world.spawn_actor(gnss_blueprint, SENSOR_TRANSFORM, attach_to=vehicle)
    gnss.listen(queues["gnss"].put)
    actors.append(gnss)
    return queues


def dashboard(
    images,
    state,
    command,
    prediction,
    control,
    sim_fps,
    model_fps,
    latency_ms,
    history_size,
    mode,
    current_frame,
    max_frames,
):
    panes = []
    for name in ("left", "front", "right"):
        pane = cv2.resize(images[name], (384, 288), interpolation=cv2.INTER_AREA)
        cv2.putText(pane, name.upper(), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        panes.append(pane)
    views = cv2.hconcat(panes)
    info = np.zeros((300, views.shape[1], 3), dtype=np.uint8)
    pedal = control.throttle - control.brake
    frame_limit = str(max_frames) if max_frames else "unlimited"
    lines = (
        f"model engaged: {'YES' if mode == 'MODEL' else 'NO'} | mode: {mode} | sim FPS: {sim_fps:5.1f} | model FPS: {model_fps:5.1f} | latency: {latency_ms:5.1f} ms",
        f"history: {history_size}/{SEQUENCE_SIZE} | command: {command} | applied steer: {control.steer:+.3f} | pedal: {pedal:+.3f}",
        f"state speed: {state[0] * 30.0:5.2f} m/s | accel: {state[1] * 10.0:5.2f} m/s2 | compass: {state[3] * 6.283:+.3f}",
        f"model output[0] steer: {prediction[0, 0]:+.3f} | pedal: {prediction[0, 1]:+.3f}",
        "horizons: " + " | ".join(f"{index}: s={row[0]:+.2f}, p={row[1]:+.2f}" for index, row in enumerate(prediction)),
        f"frame: {current_frame}/{frame_limit}",
        "q or Esc: quit",
    )
    for index, line in enumerate(lines):
        cv2.putText(info, line, (16, 36 + index * 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
    return cv2.vconcat((views, info))


def destroy_actors(client, actors):
    actor_ids = []
    for actor in actors:
        if actor is None:
            continue
        try:
            if actor.type_id.startswith("sensor."):
                actor.stop()
            actor_ids.append(actor.id)
        except RuntimeError:
            pass
    if actor_ids:
        client.apply_batch([carla.command.DestroyActor(actor_id) for actor_id in actor_ids])


def main():
    args = parse_args()
    session = require_canonical_model(args.model, args.provider)
    print(f"[+] ONNX Runtime providers: {session.get_providers()}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(15.0)
    world = client.load_world(args.town)
    weather = getattr(carla.WeatherParameters, args.weather, None)
    if weather is None:
        raise ValueError(f"Unknown CARLA weather preset: {args.weather}")
    world.set_weather(weather)

    original_settings = world.get_settings()
    traffic_manager = client.get_trafficmanager(args.tm_port)
    actors = []
    diagnostic_inputs = []
    diagnostic_outputs = []
    diagnostic_applied = []
    diagnostic_commands = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.fixed_delta
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_global_distance_to_leading_vehicle(2.5)

        spawn_npc_vehicles(world, traffic_manager, args.vehicles, actors)
        ego = spawn_ego(world, actors)
        ego.set_autopilot(True, traffic_manager.get_port())
        if args.warmup_frames == 0:
            ego.set_autopilot(False)
        queues = spawn_sensors(world, ego, actors)
        world_map = world.get_map()
        print(f"[+] Spawned ego plus {len(actors) - 6} NPC vehicles")

        image_history = {name: deque(maxlen=SEQUENCE_SIZE) for name in CAMERA_SPECS}
        state_history = deque(maxlen=SEQUENCE_SIZE)
        command_history = deque(maxlen=SEQUENCE_SIZE)
        model_prediction = np.zeros((CONTROL_HORIZON, 2), dtype=np.float32)
        pending_control = carla.VehicleControl()
        model_engaged = args.warmup_frames == 0
        last_time = time.perf_counter()
        model_fps = 0.0
        latency_ms = 0.0
        frame_count = 0

        while args.max_frames == 0 or frame_count < args.max_frames:
            if not model_engaged and frame_count >= args.warmup_frames:
                # Preserve the last TM control for one transition tick, then own controls from next tick.
                pending_control = ego.get_control()
                ego.set_autopilot(False)
                model_engaged = True
                print(f"[+] Model control engaged after {frame_count} Traffic Manager warm-up frames")

            # Control selected from prior sensor frame takes effect during this simulation step.
            if model_engaged:
                ego.apply_control(pending_control)
            carla_frame = world.tick()
            sensor_images = {name: carla_image_to_bgr(get_sensor_for_frame(queues[name], carla_frame, args.timeout)) for name in CAMERA_SPECS}
            imu = get_sensor_for_frame(queues["imu"], carla_frame, args.timeout)
            gnss = get_sensor_for_frame(queues["gnss"], carla_frame, args.timeout)
            state, command_one_hot, command = normalized_state(ego, imu, gnss, world_map, traffic_manager)

            for name, image in sensor_images.items():
                image_history[name].append(preprocess_image(image))
            state_history.append(state)
            command_history.append(command_one_hot)

            if model_engaged and len(state_history) == SEQUENCE_SIZE:
                inputs = {
                    "left_img": np.stack(image_history["left"], axis=1)[None],
                    "front_img": np.stack(image_history["front"], axis=1)[None],
                    "right_img": np.stack(image_history["right"], axis=1)[None],
                    "states": np.stack(state_history)[None],
                    "commands": np.stack(command_history)[None],
                }
                inference_start = time.perf_counter()
                model_prediction = session.run(["controls"], inputs)[0][0].astype(np.float32, copy=False)
                latency_ms = (time.perf_counter() - inference_start) * 1000.0
                model_fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
                predicted_steer = float(np.clip(model_prediction[0, 0] * 2.0 - 1.0, -1.0, 1.0))
                predicted_pedal = float(np.clip(model_prediction[0, 1], -1.0, 1.0))
                pending_control = carla.VehicleControl(
                    steer=predicted_steer,
                    throttle=max(predicted_pedal, 0.0),
                    brake=max(-predicted_pedal, 0.0),
                )
                if args.dump_inputs:
                    diagnostic_inputs.append({name: value[0].copy() for name, value in inputs.items()})
                    diagnostic_outputs.append(model_prediction.copy())
                    diagnostic_applied.append(
                        np.asarray((pending_control.steer, pending_control.throttle, pending_control.brake), dtype=np.float32)
                    )
                    diagnostic_commands.append(command)

            now = time.perf_counter()
            sim_fps = 1.0 / (now - last_time) if now > last_time else 0.0
            last_time = now
            screen = dashboard(
                sensor_images,
                state,
                command,
                model_prediction,
                pending_control,
                sim_fps,
                model_fps,
                latency_ms,
                len(state_history),
                "MODEL" if model_engaged else "TRAFFIC MANAGER",
                frame_count + 1,
                args.max_frames,
            )
            cv2.imshow("RCILv3D CARLA ONNX Inference", screen)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            frame_count += 1
    finally:
        try:
            traffic_manager.set_synchronous_mode(False)
        except RuntimeError:
            pass
        try:
            destroy_actors(client, actors)
        except RuntimeError:
            pass
        try:
            world.apply_settings(original_settings)
        except RuntimeError:
            pass
        if args.dump_inputs and diagnostic_inputs:
            dump_dir = os.path.dirname(os.path.abspath(args.dump_inputs))
            os.makedirs(dump_dir, exist_ok=True)
            np.savez_compressed(
                args.dump_inputs,
                left_img=np.stack([item["left_img"] for item in diagnostic_inputs]),
                front_img=np.stack([item["front_img"] for item in diagnostic_inputs]),
                right_img=np.stack([item["right_img"] for item in diagnostic_inputs]),
                states=np.stack([item["states"] for item in diagnostic_inputs]),
                commands=np.stack([item["commands"] for item in diagnostic_inputs]),
                controls=np.stack(diagnostic_outputs),
                applied_controls=np.stack(diagnostic_applied),
                command_names=np.asarray(diagnostic_commands),
            )
            print(f"[+] Diagnostic inputs saved: {os.path.abspath(args.dump_inputs)}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
