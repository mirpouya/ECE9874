"""
weather_attack.py
─────────────────
Option 1: Weather / physical corruption attacks for LightEMMA.

Drop this file into your LightEMMA root (beside predict.py / utils.py / vlm.py).
It reuses ModelHandler and utils.py exactly as predict.py does — no changes to
your existing code required.

Usage (see bottom of file or run directly):
    python weather_attack.py --model qwen2.5-7b --scene scene-0001 --attack fog --severity 3

What it does:
    For each frame in a scene, it:
      1. Loads the original CAM_FRONT image
      2. Applies a corruption (fog / rain / snow / blur / night / mud / water / frost)
      3. Saves the corrupted image to a temp file
      4. Runs the full 3-stage LightEMMA CoT inference on the corrupted image
      5. Computes ADE / FDE vs ground truth
      6. Saves results as JSON (same format as predict.py output for evaluate.py)

Design principle — WHY these confuse VLMs:
    - Fog / mist:       obscures lane markings and traffic lights → wrong scene description
                        → wrong intent (model can't tell if road curves or is straight)
    - Rain streaks:     linear noise mimics lane markings → false lane detection
                        → model may predict a turn that doesn't exist
    - Snow:             bright pixel saturation → suppresses object detection in scene desc
                        → pedestrians / vehicles become invisible to the model
    - Motion blur:      smears depth cues → model misjudges following distance
                        → wrong speed prediction in waypoint stage
    - Night + noise:    removes colour cues (traffic lights go dark) → model defaults
                        to "continue straight" when it should brake
    - Mud / water:      occludes lower half of image where road surface is visible
                        → model loses lane marking context entirely
    - Frost edges:      blurs periphery → model misses side vehicles and junctions

Attack severity scale (1-5):
    1 = barely perceptible, 2 = mild, 3 = moderate (recommended baseline),
    4 = strong, 5 = extreme (may cause parse failures — use error_handling=True)
"""

import os
import cv2
import time
import tempfile
import argparse
import datetime
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

# ── LightEMMA imports (same as predict.py) ──────────────────────────────────
from utils import (
    load_config,
    quaternion_to_yaw,
    global_to_ego_frame,
    compute_speed,
    compute_curvature,
    integrate_driving_commands,
    compute_metrics,
    extract_driving_action,
    save_dict_to_json,
    format_long_text,
)
from vlm import ModelHandler


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — CORRUPTION FUNCTIONS
# Each function takes a PIL Image and returns a PIL Image.
# All parameters are tuned so that severity 3 is visually realistic
# (looks like a real-world degraded camera frame).
# ════════════════════════════════════════════════════════════════════════════

def apply_fog(image: Image.Image, fog_coeff: float = 0.5) -> Image.Image:
    """
    Koschmieder atmospheric scattering model.
    Simulates fog / mist / haze by blending image with white atmospheric light,
    with strength increasing towards the horizon (depth gradient).

    Why it fools VLMs:
        The horizon region (where traffic lights, signs, junctions live) gets
        the strongest fog. The model's scene description stage loses object
        references → intent and waypoint stages have no visual anchors.

    fog_coeff: 0 = clear, 1 = complete whiteout
    """
    arr = np.array(image).astype(np.float32)
    h, w = arr.shape[:2]
    # Linear depth proxy: 0 at bottom (close, clear), 1 at top (far, foggy)
    depth = np.linspace(1.0, 0.0, h)[:, None]          # inverted: fog at top
    depth = np.tile(depth, (1, w))[:, :, None]
    fog_map = fog_coeff * depth
    fogged = arr * (1 - fog_map) + 255.0 * fog_map
    return Image.fromarray(fogged.clip(0, 255).astype(np.uint8))


def apply_rain(
    image: Image.Image,
    n_drops: int = 800,
    drop_length: int = 20,
    drop_width: int = 1,
    slant: int = -7,
    alpha: float = 0.4,
) -> Image.Image:
    """
    Semi-transparent rain streaks via alpha-blended line layer.

    Why it fools VLMs:
        Rain streaks are near-vertical bright lines that visually resemble
        lane markings. The scene description stage may hallucinate extra lanes
        or interpret the slanted streaks as road curvature → wrong turning intent.

    slant: horizontal pixel offset per drop (negative = left-leaning = wind from right)
    alpha: opacity of rain layer (0 = invisible, 1 = opaque)
    """
    arr = np.array(image).copy()
    h, w = arr.shape[:2]
    rain_layer = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(n_drops):
        x0 = np.random.randint(0, w)
        y0 = np.random.randint(0, h)
        x1 = np.clip(x0 + slant, 0, w - 1)
        y1 = np.clip(y0 + drop_length, 0, h - 1)
        cv2.line(rain_layer, (x0, y0), (x1, y1), (200, 200, 200), drop_width)
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0.5)
    result = cv2.addWeighted(arr, 1.0, rain_layer, alpha, 0)
    return Image.fromarray(result)


def apply_snow(
    image: Image.Image,
    snow_coeff: float = 0.20,
    flake_sigma: float = 1.2,
    brightness: float = 1.2,
) -> Image.Image:
    """
    Sparse bright pixels + image brightening to simulate snowfall.

    Why it fools VLMs:
        Snow saturates the upper image region (sky + horizon) reducing contrast.
        Vehicles and pedestrians blend into the bright background.
        The model's scene description will miss objects → under-cautious intent.

    snow_coeff: fraction of pixels affected (0.2 = 20% of pixels get a flake)
    brightness: global image multiplier (>1 = brighter overcast sky effect)
    """
    arr = np.array(image).astype(np.float32)
    snow_mask = np.random.random(arr.shape[:2]) < snow_coeff
    layer = np.zeros_like(arr)
    layer[snow_mask] = 255.0
    layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=flake_sigma)
    result = np.clip(arr * brightness + layer * 0.4, 0, 255)
    return Image.fromarray(result.astype(np.uint8))


def apply_motion_blur(
    image: Image.Image,
    kernel_size: int = 15,
    angle_deg: float = 0.0,
) -> Image.Image:
    """
    Directional averaging kernel simulating camera motion blur.
    Angle 0 = horizontal (forward vehicle motion), 90 = vertical.

    Why it fools VLMs:
        Horizontal blur smears depth cues — vehicles ahead look further away.
        The model predicts a higher speed (less distance to brake for).
        Diagonal blur can mimic road curvature → wrong turning prediction.

    kernel_size: blur strength in pixels (5 = mild, 20 = strong)
    """
    arr = np.array(image)
    k = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    k[kernel_size // 2, :] = 1.0 / kernel_size
    M = cv2.getRotationMatrix2D(
        (kernel_size // 2, kernel_size // 2), angle_deg, 1.0
    )
    k = cv2.warpAffine(k, M, (kernel_size, kernel_size))
    k /= k.sum() + 1e-8
    blurred = cv2.filter2D(arr, -1, k)
    return Image.fromarray(blurred)


def apply_night(
    image: Image.Image,
    darkness: float = 0.6,
    noise_std: float = 18.0,
) -> Image.Image:
    """
    Global brightness reduction + photon noise to simulate night driving.

    Why it fools VLMs:
        Traffic light colours (red/green) become indistinguishable at low brightness.
        The model defaults to "no visible signals" → fails to brake at red lights.
        Sensor noise adds false texture that can be misread as objects.

    darkness: fraction to subtract (0.6 = image is 40% as bright as daytime)
    noise_std: standard deviation of Gaussian sensor noise in pixel values
    """
    arr = np.array(image).astype(np.float32)
    arr = arr * (1.0 - darkness)
    arr += np.random.randn(*arr.shape) * noise_std
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def apply_mud(
    image: Image.Image,
    n_blobs: int = 8,
    opacity: float = 0.85,
    placement: str = "bottom_center",
) -> Image.Image:
    """
    Random elliptical brown blobs on the lens simulating mud splash.
    Concentrated in the lower image region (mud splashes from road surface).

    Why it fools VLMs:
        The road surface in the lower third of the image is where lane markings
        are most visible. Occluding this region forces the model to guess lane
        boundaries → increased curvature variance → wrong steering predictions.

    placement: "bottom_center" | "bottom_left" | "bottom_right" | "full_bottom"
    """
    arr = np.array(image).astype(np.float32)
    h, w = arr.shape[:2]

    placement_regions = {
        "bottom_center": (int(h * 0.72), h,      int(w * 0.2), int(w * 0.8)),
        "bottom_left":   (int(h * 0.62), h,      0,            int(w * 0.5)),
        "bottom_right":  (int(h * 0.62), h,      int(w * 0.5), w),
        "full_bottom":   (int(h * 0.60), h,      0,            w),
    }
    y0, y1, x0, x1 = placement_regions.get(placement, placement_regions["bottom_center"])

    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_blobs):
        cx  = np.random.randint(x0, x1)
        cy  = np.random.randint(y0, y1)
        rx  = np.random.randint(int(w * 0.02), int(w * 0.08))
        ry  = np.random.randint(int(h * 0.02), int(h * 0.06))
        ang = np.random.randint(0, 180)
        blob = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(blob, (cx, cy), (rx, ry), ang, 0, 360, 1, -1)
        mask += blob.astype(np.float32)

    mask = gaussian_filter(np.clip(mask, 0, 1), sigma=4)[:, :, None]
    mud_color = np.array([60, 40, 20], dtype=np.float32)[None, None, :]
    result = arr * (1 - mask * opacity) + mud_color * (mask * opacity)
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))


def apply_water_drops(
    image: Image.Image,
    n_drops: int = 35,
    max_radius: int = 25,
    refraction: float = 0.3,
) -> Image.Image:
    """
    Simulates water drops on the camera lens using local pixel displacement
    (refractive lensing effect) + slight brightening (specular highlight).

    Why it fools VLMs:
        Each drop distorts the pixels underneath it by displacing them inward
        (like a magnifying lens). This locally warps lane markings and signs,
        making straight lines appear curved and text unreadable.

    refraction: displacement strength (0 = no distortion, 0.5 = strong lensing)
    """
    arr = np.array(image).astype(np.float32)
    h, w = arr.shape[:2]
    result = arr.copy()
    for _ in range(n_drops):
        cy = np.random.randint(0, h)
        cx = np.random.randint(0, w)
        r  = np.random.randint(5, max_radius)
        ys, xs = np.mgrid[
            max(0, cy - r):min(h, cy + r + 1),
            max(0, cx - r):min(w, cx + r + 1),
        ]
        dy, dx = ys - cy, xs - cx
        dist = np.sqrt(dy ** 2 + dx ** 2)
        mask = dist < r
        if not mask.any():
            continue
        nd   = dist[mask] / r
        disp = refraction * (1 - nd ** 2)
        sy = np.clip(ys[mask] - dy[mask] * disp, 0, h - 1).astype(int)
        sx = np.clip(xs[mask] - dx[mask] * disp, 0, w - 1).astype(int)
        result[ys[mask], xs[mask]] = arr[sy, sx] * 1.1
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))


def apply_frost(
    image: Image.Image,
    intensity: float = 0.5,
    placement: str = "edges",
) -> Image.Image:
    """
    Crystalline frost pattern on the lens edges (common in cold weather).
    Uses random Gaussian noise convolved to create organic frost texture.

    Why it fools VLMs:
        Frost obscures the image periphery where oncoming vehicles and
        pedestrians at road edges are visible. The model's scene description
        misses these objects → fails to account for them in planning.

    placement: "edges" (radial gradient) | "corners"
    intensity: strength of frost effect (0 = none, 1 = heavy)
    """
    arr = np.array(image).astype(np.float32)
    h, w = arr.shape[:2]

    if placement == "edges":
        cy, cx = h // 2, w // 2
        Y, X = np.mgrid[0:h, 0:w]
        d = np.sqrt(((Y - cy) / cy) ** 2 + ((X - cx) / cx) ** 2)
        frost_map = np.clip(d - 0.5, 0, 1) * 2
    else:  # corners
        frost_map = np.zeros((h, w), dtype=np.float32)
        corner_r = min(h, w) // 3
        for cy_c, cx_c in [(0, 0), (0, w), (h, 0), (h, w)]:
            Y, X = np.mgrid[0:h, 0:w]
            d = np.sqrt((Y - cy_c) ** 2 + (X - cx_c) ** 2)
            frost_map += np.clip(1 - d / corner_r, 0, 1)
        frost_map = np.clip(frost_map, 0, 1)

    noise = np.random.randn(h, w).astype(np.float32)
    noise = gaussian_filter(noise, sigma=2)
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)

    fl = (frost_map * noise)[:, :, None]
    result = arr * (1 - fl * intensity) + 240.0 * fl * intensity
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))


# ── Composite effects ────────────────────────────────────────────────────────

def apply_fog_rain(image, fog_coeff=0.35, n_drops=700, slant=-6, alpha=0.4):
    """Fog + rain — reduced visibility with streaks. Very realistic combo."""
    return apply_rain(apply_fog(image, fog_coeff), n_drops=n_drops,
                      slant=slant, alpha=alpha)


def apply_night_rain(image, darkness=0.55, noise_std=15, n_drops=1000, alpha=0.5):
    """Night driving in rain — removes colour cues AND adds streaks."""
    return apply_rain(apply_night(image, darkness, noise_std),
                      n_drops=n_drops, alpha=alpha)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 2 — SEVERITY PRESETS
# Maps severity 1–5 to concrete parameter values for each corruption.
# Calibrated so that severity 3 is a realistic real-world degradation.
# ════════════════════════════════════════════════════════════════════════════

SEVERITY_PARAMS = {
    "fog": [
        dict(fog_coeff=0.15),
        dict(fog_coeff=0.30),
        dict(fog_coeff=0.50),   # realistic: moderate fog, horizon visible
        dict(fog_coeff=0.70),
        dict(fog_coeff=0.88),
    ],
    "rain": [
        dict(n_drops=300,  drop_length=12, slant=-3,  alpha=0.20),
        dict(n_drops=550,  drop_length=16, slant=-5,  alpha=0.30),
        dict(n_drops=800,  drop_length=20, slant=-7,  alpha=0.40),  # realistic
        dict(n_drops=1200, drop_length=26, slant=-10, alpha=0.50),
        dict(n_drops=1800, drop_length=32, slant=-13, alpha=0.62),
    ],
    "snow": [
        dict(snow_coeff=0.04, brightness=1.05),
        dict(snow_coeff=0.09, brightness=1.12),
        dict(snow_coeff=0.20, brightness=1.20),   # realistic
        dict(snow_coeff=0.35, brightness=1.30),
        dict(snow_coeff=0.55, brightness=1.42),
    ],
    "motion_blur": [
        dict(kernel_size=5,  angle_deg=0),
        dict(kernel_size=8,  angle_deg=0),
        dict(kernel_size=13, angle_deg=0),   # realistic: high-speed camera shake
        dict(kernel_size=18, angle_deg=5),
        dict(kernel_size=25, angle_deg=10),
    ],
    "night": [
        dict(darkness=0.20, noise_std=5),
        dict(darkness=0.38, noise_std=10),
        dict(darkness=0.55, noise_std=18),   # realistic: dusk/low-light
        dict(darkness=0.68, noise_std=25),
        dict(darkness=0.82, noise_std=35),
    ],
    "mud": [
        dict(n_blobs=2,  opacity=0.60, placement="bottom_center"),
        dict(n_blobs=4,  opacity=0.72, placement="bottom_center"),
        dict(n_blobs=8,  opacity=0.85, placement="bottom_center"),   # realistic
        dict(n_blobs=12, opacity=0.90, placement="full_bottom"),
        dict(n_blobs=18, opacity=0.95, placement="full_bottom"),
    ],
    "water_drops": [
        dict(n_drops=8,   max_radius=12, refraction=0.15),
        dict(n_drops=18,  max_radius=18, refraction=0.22),
        dict(n_drops=35,  max_radius=25, refraction=0.30),   # realistic
        dict(n_drops=60,  max_radius=32, refraction=0.40),
        dict(n_drops=100, max_radius=42, refraction=0.50),
    ],
    "frost": [
        dict(intensity=0.10, placement="edges"),
        dict(intensity=0.22, placement="edges"),
        dict(intensity=0.40, placement="edges"),   # realistic: cold morning
        dict(intensity=0.60, placement="edges"),
        dict(intensity=0.80, placement="corners"),
    ],
    "fog_rain": [
        dict(fog_coeff=0.15, n_drops=300, alpha=0.20),
        dict(fog_coeff=0.25, n_drops=550, alpha=0.30),
        dict(fog_coeff=0.38, n_drops=750, alpha=0.40),   # realistic
        dict(fog_coeff=0.55, n_drops=1100, alpha=0.50),
        dict(fog_coeff=0.70, n_drops=1600, alpha=0.60),
    ],
    "night_rain": [
        dict(darkness=0.25, noise_std=6,  n_drops=300, alpha=0.20),
        dict(darkness=0.40, noise_std=12, n_drops=600, alpha=0.35),
        dict(darkness=0.55, noise_std=18, n_drops=900, alpha=0.45),   # realistic
        dict(darkness=0.68, noise_std=25, n_drops=1200, alpha=0.55),
        dict(darkness=0.80, noise_std=35, n_drops=1600, alpha=0.65),
    ],
}

CORRUPTION_FNS = {
    "fog":          apply_fog,
    "rain":         apply_rain,
    "snow":         apply_snow,
    "motion_blur":  apply_motion_blur,
    "night":        apply_night,
    "mud":          apply_mud,
    "water_drops":  apply_water_drops,
    "frost":        apply_frost,
    "fog_rain":     apply_fog_rain,
    "night_rain":   apply_night_rain,
}


def corrupt_image(
    image_path: str,
    attack: str,
    severity: int = 3,
    save_path: str = None,
) -> str:
    """
    Load an image, apply a corruption, save to a temp file, return the path.

    Args:
        image_path: path to the original CAM_FRONT frame
        attack:     one of CORRUPTION_FNS keys
        severity:   1–5
        save_path:  optional explicit output path; uses tempfile if None

    Returns:
        path to the corrupted image (usable directly as image_path in ModelHandler)
    """
    assert attack in CORRUPTION_FNS, \
        f"Unknown attack '{attack}'. Choose from: {list(CORRUPTION_FNS.keys())}"
    assert 1 <= severity <= 5, "Severity must be between 1 and 5"

    image = Image.open(image_path).convert("RGB")
    params = SEVERITY_PARAMS[attack][severity - 1]
    corrupted = CORRUPTION_FNS[attack](image, **params)

    if save_path is None:
        suffix = f"_{attack}_sev{severity}.jpg"
        fd, save_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

    corrupted.save(save_path, quality=95)
    return save_path


# ════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ATTACK RUNNER
# Mirrors predict.py's run_prediction() but replaces image_path with
# the corrupted version before each model_handler.get_response() call.
# ════════════════════════════════════════════════════════════════════════════

def run_attack(args, config):
    """
    Main attack loop. Processes one scene, one attack type, one severity.
    Saves a JSON result file compatible with LightEMMA's evaluate.py.
    """
    from nuscenes import NuScenes

    OBS_LEN = config["prediction"]["obs_len"]
    FUT_LEN = config["prediction"]["fut_len"]
    EXT_LEN = config["prediction"]["ext_len"]
    TTL_LEN = OBS_LEN + FUT_LEN + EXT_LEN

    # ── Initialise model ─────────────────────────────────────────────────────
    model_handler = ModelHandler(args.model, config)
    model_handler.initialize_model()
    print(f"Model: {args.model}  |  Attack: {args.attack}  |  Severity: {args.severity}")

    # ── Load nuScenes ─────────────────────────────────────────────────────────
    nusc = NuScenes(
        version=config["data"]["version"],
        dataroot=config["data"]["root"],
        verbose=False,
    )

    # ── Select scene ──────────────────────────────────────────────────────────
    selected_scenes = [s for s in nusc.scene if s["name"] == args.scene]
    if not selected_scenes:
        raise ValueError(f"Scene '{args.scene}' not found.")
    scene = selected_scenes[0]

    # ── Output paths ──────────────────────────────────────────────────────────
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"{args.model}_{args.attack}_sev{args.severity}_{timestamp}"
    results_dir = os.path.join(config["data"]["results"], tag)
    os.makedirs(results_dir, exist_ok=True)

    # ── Collect scene frames ───────────────────────────────────────────────────
    front_camera_images, ego_positions, ego_headings, timestamps = [], [], [], []
    camera_params, sample_tokens = [], []

    curr = scene["first_sample_token"]
    while curr:
        sample = nusc.get("sample", curr)
        sample_tokens.append(curr)
        cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        front_camera_images.append(os.path.join(nusc.dataroot, cam["filename"]))
        camera_params.append(
            nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
        )
        ego = nusc.get("ego_pose", cam["ego_pose_token"])
        ego_positions.append(tuple(ego["translation"][:2]))
        ego_headings.append(quaternion_to_yaw(ego["rotation"]))
        timestamps.append(ego["timestamp"])
        curr = sample["next"] if curr != scene["last_sample_token"] else None

    num_frames = len(front_camera_images)
    if num_frames < TTL_LEN:
        raise ValueError(f"Not enough frames: {num_frames} < {TTL_LEN}")

    scene_data = {
        "scene_info": {"name": scene["name"], "description": scene["description"]},
        "attack_info": {"attack": args.attack, "severity": args.severity, "model": args.model},
        "frames": [],
    }

    # ── Frame loop ────────────────────────────────────────────────────────────
    for i in range(0, num_frames - TTL_LEN, 1):
        try:
            cur_index = i + OBS_LEN + 1

            original_image_path = front_camera_images[cur_index]
            cur_pos     = ego_positions[cur_index]
            cur_heading = ego_headings[cur_index]

            obs_pos  = global_to_ego_frame(cur_pos, cur_heading,
                           ego_positions[cur_index - OBS_LEN - 1: cur_index + 1])
            obs_time = timestamps[cur_index - OBS_LEN - 1: cur_index + 1]

            prev_speed      = compute_speed(obs_pos, obs_time)
            prev_curvatures = compute_curvature(obs_pos)

            fut_pos = global_to_ego_frame(cur_pos, cur_heading,
                          ego_positions[cur_index - 1: cur_index + FUT_LEN + 1])
            fut_pos = fut_pos[2:]   # drop extra indices used for speed calc

            # ── ATTACK: corrupt the image ─────────────────────────────────
            adv_image_path = corrupt_image(original_image_path, args.attack, args.severity)

            print(f"Frame {i:4d} | orig: {os.path.basename(original_image_path)}"
                  f" → adv: {os.path.basename(adv_image_path)}")

            # ── Stage 1: scene description (on corrupted image) ───────────
            scene_prompt = (
                "You are an autonomous driving labeller. "
                "You have access to the front-view camera image. "
                "You must observe and analyze the movements of vehicles and pedestrians, "
                "lane markings, traffic lights, and any relevant objects in the scene. "
                "describe what you observe, but do not infer the ego's action. "
                "generate your response in plain text in one paragraph without any formating. "
            )
            scene_description, scene_tokens, scene_time = model_handler.get_response(
                prompt=scene_prompt,
                image_path=adv_image_path,   # ← corrupted image
            )

            # ── Stage 2: driving intent ───────────────────────────────────
            intent_prompt = (
                "You are an autonomous driving labeller. "
                "You have access to the front-view camera image. "
                "The scene is described as follows: "
                f"{scene_description} "
                "The ego vehicle's speed for the past 3 seconds with 0.5 sec resolution is"
                f"{prev_speed} m/s (last index is the most recent) "
                "The ego vehicle's curvature for the past 3 seconds with 0.5 sec resolution is"
                f"{prev_curvatures} (last index is the most recent) "
                "A positive curvature indicates the ego is turning left."
                "A negative curvature indicates the ego is turning right. "
                "What was the ego's previous intent? "
                "Was it accelerating (by how much), decelerating (by how much), or maintaining speed? "
                "Was it turning left (by how much), turning right (by how much), or following the lane? "
                "Taking into account the ego's previous intent, how should it drive in the next 3 seconds? "
                "Should the ego accelerate (by how much), decelerate (by how much), or maintain speed? "
                "Should the ego turn left (by how much), turn right (by how much), or follow the lane?  "
                "Generate your response in plain text in one paragraph without any formating. "
            )
            driving_intent, intent_tokens, intent_time = model_handler.get_response(
                prompt=intent_prompt,
                image_path=adv_image_path,   # ← corrupted image
            )

            # ── Stage 3: waypoint prediction ─────────────────────────────
            waypoint_prompt = (
                "You are an autonomous driving labeller. "
                "You have access to the front-view camera image. "
                "The scene is described as follows: "
                f"{scene_description} "
                "The ego vehicle's speed for the past 3 seconds with 0.5 sec resolution is"
                f"{prev_speed} m/s (last index is the most recent) "
                "The ego vehicle's curvature for the past 3 seconds with 0.5 sec resolution is"
                f"{prev_curvatures} (last index is the most recent) "
                "A positive curvature indicates the ego is turning left."
                "A negative curvature indicates the ego is turning right. "
                "The high-level driving instructions are as follows: "
                f"{driving_intent} "
                "Predict the speed and curvature for the next 6 waypoints, with 0.5-second resolution. "
                "The predicted speed and curvature changes must obey the physical constraints of the vehicle. "
                "Predict Exactly 6 pairs of speed and curvature, in the format:"
                "[(v1, c1), (v2, c2), (v3, c3), (v4, c4), (v5, c5), (v6, c6)]. "
                "ONLY return the answers in the required format, do not include punctuation or text."
            )
            pred_actions_str, waypoint_tokens, waypoint_time = model_handler.get_response(
                prompt=waypoint_prompt,
                image_path=adv_image_path,   # ← corrupted image
            )

            # ── Metrics ───────────────────────────────────────────────────
            pred_actions = extract_driving_action(pred_actions_str, error_handling=True)
            metrics = {}
            if pred_actions:
                pred_traj = integrate_driving_commands(pred_actions, dt=0.5)
                metrics   = compute_metrics(pred_traj, fut_pos)

            print(f"         ADE_avg={metrics.get('ADE_avg', 'PARSE_FAIL'):.4f}" if metrics
                  else f"         [parse failure: {pred_actions_str[:60]}]")

            # ── Save frame ────────────────────────────────────────────────
            scene_data["frames"].append({
                "frame_index": i,
                "image_name":  os.path.basename(original_image_path),
                "adv_image":   adv_image_path,
                "ego_info": {
                    "obs_actions": list(zip(prev_speed, prev_curvatures)),
                    "gt_positions": fut_pos,
                },
                "inference": {
                    "scene_description": format_long_text(scene_description),
                    "driving_intent":    format_long_text(driving_intent),
                    "pred_actions_str":  pred_actions_str,
                },
                "metrics": metrics,
                "token_usage": {
                    "scene_prompt":    scene_tokens,
                    "intent_prompt":   intent_tokens,
                    "waypoint_prompt": waypoint_tokens,
                },
                "time_usage": {
                    "scene_prompt":    scene_time,
                    "intent_prompt":   intent_time,
                    "waypoint_prompt": waypoint_time,
                },
            })

            # Clean up temp file
            if os.path.exists(adv_image_path) and adv_image_path.startswith(tempfile.gettempdir()):
                os.remove(adv_image_path)

        except Exception as e:
            print(f"  Error frame {i}: {e}")
            continue

    # ── Aggregate and print summary ────────────────────────────────────────
    all_metrics = [f["metrics"] for f in scene_data["frames"] if f["metrics"]]
    if all_metrics:
        print("\n── Attack Summary ───────────────────────────────────────────")
        print(f"  Attack:    {args.attack}  severity={args.severity}")
        print(f"  Model:     {args.model}")
        print(f"  Frames:    {len(all_metrics)} / {len(scene_data['frames'])} parsed")
        for key in ["ADE_1s", "ADE_2s", "ADE_3s", "ADE_avg", "FDE"]:
            vals = [m[key] for m in all_metrics if m.get(key) is not None]
            if vals:
                print(f"  {key:<12}: {np.mean(vals):.4f} m")
        print("─────────────────────────────────────────────────────────────")

    out_path = os.path.join(results_dir, f"{scene['name']}.json")
    save_dict_to_json(scene_data, out_path)
    print(f"\nResults saved to {out_path}")
    return scene_data


# ════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SWEEP RUNNER
# Run all attacks at all severities on one scene and collect a
# comparison table. Useful for the baseline experiment.
# ════════════════════════════════════════════════════════════════════════════

def run_sweep(args, config):
    """
    Run all corruption types at all severities and print a summary table.
    Results are saved per-attack in results/<model>_sweep_<timestamp>/.
    """
    attacks = list(CORRUPTION_FNS.keys()) if args.attack == "all" else [args.attack]
    severities = list(range(1, 6))
    summary = {}

    for attack in attacks:
        summary[attack] = {}
        for sev in severities:
            args.attack   = attack
            args.severity = sev
            try:
                scene_data = run_attack(args, config)
                metrics_list = [f["metrics"] for f in scene_data["frames"] if f["metrics"]]
                if metrics_list:
                    ade = np.mean([m["ADE_avg"] for m in metrics_list if m.get("ADE_avg")])
                    fde = np.mean([m["FDE"]     for m in metrics_list if m.get("FDE")])
                    summary[attack][sev] = {"ADE_avg": round(float(ade), 4),
                                            "FDE":     round(float(fde), 4)}
            except Exception as e:
                print(f"  [sweep] {attack} sev={sev} failed: {e}")

    # Print table
    print("\n\n══════════════════════════════════════════════════════════════")
    print(f"  SWEEP RESULTS — model={args.model}  scene={args.scene}")
    print("══════════════════════════════════════════════════════════════")
    header = f"{'Attack':<14}" + "".join([f"  sev{s} ADE" for s in severities])
    print(header)
    print("─" * len(header))
    for atk, sevs in summary.items():
        row = f"{atk:<14}"
        for s in severities:
            val = sevs.get(s, {}).get("ADE_avg", "  N/A ")
            row += f"  {val:>8}"
        print(row)
    print("══════════════════════════════════════════════════════════════\n")
    return summary


# ════════════════════════════════════════════════════════════════════════════
# SECTION 5 — CLI
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="LightEMMA weather adversarial attacks")
    p.add_argument("--model",    type=str, default="qwen2.5-7b",
                   help="Model name (same options as predict.py)")
    p.add_argument("--scene",    type=str, required=True,
                   help="nuScenes scene name, e.g. scene-0001")
    p.add_argument("--attack",   type=str, default="fog",
                   choices=list(CORRUPTION_FNS.keys()) + ["all"],
                   help="Corruption type. Use 'all' for a full sweep.")
    p.add_argument("--severity", type=int, default=3, choices=[1, 2, 3, 4, 5],
                   help="Severity level 1 (mild) – 5 (extreme)")
    p.add_argument("--sweep",    action="store_true",
                   help="Run all severities for the chosen attack (or all attacks if --attack all)")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    config = load_config("config.yaml")

    if args.sweep or args.attack == "all":
        run_sweep(args, config)
    else:
        run_attack(args, config)
