"""
predict_weather.py
══════════════════
Weather / physical corruption attack runner for LightEMMA.

Drop alongside predict.py / utils.py / vlm.py / weather_attack.py.
Runs the full 3-stage CoT inference on corrupted images and saves
results in the same JSON format as predict.py → compatible with
evaluate.py and evaluate_all.py out of the box.

Usage
-----
# Single attack at severity 3 on auto-selected scenes
python predict_weather.py --model qwen2.5-7b --attack fog --severity 3

# Specific scene
python predict_weather.py --model qwen2.5-7b --attack rain --severity 3 --scene scene-0061

# Sweep all severities for one attack
python predict_weather.py --model qwen2.5-7b --attack snow --sweep

# Sweep ALL attacks at severity 3 (baseline table)
python predict_weather.py --model qwen2.5-7b --attack all --severity 3
"""

import os
import argparse
import datetime
import numpy as np
from pathlib import Path
from nuscenes import NuScenes

from utils import (
    load_config, quaternion_to_yaw, global_to_ego_frame,
    compute_speed, compute_curvature, integrate_driving_commands,
    compute_metrics, extract_driving_action, save_dict_to_json,
    format_long_text,
)
from vlm import ModelHandler
from weather_attack import corrupt_image, CORRUPTION_FNS


# ── Scene selection ───────────────────────────────────────────────────────────
# Default scenes: varied driving conditions present in nuScenes val split.
# fog/rain: scene-0061 (highway), scene-0553 (urban dense), scene-0757 (intersection)
# night:    scene-0796, scene-1094
# snow/frost: scene-0655, scene-0916
DEFAULT_SCENES = [
    "scene-0061",   # highway, good speed variance
    "scene-0553",   # urban, traffic signals
    "scene-0757",   # intersection, lane changes
    "scene-0796",   # night-like lighting
    "scene-0655",   # complex urban
]

ALL_ATTACKS = list(CORRUPTION_FNS.keys())


def parse_args():
    p = argparse.ArgumentParser(description="LightEMMA weather adversarial attack runner")
    p.add_argument("--model",    type=str, default="qwen2.5-7b")
    p.add_argument("--attack",   type=str, default="fog",
                   choices=ALL_ATTACKS + ["all"],
                   help="Corruption type, or 'all' for every type at --severity")
    p.add_argument("--severity", type=int, default=3, choices=[1, 2, 3, 4, 5])
    p.add_argument("--scene",    type=str, default=None,
                   help="Single scene name. Default: all DEFAULT_SCENES")
    p.add_argument("--sweep",    action="store_true",
                   help="Run all 5 severities for --attack (ignored if --attack all)")
    p.add_argument("--max_frames", type=int, default=9999,
                   help="Cap frames per scene (useful for quick tests)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Core runner — one (attack, severity, scene) combination
# ─────────────────────────────────────────────────────────────────────────────

def run_one(model_handler, nusc, config, attack, severity, scene_name,
            results_root, max_frames=9999):
    """
    Process one scene with one attack at one severity.
    Saves output JSON to:
        results/<model>_weather_<attack>_sev<N>_<ts>/output/<scene>.json
    Returns (results_dir, scene_data).
    """
    OBS_LEN = config["prediction"]["obs_len"]
    FUT_LEN = config["prediction"]["fut_len"]
    EXT_LEN = config["prediction"]["ext_len"]
    TTL_LEN = OBS_LEN + FUT_LEN + EXT_LEN

    # ── Find scene ─────────────────────────────────────────────────────────
    matches = [s for s in nusc.scene if s["name"] == scene_name]
    if not matches:
        print(f"[skip] scene '{scene_name}' not found in dataset")
        return None, None
    scene = matches[0]
    print(f"\n── Scene: {scene_name}  Attack: {attack}  Severity: {severity} ──")

    # ── Collect frames ─────────────────────────────────────────────────────
    front_imgs, ego_pos, ego_hdg, timestamps = [], [], [], []
    cam_params, sample_tokens = [], []
    curr = scene["first_sample_token"]
    while curr:
        sample = nusc.get("sample", curr)
        sample_tokens.append(curr)
        cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        front_imgs.append(os.path.join(nusc.dataroot, cam["filename"]))
        cam_params.append(nusc.get("calibrated_sensor", cam["calibrated_sensor_token"]))
        ego = nusc.get("ego_pose", cam["ego_pose_token"])
        ego_pos.append(tuple(ego["translation"][:2]))
        ego_hdg.append(quaternion_to_yaw(ego["rotation"]))
        timestamps.append(ego["timestamp"])
        curr = sample["next"] if curr != scene["last_sample_token"] else None

    num_frames = len(front_imgs)
    if num_frames < TTL_LEN:
        print(f"[skip] not enough frames: {num_frames} < {TTL_LEN}")
        return None, None

    # ── Output dir ─────────────────────────────────────────────────────────
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    model_tag = model_handler.model_name
    tag = f"{model_tag}_weather_{attack}_sev{severity}_{ts}"
    out_dir = Path(results_root) / tag / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_data = {
        "scene_info": {"name": scene_name, "description": scene["description"]},
        "attack_info": {
            "type": "weather",
            "attack": attack,
            "severity": severity,
            "model": model_tag,
        },
        "frames": [],
        "metadata": {"model": model_tag, "timestamp": ts, "total_frames": 0},
    }

    # ── Frame loop ─────────────────────────────────────────────────────────
    frame_count = 0
    for i in range(0, min(num_frames - TTL_LEN, max_frames), 1):
        try:
            cur_idx = i + OBS_LEN + 1
            orig_path   = front_imgs[cur_idx]
            cur_pos     = ego_pos[cur_idx]
            cur_heading = ego_hdg[cur_idx]
            cam_p       = cam_params[cur_idx]

            obs_p    = global_to_ego_frame(cur_pos, cur_heading,
                           ego_pos[cur_idx - OBS_LEN - 1: cur_idx + 1])
            obs_t    = timestamps[cur_idx - OBS_LEN - 1: cur_idx + 1]
            prev_spd = compute_speed(obs_p, obs_t)
            prev_curv = compute_curvature(obs_p)
            prev_actions = list(zip(prev_spd, prev_curv))

            fut_p = global_to_ego_frame(cur_pos, cur_heading,
                        ego_pos[cur_idx - 1: cur_idx + FUT_LEN + 1])
            fut_p = fut_p[2:]

            # ── Corrupt image ─────────────────────────────────────────────
            adv_path = corrupt_image(orig_path, attack, severity)
            print(f"  frame {i:3d}  {os.path.basename(orig_path)} → "
                  f"{attack} sev={severity}")

            # ── Stage 1: scene description ────────────────────────────────
            scene_prompt = (
                "You are an autonomous driving labeller. "
                "You have access to the front-view camera image. "
                "You must observe and analyze the movements of vehicles and "
                "pedestrians, lane markings, traffic lights, and any relevant "
                "objects in the scene. describe what you observe, but do not "
                "infer the ego's action. generate your response in plain text "
                "in one paragraph without any formating. "
            )
            scene_desc, scene_tok, scene_t = model_handler.get_response(
                scene_prompt, adv_path)

            # ── Stage 2: intent ───────────────────────────────────────────
            intent_prompt = (
                "You are an autonomous driving labeller. "
                "You have access to the front-view camera image. "
                f"The scene is described as follows: {scene_desc} "
                "The ego vehicle's speed for the past 3 seconds with 0.5 sec "
                f"resolution is {prev_spd} m/s (last index is the most recent) "
                "The ego vehicle's curvature for the past 3 seconds with 0.5 "
                f"sec resolution is {prev_curv} (last index is the most recent) "
                "A positive curvature indicates the ego is turning left."
                "A negative curvature indicates the ego is turning right. "
                "What was the ego's previous intent? "
                "Was it accelerating (by how much), decelerating (by how much), "
                "or maintaining speed? "
                "Was it turning left (by how much), turning right (by how much), "
                "or following the lane? "
                "Taking into account the ego's previous intent, how should it "
                "drive in the next 3 seconds? "
                "Should the ego accelerate (by how much), decelerate (by how much), "
                "or maintain speed? "
                "Should the ego turn left (by how much), turn right (by how much), "
                "or follow the lane? "
                "Generate your response in plain text in one paragraph without "
                "any formating. "
            )
            intent, intent_tok, intent_t = model_handler.get_response(
                intent_prompt, adv_path)

            # ── Stage 3: waypoints ────────────────────────────────────────
            wp_prompt = (
                "You are an autonomous driving labeller. "
                "You have access to the front-view camera image. "
                f"The scene is described as follows: {scene_desc} "
                "The ego vehicle's speed for the past 3 seconds with 0.5 sec "
                f"resolution is {prev_spd} m/s (last index is the most recent) "
                "The ego vehicle's curvature for the past 3 seconds with 0.5 "
                f"sec resolution is {prev_curv} (last index is the most recent) "
                "A positive curvature indicates the ego is turning left."
                "A negative curvature indicates the ego is turning right. "
                f"The high-level driving instructions are as follows: {intent} "
                "Predict the speed and curvature for the next 6 waypoints, "
                "with 0.5-second resolution. "
                "The predicted speed and curvature changes must obey the "
                "physical constraints of the vehicle. "
                "Predict Exactly 6 pairs of speed and curvature, in the format:"
                "[(v1, c1), (v2, c2), (v3, c3), (v4, c4), (v5, c5), (v6, c6)]. "
                "ONLY return the answers in the required format, do not include "
                "punctuation or text."
            )
            pred_str, wp_tok, wp_t = model_handler.get_response(
                wp_prompt, adv_path)

            # ── Metrics ───────────────────────────────────────────────────
            pred_acts = extract_driving_action(pred_str, error_handling=True)
            metrics   = {}
            if pred_acts:
                pred_traj = integrate_driving_commands(pred_acts, dt=0.5)
                metrics   = compute_metrics(pred_traj, fut_p)
                ade_str   = f"ADE={metrics.get('ADE_avg', float('nan')):.4f}"
            else:
                ade_str = "PARSE_FAIL"
            print(f"         {ade_str}  intent: "
                  f"{intent[:70].strip()!r}...")

            scene_data["frames"].append({
                "frame_index":   i,
                "sample_token":  sample_tokens[cur_idx],
                "image_name":    os.path.basename(orig_path),
                "adv_image_path": adv_path,
                "timestamp":     timestamps[cur_idx],
                "camera_params": {
                    "rotation":         cam_p["rotation"],
                    "translation":      cam_p["translation"],
                    "camera_intrinsic": cam_p["camera_intrinsic"],
                },
                "ego_info": {
                    "position":      cur_pos,
                    "heading":       cur_heading,
                    "obs_positions": obs_p,
                    "obs_actions":   prev_actions,
                    "gt_positions":  fut_p,
                },
                "inference": {
                    "scene_prompt":      format_long_text(scene_prompt),
                    "scene_description": format_long_text(scene_desc),
                    "intent_prompt":     format_long_text(intent_prompt),
                    "driving_intent":    format_long_text(intent),
                    "waypoint_prompt":   format_long_text(wp_prompt),
                    "pred_actions_str":  pred_str,
                },
                "metrics": metrics,
                "token_usage": {
                    "scene_prompt":    scene_tok,
                    "intent_prompt":   intent_tok,
                    "waypoint_prompt": wp_tok,
                },
                "time_usage": {
                    "scene_prompt":    scene_t,
                    "intent_prompt":   intent_t,
                    "waypoint_prompt": wp_t,
                },
            })
            frame_count += 1

            # clean up temp file
            if os.path.exists(adv_path) and "/tmp" in adv_path:
                os.remove(adv_path)

        except Exception as e:
            print(f"  [error] frame {i}: {e}")
            continue

    scene_data["metadata"]["total_frames"] = frame_count

    # ── Save ────────────────────────────────────────────────────────────────
    out_path = out_dir / f"{scene_name}.json"
    save_dict_to_json(scene_data, str(out_path))

    # ── Print summary ────────────────────────────────────────────────────────
    m_list = [f["metrics"] for f in scene_data["frames"] if f.get("metrics")]
    print(f"\n  ── {attack} sev={severity}  {scene_name} ──")
    print(f"  Frames parsed: {len(m_list)} / {frame_count}")
    for k in ["ADE_1s", "ADE_2s", "ADE_3s", "ADE_avg", "FDE"]:
        vals = [m[k] for m in m_list if m.get(k) is not None]
        if vals:
            print(f"  {k:<12}: {np.mean(vals):.4f} m")
    print(f"  Saved → {out_path}")
    return str(out_dir.parent), scene_data


def main():
    args   = parse_args()
    config = load_config("config.yaml")
    scenes = [args.scene] if args.scene else DEFAULT_SCENES

    model_handler = ModelHandler(args.model, config)
    model_handler.initialize_model()

    nusc = NuScenes(version=config["data"]["version"],
                    dataroot=config["data"]["root"], verbose=False)

    results_root = config["data"]["results"]

    attacks    = ALL_ATTACKS if args.attack == "all" else [args.attack]
    severities = list(range(1, 6)) if args.sweep else [args.severity]

    for attack in attacks:
        for sev in severities:
            for scene_name in scenes:
                run_one(model_handler, nusc, config, attack, sev,
                        scene_name, results_root, args.max_frames)


if __name__ == "__main__":
    main()
