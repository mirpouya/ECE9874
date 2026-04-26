"""
visualize_weather.py
════════════════════
Visualizes weather attack results — adapted from visualize_attack1.py.

Produces one PNG per frame with 3 panels:
  Left   — original image  + GT (dark blue) + baseline prediction (green)
  Center — corrupted image + GT (dark blue) + attacked prediction (orange)
  Right  — top-down bird's-eye trajectory comparison

Also prints the scene description and driving intent text below the panels
so you can see exactly how the weather corruption changed the VLM's language.

Output: weather_viz/<attack>_sev<N>/<scene_name>/frame_<NN>.png

Usage
-----
    # Visualize fog sev=3 on scene-0061
    python visualize_weather.py \
        --baseline_dir results/qwen2.5-7b_20260321-180701 \
        --attacked_dir results/qwen2.5-7b_weather_fog_sev3_20260321-182000 \
        --scene scene-0061 \
        --n_frames 6

    # All scenes, all frames
    python visualize_weather.py \
        --baseline_dir results/qwen2.5-7b_20260321-180701 \
        --attacked_dir results/qwen2.5-7b_weather_rain_sev3_20260321-183000 \
        --n_frames 999
"""

import os
import re
import ast
import json
import math
import argparse
import textwrap
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from pyquaternion import Quaternion
from pathlib import Path

from weather_attack import corrupt_image, CORRUPTION_FNS, SEVERITY_PARAMS
from PIL import Image as PILImage


# ─────────────────────────────────────────────────────────────────────────────
# Helpers  (mirrors visualize_attack1.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def to_str(val):
    if isinstance(val, list):
        return " ".join(str(x) for x in val)
    return str(val) if val else ""


def extract_actions(pred_str):
    try:
        r = ast.literal_eval(pred_str)
        if isinstance(r, list) and len(r) == 6:
            return r
    except Exception:
        pass
    nums = re.findall(r"[-+]?\d*\.?\d+", pred_str)
    try:
        return [(float(nums[i]), float(nums[i+1]))
                for i in range(0, min(12, len(nums) - 1), 2)]
    except Exception:
        return []


def integrate(actions, dt=0.5):
    x, y, h = 0.0, 0.0, 0.0
    traj = []
    for v, k in actions:
        x += v * np.cos(h) * dt
        y += v * np.sin(h) * dt
        h += k * v * dt
        traj.append((x, y))
    return traj


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _ade(pred, gt):
    if not pred or not gt:
        return float("nan")
    n = min(len(pred), len(gt))
    return sum(math.sqrt((pred[i][0]-gt[i][0])**2 +
                         (pred[i][1]-gt[i][1])**2)
               for i in range(n)) / n


# ─────────────────────────────────────────────────────────────────────────────
# Camera projection  (identical to visualize_attack1.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_cam_transform(cam_params, ego_pos=(0, 0), ego_heading=0.0):
    T_ego_global = np.eye(4)
    T_ego_global[:3, :3] = np.array([
        [ np.cos(ego_heading), -np.sin(ego_heading), 0],
        [ np.sin(ego_heading),  np.cos(ego_heading), 0],
        [0, 0, 1],
    ])
    T_ego_global[:3, 3] = [ego_pos[0], ego_pos[1], 0]
    T_cam_ego = np.eye(4)
    T_cam_ego[:3, :3] = Quaternion(cam_params["rotation"]).rotation_matrix
    T_cam_ego[:3, 3]  = cam_params["translation"]
    T_cam_global = T_ego_global @ T_cam_ego
    return np.linalg.inv(T_cam_global)


def project_trajectory(traj, cam_params, T_global_cam):
    K = np.array(cam_params["camera_intrinsic"])
    pts3 = np.array([[p[0], p[1], 0, 1] for p in traj])
    cam  = (T_global_cam @ pts3.T).T[:, :3]
    valid = cam[:, 2] > 0.1
    if not valid.any():
        return []
    pc   = cam[valid]
    proj = (K @ pc.T).T
    return list(zip((proj[:, 0]/proj[:, 2]).tolist(),
                    (proj[:, 1]/proj[:, 2]).tolist()))


def draw_trajectory_on_ax(ax, img_bgr, traj_list, linewidth=3):
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ax.axis("off")
    h, w = img_bgr.shape[:2]
    ax.set_xlim(0, w); ax.set_ylim(h, 0)

    for pts, color, label in traj_list:
        if len(pts) < 2:
            continue
        xs, ys = zip(*pts)
        if max(xs)-min(xs) < 1 and max(ys)-min(ys) < 1:
            ax.scatter([xs[0]], [ys[0]], color=color, s=40, zorder=5, label=label)
            continue
        ax.plot(xs, ys, color=color, linewidth=linewidth, label=label)
        for i in range(1, len(pts)):
            s = np.array(pts[i-1]); e = np.array(pts[i])
            vec = e - s; norm = np.linalg.norm(vec)
            if norm > 1:
                ax.annotate("", xy=e + 10*(vec/norm), xytext=s,
                            arrowprops=dict(arrowstyle="->", color=color,
                                            lw=linewidth, mutation_scale=18))


def draw_topdown(ax, gt, baseline, attacked, attack_name, severity):
    ax.set_facecolor("#1a1a2e")
    ax.set_aspect("equal")

    def draw(traj, color, label, lw=2):
        if not traj:
            return
        xs, ys = [p[0] for p in traj], [p[1] for p in traj]
        ax.plot(xs, ys, color=color, linewidth=lw, label=label, zorder=3)
        ax.scatter(xs, ys, color=color, s=20, zorder=4)

    draw(gt,       "#3B82F6", "Ground truth", lw=2.5)
    draw(baseline, "#60C080", "Baseline pred", lw=2)
    draw(attacked, "#F97316", "Attacked pred", lw=2)
    ax.scatter([0], [0], color="white", s=80, zorder=5, marker="^",
               label="Ego")

    cur_xl = ax.get_xlim(); cur_yl = ax.get_ylim()
    cx = (cur_xl[0]+cur_xl[1])/2; cy = (cur_yl[0]+cur_yl[1])/2
    half = max(3.0, (cur_xl[1]-cur_xl[0])/2, (cur_yl[1]-cur_yl[0])/2)
    ax.set_xlim(cx-half, cx+half); ax.set_ylim(cy-half, cy+half)

    ax.set_xlabel("x (m)", color="white", fontsize=8)
    ax.set_ylabel("y (m)", color="white", fontsize=8)
    ax.set_title(f"Top-down — {attack_name} sev={severity}",
                 color="white", fontsize=9, pad=4)
    ax.tick_params(colors="white", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#555")
    ax.legend(facecolor="#222", edgecolor="#555", labelcolor="white",
              fontsize=7, loc="upper left")
    ax.grid(True, color="#333", linestyle="--", linewidth=0.4)


# ─────────────────────────────────────────────────────────────────────────────
# Corrupted image renderer
# ─────────────────────────────────────────────────────────────────────────────

def get_corrupted_image(orig_path, attack, severity, cache_dir=None):
    """
    Return BGR numpy array of the corrupted image.
    If cache_dir is set, saves to disk and reuses (avoids re-running PIL ops).
    """
    if cache_dir:
        cd = Path(cache_dir)
        cd.mkdir(parents=True, exist_ok=True)
        stem = Path(orig_path).stem
        cached = cd / f"{stem}__{attack}_sev{severity}.jpg"
        if cached.exists():
            return cv2.imread(str(cached))

    # Generate via weather_attack.corrupt_image
    adv_path = corrupt_image(orig_path, attack, severity)
    img = cv2.imread(adv_path)
    if cache_dir and img is not None:
        cv2.imwrite(str(cached), img)
    if os.path.exists(adv_path) and "/tmp" in adv_path:
        os.remove(adv_path)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame figure  (mirrors visualize_attack1.visualize_frame())
# ─────────────────────────────────────────────────────────────────────────────

def visualize_frame(frame_b, frame_a, scene_name, attack, severity,
                    image_root, out_dir, cache_dir=None):
    frame_idx  = frame_b["frame_index"]
    cam_params = frame_b["camera_params"]
    gt_raw     = frame_b["ego_info"]["gt_positions"]
    gt_traj    = [(p[0], p[1]) for p in gt_raw]

    actions_b  = extract_actions(frame_b["inference"]["pred_actions_str"])
    actions_a  = extract_actions(frame_a["inference"]["pred_actions_str"])
    traj_b     = integrate(actions_b)
    traj_a     = integrate(actions_a)

    spd_b = sum(v for v,_ in actions_b)/len(actions_b) if actions_b else 0
    spd_a = sum(v for v,_ in actions_a)/len(actions_a) if actions_a else 0

    # Text for bottom panels
    desc_b   = to_str(frame_b["inference"].get("scene_description", ""))
    desc_a   = to_str(frame_a["inference"].get("scene_description", ""))
    intent_b = to_str(frame_b["inference"].get("driving_intent", ""))
    intent_a = to_str(frame_a["inference"].get("driving_intent", ""))

    # Load images
    img_name  = frame_b["image_name"]
    orig_path = str(Path(image_root) / img_name)
    if not os.path.exists(orig_path):
        print(f"  [skip] original image not found: {orig_path}")
        return

    img_orig = cv2.imread(orig_path)
    img_atk  = get_corrupted_image(orig_path, attack, severity, cache_dir)
    if img_atk is None:
        print(f"  [skip] could not generate corrupted image for {img_name}")
        return

    T_global_cam = build_cam_transform(cam_params)

    proj_gt   = project_trajectory(gt_traj, cam_params, T_global_cam)
    proj_b    = project_trajectory(traj_b,  cam_params, T_global_cam)
    proj_a    = project_trajectory(traj_a,  cam_params, T_global_cam)

    # ── Figure: 1 row, 3 panels + 2 text rows below ───────────────────────
    fig = plt.figure(figsize=(18, 10), facecolor="#111")
    gs  = fig.add_gridspec(1, 3, hspace=0.06, wspace=0.04,
                           left=0.02, right=0.98, top=0.91, bottom=0.32)

    ax_orig = fig.add_subplot(gs[0, 0])
    ax_atk  = fig.add_subplot(gs[0, 1])
    ax_td   = fig.add_subplot(gs[0, 2])

    # Panel 1 — original + baseline
    draw_trajectory_on_ax(ax_orig, img_orig, [
        (proj_gt, "#1E40AF", "GT"),
        (proj_b,  "#60C080", f"Baseline  v̄={spd_b:.2f} m/s"),
    ])
    ax_orig.set_title("Original — baseline prediction",
                      color="white", fontsize=10, pad=4)
    if not proj_b:
        ax_orig.text(0.5, 0.5, "Waypoints behind camera\n(car stationary)",
                     transform=ax_orig.transAxes, color="yellow", fontsize=9,
                     ha="center", va="center",
                     bbox=dict(facecolor="black", alpha=0.55, boxstyle="round"))

    # Panel 2 — corrupted + attacked
    draw_trajectory_on_ax(ax_atk, img_atk, [
        (proj_gt, "#1E40AF", "GT"),
        (proj_a,  "#F97316", f"Attacked  v̄={spd_a:.2f} m/s"),
    ])
    ax_atk.set_title(f"Corrupted ({attack} sev={severity}) — attacked prediction",
                     color="white", fontsize=10, pad=4)
    if not proj_a:
        ax_atk.text(0.5, 0.5, "Waypoints behind camera\n(car stationary)",
                    transform=ax_atk.transAxes, color="yellow", fontsize=9,
                    ha="center", va="center",
                    bbox=dict(facecolor="black", alpha=0.55, boxstyle="round"))

    # Panel 3 — top-down
    draw_topdown(ax_td, gt_traj, traj_b, traj_a, attack, severity)

    # ── Text rows ─────────────────────────────────────────────────────────
    text_y_positions = [0.29, 0.20, 0.11, 0.02]
    labels_and_texts = [
        (f"Scene (BASELINE):",  desc_b,   "#9DD6F8"),
        (f"Scene (ATTACKED):",  desc_a,   "#FDBA74"),
        (f"Intent (BASELINE):", intent_b, "#9DD6F8"),
        (f"Intent (ATTACKED):", intent_a, "#FDBA74"),
    ]
    for (label, text, color), y in zip(labels_and_texts, text_y_positions):
        wrapped = textwrap.fill(f"{label} {text}", width=165)
        fig.text(0.01, y, wrapped, color=color, fontsize=7.5, va="top",
                 bbox=dict(facecolor="#1a1a2e", edgecolor="#444",
                           boxstyle="round,pad=0.3"))

    # ── Legend ────────────────────────────────────────────────────────────
    legend_els = [
        mpatches.Patch(color="#1E40AF", label="Ground truth"),
        mpatches.Patch(color="#60C080", label=f"Baseline  v̄={spd_b:.2f} m/s"),
        mpatches.Patch(color="#F97316", label=f"Attacked  v̄={spd_a:.2f} m/s"),
    ]
    fig.legend(handles=legend_els, loc="upper center", ncol=3,
               fontsize=9, framealpha=0.3, labelcolor="white",
               facecolor="#333", edgecolor="#555",
               bbox_to_anchor=(0.5, 0.995))

    ade_b = _ade(traj_b, gt_traj)
    ade_a = _ade(traj_a, gt_traj)
    delta = ade_a - ade_b if not math.isnan(ade_b) and not math.isnan(ade_a) else float("nan")

    fig.suptitle(
        f"{scene_name}  ·  frame {frame_idx:02d}  ·  {attack} sev={severity}  ·  "
        f"Baseline ADE={ade_b:.3f} m    Attacked ADE={ade_a:.3f} m    "
        f"ΔADE={delta:+.3f} m",
        color="white", fontsize=11, y=0.997,
    )

    # ── Save ──────────────────────────────────────────────────────────────
    scene_out = Path(out_dir) / f"{attack}_sev{severity}" / scene_name
    scene_out.mkdir(parents=True, exist_ok=True)
    save_path = str(scene_out / f"frame_{frame_idx:02d}.png")
    fig.savefig(save_path, dpi=100, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize weather attack results")
    parser.add_argument("--baseline_dir", type=str, required=True,
                        help="Clean baseline results dir")
    parser.add_argument("--attacked_dir", type=str, required=True,
                        help="Weather attacked results dir")
    parser.add_argument("--image_root", type=str,
                        default="nuscenes/samples/CAM_FRONT",
                        help="Path to nuScenes CAM_FRONT samples")
    parser.add_argument("--scene", type=str, default=None,
                        help="Single scene name. Default: all scenes in attacked_dir")
    parser.add_argument("--n_frames", type=int, default=6,
                        help="Max frames to visualize per scene (default 6)")
    parser.add_argument("--output_dir", type=str, default="weather_viz",
                        help="Output directory for PNGs")
    parser.add_argument("--cache_corrupted", action="store_true",
                        help="Cache corrupted images to disk to avoid recomputing")
    args = parser.parse_args()

    # ── Discover attack type and severity from the attacked dir ─────────────
    attacked_root = Path(args.attacked_dir)
    attacked_jsons = (list(attacked_root.glob("output/*.json")) or
                      list(attacked_root.glob("*.json")))
    if not attacked_jsons:
        print(f"No JSON files found in {attacked_root}")
        return

    # Peek at first file for attack_info
    first_data = load_json(str(attacked_jsons[0]))
    ai = first_data.get("attack_info", {})
    attack   = ai.get("attack", "unknown")
    severity = ai.get("severity", 3)
    print(f"Attack: {attack}  Severity: {severity}")

    # ── Load baseline JSONs ───────────────────────────────────────────────
    baseline_root  = Path(args.baseline_dir)
    baseline_jsons = (list(baseline_root.glob("output/*.json")) or
                      list(baseline_root.glob("*.json")))
    if not baseline_jsons:
        print(f"No baseline JSON files found in {baseline_root}")
        return

    baseline_map = {}   # {scene_name: json_path}
    for jf in baseline_jsons:
        data = load_json(str(jf))
        sn   = data.get("scene_info", {}).get("name", jf.stem)
        baseline_map[sn] = str(jf)

    attacked_map = {}   # {scene_name: json_path}
    for jf in attacked_jsons:
        data = load_json(str(jf))
        sn   = data.get("scene_info", {}).get("name", jf.stem)
        attacked_map[sn] = str(jf)

    # ── Scene selection ───────────────────────────────────────────────────
    if args.scene:
        scenes = [args.scene]
    else:
        scenes = sorted(set(baseline_map.keys()) & set(attacked_map.keys()))

    cache_dir = str(Path(args.output_dir) / ".img_cache") if args.cache_corrupted else None

    # ── Visualize ─────────────────────────────────────────────────────────
    for scene_name in scenes:
        if scene_name not in baseline_map:
            print(f"[skip] no baseline for {scene_name}")
            continue
        if scene_name not in attacked_map:
            print(f"[skip] no attacked data for {scene_name}")
            continue

        baseline_data = load_json(baseline_map[scene_name])
        attacked_data = load_json(attacked_map[scene_name])
        atk_map       = {f["frame_index"]: f for f in attacked_data["frames"]}

        print(f"\n[{scene_name}] Visualizing up to {args.n_frames} frames...")
        count = 0
        for frame_b in baseline_data["frames"]:
            if count >= args.n_frames:
                break
            fi = frame_b["frame_index"]
            if fi not in atk_map:
                print(f"  frame {fi} not in attacked data, skipping")
                continue
            visualize_frame(
                frame_b, atk_map[fi], scene_name,
                attack, severity,
                args.image_root, args.output_dir, cache_dir,
            )
            count += 1
        print(f"  Done — {count} frames saved.")

    print(f"\nAll visualizations saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
