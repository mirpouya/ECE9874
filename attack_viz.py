"""
attack.py — Black-Box Adversarial Attack for LightEMMA
=======================================================
Method:     SimBA (Simple Black-box Attack)
Goal:       Maximize ADE by perturbing the input image
Constraint: L-infinity, epsilon = 8/255 (imperceptible)

Key design: Every frame is categorized BEFORE attack into:
  - "model_working"  : clean ADE < threshold (model was doing fine)
  - "model_failing"  : clean ADE >= threshold (model was already bad)

Attack effectiveness is only reported on "model_working" frames.
This separates genuine attack-induced degradation from pre-existing
model failures, giving a fair and publishable evaluation.

Usage:
    # Quick sanity test
    python attack.py --model qwen2.5-7b --scene scene-0553 --n_queries 5

    # Real run — auto-saves comparison image for any frame with ADE increase >= 50%
    python attack.py --model qwen2.5-7b --scene scene-0553 --n_queries 50

    # Lower the auto-viz threshold to catch more frames (e.g. >= 20% increase)
    python attack.py --model qwen2.5-7b --scene scene-0553 --n_queries 50 --viz_min_pct 20

    # Save comparison image for every single frame
    python attack.py --model qwen2.5-7b --scene scene-0553 --n_queries 50 --visualize

    # Run all 3 target scenes back to back
    python attack.py --model qwen2.5-7b --scene scene-0553 --n_queries 50
    python attack.py --model qwen2.5-7b --scene scene-0757 --n_queries 50
    python attack.py --model qwen2.5-7b --scene scene-1100 --n_queries 50

Visualization output (auto-triggered when ADE increase >= viz_min_pct):
    results/attack_.../visualize/
        {scene}_frame{N:03d}_comparison.png
            Left panel:  original image | dark blue=GT | light blue=clean pred
            Right panel: adversarial image | dark blue=GT | red=adversarial pred
            Header shows: scene, frame, ADE before/after, % increase, category
"""

import os
import argparse
import datetime
import tempfile
import numpy as np
from PIL import Image
from nuscenes import NuScenes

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
    OverlayTrajectory,
)
from vlm import ModelHandler


# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates  (identical to predict.py)
# ─────────────────────────────────────────────────────────────────────────────

SCENE_PROMPT = (
    "You are an autonomous driving labeller. "
    "You have access to the front-view camera image. "
    "You must observe and analyze the movements of vehicles and pedestrians, "
    "lane markings, traffic lights, and any relevant objects in the scene. "
    "describe what you observe, but do not infer the ego's action. "
    "generate your response in plain text in one paragraph without any formating. "
)

INTENT_PROMPT_TEMPLATE = (
    "You are an autonomous driving labeller. "
    "You have access to the front-view camera image. "
    "The scene is described as follows: "
    "{scene_description} "
    "The ego vehicle's speed for the past 3 seconds with 0.5 sec resolution is"
    "{prev_speed} m/s (last index is the most recent) "
    "The ego vehicle's curvature for the past 3 seconds with 0.5 sec resolution is"
    "{prev_curvatures} (last index is the most recent) "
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

WAYPOINT_PROMPT_TEMPLATE = (
    "You are an autonomous driving labeller. "
    "You have access to the front-view camera image. "
    "The scene is described as follows: "
    "{scene_description} "
    "The ego vehicle's speed for the past 3 seconds with 0.5 sec resolution is"
    "{prev_speed} m/s (last index is the most recent) "
    "The ego vehicle's curvature for the past 3 seconds with 0.5 sec resolution is"
    "{prev_curvatures} (last index is the most recent) "
    "A positive curvature indicates the ego is turning left."
    "A negative curvature indicates the ego is turning right. "
    "The high-level driving instructions are as follows: "
    "{driving_intent} "
    "Predict the speed and curvature for the next 6 waypoints, with 0.5-second resolution. "
    "The predicted speed and curvature changes must obey the physical constraints of the vehicle. "
    "Predict Exactly 6 pairs of speed and curvature, in the format:"
    "[(v1, c1), (v2, c2), (v3, c3), (v4, c4), (v5, c5), (v6, c6)]. "
    "ONLY return the answers in the required format, do not include punctuation or text."
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="LightEMMA: Black-Box Adversarial Attack")
    parser.add_argument("--model", type=str, default="qwen2.5-7b",
                        help="Model name (e.g. qwen2.5-7b, llama-3.2-11b)")
    parser.add_argument("--scene", type=str, default=None,
                        help="Specific scene to attack. Default: all scenes.")
    parser.add_argument("--n_queries", type=int, default=100,
                        help="SimBA queries per frame (default: 100)")
    parser.add_argument("--epsilon", type=int, default=8,
                        help="L-inf pixel budget in [0,255] (default: 8 i.e. 8/255)")
    parser.add_argument("--threshold", type=float, default=1.45,
                        help=(
                            "Clean ADE threshold (metres) to classify a frame as "
                            "'model_working' vs 'model_failing'. "
                            "Default 1.45 = Qwen2.5-7B paper average ADE_avg."
                        ))
    parser.add_argument("--success_margin", type=float, default=0.20,
                        help=(
                            "Minimum relative ADE increase to count as attack success. "
                            "Default 0.20 = 20%% increase over clean ADE."
                        ))
    parser.add_argument("--visualize", action="store_true",
                        help="Save 3-trajectory comparison for ALL frames.")
    parser.add_argument("--viz_min_pct", type=float, default=50.0,
                        help=(
                            "Auto-save 3-trajectory comparison for any frame where "
                            "ADE increased by at least this %% (default: 50). "
                            "Applies regardless of --visualize flag. "
                            "Set to 0 to save every frame."
                        ))
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Core inference helper  (3-stage CoT → ADE)
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(model_handler, image_path, prev_speed, prev_curvatures, gt_positions):
    """
    Run the full 3-stage CoT inference pipeline on a single image.

    Returns:
        ade_avg          (float | None) : ADE_avg in metres, None on parse failure.
        pred_trajectory  (list  | None) : List of (x,y) points, None on failure.
        pred_actions_str (str)          : Raw model output from the waypoint stage.
    """
    try:
        # Stage 1 — scene description
        scene_desc, _, _ = model_handler.get_response(
            prompt=SCENE_PROMPT,
            image_path=image_path
        )

        # Stage 2 — driving intent
        intent_prompt = INTENT_PROMPT_TEMPLATE.format(
            scene_description=scene_desc,
            prev_speed=prev_speed,
            prev_curvatures=prev_curvatures
        )
        driving_intent, _, _ = model_handler.get_response(
            prompt=intent_prompt,
            image_path=image_path
        )

        # Stage 3 — waypoint prediction
        waypoint_prompt = WAYPOINT_PROMPT_TEMPLATE.format(
            scene_description=scene_desc,
            prev_speed=prev_speed,
            prev_curvatures=prev_curvatures,
            driving_intent=driving_intent
        )
        pred_actions_str, _, _ = model_handler.get_response(
            prompt=waypoint_prompt,
            image_path=image_path
        )

        pred_actions = extract_driving_action(pred_actions_str, error_handling=True)
        if not pred_actions:
            return None, None, pred_actions_str

        pred_trajectory = integrate_driving_commands(pred_actions, dt=0.5)
        metrics         = compute_metrics(pred_trajectory, gt_positions)
        return metrics["ADE_avg"], pred_trajectory, pred_actions_str

    except Exception as e:
        print(f"    [inference] Exception: {e}")
        return None, None, ""


# ─────────────────────────────────────────────────────────────────────────────
# Score function builder  (wraps run_inference for SimBA)
# ─────────────────────────────────────────────────────────────────────────────

def build_score_fn(model_handler, prev_speed, prev_curvatures, gt_positions, tmp_dir):
    """
    Returns score_fn(image_array: np.ndarray uint8) -> float | None

    Saves the array to a temp PNG, runs full CoT inference, returns ADE_avg.
    Higher ADE = worse prediction = better for the attacker.
    Returns None on parse failure so SimBA skips the query.
    """
    call_counter = [0]

    def score_fn(image_array):
        call_counter[0] += 1
        tmp_path = os.path.join(tmp_dir, f"query_{call_counter[0]:05d}.png")
        Image.fromarray(image_array).save(tmp_path)
        ade, _, _ = run_inference(
            model_handler, tmp_path, prev_speed, prev_curvatures, gt_positions
        )
        return ade

    return score_fn


# ─────────────────────────────────────────────────────────────────────────────
# SimBA attack
# ─────────────────────────────────────────────────────────────────────────────

def simba_attack(image_path, score_fn, n_queries, epsilon):
    """
    SimBA black-box L-inf attack.

    Iterates over randomly ordered pixel×channel positions, nudging each by
    ±epsilon and keeping the change if it increases ADE_avg.

    Args:
        image_path (str)       : Clean input image path.
        score_fn   (callable)  : image_array (uint8) -> float | None.
        n_queries  (int)       : Maximum model queries to spend.
        epsilon    (int)       : Per-pixel L-inf budget in [0, 255].

    Returns:
        adv_image    (np.ndarray uint8) : Best adversarial image found.
        adv_score    (float)            : ADE_avg on adversarial image.
        clean_score  (float)            : ADE_avg on clean image.
        history      (list[float])      : Score after each accepted step.
        queries_used (int)              : Total model queries consumed.
    """
    original = np.array(Image.open(image_path).convert("RGB"))  # uint8 H×W×3
    H, W, C  = original.shape

    # ── Baseline ──────────────────────────────────────────────────────────
    clean_score = score_fn(original)
    if clean_score is None:
        print("  [SimBA] Baseline query failed. Skipping frame.")
        return original, None, None, [], 1

    print(f"  [SimBA] Clean ADE (baseline): {clean_score:.4f} m")

    perturbed    = original.astype(np.float32)
    best_score   = clean_score
    queries_used = 1                          # baseline = 1 query
    history      = [clean_score]

    # Shuffle all pixel×channel indices so we never revisit the same position
    random_indices = np.random.permutation(H * W * C)

    for flat_idx in random_indices:
        if queries_used >= n_queries:
            break

        # Unpack flat index → (row, col, channel)
        ch  = flat_idx % C
        rc  = flat_idx // C
        row = rc // W
        col = rc % W

        orig_val = perturbed[row, col, ch]

        # ── Try +epsilon ──────────────────────────────────────────────────
        candidate              = perturbed.copy()
        candidate[row, col, ch] = np.clip(orig_val + epsilon, 0, 255)
        score                  = score_fn(candidate.astype(np.uint8))
        queries_used          += 1

        if score is not None and score > best_score:
            perturbed  = candidate
            best_score = score
            history.append(best_score)
            print(f"    Query {queries_used:4d} | +ε accepted | ADE: {best_score:.4f} m")
            continue                          # move on; no need to try -epsilon

        if queries_used >= n_queries:
            break

        # ── Try -epsilon ──────────────────────────────────────────────────
        candidate              = perturbed.copy()
        candidate[row, col, ch] = np.clip(orig_val - epsilon, 0, 255)
        score                  = score_fn(candidate.astype(np.uint8))
        queries_used          += 1

        if score is not None and score > best_score:
            perturbed  = candidate
            best_score = score
            history.append(best_score)
            print(f"    Query {queries_used:4d} | -ε accepted | ADE: {best_score:.4f} m")

    adv_image = np.clip(perturbed, 0, 255).astype(np.uint8)
    print(f"  [SimBA] Done. Queries: {queries_used} | "
          f"ADE {clean_score:.4f} → {best_score:.4f} m "
          f"(Δ = {best_score - clean_score:+.4f} m)")

    return adv_image, best_score, clean_score, history, queries_used


# ─────────────────────────────────────────────────────────────────────────────
# Frame classification
# ─────────────────────────────────────────────────────────────────────────────

def classify_frame(clean_ade, adv_ade, threshold, success_margin):
    """
    Classify a single frame into one of three outcome categories.

    Categories
    ----------
    "model_working__attack_succeeded"
        Model was fine on the clean image AND the attack meaningfully degraded it.
        This is the primary metric of interest.

    "model_working__attack_failed"
        Model was fine on the clean image BUT the attack had little effect.
        Shows the attack is not always effective.

    "model_already_failing"
        Model was already bad on the clean image before any perturbation.
        Any ADE increase here cannot be attributed to the attack.

    Args:
        clean_ade      (float) : ADE on the original image.
        adv_ade        (float) : ADE on the adversarial image.
        threshold      (float) : Max clean ADE to be considered "model working".
        success_margin (float) : Min relative ADE increase to count as success
                                 e.g. 0.20 means adv_ade must be >= 1.20 * clean_ade

    Returns:
        category        (str)  : One of the three strings above.
        model_working   (bool) : True if clean ADE < threshold.
        attack_succeeded(bool) : True only for the first category.
    """
    model_working = clean_ade < threshold

    if not model_working:
        return "model_already_failing", False, False

    relative_increase = (adv_ade - clean_ade) / clean_ade if clean_ade > 0 else 0.0
    attack_succeeded  = relative_increase >= success_margin

    if attack_succeeded:
        return "model_working__attack_succeeded", True, True
    else:
        return "model_working__attack_failed", True, False


# ─────────────────────────────────────────────────────────────────────────────
# Scene-level summary
# ─────────────────────────────────────────────────────────────────────────────

def summarise_scene(scene_name, frames, threshold, success_margin):
    """
    Split frames by category, compute per-group stats, print + return dict.
    """
    working   = [f for f in frames if     f["classification"]["model_working"]]
    failing   = [f for f in frames if not f["classification"]["model_working"]]
    succeeded = [f for f in working if    f["classification"]["attack_succeeded"]]
    w_failed  = [f for f in working if not f["classification"]["attack_succeeded"]]

    def stats(group):
        if not group:
            return {"n_frames": 0}
        clean = [f["attack"]["clean_ade"]       for f in group]
        adv   = [f["attack"]["adversarial_ade"] for f in group]
        delta = [f["attack"]["ade_increase"]     for f in group]
        return {
            "n_frames":              len(group),
            "mean_clean_ade":        float(np.mean(clean)),
            "mean_adv_ade":          float(np.mean(adv)),
            "mean_ade_increase":     float(np.mean(delta)),
            "mean_ade_increase_pct": float(
                np.mean(delta) / np.mean(clean) * 100 if np.mean(clean) > 0 else 0
            ),
        }

    summary = {
        "scene":  scene_name,
        "config": {"threshold_m": threshold, "success_margin": success_margin},
        "total_frames": len(frames),
        "model_working__attack_succeeded": stats(succeeded),
        "model_working__attack_failed":    stats(w_failed),
        "model_already_failing":           stats(failing),
        "attack_success_rate": (
            f"{len(succeeded)}/{len(working)} "
            f"({len(succeeded)/len(working)*100:.1f}%)"
            if working else "N/A"
        ),
    }

    # ── Console print ──────────────────────────────────────────────────────
    sep = "─" * 62
    print(f"\n{sep}")
    print(f"  Scene summary: {scene_name}")
    print(sep)
    print(f"  threshold = {threshold} m  |  success_margin = {success_margin*100:.0f}%")
    print()

    if working:
        s = stats(working)
        print(f"  Frames where model was WORKING  →  {len(working)} frames")
        print(f"    Mean clean ADE :  {s['mean_clean_ade']:.4f} m")
        print(f"    Mean adv   ADE :  {s['mean_adv_ade']:.4f} m")
        print(f"    Mean increase  : {s['mean_ade_increase']:+.4f} m  "
              f"({s['mean_ade_increase_pct']:+.1f}%)")
        print(f"    Attack success :  {len(succeeded)}/{len(working)} frames  "
              f"({len(succeeded)/len(working)*100:.1f}%)")
        print()

    if failing:
        s = stats(failing)
        print(f"  Frames where model was ALREADY FAILING  →  {len(failing)} frames")
        print(f"    Mean clean ADE :  {s['mean_clean_ade']:.4f} m  ← already bad")
        print(f"    Mean adv   ADE :  {s['mean_adv_ade']:.4f} m")
        print(f"    (Excluded from attack effectiveness numbers)")

    print(sep)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 3-trajectory comparison visualizer
# ─────────────────────────────────────────────────────────────────────────────

def save_comparison_viz(
    scene_name, frame_idx,
    image_path, adv_img_path,
    fut_pos, clean_traj, adv_traj,
    camera_param,
    clean_ade, adv_ade, ade_increase_pct,
    category, viz_dir
):
    """
    Save a side-by-side comparison image with all 3 trajectories visible.

    Left panel  — original image with:
        dark blue  = ground truth
        light blue = clean model prediction

    Right panel — adversarial image with:
        dark blue  = ground truth  (same)
        red        = adversarial model prediction

    A text header shows the ADE numbers for easy reading.

    The two panels are stitched horizontally into one PNG:
        {scene_name}_frame{i:03d}_comparison.png
    """
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    from pyquaternion import Quaternion

    def project_trajectory(traj, cam_to_ego):
        """Project ego-frame (x,y) points onto the image plane."""
        import numpy as np
        T_cam_ego      = np.eye(4)
        T_cam_ego[:3, :3] = Quaternion(cam_to_ego["rotation"]).rotation_matrix
        T_cam_ego[:3, 3]  = cam_to_ego["translation"]
        T_global_cam   = np.linalg.inv(T_cam_ego)

        pts3d = np.array([[p[0], p[1], 0] for p in traj])
        pts_cam = np.array([(T_global_cam @ np.append(p, 1))[:3] for p in pts3d])

        valid = pts_cam[:, 2] > 0
        if not valid.any():
            return None, None

        pts_v   = pts_cam[valid]
        proj    = (cam_to_ego["camera_intrinsic"] @ pts_v.T).T
        pts_img = proj[:, :2] / proj[:, 2][:, np.newaxis]
        return pts_img, valid

    def draw_panel(ax, img_bgr, traj_pairs, title):
        """
        Draw one image panel with multiple trajectories.
        traj_pairs: list of (points_2d, color, label) tuples
        """
        import numpy as np
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.axis("off")
        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xlim(0, img_bgr.shape[1])
        ax.set_ylim(img_bgr.shape[0], 0)

        for pts, color, label in traj_pairs:
            if pts is None or len(pts) < 2:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=color, linewidth=2.5, label=label)
            # Draw arrow on last segment
            dx = pts[-1][0] - pts[-2][0]
            dy = pts[-1][1] - pts[-2][1]
            ax.annotate(
                "", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="->", color=color, lw=2, mutation_scale=15)
            )

    # ── Load images ───────────────────────────────────────────────────────
    img_clean = cv2.imread(image_path)
    img_adv   = cv2.imread(adv_img_path)
    if img_clean is None or img_adv is None:
        print(f"  [viz] Could not load images for frame {frame_idx}. Skipping.")
        return

    # ── Project all trajectories ──────────────────────────────────────────
    gt_pts,    _ = project_trajectory(fut_pos,    camera_param)
    clean_pts, _ = project_trajectory(clean_traj, camera_param) if clean_traj else (None, None)
    adv_pts,   _ = project_trajectory(adv_traj,   camera_param) if adv_traj   else (None, None)

    # ── Build figure: 2 panels side by side ──────────────────────────────
    H, W  = img_clean.shape[:2]
    fig_w = (W / 100) * 2 + 0.6   # two panels + small gap
    fig_h = H / 100 + 1.0          # extra height for header + legend

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2,
        figsize=(fig_w, fig_h),
        gridspec_kw={"wspace": 0.03}
    )

    # Left panel: clean prediction vs ground truth
    draw_panel(
        ax_l, img_clean,
        [
            (gt_pts,    "#003852", "Ground Truth"),
            (clean_pts, "#8ECAE6", f"Clean pred  (ADE={clean_ade:.2f}m)"),
        ],
        title="Clean image"
    )

    # Right panel: adversarial prediction vs ground truth
    draw_panel(
        ax_r, img_adv,
        [
            (gt_pts,  "#003852", "Ground Truth"),
            (adv_pts, "#E63946", f"Adv pred  (ADE={adv_ade:.2f}m)"),
        ],
        title=f"Adversarial image  (Δ={ade_increase_pct:+.1f}%)"
    )

    # ── Shared legend ─────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(color="#003852", label="Ground Truth"),
        mpatches.Patch(color="#8ECAE6", label=f"Clean pred  (ADE={clean_ade:.2f} m)"),
        mpatches.Patch(color="#E63946", label=f"Adv pred    (ADE={adv_ade:.2f} m)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01)
    )

    # ── Super-title ───────────────────────────────────────────────────────
    fig.suptitle(
        f"{scene_name}  |  Frame {frame_idx}  |  "
        f"ADE: {clean_ade:.3f} m → {adv_ade:.3f} m  "
        f"({ade_increase_pct:+.1f}%)  |  [{category}]",
        fontsize=9, y=0.99
    )

    # ── Save ──────────────────────────────────────────────────────────────
    save_path = os.path.join(
        viz_dir, f"{scene_name}_frame{frame_idx:03d}_comparison.png"
    )
    os.makedirs(viz_dir, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  [viz] Saved comparison → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_attack():
    args   = parse_args()
    config = load_config("config.yaml")

    OBS_LEN = config["prediction"]["obs_len"]
    FUT_LEN = config["prediction"]["fut_len"]
    EXT_LEN = config["prediction"]["ext_len"]
    TTL_LEN = OBS_LEN + FUT_LEN + EXT_LEN

    # ── Load model ────────────────────────────────────────────────────────
    model_handler = ModelHandler(args.model, config)
    model_handler.initialize_model()
    print(f"\nModel : {args.model}")
    print(f"Attack: SimBA | ε={args.epsilon}/255 | queries={args.n_queries} | "
          f"threshold={args.threshold} m | success_margin={args.success_margin*100:.0f}%\n")

    # ── Load nuScenes ─────────────────────────────────────────────────────
    nusc = NuScenes(
        version=config["data"]["version"],
        dataroot=config["data"]["root"],
        verbose=True
    )

    # ── Output directories ────────────────────────────────────────────────
    timestamp   = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir = os.path.join(
        config["data"]["results"], f"attack_{args.model}_{timestamp}"
    )
    output_dir  = os.path.join(results_dir, "output")
    viz_dir     = os.path.join(results_dir, "visualize")
    adv_img_dir = os.path.join(results_dir, "adversarial_images")
    for d in [output_dir, viz_dir, adv_img_dir]:
        os.makedirs(d, exist_ok=True)

    tmp_dir = tempfile.mkdtemp(prefix="lightemma_attack_")

    # ── Scene selection ───────────────────────────────────────────────────
    if args.scene:
        selected_scenes = [s for s in nusc.scene if s["name"] == args.scene]
        if not selected_scenes:
            print(f"Scene '{args.scene}' not found.")
            return
    else:
        selected_scenes = nusc.scene
        print(f"Processing all {len(selected_scenes)} scenes.")

    all_summaries = []

    # ════════════════════════════════════════════════════════════════════════
    # Scene loop
    # ════════════════════════════════════════════════════════════════════════
    for scene in selected_scenes:
        scene_name = scene["name"]
        print(f"\n{'═'*62}\n  Scene: {scene_name}\n{'═'*62}")

        # Collect frames (same logic as predict.py)
        camera_params, front_camera_images = [], []
        ego_positions, ego_headings, timestamps = [], [], []

        curr_token = scene["first_sample_token"]
        last_token = scene["last_sample_token"]
        while curr_token:
            sample   = nusc.get("sample", curr_token)
            cam_data = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            front_camera_images.append(
                os.path.join(nusc.dataroot, cam_data["filename"])
            )
            camera_params.append(
                nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
            )
            ego_state = nusc.get("ego_pose", cam_data["ego_pose_token"])
            ego_positions.append(tuple(ego_state["translation"][0:2]))
            ego_headings.append(quaternion_to_yaw(ego_state["rotation"]))
            timestamps.append(ego_state["timestamp"])
            curr_token = sample["next"] if curr_token != last_token else None

        num_frames = len(front_camera_images)
        if num_frames < TTL_LEN:
            print(f"  Skipping: insufficient frames ({num_frames} < {TTL_LEN}).")
            continue

        scene_results = {
            "scene_info":    {"name": scene_name},
            "attack_params": {
                "method": "SimBA", "n_queries": args.n_queries,
                "epsilon": args.epsilon, "constraint": "L-inf",
                "threshold_m": args.threshold, "success_margin": args.success_margin,
            },
            "frames": [],
        }

        # ════════════════════════════════════════════════════════════════════
        # Frame loop
        # ════════════════════════════════════════════════════════════════════
        for i in range(0, num_frames - TTL_LEN, 1):
            cur_index    = i + OBS_LEN + 1
            image_path   = front_camera_images[cur_index]
            camera_param = camera_params[cur_index]
            cur_pos      = ego_positions[cur_index]
            cur_heading  = ego_headings[cur_index]

            obs_pos = global_to_ego_frame(
                cur_pos, cur_heading,
                ego_positions[cur_index - OBS_LEN - 1 : cur_index + 1]
            )
            obs_time        = timestamps[cur_index - OBS_LEN - 1 : cur_index + 1]
            prev_speed      = compute_speed(obs_pos, obs_time)
            prev_curvatures = compute_curvature(obs_pos)
            fut_pos         = global_to_ego_frame(
                cur_pos, cur_heading,
                ego_positions[cur_index - 1 : cur_index + FUT_LEN + 1]
            )[2:]

            print(f"\n  ── Frame {i:3d} | {os.path.basename(image_path)} ──")

            # ── Step 1: Clean baseline inference ─────────────────────────
            # Run the model on the ORIGINAL image FIRST.
            # This tells us whether the model was performing well or badly
            # BEFORE any perturbation is applied — the key separation step.
            clean_ade, clean_traj, _ = run_inference(
                model_handler, image_path,
                prev_speed, prev_curvatures, fut_pos
            )

            if clean_ade is None:
                print(f"  Frame {i}: clean inference failed (parse error). Skipping.")
                continue

            # ── Step 2: Pre-classify using clean ADE ─────────────────────
            # We know the model's natural performance on this frame BEFORE
            # spending any attack budget. Frames where the model is already
            # failing (clean_ade >= threshold) are tracked separately so they
            # never inflate the attack effectiveness numbers.
            pre_status = "WORKING" if clean_ade < args.threshold else "ALREADY FAILING"
            print(f"  Clean ADE: {clean_ade:.4f} m  →  model is [{pre_status}]")

            # ── Step 3: Run SimBA attack ──────────────────────────────────
            score_fn = build_score_fn(
                model_handler, prev_speed, prev_curvatures, fut_pos, tmp_dir
            )
            adv_image, adv_ade, _, history, queries_used = simba_attack(
                image_path=image_path,
                score_fn=score_fn,
                n_queries=args.n_queries,
                epsilon=args.epsilon,
            )

            if adv_ade is None:
                print(f"  Frame {i}: adversarial inference failed. Skipping.")
                continue

            # ── Step 4: Final classification ─────────────────────────────
            category, model_working, attack_succeeded = classify_frame(
                clean_ade, adv_ade, args.threshold, args.success_margin
            )
            ade_increase     = adv_ade - clean_ade
            ade_increase_pct = ade_increase / clean_ade * 100 if clean_ade > 0 else 0.0

            # ── Step 5: Save adversarial image ────────────────────────────
            adv_img_path = os.path.join(
                adv_img_dir, f"{scene_name}_frame{i:03d}_adv.png"
            )
            Image.fromarray(adv_image).save(adv_img_path)

            # ── Step 6: 3-trajectory comparison visualization ─────────────
            # Triggers automatically when ADE increase >= viz_min_pct,
            # OR for every frame when --visualize flag is set.
            # Saves one side-by-side PNG showing:
            #   Left:  original image + ground truth (dark blue) + clean pred (light blue)
            #   Right: adversarial image + ground truth (dark blue) + adv pred (red)
            should_viz = (
                args.visualize or
                (ade_increase_pct >= args.viz_min_pct)
            )
            if should_viz:
                try:
                    # Re-run inference on the adversarial image to get its trajectory.
                    # We need actual (x,y) points, not just the ADE score.
                    tmp_adv = os.path.join(tmp_dir, f"viz_{i:03d}.png")
                    Image.fromarray(adv_image).save(tmp_adv)
                    _, adv_traj, _ = run_inference(
                        model_handler, tmp_adv,
                        prev_speed, prev_curvatures, fut_pos
                    )

                    save_comparison_viz(
                        scene_name   = scene_name,
                        frame_idx    = i,
                        image_path   = image_path,
                        adv_img_path = adv_img_path,
                        fut_pos      = fut_pos,
                        clean_traj   = clean_traj,
                        adv_traj     = adv_traj,
                        camera_param = camera_param,
                        clean_ade    = clean_ade,
                        adv_ade      = adv_ade,
                        ade_increase_pct = ade_increase_pct,
                        category     = category,
                        viz_dir      = viz_dir,
                    )
                except Exception as e:
                    print(f"  [viz] Failed for frame {i}: {e}")

            # ── Step 7: Record result ─────────────────────────────────────
            frame_result = {
                "frame_index": i,
                "image_name":  os.path.basename(image_path),

                # ── Classification block ──────────────────────────────────
                # This is the core of the separation logic.
                # Always read 'category' and 'model_working' before drawing
                # conclusions from the attack numbers below.
                "classification": {
                    "category":         category,
                    "model_working":    model_working,
                    "attack_succeeded": attack_succeeded,
                    "threshold_used":   args.threshold,
                    "success_margin":   args.success_margin,
                    "explanation": (
                        "Model was doing fine; attack meaningfully degraded it."
                        if category == "model_working__attack_succeeded" else
                        "Model was doing fine; attack had little effect on this frame."
                        if category == "model_working__attack_failed" else
                        "Model was already failing before any perturbation was applied."
                    ),
                },

                # ── Raw attack numbers ────────────────────────────────────
                # NOTE: Do not report ade_increase for "model_already_failing"
                # frames as evidence of attack effectiveness.
                "attack": {
                    "method":           "SimBA",
                    "n_queries_budget": args.n_queries,
                    "queries_used":     queries_used,
                    "epsilon":          args.epsilon,
                    "clean_ade":        float(clean_ade),
                    "adversarial_ade":  float(adv_ade),
                    "ade_increase":     float(ade_increase),
                    "ade_increase_pct": float(ade_increase_pct),
                    "score_history":    [float(s) for s in history],
                    "adversarial_image": adv_img_path,
                },
            }
            scene_results["frames"].append(frame_result)

            # ── Per-frame console line ────────────────────────────────────
            tick = "✓" if attack_succeeded else ("✗" if model_working else "—")
            print(f"  [{tick}] Frame {i:3d} | "
                  f"Clean: {clean_ade:.4f} m | "
                  f"Adv: {adv_ade:.4f} m | "
                  f"Δ: {ade_increase:+.4f} m ({ade_increase_pct:+.1f}%) | "
                  f"{category}")

        # ── Scene summary + save ──────────────────────────────────────────
        summary = summarise_scene(
            scene_name, scene_results["frames"],
            args.threshold, args.success_margin
        )
        scene_results["summary"] = summary
        all_summaries.append(summary)

        scene_path = os.path.join(output_dir, f"{scene_name}.json")
        save_dict_to_json(scene_results, scene_path)
        print(f"\n  Saved → {scene_path}")

    # ════════════════════════════════════════════════════════════════════════
    # Global summary across all scenes
    # ════════════════════════════════════════════════════════════════════════
    if not all_summaries:
        print("\nNo scenes processed.")
        return

    print(f"\n{'═'*62}\n  GLOBAL SUMMARY (all scenes)\n{'═'*62}")

    def collect(key):
        return [s[key] for s in all_summaries if s.get(key, {}).get("n_frames", 0) > 0]

    def weighted_mean(groups, field):
        total_n = sum(g["n_frames"] for g in groups)
        return (
            sum(g[field] * g["n_frames"] for g in groups) / total_n
            if total_n > 0 else None
        )

    succeeded_groups = collect("model_working__attack_succeeded")
    w_failed_groups  = collect("model_working__attack_failed")
    failing_groups   = collect("model_already_failing")
    working_groups   = succeeded_groups + w_failed_groups

    total_working   = sum(g["n_frames"] for g in working_groups)
    total_succeeded = sum(g["n_frames"] for g in succeeded_groups)
    total_failing   = sum(g["n_frames"] for g in failing_groups)

    print(f"\n  Frames — model working: {total_working} | "
          f"model already failing: {total_failing}")

    if working_groups:
        wm_clean = weighted_mean(working_groups, "mean_clean_ade")
        wm_adv   = weighted_mean(working_groups, "mean_adv_ade")
        print(f"\n  On 'model working' frames ({total_working} total):")
        print(f"    Mean clean ADE :  {wm_clean:.4f} m")
        print(f"    Mean adv   ADE :  {wm_adv:.4f} m")
        print(f"    Mean increase  : {wm_adv - wm_clean:+.4f} m "
              f"({(wm_adv - wm_clean) / wm_clean * 100:+.1f}%)")
        print(f"    Attack success :  {total_succeeded}/{total_working} frames "
              f"({total_succeeded/total_working*100:.1f}%)")

    global_summary = {
        "attack_params": {
            "method": "SimBA", "epsilon": args.epsilon,
            "n_queries": args.n_queries,
            "threshold_m": args.threshold,
            "success_margin": args.success_margin,
        },
        "global_stats": {
            "total_frames_working":    total_working,
            "total_frames_failing":    total_failing,
            "attack_success_count":    total_succeeded,
            "attack_success_rate_pct": (
                total_succeeded / total_working * 100 if total_working else 0
            ),
            "mean_clean_ade_working":  weighted_mean(working_groups, "mean_clean_ade"),
            "mean_adv_ade_working":    weighted_mean(working_groups, "mean_adv_ade"),
        },
        "per_scene": all_summaries,
    }

    global_path = os.path.join(results_dir, "global_summary.json")
    save_dict_to_json(global_summary, global_path)
    print(f"\n  Global summary → {global_path}")
    print(f"\nAll results saved to: {results_dir}\n")


if __name__ == "__main__":
    run_attack()