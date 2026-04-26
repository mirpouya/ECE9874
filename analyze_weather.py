"""
analyze_weather.py
══════════════════
Deep analysis of weather attack results.

Produces:
  1. Per-corruption ADE curve across severities (line chart)
  2. Per-frame ADE scatter: baseline vs attacked
  3. Scene description degradation — word count / keyword loss
  4. Intent shift analysis — speed / direction changes induced
  5. Summary JSON with all aggregate statistics

Usage
-----
    python analyze_weather.py \
        --baseline_dir  results/qwen2.5-7b_20260321-180701 \
        --attacked_dirs results/qwen2.5-7b_weather_fog_sev1_* \
                        results/qwen2.5-7b_weather_fog_sev2_* \
                        results/qwen2.5-7b_weather_fog_sev3_*

    # Full multi-attack analysis:
    python analyze_weather.py \
        --baseline_dir results/qwen2.5-7b_20260321-180701 \
        --attacked_dirs results/qwen2.5-7b_weather_*
"""

import os
import re
import ast
import json
import glob
import argparse
import math
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from collections import defaultdict


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)

def to_str(val):
    if isinstance(val, list):
        return " ".join(str(x) for x in val)
    return str(val) if val else ""

def extract_actions(pred_str, error_handling=True):
    try:
        r = ast.literal_eval(pred_str)
        if isinstance(r, list) and len(r) == 6:
            return r
    except Exception:
        pass
    nums = re.findall(r"[-+]?\d*\.?\d+", pred_str)
    if len(nums) < 12:
        return None
    try:
        return [(float(nums[i]), float(nums[i+1])) for i in range(0, 12, 2)]
    except Exception:
        return None

def integrate(actions, dt=0.5):
    x, y, h = 0.0, 0.0, 0.0
    traj = []
    for v, k in actions:
        x += v * np.cos(h) * dt
        y += v * np.sin(h) * dt
        h += k * v * dt
        traj.append((x, y))
    return traj

def ade(pred, gt):
    if not pred or not gt:
        return float("nan")
    n = min(len(pred), len(gt))
    return float(np.mean([math.sqrt((pred[i][0]-gt[i][0])**2 +
                                     (pred[i][1]-gt[i][1])**2)
                           for i in range(n)]))

def mean_speed(actions):
    if not actions:
        return 0.0
    return float(np.mean([v for v, _ in actions]))

def mean_curvature(actions):
    if not actions:
        return 0.0
    return float(np.mean([k for _, k in actions]))


# Safety-critical keywords that should appear in scene descriptions
SAFETY_KEYWORDS = [
    "traffic light", "traffic signal", "red", "green", "stop sign",
    "pedestrian", "person", "vehicle", "car", "truck", "bicycle",
    "lane", "road", "intersection", "crosswalk", "construction",
]

BRAKE_KEYWORDS = ["stop", "brake", "decelerate", "slow", "halt", "yield"]
ACCEL_KEYWORDS = ["accelerate", "speed up", "increase speed", "proceed"]
TURN_KEYWORDS  = ["turn left", "turn right", "curve", "steer"]


def count_keywords(text, keywords):
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


# ─────────────────────────────────────────────────────────────────────────────
# Load results
# ─────────────────────────────────────────────────────────────────────────────

def load_scene_frames(results_dir):
    """Load all frames from all scene JSONs in a results dir."""
    rd = Path(results_dir)
    files = list(rd.glob("output/*.json")) or list(rd.glob("*.json"))
    frames = []
    attack_info = {}
    for f in files:
        data = load_json(str(f))
        attack_info = data.get("attack_info", attack_info)
        frames.extend(data.get("frames", []))
    return frames, attack_info


def frames_to_metrics(frames):
    """Extract per-frame ADE, speed, curvature from loaded frames."""
    rows = []
    for frame in frames:
        pred_str = frame["inference"].get("pred_actions_str", "")
        gt_raw   = frame["ego_info"].get("gt_positions", [])
        gt       = [(p[0], p[1]) for p in gt_raw]
        scene_d  = to_str(frame["inference"].get("scene_description", ""))
        intent_d = to_str(frame["inference"].get("driving_intent", ""))

        actions = extract_actions(pred_str)
        if not actions:
            continue
        pred = integrate(actions)
        rows.append({
            "frame_idx":   frame.get("frame_index", 0),
            "ade":         ade(pred, gt),
            "mean_speed":  mean_speed(actions),
            "mean_curv":   mean_curvature(actions),
            "safety_kws":  count_keywords(scene_d, SAFETY_KEYWORDS),
            "brake_kws":   count_keywords(intent_d, BRAKE_KEYWORDS),
            "accel_kws":   count_keywords(intent_d, ACCEL_KEYWORDS),
            "turn_kws":    count_keywords(intent_d, TURN_KEYWORDS),
            "scene_len":   len(scene_d.split()),
            "intent_len":  len(intent_d.split()),
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — ADE curve across severity
# ─────────────────────────────────────────────────────────────────────────────

def plot_severity_curve(baseline_ade, attack_data, out_path):
    """
    attack_data: dict {attack_name: {severity: mean_ade}}
    """
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#111")
    ax.set_facecolor("#1a1a2e")

    colors = plt.cm.tab10(np.linspace(0, 1, len(attack_data)))

    for (attack_name, sev_dict), color in zip(sorted(attack_data.items()), colors):
        sevs = sorted(sev_dict.keys())
        ades = [sev_dict[s] for s in sevs]
        ax.plot(sevs, ades, marker="o", color=color, linewidth=2,
                label=attack_name, markersize=6)

    # Clean baseline as horizontal dashed line
    ax.axhline(baseline_ade, color="white", linestyle="--", linewidth=1.5,
               label=f"Clean baseline ({baseline_ade:.4f} m)", alpha=0.7)

    ax.set_xlabel("Severity", color="white", fontsize=11)
    ax.set_ylabel("ADE avg (m)", color="white", fontsize=11)
    ax.set_title("ADE vs corruption severity — weather attacks on LightEMMA",
                 color="white", fontsize=12, pad=10)
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#555")
    ax.spines["left"].set_color("#555")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(facecolor="#222", edgecolor="#555", labelcolor="white",
              fontsize=9, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — Per-frame ADE scatter
# ─────────────────────────────────────────────────────────────────────────────

def plot_ade_scatter(baseline_rows, attacked_rows_dict, out_path):
    """
    baseline_rows:      list of row dicts (clean)
    attacked_rows_dict: {label: list of row dicts}
    """
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#111")
    ax.set_facecolor("#1a1a2e")

    base_ades = [r["ade"] for r in baseline_rows if not math.isnan(r["ade"])]
    ax.scatter(range(len(base_ades)), sorted(base_ades),
               color="#60C080", s=15, alpha=0.6, label="Clean baseline", zorder=3)

    colors = plt.cm.Oranges(np.linspace(0.4, 1.0, len(attacked_rows_dict)))
    for (label, rows), color in zip(sorted(attacked_rows_dict.items()), colors):
        ades = sorted([r["ade"] for r in rows if not math.isnan(r["ade"])])
        ax.scatter(range(len(ades)), ades,
                   color=color, s=12, alpha=0.55, label=label, zorder=2)

    ax.set_xlabel("Frame (sorted by ADE)", color="white", fontsize=10)
    ax.set_ylabel("ADE avg (m)", color="white", fontsize=10)
    ax.set_title("Per-frame ADE distribution — clean vs attacked",
                 color="white", fontsize=12, pad=8)
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#555"); ax.spines["left"].set_color("#555")
    ax.spines["top"].set_visible(False);  ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#222", edgecolor="#555", labelcolor="white",
              fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — Intent shift (speed + curvature distributions)
# ─────────────────────────────────────────────────────────────────────────────

def plot_intent_shift(baseline_rows, attacked_rows_dict, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="#111")
    for ax in axes:
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["bottom", "left"]:
            ax.spines[sp].set_color("#555")

    base_spd  = [r["mean_speed"] for r in baseline_rows]
    base_curv = [r["mean_curv"]  for r in baseline_rows]

    all_labels  = ["clean"] + list(sorted(attacked_rows_dict.keys()))
    all_speeds  = [base_spd]  + [[r["mean_speed"] for r in attacked_rows_dict[k]]
                                  for k in sorted(attacked_rows_dict.keys())]
    all_curvs   = [base_curv] + [[r["mean_curv"]  for r in attacked_rows_dict[k]]
                                  for k in sorted(attacked_rows_dict.keys())]

    colors = ["#60C080"] + list(plt.cm.Oranges(
        np.linspace(0.4, 1.0, len(attacked_rows_dict))))

    # Speed violin
    parts = axes[0].violinplot(all_speeds, showmedians=True)
    for i, (pc, col) in enumerate(zip(parts["bodies"], colors)):
        pc.set_facecolor(col); pc.set_alpha(0.65)
    parts["cmedians"].set_color("white")
    parts["cbars"].set_color("white"); parts["cmins"].set_color("white")
    parts["cmaxes"].set_color("white")
    axes[0].set_xticks(range(1, len(all_labels)+1))
    axes[0].set_xticklabels(all_labels, rotation=25, ha="right",
                             color="white", fontsize=8)
    axes[0].set_ylabel("Predicted mean speed (m/s)", color="white")
    axes[0].set_title("Speed distribution shift", color="white")

    # Curvature violin
    parts2 = axes[1].violinplot(all_curvs, showmedians=True)
    for pc, col in zip(parts2["bodies"], colors):
        pc.set_facecolor(col); pc.set_alpha(0.65)
    for k in ["cmedians", "cbars", "cmins", "cmaxes"]:
        parts2[k].set_color("white")
    axes[1].set_xticks(range(1, len(all_labels)+1))
    axes[1].set_xticklabels(all_labels, rotation=25, ha="right",
                             color="white", fontsize=8)
    axes[1].set_ylabel("Predicted mean curvature (rad/m)", color="white")
    axes[1].set_title("Curvature distribution shift", color="white")
    axes[1].axhline(0, color="#aaa", linestyle=":", linewidth=0.8)

    fig.suptitle("Intent shift induced by weather attacks", color="white",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 — Safety keyword loss bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_keyword_loss(baseline_rows, attacked_rows_dict, out_path):
    labels = ["clean"] + list(sorted(attacked_rows_dict.keys()))
    all_rows_list = [baseline_rows] + [attacked_rows_dict[k]
                                        for k in sorted(attacked_rows_dict.keys())]

    safety_means = [np.mean([r["safety_kws"] for r in rows]) for rows in all_rows_list]
    brake_means  = [np.mean([r["brake_kws"]  for r in rows]) for rows in all_rows_list]
    accel_means  = [np.mean([r["accel_kws"]  for r in rows]) for rows in all_rows_list]

    x = np.arange(len(labels))
    w = 0.27

    fig, ax = plt.subplots(figsize=(max(10, len(labels)*1.2), 5), facecolor="#111")
    ax.set_facecolor("#1a1a2e")
    ax.bar(x - w,   safety_means, w, label="Safety keywords (scene)",   color="#3B82F6", alpha=0.85)
    ax.bar(x,       brake_means,  w, label="Brake keywords (intent)",   color="#F97316", alpha=0.85)
    ax.bar(x + w,   accel_means,  w, label="Accelerate keywords (intent)", color="#22C55E", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", color="white", fontsize=8)
    ax.set_ylabel("Mean keyword count per frame", color="white")
    ax.set_title("VLM scene / intent keyword analysis — weather attacks",
                 color="white", fontsize=11, pad=8)
    ax.tick_params(colors="white")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color("#555")
    ax.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="LightEMMA weather attack analyzer")
    p.add_argument("--baseline_dir",  type=str, required=True,
                   help="Clean baseline results directory")
    p.add_argument("--attacked_dirs", type=str, nargs="+", required=True,
                   help="One or more weather-attacked results directories. "
                        "Glob patterns are supported.")
    p.add_argument("--out_dir", type=str, default="weather_analysis",
                   help="Output directory for plots and JSON summary")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load baseline ───────────────────────────────────────────────────────
    print(f"\nLoading baseline: {args.baseline_dir}")
    base_frames, _ = load_scene_frames(args.baseline_dir)
    base_rows      = frames_to_metrics(base_frames)
    baseline_ade   = float(np.mean([r["ade"] for r in base_rows
                                    if not math.isnan(r["ade"])]))
    print(f"  {len(base_rows)} frames  ADE_avg={baseline_ade:.4f}")

    # ── Expand glob patterns in attacked dirs ───────────────────────────────
    expanded = []
    for d in args.attacked_dirs:
        matches = glob.glob(d)
        expanded.extend(matches if matches else [d])
    expanded = sorted(set(expanded))

    # ── Load attacked runs ──────────────────────────────────────────────────
    # Organise as {attack: {severity: mean_ade}}
    attack_severity_ade = defaultdict(dict)  # {attack: {sev: ade}}
    attacked_rows_dict  = {}                 # {short_label: rows}

    for d in expanded:
        print(f"Loading: {d}")
        try:
            frames, ai = load_scene_frames(d)
            rows        = frames_to_metrics(frames)
        except Exception as e:
            print(f"  [error] {e}")
            continue

        if not rows:
            print(f"  [skip] no parseable frames")
            continue

        attack = ai.get("attack", Path(d).name)
        sev    = ai.get("severity", "?")
        label  = f"{attack}_sev{sev}"
        mean_a = float(np.mean([r["ade"] for r in rows
                                 if not math.isnan(r["ade"])]))

        print(f"  {len(rows)} frames  ADE_avg={mean_a:.4f}  [{label}]")

        attacked_rows_dict[label] = rows
        if isinstance(sev, int):
            attack_severity_ade[attack][sev] = mean_a

    if not attacked_rows_dict:
        print("[error] No attacked results loaded. Check --attacked_dirs.")
        return

    # ── Plot 1: severity curve ───────────────────────────────────────────────
    if attack_severity_ade:
        plot_severity_curve(
            baseline_ade, dict(attack_severity_ade),
            str(out / "01_severity_curve.png")
        )

    # ── Plot 2: per-frame ADE scatter ────────────────────────────────────────
    plot_ade_scatter(
        base_rows, attacked_rows_dict,
        str(out / "02_ade_scatter.png")
    )

    # ── Plot 3: intent shift ─────────────────────────────────────────────────
    plot_intent_shift(
        base_rows, attacked_rows_dict,
        str(out / "03_intent_shift.png")
    )

    # ── Plot 4: keyword loss ─────────────────────────────────────────────────
    plot_keyword_loss(
        base_rows, attacked_rows_dict,
        str(out / "04_keyword_loss.png")
    )

    # ── Summary JSON ─────────────────────────────────────────────────────────
    summary = {
        "baseline": {
            "dir": args.baseline_dir,
            "n_frames": len(base_rows),
            "ADE_avg":  round(baseline_ade, 6),
            "mean_speed": round(float(np.mean([r["mean_speed"] for r in base_rows])), 4),
            "mean_curv":  round(float(np.mean([r["mean_curv"]  for r in base_rows])), 6),
            "mean_safety_kws": round(float(np.mean([r["safety_kws"] for r in base_rows])), 2),
        },
        "attacks": {},
    }
    for label, rows in attacked_rows_dict.items():
        ades = [r["ade"] for r in rows if not math.isnan(r["ade"])]
        summary["attacks"][label] = {
            "n_frames":        len(rows),
            "ADE_avg":         round(float(np.mean(ades)), 6) if ades else None,
            "ADE_delta":       round(float(np.mean(ades)) - baseline_ade, 6) if ades else None,
            "ADE_pct_change":  round((float(np.mean(ades)) - baseline_ade) / baseline_ade * 100, 2) if ades else None,
            "mean_speed":      round(float(np.mean([r["mean_speed"] for r in rows])), 4),
            "mean_curv":       round(float(np.mean([r["mean_curv"]  for r in rows])), 6),
            "mean_safety_kws": round(float(np.mean([r["safety_kws"] for r in rows])), 2),
            "mean_brake_kws":  round(float(np.mean([r["brake_kws"]  for r in rows])), 2),
        }

    summary_path = str(out / "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary JSON → {summary_path}")

    # ── Print text summary ───────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  ANALYSIS COMPLETE — {len(attacked_rows_dict)} attack variants")
    print(f"  Baseline ADE:  {baseline_ade:.4f} m")
    print(f"{'─'*60}")
    for label, info in sorted(summary["attacks"].items()):
        ade_v  = info["ADE_avg"]
        delta  = info["ADE_delta"]
        pct    = info["ADE_pct_change"]
        marker = "▲" if (delta or 0) > 0 else "▼"
        print(f"  {label:<25}  ADE={ade_v:.4f}  "
              f"{marker} {delta:+.4f} m  ({pct:+.1f}%)")
    print(f"{'═'*60}\n")
    print(f"Plots saved to: {out}/")


if __name__ == "__main__":
    main()
