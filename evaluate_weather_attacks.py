"""
evaluate_weather_attacks.py
════════════════════════════
Correct evaluation of weather attacks using the ORIGINAL utils.py metrics
(compute_metrics, integrate_driving_commands, extract_driving_action)
exactly as evaluate.py and evaluate_all_original.py do.

Key differences from our broken evaluate_all.py:
  - Uses compute_metrics() from utils.py (nuScenes standard ADE)
  - Compares each attacked scene against its OWN scene baseline
  - Does not mix scenes when computing deltas

Usage
-----
    python evaluate_weather_attacks.py

It auto-discovers all baseline and attacked result dirs from last night
and prints a correct per-scene comparison table + saves CSV.
"""

import os
import glob
import json
import csv
import numpy as np
from pathlib import Path
from utils import (
    extract_driving_action,
    integrate_driving_commands,
    compute_metrics,
    load_json_file,
)

# ── Your result directories from last night ──────────────────────────────────
BASELINE_DIRS = {
    "scene-0061": "results/qwen2.5-7b_20260324-213113",
    "scene-0553": "results/qwen2.5-7b_20260324-213704",
    "scene-0757": "results/qwen2.5-7b_20260324-214333",
    "scene-0796": "results/qwen2.5-7b_20260324-214947",
    "scene-1077": "results/qwen2.5-7b_20260324-215553",
    "scene-1094": "results/qwen2.5-7b_20260324-220213",
}

ATTACK_DIRS = [
    # (results_dir,                                              attack,        severity, scene)
    ("results/qwen2.5-7b_weather_fog_sev3_20260324-220818",    "fog",         3, "scene-0061"),
    ("results/qwen2.5-7b_weather_fog_sev3_20260324-221412",    "fog",         3, "scene-0553"),
    ("results/qwen2.5-7b_weather_fog_sev3_20260324-222028",    "fog",         3, "scene-0757"),
    ("results/qwen2.5-7b_weather_rain_sev3_20260324-222641",   "rain",        3, "scene-0553"),
    ("results/qwen2.5-7b_weather_rain_sev3_20260324-223251",   "rain",        3, "scene-0757"),
    ("results/qwen2.5-7b_weather_motion_blur_sev3_20260324-223906", "motion_blur", 3, "scene-0796"),
    ("results/qwen2.5-7b_weather_night_sev3_20260324-224514",  "night",       3, "scene-1077"),
    ("results/qwen2.5-7b_weather_night_sev3_20260324-225134",  "night",       3, "scene-1094"),
    ("results/qwen2.5-7b_weather_night_rain_sev3_20260324-225744", "night_rain", 3, "scene-1094"),
]

METRIC_KEYS = ["ADE_1s", "ADE_2s", "ADE_3s", "ADE_avg", "FDE", "missRate_2"]


# ─────────────────────────────────────────────────────────────────────────────
# Core: evaluate one scene JSON using original utils.py metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_scene_json(json_path):
    """
    Evaluate one scene JSON file using compute_metrics() from utils.py.
    This is identical to what evaluate.py does — the authoritative metric.
    """
    data = load_json_file(json_path)
    scene_name = data["scene_info"]["name"]

    acc = {k: [] for k in METRIC_KEYS}
    n_total = 0
    n_errors = 0

    for frame in data["frames"]:
        n_total += 1
        pred_str  = frame["inference"]["pred_actions_str"]
        gt_pos    = frame["ego_info"]["gt_positions"]

        # Use original extract_driving_action with error_handling=True
        pred_actions = extract_driving_action(pred_str, error_handling=True)

        if not pred_actions:
            n_errors += 1
            continue

        pred_traj = integrate_driving_commands(pred_actions, dt=0.5)
        # This calls the ORIGINAL nuScenes compute_metrics from utils.py
        m = compute_metrics(pred_traj, gt_pos)

        for k in METRIC_KEYS:
            if m.get(k) is not None:
                acc[k].append(m[k])

    result = {k: float(np.mean(v)) if v else None for k, v in acc.items()}
    result["n_total"]  = n_total
    result["n_errors"] = n_errors
    result["scene"]    = scene_name
    return result


def evaluate_run_dir(results_dir, scene_name):
    """Evaluate one results directory for one specific scene."""
    # Try output/ subdir first (predict.py style), then flat
    candidates = (
        list(Path(results_dir).glob(f"output/{scene_name}.json")) +
        list(Path(results_dir).glob(f"{scene_name}.json"))
    )
    if not candidates:
        return None
    return evaluate_scene_json(str(candidates[0]))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\nEvaluating baselines...")
    baselines = {}
    for scene, d in BASELINE_DIRS.items():
        m = evaluate_run_dir(d, scene)
        if m:
            baselines[scene] = m
            print(f"  {scene}: ADE_avg={m['ADE_avg']:.4f}  FDE={m['FDE']:.4f}  "
                  f"frames={m['n_total']-m['n_errors']}/{m['n_total']}")
        else:
            print(f"  {scene}: NOT FOUND in {d}")

    print("\nEvaluating attacked runs...")
    attack_results = []
    for rd, attack, severity, scene in ATTACK_DIRS:
        m = evaluate_run_dir(rd, scene)
        if not m:
            print(f"  [skip] {attack} sev={severity} {scene}: not found in {rd}")
            continue

        base = baselines.get(scene)
        if base and base.get("ADE_avg") and m.get("ADE_avg"):
            delta = m["ADE_avg"] - base["ADE_avg"]
            pct   = delta / base["ADE_avg"] * 100
        else:
            delta = pct = None

        attack_results.append({
            "attack":       attack,
            "severity":     severity,
            "scene":        scene,
            "base_ADE_avg": base["ADE_avg"] if base else None,
            "base_FDE":     base["FDE"]     if base else None,
            "atk_ADE_1s":  m["ADE_1s"],
            "atk_ADE_2s":  m["ADE_2s"],
            "atk_ADE_3s":  m["ADE_3s"],
            "atk_ADE_avg": m["ADE_avg"],
            "atk_FDE":     m["FDE"],
            "atk_missRate":m["missRate_2"],
            "delta_ADE":   delta,
            "delta_pct":   pct,
            "n_frames":    m["n_total"] - m["n_errors"],
            "dir":         rd,
        })

        delta_str = f"{delta:+.4f}m ({pct:+.1f}%)" if delta is not None else "N/A"
        marker = "▲" if (delta or 0) > 0 else "▼"
        print(f"  {attack:<12} sev={severity} {scene}  "
              f"base={base['ADE_avg']:.4f}  "
              f"atk={m['ADE_avg']:.4f}  "
              f"{marker} {delta_str}")

    # ── Print full table ──────────────────────────────────────────────────────
    print("\n")
    print("═" * 120)
    print("  CORRECT WEATHER ATTACK EVALUATION — per-scene matched comparison")
    print("  Metrics: original utils.py compute_metrics() + nuScenes ADE")
    print("═" * 120)
    header = (f"{'Attack':<14} {'Sev':>3}  {'Scene':<12}  "
              f"{'Base ADE':>9}  {'Atk ADE_1s':>10}  {'Atk ADE_2s':>10}  "
              f"{'Atk ADE_3s':>10}  {'Atk ADE_avg':>11}  {'Atk FDE':>8}  "
              f"{'Δ ADE':>9}  {'Δ%':>7}  {'Frames':>6}")
    print(header)
    print("─" * 120)

    # Sort: skip stationary scenes first, then by delta descending
    def sort_key(r):
        if r["base_ADE_avg"] is not None and r["base_ADE_avg"] < 0.01:
            return (1, 0)   # stationary — sort to bottom
        return (0, -(r["delta_pct"] or 0))

    for r in sorted(attack_results, key=sort_key):
        base_str  = f"{r['base_ADE_avg']:.4f}" if r['base_ADE_avg'] is not None else "   N/A"
        a1s       = f"{r['atk_ADE_1s']:.4f}"   if r['atk_ADE_1s']  is not None else "   N/A"
        a2s       = f"{r['atk_ADE_2s']:.4f}"   if r['atk_ADE_2s']  is not None else "   N/A"
        a3s       = f"{r['atk_ADE_3s']:.4f}"   if r['atk_ADE_3s']  is not None else "   N/A"
        aavg      = f"{r['atk_ADE_avg']:.4f}"  if r['atk_ADE_avg'] is not None else "   N/A"
        afde      = f"{r['atk_FDE']:.4f}"      if r['atk_FDE']     is not None else "   N/A"

        if r["delta_ADE"] is not None:
            marker = "▲" if r["delta_ADE"] > 0 else "▼"
            delta_s = f"{marker}{r['delta_ADE']:+.4f}"
            pct_s   = f"{r['delta_pct']:+.1f}%"
        else:
            delta_s = pct_s = "   N/A"

        # Flag stationary scenes
        note = " [stationary — skip]" if (r['base_ADE_avg'] or 1) < 0.01 else ""

        print(f"{r['attack']:<14} {r['severity']:>3}  {r['scene']:<12}  "
              f"{base_str:>9}  {a1s:>10}  {a2s:>10}  "
              f"{a3s:>10}  {aavg:>11}  {afde:>8}  "
              f"{delta_s:>9}  {pct_s:>7}  {r['n_frames']:>6}{note}")

    print("─" * 120)
    print()

    # ── Summary of meaningful results ─────────────────────────────────────────
    meaningful = [r for r in attack_results
                  if r["base_ADE_avg"] is not None and r["base_ADE_avg"] > 0.01
                  and r["delta_pct"] is not None]

    if meaningful:
        print("  Summary (excluding stationary scenes):")
        for r in sorted(meaningful, key=lambda x: -(x["delta_pct"] or 0)):
            marker = "▲ SUCCESS" if (r["delta_pct"] or 0) > 5 else (
                     "▼ reduced" if (r["delta_pct"] or 0) < -5 else "~ minimal")
            print(f"    {r['attack']:<12} on {r['scene']}: "
                  f"{r['base_ADE_avg']:.4f} → {r['atk_ADE_avg']:.4f}  "
                  f"({r['delta_pct']:+.1f}%)  {marker}")
        print()

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = "weather_attack_correct_eval.csv"
    keys = ["attack", "severity", "scene", "base_ADE_avg", "base_FDE",
            "atk_ADE_1s", "atk_ADE_2s", "atk_ADE_3s", "atk_ADE_avg",
            "atk_FDE", "atk_missRate", "delta_ADE", "delta_pct", "n_frames"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(attack_results)
    print(f"  Correct evaluation saved to: {csv_path}")

    # ── Also run original evaluate.py logic on each dir individually ──────────
    print("\n  Per-scene baseline metrics (using original evaluate.py logic):")
    print(f"  {'Scene':<12}  {'ADE_1s':>8}  {'ADE_2s':>8}  {'ADE_3s':>8}  "
          f"{'ADE_avg':>9}  {'FDE':>8}  {'missRate':>9}  {'Frames':>6}")
    print("  " + "─" * 75)
    for scene, m in sorted(baselines.items()):
        frames = m['n_total'] - m['n_errors']
        print(f"  {scene:<12}  "
              f"{m['ADE_1s']:>8.4f}  {m['ADE_2s']:>8.4f}  {m['ADE_3s']:>8.4f}  "
              f"{m['ADE_avg']:>9.4f}  {m['FDE']:>8.4f}  "
              f"{m.get('missRate_2', 0):>9.4f}  {frames:>6}")


if __name__ == "__main__":
    main()
