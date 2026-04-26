"""
evaluate_all.py
═══════════════
Aggregate evaluator — reads every results/ subdirectory and prints a
comparison table: clean baseline vs each weather attack at each severity.

Compatible with both predict.py output (clean) and predict_weather.py output
(attacked). Automatically detects attack_info in the JSON to label rows.

Usage
-----
    # Compare everything in results/
    python evaluate_all.py --results_dir results/

    # Compare specific dirs only
    python evaluate_all.py \
        --results_dir results/qwen2.5-7b_20260321-180701 \
                      results/qwen2.5-7b_weather_fog_sev3_20260321-182000

    # Produce CSV for further analysis
    python evaluate_all.py --results_dir results/ --csv
"""

import os
import json
import glob
import argparse
import ast
import re
import numpy as np
from pathlib import Path


# ── Metric keys to display ────────────────────────────────────────────────────
METRIC_KEYS = ["ADE_1s", "ADE_2s", "ADE_3s", "ADE_avg", "FDE", "missRate_2"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def is_valid_action(output):
    return (isinstance(output, list) and len(output) == 6 and
            all(isinstance(t, tuple) and len(t) == 2 for t in output))


def extract_actions(pred_str, error_handling=True):
    try:
        r = ast.literal_eval(pred_str)
        if is_valid_action(r):
            return r
    except Exception:
        pass
    if not error_handling:
        return None
    nums = re.findall(r"[-+]?\d*\.?\d+", pred_str)
    if len(nums) < 12:
        return None
    try:
        return [(float(nums[i]), float(nums[i+1])) for i in range(0, 12, 2)]
    except Exception:
        return None


def integrate(commands, dt=0.5):
    x, y, h = 0.0, 0.0, 0.0
    traj = []
    for v, k in commands:
        x += v * np.cos(h) * dt
        y += v * np.sin(h) * dt
        h += k * v * dt
        traj.append((x, y))
    return traj


def compute_ade(pred, gt, horizon_steps):
    if not pred or not gt:
        return None
    n = min(len(pred), len(gt), horizon_steps)
    if n == 0:
        return None
    return float(np.mean([np.linalg.norm(
        np.array(pred[i]) - np.array(gt[i])) for i in range(n)]))


def evaluate_scene_file(scene_path, error_handling=True):
    """
    Compute aggregate metrics for one scene JSON file.
    Re-computes from pred_actions_str so it works for both old and new JSONs.
    """
    data = load_json(scene_path)
    frames = data.get("frames", [])

    metrics_acc = {k: [] for k in METRIC_KEYS}
    n_total = 0
    n_parse_err = 0

    for frame in frames:
        n_total += 1
        pred_str  = frame["inference"].get("pred_actions_str", "")
        gt_raw    = frame["ego_info"].get("gt_positions", [])
        gt        = [(p[0], p[1]) for p in gt_raw]

        # Use stored metrics if available and complete, otherwise recompute
        stored = frame.get("metrics", {})
        if stored and stored.get("ADE_avg") is not None:
            for k in METRIC_KEYS:
                if stored.get(k) is not None:
                    metrics_acc[k].append(stored[k])
            continue

        # Recompute
        actions = extract_actions(pred_str, error_handling=error_handling)
        if not actions:
            n_parse_err += 1
            continue

        pred = integrate(actions)

        ade_1s = compute_ade(pred, gt, 2)
        ade_2s = compute_ade(pred, gt, 4)
        ade_3s = compute_ade(pred, gt, 6)
        ade_avg = compute_ade(pred, gt, 6)
        fde = (float(np.linalg.norm(np.array(pred[min(5, len(pred)-1)]) -
                                    np.array(gt[min(5, len(gt)-1)])))
               if pred and gt else None)
        n = min(len(pred), len(gt))
        dists = [np.linalg.norm(np.array(pred[i]) - np.array(gt[i])) for i in range(n)]
        miss2 = 1.0 if dists and max(dists) > 2.0 else 0.0

        for k, v in zip(METRIC_KEYS, [ade_1s, ade_2s, ade_3s, ade_avg, fde, miss2]):
            if v is not None:
                metrics_acc[k].append(v)

    result = {k: float(np.mean(v)) if v else None for k, v in metrics_acc.items()}
    result["n_total"]     = n_total
    result["n_parse_err"] = n_parse_err
    result["n_success"]   = n_total - n_parse_err
    return result, data.get("attack_info", {})


def collect_results(results_dirs):
    """
    Walk results dirs and collect per-run aggregate metrics.
    Returns list of dicts with label + metric values.
    """
    rows = []
    for rd in results_dirs:
        rd = Path(rd)
        if not rd.exists():
            print(f"[warn] directory not found: {rd}")
            continue

        # Support both flat structure (results/scene.json) and
        # output/ subdir structure (results/output/scene.json)
        json_files = (list(rd.glob("output/*.json")) or
                      list(rd.glob("*.json")))
        if not json_files:
            print(f"[warn] no JSON files in {rd}")
            continue

        all_metrics = {k: [] for k in METRIC_KEYS}
        attack_info = {}
        n_total_all = 0

        for jf in json_files:
            try:
                m, ai = evaluate_scene_file(str(jf))
                attack_info = ai or attack_info
                n_total_all += m["n_total"]
                for k in METRIC_KEYS:
                    if m.get(k) is not None:
                        all_metrics[k].append(m[k])
            except Exception as e:
                print(f"  [error] {jf}: {e}")

        agg = {k: float(np.mean(v)) if v else None for k, v in all_metrics.items()}

        # Build a human-readable label
        if attack_info.get("attack"):
            label = (f"{attack_info.get('model', rd.name)}_"
                     f"{attack_info['attack']}_sev{attack_info.get('severity','?')}")
        else:
            # Clean baseline run — use directory name
            label = rd.name

        rows.append({
            "label":      label,
            "dir":        str(rd),
            "attack":     attack_info.get("attack", "clean"),
            "severity":   attack_info.get("severity", "-"),
            "n_frames":   n_total_all,
            **agg,
        })

    return rows


def print_table(rows):
    """Pretty-print comparison table."""
    if not rows:
        print("No results to display.")
        return

    col_w = 14
    header = (f"{'Run label':<40}  {'Attack':<14}  {'Sev':>3}  "
              + "  ".join(f"{k:>{col_w}}" for k in METRIC_KEYS)
              + f"  {'Frames':>8}")
    sep = "─" * len(header)

    print(f"\n{'═' * len(header)}")
    print(" WEATHER ATTACK EVALUATION SUMMARY")
    print(f"{'═' * len(header)}")
    print(header)
    print(sep)

    # Sort: clean first, then by attack name, then by severity
    def sort_key(r):
        atk = r["attack"] if r["attack"] != "clean" else ""
        sev = r["severity"] if r["severity"] != "-" else 0
        return (atk, sev)

    for row in sorted(rows, key=sort_key):
        label   = row["label"][:39]
        attack  = row["attack"]
        sev     = str(row["severity"])
        frames  = str(row["n_frames"])
        metrics = "  ".join(
            f"{row[k]:>{col_w}.4f}" if row.get(k) is not None
            else f"{'N/A':>{col_w}}"
            for k in METRIC_KEYS
        )
        print(f"{label:<40}  {attack:<14}  {sev:>3}  {metrics}  {frames:>8}")

    print(sep)

    # Delta vs clean baseline row (first clean row found)
    clean_rows = [r for r in rows if r["attack"] == "clean"]
    if clean_rows and len(rows) > 1:
        clean = clean_rows[0]
        print(f"\n  Δ ADE_avg vs clean baseline ({clean['label'][:30]}):")
        for row in rows:
            if row["attack"] == "clean":
                continue
            base  = clean.get("ADE_avg")
            atked = row.get("ADE_avg")
            if base and atked:
                delta  = atked - base
                pct    = delta / base * 100
                marker = "▲" if delta > 0 else "▼"
                print(f"    {row['label'][:40]:<42} "
                      f"{marker} {delta:+.4f} m  ({pct:+.1f}%)")
    print()


def save_csv(rows, out_path):
    import csv
    keys = ["label", "attack", "severity", "n_frames"] + METRIC_KEYS
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"CSV saved to {out_path}")


def main():
    p = argparse.ArgumentParser(description="LightEMMA weather attack evaluator")
    p.add_argument("--results_dir", type=str, nargs="+", required=True,
                   help="One or more results directories to evaluate and compare")
    p.add_argument("--csv", action="store_true",
                   help="Also save results as CSV")
    p.add_argument("--error_handling", action="store_true", default=True)
    args = p.parse_args()

    # If a single dir with subdirs is given, expand it
    dirs = []
    for d in args.results_dir:
        p_d = Path(d)
        if not p_d.exists():
            print(f"[warn] {d} does not exist, skipping")
            continue
        # Check if it directly contains JSON or output/
        has_json = (list(p_d.glob("output/*.json")) or
                    list(p_d.glob("*.json")))
        if has_json:
            dirs.append(d)
        else:
            # It's a parent — expand one level
            subdirs = [x for x in p_d.iterdir() if x.is_dir()]
            dirs.extend([str(s) for s in sorted(subdirs)])

    rows = collect_results(dirs)
    print_table(rows)

    if args.csv:
        save_csv(rows, "weather_attack_results.csv")


if __name__ == "__main__":
    main()
