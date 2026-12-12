"""plot_training.py - Real-time and post-training visualization curves for BriscolAI.

Reads metrics.csv and produces a 4-panel dashboard:
1. Win Rate & Draw Rate (%)
2. Mean Score Progression (out of 120 points)
3. Critic Value Loss (Prediction Error)
4. Policy Entropy (Exploration Decay)
"""

import os
import sys
import csv
import argparse
from typing import List, Dict

# Ensure non-interactive backend when running headless
import matplotlib
if "SHOW_GUI" not in os.environ and not any(arg in sys.argv for arg in ["--show", "-s"]):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


def load_metrics(csv_path: str = "metrics.csv") -> Dict[str, List[float]]:
    """Load training metrics from CSV using Python standard library."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metrics file not found: {csv_path}")

    data: Dict[str, List[float]] = {
        "iteration": [],
        "total_steps": [],
        "time_sec": [],
        "fps": [],
        "win_rate": [],
        "draw_rate": [],
        "mean_score": [],
        "vs_base_win": [],
        "vs_base_score": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
    }

    # ponytail: standard csv reader avoids heavy pandas dependency
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in data.keys():
                if k in row and row[k] != "":
                    data[k].append(float(row[k]))

    return data


def moving_average(values: List[float], window: int = 5) -> List[float]:
    """Compute simple moving average for smoothing curves."""
    if len(values) < window:
        return values
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        sub = values[start : i + 1]
        smoothed.append(sum(sub) / len(sub))
    return smoothed


def generate_plots(
    csv_path: str = "metrics.csv",
    output_path: str = "training_curves.png",
    show_gui: bool = False,
) -> None:
    """Generate and save the 4-panel training dashboard."""
    if not os.path.exists(csv_path):
        print(f"[!] Warning: {csv_path} does not exist yet. No plots generated.")
        return

    data = load_metrics(csv_path)
    iters = data["iteration"]
    if len(iters) == 0:
        print("[!] Warning: metrics.csv is empty.")
        return

    # Use a clean, modern aesthetic
    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("BriscolAI (4-Player Briscola MAPPO) - Learning Dynamics & Benchmarks", fontsize=16, fontweight="bold")

    # 1. Win Rate vs Baseline Anchor (%)
    ax0 = axes[0, 0]
    has_base_win = len(data["vs_base_win"]) == len(iters)
    target_win = data["vs_base_win"] if has_base_win else data["win_rate"]
    target_win_pct = [w * 100.0 for w in target_win]
    
    ax0.plot(iters, target_win_pct, color="#2ca02c", alpha=0.35, label="vs Baseline (raw)")
    ax0.plot(iters, moving_average(target_win_pct, window=5), color="#2ca02c", linewidth=2.8, label="vs Baseline Bot (Smoothed)")
    ax0.axhline(50.0, color="#d62728", linestyle="--", linewidth=1.5, alpha=0.8, label="Parità con la Baseline (50%)")
    ax0.set_title("Progressione Win Rate vs Bot di Riferimento (%)", fontweight="bold", fontsize=12)
    ax0.set_xlabel("Iteration")
    ax0.set_ylabel("Win Rate %")
    ax0.set_ylim([0, 100])
    ax0.legend(loc="upper left", fontsize=9)

    # 2. Match Score vs Baseline Anchor (Deck Total = 120 pts)
    ax1 = axes[0, 1]
    has_base_pts = len(data["vs_base_score"]) == len(iters)
    target_pts = data["vs_base_score"] if has_base_pts else data["mean_score"]
    
    ax1.plot(iters, target_pts, color="#1f77b4", alpha=0.35, label="Punti vs Baseline (raw)")
    ax1.plot(iters, moving_average(target_pts, window=5), color="#1f77b4", linewidth=2.8, label="Punti vs Baseline (Smoothed)")
    ax1.axhline(60.0, color="#d62728", linestyle="--", linewidth=1.5, label="Soglia Parità / Vittoria (60 pt)")
    ax1.fill_between(iters, 60.0, 120.0, color="#2ca02c", alpha=0.08, label="Area Vittoria (>60 pt)")
    ax1.set_title("Punti Medi Conquistati vs Bot di Riferimento (/120)", fontweight="bold", fontsize=12)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Punti")
    ax1.set_ylim([40, 85])
    ax1.legend(loc="upper left", fontsize=9)

    # 3. Critic Value Loss
    ax2 = axes[1, 0]
    v_loss = data["value_loss"]
    ax2.plot(iters, v_loss, color="#ff7f0e", alpha=0.35, label="Value Loss (raw)")
    ax2.plot(iters, moving_average(v_loss, window=5), color="#ff7f0e", linewidth=2.2, label="Loss (Smoothed)")
    ax2.set_title("Centralized Critic Value Loss (Huber)", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Loss")
    ax2.legend(loc="upper right")

    # 4. Policy Entropy
    ax3 = axes[1, 1]
    entropy = data["entropy"]
    ax3.plot(iters, entropy, color="#9467bd", linewidth=2.0, label="Policy Entropy")
    ax3.set_title("Policy Entropy (Exploration Decay)", fontweight="bold", fontsize=12)
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Entropy (nats)")
    ax3.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"[+] Saved training visualization curves to: {os.path.abspath(output_path)}")

    if show_gui:
        plt.show()

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BriscolAI MAPPO training metrics")
    parser.add_argument("--csv", type=str, default="metrics.csv", help="Path to metrics CSV file (default: metrics.csv)")
    parser.add_argument("--out", type=str, default="training_curves.png", help="Output image file (default: training_curves.png)")
    parser.add_argument("--show", "-s", action="store_true", help="Display interactive GUI window")
    args = parser.parse_args()

    generate_plots(csv_path=args.csv, output_path=args.out, show_gui=args.show)


if __name__ == "__main__":
    main()
