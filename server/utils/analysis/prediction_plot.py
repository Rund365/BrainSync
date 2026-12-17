"""
Where each prediction landed: for every real step (FSR), how far the prediction the app had 80 ms
before it was from the step. Uses what the app predicted live (predictions.csv), with the same rule
as the live score (utils/engine/prediction_score.py).

    python utils/analysis/prediction_plot.py logs/<folder>/<session> [--out FILE] [--lead-ms 80]

Writes <session>/prediction_accuracy.png unless --out is given.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/
from utils.engine.prediction_score import score_session

STEP = "#257de0"
CLIP_MS = 150  # errors beyond this are drawn at the edge
INK, INK_2, GRID, BAND = "#1f1f1e", "#6b6a63", "#e6e5e0", "#e3f1e6"


def plot(session: Path, out: Path, lead_s: float):
    s30 = score_session(session, lead_s, 0.030)
    s50 = score_session(session, lead_s, 0.050).summary()
    rows = s30.steps_log
    t0 = min(t for t, _, _ in rows)
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.axhspan(-30, 30, color=BAND, zorder=0, label="±30 ms")
    for y in (-50, 50):
        ax.axhline(y, color=INK_2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=INK, lw=1.0, zorder=1)
    both = s30.summary()["both"]
    hits = [(t - t0, e) for t, _, e in rows if e is not None]  # both feet together
    none = [t - t0 for t, _, e in rows if e is None]
    x, y = (np.array(v) for v in zip(*hits))
    ax.scatter(x, np.clip(y, -CLIP_MS, CLIP_MS), s=30, color=STEP, edgecolors="white", linewidths=0.8, zorder=3,
               label=f"steps: {both['percent']:.0f}% within ±30 ms, {s50['both']['percent']:.0f}% within ±50 ms, "
                     f"median {np.median(y):+.0f} ms ({both['steps']} steps)")
    if none:
        ax.scatter(none, np.full(len(none), -CLIP_MS + 8), s=34, color=INK_2, marker="x", linewidths=1.4,
                   zorder=3, label=f"no prediction in time ({len(none)})")
    ax.set_ylim(-CLIP_MS - 10, CLIP_MS + 10)
    ax.set_xlim(left=-1)
    ax.set_xlabel("Time (s)", color=INK)
    ax.set_ylabel("Predicted − real step (ms)", color=INK)
    ax.text(0.995, 0.985, f"beyond ±{CLIP_MS} ms drawn at the edge; dashed: ±50 ms", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=INK_2)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=INK_2)
    fig.suptitle(f"BrainSync {session.name}: where each step prediction landed", color=INK, fontsize=13)
    ax.set_title(f"Prediction the app had {lead_s * 1000:.0f} ms before each real step (FSR), "
                 f"compared with the step: {both['percent']:.0f}% within ±30 ms, "
                 f"{s50['both']['percent']:.0f}% within ±50 ms", color=INK_2, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--lead-ms", type=float, default=80.0)
    args = ap.parse_args()
    out = plot(args.session, args.out or args.session / "prediction_accuracy.png", args.lead_ms / 1000)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
