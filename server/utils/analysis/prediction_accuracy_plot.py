"""
Predicted vs actual heel strike, step by step, for one recorded session. The scoring is Diar's
utils/engine/prediction_score.py (the same score the app saves live in meta.json): for each FSR strike,
the prediction the app had LEAD_S before it; a hit when it is within ±TOLERANCE_S of the FSR strike.
This script only draws it per step and adds a percentage per step:

    accuracy_pct = 100 * (1 - |predicted - FSR strike| / step interval)            # OURS (our definition)

So a 30 ms miss on an 850 ms step = 96.5 %. Strikes with no prediction in time (the first steps while
the predictor learns, and stopping) are misses in the score and are marked, not given a %.

Writes into the session folder: prediction_accuracy.png, prediction_accuracy.csv
Usage (from server/):
    python utils/analysis/prediction_accuracy_plot.py logs/Diar/session_2026-12-06_16-16-08
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/
from utils.engine.prediction_score import LEAD_S, TOLERANCE_S, PredictionScore

WINDOW_S = 10  # OURS: one average label per 10 s
BIG_MS = 100   # prediction_errors.py BIG_MS (OURS there): large errors drawn red


class StepScore(PredictionScore):
    """PredictionScore that also keeps every strike: (foot, strike time, error in ms or None, hit)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = []

    def on_strike(self, foot: int, strike_s: float) -> bool:
        n = len(self.errors_ms[foot])
        hit = super().on_strike(foot, strike_s)
        err = self.errors_ms[foot][-1] if len(self.errors_ms[foot]) > n else None
        self.log.append((foot, strike_s, err, hit))
        return hit


def score_steps(folder: Path) -> tuple[StepScore, pd.DataFrame]:
    """prediction_score.score_session(), keeping every strike."""
    events = []
    with open(folder / "predictions.csv", newline="") as f:
        for r in csv.DictReader(f):
            events.append((float(r["sender_s_made"]), 0, "p", int(r["foot"]), float(r["predicted_sender_s"])))
    with open(folder / "strikes.csv", newline="") as f:
        for r in csv.DictReader(f):
            events.append((int(r["sender_t_us"]) / 1e6, 1, "s", int(r["foot"]), None))
    score = StepScore()
    for t, _, kind, foot, value in sorted(events):
        if kind == "p":
            score.on_prediction(foot, t, value)
        else:
            score.on_strike(foot, t)
    df = pd.DataFrame(score.log, columns=["foot", "fsr_strike_s", "error_ms", "hit"])
    df["error_ms"] = pd.to_numeric(df["error_ms"])
    df["seconds"] = df["fsr_strike_s"] - df["fsr_strike_s"].iloc[0]
    df["interval_ms"] = df["fsr_strike_s"].diff() * 1000
    df["accuracy_pct"] = (100 * (1 - df["error_ms"].abs() / df["interval_ms"])).clip(0, 100)
    df.insert(0, "strike", np.arange(len(df)))
    return score, df


def plot(score: StepScore, df: pd.DataFrame, session: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    good, ok, bad = "#2e9e5b", "#e08a00", "#d1432f"
    tol_ms = TOLERANCE_S * 1000
    t, err, acc = df["seconds"].to_numpy(), df["error_ms"].to_numpy(), df["accuracy_pct"].to_numpy()
    none = np.isnan(err)
    colors = np.where(none, bad, np.where(df["hit"], good, np.where(np.abs(err) <= BIG_MS, ok, bad)))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    # Top: timing error per step
    a1.axhspan(-tol_ms, tol_ms, color=good, alpha=0.10, lw=0)
    a1.axhline(0, color="#202124", lw=0.8)
    a1.plot(t, err, color="#9aa0a6", lw=0.8, zorder=1)
    a1.scatter(t, err, c=colors, s=20, zorder=2, edgecolors="white", linewidths=0.5)
    lim = max(150, np.nanpercentile(np.abs(err), 98) * 1.15)
    a1.set_ylim(-lim, lim)
    a1.scatter(t[none], np.full(none.sum(), -lim * 0.93), marker="x", color=bad, s=30, zorder=3)
    a1.set_ylabel("Predicted − actual strike (ms)\n+ = predicted too late")
    a1.legend(handles=[Line2D([], [], marker="o", ls="", color=good, label=f"within ±{tol_ms:.0f} ms (hit)"),
                       Line2D([], [], marker="o", ls="", color=ok, label=f"{tol_ms:.0f}–{BIG_MS} ms"),
                       Line2D([], [], marker="o", ls="", color=bad, label=f"> {BIG_MS} ms"),
                       Line2D([], [], marker="x", ls="", color=bad, label="no prediction in time")],
              loc="upper right", ncol=4, fontsize=9)

    # Bottom: accuracy % per step, average of every 10 s on top
    m = ~np.isnan(acc)
    a2.plot(t[m], acc[m], color="#9aa0a6", lw=0.8, zorder=1)
    a2.scatter(t[m], acc[m], c=colors[m], s=20, zorder=2, edgecolors="white", linewidths=0.5)
    edges = np.arange(0, t.max() + WINDOW_S, WINDOW_S)
    for a, b in zip(edges[:-1], edges[1:]):
        for ax in (a1, a2):
            ax.axvspan(a, b, color="#000000", alpha=0.03 if int(a / WINDOW_S) % 2 else 0, lw=0)
        w = (t >= a) & (t < b) & m
        if w.any():
            a2.text((a + b) / 2, 100.6, f"{acc[w].mean():.0f}%", ha="center", va="bottom", fontsize=10,
                    fontweight="bold", color="#202124")
    a2.set_ylim(max(0, min(80, np.floor(np.nanmin(acc) / 5) * 5)), 101.8)
    a2.set_ylabel("Prediction accuracy per step (%)")
    a2.set_xlabel("Time (s)")
    a2.set_xlim(0, edges[-1])
    for ax in (a1, a2):
        ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    s = score.summary()
    summary = (f"prediction_score.py: hits {s['both']['percent']:.0f}% ({s['both']['hits']}/{s['both']['steps']})   "
               f"right {s['right']['percent']:.0f}%   left {s['left']['percent']:.0f}%\n"
               f"median |error| {np.nanmedian(np.abs(err)):.0f} ms   mean accuracy {np.nanmean(acc):.1f}%   "
               f"no prediction in time: {int(none.sum())} steps")
    a2.text(0.995, 0.02, summary, transform=a2.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#9aa0a6"))
    a1.set_title(f"Predicted vs actual heel strike (FSR), prediction {LEAD_S * 1000:.0f} ms before each strike\n"
                 f"{session.name}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    args = ap.parse_args()
    score, df = score_steps(args.session)
    df.round(4).to_csv(args.session / "prediction_accuracy.csv", index=False)
    plot(score, df, args.session, args.session / "prediction_accuracy.png")
    print(score.text())
    print(f"median |error| {df['error_ms'].abs().median():.0f} ms, mean accuracy {df['accuracy_pct'].mean():.1f}%, "
          f"no prediction in time: {int(df['error_ms'].isna().sum())} steps")
    print(args.session / "prediction_accuracy.png")


if __name__ == "__main__":
    main()
