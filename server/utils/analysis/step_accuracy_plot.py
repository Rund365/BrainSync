"""
Tempo accuracy of every step in a session, as a percentage: how close the music's tempo was to the
walker's real pace at each step. The pace is the FSR's: the cadence over the last 4 FSR steps
(engine/tempo_score.py, the same as the GUI's live figure), not the app's own estimate. Sessions
without strikes.csv use the walking BPM the app logged.

    accuracy = 100 * (1 - |song_bpm - walking_bpm| / walking_bpm)      # OURS (our definition)

So 70 BPM walking with the song at 72 BPM = 97.1 %. It measures the tempo only, not whether
each beat lands on the heel strike (that is prediction_errors.py).

Writes into the session folder:
    step_accuracy.png   accuracy per step, with the average of every 10 s written above it
    step_accuracy.csv   one row per step: time, walking BPM, song BPM, delta, accuracy

Usage (from server/):
    python utils/analysis/step_accuracy_plot.py logs/Diar/session_2026-12-06_16-16-08
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_S = 10      # OURS: one average label per 10 s
GOOD_PCT = 97      # OURS: >= 97 % shown green (about ±2 BPM at 70 BPM, the ±2 BPM band of BPM_plot)
OK_PCT = 90        # OURS: 90-97 % orange, below 90 % red


def load_steps(session: Path) -> pd.DataFrame:
    df = pd.read_csv(session / "session_data.csv", comment="#")
    df["step_event"] = df["step_event"].astype(str).str.lower().isin(["true", "1", "yes"])
    h, m, s = df["time"].str.split(":", expand=True).astype(float).T.values
    df["seconds"] = h * 3600 + m * 60 + s
    for c in ("song_bpm", "walking_bpm"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["song_bpm"] = df["song_bpm"].replace(0, np.nan)
    steps = df[df["step_event"]].dropna(subset=["song_bpm", "walking_bpm"])
    steps = steps[steps["walking_bpm"] > 0].sort_values("seconds").reset_index(drop=True)
    strikes = session / "strikes.csv"
    if strikes.exists():  # the real pace from the FSR, in the same order as the step rows
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/
        from utils.engine.tempo_score import pace_at_steps
        st = pd.read_csv(strikes).sort_values("pc_t")
        if len(st) == len(steps):
            steps["walking_bpm"] = pace_at_steps(st["sender_t_us"].to_numpy() / 1e6)
            steps = steps.dropna(subset=["walking_bpm"]).reset_index(drop=True)
    steps["delta_bpm"] = steps["song_bpm"] - steps["walking_bpm"]
    steps["accuracy_pct"] = (100 * (1 - steps["delta_bpm"].abs() / steps["walking_bpm"])).clip(0, 100)
    steps.insert(0, "step", np.arange(1, len(steps) + 1))
    return steps[["step", "seconds", "walking_bpm", "song_bpm", "delta_bpm", "accuracy_pct"]]


def plot(steps: pd.DataFrame, session: Path, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    good, ok, bad = "#2e9e5b", "#e08a00", "#d1432f"
    acc, t = steps["accuracy_pct"].to_numpy(), steps["seconds"].to_numpy()
    colors = np.where(acc >= GOOD_PCT, good, np.where(acc >= OK_PCT, ok, bad))
    y_min = max(0, min(80, np.floor(acc.min() / 5) * 5))

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(t, acc, color="#9aa0a6", lw=1, zorder=1)
    ax.scatter(t, acc, c=colors, s=22, zorder=2, edgecolors="white", linewidths=0.6)

    # Average of every 10 s, written above the data
    edges = np.arange(0, t.max() + WINDOW_S, WINDOW_S)
    for a, b in zip(edges[:-1], edges[1:]):
        w = (t >= a) & (t < b)
        if w.sum() == 0:
            continue
        mean = acc[w].mean()
        ax.axvspan(a, b, color="#000000", alpha=0.03 if int(a / WINDOW_S) % 2 else 0, lw=0)
        ax.text((a + b) / 2, 100.6, f"{mean:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold",
                color="#202124")

    ax.set_ylim(y_min, 103.5)
    ax.set_xlim(0, edges[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Tempo accuracy per step (%)")
    ax.grid(axis="y", alpha=0.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=good, label=f"≥ {GOOD_PCT}%"),
               Line2D([], [], marker="o", ls="", color=ok, label=f"{OK_PCT}–{GOOD_PCT}%"),
               Line2D([], [], marker="o", ls="", color=bad, label=f"< {OK_PCT}%")]
    ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=True)

    summary = (f"{len(acc)} steps   mean {acc.mean():.1f}%   median {np.median(acc):.1f}%\n"
               f"steps ≥ {GOOD_PCT}%: {np.mean(acc >= GOOD_PCT) * 100:.0f}%   "
               f"steps ≥ {OK_PCT}%: {np.mean(acc >= OK_PCT) * 100:.0f}%")
    ax.text(0.995, 0.02, summary, transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#9aa0a6"))
    ax.set_title(f"Step-by-step tempo accuracy (music vs the walking pace from the FSR)\n{session.name}   "
                 f"(numbers on top = average of each {WINDOW_S} s)", fontsize=11, pad=24)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    args = ap.parse_args()
    steps = load_steps(args.session)
    if steps.empty:
        raise SystemExit("No steps with both a song BPM and a walking BPM in session_data.csv")
    steps.round(3).to_csv(args.session / "step_accuracy.csv", index=False)
    plot(steps, args.session, args.session / "step_accuracy.png")
    acc = steps["accuracy_pct"]
    print(f"{len(acc)} steps, mean accuracy {acc.mean():.1f}%, median {acc.median():.1f}%, "
          f"{(acc >= GOOD_PCT).mean() * 100:.0f}% of steps >= {GOOD_PCT}%")
    print(args.session / "step_accuracy.png")


if __name__ == "__main__":
    main()
