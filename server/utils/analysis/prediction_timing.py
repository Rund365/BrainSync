"""
How early in the step can the next strike be predicted, and how well? (Tom, meeting 2026-12-16.)

The cycle is the step: from the last strike (either foot) to the next one, which is what the
strike predictor predicts (strike_predictor.py: always the next strike, of the other foot).
The moment "N% of the step" is known causally, from the past only:
    moment = last strike + N% x expected step,  expected step = median of the last X steps
At that moment the prediction in force (the latest one made before it) is scored against the
FSR strike. A strike with no prediction in force, a stale one (>= STALE_S off, a guess for another
strike), or a moment that falls after the strike (the step came early) counts as a miss.

The helpers here score a stream of predictions; replay_live.py makes that stream by replaying the
live code and draws the graph for the current code. Run on its own, this script draws the graph
from what an app predicted live (predictions.csv), with the gait events of the swinging foot
(toe-off, mid-swing, top) as fixed points, and FSR-only lines (last strike + the median of the
last 2, 3 or 4 steps).

Usage (from server/):
    python utils/analysis/prediction_timing.py <session folders> --out <folder>
    python utils/analysis/prediction_timing.py <one session> --check   # must give the live score
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/
from utils.engine.prediction_score import KEEP_S, LEAD_S, STALE_S, score_session as live_score

HIT_S = 0.030  # within ±30 ms of the FSR (prediction_score.py TOLERANCE_S)
TIGHT_S = 0.020
PCTS = list(range(0, 100, 5))
STEP_OK_S = (0.30, 1.20)  # steps outside this are stops, starts or turns, left out
EVENT_DELAY_S = 0.030  # IMU samples reach the PC 20-40 ms late (score_predictions.py), so an event can be used this much after it
EVENTS = ("TO", "MS", "TOP")
MIN_AHEAD_S = 0.15  # a guess less than this after the last strike is still the guess for that strike


def load(folder: Path):
    """FSR strikes in time order: sender times, feet, PC times."""
    strikes = pd.read_csv(folder / "strikes.csv").sort_values("sender_t_us", kind="stable")
    return (strikes["sender_t_us"].to_numpy() / 1e6, strikes["foot"].to_numpy(), strikes["pc_t"].to_numpy())


def live_predictions(folder: Path) -> pd.DataFrame:
    p = pd.read_csv(folder / "predictions.csv")
    return pd.DataFrame({"now": p["sender_s_made"], "foot": p["foot"], "pred": p["predicted_sender_s"],
                         "method": p["method"]}).sort_values("now", kind="stable").reset_index(drop=True)


def walking(s: np.ndarray, X: int, feet: np.ndarray | None = None) -> list[int]:
    """Strikes k whose step and the X steps before it are all walking steps, from one foot to the
    other (a stretch where one shoe sent nothing is left out)."""
    steps = np.diff(s)
    ok = (steps > STEP_OK_S[0]) & (steps < STEP_OK_S[1])  # ok[i]: step s[i] -> s[i+1]
    if feet is not None:
        ok &= feet[1:] != feet[:-1]
    return [k for k in range(X + 1, len(s)) if ok[k - X - 1:k].all()]


def _in_force(nows, preds, at, last, true):
    """Index of the prediction in force at `at` for the strike after `last`, or None."""
    i = np.searchsorted(nows, at, side="right") - 1
    if i >= 0 and nows[i] > last - 0.2 and preds[i] > last + MIN_AHEAD_S and abs(preds[i] - true) < STALE_S:
        return i
    return None


def curve(s, feet, P, X: int, pcts=PCTS) -> pd.DataFrame:
    """One row per (strike, N%): the error of the prediction in force (NaN for a miss), its method,
    the time left to the strike, and the error of the FSR-only guess (last strike + expected step)."""
    rows = []
    steps = np.diff(s)
    by_foot = {f: (P.loc[P["foot"] == f, "now"].to_numpy(), P.loc[P["foot"] == f, "pred"].to_numpy(),
                   P.loc[P["foot"] == f, "method"].to_numpy()) for f in (1, 2)}
    for k in walking(s, max(X, 2), feet):
        last, true = s[k - 1], s[k]
        expected = float(np.median(steps[k - 1 - X:k - 1]))
        nows, preds, methods = by_foot[int(feet[k])]
        for n in pcts:
            at = last + n / 100 * expected
            i = _in_force(nows, preds, at, last, true) if at < true else None
            err, method = (preds[i] - true, methods[i]) if i is not None else (np.nan, "")
            rows.append((k, int(feet[k]), n, true - at, err, method, last + expected - true))
    return pd.DataFrame(rows, columns=["k", "foot", "pct", "lead_s", "err_s", "method", "fsr_err_s"])


def event_points(folder: Path, s, feet, P, X: int) -> pd.DataFrame:
    """The prediction in force when each gait event of the swinging foot has reached the PC."""
    ev = pd.read_csv(folder / "gait_events.csv")
    steps = np.diff(s)
    by_foot = {f: (P.loc[P["foot"] == f, "now"].to_numpy(), P.loc[P["foot"] == f, "pred"].to_numpy()) for f in (1, 2)}
    rows = []
    for k in walking(s, X, feet):
        last, true, f = s[k - 1], s[k], int(feet[k])
        expected = float(np.median(steps[k - 1 - X:k - 1]))
        mine = ev[(ev["foot"] == f) & (ev["sender_s"] > last - 0.3) & (ev["sender_s"] < true)]
        for kind in EVENTS:
            e = mine[mine["event"] == kind]
            if not len(e):
                rows.append((kind, np.nan, np.nan))
                continue
            at = float(e["sender_s"].iloc[-1]) + EVENT_DELAY_S
            i = _in_force(*by_foot[f], at, last, true) if at < true else None
            rows.append((kind, 100 * (at - last) / expected, by_foot[f][1][i] - true if i is not None else np.nan))
    return pd.DataFrame(rows, columns=["event", "pct", "err_s"])


def summarise(c: pd.DataFrame) -> pd.DataFrame:
    g = c.groupby("pct")
    return pd.DataFrame({
        "hit30": g["err_s"].apply(lambda e: 100 * np.mean(np.abs(e.fillna(9)) <= HIT_S)),
        "hit20": g["err_s"].apply(lambda e: 100 * np.mean(np.abs(e.fillna(9)) <= TIGHT_S)),
        "median_abs_ms": g["err_s"].apply(lambda e: 1000 * np.nanmedian(np.abs(e)) if e.notna().any() else np.nan),
        "lead_ms": g["lead_s"].median() * 1000,
        "strikes": g.size(),
    })


def fsr_only(c: pd.DataFrame) -> dict:
    e = c.drop_duplicates("k")["fsr_err_s"]
    return {"hit30": 100 * np.mean(np.abs(e) <= HIT_S), "hit20": 100 * np.mean(np.abs(e) <= TIGHT_S),
            "median_abs_ms": 1000 * np.median(np.abs(e))}


def pace_changes(s, feet, traces: dict, min_change: float = 8.0, band: float = 3.0, hold_s: float = 1.0) -> pd.DataFrame:
    """Each pace change of at least min_change BPM (median of 8 steps before vs. 8 after, all walking)
    and, per variant, the time from the change until the music tempo is within `band` BPM of the
    new pace and stays there for hold_s (NaN: not within 12 s)."""
    true = np.r_[np.nan, 60.0 / np.diff(s)]
    ok = np.zeros(len(s), bool)
    ok[walking(s, 2, feet)] = True
    rows, k = [], 12
    while k < len(s) - 12:
        before, after = np.median(true[k - 10:k - 2]), np.median(true[k + 4:k + 12])
        if ok[k - 10:k + 12].all() and abs(after - before) >= min_change:
            row = {"t": s[k], "before": before, "after": after}
            for name, (tt, bb) in traces.items():
                inside = (tt >= s[k]) & (tt <= s[k] + 12) & (np.abs(bb - after) <= band)
                reach = np.nan
                for i in np.flatnonzero(inside):
                    stay = (tt >= tt[i]) & (tt <= tt[i] + hold_s)
                    if np.all(np.abs(bb[stay] - after) <= band):
                        reach = tt[i] - s[k]
                        break
                row[name] = reach
            rows.append(row)
            k += 15
        else:
            k += 1
    return pd.DataFrame(rows)


def check(folder: Path):
    """The live score (prediction_score.py) recomputed from the same files: must be equal."""
    sc = live_score(folder)
    s, feet, _ = load(folder)
    P = live_predictions(folder)
    hits = 0
    for t, f in zip(s, feet):
        q = P[(P["foot"] == f) & (P["now"] <= t - LEAD_S)]
        if len(q):
            made, g = q["now"].iloc[-1], q["pred"].iloc[-1]
            hits += (t - made <= KEEP_S) and abs(g - t) < STALE_S and abs(g - t) <= HIT_S
    print(f"live score: {sc.text()}\nrecomputed: {hits}/{len(s)} within ±{HIT_S * 1000:.0f} ms, {LEAD_S * 1000:.0f} ms ahead")


def plot(out: Path, curves: dict, fsr: dict, events: pd.DataFrame | None, title: str, chosen=None):
    """curves: name -> summarise(); fsr: name -> fsr_only(); chosen: the N% (one or several) marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    styles = ["-", "--", ":", "-."]
    for i, (name, sm) in enumerate(curves.items()):
        a.plot(sm.index, sm["hit30"], styles[i % 4], lw=2.2 if i == 0 else 1.6, label=name, marker="o", ms=3)
    for i, (name, v) in enumerate(fsr.items()):
        a.axhline(v["hit30"], color="0.45", ls=styles[(i + 1) % 4], lw=1.2)
        a.text(97, v["hit30"] - 4 - 4 * i, f"{name}: {v['hit30']:.0f}%", color="0.35", fontsize=9, ha="right")
    sm0 = curves[next(iter(curves))]
    for j, n in enumerate([] if chosen is None else chosen if isinstance(chosen, (list, tuple)) else [chosen]):
        a.axvline(n, color="green", lw=1, alpha=0.6)
        a.text(n - 1, 4 + 12 * (j % 2), f"read at {n:.0f}%\n~{sm0.loc[n, 'lead_ms']:.0f} ms ahead", ha="right",
               fontsize=8, color="green")
    if events is not None and len(events):
        for kind, e in events.groupby("event"):
            x = np.nanmedian(e["pct"])
            y = 100 * np.mean(np.abs(e["err_s"].fillna(9)) <= HIT_S)
            a.plot([x], [y], "kD", ms=7)
            a.annotate(f"at {kind}: {y:.0f}%", (x, y), textcoords="offset points", xytext=(6, -14), fontsize=9)
    a.set_ylabel("strikes predicted within ±30 ms of the FSR (%)")
    a.set_ylim(0, 100)
    a.grid(alpha=0.3)
    a.legend(loc="upper left", fontsize=9)
    a.set_title(title, fontsize=11)
    b.plot(sm0.index, sm0["lead_ms"], "k-")
    b.axhline(LEAD_S * 1000, color="r", ls="--", lw=1)
    b.text(1, LEAD_S * 1000 + 15, "80 ms: last moment the beat can still move", color="r", fontsize=8)
    b.set_ylabel("time left to the\nstrike (ms, median)")
    b.set_xlabel("prediction made at N% of the expected step (0% = last strike, either foot)")
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("prediction_timing"))
    ap.add_argument("--steps", type=int, default=2, help="X: expected step = median of the last X steps")
    ap.add_argument("--check", action="store_true", help="recompute the live score from the files and stop")
    args = ap.parse_args()
    if args.check:
        for f in args.sessions:
            check(f)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    cs, cx, ev = [], {x: [] for x in (2, 3, 4)}, []
    for folder in args.sessions:
        s, feet, _ = load(folder)
        P = live_predictions(folder)
        cs.append(curve(s, feet, P, args.steps))
        for x in cx:
            cx[x].append(curve(s, feet, P.iloc[:0], x, pcts=[0]))
        ev.append(event_points(folder, s, feet, P, args.steps))
    live = summarise(pd.concat(cs))
    fsr = {f"FSR only, last {x}": fsr_only(pd.concat(c)) for x, c in cx.items()}
    live.round(1).to_csv(args.out / "accuracy_vs_step_pct_live.csv")
    plot(args.out / "accuracy_vs_step_pct_live.png", {"IMU, live (what ran)": live}, fsr, pd.concat(ev),
         f"{len(args.sessions)} sessions, as predicted live, expected step = median of last {args.steps}")
    print(live.round(1).to_string())
    for k, v in fsr.items():
        print(f"{k}: {v['hit30']:.0f}% within ±30 ms, median |error| {v['median_abs_ms']:.0f} ms")


if __name__ == "__main__":
    main()
