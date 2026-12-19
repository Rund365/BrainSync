"""
How often the strike prediction is right: the share of FSR strikes for which the prediction the
app had LEAD_S before the strike was within ±TOLERANCE_S of it. The FSR is the referee.

Live: StrikeTracker feeds every prediction (on_prediction) and every FSR strike (on_strike); read
the result anywhere with tracker.score.summary() or tracker.score.text(). It is also saved in
meta.json (strike_tracking.prediction_score).
Offline: score_session(folder) computes the same from a recorded session's predictions.csv and
strikes.csv, which is what the app predicted live (no replay).

All times are on the sender clock (seconds). A strike with no prediction in force LEAD_S before it,
or one more than STALE_S off (a guess for another strike), counts as a miss.
"""
import csv
from collections import deque
from pathlib import Path

RIGHT, LEFT = 1, 2
NAME = {RIGHT: "right", LEFT: "left"}
LEAD_S = 0.080  # the beat must be sent ~30 ms (output latency) before the sound, plus margin
TOLERANCE_S = 0.030
RECENT = 20  # strikes in the rolling "lately" figure
STALE_S = 0.5  # a prediction this far from the strike was for another strike (score_predictions.py)
KEEP_S = 1.5  # predictions older than this before a strike are not used


class PredictionScore:
    def __init__(self, lead_s: float = LEAD_S, tolerance_s: float = TOLERANCE_S, recent: int = RECENT):
        self.lead_s, self.tolerance_s = lead_s, tolerance_s
        self._made = {f: deque(maxlen=4000) for f in (RIGHT, LEFT)}  # (made at, predicted strike)
        self.hits = {RIGHT: 0, LEFT: 0}
        self.steps = {RIGHT: 0, LEFT: 0}
        self.errors_ms = {RIGHT: [], LEFT: []}  # predicted - actual, for the strikes that had a prediction
        self._recent = deque(maxlen=recent)
        self.last = None  # the latest strike: {"foot", "strike_s", "error_ms" (None = no prediction), "hit"}

    def on_prediction(self, foot: int, now_s: float, predicted_s: float):
        """A prediction for this foot's next strike, made at now_s."""
        made = self._made[foot]
        if not made or made[-1][1] != predicted_s:  # keep changes only
            made.append((now_s, predicted_s))

    def on_strike(self, foot: int, strike_s: float) -> bool:
        """A real (FSR) strike. Returns whether it was predicted in time and within tolerance."""
        made_at, guess = next(((t, p) for t, p in reversed(self._made[foot])
                               if t <= strike_s - self.lead_s), (None, None))
        ok = guess is not None and strike_s - made_at <= KEEP_S and abs(guess - strike_s) < STALE_S
        hit = ok and abs(guess - strike_s) <= self.tolerance_s
        if ok:
            self.errors_ms[foot].append((guess - strike_s) * 1000)
        self.steps[foot] += 1
        self.hits[foot] += hit
        self._recent.append(hit)
        self.last = {"foot": foot, "strike_s": strike_s, "hit": bool(hit),
                     "error_ms": round((guess - strike_s) * 1000, 1) if ok else None}
        return hit

    def summary(self) -> dict:
        """{"right"/"left"/"both": {"steps", "hits", "percent"}, "recent_percent", "lead_ms", "tolerance_ms"}"""
        def part(hits, steps):
            return {"steps": steps, "hits": hits, "percent": round(100 * hits / steps, 1) if steps else None}
        out = {NAME[f]: part(self.hits[f], self.steps[f]) for f in (RIGHT, LEFT)}
        out["both"] = part(sum(self.hits.values()), sum(self.steps.values()))
        out["recent_percent"] = round(100 * sum(self._recent) / len(self._recent), 1) if self._recent else None
        out["lead_ms"], out["tolerance_ms"] = round(self.lead_s * 1000), round(self.tolerance_s * 1000)
        return out

    def text(self) -> str:
        s = self.summary()
        pct = lambda p: "-" if p is None else f"{p:.0f}%"
        return (f"Predicted {s['lead_ms']} ms ahead within ±{s['tolerance_ms']} ms: "
                f"right {pct(s['right']['percent'])} ({s['right']['hits']}/{s['right']['steps']}), "
                f"left {pct(s['left']['percent'])} ({s['left']['hits']}/{s['left']['steps']}), "
                f"last {self._recent.maxlen} {pct(s['recent_percent'])}")


def score_session(folder, lead_s: float = LEAD_S, tolerance_s: float = TOLERANCE_S) -> PredictionScore:
    """The score of what the app predicted live in a recorded session (predictions.csv, strikes.csv)."""
    folder = Path(folder)
    events = []  # (time, order, kind, foot, value): predictions before a strike at the same time
    with open(folder / "predictions.csv", newline="") as f:
        for r in csv.DictReader(f):
            events.append((float(r["sender_s_made"]), 0, "p", int(r["foot"]), float(r["predicted_sender_s"])))
    with open(folder / "strikes.csv", newline="") as f:
        for r in csv.DictReader(f):
            events.append((int(r["sender_t_us"]) / 1e6, 1, "s", int(r["foot"]), None))
    score = PredictionScore(lead_s, tolerance_s)
    for t, _, kind, foot, value in sorted(events):
        if kind == "p":
            score.on_prediction(foot, t, value)
        else:
            score.on_strike(foot, t)
    return score


if __name__ == "__main__":
    import sys
    for session in sys.argv[1:] or sys.exit("usage: python utils/engine/prediction_score.py <session folder> [...]"):
        print(f"{Path(session).name}: {score_session(session).text()}")
