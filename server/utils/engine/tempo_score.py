"""
How close the music's tempo is to the walker's real pace: at every FSR step, the tempo the music is
playing against the pace the FSR measured, the cadence over the last PACE_STEPS steps (steps per
minute; two per foot, so a left/right difference cancels). The FSR is the referee, not the app's own
estimate of the pace.

Live: main.py feeds every FSR step (on_step); the GUI's accuracy panel shows it after each step
(SCORE_PACKET), and it is saved in meta.json (tempo_score).
Offline: pace_at_steps() gives the same pace from a session's strikes.csv.

The pace is what the walker just did, so during a pace change it lags by about two steps while the
music may already be moving: the error there is partly the pace's lag. replay_live.py measures the
music against a centred pace (8 steps around each step) instead, which is fairer but not causal.
"""
from collections import deque

PACE_STEPS = 4
WALKING_S = (0.25, 1.5)  # a step outside this is not walking (a stop): not scored
BAND_BPM = 2.0  # "close" means within this many BPM
RECENT = 20


def cadence(times: list) -> float | None:
    """Steps per minute over consecutive strike times, or None if one of the steps is not walking."""
    steps = [b - a for a, b in zip(times, times[1:])]
    if not steps or any(not WALKING_S[0] < s < WALKING_S[1] for s in steps):
        return None
    return 60.0 * len(steps) / (times[-1] - times[0])


def pace_at_steps(strike_times) -> list:
    """The pace (steps per minute over the last PACE_STEPS steps) at each strike, None where unknown."""
    t = list(strike_times)
    return [cadence(t[i - PACE_STEPS:i + 1]) if i >= PACE_STEPS else None for i in range(len(t))]


class TempoScore:
    def __init__(self, recent: int = RECENT):
        self._times = deque(maxlen=PACE_STEPS + 1)
        self.errors = []  # music - pace, BPM, per scored step
        self._recent = deque(maxlen=recent)
        self.last = None  # {"music", "pace", "error_bpm"} of the latest scored step, else None

    def on_step(self, strike_s: float, music_bpm: float):
        """An FSR step (sender time) and the tempo the music is playing now."""
        self._times.append(strike_s)
        self.last = None
        if len(self._times) <= PACE_STEPS or not music_bpm or music_bpm <= 0:
            return None
        pace = cadence(list(self._times))
        if pace is None:
            return None
        err = music_bpm - pace
        self.errors.append(err)
        self._recent.append(abs(err))
        self.last = {"music": round(music_bpm, 1), "pace": round(pace, 1), "error_bpm": round(err, 1)}
        return err

    def summary(self) -> dict:
        e = [abs(x) for x in self.errors]
        mean = lambda v: round(sum(v) / len(v), 2) if v else None
        return {"steps": len(e), "mean_abs_bpm": mean(e),
                "within_band_percent": round(100.0 * sum(x <= BAND_BPM for x in e) / len(e), 1) if e else None,
                "recent_mean_abs_bpm": mean(list(self._recent)), "band_bpm": BAND_BPM, "pace_steps": PACE_STEPS}

    def text(self) -> str:
        s = self.summary()
        if not s["steps"]:
            return "Tempo: no steps scored yet"
        return (f"Tempo: the music was {s['mean_abs_bpm']:.1f} BPM from the walking pace on average, within "
                f"±{BAND_BPM:g} BPM at {s['within_band_percent']:.0f}% of {s['steps']} steps")
