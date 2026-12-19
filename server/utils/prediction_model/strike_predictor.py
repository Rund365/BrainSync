"""
Predicts when the next foot strike (landing) will happen (Integration Plan §16).

Estimates for the next landing, all in sender time:
  B0 rhythm     last landing + usual step time onto this foot   (~1 step ahead)
  B1 toe-off    toe-off of the swinging foot + its usual TO->landing delay
  B2 mid-swing  mid-swing of the swinging foot + its usual MS->landing delay,
                scaled by how fast this swing is (TO -> MS against the foot's usual)
  B3 rise       the swinging foot leaves the ground (events.py RISE) + its usual RISE->landing delay
  B5 fall       its rise is ending (events.py FALL) + its usual FALL->landing delay
  B4 top        its highest point (events.py TOP) + its usual TOP->landing delay
  B6 Zank       Zank, Nescher, Kunz, VRST 2013, their Z-II: time left after the UP event =
                a + b * (UP - SW) (their Eq. 1, linear, events 1 and 3; events.py), a and b fitted
                by least squares (their Eq. 2) on this foot's earlier steps, so a faster swing is
                predicted shorter at once
  B7 Zank end   the same with their Z-IV events 1 and 4: time left after SE = a + b * (SE - SW)
                (fitted linear, not quadratic as theirs: fewer steps to fit on). SE comes about
                60 ms before the landing, so B7 only helps when the beat can still move that late
  B8 foot path  time left = a quadratic ridge regression on the swinging foot's path now (events.py
                path(): height, vertical speed and acceleration since the foot left the ground,
                its highest point so far, the pitch rate and the tilt), refitted on the path
                samples 80-300 ms before earlier landings. Unlike the others it is updated at every
                sample, so it sees how this swing is going
B1 / B2 / B6 / B7 need a forward swing; B3 / B4 / B5 also work without one (e.g. stepping in place).
Once the landing is near, B8 is the prediction (B8_HANDOVER_S). Before that the estimates are fused by
inverse variance: each weighs 1 / (its recent error)², so the newest, most precise one dominates
as the landing approaches. Estimates far from the most precise one are left out.

Everything is learned per person and per foot from the IMU strikes (fed to on_strike): on each
landing the delays and the step time are added to rolling medians, and
each method's error is recorded to update its weight.
"""
import threading
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field
from statistics import median

import numpy as np

RIGHT, LEFT = 1, 2
HISTORY = 8  # strides kept for the rolling medians
MIN_HISTORY = 3
PRIOR_SIGMA_S = {"B0": 0.040, "B1": 0.025, "B2": 0.012,
                 "B3": 0.030, "B4": 0.025, "B5": 0.025,  # B3 / B4 / B5: spread measured on the recordings
                 "B6": 0.055,  # B6 / B7: spread of Zank's Z-II / Z-IV fitted live on recording 2026-12-06
                 "B7": 0.040,  # (prediction_comparison.py)
                 "B8": 0.030}
ZANK = {"B6": ("SW", "UP"), "B7": ("SW", "SE")}  # estimate -> (first event, last event)
ZANK_STEPS = 30  # B6 / B7 are fitted on this foot's last steps
ZANK_MIN_STEPS = 10  # and only once it has this many (prediction_comparison.py MIN_FIT)
# B8
# Inputs: events.py path(), and which foot. Replayed on the three 2026-12-06 walks, 80 ms ahead within
# ±30 ms of the FSR: pitch rate and tilt added 2-3 points; the size of the acceleration, the forward
# acceleration and the foot took the mean from 72 to 80 % (every prediction 250-80 ms: 56 to 61 %)
PATH_FEATURES = ("h", "vz", "av", "hmax", "since_top", "since_flat", "ttc", "w", "tilt", "an", "af", "foot")
PATH_TRAIN_S = (0.08, 0.30)  # path samples this long before a landing train B8
PATH_ROWS = 3000  # training samples kept (both feet: ~60 strikes)
PATH_MIN_ROWS = 200  # B8 starts after this many (~10 strikes)
PATH_REFIT = 5  # refitted every this many strikes (only with PATH_LIVE_REFIT)
# B8 is trained once, before the sessions (utils/analysis/train_b8.py), saved to PATH_MODEL_FILE and
# loaded at start; it is not refitted during a session. Refitting in a thread every PATH_REFIT strikes
# froze the engine on 2026-12-06 (session 17-27-56). PATH_LIVE_REFIT = True brings the refits back.
PATH_MODEL_FILE = Path(__file__).resolve().parents[2] / "b8_model.txt"  # server/b8_model.txt
PATH_LIVE_REFIT = False
# The regression: "lgbm" (LightGBM, Ke et al., NeurIPS 2017) or "ridge" (quadratic ridge, numpy
# only). Replayed on 2026-12-06 (both sessions, both feet), LightGBM put 58 % of the predictions
# made 250-80 ms ahead and 66 % of those 80 ms ahead within ±30 ms of the FSR, the ridge 57 / 55 %
PATH_MODEL = "lgbm"
PATH_LGBM = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=10, n_jobs=1,
                 verbose=-1)  # small trees: a few thousand samples
PATH_RIDGE = 10.0  # ridge penalty on the standardised quadratic terms (0.1-10 tried: within 2 points)
PATH_LEFT_S = (0.0, 0.8)  # a time left outside this is not trusted
# B8 is the prediction, without fusion, once the other estimates put the landing less than this
# far ahead. B8 is trained on the last PATH_TRAIN_S of the swing, so earlier it cannot know how much
# more is left, and the event clues are used. Replayed on 2026-12-06 (both feet): every prediction
# 250-80 ms ahead within ±30 ms of the FSR, 56 % (walk) / 52 % (calibration walk), against 44 / 24 %
# fused with B8 among the others (inverse-variance fusion pulls it towards the event clues, which do
# not see this swing); 300 ms ahead 46 / 21 %, while B8 used at any time gave 1 / 2 %
B8_HANDOVER_S = 0.30
# Each method is judged on its estimate from this long before the landing: B8 changes at every
# sample, and its estimate just before the landing is right by construction, not by skill
JUDGE_S = 0.10
ZANK_LEFT_S = (0.0, 1.5)  # last event -> landing, plausible range (prediction_comparison.py MAX_LEAD_S)
RISE_DELAY_S = (0.1, 0.8)  # rise -> landing, plausible range
TOP_DELAY_S = (0.02, 0.5)  # top of the lift -> strike, plausible range (also for FALL)
MIN_SIGMA_S = 0.004
STEP_RANGE_S = (0.25, 1.5)  # step times outside this are not walking (stopped, started)
# Swing speed: a faster swing (shorter TO -> MS than this foot's usual) also ends sooner, so
# B2's MS -> strike delay is scaled by (TO -> MS now / usual) ** SCALE_POWER. Below 1 because
# the swing timing jitters, and a full scale passes that jitter on to steady walking
SCALE_B2 = True
SCALE_RANGE = (0.7, 1.3)
SCALE_POWER = 0.75
# Fusion leaves out an estimate that is more than this many of its own sigmas away from the
# most precise one (during a pace change B0 / B1 lag, and averaging them in pulls the guess late)
FUSE_GATE = 3.0
# A guess this long past means that strike is not coming (a weight shift while standing gives a
# toe-off without a step). Not sooner: a step lost on the link arrives a whole step late, and
# until then the music must not take it for a stop
STALE_S = 1.0

@dataclass
class StrikePrediction:
    foot: int
    sender_s: float  # predicted landing (IMU impact) time
    sigma_s: float
    method: str  # which estimate weighs most
    estimates: dict = field(default_factory=dict)  # method -> (sender_s, sigma_s)
    strike_number: int = 0  # index of the strike this prediction is for


def other(foot: int) -> int:
    return LEFT if foot == RIGHT else RIGHT


class StrikePredictor:
    def __init__(self, background_fit: bool = True, path_model_file: Path | None = PATH_MODEL_FILE):
        """background_fit: with PATH_LIVE_REFIT, refit B8 in a thread, so the live loop never waits
        for it (a replay fits in line, to give the same result every time).
        path_model_file: the B8 model trained before the sessions (train_b8.py); None = no B8 model
        (train_b8.py collects its training rows that way)."""
        self.background_fit = background_fit
        self._fitting = False
        self.step_times = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}  # step ending on foot f
        self.to_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.ms_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.to_ms = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}  # TO -> MS of each swing
        self.rise_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.top_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.fall_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self._air = {f: {} for f in (RIGHT, LEFT)}  # foot -> {"RISE": t, "FALL": t, "TOP": t} since its last landing
        # estimate -> foot -> (last - first event, landing - last event) per step
        self.zank = {m: {f: deque(maxlen=ZANK_STEPS) for f in (RIGHT, LEFT)} for m in ZANK}
        self._zank = {f: {} for f in (RIGHT, LEFT)}  # foot -> {"SW": t, "UP": t, "SE": t} of its current swing
        self.errors = {m: deque(maxlen=HISTORY) for m in PRIOR_SIGMA_S}
        self.last_strike = None  # (foot, sender_s)
        self.strike_count = 0
        self.recent_steps = deque(maxlen=4 * HISTORY)  # step times of both feet, in order
        self._swing = {f: {} for f in (RIGHT, LEFT)}  # foot -> {"TO": t, "MS": t} of its current swing
        self._path_swing = {f: deque(maxlen=60) for f in (RIGHT, LEFT)}  # (t, features) of the current swing
        self._path_now = {f: None for f in (RIGHT, LEFT)}
        self._path_X, self._path_y = deque(maxlen=PATH_ROWS), deque(maxlen=PATH_ROWS)
        self._path_model, self.path_model_info = load_path_model(path_model_file)  # features -> time left (s)
        self._path_strikes = 0
        self._made = deque(maxlen=256)  # (now, foot, {method: estimate}) for the coming strike, for scoring

    # ----------- Inputs -----------
    def on_event(self, foot: int, kind: str, sender_s: float):
        if kind == "TO":
            self._swing[foot] = {"TO": sender_s}
        elif kind == "MS":
            self._swing[foot]["MS"] = sender_s
        elif kind in ("RISE", "FALL", "TOP"):
            self._air[foot][kind] = sender_s
        elif kind == "SW":
            self._zank[foot] = {"SW": sender_s}
        elif kind in ("UP", "SE"):
            self._zank[foot][kind] = sender_s

    def on_path(self, foot: int, path: dict | None):
        """The foot's path now (events.py FootTracker.path()), None while it is flat."""
        self._path_now[foot] = path
        if path is not None:
            self._path_swing[foot].append((path["t"], _path_x(foot, path)))

    def on_strike(self, foot: int, sender_s: float) -> dict:
        """Learn from a real strike. Returns each method's error (actual - predicted) for it."""
        errors = {}
        # Each method is judged on its estimate from JUDGE_S before the landing (the landing is
        # reported a little after it happened)
        made = next(((f, est) for now, f, est in reversed(self._made) if now <= sender_s - JUDGE_S), None)
        if self.last_strike and made is not None and made[0] == foot:
            made = made[1]
            for method in PRIOR_SIGMA_S:
                if method in made:
                    err = sender_s - made[method]
                    if abs(err) < 0.3:  # a wild miss is a stop/start, not the method's precision
                        self.errors[method].append(err)
                    errors[method] = err

        swing = self._swing[foot]
        if "TO" in swing and 0.15 < sender_s - swing["TO"] < 0.8:
            self.to_delay[foot].append(sender_s - swing["TO"])
        if "MS" in swing and 0.03 < sender_s - swing["MS"] < 0.5:
            self.ms_delay[foot].append(sender_s - swing["MS"])
            if "TO" in swing and 0.03 < swing["MS"] - swing["TO"] < 0.5:
                self.to_ms[foot].append(swing["MS"] - swing["TO"])
        air = self._air[foot]
        if "RISE" in air and RISE_DELAY_S[0] < sender_s - air["RISE"] < RISE_DELAY_S[1]:
            self.rise_delay[foot].append(sender_s - air["RISE"])
        if "TOP" in air and TOP_DELAY_S[0] < sender_s - air["TOP"] < TOP_DELAY_S[1]:
            self.top_delay[foot].append(sender_s - air["TOP"])
        if "FALL" in air and TOP_DELAY_S[0] < sender_s - air["FALL"] < TOP_DELAY_S[1]:
            self.fall_delay[foot].append(sender_s - air["FALL"])
        self._air[foot] = {}
        self._learn_path(foot, sender_s)
        z = self._zank[foot]
        for method, (first, last) in ZANK.items():
            if first in z and last in z and ZANK_LEFT_S[0] < sender_s - z[last] < ZANK_LEFT_S[1]:
                self.zank[method][foot].append((z[last] - z[first], sender_s - z[last]))
        self._zank[foot] = {}
        if self.last_strike and self.last_strike[0] != foot:
            step = sender_s - self.last_strike[1]
            if STEP_RANGE_S[0] < step < STEP_RANGE_S[1]:
                self.step_times[foot].append(step)
                self.recent_steps.append(step)
            else:
                self.recent_steps.clear()  # stopped: the old pace no longer applies

        self.last_strike = (foot, sender_s)
        self.strike_count += 1
        self._swing[foot] = {}
        self._made.clear()
        return errors

    # ----------- Output -----------
    def cadence_bpm(self, steps: int = 4, ahead: float | None = None, min_steps: int | None = None) -> float | None:
        """Steps per minute over the last `steps` steps, from exact strike times.
        An even number has as many left as right steps, so a left/right difference cancels.
        With `ahead`, a straight line is fitted through the step times and read `ahead` steps
        after the last one, so a speed change is followed without the lag of an average.
        After a stop, `min_steps` or more steps are enough (default: all `steps`)."""
        available = len(self.recent_steps)
        if available < (steps if min_steps is None else min_steps):
            return None
        steps = min(steps, available)
        if steps >= 2:
            steps = steps // 2 * 2
        if ahead is None or steps < 4:
            recent = list(self.recent_steps)[-steps:]
            return 60.0 * len(recent) / sum(recent)
        return 60.0 / self._trend_step(steps, ahead)

    def _trend_step(self, steps: int, ahead: float) -> float:
        """Step time (s) from a straight line through the last `steps` step times, read `ahead`
        steps after the last one. Fitted on left + right pairs, so the foot difference cancels."""
        recent = list(self.recent_steps)[-steps:]
        pairs = [recent[i - 1] + recent[i] for i in range(1, len(recent))]  # pair i is centred on step i - 0.5
        xs = [i - 0.5 for i in range(1, len(recent))]
        x_mean, p_mean = sum(xs) / len(xs), sum(pairs) / len(pairs)
        slope = (sum((x - x_mean) * (p - p_mean) for x, p in zip(xs, pairs))
                 / sum((x - x_mean) ** 2 for x in xs))
        step = (p_mean + slope * (len(recent) - 1 + ahead - x_mean)) / 2.0
        return max(min(recent) * 0.85, min(max(recent) * 1.15, step))

    @staticmethod
    def _scale(now_s: float, usual) -> float:
        """This swing's duration relative to the foot's usual one (1.0 without enough history)."""
        if len(usual) < MIN_HISTORY or now_s <= 0:
            return 1.0
        return max(SCALE_RANGE[0], min(SCALE_RANGE[1], now_s / median(usual))) ** SCALE_POWER

    def _zank_left(self, method: str, foot: int, dt: float) -> float:
        """B6 / B7: time from the last event to the landing, a + b * dt, least squares over this
        foot's steps."""
        xs, ys = zip(*self.zank[method][foot])
        x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - x_mean) ** 2 for x in xs)
        b = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
        return y_mean + b * (dt - x_mean)

    def _learn_path(self, foot: int, sender_s: float):
        for t, x in self._path_swing[foot]:
            if PATH_TRAIN_S[0] <= sender_s - t <= PATH_TRAIN_S[1]:
                self._path_X.append(x)
                self._path_y.append(sender_s - t)
        self._path_swing[foot].clear()
        self._path_strikes += 1
        if PATH_LIVE_REFIT and self._path_strikes % PATH_REFIT == 0 and len(self._path_y) >= PATH_MIN_ROWS and not self._fitting:
            X, y = np.array(self._path_X), np.array(self._path_y)
            if self.background_fit:
                self._fitting = True
                threading.Thread(target=self._fit_path, args=(X, y), daemon=True).start()
            else:
                self._fit_path(X, y)

    def _fit_path(self, X: np.ndarray, y: np.ndarray):
        try:
            if PATH_MODEL == "lgbm":
                import lightgbm
                booster = lightgbm.LGBMRegressor(**PATH_LGBM).fit(X, y).booster_
                self._path_model = lambda x: float(booster.predict(x[None, :])[0])
            else:
                mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
                Q = _quadratic((X - mean) / std)
                q_mean, y_mean = Q.mean(axis=0), y.mean()
                Qc = Q - q_mean
                w = np.linalg.solve(Qc.T @ Qc + PATH_RIDGE * np.eye(Q.shape[1]), Qc.T @ (y - y_mean))
                b = y_mean - q_mean @ w
                self._path_model = lambda x: float(_quadratic(((x - mean) / std)[None, :])[0] @ w + b)
        finally:
            self._fitting = False

    def _path_left(self, foot: int, path: dict) -> float | None:
        """B8: time from the path sample to the landing, or None without a model."""
        model = self._path_model  # one read: a background fit may replace it
        if model is None:
            return None
        left = model(np.array(_path_x(foot, path), float))
        return left if PATH_LEFT_S[0] < left < PATH_LEFT_S[1] else None

    def sigma(self, method: str) -> float:
        errs = self.errors[method]
        if len(errs) < MIN_HISTORY:
            return PRIOR_SIGMA_S[method]
        return max((sum(e * e for e in errs) / len(errs)) ** 0.5, MIN_SIGMA_S)

    def predict(self, now_sender_s: float) -> StrikePrediction | None:
        """Best guess for the next strike, or None if there is nothing to go on (standing)."""
        if not self.last_strike:
            return None
        last_foot, last_t = self.last_strike
        foot = other(last_foot)
        swing = self._swing[foot]
        estimates = {}

        if len(self.step_times[foot]) >= MIN_HISTORY:
            estimates["B0"] = last_t + median(self.step_times[foot])
        if "TO" in swing and len(self.to_delay[foot]) >= MIN_HISTORY:
            estimates["B1"] = swing["TO"] + median(self.to_delay[foot])
        if "MS" in swing and len(self.ms_delay[foot]) >= MIN_HISTORY:
            scale = 1.0
            if SCALE_B2 and "TO" in swing:
                scale = self._scale(swing["MS"] - swing["TO"], self.to_ms[foot])
            estimates["B2"] = swing["MS"] + median(self.ms_delay[foot]) * scale
        air = self._air[foot]
        if "RISE" in air and len(self.rise_delay[foot]) >= MIN_HISTORY:
            estimates["B3"] = air["RISE"] + median(self.rise_delay[foot])
        if "TOP" in air and len(self.top_delay[foot]) >= MIN_HISTORY:
            estimates["B4"] = air["TOP"] + median(self.top_delay[foot])
        if "FALL" in air and len(self.fall_delay[foot]) >= MIN_HISTORY:
            estimates["B5"] = air["FALL"] + median(self.fall_delay[foot])
        z = self._zank[foot]
        for method, (first, last) in ZANK.items():
            if first in z and last in z and len(self.zank[method][foot]) >= ZANK_MIN_STEPS:
                estimates[method] = z[last] + self._zank_left(method, foot, z[last] - z[first])
        path = self._path_now[foot]
        if path is not None:
            left = self._path_left(foot, path)
            if left is not None:
                estimates["B8"] = path["t"] + left

        # A rhythm guess that is long past (no swing seen) means the person stopped
        if "B0" in estimates and not swing and not air and now_sender_s > estimates["B0"] + 0.15:
            del estimates["B0"]
        estimates = {m: t for m, t in estimates.items() if now_sender_s <= t + STALE_S}
        if not estimates:
            return None

        made = {**(self._made[-1][2] if self._made else {}), **estimates}  # each method's latest
        if not self._made or self._made[-1][2] != made:
            self._made.append((now_sender_s, foot, made))
        all_estimates = {m: (estimates[m], self.sigma(m)) for m in estimates}
        if "B8" in estimates:
            b8 = estimates.pop("B8")
            if not estimates or self._inverse_variance(estimates) - now_sender_s < B8_HANDOVER_S:
                return StrikePrediction(foot=foot, sender_s=b8, sigma_s=self.sigma("B8"), method="B8",
                                        estimates=all_estimates, strike_number=self.strike_count)
        weights = {m: 1.0 / self.sigma(m) ** 2 for m in estimates}
        if FUSE_GATE:
            best = max(weights, key=lambda m: (weights[m], m))  # a tie goes to the later event
            weights = {m: w for m, w in weights.items()
                       if m == best or abs(estimates[m] - estimates[best]) < FUSE_GATE * self.sigma(m)}
        total = sum(weights.values())
        t = sum(estimates[m] * w for m, w in weights.items()) / total
        return StrikePrediction(
            foot=foot, sender_s=t, sigma_s=total ** -0.5,
            method=max(weights, key=weights.get),
            estimates=all_estimates,
            strike_number=self.strike_count,
        )

    def _inverse_variance(self, estimates: dict) -> float:
        weights = {m: 1.0 / self.sigma(m) ** 2 for m in estimates}
        return sum(estimates[m] * w for m, w in weights.items()) / sum(weights.values())

    def state(self) -> dict:
        def med(d):
            return round(median(d) * 1000, 1) if d else None
        return {
            "step_ms": {"right": med(self.step_times[RIGHT]), "left": med(self.step_times[LEFT])},
            "to_delay_ms": {"right": med(self.to_delay[RIGHT]), "left": med(self.to_delay[LEFT])},
            "ms_delay_ms": {"right": med(self.ms_delay[RIGHT]), "left": med(self.ms_delay[LEFT])},
            "rise_delay_ms": {"right": med(self.rise_delay[RIGHT]), "left": med(self.rise_delay[LEFT])},
            "top_delay_ms": {"right": med(self.top_delay[RIGHT]), "left": med(self.top_delay[LEFT])},
            "fall_delay_ms": {"right": med(self.fall_delay[RIGHT]), "left": med(self.fall_delay[LEFT])},
            "sigma_ms": {m: round(self.sigma(m) * 1000, 1) for m in PRIOR_SIGMA_S},
            "b8_model": self.path_model_info,
        }


def load_path_model(path: Path | None):
    """The B8 model saved by train_b8.py -> (features -> time left, info for meta.json), or (None, why)."""
    if path is None:
        return None, None
    path = Path(path)
    if not path.exists():
        return None, f"no B8 model ({path.name} missing: run utils/analysis/train_b8.py)"
    import lightgbm
    booster = lightgbm.Booster(model_file=str(path))
    if booster.feature_name() != list(PATH_FEATURES):
        return None, f"B8 model {path.name} ignored: trained on other inputs ({booster.feature_name()})"
    return (lambda x: float(booster.predict(x[None, :], num_threads=1)[0])), path.name


def _path_x(foot: int, path: dict) -> list:
    """B8's inputs from a path sample."""
    return [float(foot) if k == "foot" else path[k] for k in PATH_FEATURES]


def _quadratic(X: np.ndarray) -> np.ndarray:
    """The features and all their products of two (no constant: the intercept is fitted apart)."""
    n = X.shape[1]
    pairs = [X[:, i] * X[:, j] for i in range(n) for j in range(i, n)]
    return np.column_stack([X] + pairs)
