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
  B8 foot path  time left = a quadratic ridge regression on the swinging foot's path now (events.py
                path(): height, vertical speed and acceleration since the foot left the ground,
                its highest point so far, the pitch rate and the tilt), refitted on the path
                samples 80-300 ms before earlier landings. Unlike the others it is updated at every
                sample, so it sees how this swing is going
  B8E early    the same on the samples 0.25-0.5 s before the landing (PATH_EARLY_TRAIN_S), the
                prediction earlier in the swing, before B8 takes over
(Zank, Nescher, Kunz, VRST 2013, Z-II / Z-IV, were B6 / B7: replayed on 10.12 with B8 and B8E they
changed no prediction, so they were removed.)
B1 / B2 need a forward swing; B3 / B4 / B5 also work without one (e.g. stepping in place).
Once the landing is near, B8 is the prediction (B8_HANDOVER_S). Before that the estimates are fused by
inverse variance: each weighs 1 / (its recent error)², so the newest, most precise one dominates
as the landing approaches. Estimates far from the most precise one are left out.

Everything is learned per person and per foot from the IMU strikes (fed to on_strike): on each
landing the delays and the step time are added to rolling medians, and
each method's error is recorded to update its weight.
"""
import threading
from collections import deque
from dataclasses import dataclass, field
from statistics import median

import numpy as np

RIGHT, LEFT = 1, 2
HISTORY = 8  # strides kept for the rolling medians
MIN_HISTORY = 3
PRIOR_SIGMA_S = {"B0": 0.040, "B1": 0.025, "B2": 0.012,
                 "B3": 0.030, "B4": 0.025, "B5": 0.025,  # B3 / B4 / B5: spread measured on the recordings
                 "B8": 0.030, "B8E": 0.040}
# B8
# Inputs: events.py path(), and which foot. Replayed on the three 2026-12-06 walks, 80 ms ahead within
# ±30 ms of the FSR: pitch rate and tilt added 2-3 points; the size of the acceleration, the forward
# acceleration and the foot took the mean from 72 to 80 % (every prediction 250-80 ms: 56 to 61 %)
PATH_FEATURES = ("h", "vz", "av", "hmax", "since_top", "since_flat", "ttc", "w", "tilt", "an", "af", "foot")
PATH_TRAIN_S = (0.08, 0.30)  # path samples this long before a landing train B8
# B8E, the early foot path: the same regression trained on the samples 0.25-0.5 s before the landing,
# where B8 (trained on the last 0.3 s) cannot know how much is left. Replayed on 10.12 (replay_live.py),
# one model over 0.08-0.45 s was better at 50-60% of the step but worse at 70-85%: two models keep both.
# It is the prediction while the other estimates put the landing B8_HANDOVER_S..B8E_HANDOVER_S away,
# inside its training window: taking over from 0.6 s, it made 5-30% of the step worse (29-49 % within
# ±30 ms against ~60 % without it); from 0.45 s that is gone and 40-60% keep the gain. None: off
PATH_EARLY_TRAIN_S = (0.25, 0.50)
B8E_HANDOVER_S = 0.45
METHODS_OFF = frozenset()  # estimates left out (replay_live.py --set METHODS_OFF=..., to test what each adds)
PATH_ROWS = 3000  # training samples kept (both feet: ~60 strikes)
PATH_MIN_ROWS = 200  # B8 starts after this many (~10 strikes)
PATH_REFIT = 5  # refitted every this many strikes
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
B8_HANDOVER_S = 0.25  # 0.30 before B8E; replayed on 10.12 with B8E: 0.25 took 50% of the step from 61 to 74% (no loss later)
# Each method is judged on its estimate from this long before the landing: B8 changes at every
# sample, and its estimate just before the landing is right by construction, not by skill
JUDGE_S = 0.10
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
    def __init__(self, background_fit: bool = True):
        """background_fit: refit B8 in a thread, so the live loop never waits for it (a replay
        fits in line, to give the same result every time)."""
        self.background_fit = background_fit
        self.step_times = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}  # step ending on foot f
        self.to_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.ms_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.to_ms = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}  # TO -> MS of each swing
        self.rise_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.top_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self.fall_delay = {f: deque(maxlen=HISTORY) for f in (RIGHT, LEFT)}
        self._air = {f: {} for f in (RIGHT, LEFT)}  # foot -> {"RISE": t, "FALL": t, "TOP": t} since its last landing
        self.errors = {m: deque(maxlen=HISTORY) for m in PRIOR_SIGMA_S}
        self.last_strike = None  # (foot, sender_s)
        self.strike_count = 0
        self.recent_steps = deque(maxlen=4 * HISTORY)  # step times of both feet, in order
        self._swing = {f: {} for f in (RIGHT, LEFT)}  # foot -> {"TO": t, "MS": t} of its current swing
        self._path_swing = {f: deque(maxlen=60) for f in (RIGHT, LEFT)}  # (t, features) of the current swing
        self._path_now = {f: None for f in (RIGHT, LEFT)}
        self._paths = {"B8": _PathModel(PATH_TRAIN_S)}  # foot-path estimates, by name
        if PATH_EARLY_TRAIN_S:
            self._paths["B8E"] = _PathModel(PATH_EARLY_TRAIN_S)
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

    def _learn_path(self, foot: int, sender_s: float):
        for model in self._paths.values():
            model.learn(self._path_swing[foot], sender_s)
        self._path_swing[foot].clear()
        self._path_strikes += 1
        if self._path_strikes % PATH_REFIT == 0:
            for model in self._paths.values():
                if len(model.y) >= PATH_MIN_ROWS and not model.fitting:
                    model.fit(self.background_fit)

    def path_rows(self) -> dict:
        """The foot-path models' training rows (name -> (features, time left to the landing)), to
        carry to the next session of the same walker."""
        return {name: (np.array(m.X, float), np.array(m.y, float)) for name, m in self._paths.items()}

    def save_path_file(self, path, stamp: str = ""):
        """Keep the foot-path models' training rows for the next session (main.py, at the end).
        stamp: what they belong to (main.py: the IMU calibration's creation time, i.e. the mounting)."""
        rows = self.path_rows()
        if not any(len(y) for _, y in rows.values()):
            return
        np.savez(path, features=np.array(PATH_FEATURES), stamp=np.array(stamp),
                 **{f"{name}_{part}": v for name, (X, y) in rows.items() for part, v in (("X", X), ("y", y))})

    def load_path_file(self, path, stamp: str = "") -> int:
        """Start from the rows saved by an earlier session (main.py, at the start), only if they have
        the same stamp (the same mounting: a new calibration walk starts the model again) and the same
        inputs. Returns how many rows were loaded."""
        try:
            data = np.load(path)
        except (OSError, ValueError):
            return 0
        if tuple(data["features"]) != PATH_FEATURES or str(data["stamp"]) != stamp:
            return 0
        rows = {name: (data[f"{name}_X"], data[f"{name}_y"]) for name in self._paths if f"{name}_X" in data}
        self.load_path_rows(rows)
        return sum(len(y) for _, y in rows.values())

    def load_path_rows(self, rows: dict):
        """Start from the rows of earlier sessions of the same walker and fit on them at once, so the
        foot path predicts from the first steps (otherwise it needs ~10 strikes)."""
        for name, (X, y) in rows.items():
            model = self._paths.get(name)
            X, y = np.asarray(X, float), np.asarray(y, float)
            if model is None or not len(y) or X.ndim != 2 or X.shape[1] != len(PATH_FEATURES):
                continue
            model.X.extend(X.tolist())
            model.y.extend(y.tolist())
            if len(model.y) >= PATH_MIN_ROWS:
                model.fit(background=False)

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
        path = self._path_now[foot]
        if path is not None:
            x = np.array(_path_x(foot, path), float)
            for name, model in self._paths.items():
                left = model.left(x)
                if left is not None:
                    estimates[name] = path["t"] + left

        for method in METHODS_OFF:
            estimates.pop(method, None)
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
        paths = {name: estimates.pop(name) for name in ("B8", "B8E") if name in estimates}
        ahead = self._inverse_variance(estimates) - now_sender_s if estimates else 0.0
        for name, handover in (("B8", B8_HANDOVER_S), ("B8E", B8E_HANDOVER_S)):
            if name in paths and ahead < handover:  # the foot path is the prediction from here on
                return StrikePrediction(foot=foot, sender_s=paths[name], sigma_s=self.sigma(name), method=name,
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
        }


class _PathModel:
    """A foot-path regression (B8, B8E): path features -> time left to the landing, trained on the
    path samples `window` (s) before earlier landings."""
    def __init__(self, window: tuple):
        self.window = window
        self.X, self.y = deque(maxlen=PATH_ROWS), deque(maxlen=PATH_ROWS)
        self.model = None
        self.fitting = False

    def learn(self, samples, landing_s: float):
        for t, x in samples:
            if self.window[0] <= landing_s - t <= self.window[1]:
                self.X.append(x)
                self.y.append(landing_s - t)

    def fit(self, background: bool):
        X, y = np.array(self.X), np.array(self.y)
        if background:
            self.fitting = True
            threading.Thread(target=self._fit, args=(X, y), daemon=True).start()
        else:
            self._fit(X, y)

    def _fit(self, X: np.ndarray, y: np.ndarray):
        try:
            if PATH_MODEL == "lgbm":
                import lightgbm
                booster = lightgbm.LGBMRegressor(**PATH_LGBM).fit(X, y).booster_
                self.model = lambda x: float(booster.predict(x[None, :])[0])
            else:
                mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
                Q = _quadratic((X - mean) / std)
                q_mean, y_mean = Q.mean(axis=0), y.mean()
                Qc = Q - q_mean
                w = np.linalg.solve(Qc.T @ Qc + PATH_RIDGE * np.eye(Q.shape[1]), Qc.T @ (y - y_mean))
                b = y_mean - q_mean @ w
                self.model = lambda x: float(_quadratic(((x - mean) / std)[None, :])[0] @ w + b)
        finally:
            self.fitting = False

    def left(self, x: np.ndarray) -> float | None:
        model = self.model  # one read: a background fit may replace it
        if model is None:
            return None
        left = model(x)
        return left if PATH_LEFT_S[0] < left < PATH_LEFT_S[1] else None


def _path_x(foot: int, path: dict) -> list:
    """B8's inputs from a path sample."""
    return [float(foot) if k == "foot" else path[k] for k in PATH_FEATURES]


def _quadratic(X: np.ndarray) -> np.ndarray:
    """The features and all their products of two (no constant: the intercept is fitted apart)."""
    n = X.shape[1]
    pairs = [X[:, i] * X[:, j] for i in range(n) for j in range(i, n)]
    return np.column_stack([X] + pairs)
