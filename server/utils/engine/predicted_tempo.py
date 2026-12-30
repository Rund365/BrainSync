"""
Tempo from the steps and from the strike prediction, before the foot lands (Tom, meeting
2026-12-16: a "D" part next to today's "P", the average of the last steps).

One Kalman filter on the step time (Rund's design, his PDF of 2026-12-17: one state, predict
P += Q, a 3-sigma gate against missed or double steps, a reset to the median of 3 rejected steps in
a row, K = P / (P + R), and the left/right offset removed by a running average) takes:
  1. each FSR step (one foot's strike to the other's), when the strike comes (on_step);
  2. at each PCT % of the step (expected step = mean of the last 2 steps), the predicted next
     strike: the mean step over this step and the one before it,
         (predicted strike - the strike before the last one) / 2
     (one step per foot, so the left/right difference cancels), weighed by the predictor's own
     uncertainty, so the early readings count less (update);
  3. while the FSR is silent (a cable out), the IMU heel-strike steps instead (on_imu_strike).
The tempo is 60 / the filter's step time. The engine makes it the mode's target at each input: at
the strike in place of the receiver's average and the LGBM blend (main.py), and in between as soon
as the prediction is read (BPM_estimation.update_bpm).

Chosen on the 10.12 recordings with the live code replayed (utils/analysis/replay_live.py; bad
stretches left out, see DROP there). Our choices, made on these recordings:
  - R: the measured spread of each input (an FSR step around the walking pace: 24 ms; an IMU
    heel-strike step against the FSR step: 22 ms). Q: the measured change of the pace per step is
    2.6 ms, but with that the filter lags ~3 s on top of the engine's own smoothing; 45 ms (300x)
    is used, inside a flat range of 100-1000x.
  - PCT 40, 50, 65, 80. Several readings did better than one (75%: 20 of 26 pace changes sooner
    than today, 4 later; 50/65/80: 23 sooner, 1 later): each comes when the prediction has improved,
    weighed by its own uncertainty. 40 % is the earliest point where the prediction knows more than
    the rhythm (a pace change of >= 6 BPM shows in 43-48 % of the steps at 40-45 % of the step, against
    25-32 % at 5-30 %; 10.12 and 06.12); readings from 30-35 % reached a new pace later, 40/50/65/80
    as soon as 50/65/80. Reading at every sample (each reading replacing the last) made the steady
    tempo closer (1.69 against 1.77 BPM) but reached new paces 0.1-0.2 s later; moving the music at
    once to a reading 4-6 BPM away (35-60 %) was later and half the jumps were false or the wrong
    way. Even the FSR pair tempo with no smoothing takes 2.5-3 s to settle on a new pace (the walker
    changes over several steps), so the readings can save at most a few hundred ms.
  - The IMU heel-strike steps fed all the time did not help (as many or fewer pace changes
    sooner), so they only stand in for a silent FSR.
  - Result against today (receiver average + LGBM): the music reached a new pace sooner in 23 of 26
    pace changes (mean 0.43 s); 1.78 BPM from the walking pace at a steady pace (today 1.88); tempo
    error per step 3.76 BPM (today 4.28).
Off unless main.py is run with --tempo-at-pct.
"""
from statistics import mean, median

PCT = (40.0, 50.0, 65.0, 80.0)
STEP_OK_S = (0.30, 1.20)  # a step outside this is not walking: the filter restarts
FSR_SD_S = 0.024  # measured spread of an FSR step around the walking pace (10.12)
IMU_SD_S = 0.024  # an IMU heel-strike step differs from the FSR step by 22 ms (sd, 10.12): weighed like one
PACE_SD_S = 0.045  # allowed change of the pace per input (Q); see the module notes
GATE = 3.0  # a step further than this many sigma is a missed or double step
RESETS = 3  # this many rejected steps in a row: the pace really changed
ASYM_ALPHA = 0.1  # running average of the left/right difference (Rund's PDF)
FSR_SILENT_S = 2.5  # no FSR step for this long: the IMU heel-strike steps keep the tempo going
MIN_PRED_SD_S = 0.010  # a reading is never trusted more than this (s, per strike)


class StepKalman:
    """Rund's filter on the step time (seconds)."""
    def __init__(self, pace_sd=PACE_SD_S):
        self.q = pace_sd ** 2
        self.x = self.p = None
        self._rejected = []
        self._asym = {}  # source -> (step ending on foot 1 - step ending on foot 2), running average
        self._last = {}  # source -> foot -> its last step

    def _update(self, step: float, r: float):
        self.p += self.q
        if abs(step - self.x) > GATE * (self.p + r) ** 0.5:
            self._rejected.append(step)
            if len(self._rejected) >= RESETS:
                self.x, self.p, self._rejected = median(self._rejected), r, []
            return
        self._rejected = []
        k = self.p / (self.p + r)
        self.x += k * (step - self.x)
        self.p *= 1.0 - k

    def on_step(self, step: float, foot: int, source: str = "fsr", sd: float = FSR_SD_S) -> float | None:
        """A measured step ending on `foot`, from `source` (each has its own left/right offset) with
        noise sd (s). Returns the step time, or None (not walking)."""
        if not STEP_OK_S[0] < step < STEP_OK_S[1]:
            if source == "fsr":  # a stop: start again
                self.x, self._rejected, self._last, self._asym = None, [], {}, {}
            return None
        last = self._last.setdefault(source, {})
        other = next((s for f, s in last.items() if f != foot), None)
        asym = self._asym.get(source, 0.0)
        if other is not None:
            d = step - other if foot == 1 else other - step
            asym += ASYM_ALPHA * (d - asym)
            self._asym[source] = asym
        last[foot] = step
        step = step - asym / 2 if foot == 1 else step + asym / 2
        if self.x is None:
            if source != "fsr":
                return None  # the FSR starts the filter
            self.x, self.p = step, sd ** 2
        else:
            self._update(step, sd ** 2)
        return self.x

    def on_predicted(self, mean_step: float, sd: float) -> float | None:
        """The predicted mean step of this step and the one before it (already left/right balanced),
        with uncertainty sd (s)."""
        if self.x is None:
            return None
        self._update(mean_step, sd ** 2)
        return self.x


class PredictedTempo:
    def __init__(self, pct=PCT, log=None):
        """pct: the % of the step at which the prediction is read (one or several)."""
        self.pcts = tuple(sorted(pct)) if isinstance(pct, (tuple, list)) else (float(pct),)
        self.kalman = StepKalman()
        self.log = log  # SensorLogger or None: one "predicted_tempo" row per reading
        self._read_for = None  # (strike count, which %) already read
        self._last_fsr = None  # (sender time, foot) of the last FSR strike
        self._last_imu = None  # (sender time, foot) of the last IMU heel strike
        self._pending = None  # tempo from an IMU step, for the next update()
        self.readings = 0

    def on_step(self, sender_s: float, foot: int) -> float | None:
        """An FSR strike (sender clock): the tempo to use for this step, or None."""
        last, self._last_fsr = self._last_fsr, (sender_s, foot)
        if last is None or last[1] == foot:
            return None
        x = self.kalman.on_step(sender_s - last[0], foot)
        return None if x is None else 60.0 / x

    def on_imu_strike(self, foot: int, sender_s: float):
        """An IMU heel strike (StrikeTracker.on_imu_strike). Used only while the FSR is silent."""
        last, self._last_imu = self._last_imu, (sender_s, foot)
        if last is None or last[1] == foot:
            return
        if self._last_fsr is not None and sender_s - self._last_fsr[0] < FSR_SILENT_S:
            return
        x = self.kalman.on_step(sender_s - last[0], foot, "imu", IMU_SD_S)
        if x is not None:
            self._pending = 60.0 / x

    def update(self, now_pc: float, tracker, next_strike) -> float | None:
        """Call on every engine loop after the strike prediction was refreshed (BPM_estimation.update_bpm).
        next_strike: tracker.next_strike(now_pc), i.e. BPM_estimation.last_strike. Returns a new
        tempo (from a reading or an IMU step), else None."""
        pending, self._pending = self._pending, None
        predictor, clock = tracker.predictor, tracker.stream.clock
        if not clock.ready or predictor.last_strike is None or len(predictor.recent_steps) < 2:
            return pending
        last_pc = clock.to_pc(predictor.last_strike[1])
        expected = mean(list(predictor.recent_steps)[-2:])
        due = [i for i, p in enumerate(self.pcts) if now_pc >= last_pc + p / 100.0 * expected]
        if not due or self._read_for == (predictor.strike_count, due[-1]):
            return pending
        self._read_for = (predictor.strike_count, due[-1])  # one reading per % of each step
        if next_strike is None:
            return pending
        step = next_strike.pc_t - last_pc
        if not STEP_OK_S[0] < step < STEP_OK_S[1]:
            return pending
        pair = (step + predictor.recent_steps[-1]) / 2.0
        x = self.kalman.on_predicted(pair, max(next_strike.sigma_s, MIN_PRED_SD_S) / 2.0)
        if x is None:
            return pending
        bpm = 60.0 / x
        self.readings += 1
        if self.log:
            self.log.row("predicted_tempo", [f"{now_pc:.6f}", predictor.strike_count, f"{last_pc:.6f}",
                                             f"{next_strike.pc_t:.6f}", f"{bpm:.3f}"])
        return bpm

    def state(self) -> dict:
        return {"pct": list(self.pcts), "readings": self.readings}
