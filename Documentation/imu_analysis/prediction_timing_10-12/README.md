# When in the step can we predict the next strike, and what does it give the music?

For Tom, meeting 21.12. All numbers come from the 10.12 recordings replayed through the live code
(today's code and the final code, on the same data). The FSR under the heel is the ground truth.

![accuracy vs N% of the step](accuracy_vs_step_pct.png)

## Answer

1. **How good the prediction is through the step (the graph).**
   - **Up to about 35% of the step:** the prediction is at the level of the rhythm of the last
     steps, about 60% within ±30 ms of the FSR.
   - **From 35% on:** the IMU's foot path takes it higher.

   | | 50% of the step | 65% | 80% | 85% |
   |---|---|---|---|---|
   | Time before the strike | ~300 ms | ~210 ms | ~120 ms | ~90 ms |
   | Final code | **74%** | **76%** | **88%** | **90%** |
   | Today's code | 57% | 67% | 81% | 83% |

   Today's code has no guess at all for the first 20% of the step. The final code does.
2. **When we read it: at 50%, 65% and 80% of each step.** Each reading moves the tempo before the
   foot lands, and the early readings count less, because the predictor's own uncertainty is
   larger there.
3. **What it gives the music (Tom's "D").**

   | | Today's code | Final code |
   |---|---|---|
   | New pace reached (median) | 3.76 s | **3.10 s** |
   | Pace changes reached sooner / later than today | — | **22 / 1** of 26 (3 the same, mean 0.43 s sooner) |
   | Tempo error per step | 4.28 BPM | **3.76 BPM** |
   | Music vs. the walking pace, steady walking | 1.88 BPM | **1.78 BPM** |
   | Strike predicted 80 ms ahead, within ±30 ms | 86% | **93%** |
   | The same with nothing left out (all 5 sessions, incl. the faults) | 81% | **90%** |
   | Tempo of the step pair within ±2 BPM, read at 50% / 65% / 80% | 47 / 61 / 76% | **64 / 67 / 82%** |

   The step-pair row is what the tempo uses. A constant offset between the predictor's strike
   marks and the FSR cancels there, so it isn't flattered by learning from the FSR.

   At a steady pace the music is already close to the walking pace (1.8%). The gain is mostly
   in following changes.
4. **The beats themselves:** phase alignment is off in our runs, so beats are not placed on the
   steps. Only the tempo follows the walker.

## What the final code does

| Part | What it does | Where |
|---|---|---|
| Learns from the FSR | Each FSR strike tells the predictor when the strike was; a foot whose FSR is silent falls back to its IMU heel strike | `strike_tracking.py`, `LEARN_FROM = "FSR"` |
| Foot path, late (B8) | IMU path → time left to the landing, used in the last 0.25 s | `strike_predictor.py` |
| Foot path, early (B8E) | The same, trained on 0.25–0.5 s before the landing, used from 0.45 s down to 0.25 s | `strike_predictor.py` |
| Model kept between sessions | The foot-path training rows are saved at the end of a session and loaded at the start, so the foot path works from the first step | `foot_path_rows.npz` next to `imu_calibration.json` |
| Tempo | Rund's Kalman filter on the step time, fed by the FSR steps and the prediction at 50/65/80%; the IMU heel-strike steps stand in when the FSR is silent | `predicted_tempo.py`, `main.py --tempo-at-pct 50,65,80` |
| Removed | The Zank estimates (B6/B7) and their events: with the foot path in place they changed no prediction | |

**Who does what:** the IMU predicts when the next strike will come (the foot path and the gait
events). The FSR marks the strikes that already happened. With an FSR missing, the IMU marks them
too.

## How it was measured

- **The live code, replayed.** Each session's receiver lines are rebuilt from the recording and
  fed through the same objects as `main.py` (stream, tracker, predictor, tempo engine with its
  LGBM model), on a fake clock.
- **Today's code** in the replay = the predictor as committed on 6.12: learning from the IMU heel
  strike, no early foot-path model, no saved model, and the receiver's average + LGBM for the
  tempo.
- **Final code** = learning from the FSR, the foot-path model carried from session to session in
  recording order, and the tempo filter.
- **N% is known in advance:** moment = last strike + N% × the expected step, where the expected
  step is the median of the last 2 steps. The prediction in force at that moment is scored. A
  missing or stale prediction, or a moment that falls after the strike, is a miss.
- **Pace changes:** a change of 8 BPM or more in the walking pace (8 steps before vs. 8 after).
  The time until the music is within 3 BPM of the new pace and stays there for 1 s, compared
  change by change.

**Left out (hardware faults, from the 13.12 report and the data):**
- 22-28-02, 180–200 s: the radio dropout.
- 22-47-43 from 143 s: the cable that came out.
- All of 22-51-44: the IMU moved when the cable was reconnected, and it wasn't recalibrated.

That leaves 4 sessions and 1,536 strikes.

## What each part adds

![what each part adds](what_each_part_adds.png)

| Within ±30 ms | 30% of the step | 50% | 65% | 80% |
|---|---|---|---|---|
| Final code | 59% | 74% | 76% | 88% |
| Without the early foot path (B8E) | 61% | 69% | 74% | 88% |
| Without any foot path (gait events only) | 61% | 68% | 68% | 67% |
| Rhythm only | 64% | 64% | 64% | 63% |

- **The foot path is the IMU's main contribution:** +20 points at 80% of the step.
- **The early model adds 2–5 points at 50–65%.**
- **Early in the step (up to ~30%), nothing beats the rhythm.** The foot hasn't left the ground
  yet, so there is nothing to see.

## Per session (final code)

| Session | Strikes | 80 ms ahead: today → final | At 50% | At 65% | At 80% |
|---|---|---|---|---|---|
| 22-15-03 | 322 | 90 → 92% | 68% | 73% | 84% |
| 22-28-02 | 533 | 80 → 92% | 73% | 78% | 88% |
| 22-47-43 (to 143 s) | 194 | 88 → 95% | 68% | 65% | 84% |
| 23-15-21 | 487 | 90 → 95% | 81% | 80% | 92% |

Every session improves.

## Choices made on these recordings, and the limits

- **Chosen by looking at the replay on these same recordings:**
  - Reading at 50/65/80%. A single reading at 75% was tried first; three were better (22 vs. 20
    pace changes sooner, 1 vs. 4 later).
  - The filter's speed (Q 45 ms, inside a flat range).
  - The early model's window (0.25–0.5 s) and take-over points (0.45 s, and 0.25 s for B8).
  - Learning from the FSR.
  - Each was kept only if it helped across the whole curve and the tempo. There was no
    separate test set.
- **The weekend recordings are the real test.** They are new data, recorded with the final code.
- **The data is one walker, one day, and one hardware setup** (the IMU box on the front of the
  shoe).
- **17 of the 26 pace changes come from one session (22-28-02).**
- **The foot-path model is carried over in recording order.** The first session starts empty.
- **The live code path was replayed, not run on the hardware.** The replay wires the objects the
  way `main.py` does, but `main.py` itself has only been compiled and tested in parts. The
  weekend run is its first real start.
- **The GUI can't set `--tempo-at-pct` yet.** It starts `main.py` through its process manager
  without that option, so the tempo option needs the command line. The prediction improvements
  apply from the GUI too.

## The weekend

| What | Command |
|---|---|
| Final prediction, today's tempo | `python main.py` |
| Final prediction + tempo from the prediction | `python main.py --tempo-at-pct 50,65,80` |

1. **Calibration walk first.** The saved foot-path model (`server/foot_path_rows.npz`) is
   stamped with the calibration it was made with. After a new calibration walk it is ignored, and
   the model starts again.
   - **Different walker (Tom, Eitan):** do a calibration walk too, or delete the file, since the
     model learns one person's walk.
   - **Check after the first session:** the log should show "Tempo from the FSR steps…",
     `predicted_tempo.csv` should have rows, and `server/foot_path_rows.npz` should exist.
2. **Record the same route twice,** once with each command, with slow–fast–slow stretches.
3. **Film it on a tripod.**
4. **Score both with one command:**

   ```
   python utils/analysis/replay_live.py <session folders> --report <folder>
   ```

## Files

- `accuracy_vs_step_pct.png / .csv`: the graph and its table, for all variants.
- `what_each_part_adds.png`: the final code without each part.
- `tempo.csv`: today vs. final.
- `pace_changes.csv`: each pace change, today vs. final.
- `per_session.csv`: the per-session numbers.
- `report.txt`: the full printout.

Made with `server/utils/analysis/replay_live.py <10.12 sessions> --report <this folder> --parts`.
