# When in the step can we predict the next strike, and what does it give the music?

For Tom, meeting 21.12. All numbers come from the 10.12 recordings replayed through the live code
(the code of 06.12 and the final code, on the same data). The FSR under the heel is the ground truth.

![accuracy vs N% of the step](accuracy_vs_step_pct.png)

## Answer

1. **How good the prediction is through the step (the graph).**
   - **Up to about 35% of the step:** the prediction is at the level of the rhythm of the last
     steps, about 61% within ±30 ms of the FSR. The foot has lifted, but its swing does not show
     yet how long the step will be.
   - **From about 40% on:** the IMU's foot path takes it higher.

   | | 40% of the step | 50% | 65% | 80% | 85% |
   |---|---|---|---|---|---|
   | Time before the strike | ~360 ms | ~300 ms | ~210 ms | ~120 ms | ~90 ms |
   | Final code | **70%** | **75%** | **78%** | **89%** | **91%** |
   | Code that ran live on 10.12 (Rund's saved model) | 57% | 51% | 63% | 85% | 87% |
   | Code of 06.12 | 58% | 57% | 67% | 81% | 83% |

2. **The chosen point: 40% of the step**, about 360 ms before the strike. It is the earliest
   point where the prediction knows more than the rhythm: a real pace change (≥ 6 BPM) shows in
   43-48% of the steps at 40-45% of the step, against 25-32% before 30%. The tempo reads the
   prediction at 40, 50, 65 and 80% of each step; the early readings count less, because the
   predictor's own uncertainty is larger there.
3. **What it gives the music (Tom's "D").**

   | | Code of 06.12 | Final code |
   |---|---|---|
   | Pace changes reached sooner / later than with the 06.12 code | — | **23 / 2** of 26 (1 the same; mean 0.43 s sooner) |
   | New pace reached (median) | 3.76 s | 3.52 s |
   | Tempo error per step | 4.28 BPM | **3.78 BPM** |
   | Music vs. the walking pace, steady walking | 1.88 BPM | **1.79 BPM** |
   | Strike predicted 80 ms ahead, within ±30 ms | 86% (93.3% as run live with Rund's saved model) | **95.6%** |
   | The same with nothing left out (all 5 sessions, incl. the faults) | 81% | **92.7%** |
   | Tempo of the step pair within ±2 BPM, read at 40% / 50% / 65% / 80% | 54 / 47 / 61 / 76% | **62 / 69 / 70 / 84%** |

   The step-pair row is what the tempo uses. A constant offset between the predictor's strike
   marks and the FSR cancels there, so it isn't flattered by learning from the FSR.

   **The music against the real pace (FSR), final code:** 1.8 BPM apart on average, within ±2 BPM
   at 67% of the steps (1.6 BPM / 70% at a steady pace, 1.9 BPM / 64% while changing pace; against
   the last 4 steps, what the GUI shows live: 1.2 BPM / 83%).

   The limit is the walker: even the FSR step tempo with no smoothing at all takes 2.5-3 s to
   settle on a new pace, because people change pace over several steps. Knowing every step
   perfectly one whole step early would save about 0.5 s of that.
4. **The beats themselves:** phase alignment is off in our runs, so beats are not placed on the
   steps. Only the tempo follows the walker.

## What the final code does

| Part | What it does | Where |
|---|---|---|
| Learns from the FSR | Each FSR strike tells the predictor when the strike was; a foot whose FSR is silent for 2.5 s falls back to its IMU heel strike | `strike_tracking.py` |
| Foot path, late (B8) | IMU path and pace → time left to the landing, the answer in the last 0.25 s | `strike_predictor.py` |
| Foot path, early (B8E) | The same, trained on 0.25-0.5 s before the landing, the answer from 0.45 s down to 0.25 s | `strike_predictor.py` |
| The pace as an input | How far into the step, the last step and the usual step, given to both foot-path models | `strike_predictor.py` |
| Retrained in the main loop | Every 5 strikes, about 65 ms for both models (the music is not delayed), no background thread (a background fit froze the engine on 06.12) | `strike_predictor.py` |
| Kept between sessions | The training rows are saved at every stop and loaded at the next start; a new PC starts from the 06.12 walks | `foot_path_rows.npz`, `foot_path_start.npz` |
| Tempo | Rund's Kalman filter on the step time, fed by the FSR steps and the prediction at 40/50/65/80%; the IMU heel-strike steps stand in when the FSR is silent | `predicted_tempo.py`; GUI "Tempo from prediction" |

**Who does what:** the IMU predicts when the next strike will come (the foot path and the gait
events). The FSR marks the strikes that already happened. With an FSR missing, the IMU marks them
too.

## How it was measured

- **The live code, replayed.** Each session's receiver lines are rebuilt from the recording and
  fed through the same objects as `main.py` (stream, tracker, predictor, tempo engine with its
  LGBM model), on a fake clock.
- **Code of 06.12** in the replay: learning from the IMU heel strike, no early foot-path model, no
  pace inputs, no saved rows, and the receiver's average + LGBM for the tempo.
- **Final code:** as the app runs it: it starts from the 06.12 walks' rows (as on a new PC) and
  carries the rows from session to session in recording order.
- **N% is known in advance:** moment = last strike + N% × the expected step, where the expected
  step is the median of the last 2 steps. The prediction in force at that moment is scored. A
  missing or stale prediction, or a moment that falls after the strike, is a miss.
- **Pace changes:** a change of 8 BPM or more in the walking pace (8 steps before vs. 8 after).
  The time until the music is within 3 BPM of the new pace and stays there for 1 s, compared
  change by change.

**Left out (hardware faults, from the 13.12 report and the data):**
- 22-28-02, 180-200 s: the radio dropout.
- 22-47-43 from 143 s: the cable that came out.
- All of 22-51-44: the IMU moved when the cable was reconnected, and it wasn't recalibrated.

That leaves 4 sessions and 1,536 strikes.

## What each part adds

![what each part adds](what_each_part_adds.png)

| Within ±30 ms | 30% of the step | 40% | 50% | 65% | 80% |
|---|---|---|---|---|---|
| Final code | 63% | 70% | 75% | 78% | 89% |
| Without the early foot path (B8E) | 61% | 66% | 69% | 75% | 89% |
| Without any foot path (gait events only) | 61% | 66% | 68% | 68% | 67% |
| Rhythm only | 64% | 64% | 64% | 64% | 63% |

- **The foot path is the IMU's main contribution:** +22 points at 80% of the step.
- **The early model adds 3-6 points at 40-65%.**
- **Early in the step (up to ~30%), nothing beats the rhythm.**

## Per session (final code)

| Session | Strikes | 80 ms ahead: 06.12 code → final | At 40% | At 50% | At 65% | At 80% |
|---|---|---|---|---|---|---|
| 22-15-03 | 322 | 90 → 97% | 64% | 67% | 77% | 88% |
| 22-28-02 | 533 | 80 → 95% | 73% | 81% | 79% | 90% |
| 22-47-43 (to 143 s) | 194 | 88 → 95% | 61% | 66% | 68% | 82% |
| 23-15-21 | 487 | 90 → 96% | 76% | 79% | 82% | 92% |

Every session improves.

## Choices made on these recordings, and the limits

- **Chosen by looking at the replay on these same recordings:** the reading points, the filter's
  speed (Q 45 ms, inside a flat range), the early model's window and take-over points, the pace
  inputs, and learning from the FSR. The pace inputs and the reading points were also checked on
  the five 06.12 walks, which played no part in choosing them; the gain held.
- **Tried and dropped:** reading the prediction at every sample (steadier tempo, not faster),
  moving the music at once to a reading (later, half the jumps false), the other foot's IMU, the
  foot's forward speed and its turning as inputs (no gain).
- **The weekend recordings are the real test.** They are new data, recorded with the final code.
- **The data is one walker and one hardware setup** (the IMU box on the front of the shoe).
- **17 of the 26 pace changes come from one session (22-28-02).**
- **The app was run on the Mac on these recordings** (`main.py` itself, in real time, with the
  recorded receiver lines and a recording MIDI port), but not yet on the hardware.

## The weekend

| What | In the GUI | Command |
|---|---|---|
| Final prediction + tempo from the prediction | Dynamic, Align beats Off, Tempo from prediction **On** | `python main.py --phase-align off --tempo-at-pct 40,50,65,80` |
| Final prediction, the old tempo | Dynamic, Align beats Off, Tempo from prediction **Off** | `python main.py --phase-align off` |

1. **Calibration walk first** (once per mounting).
   - **Check after the first session:** the log should show "Foot-path models: … rows from …" and
     "Tempo from the FSR steps…", and `predicted_tempo.csv` should have rows.
   - **Different walker (Tom, Eitan):** the models adapt within about a minute of walking; for a
     clean start, delete `server/foot_path_rows.npz`.
2. **Record the same route twice,** once with each setting, with slow-fast-slow stretches.
3. **Film it on a tripod.**
4. **Score both with one command:**

   ```
   python utils/analysis/replay_live.py <session folders> --report <folder>
   ```

## Files

- `accuracy_vs_step_pct.png / .csv`: the graph and its table, for all variants.
- `what_each_part_adds.png`: the final code without each part.
- `tempo.csv`: the code of 06.12 vs. final.
- `pace_changes.csv`: each pace change, 06.12 code vs. final.
- `per_session.csv`: the per-session numbers.
- `report.txt`: the full printout.

Made with `server/utils/analysis/replay_live.py <10.12 sessions> --report <this folder> --parts`.
