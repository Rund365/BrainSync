# BrainSync 2.0

Music that follows a walker. A pressure sensor (FSR) under each heel and a motion sensor (IMU) on
each shoe tell the PC when the feet land; the PC plays a MIDI song whose tempo follows the walking
pace, and moves the tempo **during** each step, from a prediction of when the foot will land.

**Developed by:** Sleeman Nabwani, Rund Subih & Samir Zarka · **Supervised by:** Professor Eitan
Globerson · **Institution:** ICST - The Interdisciplinary Center for Smart Technologies, Technion ·
**Course:** IoT Project 236333

| | |
|---|---|
| How it works, every part with its sources | [`Documentation/HOW_IT_WORKS.md`](Documentation/HOW_IT_WORKS.md) |
| What to do, step by step (install, calibrate, record, analyse) | [`Documentation/MANUAL.md`](Documentation/MANUAL.md) |
| Latest results (10.12 recordings) | [`Documentation/results/prediction_timing_10-12/`](Documentation/results/prediction_timing_10-12/README.md) |

---

## 1. How it works in one minute

```
 shoe (sender ESP32)              receiver ESP32            PC (server/)
 FSR under each heel  ─┐  ESP-NOW                USB       gait events ─► prediction of the next landing
 IMU on each shoe     ─┴────────────► forwards ─────────►  FSR steps   ─► tempo filter ─► MIDI player
 100 Hz, time-stamped                 every line           (main.py)        (Kalman)       (the music)
```

- **The FSR** says "the heel is down now". It is exact but comes too late to act on.
- **The IMU** shows the foot in the air: when it lifts, how high it goes, how fast it comes down.
  From that the PC predicts when the foot will land, before it lands.
- **The music's tempo** follows the walking pace. It changes at every FSR step and also during the
  step, at 40, 50, 65 and 80 % of it, from the prediction.
- **Beat alignment is off**: the beat is not placed on the heel strike; only the tempo follows.

### One step, from one landing to the next

The step starts when the other foot lands (0 %) and ends when this foot lands (100 %). Times are
the median step on 10.12 (540 ms); everything scales with the pace.

| When | Into the step | The foot | The prediction | The tempo |
|---|---|---|---|---|
| 0 ms | 0 % | the other foot lands (FSR) | learns from that landing; the target is now this foot | the filter takes the real step |
| ~55 ms | 10 % | toe-off | rhythm and gait events (B0-B5) | |
| ~90 ms | 17 % | lifting | the early foot-path model (B8E) takes over | |
| ~190 ms | 35 % | top of the arc | | |
| ~215 ms | 40 % | coming over | | **first reading: the tempo starts moving** |
| ~270 ms | 50 % | | | second reading |
| ~290 ms | 54 % | | the late foot-path model (B8) takes over | |
| ~340 ms | 63 % | mid-swing | | |
| ~350 ms | 65 % | | | third reading |
| ~430 ms | 80 % | coming down | | last reading |
| 540 ms | 100 % | this foot lands (FSR) | learns; every 5 landings both models retrain | the filter takes the real step |

### The prediction (`server/utils/prediction_model/strike_predictor.py`)
- **Estimates of the next landing:**
  - B0, the rhythm: last landing + the usual step;
  - B1-B5, gait events of the swinging foot (toe-off, mid-swing, lift, top, fall) + the usual delay
    from that event to the landing (Sabatini et al. 2005 for the events);
  - B8E and B8, the foot's path: two LightGBM models read the swinging foot every 10 ms (height,
    vertical speed, top so far, time since the top, time to touchdown, angle, turning rate,
    acceleration) and the pace (how far into the step, the last steps), and say how long is left.
- **Combining:** far from the landing, the estimates are averaged, each weighted by its recent
  accuracy; from about 450 ms before the landing B8E gives the answer, from 250 ms B8.
- **Learning:** every FSR strike is the true landing time. The delays and step times update, and
  the swing just ended becomes training rows for B8 / B8E. The models keep the last 3000 rows
  (about 60 steps) and retrain every 5 landings, in the main loop (about 65 ms for both models, at most ~85 ms; the music plays in its own thread and its notes are not delayed).
- **Between sessions:** the rows are saved at every stop (`server/foot_path_rows.npz`) and loaded
  at the next start. A PC with none starts from the 06.12 walks (`server/foot_path_start.npz`).
- **A silent FSR** (cable out for 2.5 s): that foot learns from its IMU heel strike instead.

### The tempo (`server/utils/engine/predicted_tempo.py`, GUI "Tempo from prediction")
- One Kalman filter on the step time (Rund's design): every FSR step is a measurement, and so is
  the predicted step at 40, 50, 65 and 80 % of each step, weighted by how sure the prediction is.
- 40 % is the earliest point where the prediction knows more than the rhythm (before that the foot
  has lifted, but its swing does not show yet how long the step will be).
- With the switch off, the tempo is the receiver's average of the last steps, blended with the
  LightGBM tempo model of BrainSync 1.0.

### How the music's tempo goes up and down
From a step to the sound, in order:
1. **A new value for your pace** comes in: an FSR step, or a reading of the prediction at
   40 / 50 / 65 / 80 % of the step. The Kalman filter updates its step time
   (`predicted_tempo.py`); 60 / step time is the **target tempo**. A step that is far off (a
   missed or double step) is ignored, unless three in a row agree (then the pace really changed).
2. **The mode** (`Modes/dynamic_mode.py`) takes the target. If no step comes for longer than a step,
   the target is lowered to 60 / (time since the last step): when you stop, the music slows down.
3. **The music glides to the target, it never jumps** (`Modes/base_mode.py`, every pass of the main
   loop): each second it covers a share of the remaining gap:
   - **going up:** time constant 0.4 s (`smoothing_alpha_up` 0.1 × 25 per second), faster again when
     the target is more than 5 BPM above (up to 4×);
   - **going down:** time constant 0.8 s (`smoothing_alpha_down` 0.05 × 25), so slowing down takes
     about twice as long;
   - in the GUI: "Climbing" (up) and "Cascading" (down).
4. **The player** (`hardware/midi_player.py`) changes its beat clock to the new tempo without a jump
   and plays the song's notes on its beats, in its own thread.

Faster glides were tried on all the walks (0.1/0.1 up to 0.4/0.2): the music reacts sooner (halfway to
a new pace 2.2 → 1.2-1.9 s) but overshoots and follows single steps, so it ends further from your pace
in every case (steady, during changes, and as the GUI measures it). The defaults were kept.

## 2. Results (10.12 recordings, replayed through the live code)

| | Code of 06.12 | As run live on 10.12 (Rund's saved model) | Now |
|---|---|---|---|
| Landing predicted within ±30 ms, 80 ms before it | 86 % | 93.3 % | **95.6 %** |
| The same, with no stretch left out | 81 % | 90.9 % | 92.7 % |
| Within ±30 ms at 40 / 50 / 65 / 80 % of the step | 58 / 57 / 67 / 81 % | 57 / 51 / 63 / 85 % | **70 / 75 / 78 / 89 %** |
| Step tempo within ±2 BPM, read at 40 / 50 / 65 / 80 % | 54 / 47 / 61 / 76 % | | 62 / 69 / 70 / 84 % |
| Music vs your pace, all walking steps (average gap) | 1.88 BPM | 1.88 BPM | 1.79 BPM |
| New pace reached after a change | 3.76 s | 3.76 s | 3.52 s (sooner in 23 of 26 changes) |

**The music against your real pace, 10.12, now** (about 1,500 steps; your pace from the FSR):

| | Average gap | Steps within ±2 BPM |
|---|---|---|
| All walking steps (pace = median of the 8 steps around each step) | 1.8 BPM | 67 % |
| Walking at a steady pace | 1.6 BPM | 70 % |
| While changing pace | 1.9 BPM | 64 % |
| Against your last 4 steps (what the GUI shows live) | 1.2 BPM | 83 % |

The average gap is how far apart the two tempos are, averaged over the steps; "within ±2 BPM"
counts the steps where they were at most 2 BPM apart.

After a pace change the music is halfway to the new pace in 2.1 s and settled (within 3 BPM for
1 s) in 3.5 s; your own steps get there in 1.7 s and 2.7 s.

4 sessions, 1536 strikes; stretches with hardware faults left out. The middle column is the code that
ran on 10.12 (Rund's saved foot-path model, no learning during the session, the old tempo).

**Tempo accuracy, live.** At every FSR step the app compares the music's tempo with your real pace
(the cadence of your last 4 FSR steps): the GUI shows it after each step (music vs your pace, the
average difference, the share within ±2 BPM), and it is saved in `meta.json` (`tempo_score`).
Run on the Mac on the 10.12 recording 22-15-03 (the real `main.py`, in real time, tempo from the
prediction on): the music was 1.1 BPM from the real pace on average and within ±2 BPM at 87 % of
318 steps; the landing was predicted within ±30 ms 80 ms ahead at 97 % of the steps. (The table's
"music vs walking pace" uses a centred pace of 8 steps, a stricter reference, so it reads higher.) Tom's curve (accuracy against
the point in the step), the parts, and how it was measured:
[`Documentation/results/prediction_timing_10-12/`](Documentation/results/prediction_timing_10-12/README.md).

The limit is the walker: even a tempo taken straight from the steps with no smoothing needs
2.5-3 s to settle on a new pace, because people change pace over several steps.

### Where each number is computed

| Number | Live (in the app) | From recordings |
|---|---|---|
| Prediction within ±30 ms, 80 ms before the landing | `engine/prediction_score.py` (GUI, `meta.json`: `strike_tracking.prediction_score`) | `analysis/replay_live.py`, `analysis/prediction_accuracy_plot.py` |
| Prediction at N % of the step (Tom's curve) | | `analysis/replay_live.py` with `analysis/prediction_timing.py` |
| Music vs your pace (last 4 FSR steps) | `engine/tempo_score.py` (GUI, `meta.json`: `tempo_score`, end of `session_log.txt`) | `analysis/step_accuracy_plot.py` |
| Music vs your pace (8 steps around), pace changes | | `analysis/replay_live.py` |

## 3. Set up a PC (Windows)

1. **Code:** `git clone https://github.com/Rund365/BrainSync.git`, then `git switch diar_improvments`
   (or the branch in use).
2. **Python:** run `setup\Windows\dev\setup_env.bat` once. It finds or installs Python 3.10-3.12,
   creates `.venv`, installs `requirements.txt` and checks the result. Linux/Mac:
   `setup/Linux_Mac/dev/setup_env.sh`.
3. **Start the app:** `setup\Windows\dev\start_app.bat`.

### Firmware (once per board, Arduino IDE 2)
1. In the Arduino IDE: File → Preferences → *Additional boards manager URLs*:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`; then Boards Manager →
   install **esp32 by Espressif Systems**. Board: **ESP32 Dev Module**. No other libraries.
2. USB driver if Windows does not show a COM port: CP210x (Silicon Labs) or CH340 (WCH).
3. Upload (→ button; hold BOOT if it hangs on `Connecting...`):

| Sketch | Board |
|---|---|
| `ESP32/step_detection_sketch` | the shoe board (FSRs, IMUs, buttons) |
| `ESP32/step_receiver_sketch` | the board on the PC's USB |
| `ESP32/step_usb_sketch` | instead of both: the shoe board straight on USB, no receiver |
| `ESP32/Get_MAC_Address`, `Unit Tests/hardware_pin_check` | checks |

The two sketches pair by MAC address: `receiverMac` in the sender sketch, `senderMac` in the
receiver sketch (now Tom's boards: sender `f4:65:0b:55:bf:08`, receiver `0c:dc:7e:62:0c:c8`).
Read a board's MAC with `Get_MAC_Address` (Serial Monitor, 115200).

Wiring the sender sketch expects: FSR right GPIO 33, left GPIO 32; both BNO055 on SDA 21 / SCL 22,
right at 0x28 (ADR to GND), left at 0x29 (ADR to 3.3 V); buttons on GPIO 25 / 26. Diagram:
`Documentation/hardware/connection diagram/`.

### Once per mounting
1. **CALIBRATE WEIGHT**, standing on both feet (FSR thresholds).
2. **CALIBRATE IMUs** and walk: stand 5 s, about 20 steps straight, stand 5 s
   (`server/imu_calibration.json`). Again whenever an IMU is moved.

## 4. Run a session

In the GUI: pick the COM port (chosen automatically), the mode, then **Start**. Every session
starts with 5 s of standing still.

| Setting | For the tempo experiments |
|---|---|
| Mode | **Dynamic** (or Hybrid) |
| Align beats | **Off** |
| Tempo from prediction | **On** (Off once, to compare with the old tempo) |

The other modes: **Manual** (fixed tempo), **Random** (a new target tempo every few steps or
seconds), **Hybrid** (follows the walker, holds the tempo while the pace is steady). The music does
not react to the steps in Manual and Random.

The GUI shows the tempo and, after every step, whether the prediction was within ±30 ms.

Command line (from `server/`, with the venv):
```
python main.py --serial-port COM5 --phase-align off --tempo-at-pct 40,50,65,80
python main.py --serial-port COM5 --phase-align off                      # old tempo, to compare
python main.py --manual --bpm 110 --phase-align off --serial-port COM5   # fixed tempo
```
`python main.py --help` lists every option (`--simulate` runs a simulated walker, no hardware).

Sessions are saved in `server/logs/<name>/session_<date>_<time>/`: `imu_data.csv`, `strikes.csv`,
`gait_events.csv`, `predictions.csv`, `predicted_tempo.csv`, `beats.csv`, `session_data.csv`,
`meta.json` (settings, calibration, live score) and `session_log.txt`.

## 5. After the sessions (from `server/`)

| Question | Command |
|---|---|
| Tom's curve and the tempo, old code vs new, on recordings | `python utils/analysis/replay_live.py logs/<name>/session_* --report <folder>` |
| The prediction step by step, one session | `python utils/analysis/prediction_accuracy_plot.py logs/<name>/session_<...>` |
| The tempo step by step, one session | `python utils/analysis/step_accuracy_plot.py logs/<name>/session_<...>` |
| Full report of one session | `python utils/analysis/session_report.py logs/<name>/session_<...>` |
| IMU events against the FSR | `python utils/analysis/replay_events.py logs/<name>/session_* --vs-fsr` |
| Has an IMU moved since the calibration? | `python utils/analysis/calibrate_imus.py logs/<name>/session_<...> --check` |
| Rebuild the foot-path start file | `python utils/analysis/train_foot_path.py <walks, oldest first>` |
| Tests | `python -m unittest tests.test_imu_pipeline` |

`replay_live.py` runs recordings through the current code on a fake clock, exactly as the app runs
them, so a change can be judged on old recordings without walking again.

## 6. Where each part is computed

| What | File (under `server/`) |
|---|---|
| Read the serial lines, the sender clock → PC clock | `utils/hardware/sensor_stream.py` |
| Which way each IMU sits (calibration walk), the gyro zero point | `utils/gait/calibration.py`, `utils/analysis/calibrate_imus.py` |
| Gait events (heel-off, toe-off, mid-swing, heel strike, lift, top, fall) and the foot's path | `utils/gait/events.py` |
| FSR and IMU strikes to the predictor, the live prediction score | `utils/engine/strike_tracking.py`, `utils/engine/prediction_score.py` |
| The prediction of the next landing (B0-B5, B8E, B8, learning) | `utils/prediction_model/strike_predictor.py` |
| The tempo from the steps and the prediction (Kalman filter) | `utils/engine/predicted_tempo.py` |
| The target tempo, the glide up and down, the modes | `utils/engine/BPM_estimation.py`, `utils/Modes/` |
| The music (beat clock, notes) | `utils/hardware/midi_player.py` |
| The music against your real pace | `utils/engine/tempo_score.py` |
| The session: wiring all of the above, logging, the rows file | `main.py`, `utils/session/` |
| The GUI and its link to the engine | `gui_app.py`, `utils/engine/process_manager.py` |

## 7. Repository

```
ESP32/                       firmware: sender, receiver, USB-only sender, MAC reader
server/
  main.py                    the engine: one session (the GUI starts it as a subprocess)
  gui_app.py                 the GUI
  foot_path_start.npz        foot-path rows of the 06.12 walks (a new PC starts from these)
  utils/
    hardware/                serial link, line parsing, the MIDI player
    gait/                    IMU calibration, gait events (Sabatini), the foot's path
    prediction_model/        strike_predictor.py (landing prediction); LGBM tempo model (1.0)
    engine/                  strike tracking, tempo filter, tempo engine, live score, GUI link
    Modes/                   Dynamic, Hybrid, Manual, Random
    session/                 logging and plots
    simulation/              simulated walker and receiver (no hardware)
    analysis/                replays, reports, calibration, plots
  tests/                     unit tests
  logs/                      recorded sessions
Documentation/
  HOW_IT_WORKS.md            the design, part by part, with sources
  MANUAL.md                  what to do
  results/                   results for the supervisors
  research/                  plans, work logs, paper summaries, papers
  hardware/                  wiring diagram, FSR datasheet
setup/                       install and start scripts, PyInstaller build
Unit Tests/                  hardware test sketches
midi_files/                  songs
```

## 8. Main references
- Sabatini et al., *IEEE Trans. Biomed. Eng.* 52(3), 2005: gait events from a foot gyro.
- Kuderle et al., gaitmap, *IEEE OJEMB* 2024: IMU axes from a calibration walk.
- Ke et al., LightGBM, *NeurIPS* 2017: the foot-path models.
- Moens et al., D-Jogger, *PLoS ONE* 2014: tempo from steps (baseline).
- Zank, Nescher, Kunz, *VRST* 2013: step-sound prediction from a shoe IMU (tried, removed).

Full list with what each is used for: `Documentation/HOW_IT_WORKS.md`, References.
