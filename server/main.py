"""
Brain-Music Sync - Main Engine

This module orchestrates the real-time BPM synchronization loop:
1. Connects to ESP32 sensor via serial
2. Reads step data and calculates walking tempo
3. Adjusts MIDI playback speed to match user's pace
4. Logs session data for analysis

Usage:
    python main.py [midi_path] [--manual] [--bpm N] [--serial-port COMX]
"""
import sys
import json
import time
import argparse
import threading
from pathlib import Path
from utils.hardware.midi_player import MidiBeatSync, NullOutput
from utils.hardware.sensor_stream import SensorStream, SerialReader, ImuMsg, StepMsg, LiftMsg, StatusMsg, OtherMsg
from utils.engine.strike_tracking import StrikeTracker
from utils.gait.calibration import CALIBRATION_FILE, load_calibration, mounting_from, up_from
PATH_ROWS_FILE = CALIBRATION_FILE.with_name("foot_path_rows.npz")  # the foot-path models' training rows, kept between sessions
PATH_START_FILE = CALIBRATION_FILE.with_name("foot_path_start.npz")  # rows of the 06.12 walks, for a PC with none yet (train_foot_path.py)
from utils.engine.beat_log import BeatLog, OUTPUT_LATENCY_S
from utils.engine.sensor_health import SensorHealth
from utils.engine.predicted_tempo import PredictedTempo
from utils.session.logger import Logger
from utils.session.sensor_logger import SensorLogger
from utils.engine.BPM_estimation import BPM_estimation
from utils.hardware.comms import (session_handshake, handle_engine_command, handle_step, send_calibration_command,
                                  send_session_command, open_receiver)
from utils.prediction_model.LGBM_predictor import LGBMPredictor
from utils.simulation.walker import Walker, parse_scenario
from utils.simulation.simulated_receiver import SimulatedReceiver
from utils.session.plotter import generate_post_session_plot
from utils.paths import get_sim_logs_dir
# from utils.safety import safe_execute

PACE_STEPS = 4  # OURS: the music starts at the mean pace of the last 4 steps (the pace right now)
CAL_WEIGHT_WALK = 30000  # CAL_WEIGHT argument: the sender sets its FSR levels from the first steps (as in the sender firmware)
STOP_BPM = 40.0  # a step more than 1.5 s after the one before is a stop: the step count starts again (OURS)


class MusicStart:
    """Dynamic and hybrid mode: the music waits for the first steps, then starts at the walker's
    pace. The sender sets its FSR levels from the same first steps (CAL_WEIGHT_WALK)."""

    def __init__(self, bpm_estimation, logger, notify, steps: int):
        self.engine, self.logger, self.notify, self.steps = bpm_estimation, logger, notify, steps
        self.instant = []  # step-to-step BPM since walking started

    def on_step(self, instant_bpm: float):
        if self.engine.player.playing or self.steps <= 0:
            return
        if instant_bpm < STOP_BPM:  # first step, or after a stop
            self.instant = []
        else:
            self.instant.append(instant_bpm)
        count = len(self.instant) + 1
        if count < self.steps or len(self.instant) < PACE_STEPS:
            self.notify(f"Walk: step {count}/{self.steps}, the music starts at your pace")
            return
        bpm = sum(self.instant[-PACE_STEPS:]) / PACE_STEPS
        self.engine.start_music(bpm)
        self.logger.log(f"Music started after {count} steps at {bpm:.1f} BPM (the last {PACE_STEPS} steps)")
        self.notify("Music started! Continue walking.")


#parse the arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Brain-music demo player")
    # TWEAK: Change the default MIDI file here if you want a different song by default.
    parser.add_argument(
        "midi_path",
        nargs="?",
        # next to server/, whatever folder the command is run from
        default=str(Path(__file__).resolve().parent.parent / "midi_files" / "Technion_March1.mid"),
        help="Path to the MIDI file to play",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Enable manual tempo mode (music tempo will not change based on steps)",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        help="Set a fixed BPM for manual mode (optional, defaults to song BPM)",
    )
    parser.add_argument(
        "--smoothing",
        type=int,
        default=3,
        help="Set the smoothing window size (number of steps to average)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Set the BPM update stride (update BPM every N steps)",
    )
    parser.add_argument(
        "--session-name",
        type=str,
        default=None,
        help="Custom name for the session log directory",
    )
    parser.add_argument(
        "--serial-port",
        type=str,
        default="COM3",
        help="Serial port for the ESP32 (default: COM3)",
    )
    parser.add_argument(
        "--alpha-up",
        type=float,
        default=None,
        help="Optional attack smoothing alpha override",
    )
    parser.add_argument(
        "--alpha-down",
        type=float,
        default=None,
        help="Optional decay smoothing alpha override",
    )
    parser.add_argument(
        "--disable-prediction-model",
        "--disable-prediction",
        dest="disable_prediction",
        action="store_true",
        help="Disable prediction model for this run",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to prediction model (.joblib). If not specified, uses default base model.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable hybrid mode (starts dynamic, locks if steady)",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Enable Random Drift Mode",
    )
    parser.add_argument(
        "--random-span",
        type=float,
        default=0.20,
        help="Difficulty span for Random Mode (0.0-0.5)",
    )
    parser.add_argument(
        "--random-gamified",
        type=int,
        default=0,
        help="Enable gamified (time-based) random mode (1=True, 0=False)",
    )
    parser.add_argument(
        "--random-simple-threshold",
        type=float,
        default=5.0,
        help="BPM spread to match in simple mode",
    )
    parser.add_argument(
        "--random-simple-steps",
        type=int,
        default=20,
        help="Consecutive steps to match in simple mode",
    )
    parser.add_argument(
        "--random-simple-timeout",
        type=float,
        default=30.0,
        help="Timeout (seconds) to fallback in simple mode",
    )
    parser.add_argument(
        "--hybrid-lock-steps",
        type=int,
        default=5,
        help="Steps needed to lock in hybrid mode",
    )
    parser.add_argument(
        "--hybrid-unlock-time",
        type=float,
        default=1.5,
        help="Seconds of deviation to unlock in hybrid mode",
    )
    parser.add_argument(
        "--hybrid-stability-threshold",
        type=float,
        default=3.0,
        help="BPM spread to consider stable in hybrid mode",
    )
    parser.add_argument(
        "--hybrid-unlock-threshold",
        type=float,
        default=15.0,
        help="BPM deviation to trigger unlock in hybrid mode",
    )
    parser.add_argument(
        "--calibrate-weight",
        type=int,
        default=None,
        help="Run weight calibration only (provide margin), then exit",
    )
    parser.add_argument(
        "--start-steps",
        type=int,
        default=10,
        help="Dynamic and hybrid mode: the music starts after this many steps, at the pace of the last "
             f"{PACE_STEPS} (default: 10; the sender sets its FSR levels from the same steps); 0 = right away",
    )
    parser.add_argument(
        "--simulate",
        type=str,
        default=None,
        metavar="SCENARIO",
        help="Run without hardware: a simulated walker replaces the ESP32s. "
             "Preset (steady, speedup, stop_start, mixed) or 'cadence:seconds,...', e.g. '110:20,130:15,0:5'",
    )
    parser.add_argument(
        "--sim-seed",
        type=int,
        default=None,
        help="Random seed for --simulate, to repeat the exact same walk",
    )
    parser.add_argument(
        "--sim-sharp",
        action="store_true",
        help="Stress-test walker for --simulate: instant stops and starts, no natural drift",
    )
    parser.add_argument(
        "--sim-protocol",
        type=int,
        choices=(1, 2),
        default=2,
        help="Serial protocol of the simulated receiver: 1 = today's step lines only, "
             "2 = planned IMU firmware (STEP, IMU, LIFT, STATUS, RXSTAT). Default: 2",
    )
    parser.add_argument(
        "--tempo-at-pct",
        default=None,
        help="Set the tempo from the FSR steps and the strike prediction, read at these %% of each step "
             "(e.g. 40,50,65,80) before the foot lands, combined by a Kalman filter (engine/predicted_tempo.py, "
             "chosen on the 10.12 recordings). Default: off, the receiver's average and the LGBM blend as before",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=None,
        help="Serial baud rate (default: found automatically, 921600 for the IMU firmware, 115200 before it)",
    )
    parser.add_argument(
        "--calibration-walk",
        action="store_true",
        help="Record an IMU calibration walk (stand still 5 s, walk straight ahead about 20 steps, stand "
             "still 5 s): fixed tempo. Then run utils/analysis/calibrate_imus.py on the session",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not open a MIDI port (silent run, e.g. for simulations)",
    )
    return parser.parse_args()

def start_stdin_listener(command_queue):
    """
    Reads from stdin in a separate thread and puts lines into the command queue.
    Needed for SubprocessManager communication.
    """
    import threading
    import sys
    
    def _listen():
        for line in sys.stdin:
            command_queue.put(line.strip())
    
    t = threading.Thread(target=_listen, daemon=True)
    t.start()

def _process_line(line_str, arrival, stream, tracker, music_start, sensor_logger, bpm_estimation, logger, player,
                  health=None):
    """Route one receiver line: steps to the BPM engine and the strike predictor, IMU to the feet."""
    # TWEAK: Check for BUTTON messages first (BTN,<delta>)
    if line_str.startswith("BTN,"):
        parts = line_str.split(",")
        try:
            delta = float(parts[1])
        except (IndexError, ValueError):
            return
        logger.log(f"HARDWARE: Button Delta Received: {delta}")
        bpm_estimation.register_button_delta(delta)
        return

    msg = stream.feed(line_str, arrival)
    if health and msg is not None:
        health.on_message(msg, arrival)
    if isinstance(msg, ImuMsg):
        tracker.on_imu(msg)
        sensor_logger.row("imu_data", [msg.t_us, f"{arrival:.6f}", msg.seq, int(msg.valid_left),
                                       int(msg.valid_right), *msg.left.tolist(), *msg.right.tolist(),
                                       "" if msg.fsr_left is None else msg.fsr_left,
                                       "" if msg.fsr_right is None else msg.fsr_right])
        return
    if isinstance(msg, LiftMsg):
        sensor_logger.row("gait_events", [f"{msg.sender_s:.4f}", "", msg.foot, "LIFT", ""])
        return
    if isinstance(msg, OtherMsg) and msg.kind in ("ACK", "ERR"):
        _on_receiver_answer(msg, line_str, bpm_estimation, logger)
        return
    is_step = isinstance(msg, StepMsg) or (isinstance(msg, OtherMsg) and msg.kind == "LEGACY_STEP")
    if not is_step:
        return

    try:
        bpm, instant_bpm, _, _ = handle_step(line_str.encode("utf-8"), player.walkingBPM)
    except ValueError:
        return

    # Log using wall-clock processing time to keep CSV strictly monotonic.
    event_epoch = time.time()
    if health:
        health.on_step(arrival)

    use_model = True
    if isinstance(msg, StepMsg):
        if player.playing:
            bpm_estimation.tempo_score.on_step(msg.sender_s, player.walkingBPM)  # the music when the foot landed
        number, contact_pc = tracker.on_step(msg)
        if bpm_estimation.predicted_tempo is not None:  # --tempo-at-pct: the step goes through the filter
            filtered = bpm_estimation.predicted_tempo.on_step(msg.sender_s, msg.foot)
            if filtered is not None:
                bpm, use_model = filtered, False
        sensor_logger.row("strikes", [msg.t_us, f"{arrival:.6f}", msg.seq, msg.foot, msg.interval_ms, msg.fsr_value,
                                      msg.instant_bpm, msg.avg_bpm, number,
                                      "" if contact_pc is None else f"{contact_pc:.6f}"])

    # register the step and log the data
    bpm_estimation.register_step(bpm, instant_bpm, use_model=use_model)
    music_start.on_step(instant_bpm)
    logger.log_data(event_epoch, player.walkingBPM if player.playing else 0, bpm, step_event=True,
                    instant_bpm=instant_bpm)
    logger.log(f"Processed: BPM={bpm:.2f}")
    if isinstance(msg, StepMsg):
        _send_score(tracker, bpm_estimation.tempo_score, logger, event_epoch)


def _send_score(tracker, tempo_score, logger, event_epoch):
    """The live scores after this FSR step, for the GUI's accuracy panel: the prediction
    (prediction_score.py) and the music's tempo against the real pace (tempo_score.py).
    SCORE_PACKET:{json}, read by process_manager.py like DATA_PACKET."""
    last = tracker.score.last
    if last is None:
        return
    s = tracker.score.summary()
    packet = {"t": logger._elapsed_str(event_epoch), "foot": last["foot"], "strike_s": round(last["strike_s"], 4),
              "err": last["error_ms"], "hit": last["hit"], "both": s["both"]["percent"],
              "right": s["right"]["percent"], "left": s["left"]["percent"], "recent": s["recent_percent"],
              "lead_ms": s["lead_ms"], "tol_ms": s["tolerance_ms"]}
    if tempo_score.last is not None:
        ts = tempo_score.summary()
        packet.update({"music": tempo_score.last["music"], "pace": tempo_score.last["pace"],
                       "tempo_err": tempo_score.last["error_bpm"], "tempo_mean_abs": ts["mean_abs_bpm"],
                       "tempo_within": ts["within_band_percent"], "tempo_recent": ts["recent_mean_abs_bpm"],
                       "tempo_band": ts["band_bpm"]})
    print(f"SCORE_PACKET:{json.dumps(packet)}")
    sys.stdout.flush()


def _on_receiver_answer(msg, line_str, bpm_estimation, logger):
    """Answers to commands sent during the session; window and stride apply once the receiver took them."""
    logger.log(f"RECEIVER: {line_str}")
    if msg.kind != "ACK" or len(msg.fields) != 2 or msg.fields[0] not in ("WINDOW", "STRIDE"):
        return
    try:
        value = int(msg.fields[1])
    except ValueError:
        return
    if msg.fields[0] == "WINDOW":
        bpm_estimation.set_smoothing_window(value)
    else:
        bpm_estimation.set_stride(value)


def _notify(status_callback, message):
    """Send notification to GUI and log."""
    status_callback(message)
    print(f"NOTIFICATION:{message}")
    sys.stdout.flush()

def main(args, status_callback=print, stop_event=None, session_dir_callback=None, command_queue=None):
    midi_path = args.midi_path
    calibration_walk = getattr(args, "calibration_walk", False)
    if calibration_walk:  # the walk only has to be recorded: fixed tempo, no beat alignment
        args.manual, args.hybrid, args.random = True, False, False  # music right away: the standing start is recorded
    smoothing_window = getattr(args, 'smoothing', 3)
    stride = getattr(args, 'stride', 1)
    
    if args.manual:
        run_type = "manual"
    elif getattr(args, "hybrid", False):
        run_type = "hybrid"
    elif getattr(args, "random", False):
        run_type = "random"
    else:
        run_type = "dynamic"

    # Calibration-only flow: open serial, send CAL_WEIGHT, and exit.
    if getattr(args, "calibrate_weight", None) is not None:
        if getattr(args, "simulate", None):
            status_callback("Calibration completed (simulated).")
            return None, None, None
        margin = int(args.calibrate_weight)
        class _Logger:
            def log(self_inner, msg): status_callback(msg)
        try:
            with open_receiver(args.serial_port, _Logger(), getattr(args, "baud", None), timeout=1.0) as ser:
                ok = send_calibration_command(ser, _Logger(), margin=margin, retries=3)
                status_callback("Calibration completed." if ok else "Calibration failed.")
        except Exception as e:
            status_callback(f"Calibration error: {e}")
        return None, None, None

    # 1. Initialize Logger 
    logger = Logger(
        gui_callback=status_callback,
        session_name=getattr(args, 'session_name', None),
        smoothing_window=smoothing_window,
        stride=stride,
        run_type=run_type,
        logs_dir=get_sim_logs_dir() if getattr(args, "simulate", None) else None,
        calibration=getattr(args, "calibration_walk", False),
    )
    
    # OUTPUT SESSION DIR FOR GUI PARSING
    # The GUI listens for "SESSION_DIR:..." to know where to save the plot.
    print(f"SESSION_DIR:{logger.path}")
    sys.stdout.flush() # Ensure it sends immediately
    


    if session_dir_callback:
        session_dir_callback(logger.path)
        
    # 2. Initialize the midi player  
    logger.log("DEBUG: Attempting to initialize MidiBeatSync...")
    
    try:
        player = MidiBeatSync(midi_path, outport=NullOutput() if getattr(args, "no_audio", False) else None)
        
        logger.log("DEBUG: MidiBeatSync initialized successfully.")
    except Exception as e:
        logger.log(f"CRITICAL ERROR: Failed to initialize MIDI Player: {e}")
        print(f"CRITICAL ERROR: {e}")
        sys.stdout.flush()
        return None, logger, None
    
    # 3. Log Mode
    if args.manual:
        logger.log("Starting in MANUAL MODE.")
        if args.bpm:
            logger.log(f"Setting fixed BPM to {args.bpm}")
            player.set_BPM(args.bpm)
        else:
            logger.log(f"Using default song BPM: {player.songBPM}")
    elif getattr(args, "random", False):
        logger.log("Starting in RANDOM DRIFT MODE.")
    else:
        logger.log("Starting in DYNAMIC MODE")
    logger.log(f"Run type: {run_type}")
    
    # 4. Initialize prediction model (currently LightGBM predictor)
    if args.disable_prediction:
        prediction_model = None
        logger.log("Prediction model disabled")
    else:
        model_path = args.model_path if hasattr(args, 'model_path') else None
        prediction_model = LGBMPredictor(model_path=model_path, run_type=run_type)
        model_name = Path(model_path).name if model_path else "default base model"
        logger.log(f"Prediction model enabled: {model_name}")
    
    # 5. Initialize BPM Estimation
    bpm_estimation = BPM_estimation(
        player,
        logger,
        initial_mode=run_type,
        manual_bpm=args.bpm,
        prediction_model=prediction_model,
        random_span=args.random_span,
        random_gamified=(args.random_gamified == 1),
        hybrid_lock_steps=args.hybrid_lock_steps,
        hybrid_unlock_time=args.hybrid_unlock_time,
        hybrid_stability_threshold=args.hybrid_stability_threshold,
        hybrid_unlock_threshold=args.hybrid_unlock_threshold,
        random_simple_threshold=args.random_simple_threshold,
        random_simple_steps=args.random_simple_steps,
        random_simple_timeout=args.random_simple_timeout,
        smoothing_window=smoothing_window,
        stride=stride,
    )
    if args.alpha_up is not None:
        bpm_estimation.set_smoothing_alpha_up(args.alpha_up)
    if args.alpha_down is not None:
        bpm_estimation.set_smoothing_alpha_down(args.alpha_down)
    logger.log("Session started")
    
    # 6. Open Serial Port (or the simulated receiver)
    ser = None
    if getattr(args, "simulate", None):
        try:
            walker = Walker(parse_scenario(args.simulate), realistic=not args.sim_sharp, seed=args.sim_seed)
        except ValueError as e:
            logger.log(f"Invalid simulation scenario: {e}")
            return player, logger, bpm_estimation
        ser = SimulatedReceiver(walker, protocol=args.sim_protocol, seed=args.sim_seed)
        ser.timeout = 0.2
        logger.log(f"SIMULATION: scenario '{args.simulate}', {walker.duration:.0f} s, "
                   f"{len(walker.steps)} steps (seed {args.sim_seed}, protocol {args.sim_protocol})")
    else:
        port = args.serial_port
        logger.log(f"DEBUG: Attempting to open serial port {port}...")
        try:
            ser = open_receiver(port, logger, getattr(args, "baud", None))
        except Exception as e:
            logger.log(f"Failed to open serial port {port}: {e}")
            return player, logger, bpm_estimation

    protocol = session_handshake(ser, logger, smoothing_window=smoothing_window, stride=stride)
    if not protocol:
        logger.log("Handshake failed; aborting session")
        return player, logger, bpm_estimation

    # runtime serial reads should be non-blocking to avoid slowing playback
    ser.timeout = 0
    
    # FSR levels: the sender sets them from the first 5 steps of each foot (the levels from the
    # Calibrate weight button, or the last session, are replaced)
    if not getattr(args, "simulate", None):
        send_session_command(ser, logger, f"CAL_WEIGHT,{CAL_WEIGHT_WALK}")
    start_steps = args.start_steps if run_type in ("dynamic", "hybrid") and not calibration_walk else 0
    music_start = MusicStart(bpm_estimation, logger, lambda message: _notify(status_callback, message), start_steps)
    if start_steps > 0:
        logger.log(f"Music starts after {start_steps} steps, at the pace of the last {PACE_STEPS}")
        logger.log_data(time.time(), 0, player.walkingBPM, step_event=False)
        _notify(status_callback, f"Please begin walking. The music starts after {start_steps} steps, at your pace.")
    else:
        player.start()
        logger.log("Running main loop...")
        logger.log_data(time.time(), player.walkingBPM, player.walkingBPM, step_event=False)  # graph starts now
        _notify(status_callback, "System ready - Please begin walking!")

    # ------------------------------------------------------------------
    # STDIN LISTENER (For Subprocess Mode)
    # If no external queue is provided, we create one and listen to STDIN.
    # ------------------------------------------------------------------
    if command_queue is None:
        from queue import SimpleQueue
        
        command_queue = SimpleQueue()
        
        start_stdin_listener(command_queue)

    # ------------------------------------------------------------------
    # SENSOR PIPELINE: reader thread -> IMU strike prediction
    # ------------------------------------------------------------------
    stream = SensorStream()
    sensor_logger = SensorLogger(logger.path)
    # IMU axes: measured once per mounting by a calibration walk (utils/analysis/calibrate_imus.py).
    # The simulator has its own fixed axes and does not use the file.
    imu_calibration = None if getattr(args, "simulate", None) else load_calibration()
    if imu_calibration:
        logger.log(f"IMU calibration: {CALIBRATION_FILE.name}, from session {imu_calibration.get('session')}, "
                   f"made {imu_calibration.get('created')}")
    elif not getattr(args, "simulate", None) and protocol >= 2 and not calibration_walk:
        _notify(status_callback, f"WARNING: no IMU calibration ({CALIBRATION_FILE.name} is missing), so the "
                                 "IMU events of this session are not valid. Record a calibration walk "
                                 "(CALIBRATE IMUs) first.")
        logger.log("No IMU calibration file: no IMU gait events this session")
    if calibration_walk:
        _notify(status_callback, "Calibration walk: stand still 5 s, walk straight ahead about 20 steps, "
                                 "stand still 5 s, then stop the session")
    tracker = StrikeTracker(stream, sensor_logger, mounting_from(imu_calibration) if imu_calibration else None,
                            up_from(imu_calibration))
    bpm_estimation.tracker = tracker
    bpm_estimation.beat_log = BeatLog(player, sensor_logger)
    if not getattr(args, "simulate", None):  # the foot-path models start from the earlier sessions (or the 06.12 walks)
        for rows_file in (PATH_ROWS_FILE, PATH_START_FILE):
            rows = tracker.predictor.load_path_file(rows_file)
            if rows:
                logger.log(f"Foot-path models: {rows} rows from {rows_file.name}")
                break
    if getattr(args, "tempo_at_pct", None):
        pcts = tuple(float(v) for v in str(args.tempo_at_pct).split(","))
        bpm_estimation.predicted_tempo = PredictedTempo(pcts, log=sensor_logger)
        tracker.on_imu_strike = bpm_estimation.predicted_tempo.on_imu_strike  # the IMU steps if the FSR goes silent
        logger.log(f"Tempo from the FSR steps and the strike prediction at {pcts} % of each step "
                   "(Kalman filter, engine/predicted_tempo.py)")
    health = SensorHealth(logger, tracker, stream, protocol)
    reader = SerialReader(ser)
    reader.start()

    # ==================================================================================
    # MAIN LOOP
    # ==================================================================================
    while True:
        # CHECK STOP EVENT
        if stop_event and stop_event.is_set():
            logger.log("Session stopped by user.")
            break

        if getattr(ser, "finished", False):
            logger.log("SIMULATION: scenario finished.")
            break

        if reader.error:
            logger.log(f"Serial read failed, ending session: {reader.error}")
            break
            
        # PROCESS COMMAND QUEUE (From GUI Pipe or Thread)
        while not command_queue.empty():
            cmd = command_queue.get_nowait()
            
            quit =handle_engine_command(cmd, ser, logger, bpm_estimation, player)
            if quit:
                stop_event = threading.Event()
                stop_event.set()
                break
        
        # ANIMATION: Run update_bpm() every loop iteration (manual or dynamic).
        # In manual mode this still emits log packets each loop for plotting.
        # Everything the receiver sent since the last pass (read by the reader thread)
        for arrival, line_str in reader.drain():
            _process_line(line_str, arrival, stream, tracker, music_start, sensor_logger, bpm_estimation, logger, player,
                          health)

        # ANIMATION: Run update_bpm() every loop iteration (manual or dynamic).
        # In manual mode this still emits log packets each loop for plotting.
        bpm_estimation.update_bpm()
        sensor_logger.maybe_flush()
        health.check(time.perf_counter())

        # CPU Yield (Prevent 100% core usage)
        time.sleep(0.001)
        
    logger.log("Session ended")
    if calibration_walk:
        logger.log(f"Calibration walk recorded. The GUI calibrates from it now; from the command line run: "
                   f"python utils/analysis/calibrate_imus.py \"{logger.path}\"")
    reader.stop()
    player.stop()
    player.close()
    logger.log(f"Link: {stream.stats.summary()}")
    logger.log(f"Prediction: {tracker.score.text()}")
    logger.log(bpm_estimation.tempo_score.text())
    if not getattr(args, "simulate", None) and not calibration_walk:
        tracker.predictor.save_path_file(PATH_ROWS_FILE)  # for the next session
    sensor_logger.close(meta={
        "strike_tracking": tracker.state(),
        "tempo_score": bpm_estimation.tempo_score.summary(),
        "output_latency_s": OUTPUT_LATENCY_S,
        "predicted_tempo": bpm_estimation.predicted_tempo.state() if bpm_estimation.predicted_tempo else None,
        "link": stream.stats.summary(),
        "receiver_protocol": protocol,
        "sensor_health": health.state(),
        "run_type": run_type,
        "simulated": bool(getattr(args, "simulate", None)),
        "imu_calibration": imu_calibration,
        "calibration_walk": calibration_walk,
    })
    if hasattr(ser, "write_truth"):
        ser.write_truth(logger.path)
        # The GUI makes this plot for real sessions; simulated runs are started from the CLI
        generate_post_session_plot(logger.path)
    if ser: ser.close()
    
    print("EXIT_CLEAN")
    return player, logger, bpm_estimation

def _safe_console():
    """Never crash on a character the console cannot show (e.g. emoji on a Windows code page):
    print it as '?' instead."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


if __name__ == "__main__":
    _safe_console()
    main(parse_args())