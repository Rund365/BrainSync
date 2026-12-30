"""
The foot-path models' start file (server/foot_path_start.npz): the training rows a PC with no
sessions of its own starts from, so B8 / B8E predict from the first steps (strike_predictor.py).

Each session is replayed through the live code (replay_live.py: learning from the FSR, as live), one
after the other as the app would run them, and the rows the models keep at the end (the last
PATH_ROWS) are saved. After every real session the app saves its own rows (server/foot_path_rows.npz)
and uses those instead.

Usage (from server/):
    python utils/analysis/train_foot_path.py logs/Diar/session_2026-12-06_14-30-51 logs/Diar/session_2026-12-06_16-16-08 \
        logs/Diar/session_2026-12-06_17-27-56 logs/Diar/session_2026-12-06_17-48-18 logs/Diar/session_2026-12-06_18-01-30 \
        --calibration-for session_2026-12-06_17-27-56=logs/Diar/calibration_runs/session_2026-12-06_17-26-39/imu_calibration.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/
from utils.analysis.replay_live import run
from utils.analysis.score_predictions import session_calibration
from utils.prediction_model.strike_predictor import StrikePredictor

START_FILE = Path(__file__).resolve().parents[2] / "foot_path_start.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", type=Path, nargs="+", help="walking sessions, oldest first")
    ap.add_argument("--calibration-for", action="append", default=[], metavar="SESSION=FILE",
                    help="IMU calibration for a session without one in its meta.json")
    ap.add_argument("--out", type=Path, default=START_FILE)
    args = ap.parse_args()
    given = dict(item.split("=", 1) for item in args.calibration_for)

    rows = None
    for folder in args.sessions:
        cal_file = given.get(folder.name)
        cal = session_calibration(folder, Path(cal_file) if cal_file else None)
        if cal is None:
            raise SystemExit(f"{folder.name}: no IMU calibration (meta.json or --calibration-for)")
        res = run(folder, None, "FSR", rows, model=False, calibration=cal)
        rows = res["path_rows"]
        print(f"{folder.name}: {res['score']['both']['percent']} % within ±30 ms 80 ms ahead; "
              + ", ".join(f"{name} {len(y)} rows" for name, (_, y) in rows.items()), flush=True)
    predictor = StrikePredictor()
    predictor.load_path_rows(rows)
    predictor.save_path_file(args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
