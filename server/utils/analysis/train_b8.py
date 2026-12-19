"""
Train B8 (strike_predictor.py, the foot-path estimate) once, before the sessions, and save it to
server/b8_model.txt; the engine loads it at start and does not refit it during a session.

Each recorded session is replayed through FootTracker + StrikePredictor as the engine runs them
(score_predictions.py), with no B8 model, and the path samples PATH_TRAIN_S before every IMU strike
(the event LEARN_FROM, as live) are collected: the foot's path now (PATH_FEATURES) -> time left to
the strike. One LightGBM regression (Ke et al., NeurIPS 2017; settings PATH_LGBM) is fitted on all
of them. Only the IMU is used; the FSR is not needed.

Leave one session out to test on (score_predictions.py / prediction_accuracy_plot.py on a session the
model has not seen); a score on a training session is optimistic.

Usage (from server/):
    python utils/analysis/train_b8.py logs/Diar/session_2026-12-06_14-30-51 logs/Diar/session_2026-12-06_16-16-08
    python utils/analysis/train_b8.py <sessions> --out b8_model.txt --calibration imu_calibration.json
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/
from utils.analysis.score_predictions import session_calibration
from utils.engine.strike_tracking import LEARN_FROM, strike_kind
from utils.gait.calibration import IMU_OF_FOOT, mounting_from, up_from
from utils.gait.events import FootTracker
from utils.hardware.sensor_stream import ACC_LSB_PER_MS2, GYR_LSB_PER_DPS
from utils.prediction_model.strike_predictor import (PATH_FEATURES, PATH_LGBM, PATH_MODEL_FILE, PATH_TRAIN_S,
                                                    StrikePredictor)

RIGHT, LEFT = 1, 2


def session_rows(folder: Path, calibration: dict | None) -> tuple[list, list, int]:
    """Replays one session; returns the B8 training rows (X, y) and the number of IMU strikes."""
    if calibration is None:
        raise SystemExit(f"{folder.name}: no IMU calibration (meta.json or --calibration): B8 needs the foot path")
    mounting, up = mounting_from(calibration), up_from(calibration)
    imu = pd.read_csv(folder / "imu_data.csv")
    t = imu["sender_t_us"].to_numpy() / 1e6
    data, feet = {}, {}
    for f, label in IMU_OF_FOOT.items():
        p = label[0]
        data[f] = (imu[f"valid_{p}"].to_numpy() == 1,
                   imu[[f"{p}_ax", f"{p}_ay", f"{p}_az"]].to_numpy(float) / ACC_LSB_PER_MS2,
                   imu[[f"{p}_gx", f"{p}_gy", f"{p}_gz"]].to_numpy(float) / GYR_LSB_PER_DPS)
        feet[f] = FootTracker(f, *mounting.get(f, (None, None)), up=up.get(f))
    predictor = StrikePredictor(background_fit=False, path_model_file=None)
    predictor._path_X, predictor._path_y = [], []  # keep every row, not only the last PATH_ROWS
    strikes = 0
    for i, ti in enumerate(t):
        for f in (LEFT, RIGHT):  # same order as StrikeTracker.on_imu
            valid, acc, gyr = data[f]
            if not valid[i]:
                continue
            strike = strike_kind(feet[f])
            for e in feet[f].add_sample(ti, acc[i], gyr[i]):
                if e.kind == strike:
                    predictor.on_strike(e.foot, e.sender_s)
                    strikes += 1
                else:
                    predictor.on_event(e.foot, e.kind, e.sender_s)
            predictor.on_path(f, feet[f].path())
    return list(predictor._path_X), list(predictor._path_y), strikes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", type=Path, nargs="+")
    ap.add_argument("--calibration", type=Path, default=None,
                    help="IMU calibration for all sessions (default: each session's meta.json)")
    ap.add_argument("--out", type=Path, default=PATH_MODEL_FILE)
    args = ap.parse_args()

    X, y, report = [], [], []
    for folder in args.sessions:
        xs, ys, strikes = session_rows(folder, session_calibration(folder, args.calibration))
        X += xs
        y += ys
        report.append({"session": folder.name, "imu_strikes": strikes, "rows": len(ys)})
        print(f"{folder.name}: {strikes} IMU strikes ({LEARN_FROM}), {len(ys)} path samples")
    if len(y) < 200:
        raise SystemExit(f"Only {len(y)} path samples: record more walking first")

    import lightgbm
    model = lightgbm.LGBMRegressor(**PATH_LGBM).fit(np.array(X, float), np.array(y, float),
                                                     feature_name=list(PATH_FEATURES))
    model.booster_.save_model(str(args.out))
    info = {"made": datetime.now().isoformat(timespec="seconds"), "sessions": report, "rows": len(y),
            "features": list(PATH_FEATURES), "train_window_s": list(PATH_TRAIN_S), "lgbm": PATH_LGBM,
            "learn_from": LEARN_FROM}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"B8 trained on {len(y)} samples from {len(report)} sessions -> {args.out}")


if __name__ == "__main__":
    main()
