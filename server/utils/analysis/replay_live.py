"""
Replay recorded sessions through the live code path and score it (Tom, meeting 2026-12-16).

Each session's receiver lines are rebuilt from imu_data.csv and strikes.csv and fed, in PC-arrival
order, through SensorStream -> StrikeTracker -> PhaseAligner (off, as we run) -> BPM_estimation
with its LGBM model, on a fake clock, exactly as main.py wires them. Options are the live ones
(--tempo-at-pct, learning from the FSR, the saved foot-path model).

Scores, all against the FSR:
  - the strike prediction in force 80 ms before each strike (the app's own live score), and at
    N% of the expected step (prediction_timing.curve);
  - the tempo of the step pair read at N%: 120 / (predicted strike - the predictor's own mark of
    the strike two before, same foot), against 120 / (the same two FSR strikes). A constant offset
    between the predictor's marks and the FSR cancels, as it does in the music;
  - the music tempo: per step, against the walking pace (median of 8 steps), and how fast it
    reaches the new pace after each pace change (prediction_timing.pace_changes).

Stretches with hardware faults are left out of the scores (DROP, from the 13.12 report and the
data): a radio dropout, a shoe whose cable came out, and a session where an IMU had moved since
its calibration.

Usage (from server/):
    python utils/analysis/replay_live.py <session folders> --report <folder> [--parts]
        today's code against the final setup: Tom's graph, the tempo, per session
    python utils/analysis/replay_live.py <session folders> [--tempo-at-pct 40,50,65,80] [--learn-from FSR]
                                         [--chain] [--set NAME=VALUE ...]
        one setup, to try a change
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # server/

# Sender-clock seconds from the session's first IMU sample: (from, to); None = the whole session
DROP = {
    "session_2026-12-10_22-28-02": [(180.0, 200.0)],  # radio dropout past 8 m (report: 3:10), data gaps 184-188 s
    "session_2026-12-10_22-47-43": [(143.0, 1e9)],  # a shoe's cable came out at 2:25, its IMU silent from 144 s
    "session_2026-12-10_22-51-44": [(0.0, 1e9)],  # IMU moved when the cable was reconnected, not recalibrated (foot 2 +20 ms)
}
PCTS = (50, 60, 70, 75, 80, 85, 90)


class _Clock:
    t = 0.0


_clock = _Clock()
_fake_time = types.SimpleNamespace(perf_counter=lambda: _clock.t, time=lambda: _clock.t)


class _Player:
    def __init__(self):
        self.walkingBPM = self.songBPM = 120.0
        self.beat_times = {}
        self.playing = True

    def set_BPM(self, bpm):
        self.walkingBPM = bpm

    def get_beat_now(self):
        return 0.0


class _Quiet:
    def log(self, *a, **k):
        pass

    log_data = log


class _Rows:
    def __init__(self):
        self.rows = {}

    def row(self, name, values):
        self.rows.setdefault(name, []).append(values)


def _lines(folder: Path) -> list:
    imu = pd.read_csv(folder / "imu_data.csv")
    st = pd.read_csv(folder / "strikes.csv")
    out = []
    for r in imu.itertuples(index=False):
        v = (1 if r.valid_l else 0) | (2 if r.valid_r else 0)
        vals = (r.l_ax, r.l_ay, r.l_az, r.l_gx, r.l_gy, r.l_gz, r.r_ax, r.r_ay, r.r_az, r.r_gx, r.r_gy, r.r_gz)
        out.append((r.pc_t, f"IMU,{r.seq},{r.sender_t_us},{v}," + ",".join(str(int(x)) for x in vals)))
    for r in st.itertuples(index=False):
        out.append((r.pc_t, f"STEP,{r.seq},{r.sender_t_us},{r.foot},{r.interval_ms},{r.fsr_value},"
                             f"{r.instant_bpm},{r.avg_bpm}"))
    out.sort(key=lambda x: x[0])
    return out


def run(folder: Path, tempo_pct: float | None = None, learn_from: str | None = None, path_rows=None,
        model: bool = True, tick_s: float = 0.005, calibration: dict | None = None) -> dict:
    """One session through the live code. path_rows: B8 training rows carried from an earlier
    session (StrikePredictor.path_rows()). Returns predictions, marks, tempo, rows to carry on."""
    if "mido" not in sys.modules:
        try:
            import mido  # noqa: F401
        except ImportError:  # MIDI output is not used here (_Player stands in)
            stub = types.ModuleType("mido")
            stub.set_backend = lambda *a, **k: None
            sys.modules["mido"] = stub
    import utils.engine.BPM_estimation as em
    import utils.engine.phase_controller as pm
    import utils.engine.strike_tracking as stm
    from utils.engine.predicted_tempo import PredictedTempo
    from utils.gait.calibration import mounting_from, up_from
    from utils.hardware.sensor_stream import ImuMsg, SensorStream, StepMsg
    saved_time = em.time, pm.time
    em.time = pm.time = _fake_time
    try:
        cal = calibration or json.loads((folder / "meta.json").read_text())["imu_calibration"]
        lines = _lines(folder)
        player, log = _Player(), _Rows()
        stream = SensorStream()
        tracker = stm.StrikeTracker(stream, log, mounting_from(cal), up_from(cal),
                                    **({"learn_from": learn_from} if learn_from else {}))
        if path_rows is not None:
            tracker.predictor.load_path_rows(path_rows)
        marks = []  # (foot, sender time) of every strike the predictor learned from
        teach = tracker.predictor.on_strike
        tracker.predictor.on_strike = lambda foot, t: (marks.append((foot, t)), teach(foot, t))[1]
        aligner = pm.PhaseAligner(player, tracker, enabled=False, sensor_logger=log)
        lgbm = None
        if model:
            from utils.prediction_model.LGBM_predictor import LGBMPredictor
            lgbm = LGBMPredictor(model_path=None, run_type="dynamic")
        engine = em.BPM_estimation(player, _Quiet(), smoothing_window=3, prediction_model=lgbm)
        if lgbm:
            engine._warmup_done.wait(timeout=60)
        engine.phase_aligner = aligner
        if tempo_pct is not None:
            engine.predicted_tempo = PredictedTempo(tempo_pct, log=log)
            tracker.on_imu_strike = engine.predicted_tempo.on_imu_strike  # as main.py
        _clock.t = lines[0][0]
        i = 0
        at_strike, trace = [], []
        while i < len(lines):
            _clock.t += tick_s
            while i < len(lines) and lines[i][0] <= _clock.t:
                msg = stream.feed(lines[i][1], lines[i][0])
                if isinstance(msg, ImuMsg):
                    tracker.on_imu(msg)
                elif isinstance(msg, StepMsg):
                    at_strike.append(player.walkingBPM)
                    number, contact = tracker.on_step(msg)
                    aligner.on_strike(number, msg.foot, contact)
                    bpm, use_model = aligner.step_bpm(msg.avg_bpm)
                    if engine.predicted_tempo is not None:  # as main.py
                        filtered = engine.predicted_tempo.on_step(msg.sender_s, msg.foot)
                        if filtered is not None:
                            bpm, use_model = filtered, False
                    engine.register_step(bpm, msg.instant_bpm, use_model=use_model)
                i += 1
            engine.update_bpm()
            if int(round(_clock.t / tick_s)) % 10 == 0:
                trace.append((_clock.t, player.walkingBPM))
        st = pd.read_csv(folder / "strikes.csv").sort_values("sender_t_us")
        offset = float(np.median(st["pc_t"] - st["sender_t_us"] / 1e6))
        r = log.rows.get("predictions", [])
        P = pd.DataFrame({"now": [float(x[1]) for x in r], "foot": [int(x[2]) for x in r],
                          "pred": [float(x[4]) for x in r], "method": [x[7] for x in r]})
        tr = np.array(trace)
        return {"P": P.sort_values("now", kind="stable").reset_index(drop=True), "marks": marks,
                "score": tracker.score.summary(), "at_strike": np.array(at_strike),
                "trace": (tr[:, 0] - offset, tr[:, 1]),
                "readings": engine.predicted_tempo.readings if engine.predicted_tempo else 0,
                "path_rows": tracker.predictor.path_rows()}
    finally:
        em.time, pm.time = saved_time


def kept(folder: Path, s: np.ndarray, t0: float) -> np.ndarray:
    """True for strikes outside the dropped stretches."""
    ok = np.ones(len(s), bool)
    for a, b in DROP.get(folder.name, []):
        ok &= ~((s - t0 >= a) & (s - t0 <= b))
    return ok


def score(folder: Path, res: dict, pcts=PCTS) -> dict:
    """The scores of one replayed session, on the strikes that are kept."""
    from utils.analysis import prediction_timing as pt
    from utils.engine.prediction_score import KEEP_S, LEAD_S, STALE_S
    s, feet, _ = pt.load(folder)
    t0 = pd.read_csv(folder / "imu_data.csv", usecols=["sender_t_us"])["sender_t_us"].iloc[0] / 1e6
    ok = kept(folder, s, t0)
    P = res["P"]
    # 80 ms before the strike (the live score), on the kept strikes
    hit80, hit80_all = [], []
    for t, f, k in zip(s, feet, ok):
        q = P[(P["foot"] == f) & (P["now"] <= t - LEAD_S)]
        g = q["pred"].iloc[-1] if len(q) else None
        good = g is not None and t - q["now"].iloc[-1] <= KEEP_S and abs(g - t) < STALE_S
        hit80_all.append(good and abs(g - t) <= 0.030)
        if k:
            hit80.append(hit80_all[-1])
    # N% of the step: the strike, and the tempo of the step pair
    c = pt.curve(s, feet, P, 2, pcts=list(pcts))
    c = c[ok[c["k"].to_numpy()]]
    marks = {f: np.array(sorted(t for ff, t in res["marks"] if ff == f)) for f in (1, 2)}
    def mark_of(k):  # the predictor's own mark of FSR strike k (same foot, within 150 ms)
        m = marks[int(feet[k])]
        if not len(m):
            return np.nan
        j = np.argmin(np.abs(m - s[k]))
        return m[j] if abs(m[j] - s[k]) <= 0.15 else np.nan
    mk = {k: mark_of(k - 2) for k in c["k"].unique()}
    pair_true = {k: 120.0 / (s[k] - s[k - 2]) for k in c["k"].unique()}
    c = c.assign(bpm_err=[(120.0 / ((s[k] + e) - mk[k]) - pair_true[k]) if np.isfinite(e) and np.isfinite(mk[k])
                          else np.nan for k, e in zip(c["k"], c["err_s"])])
    rows = {}
    for n in pcts:
        x = c[c["pct"] == n]
        rows[n] = {"hit30": 100 * np.mean(np.abs(x["err_s"].fillna(9)) <= 0.030),
                   "tempo_within2": 100 * np.mean(np.abs(x["bpm_err"].fillna(99)) <= 2.0),
                   "tempo_median_err": float(np.nanmedian(np.abs(x["bpm_err"]))) if x["bpm_err"].notna().any() else np.nan,
                   "lead_ms": float(x["lead_s"].median() * 1000), "n": len(x)}
    # music tempo
    true = np.r_[np.nan, 60.0 / np.diff(s)]
    pace = pd.Series(true).rolling(8, center=True, min_periods=6).median().to_numpy()
    w = np.zeros(len(s), bool)
    w[pt.walking(s, 3, feet)] = True
    w &= ok
    est = res["at_strike"]
    m = w & np.isfinite(est) & np.isfinite(pace)
    fsr = {x: pt.curve(s, feet, P.iloc[:0], x, pcts=[0]) for x in (2, 3, 4)}
    fsr = {x: f[ok[f["k"].to_numpy()]] for x, f in fsr.items()}
    return {"hit80": hit80, "hit80_all": hit80_all, "curve": rows, "rows": c, "fsr": fsr, "music": (est[m], pace[m], true[m]),
            "pace": pt.pace_changes(s[ok], feet[ok], {"x": res["trace"]}).assign(session=folder.name)}


def summary(scores: list) -> dict:
    hit80 = sum((x["hit80"] for x in scores), [])
    curve = {}
    for n in scores[0]["curve"]:
        parts = [x["curve"][n] for x in scores]
        tot = sum(p["n"] for p in parts)
        curve[n] = {k: sum(p[k] * p["n"] for p in parts if np.isfinite(p[k])) / tot for k in ("hit30", "tempo_within2", "tempo_median_err", "lead_ms")}
    est = np.concatenate([x["music"][0] for x in scores]); pace = np.concatenate([x["music"][1] for x in scores])
    true = np.concatenate([x["music"][2] for x in scores])
    pc = pd.concat([x["pace"] for x in scores if len(x["pace"])], ignore_index=True)
    return {"hit80": 100 * np.mean(hit80), "strikes": len(hit80), "curve": curve,
            "music_vs_pace": float(np.mean(np.abs(est - pace))), "music_per_step": float(np.mean(np.abs(est - true))),
            "pace_reach": pc["x"].to_numpy() if len(pc) else np.array([])}


CONFIGS = {  # what is compared: the code as committed on 2026-12-06, and the final setup (which, as
    # live, starts from the foot-path start file and carries the rows from session to session)
    "today": {"learn_from": "HS", "chain": False, "tempo": None,
              "settings": {"METHODS_OFF": frozenset({"B8E"}), "B8_HANDOVER_S": 0.30, "PACE_FEATURES": ()}},
    "final": {"learn_from": "FSR", "chain": True, "tempo": "default", "settings": {}, "start": True},
}
PARTS = {  # the final setup without one part (strike_predictor.METHODS_OFF), for "what each part adds"
    "final without the early foot path (B8E)": {"B8E"},
    "final without the foot path (B8, B8E)": {"B8", "B8E"},
    "final, rhythm only (B0)": {"B1", "B2", "B3", "B4", "B5", "B8", "B8E"},
}
REPORT_PCTS = tuple(range(0, 100, 5))


def start_rows():
    """The rows the app starts from on a PC with no sessions of its own (train_foot_path.py)."""
    from utils.analysis.train_foot_path import START_FILE
    from utils.prediction_model.strike_predictor import StrikePredictor
    p = StrikePredictor()
    return p.path_rows() if p.load_path_file(START_FILE) else None


def run_config(sessions, learn_from, chain, tempo, settings=None, pcts=REPORT_PCTS, start=False):
    """settings: strike_predictor values for this run (restored after). start: begin from the start file."""
    from utils.engine.predicted_tempo import PCT
    from utils.prediction_model import strike_predictor as sp
    saved = {k: getattr(sp, k) for k in (settings or {})}
    for k, v in (settings or {}).items():
        setattr(sp, k, v)
    try:
        scores, rows = [], start_rows() if start else None
        for f in sessions:
            res = run(f, PCT if tempo == "default" else tempo, learn_from, rows if chain or start else None)
            rows = res["path_rows"]
            scores.append(score(f, res, pcts))
            print(f"  {f.name}: 80 ms {100 * np.mean(scores[-1]['hit80']) if scores[-1]['hit80'] else float('nan'):.0f}%",
                  flush=True)
        return scores
    finally:
        for k, v in saved.items():
            setattr(sp, k, v)


def report(sessions, out: Path, parts: bool):
    """Today's code against the final setup on the same sessions: Tom's graph, the tempo, per session."""
    from utils.analysis import prediction_timing as pt
    from utils.engine.predicted_tempo import PCT
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name, cfg in CONFIGS.items():
        print(name, flush=True)
        runs[name] = run_config(sessions, cfg["learn_from"], cfg["chain"], cfg["tempo"], cfg["settings"],
                                start=cfg.get("start", False))
    if parts:
        for name, off in PARTS.items():
            print(name, flush=True)
            runs[name] = run_config(sessions, "FSR", True, "default", {"METHODS_OFF": frozenset(off)}, start=True)
    curves = {name: pt.summarise(pd.concat([x["rows"] for x in sc])) for name, sc in runs.items()}
    fsr = {f"FSR only, last {x}": pt.fsr_only(pd.concat([sc["fsr"][x] for sc in runs["final"]])) for x in (2, 3, 4)}
    table = pd.concat({k: v[["hit30", "hit20", "median_abs_ms"]] for k, v in curves.items()}, axis=1)
    table[("", "lead_ms")] = curves["final"]["lead_ms"]
    table.round(1).to_csv(out / "accuracy_vs_step_pct.csv")
    kept = sum(len(x["hit80"]) for x in runs["final"])
    names = {"final": "final code", "today": "today's code"}
    main_curves = {names.get(k, k): curves[k] for k in ("final", "today")}
    pt.plot(out / "accuracy_vs_step_pct.png", main_curves, {k: v for k, v in fsr.items() if k.endswith("2")}, None,
            f"{sum(1 for x in runs['final'] if x['hit80'])} sessions, {kept} strikes kept, replayed through the live code", [int(p) for p in PCT])
    if parts:
        pt.plot(out / "what_each_part_adds.png", {"final": curves["final"], **{k: curves[k] for k in PARTS}}, {}, None,
                "the final code without one part (replayed)")
    # tempo
    rows, pace = {}, {}
    for name in CONFIGS:
        sm = summary(runs[name])
        est = np.concatenate([x["music"][0] for x in runs[name]]); walk = np.concatenate([x["music"][1] for x in runs[name]])
        rows[name] = {"80 ms ahead, within ±30 ms (%)": sm["hit80"],
                      "80 ms ahead, all strikes, nothing dropped (%)": 100 * np.mean(sum((x["hit80_all"] for x in runs[name]), [])),
                      **{f"step-pair tempo within ±2 BPM, read at {n}% (%)": sm["curve"][n]["tempo_within2"] for n in (40, 50, 65, 80)},
                      "music vs walking pace (BPM)": sm["music_vs_pace"],
                      "music within ±2 BPM of the pace (%)": 100 * np.mean(np.abs(est - walk) <= 2),
                      "tempo error per step (BPM)": sm["music_per_step"],
                      "new pace reached, median (s)": float(np.nanmedian(sm["pace_reach"]))}
        pc = pd.concat([x["pace"] for x in runs[name] if len(x["pace"])], ignore_index=True)
        pace[name] = pc.assign(key=pc["session"] + "|" + pc["t"].round(1).astype(str)).set_index("key")["x"]
    d = (pace["final"] - pace["today"]).dropna()
    tempo = pd.DataFrame(rows)
    tempo.round(2).to_csv(out / "tempo.csv")
    pd.DataFrame({"today_s": pace["today"], "final_s": pace["final"]}).round(2).to_csv(out / "pace_changes.csv")
    per = pd.DataFrame({sc_t["name"]: {
        "strikes kept": len(sc_f["hit80"]),
        "today 80 ms (%)": 100 * np.mean(sc_t["hit80"]) if sc_t["hit80"] else np.nan,
        "final 80 ms (%)": 100 * np.mean(sc_f["hit80"]) if sc_f["hit80"] else np.nan,
        **{f"final at {n}% (%)": sc_f["curve"][n]["hit30"] for n in (40, 50, 65, 80)}}
        for sc_t, sc_f in zip([dict(x, name=f.name) for x, f in zip(runs["today"], sessions)], runs["final"])}).T
    per.round(1).to_csv(out / "per_session.csv")
    pd.set_option("display.width", 200)
    print("\n" + table.round(1).to_string())
    for k, v in fsr.items():
        print(f"{k}: {v['hit30']:.0f}% within ±30 ms")
    print("\n" + tempo.round(2).to_string())
    print(f"\n{len(d)} pace changes, final vs today: sooner in {int((d < -0.05).sum())}, later in {int((d > 0.05).sum())}, "
          f"same in {int((abs(d) <= 0.05).sum())}; mean {d.mean():+.2f} s, median {d.median():+.2f} s")
    print("\n" + per.round(1).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--tempo-at-pct", default=None, help="one %% or several, e.g. 50,75")
    ap.add_argument("--learn-from", choices=["HS", "LAND", "FSR"], default=None)
    ap.add_argument("--chain", action="store_true", help="carry the foot-path model from each session to the next")
    ap.add_argument("--save", type=Path, default=None, help="save the pace changes (csv) to compare runs change by change")
    ap.add_argument("--report", type=Path, default=None, metavar="FOLDER",
                    help="compare today's code with the final setup (Tom's graph, tempo, per session) into FOLDER")
    ap.add_argument("--parts", action="store_true", help="with --report: also the final setup without each part")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="try another value of a strike_predictor setting, e.g. PATH_TRAIN_S=0.08,0.45")
    args = ap.parse_args()
    from utils.prediction_model import strike_predictor as sp
    from utils.engine import predicted_tempo as ptm
    for item in args.set:
        name, value = item.split("=", 1)
        mod = sp if hasattr(sp, name) else ptm
        old = getattr(mod, name)
        if isinstance(old, frozenset):
            new = frozenset(v for v in value.split(",") if v)
        elif isinstance(old, dict):
            new = {k: v for k, v in old.items() if k not in value.split(",")}  # NAME=key1,key2: drop those keys
        else:
            new = tuple(float(v) for v in value.split(",")) if isinstance(old, tuple) else type(old)(value)
        if isinstance(old, bool):
            new = value.lower() in ("1", "true", "yes")
        setattr(mod, name, new)
        print(f"{name} = {new} (was {old})")
    if args.report:
        report(args.sessions, args.report, args.parts)
        return
    scores, rows = [], None
    for f in args.sessions:
        pct = None if args.tempo_at_pct is None else tuple(float(v) for v in args.tempo_at_pct.split(","))
        res = run(f, pct, args.learn_from, rows if args.chain else None)
        rows = res["path_rows"]
        sc = score(f, res, REPORT_PCTS)
        scores.append(sc)
        print(f"{f.name}: 80 ms {100 * np.mean(sc['hit80']):.0f}% ({len(sc['hit80'])} strikes kept), readings {res['readings']}", flush=True)
    sm = summary(scores)
    if args.save:
        pd.concat([x["pace"] for x in scores if len(x["pace"])], ignore_index=True).to_csv(args.save, index=False)
    print(f"\n80 ms before the strike: {sm['hit80']:.1f}% within ±30 ms ({sm['strikes']} strikes)")
    print(pd.DataFrame(sm["curve"]).T.round(1).to_string())
    print(f"music: {sm['music_vs_pace']:.2f} BPM from the walking pace, {sm['music_per_step']:.2f} per step; "
          f"new pace reached in median {np.nanmedian(sm['pace_reach']):.2f} s over {len(sm['pace_reach'])} changes")


if __name__ == "__main__":
    main()
