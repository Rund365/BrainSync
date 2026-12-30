"""Writes every beat the player played to beats.csv (beat index, send time, tempo), for the
analysis scripts (session_report, step_timeline, prediction_errors)."""

OUTPUT_LATENCY_S = 0.030  # MIDI send -> sound, for the analysis scripts (measure it with utils/analysis/measure_latency.py)


class BeatLog:
    def __init__(self, player, sensor_logger):
        self.player = player
        self.log = sensor_logger
        self._logged_beat = -1

    def update(self, base_bpm: float):
        """Call every engine loop: logs the beats played since the last call."""
        beat_times = self.player.beat_times
        while self._logged_beat + 1 in beat_times:
            self._logged_beat += 1
            self.log.row("beats", [self._logged_beat, f"{beat_times[self._logged_beat]:.6f}",
                                   f"{self.player.walkingBPM:.3f}", f"{base_bpm:.3f}"])
