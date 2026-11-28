"""Short beeps on the laptop so you know what the fly is doing without looking (M toggles).
No extra packages: tones are written as small WAV files and played with the system player."""
import os
import struct
import subprocess
import sys
import tempfile
import wave
import math
import shutil

TUNES = {   # event -> list of (frequency Hz, duration s)
    "fruit": [(880, 0.08), (1175, 0.12)],
    "escape": [(1500, 0.05), (1100, 0.05), (800, 0.08)],
    "takeoff": [(523, 0.08), (659, 0.08), (784, 0.12)],
    "land_fly": [(784, 0.1), (659, 0.1), (523, 0.15)],
    "land_user": [(523, 0.2)],
    "land_safety": [(400, 0.15), (400, 0.15)],
    "home": [(988, 0.07), (988, 0.07), (988, 0.07)],
    "home_arrived": [(659, 0.1), (988, 0.15)],
    "stop": [(300, 0.4)],
    "crash": [(250, 0.3)],
}


class Sound:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.dir = tempfile.mkdtemp(prefix="flyfly_sound_")
        self.files = {k: self._write(k, v) for k, v in TUNES.items()}
        self.player = None
        if sys.platform.startswith("linux"):
            self.player = next((p for p in ("paplay", "aplay") if shutil.which(p)), None)
        elif sys.platform == "darwin":
            self.player = "afplay"

    def _write(self, name, notes, rate=22050):
        path = os.path.join(self.dir, name + ".wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            for f, d in notes:
                n = int(rate * d)
                for i in range(n):
                    env = min(1.0, i / 200, (n - i) / 200)
                    w.writeframes(struct.pack("<h", int(9000 * env * math.sin(2 * math.pi * f * i / rate))))
        return path

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled

    def play(self, event):
        if not self.enabled or event not in self.files:
            return
        path = self.files[event]
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif self.player:
                subprocess.Popen([self.player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
