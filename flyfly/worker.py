"""The part of the app that flies (or runs the Neo setup), in its own process.

The window (gui.py) stays responsive whatever happens here, and every Start is a fresh session
(Webots' controller library can connect only once per process). The two talk over a pipe:

  worker -> window:  ("log", line)  ("frame", dict)  ("screen", dict)  ("done", None)
  window -> worker:  ("key", name)  ("prefs", dict)  ("click", x, y)  ("setup_key", code)
"""
import io
import os
import random
import sys
import time
import traceback

import cv2

FRAME_HZ = 20                     # pictures to the window per second
VIEW_W, VIEW_H = 640, 480
EVENTS = {                        # what the fly did -> a line in the app's event console (severity, text)
    "takeoff": ("INFO", "take-off"), "land_user": ("INFO", "landing"), "land_fly": ("INFO", "the fly decided to land"),
    "land_safety": ("WARN", "safety landing (no video or low battery)"), "land_start": ("INFO", "landing"),
    "escape": ("WARN", "escape: something came at it fast"), "crash": ("ERROR", "crash"),
    "fruit": ("INFO", "red ball seen"), "home": ("INFO", "going home"), "explore": ("INFO", "exploring"),
    "home_arrived": ("INFO", "home reached"), "stop": ("WARN", "let go"),
    "self_landing_on": ("INFO", "self-landing on"), "self_landing_off": ("INFO", "self-landing off"),
    "takeoff_failed": ("WARN", "no take-off: DJI Fly still shows the Neo on the ground"),
    "landed_itself": ("WARN", "DJI Fly shows the Neo landed: the fly let go"),
    "home_guess": ("WARN", "going home by guesswork: no distance from DJI Fly (indoors, or digits not learned yet)")}


def _send(conn, msg):
    try:
        conn.send(msg)
    except (BrokenPipeError, EOFError, OSError):
        pass


class _Log(io.TextIOBase):
    """print() in the worker -> a line in the app's message box."""

    def __init__(self, conn):
        self.conn, self.buf = conn, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            _send(self.conn, ("log", line))
        return len(s)

    def flush(self):
        if self.buf:
            _send(self.conn, ("log", self.buf))
            self.buf = ""


class FlightUI:
    """What run() (app.py) sees as its window: sends what the fly sees, feels and does, takes your
    commands and switches (self-landing, fruit, sound, record, speed) from the app."""

    def __init__(self, conn, prefs):
        self.conn, self.prefs, self.keys = conn, dict(prefs), []
        self.last_send = 0.0
        self.parts = {}
        self.lesion = "none"                     # the lesion in effect now (brain.LESIONS)
        try:
            from .brainmap import BrainMap
            self.map = BrainMap()
        except Exception:                       # no brain map file: the app shows the picture without activity
            self.map = None

    def attach(self, **parts):
        self.parts = parts
        self._apply()

    def _apply(self):
        p, c = self.prefs, self.parts
        c["cord"].self_landing = bool(p["self_landing"])
        c["eyes"].fruit_search = bool(p["fruit"])
        c["sound"].enabled = bool(p["sound"])
        if bool(p["record"]) != c["rec"].on:
            c["rec"].toggle()
        self._apply_lesion()

    def _apply_lesion(self):
        """Silence the neurons of the chosen lesion (can change in flight). On a real drone only the harmless ones."""
        from .brain import LESIONS
        brain, body = self.parts.get("brain"), self.parts.get("body")
        want = self.prefs.get("lesion", "none")
        if brain is None or want == self.lesion or want not in LESIONS:
            return
        label, groups, safe = LESIONS[want]
        if not safe and getattr(body, "realtime", False):
            print(f"lesion '{label}' is for the simulator only: not applied", flush=True)
            return
        brain.silence(groups or None)
        self.lesion = want
        _send(self.conn, ("event", "WARN" if groups else "INFO",
                          f"lesion: {label}" if groups else "lesion removed: brain intact"))

    def _poll(self):
        while self.conn.poll():
            msg = self.conn.recv()
            if msg[0] == "key":
                self.keys.append(msg[1])
            elif msg[0] == "prefs":
                self.prefs.update(msg[1])
                if self.parts:
                    self._apply()

    def speed(self):
        return float(self.prefs["speed"]) / 100.0

    def draw(self, frame, eyes, info, cmd, compute_ms, extra=""):
        from .display import render_view, state_text
        brain = self.parts.get("brain")
        if self.map is not None and brain is not None and getattr(brain, "last_counts", None) is not None:
            self.map.update(brain.last_counts, brain.last_ms)
        for e in info.get("events", []):
            if e in EVENTS:
                _send(self.conn, ("event",) + EVENTS[e])
        now = time.time()
        if now - self.last_send >= 1.0 / FRAME_HZ:
            self.last_send = now
            body = self.parts.get("body")
            rec = self.parts.get("rec")
            _send(self.conn, ("frame", dict(
                view=render_view(frame, eyes, info, VIEW_W, VIEW_H, bg=22, state=False),
                state=state_text(info) + (f"  lesion: {self._lesion_label()}" if self.lesion != "none" else ""),
                status=getattr(body, "status", "") or "",
                rates=dict(info.get("rates", {})), inputs=dict(info.get("inputs", {})),
                cmd=(cmd.fwd, cmd.right, cmd.up, cmd.yaw_rate), home=tuple(info["home"]), psi=info.get("psi", 0.0),
                compute_ms=compute_ms, levels=None if self.map is None else self.map.level.copy(),
                self_landing=info.get("self_landing"), recording=bool(rec is not None and rec.on),
                crashes=getattr(body, "crashes", None), height=info.get("height"))))
        return None

    def _lesion_label(self):
        from .brain import LESIONS
        return LESIONS[self.lesion][0].split(":")[0]

    def show(self, canvas):
        self._poll()
        return self.keys.pop(0) if self.keys else None

    def close(self):
        pass


class SetupScreen:
    """The Neo setup and stick test in the app: the phone screen in the middle, clicks and buttons back."""

    def __init__(self, conn):
        self.conn, self.clicks, self.keys = conn, [], []
        self.scale, self.last_send = 1.0, 0.0

    def _poll(self):
        while self.conn.poll():
            msg = self.conn.recv()
            if msg[0] == "click":                      # in the picture we sent -> phone screen pixels
                self.clicks.append((msg[1] / self.scale, msg[2] / self.scale))
            elif msg[0] == "setup_key":
                self.keys.append(msg[1])
            elif msg[0] == "key" and msg[1] in ("esc", "q"):
                self.keys.append(27)

    def show(self, img, lines):
        self._poll()
        now = time.time()
        if now - self.last_send >= 1.0 / 15:
            self.last_send = now
            self.scale = min(1.0, 960.0 / img.shape[1])
            view = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            _send(self.conn, ("screen", dict(view=view, lines=list(lines))))
        time.sleep(0.03)
        return self.keys.pop(0) if self.keys else 255

    def close(self):
        pass


def _session(mode, opts, conn):
    from . import config
    from .__main__ import apply_indoor, make_neo, make_sim
    from .app import run
    prefs = opts["prefs"]
    cfg = config.load()
    cfg["landing"]["enabled"] = bool(prefs["self_landing"])
    cfg["sound"]["enabled"] = bool(prefs["sound"])
    seed = random.randrange(100000)
    control = opts.get("control", "brain")
    ui = FlightUI(conn, dict(prefs, lesion=opts.get("lesion", "none")))
    if mode == "neo_setup":
        from .neo_setup import setup
        setup(opts.get("phone"), screen=SetupScreen(conn))
        return
    if mode == "neo_sticks":
        from .neo_setup import test_sticks
        test_sticks(cfg, opts.get("phone"), screen=SetupScreen(conn))
        return
    print(f"seed {seed}")
    if mode == "sim":
        if opts.get("webots"):
            os.environ["WEBOTS_HOME"] = opts["webots"]
        print("connecting to Webots...")
        body, world = make_sim(cfg, bool(prefs["indoor"]))
        print(f"connected: {world}")
    elif mode == "neo":
        body = make_neo(cfg, opts.get("phone"), bool(prefs["indoor"]))
    elif mode == "tello":
        from .drone import DroneBody
        if prefs["indoor"]:
            apply_indoor(cfg)
        body = DroneBody(cfg)
    elif mode == "webcam":
        from .webcam import WebcamBody
        body = WebcamBody(int(opts.get("camera", 0)))
    else:
        raise SystemExit(f"unknown mode {mode}")
    cfg["fruit"]["search"] = bool(prefs["fruit"])           # your switch wins over the defaults ([neo_keep])
    run(body, cfg, control, show=False, record=bool(prefs["record"]), seed=seed, ui=ui,
        flying_start=(mode == "webcam"))


def main(mode, opts, conn):
    """Run one session (mode: sim, neo_setup, neo_sticks, neo, tello, webcam), talking to the app over conn."""
    sys.stdout = sys.stderr = _Log(conn)
    try:
        _session(mode, opts, conn)
    except SystemExit as e:
        if e.code not in (None, 0):
            print(str(e.code))
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        _send(conn, ("done", None))


if __name__ == "__main__":                 # started by the app: python -m flyfly.worker PORT KEY MODE OPTIONS
    import json
    from multiprocessing.connection import Client
    port, key, mode_arg, opts_arg = sys.argv[1:5]
    main(mode_arg, json.loads(opts_arg), Client(("127.0.0.1", int(port)), authkey=bytes.fromhex(key)))
