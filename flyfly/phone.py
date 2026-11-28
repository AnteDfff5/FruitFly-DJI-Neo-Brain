"""An Android phone over USB: see its screen and touch it, from the laptop.

Uses the official scrcpy server (third_party/scrcpy-server-v3.3.4, Apache-2.0), which we push to the
phone with adb and start there. It sends the screen as an H.264 video stream and accepts touch events
(several fingers at once). Protocol checked against the scrcpy v3.3.4 source:
  - start:  adb shell CLASSPATH=... app_process / com.genymobile.scrcpy.Server 3.3.4 key=value ...
  - forward tunnel: first socket = video (+1 dummy byte), second socket = control
  - raw H.264 (no frame headers): send_device_meta / send_frame_meta / send_codec_meta = false
  - touch: type 2 | action u8 | pointerId i64 | x i32 | y i32 | width u16 | height u16 |
           pressure u16 (fixed point) | actionButton i32 | buttons i32     (big endian, 32 bytes)
    width/height must equal the current video frame size, or the phone ignores the event.

Needs `adb` (Android platform-tools; comes with scrcpy) and USB debugging turned on in the phone.
"""
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time

SERVER_VERSION = "3.3.4"
SERVER_FILE = os.path.join(os.path.dirname(__file__), "..", "third_party", f"scrcpy-server-v{SERVER_VERSION}")
DEVICE_PATH = "/data/local/tmp/flyfly-scrcpy-server.jar"

ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2

NO_TOUCH_HELP = ("The phone does not allow simulated touches. In Settings > Developer options turn on\n"
                 "  'USB debugging (Security settings)' (Xiaomi, Redmi, POCO; on some other phones a similar option,\n"
                 "  e.g. 'Disable permission monitoring'), restart the phone, then try again.")
SIZE_HELP = "The phone ignored touches made for a different screen size (did the phone rotate?). Try again."


def find_adb():
    a = shutil.which("adb")
    if a:
        return a
    cands = []
    if sys.platform == "win32":
        la = os.environ.get("LOCALAPPDATA", "")
        cands += [os.path.join(la, "Android", "Sdk", "platform-tools", "adb.exe"),
                  os.path.join(la, "Microsoft", "WinGet", "Links", "adb.exe")]
        # scrcpy for Windows ships its own adb.exe next to scrcpy.exe
        s = shutil.which("scrcpy")
        if s:
            cands.append(os.path.join(os.path.dirname(s), "adb.exe"))
    elif sys.platform == "darwin":
        cands += ["/opt/homebrew/bin/adb", "/usr/local/bin/adb", os.path.expanduser("~/Library/Android/sdk/platform-tools/adb")]
    else:
        cands += ["/usr/bin/adb", os.path.expanduser("~/Android/Sdk/platform-tools/adb")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise SystemExit("adb not found. Install scrcpy (it includes adb) or Android platform-tools, "
                     "or put adb in your PATH.")


class TouchState:
    """Follows `adb shell getevent -l` lines of the phone's own touchscreen: is a real finger on it?
    (flyfly's simulated touches never show up there, only yours.)"""

    def __init__(self):
        self.btn, self.cur, self.slots = {}, {}, {}

    def feed(self, line):
        parts = line.replace(":", " ").split()
        dev = ""
        if parts and parts[0].startswith("/dev/"):
            dev, parts = parts[0], parts[1:]
        if len(parts) >= 3:
            typ, code, val = parts[0], parts[1], parts[2]
            if typ == "EV_KEY" and code == "BTN_TOUCH":
                self.btn[dev] = val == "DOWN"
            elif typ == "EV_ABS" and code == "ABS_MT_SLOT":
                try:
                    self.cur[dev] = int(val, 16)
                except ValueError:
                    pass
            elif typ == "EV_ABS" and code == "ABS_MT_TRACKING_ID":
                self.slots[(dev, self.cur.get(dev, 0))] = val.lower() != "ffffffff"
        return self.touching

    @property
    def touching(self):
        return any(self.btn.values()) or any(self.slots.values())


def touch_message(action, pointer_id, x, y, width, height, pressure=1.0):
    """One scrcpy INJECT_TOUCH_EVENT control message (32 bytes)."""
    p = int(round(max(0.0, min(1.0, pressure)) * 0xFFFF))
    return struct.pack(">BBqiiHHHii", 2, action, pointer_id, int(x), int(y), int(width), int(height), p, 0, 0)


class Phone:
    def __init__(self, serial=None, max_size=1280, max_fps=30, bit_rate=6_000_000, port=None, show_touches=True,
                 log_level="warn", watch_user=False):
        self.adb = find_adb()
        self.serial = serial
        self.port = port or random.randint(27200, 27900)
        self.scid = random.randint(1, 0x7FFFFFFF)
        self.frame, self.frame_time, self.size = None, 0.0, None
        self.lock = threading.Lock()
        self.running = True
        self.server = None
        self.touch_error = None                        # set when the phone reports that it ignored our touches
        self.user_touching, self.user_touch_last = False, 0.0   # your own fingers on the phone (watch_user)
        self._getevent = None
        self._check_device()
        self._run(["push", SERVER_FILE, DEVICE_PATH], quiet=True)
        self._run(["forward", f"tcp:{self.port}", f"localabstract:scrcpy_{self.scid:08x}"])
        args = [f"scid={self.scid:08x}", f"log_level={log_level}", "tunnel_forward=true", "audio=false", "control=true",
                "video_codec=h264", f"max_size={max_size}", f"max_fps={max_fps}", f"video_bit_rate={bit_rate}",
                "send_device_meta=false", "send_frame_meta=false", "send_codec_meta=false", "send_dummy_byte=true",
                "stay_awake=true", "power_off_on_close=false", "clipboard_autosync=false",
                f"show_touches={'true' if show_touches else 'false'}", "cleanup=true"]
        cmd = self._adb() + ["shell", f"CLASSPATH={DEVICE_PATH}", "app_process", "/", "com.genymobile.scrcpy.Server",
                             SERVER_VERSION] + args
        self.server = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        # read what the phone side says (errors would otherwise be hidden, and a full pipe would stall it)
        threading.Thread(target=self._read_server, daemon=True).start()
        if watch_user:
            threading.Thread(target=self._watch_user_touches, daemon=True).start()
        self.video = self._connect(first=True)
        self.control = self._connect(first=False)
        self.control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=self._decode, daemon=True).start()
        threading.Thread(target=self._drain_control, daemon=True).start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 10:
            time.sleep(0.05)
        if self.frame is None:
            raise SystemExit("Phone connected, but no screen video arrived. Is the screen on and unlocked?")

    # ---------------------------------------------------------------- adb plumbing
    def _adb(self):
        return [self.adb] + (["-s", self.serial] if self.serial else [])

    def _run(self, args, quiet=False):
        r = subprocess.run(self._adb() + args, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"adb {' '.join(args)} failed: {r.stderr.strip() or r.stdout.strip()}")
        return r.stdout

    def _check_device(self):
        out = subprocess.run([self.adb, "devices"], capture_output=True, text=True).stdout
        devs = [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]
        if not devs:
            hint = ("unauthorized" in out and "Unlock the phone and accept the 'Allow USB debugging' prompt.") or \
                   "Connect the phone by USB and turn on USB debugging (Settings > Developer options)."
            raise SystemExit("No Android phone found by adb. " + hint)
        if self.serial is None and len(devs) > 1:
            raise SystemExit(f"Several phones connected ({', '.join(devs)}): choose one with --phone SERIAL")

    def _connect(self, first):
        t0 = time.time()
        while time.time() - t0 < 10:
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            except OSError:                              # adb is not listening yet
                time.sleep(0.2)
                continue
            if not first:
                return s
            try:
                if s.recv(1) == b"\x00":                 # the server is really there
                    s.settimeout(None)
                    return s
            except OSError:                              # no answer yet, or adb dropped the link (Windows): try again
                pass
            s.close()
            time.sleep(0.2)
        raise SystemExit("Could not start the screen mirror on the phone (scrcpy server did not answer).")

    def _decode(self):
        import av
        codec = av.CodecContext.create("h264", "r")
        while self.running:
            try:
                data = self.video.recv(1 << 16)
            except OSError:
                break
            if not data:
                break
            for pkt in codec.parse(data):
                try:
                    frames = codec.decode(pkt)
                except Exception:
                    continue
                for fr in frames:
                    img = fr.to_ndarray(format="bgr24")
                    with self.lock:
                        self.frame, self.frame_time = img, time.time()
                        self.size = (img.shape[1], img.shape[0])
        self.running = False

    def _read_server(self):
        out = getattr(self.server, "stdout", None)
        if out is None:
            return
        shown = set()
        for raw in iter(out.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            low = line.lower()
            if not line:
                continue
            if "inject_events" in low or ("securityexception" in low and "inject" in low):
                if self.touch_error != NO_TOUCH_HELP:
                    self.touch_error = NO_TOUCH_HELP
                    print("\n" + NO_TOUCH_HELP + "\n", flush=True)
            elif "ignore positional event" in low:
                if self.touch_error is None:
                    self.touch_error = SIZE_HELP
                    print("phone: " + line + "\n" + SIZE_HELP, flush=True)
                continue
            if line not in shown and len(shown) < 100:   # each message once
                shown.add(line)
                print("phone: " + line, flush=True)

    def _watch_user_touches(self):
        try:                                           # -tt: a terminal on the phone, so lines arrive at once
            self._getevent = subprocess.Popen(self._adb() + ["shell", "-tt", "getevent", "-l"], stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        except OSError:
            return
        st = TouchState()
        for raw in iter(self._getevent.stdout.readline, b""):
            if not self.running:
                break
            was = self.user_touching
            now_touching = st.feed(raw.decode("ascii", "replace"))
            if now_touching or was:
                self.user_touch_last = time.time()
            self.user_touching = now_touching

    def _drain_control(self):
        while self.running:                          # the phone may send messages back; read and drop them
            try:
                if not self.control.recv(4096):
                    break
            except OSError:
                break

    # ---------------------------------------------------------------- what the app uses
    def latest(self):
        """(BGR image of the phone screen, time it arrived) - the newest frame only."""
        with self.lock:
            return self.frame, self.frame_time

    def touch(self, action, pointer_id, x, y):
        """Touch at pixel (x, y) of the mirrored screen. pointer_id: any number >= 0, one per finger."""
        w, h = self.size
        x = min(max(0, int(round(x))), w - 1)
        y = min(max(0, int(round(y))), h - 1)
        msg = touch_message(action, pointer_id, x, y, w, h, 0.0 if action == ACTION_UP else 1.0)
        try:
            self.control.sendall(msg)
        except OSError:
            self.running = False

    def close(self):
        self.running = False
        for s in (getattr(self, "control", None), getattr(self, "video", None)):
            try:
                s and s.close()
            except OSError:
                pass
        if self.server is not None:
            self.server.terminate()
        if self._getevent is not None:
            self._getevent.terminate()
        try:
            subprocess.run(self._adb() + ["forward", "--remove", f"tcp:{self.port}"], capture_output=True)
        except Exception:
            pass
